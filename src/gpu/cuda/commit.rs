use super::plan::{self, Layout, Step, Target};
use super::runtime::{Args, Loaded, Runtime, Session};
use super::{FIELDS, Input, Module, Tier, entries, field_slot, selftest, step_entry};
use crate::error::{Error, Result};
use crate::field::{Gf2_128, Gf2_256};
use crate::gpu::{MERKLE_ROWS_MAX, MERKLE_SKIP_MAX, Meter};
use crate::hash::Digest;
use std::fmt::Write;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, PoisonError};

const DIGEST_BYTES: usize = 32;
const INDEX_BYTES: usize = 8;
const WARM_BYTES: usize = 64 << 20;
const LOST: &str = "the cuda device is lost";
const SHAPE: &str = "the gpu device commit does not take this shape";
const NO_TIER: &str = "the gpu device commit has no proven tier:";

struct Kit<'k> {
    common: &'k Loaded,
    field: &'k Loaded,
    tables: u64,
    words: usize,
}

struct Buffers {
    code: u64,
    quotient: u64,
}

pub(crate) struct Companion {
    soft_only: AtomicBool,
    injected: [OnceLock<Loaded>; FIELDS],
    proven: [OnceLock<std::result::Result<Tier, String>>; FIELDS],
    warming: Mutex<()>,
}

pub(crate) struct Rows {
    runtime: &'static Runtime,
    pointer: u64,
    layout: Layout,
    words: usize,
}

impl Drop for Companion {
    fn drop(&mut self) {
        let Some(runtime) = Runtime::opened() else {
            return;
        };
        for loaded in self.injected.iter().filter_map(OnceLock::get) {
            runtime.unload(loaded);
        }
    }
}

impl Drop for Rows {
    fn drop(&mut self) {
        assert!(self.pointer != 0);
        self.runtime.release(self.pointer);
    }
}

fn common_of(session: &Session<'_>) -> Result<&'static Loaded> {
    if session.meter().poisoned() {
        return Err(Error::Device(session.load_poisoned()));
    }
    session.common()
}

fn layout_of(input: &Input<'_>, words: usize) -> Result<Layout> {
    assert!(words == 2 || words == 4);
    let elem_bytes = 8 * words;
    let (parts, per_row) = (input.parts, input.per_row);
    if per_row == 0 || parts.is_empty() || !parts.len().is_multiple_of(per_row) {
        return Err(Error::InvalidInput(SHAPE));
    }
    let row_bytes = |row: &[&[u8]]| row.iter().fold(0usize, |sum, part| sum.saturating_add(part.len()));
    let count_bytes = row_bytes(&parts[..per_row]);
    if parts.iter().any(|part| !part.len().is_multiple_of(elem_bytes)) {
        return Err(Error::InvalidInput(SHAPE));
    }
    if parts.chunks(per_row).any(|row| row_bytes(row) != count_bytes) {
        return Err(Error::InvalidInput("the rows of the gpu device commit differ in length"));
    }
    let layout = Layout::new(parts.len() / per_row, count_bytes / elem_bytes, input.len)
        .ok_or(Error::InvalidInput(SHAPE))?;
    assert!(layout.count * elem_bytes == count_bytes && layout.len == input.len);
    Ok(layout)
}

fn upload_rows(
    session: &Session<'_>,
    layout: &Layout,
    code: u64,
    input: &Input<'_>,
    elem_bytes: usize,
) -> Result<()> {
    assert!(code != 0 && input.parts.len() == layout.rows * input.per_row);
    let stride_bytes = layout.region * elem_bytes;
    for (row, parts) in input.parts.chunks(input.per_row).enumerate() {
        let mut offset = row * stride_bytes;
        for part in parts.iter().filter(|part| !part.is_empty()) {
            session.upload(code + offset as u64, part)?;
            offset += part.len();
        }
        assert_eq!(offset, row * stride_bytes + layout.count * elem_bytes);
    }
    Ok(())
}

fn run_step(
    session: &Session<'_>,
    kit: &Kit<'_>,
    layout: &Layout,
    buffers: &Buffers,
    step: Step,
) -> Result<()> {
    let threads = layout.threads(step);
    assert!(threads >= 1 && (kit.words == 2 || kit.words == 4));
    let (stride, quo_stride) = (layout.region as u64, layout.quotient_block as u64);
    let side = |target: Target| match target {
        Target::Code => Args::new().wide(buffers.code).wide(stride),
        Target::Quotient => Args::new().wide(buffers.quotient).wide(quo_stride),
    };
    let args = match step {
        Step::Xor { src, dst, span } => {
            side(Target::Code).wide(src as u64).wide(dst as u64).wide(span as u64)
        }
        Step::Quotient => Args::new()
            .wide(buffers.code)
            .wide(buffers.quotient)
            .wide(stride)
            .wide(quo_stride)
            .wide(layout.half as u64)
            .wide(layout.quotient as u64),
        Step::Taylor { target, step_half_log, shift } => {
            side(target).wide(threads as u64).wide(shift as u64).narrow(step_half_log)
        }
        Step::Small { target, stride_log, .. } => side(target).wide(threads as u64).narrow(stride_log),
        Step::Expand => Args::new()
            .wide(buffers.code)
            .wide(buffers.quotient)
            .wide(kit.tables)
            .wide(stride)
            .wide(quo_stride)
            .wide(layout.quotient as u64)
            .wide(layout.halves as u64)
            .narrow(layout.half_log()),
        Step::Fft { low, .. } => {
            Args::new().wide(buffers.code).wide(kit.tables).wide(stride).wide(layout.len as u64).narrow(low)
        }
    };
    let (in_field_module, name) = step_entry(step, kit.words);
    let module = if in_field_module { kit.field } else { kit.common };
    assert!(buffers.code != 0 && (buffers.quotient != 0 || layout.quotient == 0));
    session.launch(module.function(&name), threads, layout.rows, &args)
}

fn corrupt(session: &Session<'_>, code: u64) -> Result<()> {
    assert!(code != 0);
    let mut word = [0u8; 8];
    session.download(code, &mut word)?;
    word[0] ^= 1;
    session.upload(code, &word)
}

fn corrupt_row(session: &Session<'_>, code: u64, len: usize, elem_bytes: usize) -> Result<()> {
    assert!(code != 0 && len >= 2 && (elem_bytes == 16 || elem_bytes == 32));
    let mut row = vec![0u8; len * elem_bytes];
    session.download(code, &mut row)?;
    for element in row.chunks_exact_mut(elem_bytes) {
        element[0] ^= 1;
    }
    assert_eq!(row.len(), len * elem_bytes);
    session.upload(code, &row)
}

impl Companion {
    pub(crate) fn new() -> Self {
        let companion = Self {
            soft_only: AtomicBool::new(false),
            injected: [const { OnceLock::new() }; FIELDS],
            proven: [const { OnceLock::new() }; FIELDS],
            warming: Mutex::new(()),
        };
        assert!(companion.proven.iter().all(|proven| proven.get().is_none()));
        companion
    }

    pub(crate) fn failed(&self, words: usize) -> bool {
        let refused = matches!(self.proven[field_slot(words)].get(), Some(Err(_)));
        refused || Runtime::is_unusable()
    }

    pub(crate) fn force_soft(&self) {
        self.soft_only.store(true, Ordering::Relaxed);
    }

    pub(crate) fn tier(&self, words: usize) -> Option<Tier> {
        self.proven[field_slot(words)].get().and_then(|proven| proven.as_ref().ok().copied())
    }

    pub(crate) fn capability(&self, name: &str, meter: &Meter) -> Option<(u32, u32)> {
        Runtime::get(name, meter).ok().map(Runtime::capability)
    }

    pub(crate) fn memory_free(&self, name: &str, meter: &Meter) -> Option<usize> {
        let runtime = Runtime::get(name, meter).ok()?;
        let (free, total) = runtime.enter(meter).ok()?.memory().ok()?;
        assert!(free <= total);
        Some(free)
    }

    pub(crate) fn load_image(&self, name: &str, meter: &Meter, words: usize, image: &[u8]) -> Result<()> {
        let slot = field_slot(words);
        assert!(slot < FIELDS && (words == 2 || words == 4));
        let runtime = Runtime::get(name, meter).map_err(Error::Device)?;
        if self.injected[slot].get().is_some() || self.proven[slot].get().is_some() {
            return Err(Error::InvalidInput("the gpu device commit has its modules for this field"));
        }
        let session = runtime.enter(meter)?;
        let names = entries(Module::Field { tier: Tier::Clmad, words });
        let loaded = session.load(image, names).map_err(Error::Device)?;
        if let Err(loaded) = self.injected[slot].set(loaded) {
            session.discard(&loaded);
            return Err(Error::InvalidInput("the gpu device commit has its modules for this field"));
        }
        assert!(self.injected[slot].get().is_some());
        Ok(())
    }

    fn field_module<'k>(
        &'k self,
        session: &Session<'_>,
        tier: Tier,
        words: usize,
    ) -> std::result::Result<&'k Loaded, String> {
        assert!(words == 2 || words == 4);
        if tier == Tier::Clmad
            && let Some(loaded) = self.injected[field_slot(words)].get()
        {
            return Ok(loaded);
        }
        let loaded = session.field(tier, words)?;
        assert!(!loaded.function("expand").is_null());
        Ok(loaded)
    }

    fn kit<'k>(&'k self, session: &Session<'_>, tier: Tier, words: usize) -> Result<Kit<'k>> {
        let common = common_of(session)?;
        let field = self.field_module(session, tier, words).map_err(Error::Device)?;
        let tables = session.tables()?;
        assert!(tables != 0 && (words == 2 || words == 4));
        Ok(Kit { common, field, tables, words })
    }

    fn prove(
        &self,
        runtime: &'static Runtime,
        meter: &Meter,
        words: usize,
    ) -> std::result::Result<Tier, String> {
        assert!(words == 2 || words == 4);
        let mut reasons = String::new();
        for tier in Tier::ALL {
            if tier == Tier::Clmad && self.soft_only.load(Ordering::Relaxed) {
                continue;
            }
            let built = match runtime.enter(meter) {
                Ok(session) => self.field_module(&session, tier, words).map(|_| ()),
                Err(error) => Err(error.to_string()),
            };
            let outcome = built.and_then(|()| match words {
                2 => selftest::run::<Gf2_128>(self, runtime, meter, tier),
                _ => selftest::run::<Gf2_256>(self, runtime, meter, tier),
            });
            match outcome {
                Ok(()) => return Ok(tier),
                Err(reason) => write!(reasons, " {}: {reason};", tier.name()).expect("a string grows"),
            }
        }
        assert!(!reasons.is_empty());
        Err(format!("{NO_TIER}{reasons}"))
    }

    fn warm_up(
        &self,
        runtime: &'static Runtime,
        meter: &Meter,
        words: usize,
    ) -> std::result::Result<Tier, String> {
        assert!(words == 2 || words == 4);
        let slot = &self.proven[field_slot(words)];
        let _warming = self.warming.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(proven) = slot.get() {
            return proven.clone();
        }
        let refusals = meter.refusals();
        let roomy = runtime.enter(meter).and_then(|session| session.require(WARM_BYTES));
        let outcome = match roomy {
            Ok(()) => self.prove(runtime, meter, words),
            Err(error) => Err(error.to_string()),
        };
        assert!(meter.refusals() >= refusals && slot.get().is_none());
        if meter.refusals() != refusals {
            return outcome;
        }
        slot.get_or_init(|| outcome).clone()
    }

    fn ready(&self, name: &str, meter: &Meter, words: usize) -> Result<(&'static Runtime, Tier)> {
        assert!(!name.is_empty() && (words == 2 || words == 4));
        meter.alive()?;
        let runtime = Runtime::get(name, meter).map_err(Error::Device)?;
        if runtime.is_dead() {
            return Err(Error::Device(LOST.into()));
        }
        if meter.poisoned() {
            return Err(Error::Device(runtime.enter(meter)?.load_poisoned()));
        }
        let proven = match self.proven[field_slot(words)].get() {
            Some(proven) => proven.clone(),
            None => self.warm_up(runtime, meter, words),
        };
        let tier = proven.map_err(Error::Device)?;
        assert!(Tier::ALL.contains(&tier) && runtime.capability().0 >= 1);
        Ok((runtime, tier))
    }

    pub(crate) fn warm(&self, name: &str, meter: &Meter, words: usize) -> Result<()> {
        self.ready(name, meter, words).map(|_| ())
    }

    pub(crate) fn encode(&self, name: &str, meter: &Meter, words: usize, input: &Input<'_>) -> Result<Rows> {
        let (runtime, tier) = self.ready(name, meter, words)?;
        self.encode_with(runtime, meter, tier, words, input)
    }

    pub(super) fn encode_with(
        &self,
        runtime: &'static Runtime,
        meter: &Meter,
        tier: Tier,
        words: usize,
        input: &Input<'_>,
    ) -> Result<Rows> {
        let layout = layout_of(input, words)?;
        let elem_bytes = 8 * words;
        let session = runtime.enter(meter)?;
        let kit = self.kit(&session, tier, words)?;
        let code_bytes = layout.rows * layout.region * elem_bytes;
        let quotient_bytes = layout.rows * layout.quotient_block * elem_bytes;
        assert!(code_bytes >= 2 * elem_bytes && (words == 2 || words == 4));
        session.require(code_bytes + quotient_bytes)?;
        let code = session.alloc(code_bytes)?;
        let quotient = if quotient_bytes > 0 { Some(session.alloc(quotient_bytes)?) } else { None };
        let buffers =
            Buffers { code: code.pointer(), quotient: quotient.as_ref().map_or(0, |held| held.pointer()) };
        upload_rows(&session, &layout, buffers.code, input, elem_bytes)?;
        for step in plan::encode_steps(&layout, tier.radix_max()) {
            run_step(&session, &kit, &layout, &buffers, step)?;
        }
        if meter.corrupts() {
            corrupt(&session, buffers.code)?;
        }
        if meter.corrupts_row() {
            corrupt_row(&session, buffers.code, layout.len, elem_bytes)?;
        }
        session.synchronize()?;
        drop(quotient);
        let pointer = code.keep();
        drop(session);
        assert!(pointer != 0 && layout.len == input.len);
        Ok(Rows { runtime, pointer, layout, words })
    }
}

impl Rows {
    pub(crate) fn shape(&self) -> (usize, usize) {
        assert!(self.layout.rows >= 1 && self.layout.len >= 2);
        (self.layout.rows, self.layout.len)
    }

    pub(crate) fn words(&self) -> usize {
        assert!(self.words == 2 || self.words == 4);
        self.words
    }

    fn leaves(&self, session: &Session<'_>, common: &Loaded, chunks: usize, out: u64) -> Result<()> {
        let layout = &self.layout;
        assert!(chunks >= 1 && out != 0 && layout.rows <= MERKLE_ROWS_MAX);
        let elem_shift = (2 * self.words).trailing_zeros();
        let hash = |target: u64, chunks: usize| {
            let args = Args::new()
                .wide(self.pointer)
                .wide(target)
                .wide(layout.region as u64)
                .wide(layout.len as u64)
                .narrow(layout.rows as u32)
                .narrow(elem_shift)
                .narrow(chunks as u32);
            session.launch(common.function("leaf_chunks"), layout.len, chunks, &args)
        };
        if chunks == 1 {
            return hash(out, 1);
        }
        let stride = chunks * DIGEST_BYTES;
        assert!(chunks >= 2 && stride >= 2 * DIGEST_BYTES);
        let values = session.alloc(layout.len * stride)?;
        hash(values.pointer(), chunks)?;
        for (left, right, is_root) in plan::chunk_merges(chunks) {
            let (left_bytes, right_bytes) = ((left * DIGEST_BYTES) as u64, (right * DIGEST_BYTES) as u64);
            let (target, target_stride, flags) = if is_root {
                (out, DIGEST_BYTES, plan::PARENT_ROOT_FLAGS)
            } else {
                (values.pointer() + left_bytes, stride, plan::PARENT_FLAGS)
            };
            let args = Args::new()
                .wide(values.pointer())
                .wide(target)
                .wide(stride as u64)
                .wide(left_bytes)
                .wide(right_bytes)
                .wide(target_stride as u64)
                .wide(layout.len as u64)
                .narrow(flags);
            session.launch(common.function("leaf_parent"), layout.len, 1, &args)?;
        }
        session.synchronize()
    }

    pub(crate) fn roots(&self, meter: &Meter, skip_levels: usize) -> Result<Vec<Digest>> {
        let layout = &self.layout;
        if layout.rows > MERKLE_ROWS_MAX {
            return Err(Error::InvalidInput("the row count is outside the gpu merkle limit"));
        }
        if skip_levels > MERKLE_SKIP_MAX {
            return Err(Error::InvalidInput("the skip level exceeds the gpu merkle limit"));
        }
        let session = self.runtime.enter(meter)?;
        let common = common_of(&session)?;
        let chunks = plan::leaf_chunks(layout.rows, 8 * self.words);
        let level_bytes = layout.len * DIGEST_BYTES;
        assert!(chunks >= 1 && level_bytes >= 2 * DIGEST_BYTES);
        session.require(level_bytes * (2 + if chunks > 1 { chunks } else { 0 }))?;
        let (leaves, spare) = (session.alloc(level_bytes)?, session.alloc(level_bytes)?);
        self.leaves(&session, common, chunks, leaves.pointer())?;
        let (mut src, mut dst, mut count) = (leaves.pointer(), spare.pointer(), layout.len);
        for _ in 0..skip_levels {
            let parents = count.div_ceil(2);
            let args = Args::new().wide(src).wide(dst).wide(parents as u64).wide((count / 2) as u64);
            session.launch(common.function("node"), parents, 1, &args)?;
            (src, dst, count) = (dst, src, parents);
        }
        let mut digests = vec![[0u8; DIGEST_BYTES]; count];
        session.download(src, digests.as_flattened_mut())?;
        assert_eq!(digests.len(), layout.len.div_ceil(1 << skip_levels));
        Ok(digests)
    }

    pub(crate) fn blocks(
        &self,
        meter: &Meter,
        blocks: &[usize],
        skip_levels: usize,
        out: &mut [u8],
    ) -> Result<()> {
        let layout = &self.layout;
        if skip_levels > MERKLE_SKIP_MAX {
            return Err(Error::InvalidInput("the skip level exceeds the gpu merkle limit"));
        }
        let blocks_total = layout.len.div_ceil(1 << skip_levels);
        if blocks.iter().any(|&block| block >= blocks_total) {
            return Err(Error::InvalidInput("a block lies outside the device rows"));
        }
        let threads =
            blocks.len().checked_mul(1 << skip_levels).filter(|&threads| threads as u64 <= plan::REGION_MAX);
        let staging_bytes = threads.and_then(|threads| threads.checked_mul(layout.rows * 8 * self.words));
        let (Some(threads), Some(staging_bytes)) = (threads, staging_bytes) else {
            return Err(Error::InvalidInput(SHAPE));
        };
        if out.len() != staging_bytes {
            return Err(Error::InvalidInput("the staging buffer does not fit the blocks"));
        }
        if blocks.is_empty() {
            return Ok(());
        }
        assert!(threads >= 1 && blocks_total >= 1 && self.pointer != 0);
        assert!(staging_bytes == threads * layout.rows * 8 * self.words);
        let session = self.runtime.enter(meter)?;
        let common = common_of(&session)?;
        session.require(staging_bytes + INDEX_BYTES * blocks.len())?;
        let (staging, list) = (session.alloc(staging_bytes)?, session.alloc(INDEX_BYTES * blocks.len())?);
        let indices: Vec<u8> = blocks.iter().flat_map(|&block| (block as u64).to_le_bytes()).collect();
        session.upload(list.pointer(), &indices)?;
        let args = Args::new()
            .wide(self.pointer)
            .wide(staging.pointer())
            .wide(list.pointer())
            .wide(layout.region as u64)
            .wide(layout.rows as u64)
            .wide(layout.len as u64)
            .wide(threads as u64)
            .narrow(skip_levels as u32);
        session.launch(common.function(&format!("gather_{}", self.words)), threads, layout.rows, &args)?;
        session.download(staging.pointer(), out)
    }

    pub(crate) fn download(&self, meter: &Meter, outs: &mut [&mut [u8]]) -> Result<()> {
        let layout = &self.layout;
        let elem_bytes = 8 * self.words;
        let row_bytes = layout.len * elem_bytes;
        assert!(layout.len <= layout.region && (elem_bytes == 16 || elem_bytes == 32));
        if outs.len() != layout.rows || outs.iter().any(|out| out.len() != row_bytes) {
            return Err(Error::InvalidInput("the buffers do not fit the device rows"));
        }
        let session = self.runtime.enter(meter)?;
        for (row, out) in outs.iter_mut().enumerate() {
            session.download(self.pointer + (row * layout.region * elem_bytes) as u64, out)?;
        }
        assert!(row_bytes >= 2 * elem_bytes && self.pointer != 0);
        Ok(())
    }
}
