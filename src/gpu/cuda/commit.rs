use super::plan::{self, Layout, Mains, Step, Target};
use super::runtime::{Args, Loaded, Runtime, Scratch, Session};
use super::{
    DOTS_ENTRY, FIELDS, FOLD_ENTRY, Input, Module, PowerJob, Tier, entries, field_slot, power_entries,
    selftest, step_entry,
};
use crate::error::{Error, Result};
use crate::field::{Gf2_128, Gf2_256};
use crate::gpu::{MERKLE_ROWS_MAX, MERKLE_SKIP_MAX, Meter};
use crate::hash::Digest;
use crate::parallel;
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
const POWER_SHAPE: &str = "the gpu power rows do not take this shape";
const KEEP_SHAPE: &str = "the gpu does not keep rows of this shape";
const NOT_KEPT: &str = "the gpu does not keep the main rows of this codeword";
const MAIN_SHAPE: &str = "the kept rows of the gpu do not take this shape";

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

struct Kept {
    pointer: u64,
    plan: Mains,
    tier: Tier,
}

pub(crate) struct Rows {
    runtime: &'static Runtime,
    pointer: u64,
    layout: Layout,
    words: usize,
    kept: Option<Kept>,
}

struct Owned {
    runtime: &'static Runtime,
    pointer: u64,
}

pub(crate) struct Queued {
    rows: Rows,
    quotient: Option<Owned>,
}

impl Drop for Owned {
    fn drop(&mut self) {
        assert!(self.pointer != 0);
        self.runtime.release(self.pointer);
    }
}

impl Owned {
    fn into_pointer(self) -> u64 {
        let pointer = self.pointer;
        std::mem::forget(self);
        assert!(pointer != 0);
        pointer
    }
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
        if let Some(kept) = &self.kept {
            assert!(kept.pointer != 0 && kept.pointer != self.pointer);
            self.runtime.release(kept.pointer);
        }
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

fn kept_plan(input: &Input<'_>, layout: &Layout, elem_bytes: usize) -> Result<Option<(Mains, usize)>> {
    assert!(input.per_row >= 1 && input.parts.len() == layout.rows * input.per_row);
    let Some((part, rows)) = input.keep else {
        return Ok(None);
    };
    if part >= input.per_row || rows == 0 || rows > layout.rows {
        return Err(Error::InvalidInput(KEEP_SHAPE));
    }
    let offset_of = |row: usize| -> usize {
        input.parts[row * input.per_row..][..part].iter().map(|before| before.len()).sum()
    };
    let bytes_of = |row: usize| input.parts[row * input.per_row + part].len();
    let (offset_bytes, main_bytes) = (offset_of(0), bytes_of(0));
    let uniform = (0..rows).all(|row| offset_of(row) == offset_bytes && bytes_of(row) == main_bytes);
    if !uniform || main_bytes == 0 || !main_bytes.is_multiple_of(elem_bytes) {
        return Err(Error::InvalidInput(KEEP_SHAPE));
    }
    let plan = Mains::new(rows, main_bytes / elem_bytes).ok_or(Error::InvalidInput(KEEP_SHAPE))?;
    assert!(offset_bytes + main_bytes <= layout.count * elem_bytes && plan.rows == rows);
    Ok(Some((plan, offset_bytes)))
}

fn keep_main<'s>(
    session: &'s Session<'_>,
    layout: &Layout,
    source: u64,
    plan: &Mains,
    elem_bytes: usize,
) -> Result<Option<Scratch<'s>>> {
    assert!(source != 0 && plan.rows <= layout.rows && plan.len <= layout.count);
    let bytes = plan.elements() * elem_bytes;
    if session.require(bytes).is_err() {
        return Ok(None);
    }
    let Ok(held) = session.alloc(bytes) else {
        return Ok(None);
    };
    let (row_bytes, stride_bytes) = (plan.len * elem_bytes, layout.region * elem_bytes);
    for row in 0..plan.rows {
        let target = held.pointer() + (row * row_bytes) as u64;
        session.copy(target, source + (row * stride_bytes) as u64, row_bytes)?;
    }
    if session.meter().corrupts_kept() {
        corrupt(session, held.pointer())?;
    }
    assert!(row_bytes >= elem_bytes && held.pointer() != source);
    Ok(Some(held))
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
        let _bar = parallel::bar();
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

    pub(crate) fn queue(&self, name: &str, meter: &Meter, words: usize, input: &Input<'_>) -> Result<Queued> {
        let (runtime, tier) = self.ready(name, meter, words)?;
        self.queue_with(runtime, meter, (tier, words), input)
    }

    pub(crate) fn power<'h>(
        &self,
        name: &str,
        meter: &Meter,
        words: usize,
        job: &PowerJob<'_>,
        host: impl FnOnce() -> &'h mut [u8],
    ) -> Result<()> {
        let (runtime, tier) = self.ready(name, meter, words)?;
        self.power_with(runtime, meter, tier, words, job, host)
    }

    pub(super) fn power_with<'h>(
        &self,
        runtime: &'static Runtime,
        meter: &Meter,
        tier: Tier,
        words: usize,
        job: &PowerJob<'_>,
        host: impl FnOnce() -> &'h mut [u8],
    ) -> Result<()> {
        assert!(words == 2 || words == 4);
        let elem_bytes = 8 * words;
        let (plan, rows) = (job.plan, job.wide + job.narrow);
        let stride_bytes = plan.stride() * elem_bytes;
        let sums_bytes = plan.padded_len() * elem_bytes;
        if rows == 0 || job.table.len() != rows * stride_bytes {
            return Err(Error::InvalidInput(POWER_SHAPE));
        }
        let session = runtime.enter(meter)?;
        let field = self.field_module(&session, tier, words).map_err(Error::Device)?;
        session.require(sums_bytes + job.table.len())?;
        let (sums, table) = (session.alloc(sums_bytes)?, session.alloc(job.table.len())?);
        session.upload(table.pointer(), job.table)?;
        let mut fresh = 1u32;
        for (entry, start, count) in power_entries(words, job.wide, job.narrow) {
            let args = Args::new()
                .wide(sums.pointer())
                .wide(table.pointer() + (start * stride_bytes) as u64)
                .wide(count as u64)
                .wide(plan.blocks() as u64)
                .wide(plan.stride() as u64)
                .narrow(plan.windows as u32)
                .narrow(fresh);
            session.launch(field.function(entry), plan.blocks(), 1, &args)?;
            fresh = 0;
        }
        assert!(fresh == 0 && sums.pointer() != table.pointer());
        let out = host();
        if out.len() != plan.len * elem_bytes {
            return Err(Error::InvalidInput(POWER_SHAPE));
        }
        session.download(sums.pointer(), out)
    }

    pub(super) fn encode_with(
        &self,
        runtime: &'static Runtime,
        meter: &Meter,
        proven: (Tier, usize),
        input: &Input<'_>,
    ) -> Result<Rows> {
        self.queue_with(runtime, meter, proven, input)?.finish(meter)
    }

    pub(super) fn queue_with(
        &self,
        runtime: &'static Runtime,
        meter: &Meter,
        (tier, words): (Tier, usize),
        input: &Input<'_>,
    ) -> Result<Queued> {
        let layout = layout_of(input, words)?;
        let elem_bytes = 8 * words;
        let keep = kept_plan(input, &layout, elem_bytes)?;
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
        let main = buffers.code + keep.map_or(0, |(_, offset_bytes)| offset_bytes as u64);
        if meter.corrupts_upload() {
            corrupt(&session, main)?;
        }
        let held = match &keep {
            Some((plan, _)) => keep_main(&session, &layout, main, plan, elem_bytes)?,
            None => None,
        };
        for step in plan::encode_steps(&layout, tier.radix_max()) {
            run_step(&session, &kit, &layout, &buffers, step)?;
        }
        assert!(buffers.code != 0 && layout.len == input.len);
        let kept = held.zip(keep).map(|(held, (plan, _))| Kept { pointer: held.keep(), plan, tier });
        let (pointer, quotient) = (code.keep(), quotient.map(Scratch::keep));
        session.leave_queued();
        let quotient = quotient.map(|pointer| Owned { runtime, pointer });
        Ok(Queued { rows: Rows { runtime, pointer, layout, words, kept }, quotient })
    }

    pub(crate) fn dots(&self, meter: &Meter, rows: &Rows, lo: &[u8], out: &mut [u8]) -> Result<()> {
        let Some(kept) = &rows.kept else {
            return Err(Error::InvalidInput(NOT_KEPT));
        };
        let (plan, elem_bytes) = (kept.plan, 8 * rows.words);
        assert!(kept.pointer != 0 && (elem_bytes == 16 || elem_bytes == 32));
        let tile = lo.len() / elem_bytes;
        let shape = plan.piece(tile).zip(plan.partials(tile)).filter(|_| lo.len() == tile * elem_bytes);
        let Some((piece, partials)) = shape.filter(|&(_, partials)| out.len() == partials * elem_bytes)
        else {
            return Err(Error::InvalidInput(MAIN_SHAPE));
        };
        let session = rows.runtime.enter(meter)?;
        let field = self.field_module(&session, kept.tier, rows.words).map_err(Error::Device)?;
        let table = kept.pointer + (plan.folded_offset() * elem_bytes) as u64;
        session.upload(table, lo)?;
        let scratch = if partials > plan.partials_kept() {
            session.require(out.len())?;
            Some(session.alloc(out.len())?)
        } else {
            None
        };
        let target = match &scratch {
            Some(scratch) => scratch.pointer(),
            None => kept.pointer + (plan.partials_offset() * elem_bytes) as u64,
        };
        let pieces = plan.len / piece;
        assert!(pieces * plan.rows == partials && target != table && tile >= piece);
        let args = Args::new()
            .wide(target)
            .wide(kept.pointer)
            .wide(table)
            .wide(pieces as u64)
            .wide(plan.len as u64)
            .wide(piece as u64)
            .wide(tile as u64 - 1);
        session.launch(field.function(DOTS_ENTRY), pieces, plan.rows, &args)?;
        session.download(target, out)
    }

    pub(crate) fn fold<'h>(
        &self,
        meter: &Meter,
        rows: &Rows,
        weights: &[u8],
        host: impl FnOnce() -> &'h mut [u8],
    ) -> Result<()> {
        let Some(kept) = &rows.kept else {
            return Err(Error::InvalidInput(NOT_KEPT));
        };
        let (plan, elem_bytes) = (kept.plan, 8 * rows.words);
        assert!(kept.pointer != 0 && (elem_bytes == 16 || elem_bytes == 32));
        if weights.len() != plan.rows * elem_bytes {
            return Err(Error::InvalidInput(MAIN_SHAPE));
        }
        let session = rows.runtime.enter(meter)?;
        let field = self.field_module(&session, kept.tier, rows.words).map_err(Error::Device)?;
        let target = kept.pointer + (plan.folded_offset() * elem_bytes) as u64;
        let table = kept.pointer + (plan.partials_offset() * elem_bytes) as u64;
        session.upload(table, weights)?;
        let args = Args::new()
            .wide(target)
            .wide(kept.pointer)
            .wide(table)
            .wide(plan.len as u64)
            .wide(plan.rows as u64);
        assert!(target != table && plan.partials_kept() >= plan.rows);
        session.launch(field.function(FOLD_ENTRY), plan.len, 1, &args)?;
        let out = host();
        if out.len() != plan.len * elem_bytes {
            return Err(Error::InvalidInput(MAIN_SHAPE));
        }
        session.download(target, out)
    }
}

impl Queued {
    pub(crate) fn shape(&self) -> (usize, usize) {
        self.rows.shape()
    }

    pub(crate) fn words(&self) -> usize {
        self.rows.words()
    }

    pub(crate) fn kept(&self) -> Option<Mains> {
        self.rows.kept()
    }

    pub(crate) fn finish(self, meter: &Meter) -> Result<Rows> {
        let Self { rows, quotient } = self;
        let elem_bytes = 8 * rows.words;
        assert!(rows.pointer != 0 && (elem_bytes == 16 || elem_bytes == 32));
        let session = rows.runtime.enter(meter)?;
        let quotient = quotient.map(|owned| session.adopt(owned.into_pointer()));
        session.wait_queued()?;
        if meter.corrupts() {
            corrupt(&session, rows.pointer)?;
        }
        if meter.corrupts_row() {
            corrupt_row(&session, rows.pointer, rows.layout.len, elem_bytes)?;
        }
        drop(quotient);
        drop(session);
        assert!(rows.layout.len >= 2 && rows.layout.rows >= 1);
        Ok(rows)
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

    pub(crate) fn kept(&self) -> Option<Mains> {
        let plan = self.kept.as_ref().map(|kept| kept.plan);
        assert!(plan.is_none_or(|plan| plan.rows <= self.layout.rows && plan.len <= self.layout.count));
        plan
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
