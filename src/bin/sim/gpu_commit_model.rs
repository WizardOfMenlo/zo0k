use crate::fields::uniforms;
use crate::prng::Prng;
use crate::report::ensure;
use zo0k::arch::{CacheProfile, Isa, kernels};
use zo0k::field::BinaryField;
use zo0k::gpu::cuda::plan::{self, Layout, Step, Target};
use zo0k::gpu::cuda::{self, Module, Tier};
use zo0k::hash::Domain;
use zo0k::merkle::leaf_digest;
use zo0k::{Blake3, Gf2_128, Gf2_256, RsField};

const MANY: u32 = u32::MAX;
const GROUP_MAX: usize = 1 << plan::RADIX_CLMAD_MAX;
const CONVERSION_LOG_MAX: u32 = 18;
const CONVERSION_POINTS: usize = 3;
const DOMAIN_BITS: u32 = 32;
const LEAF_ROWS: [usize; 9] = [1, 31, 32, 63, 64, 127, 140, 257, 512];
const LEAF_KEY: &[u8; 32] = b"zo0k/merkle-leaf................";
const BLOCK_BYTES: usize = 64;
const CHUNK_BYTES: usize = 1024;
const CHUNK_START: u32 = 1;
const CHUNK_END: u32 = 2;
const ROOT: u32 = 8;
const KEYED_HASH: u32 = 16;
const ROUNDS: usize = 7;
const IV: [u32; 8] =
    [0x6a09_e667, 0xbb67_ae85, 0x3c6e_f372, 0xa54f_f53a, 0x510e_527f, 0x9b05_688c, 0x1f83_d9ab, 0x5be0_cd19];
const PERMUTATION: [usize; 16] = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];
const QUARTERS: [[usize; 4]; 8] = [
    [0, 4, 8, 12],
    [1, 5, 9, 13],
    [2, 6, 10, 14],
    [3, 7, 11, 15],
    [0, 5, 10, 15],
    [1, 6, 11, 12],
    [2, 7, 8, 13],
    [3, 4, 9, 14],
];
const FIXED_SHAPES: [(usize, usize, usize); 14] = [
    (1, 2, 2),
    (1, 2, 3),
    (2, 3, 3),
    (3, 4, 4),
    (2, 4, 9),
    (1, 5, 40),
    (3, 16, 16),
    (2, 17, 100),
    (1, 31, 32),
    (2, 100, 257),
    (1, 228, 434),
    (3, 255, 1000),
    (1, 1024, 4097),
    (1, 2047, 2048),
];

struct Cells<F> {
    values: Vec<F>,
    valid: Vec<bool>,
    writer: Vec<u32>,
    reader: Vec<u32>,
}

pub struct Model<F> {
    layout: Layout,
    code: Cells<F>,
    quotient: Cells<F>,
    fault: Option<String>,
}

impl<F: BinaryField> Cells<F> {
    fn new(len: usize) -> Self {
        Self {
            values: vec![F::ZERO; len],
            valid: vec![false; len],
            writer: vec![0; len],
            reader: vec![0; len],
        }
    }

    fn settle(&mut self) {
        assert!(self.writer.len() == self.values.len() && self.reader.len() == self.values.len());
        self.writer.fill(0);
        self.reader.fill(0);
    }

    fn get(&mut self, at: usize, me: u32) -> Result<F, String> {
        assert!(me != 0 && me != MANY);
        if at >= self.values.len() || !self.valid[at] {
            return Err(format!("thread {me} reads cell {at}, which holds nothing"));
        }
        if self.writer[at] != 0 && self.writer[at] != me {
            return Err(format!("thread {me} reads cell {at}, which thread {} writes", self.writer[at]));
        }
        self.reader[at] = if self.reader[at] == 0 || self.reader[at] == me { me } else { MANY };
        Ok(self.values[at])
    }

    fn set(&mut self, at: usize, me: u32, value: F) -> Result<(), String> {
        assert!(me != 0 && me != MANY);
        if at >= self.values.len() {
            return Err(format!("thread {me} writes cell {at} of {}", self.values.len()));
        }
        let (writer, reader) = (self.writer[at], self.reader[at]);
        if (writer != 0 && writer != me) || (reader != 0 && reader != me) {
            return Err(format!(
                "thread {me} writes cell {at}, which thread {writer} writes or {reader} reads"
            ));
        }
        self.values[at] = value;
        self.valid[at] = true;
        self.writer[at] = me;
        Ok(())
    }
}

pub fn point(index: usize) -> u128 {
    assert!((index as u64) < 1u64 << DOMAIN_BITS);
    let tables = plan::point_tables();
    let sum =
        (0..plan::POINT_TABLES).fold(0u128, |sum, table| sum ^ tables[table][(index >> (8 * table)) & 255]);
    assert!(index != 0 || sum == 0);
    sum
}

impl<F: BinaryField> Model<F> {
    pub fn new(layout: Layout, message: &[Vec<F>]) -> Self {
        assert!(message.len() == layout.rows && message.iter().all(|row| row.len() == layout.count));
        let mut code = Cells::new(layout.rows * layout.region);
        for (row, values) in message.iter().enumerate() {
            let at = row * layout.region;
            code.values[at..at + layout.count].copy_from_slice(values);
            code.valid[at..at + layout.count].fill(true);
        }
        Self { layout, code, quotient: Cells::new(layout.rows * layout.quotient_block), fault: None }
    }

    fn cells(&mut self, target: Target) -> (&mut Cells<F>, usize) {
        match target {
            Target::Code => (&mut self.code, self.layout.region),
            Target::Quotient => (&mut self.quotient, self.layout.quotient_block),
        }
    }

    fn xor(&mut self, me: u32, at: usize, src: usize, dst: usize) -> Result<(), String> {
        let read = self.code.get(at + src, me)?;
        let kept = self.code.get(at + dst, me)?;
        self.code.set(at + dst, me, kept + read)
    }

    fn quotient(&mut self, me: u32, row: usize, index: usize) -> Result<(), String> {
        let layout = self.layout;
        let value = if index < layout.quotient {
            self.code.get(row * layout.region + layout.half + index, me)?
        } else {
            F::ZERO
        };
        self.quotient.set(row * layout.quotient_block + index, me, value)
    }

    fn taylor(
        &mut self,
        me: u32,
        at: (Target, usize, usize),
        step_half_log: u32,
        shift: usize,
    ) -> Result<(), String> {
        let (target, row, index) = at;
        let (cells, stride) = self.cells(target);
        let step_half = 1usize << step_half_log;
        let (inner, active) = (index & (step_half - 1), step_half - shift);
        if inner >= active {
            return Ok(());
        }
        let reach = 2 * shift + inner;
        let low = row * stride + ((index >> step_half_log) << (step_half_log + 1)) + reach;
        let sum = cells.get(low, me)? + cells.get(low + active, me)?;
        cells.set(low, me, sum)?;
        if reach < step_half {
            return Ok(());
        }
        let kept = cells.get(low - active, me)?;
        cells.set(low - active, me, kept + sum)
    }

    fn small(
        &mut self,
        me: u32,
        at: (Target, usize, usize),
        log: u32,
        stride_log: u32,
    ) -> Result<(), String> {
        let (target, row, index) = at;
        let (cells, stride) = self.cells(target);
        let (inner, group) = (index & ((1 << stride_log) - 1), index >> stride_log);
        let first = row * stride + (group << (stride_log + log)) + inner;
        let mut e = [F::ZERO; GROUP_MAX];
        let mut changed = [false; GROUP_MAX];
        for (k, value) in e.iter_mut().enumerate().take(1 << log) {
            *value = cells.get(first + (k << stride_log), me)?;
        }
        for (dst, src) in plan::small_network(log) {
            let read = e[src];
            e[dst] += read;
            changed[dst] = true;
        }
        for k in (0..1usize << log).filter(|&k| changed[k]) {
            cells.set(first + (k << stride_log), me, e[k])?;
        }
        Ok(())
    }

    fn expand(&mut self, me: u32, row: usize, index: usize) -> Result<(), String> {
        let layout = self.layout;
        let coset = (index >> layout.half_log()) + 1;
        if coset >= layout.halves {
            return Ok(());
        }
        let j = index & (layout.half - 1);
        let low = self.code.get(row * layout.region + j, me)?;
        let value = if j < layout.quotient {
            low + self.quotient.get(row * layout.quotient_block + j, me)?.mul_base(point(coset))
        } else {
            low
        };
        self.code.set(row * layout.region + j + (coset << layout.half_log()), me, value)
    }

    fn fft(&mut self, me: u32, row: usize, index: usize, (radix, low): (u32, u32)) -> Result<(), String> {
        let layout = self.layout;
        let small = plan::twiddles();
        let (block, offset) = (index >> low, index & ((1 << low) - 1));
        let start = block << (low + radix);
        if start >= layout.len {
            return Ok(());
        }
        let first = row * layout.region + start + offset;
        let mut e = [F::ZERO; GROUP_MAX];
        for (k, value) in e.iter_mut().enumerate().take(1 << radix) {
            *value = self.code.get(first + (k << low), me)?;
        }
        for layer in 0..radix {
            let twiddle = point(block << (layer + 1));
            let pairs = (1usize << radix) >> (layer + 1);
            for (group, constant) in small.iter().enumerate().take(1usize << layer) {
                for u in (0..pairs).map(|pair| group * 2 * pairs + pair) {
                    let product = e[u + pairs].mul_base(twiddle ^ constant);
                    e[u] += product;
                    let sum = e[u];
                    e[u + pairs] += sum;
                }
            }
        }
        for (k, value) in e.iter().enumerate().take(1 << radix) {
            self.code.set(first + (k << low), me, *value)?;
        }
        Ok(())
    }

    fn thread(&mut self, step: Step, me: u32, row: usize, index: usize) -> Result<(), String> {
        match step {
            Step::Xor { src, dst, .. } => self.xor(me, row * self.layout.region + index, src, dst),
            Step::Quotient => self.quotient(me, row, index),
            Step::Taylor { target, step_half_log, shift } => {
                self.taylor(me, (target, row, index), step_half_log, shift)
            }
            Step::Small { target, log, stride_log } => self.small(me, (target, row, index), log, stride_log),
            Step::Expand => self.expand(me, row, index),
            Step::Fft { radix, low } => self.fft(me, row, index, (radix, low)),
        }
    }

    pub fn run(&mut self, step: Step) {
        let threads = self.layout.threads(step);
        assert!((self.layout.rows * threads) < MANY as usize - 1);
        self.code.settle();
        self.quotient.settle();
        for row in 0..self.layout.rows {
            for index in 0..threads {
                let me = (row * threads + index + 1) as u32;
                if let Err(reason) = self.thread(step, me, row, index)
                    && self.fault.is_none()
                {
                    self.fault = Some(format!("{step:?}: {reason}"));
                }
            }
        }
    }

    pub fn rows(&self, len: usize) -> Result<Vec<Vec<F>>, String> {
        assert!(len <= self.layout.region);
        if let Some(fault) = &self.fault {
            return Err(fault.clone());
        }
        let region = self.layout.region;
        let unset = (0..self.layout.rows).find(|row| self.code.valid[row * region..][..len].contains(&false));
        ensure(unset.is_none(), || format!("row {unset:?} of the model holds a cell that no step writes"))?;
        Ok((0..self.layout.rows).map(|row| self.code.values[row * region..][..len].to_vec()).collect())
    }
}

pub fn encode<F: BinaryField>(message: &[Vec<F>], len: usize, radix_max: u32) -> Result<Vec<Vec<F>>, String> {
    assert!(!message.is_empty());
    let count = message[0].len();
    let layout = Layout::new(message.len(), count, len)
        .ok_or_else(|| format!("no layout for {} rows of {count} to {len}", message.len()))?;
    let mut model = Model::new(layout, message);
    for step in plan::encode_steps(&layout, radix_max) {
        model.run(step);
    }
    model.rows(len)
}

pub fn shape_agrees<F: RsField + BinaryField>(
    prng: &mut Prng,
    profile: CacheProfile,
    (rows, count, len): (usize, usize, usize),
) -> Result<(), String> {
    let tag = format!("{}: {rows} rows of {count} to {len}", F::NAME);
    let message: Vec<Vec<F>> = (0..rows).map(|_| uniforms(prng, count)).collect();
    let cut = prng.below(count + 1);
    let parts: Vec<[&[F]; 2]> = message.iter().map(|row| [&row[..cut], &row[cut..]]).collect();
    let expected = kernels::encode_batch(Isa::Portable, profile, &parts, len);
    for tier in Tier::ALL {
        let found = encode(&message, len, tier.radix_max()).map_err(|reason| format!("{tag}: {reason}"))?;
        ensure(found == expected, || {
            format!("{tag}: the schedule of the {} tier gives another codeword than the cpu", tier.name())
        })?;
    }
    Ok(())
}

fn evaluate_novel<F: BinaryField>(novel: &[F], index: usize) -> F {
    assert!(novel.len().is_power_of_two() && (index as u64) < 1u64 << DOMAIN_BITS);
    let mut block = novel.to_vec();
    for layer in (0..novel.len().trailing_zeros()).rev() {
        let twiddle = point((index >> (layer + 1)) << 1);
        let half = 1usize << layer;
        let is_high = (index >> layer) & 1 == 1;
        for j in 0..half {
            let low = block[j] + block[j + half].mul_base(twiddle);
            block[j] = if is_high { block[j + half] + low } else { low };
        }
        block.truncate(half);
    }
    assert_eq!(block.len(), 1);
    block[0]
}

fn conversion_agrees<F: RsField + BinaryField>(prng: &mut Prng, log: u32) -> Result<(), String> {
    let count = 1usize << log;
    let layout = Layout::new(1, count, count + 1).ok_or("no layout for a power of two")?;
    let message: Vec<Vec<F>> = vec![uniforms(prng, count)];
    let mut model = Model::new(layout, &message);
    let steps = plan::encode_steps(&layout, plan::RADIX_SOFT_MAX);
    let conversions =
        steps.iter().take_while(|step| matches!(step, Step::Taylor { .. } | Step::Small { .. }));
    for step in conversions {
        model.run(*step);
    }
    let novel = model.rows(count).map_err(|reason| format!("{}: 2^{log} coefficients: {reason}", F::NAME))?;
    assert!(steps[steps.len() - (log as usize).div_ceil(2) - 1] == Step::Expand);
    for _ in 0..CONVERSION_POINTS {
        let index = (prng.next_u64() >> (u64::BITS - DOMAIN_BITS)) as usize;
        let (found, expected) =
            (evaluate_novel(&novel[0], index), kernels::evaluate_at(Isa::Portable, &message[0], index));
        ensure(found == expected, || {
            format!("{}: the converted 2^{log} coefficients evaluate to another value at {index}", F::NAME)
        })?;
    }
    Ok(())
}

fn compress(value: &[u32; 8], block: &[u8], counter: u64, flags: u32) -> [u32; 8] {
    assert!(block.len() <= BLOCK_BYTES);
    let mut padded = [0u8; BLOCK_BYTES];
    padded[..block.len()].copy_from_slice(block);
    let mut m: [u32; 16] = std::array::from_fn(|word| {
        u32::from_le_bytes(*padded.as_chunks::<4>().0.get(word).expect("16 words"))
    });
    let mut s = [0u32; 16];
    s[..8].copy_from_slice(value);
    s[8..12].copy_from_slice(&IV[..4]);
    s[12..].copy_from_slice(&[counter as u32, (counter >> 32) as u32, block.len() as u32, flags]);
    for _ in 0..ROUNDS {
        for (index, [a, b, c, d]) in QUARTERS.into_iter().enumerate() {
            s[a] = s[a].wrapping_add(s[b]).wrapping_add(m[2 * index]);
            s[d] = (s[d] ^ s[a]).rotate_right(16);
            s[c] = s[c].wrapping_add(s[d]);
            s[b] = (s[b] ^ s[c]).rotate_right(12);
            s[a] = s[a].wrapping_add(s[b]).wrapping_add(m[2 * index + 1]);
            s[d] = (s[d] ^ s[a]).rotate_right(8);
            s[c] = s[c].wrapping_add(s[d]);
            s[b] = (s[b] ^ s[c]).rotate_right(7);
        }
        m = PERMUTATION.map(|from| m[from]);
    }
    std::array::from_fn(|word| s[word] ^ s[word + 8])
}

fn chunk_value(key: &[u32; 8], chunk: &[u8], counter: u64, is_root: bool) -> [u32; 8] {
    assert!(!chunk.is_empty() && chunk.len() <= CHUNK_BYTES);
    let blocks = chunk.len().div_ceil(BLOCK_BYTES);
    let mut value = *key;
    for (index, block) in chunk.chunks(BLOCK_BYTES).enumerate() {
        let starts = if index == 0 { CHUNK_START } else { 0 };
        let ends = if index + 1 == blocks { CHUNK_END | if is_root { ROOT } else { 0 } } else { 0 };
        value = compress(&value, block, counter, KEYED_HASH | starts | ends);
    }
    value
}

fn leaf_tree_agrees<F: RsField>(prng: &mut Prng, rows: usize) -> Result<(), String> {
    let column: Vec<F> = uniforms(prng, rows);
    let position = (prng.next_u64() >> (u64::BITS - DOMAIN_BITS)) as usize;
    let mut bytes = (position as u64).to_le_bytes().to_vec();
    for element in &column {
        let at = bytes.len();
        bytes.resize(at + F::BYTES, 0);
        element.write_bytes(&mut bytes[at..]);
    }
    let key: [u32; 8] = std::array::from_fn(|word| u32::from_le_bytes(LEAF_KEY.as_chunks::<4>().0[word]));
    let chunks = plan::leaf_chunks(rows, F::BYTES);
    ensure(chunks == bytes.len().div_ceil(CHUNK_BYTES), || {
        format!("{rows} rows of {} make {chunks} chunks", F::NAME)
    })?;
    let mut values: Vec<[u32; 8]> = bytes
        .chunks(CHUNK_BYTES)
        .enumerate()
        .map(|(chunk, text)| chunk_value(&key, text, chunk as u64, chunks == 1))
        .collect();
    let mut root = values[0];
    for (left, right, is_root) in plan::chunk_merges(chunks) {
        let flags = if is_root { plan::PARENT_ROOT_FLAGS } else { plan::PARENT_FLAGS };
        let children: Vec<u8> =
            [values[left], values[right]].iter().flatten().flat_map(|word| word.to_le_bytes()).collect();
        values[left] = compress(&key, &children, 0, flags);
        root = values[left];
    }
    let found: Vec<u8> = root.iter().flat_map(|word| word.to_le_bytes()).collect();
    let expected = leaf_digest::<Blake3, F>(position, column.iter().copied());
    ensure(
        found == expected && expected == kernels::hash::<Blake3>(Isa::Portable, Domain::MerkleLeaf, &bytes),
        || format!("{}: the chunk tree of a leaf of {rows} rows gives another digest than the cpu", F::NAME),
    )
}

pub fn self_test_covers_every_entry() -> Result<(), String> {
    for tier in Tier::ALL {
        for words in [2usize, 4] {
            let mut ran: Vec<String> = vec![format!("gather_{words}"), "leaf_chunks".into(), "node".into()];
            let mut several_chunks = false;
            for (rows, count, len, _) in cuda::SELF_TEST_SHAPES {
                let layout = Layout::new(rows, count, len).ok_or("a self-test shape has no layout")?;
                ran.extend(
                    plan::encode_steps(&layout, tier.radix_max())
                        .into_iter()
                        .map(|step| cuda::step_entry(step, words).1),
                );
                several_chunks |= plan::leaf_chunks(rows, 8 * words) > 2;
            }
            if several_chunks {
                ran.push("leaf_parent".into());
            }
            let (wide, narrow, len) = cuda::SELF_TEST_POWERS;
            let windows = plan::Powers::new(wide + narrow, len).map(|powers| powers.windows);
            ensure(windows.is_some_and(|windows| windows >= 2), || {
                format!("the power rows of the self-test take {windows:?} windows")
            })?;
            ran.extend(
                cuda::power_entries(words, wide, narrow).into_iter().map(|(entry, _, _)| entry.to_string()),
            );
            let (rows, _, len, tiles) = cuda::SELF_TEST_MAINS;
            let mains = plan::Mains::new(rows, len).ok_or("the kept rows of the self-test have no plan")?;
            let scratch =
                tiles.map(|tile| mains.partials(tile).map(|partials| partials > mains.partials_kept()));
            let split = mains.piece(tiles[0]).is_some_and(|piece| piece < tiles[0]);
            ensure(scratch == [Some(false), Some(false), Some(true)] && split, || {
                format!(
                    "the partial dots of the self-test leave the kept buffer: {scratch:?}, pieces: {split}"
                )
            })?;
            ran.extend([cuda::DOTS_ENTRY, cuda::FOLD_ENTRY].map(str::to_string));
            let modules = [Module::Common, Module::Field { tier, words }];
            for entry in modules.into_iter().flat_map(cuda::entries) {
                let other_width = entry.ends_with(if words == 2 { "_4" } else { "_2" });
                ensure(other_width || ran.contains(&entry), || {
                    format!("the self-test of the {} tier with {words} words never runs {entry}", tier.name())
                })?;
            }
        }
    }
    Ok(())
}

pub fn schedule_matches_cpu() -> Result<(), String> {
    let mut prng = Prng::new(0x5eed_6750);
    let profile = CacheProfile::detect();
    for shape in FIXED_SHAPES {
        shape_agrees::<Gf2_128>(&mut prng, profile, shape)?;
        shape_agrees::<Gf2_256>(&mut prng, profile, shape)?;
    }
    for (rows, count, len, _) in cuda::SELF_TEST_SHAPES {
        shape_agrees::<Gf2_128>(&mut prng, profile, (rows.min(3), count, len))?;
        shape_agrees::<Gf2_256>(&mut prng, profile, (rows.min(3), count, len))?;
    }
    for log in 1..=CONVERSION_LOG_MAX {
        conversion_agrees::<Gf2_128>(&mut prng, log)?;
        conversion_agrees::<Gf2_256>(&mut prng, log)?;
    }
    for rows in LEAF_ROWS {
        leaf_tree_agrees::<Gf2_128>(&mut prng, rows)?;
        leaf_tree_agrees::<Gf2_256>(&mut prng, rows)?;
    }
    Ok(())
}
