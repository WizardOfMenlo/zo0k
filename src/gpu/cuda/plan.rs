use crate::arch::blake3::portable::{CHUNK_LEN, KEYED_HASH, PARENT, ROOT};
use crate::field::Field;
use crate::reed_solomon;

pub const RADIX_SOFT_MAX: u32 = 2;
pub const RADIX_CLMAD_MAX: u32 = 4;
pub const SMALL_LOG_MIN: u32 = 2;
pub const SMALL_LOG_MAX: u32 = 4;
pub const ROWS_MAX: usize = 65_535;
pub const REGION_MAX: u64 = 1 << 31;
pub const STEPS_MAX: usize = 4096;
pub const TWIDDLES: usize = 8;
pub const POINT_TABLES: usize = 4;
pub const POINT_TABLE_LEN: usize = 256;
pub const PARENT_FLAGS: u32 = KEYED_HASH | PARENT;
pub const PARENT_ROOT_FLAGS: u32 = KEYED_HASH | PARENT | ROOT;
pub const POWER_WINDOW_LOG: u32 = 8;
pub const POWER_WINDOW_LEN: usize = 1 << POWER_WINDOW_LOG;
pub const POWER_BLOCK_LOG: u32 = 2;
pub const POWER_BLOCK_LEN: usize = 1 << POWER_BLOCK_LOG;
pub const POWER_ROWS_MAX: usize = 1 << 12;
pub const POWER_LEN_MAX: usize = 1 << 28;
pub const DOT_PIECE_LOG: u32 = 8;
pub const DOT_PIECE_LEN: usize = 1 << DOT_PIECE_LOG;
pub const MAIN_LEN_MAX: usize = 1 << 28;
const CONVERSIONS_MAX: usize = 256;
const FFT_PASSES_MAX: usize = 32;
const TOP_ROUNDS_MAX: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Target {
    Code,
    Quotient,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    Xor { src: usize, dst: usize, span: usize },
    Quotient,
    Taylor { target: Target, step_half_log: u32, shift: usize },
    Small { target: Target, log: u32, stride_log: u32 },
    Expand,
    Fft { radix: u32, low: u32 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub rows: usize,
    pub count: usize,
    pub len: usize,
    pub half: usize,
    pub halves: usize,
    pub region: usize,
    pub quotient: usize,
    pub quotient_block: usize,
}

impl Layout {
    pub fn new(rows: usize, count: usize, len: usize) -> Option<Self> {
        if rows == 0 || rows > ROWS_MAX || count < 2 || count > len {
            return None;
        }
        if len as u64 > reed_solomon::MAX_DOMAIN_SIZE {
            return None;
        }
        let half = reed_solomon::encoding_half(count, len);
        let halves = len.div_ceil(half);
        let region = halves.checked_mul(half)?;
        if region as u64 > REGION_MAX {
            return None;
        }
        let quotient = count - half;
        let quotient_block = if quotient == 0 { 0 } else { quotient.next_power_of_two() };
        assert!(half.is_power_of_two() && halves >= 2 && region >= len && region >= 2 * half);
        assert!(quotient <= half && quotient_block <= half);
        Some(Self { rows, count, len, half, halves, region, quotient, quotient_block })
    }

    pub fn half_log(&self) -> u32 {
        assert!(self.half.is_power_of_two());
        self.half.trailing_zeros()
    }

    pub fn block_len(&self, target: Target) -> usize {
        let len = match target {
            Target::Code => self.half,
            Target::Quotient => self.quotient_block,
        };
        assert!(len == 0 || len.is_power_of_two());
        len
    }

    pub fn threads(&self, step: Step) -> usize {
        assert!(self.half.is_power_of_two() && self.halves >= 2 && self.region == self.halves * self.half);
        let threads = match step {
            Step::Xor { span, .. } => span,
            Step::Quotient => self.quotient_block,
            Step::Taylor { target, .. } => self.block_len(target) / 2,
            Step::Small { target, log, .. } => self.block_len(target) >> log,
            Step::Expand => (self.halves - 1) * self.half,
            Step::Fft { radix, .. } => self.region >> radix,
        };
        assert!(threads >= 1 && threads <= self.region);
        threads
    }
}

fn top_steps(layout: &Layout, steps: &mut Vec<Step>) {
    let (half, count) = (layout.half, layout.count);
    assert!(count > half && count <= 2 * half);
    let offsets = reed_solomon::novel_offsets(layout.half_log() as usize);
    let gap = half - offsets.last().copied().unwrap_or(0);
    assert!(gap >= 1 && 2 * gap >= half);
    let mut end = count;
    for _ in 0..TOP_ROUNDS_MAX {
        if end <= half {
            break;
        }
        let start = half.max(end.saturating_sub(gap));
        for &offset in offsets {
            steps.push(Step::Xor { src: start, dst: start - half + offset, span: end - start });
        }
        end = start;
    }
    assert_eq!(end, half);
}

fn conversion_steps(target: Target, log: u32, steps: &mut Vec<Step>) {
    assert!(log <= 32);
    let mut pending = vec![(log, 0u32)];
    for _ in 0..CONVERSIONS_MAX {
        let Some((log, stride_log)) = pending.pop() else {
            break;
        };
        if log < SMALL_LOG_MIN {
            continue;
        }
        if log <= SMALL_LOG_MAX {
            steps.push(Step::Small { target, log, stride_log });
            continue;
        }
        let inner = reed_solomon::split_p(log as usize) as u32;
        let outer = log - inner;
        for round in (0..outer).rev() {
            let step_half_log = inner + round + stride_log;
            steps.push(Step::Taylor { target, step_half_log, shift: 1usize << (round + stride_log) });
        }
        pending.push((inner, stride_log));
        pending.push((outer, stride_log + inner));
    }
    assert!(pending.is_empty());
}

pub fn encode_steps(layout: &Layout, radix_max: u32) -> Vec<Step> {
    assert!((1..=RADIX_CLMAD_MAX).contains(&radix_max));
    let mut steps = Vec::new();
    if layout.quotient > 0 {
        top_steps(layout, &mut steps);
        steps.push(Step::Quotient);
        conversion_steps(Target::Quotient, layout.quotient_block.trailing_zeros(), &mut steps);
    }
    conversion_steps(Target::Code, layout.half_log(), &mut steps);
    steps.push(Step::Expand);
    let mut remaining = layout.half_log();
    for _ in 0..FFT_PASSES_MAX {
        if remaining == 0 {
            break;
        }
        let radix = if remaining.is_multiple_of(radix_max) { radix_max } else { remaining % radix_max };
        steps.push(Step::Fft { radix, low: remaining - radix });
        remaining -= radix;
    }
    assert!(remaining == 0 && steps.len() <= STEPS_MAX);
    steps
}

fn taylor_pairs(pairs: &mut Vec<(usize, usize)>, base: usize, step_half: usize, shift: usize) {
    assert!(shift >= 1 && 2 * shift <= step_half);
    for index in 0..step_half - shift {
        pairs.push((base + 2 * shift + index, base + step_half + shift + index));
    }
    for index in 0..shift {
        pairs.push((base + shift + index, base + step_half + index));
    }
}

pub fn small_network(log: u32) -> Vec<(usize, usize)> {
    assert!((SMALL_LOG_MIN..=SMALL_LOG_MAX).contains(&log));
    let four = [(2usize, 3usize), (1, 2)];
    let mut pairs = Vec::new();
    match log {
        2 => pairs.extend(four),
        3 => pairs.extend([(2, 5), (3, 6), (4, 7), (1, 4), (2, 3), (1, 2), (6, 7), (5, 6)]),
        _ => {
            taylor_pairs(&mut pairs, 0, 8, 2);
            taylor_pairs(&mut pairs, 0, 4, 1);
            taylor_pairs(&mut pairs, 8, 4, 1);
            for (dst, src) in four {
                pairs.extend((0..4).map(|index| (4 * dst + index, 4 * src + index)));
            }
            for group in 0..4 {
                pairs.extend(four.map(|(dst, src)| (4 * group + dst, 4 * group + src)));
            }
        }
    }
    assert!(pairs.iter().all(|&(dst, src)| dst != src && dst < 1 << log && src < 1 << log));
    pairs
}

pub fn twiddles() -> [u128; TWIDDLES] {
    let tables = reed_solomon::point_byte_tables();
    let small: [u128; TWIDDLES] = std::array::from_fn(|index| tables[0][2 * index]);
    assert!(small[0] == 0 && small[1] != 0);
    small
}

pub fn point_tables() -> &'static [[u128; POINT_TABLE_LEN]; POINT_TABLES] {
    reed_solomon::point_byte_tables()
}

pub fn leaf_chunks(rows: usize, elem_bytes: usize) -> usize {
    assert!(rows >= 1 && (elem_bytes == 16 || elem_bytes == 32));
    let chunks = (8 + rows * elem_bytes).div_ceil(CHUNK_LEN);
    assert!(chunks >= 1);
    chunks
}

pub fn chunk_merges(chunks: usize) -> Vec<(usize, usize, bool)> {
    assert!((1..=1 << 16).contains(&chunks));
    let mut merges = Vec::new();
    let mut stack: Vec<usize> = Vec::new();
    for chunk in 0..chunks - 1 {
        let mut total = chunk + 1;
        let mut right = chunk;
        for _ in 0..usize::BITS {
            if total & 1 == 1 {
                break;
            }
            let left = stack.pop().expect("an even count has a subtree to merge");
            merges.push((left, right, false));
            right = left;
            total >>= 1;
        }
        stack.push(right);
    }
    let mut right = chunks - 1;
    for left in stack.into_iter().rev() {
        merges.push((left, right, false));
        right = left;
    }
    if let Some(last) = merges.last_mut() {
        last.2 = true;
    }
    assert!(merges.len() == chunks - 1 && merges.iter().all(|&(left, right, _)| left < right));
    merges
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Powers {
    pub len: usize,
    pub windows: usize,
}

impl Powers {
    pub fn new(rows: usize, len: usize) -> Option<Self> {
        if rows == 0 || rows > POWER_ROWS_MAX || !len.is_power_of_two() || len > POWER_LEN_MAX {
            return None;
        }
        let blocks_log = len.trailing_zeros().saturating_sub(POWER_BLOCK_LOG);
        let windows = blocks_log.div_ceil(POWER_WINDOW_LOG).max(1) as usize;
        assert!(windows >= 1 && windows as u32 * POWER_WINDOW_LOG >= blocks_log);
        assert!(windows as u32 <= POWER_LEN_MAX.trailing_zeros().div_ceil(POWER_WINDOW_LOG));
        Some(Self { len, windows })
    }

    pub fn blocks(&self) -> usize {
        assert!(self.len.is_power_of_two() && self.len <= POWER_LEN_MAX);
        let blocks = self.len.div_ceil(POWER_BLOCK_LEN);
        assert!(blocks >= 1 && blocks * POWER_BLOCK_LEN >= self.len);
        blocks
    }

    pub fn padded_len(&self) -> usize {
        let padded = self.blocks() * POWER_BLOCK_LEN;
        assert!(padded >= self.len && padded - self.len < POWER_BLOCK_LEN);
        padded
    }

    pub fn stride(&self) -> usize {
        assert!(self.windows >= 1);
        1 + self.windows * POWER_WINDOW_LEN
    }
}

pub fn power_table<F: Field>(plan: &Powers, rows: &[(F, F)]) -> Vec<F> {
    let stride = plan.stride();
    assert!(!rows.is_empty() && rows.len() <= POWER_ROWS_MAX);
    let mut table = Vec::with_capacity(rows.len() * stride);
    for &(scale, base) in rows {
        table.push(base);
        let mut step = base;
        for _ in 0..POWER_BLOCK_LOG {
            step = step.square();
        }
        for window in 0..plan.windows {
            let mut entry = if window == 0 { scale } else { F::ONE };
            for _ in 0..POWER_WINDOW_LEN {
                table.push(entry);
                entry *= step;
            }
            for _ in 0..POWER_WINDOW_LOG {
                step = step.square();
            }
        }
    }
    assert_eq!(table.len(), rows.len() * stride);
    table
}

pub fn power_block<F: Field>(plan: &Powers, entry: &[F], block: usize, sums: &mut [F]) {
    assert!(entry.len() == plan.stride() && block < plan.blocks());
    assert!(sums.len() == POWER_BLOCK_LEN);
    let digits = POWER_WINDOW_LEN - 1;
    let mut power = entry[1 + (block & digits)];
    for window in 1..plan.windows {
        let digit = (block >> (window * POWER_WINDOW_LOG as usize)) & digits;
        power *= entry[1 + window * POWER_WINDOW_LEN + digit];
    }
    for sum in sums {
        *sum += power;
        power *= entry[0];
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mains {
    pub rows: usize,
    pub len: usize,
}

impl Mains {
    pub fn new(rows: usize, len: usize) -> Option<Self> {
        if rows == 0 || rows > ROWS_MAX || !len.is_power_of_two() || len > MAIN_LEN_MAX {
            return None;
        }
        let mains = Self { rows, len };
        let partials = rows.checked_mul(len / DOT_PIECE_LEN.min(len))?;
        let elements = rows.checked_mul(len)?.checked_add(len)?.checked_add(partials)?;
        elements.checked_mul(4 * size_of::<u64>())?;
        assert!(partials >= rows && elements > partials);
        assert!(mains.partials_kept() == partials && mains.elements() == elements);
        Some(mains)
    }

    pub fn piece(&self, tile: usize) -> Option<usize> {
        assert!(self.len.is_power_of_two() && self.rows >= 1);
        if !tile.is_power_of_two() || tile > self.len {
            return None;
        }
        let piece = tile.min(DOT_PIECE_LEN);
        assert!(piece >= 1 && tile.is_multiple_of(piece) && self.len.is_multiple_of(piece));
        Some(piece)
    }

    pub fn partials(&self, tile: usize) -> Option<usize> {
        let pieces = self.len / self.piece(tile)?;
        assert!(pieces >= 1 && pieces <= self.len);
        Some(self.rows * pieces)
    }

    pub fn partials_kept(&self) -> usize {
        let kept = self.rows * (self.len / DOT_PIECE_LEN.min(self.len));
        assert!(kept >= self.rows && kept <= self.rows * self.len);
        kept
    }

    pub fn folded_offset(&self) -> usize {
        assert!(self.rows >= 1 && self.len >= 1);
        self.rows * self.len
    }

    pub fn partials_offset(&self) -> usize {
        let offset = self.folded_offset() + self.len;
        assert!(offset > self.folded_offset());
        offset
    }

    pub fn elements(&self) -> usize {
        let elements = self.partials_offset() + self.partials_kept();
        assert!(elements > self.partials_offset());
        elements
    }
}

pub fn dot_piece<F: Field>(lo: &[F], row: &[F], piece: usize, index: usize) -> F {
    assert!(lo.len().is_power_of_two() && piece >= 1 && lo.len().is_multiple_of(piece));
    assert!(row.len().is_multiple_of(lo.len()) && index < row.len() / piece);
    let first = index * piece;
    let start = first & (lo.len() - 1);
    let mut sum = F::ZERO;
    for (&weight, &value) in lo[start..start + piece].iter().zip(&row[first..first + piece]) {
        sum += weight * value;
    }
    sum
}

pub fn finish_dots<F: Field>(mains: &Mains, partials: &[F], hi: &[F]) -> Vec<F> {
    assert!(!hi.is_empty() && partials.len().is_multiple_of(mains.rows * hi.len()));
    let per_tile = partials.len() / (mains.rows * hi.len());
    assert!(per_tile >= 1 && partials.len() == mains.rows * hi.len() * per_tile);
    let dots: Vec<F> = partials
        .chunks_exact(hi.len() * per_tile)
        .map(|row| {
            let mut dot = F::ZERO;
            for (pieces, &weight) in row.chunks_exact(per_tile).zip(hi) {
                dot += weight * pieces.iter().fold(F::ZERO, |sum, &piece| sum + piece);
            }
            dot
        })
        .collect();
    assert_eq!(dots.len(), mains.rows);
    dots
}

pub fn fold_column<F: Field>(mains: &Mains, weights: &[F], main: &[F], column: usize) -> F {
    assert!(weights.len() == mains.rows && main.len() == mains.rows * mains.len);
    assert!(column < mains.len);
    let mut sum = F::ZERO;
    for (row, &weight) in weights.iter().enumerate() {
        sum += weight * main[row * mains.len + column];
    }
    sum
}
