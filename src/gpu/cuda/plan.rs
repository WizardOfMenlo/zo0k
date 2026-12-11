use crate::arch::blake3::portable::{CHUNK_LEN, KEYED_HASH, PARENT, ROOT};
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
