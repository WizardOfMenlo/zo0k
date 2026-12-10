mod avx2;
mod avx512;
mod sse41;

use super::portable::{self, CHUNK_LEN};
use super::wide::HASH_BATCH_CHUNKS_MAX;
use crate::arch::Isa;
use crate::hash::Digest;

const LOW_WORD_NONCES: u64 = 1 << 32;

#[derive(Clone, Copy)]
enum Width {
    Sse41,
    Avx2,
    Avx512,
}

impl Width {
    const fn ways(self) -> usize {
        let ways = match self {
            Self::Sse41 => sse41::WAYS,
            Self::Avx2 => avx2::WAYS,
            Self::Avx512 => avx512::WAYS,
        };
        assert!(ways.is_power_of_two() && ways <= Isa::HASH_LANES_MAX);
        ways
    }
}

const fn widths(isa: Isa) -> &'static [Width] {
    match isa {
        Isa::Avx512Vpclmul => &[Width::Avx512, Width::Avx2, Width::Sse41],
        Isa::Avx2Pclmul | Isa::Avx2Vpclmul => &[Width::Avx2, Width::Sse41],
        Isa::SsePclmul => &[Width::Sse41],
        Isa::Portable | Isa::Neon | Isa::NeonAes | Isa::NeonAesSha3 | Isa::WasmSimd128 => &[],
    }
}

macro_rules! dispatch_width {
    ($width:expr, $fn_name:ident $(, $arg:expr)*) => {
        match $width {
            Width::Sse41 => unsafe { sse41::$fn_name($($arg),*) },
            Width::Avx2 => unsafe { avx2::$fn_name($($arg),*) },
            Width::Avx512 => unsafe { avx512::$fn_name($($arg),*) },
        }
    };
}

pub(crate) fn hash_parents(isa: Isa, key: &[u32; 8], children: &[Digest], out: &mut [Digest]) -> usize {
    assert!(isa.is_supported());
    assert!(out.len() == children.len().div_ceil(2));
    let mut done = 0;
    for &width in widths(isa) {
        done += dispatch_width!(width, hash_parents, key, &children[2 * done..], &mut out[done..]);
    }
    assert!(done <= children.len() / 2);
    done
}

pub(crate) fn hash_batch(
    isa: Isa,
    key: &[u32; 8],
    inputs: &[u8],
    input_len: usize,
    out: &mut [Digest],
) -> usize {
    assert!(isa.is_supported());
    assert!(inputs.len() == input_len * out.len());
    if input_len == 0 || input_len > HASH_BATCH_CHUNKS_MAX * CHUNK_LEN {
        return 0;
    }
    let mut done = 0;
    for &width in widths(isa) {
        let rest = &inputs[done * input_len..];
        done += dispatch_width!(width, hash_batch, key, rest, input_len, &mut out[done..]);
    }
    assert!(done <= out.len());
    done
}

pub(crate) fn compress_chunks(
    isa: Isa,
    key: &[u32; 8],
    chunks: &[u8],
    start_counter: u64,
    flags: u32,
    out: &mut [[u32; 8]],
) -> usize {
    assert!(isa.is_supported());
    assert!(chunks.len() == out.len() * CHUNK_LEN);
    let mut done = 0;
    for &width in widths(isa) {
        let rest = &chunks[done * CHUNK_LEN..];
        let counter = start_counter.wrapping_add(done as u64);
        done += dispatch_width!(width, compress_chunks, key, rest, counter, flags, &mut out[done..]);
    }
    assert!(done <= out.len());
    done
}

fn find_pow_nonce_in_span(
    isa: Isa,
    key: &[u32; 8],
    seed: &[u8; 32],
    bits: u32,
    start: u64,
    count: usize,
) -> Option<u64> {
    assert!((1..=64).contains(&bits));
    assert!(count >= 1 && count as u64 <= LOW_WORD_NONCES - start % LOW_WORD_NONCES);
    let mut done = 0;
    for &width in widths(isa) {
        let groups = (count - done) / width.ways();
        let first = start.wrapping_add(done as u64);
        if let Some(nonce) = dispatch_width!(width, find_pow_nonce, key, seed, bits, first, groups) {
            return Some(nonce);
        }
        done += groups * width.ways();
    }
    assert!(done <= count);
    if done == count {
        return None;
    }
    portable::find_pow_nonce(key, seed, bits, start + done as u64, count - done)
}

pub(crate) fn find_pow_nonce(
    isa: Isa,
    key: &[u32; 8],
    seed: &[u8; 32],
    bits: u32,
    start: u64,
    count: usize,
) -> Option<u64> {
    assert!(isa.is_supported());
    assert!(bits <= 64 && (count == 0 || start <= u64::MAX - (count as u64 - 1)));
    if count == 0 {
        return None;
    }
    if bits == 0 {
        return Some(start);
    }
    let spans_max = count as u64 / LOW_WORD_NONCES + 2;
    let (mut first, mut left) = (start, count);
    for _ in 0..spans_max {
        if left == 0 {
            break;
        }
        let span = (left as u64).min(LOW_WORD_NONCES - first % LOW_WORD_NONCES) as usize;
        if let Some(nonce) = find_pow_nonce_in_span(isa, key, seed, bits, first, span) {
            return Some(nonce);
        }
        left -= span;
        first = first.wrapping_add(span as u64);
    }
    assert!(left == 0);
    None
}
