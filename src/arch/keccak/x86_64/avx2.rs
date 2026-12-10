use super::super::wide::define_keccak_wide_kernels;
use std::arch::x86_64::*;

type V = __m256i;

pub(crate) const WAYS: usize = 4;

macro_rules! rol {
    ($x:expr, $n:literal) => {{
        let x = $x;
        _mm256_or_si256(_mm256_slli_epi64::<$n>(x), _mm256_srli_epi64::<{ 64 - $n }>(x))
    }};
}

#[inline(always)]
fn is_available() -> bool {
    std::arch::is_x86_feature_detected!("avx2")
}

#[inline(always)]
unsafe fn xor(a: V, b: V) -> V {
    unsafe { _mm256_xor_si256(a, b) }
}

#[inline(always)]
unsafe fn xor5(a: V, b: V, c: V, d: V, e: V) -> V {
    unsafe { xor(xor(xor(a, b), xor(c, d)), e) }
}

#[inline(always)]
unsafe fn chi(a: V, b: V, c: V) -> V {
    unsafe { _mm256_xor_si256(a, _mm256_andnot_si256(b, c)) }
}

#[inline(always)]
unsafe fn set1(lane: u64) -> V {
    unsafe { _mm256_set1_epi64x(lane as i64) }
}

#[inline(always)]
unsafe fn load_lanes(base: *const u8, stride: usize) -> V {
    unsafe {
        _mm256_setr_epi64x(
            base.cast::<i64>().read_unaligned(),
            base.add(stride).cast::<i64>().read_unaligned(),
            base.add(2 * stride).cast::<i64>().read_unaligned(),
            base.add(3 * stride).cast::<i64>().read_unaligned(),
        )
    }
}

#[inline(always)]
unsafe fn store_lanes(base: *mut u8, stride: usize, lanes: V) {
    let mut ways = [0u64; WAYS];
    unsafe {
        _mm256_storeu_si256(ways.as_mut_ptr().cast(), lanes);
        for (way, &lane) in ways.iter().enumerate() {
            base.add(way * stride).cast::<u64>().write_unaligned(lane);
        }
    }
}

#[inline(always)]
unsafe fn nonce_lanes(first: u64) -> V {
    unsafe { _mm256_add_epi64(set1(first), _mm256_setr_epi64x(0, 1, 2, 3)) }
}

#[inline(always)]
unsafe fn zero_lanes_mask(lanes: V, filter: u64) -> u32 {
    unsafe {
        let zero = _mm256_cmpeq_epi64(_mm256_and_si256(lanes, set1(filter)), _mm256_setzero_si256());
        _mm256_movemask_pd(_mm256_castsi256_pd(zero)) as u32
    }
}

define_keccak_wide_kernels!(#[target_feature(enable = "avx2")]);
