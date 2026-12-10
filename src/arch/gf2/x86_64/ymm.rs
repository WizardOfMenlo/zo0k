use super::MODULUS_LOW;
use crate::arch::gf2::lane128::{
    Lane128, Mul128, butterfly_step_v, precompute_mul_pair, radix8_8lanes_twiddles,
    transpose_butterfly_step_v, transpose_radix8_8lanes_twiddles,
};
use crate::field::{Gf2_128, Gf2_256};
use std::arch::x86_64::*;

const BLOCKS_MAX: usize = 64;

#[derive(Clone, Copy)]
pub(crate) struct YmmLane;

impl Lane128 for YmmLane {
    type V = __m256i;
    const HAS_CLMUL: bool = true;
    type W = Self;
    const LANES: usize = 2;

    #[inline(always)]
    unsafe fn load_run(p: *const u128) -> __m256i {
        unsafe { _mm256_loadu_si256(p.cast()) }
    }
    #[inline(always)]
    unsafe fn store_run(p: *mut u128, v: __m256i) {
        unsafe { _mm256_storeu_si256(p.cast(), v) }
    }
    #[inline(always)]
    unsafe fn zero() -> __m256i {
        unsafe { _mm256_setzero_si256() }
    }
    #[inline(always)]
    unsafe fn modulus() -> __m256i {
        unsafe { _mm256_set1_epi64x(MODULUS_LOW) }
    }
    #[inline(always)]
    unsafe fn load(a: u128) -> __m256i {
        unsafe { _mm256_broadcastsi128_si256(std::mem::transmute::<u128, __m128i>(a)) }
    }
    #[inline(always)]
    unsafe fn store(a: __m256i) -> u128 {
        unsafe { std::mem::transmute(_mm256_castsi256_si128(a)) }
    }
    #[inline(always)]
    unsafe fn xor(a: __m256i, b: __m256i) -> __m256i {
        unsafe { _mm256_xor_si256(a, b) }
    }
    #[inline(always)]
    unsafe fn xor3(a: __m256i, b: __m256i, c: __m256i) -> __m256i {
        unsafe { _mm256_xor_si256(_mm256_xor_si256(a, b), c) }
    }
    #[inline(always)]
    unsafe fn swap_lanes(a: __m256i) -> __m256i {
        unsafe { _mm256_shuffle_epi32::<0x4e>(a) }
    }
    #[inline(always)]
    unsafe fn zip_lo(a: __m256i, b: __m256i) -> __m256i {
        unsafe { _mm256_unpacklo_epi64(a, b) }
    }
    #[inline(always)]
    unsafe fn zip_hi(a: __m256i, b: __m256i) -> __m256i {
        unsafe { _mm256_unpackhi_epi64(a, b) }
    }
    #[inline(always)]
    unsafe fn mul_low(a: __m256i, b: __m256i) -> __m256i {
        unsafe { _mm256_clmulepi64_epi128::<0x00>(a, b) }
    }
    #[inline(always)]
    unsafe fn mul_high(a: __m256i, b: __m256i) -> __m256i {
        unsafe { _mm256_clmulepi64_epi128::<0x11>(a, b) }
    }
    #[inline(always)]
    unsafe fn shift_up(a: __m256i) -> __m256i {
        unsafe { _mm256_slli_si256::<8>(a) }
    }
    #[inline(always)]
    unsafe fn shift_down(a: __m256i) -> __m256i {
        unsafe { _mm256_srli_si256::<8>(a) }
    }
    #[inline(always)]
    unsafe fn split_x7(a: __m256i) -> (__m256i, __m256i) {
        unsafe {
            let carried = _mm256_slli_epi64::<57>(a);
            (Self::shift_up(carried), _mm256_xor_si256(_mm256_srli_epi64::<7>(a), Self::shift_down(carried)))
        }
    }
    lane_compositions!();
}

type Pair = (u128, u128);

#[inline(always)]
fn pair_xor(a: Pair, b: Pair) -> Pair {
    (a.0 ^ b.0, a.1 ^ b.1)
}

#[inline(always)]
unsafe fn broadcast(pair: Pair) -> Mul128<YmmLane> {
    unsafe { Mul128::from_pair(pair.0, pair.1) }
}

#[inline(always)]
unsafe fn per_lane(pairs: [Pair; 2]) -> Mul128<YmmLane> {
    let low = [pairs[0].0, pairs[1].0];
    let high = [pairs[0].1, pairs[1].1];
    unsafe { Mul128::from_v(YmmLane::load_run(low.as_ptr()), YmmLane::load_run(high.as_ptr())) }
}

#[inline(always)]
unsafe fn block_128(at: *mut u128, m4: Mul128<YmmLane>, m2: [Mul128<YmmLane>; 2], m1: [Mul128<YmmLane>; 2]) {
    unsafe {
        let (y0, y2) = butterfly_step_v::<YmmLane>(YmmLane::load_run(at), YmmLane::load_run(at.add(4)), m4);
        let (y1, y3) =
            butterfly_step_v::<YmmLane>(YmmLane::load_run(at.add(2)), YmmLane::load_run(at.add(6)), m4);
        let halves = [butterfly_step_v::<YmmLane>(y0, y1, m2[0]), butterfly_step_v::<YmmLane>(y2, y3, m2[1])];
        for half in 0..2 {
            let (a, b) = halves[half];
            let (r, q) = (_mm256_permute2x128_si256::<0x20>(a, b), _mm256_permute2x128_si256::<0x31>(a, b));
            let (r, q) = butterfly_step_v::<YmmLane>(r, q, m1[half]);
            YmmLane::store_run(at.add(4 * half), _mm256_permute2x128_si256::<0x20>(r, q));
            YmmLane::store_run(at.add(4 * half + 2), _mm256_permute2x128_si256::<0x31>(r, q));
        }
    }
}

#[inline(always)]
unsafe fn transpose_block_128(
    at: *mut u128,
    m4: Mul128<YmmLane>,
    m2: [Mul128<YmmLane>; 2],
    m1: [Mul128<YmmLane>; 2],
) {
    unsafe {
        let mut halves = [(YmmLane::zero(), YmmLane::zero()); 2];
        for half in 0..2 {
            let (a, b) = (YmmLane::load_run(at.add(4 * half)), YmmLane::load_run(at.add(4 * half + 2)));
            let (r, q) = (_mm256_permute2x128_si256::<0x20>(a, b), _mm256_permute2x128_si256::<0x31>(a, b));
            let (r, q) = transpose_butterfly_step_v::<YmmLane>(r, q, m1[half]);
            let (a, b) = (_mm256_permute2x128_si256::<0x20>(r, q), _mm256_permute2x128_si256::<0x31>(r, q));
            halves[half] = transpose_butterfly_step_v::<YmmLane>(a, b, m2[half]);
        }
        let (y0, y2) = transpose_butterfly_step_v::<YmmLane>(halves[0].0, halves[1].0, m4);
        let (y1, y3) = transpose_butterfly_step_v::<YmmLane>(halves[0].1, halves[1].1, m4);
        YmmLane::store_run(at, y0);
        YmmLane::store_run(at.add(2), y1);
        YmmLane::store_run(at.add(4), y2);
        YmmLane::store_run(at.add(6), y3);
    }
}

#[inline(always)]
pub(super) unsafe fn radix8_steps_128<const TRANSPOSE: bool>(
    values: &mut [Gf2_128],
    base4: u128,
    base2: u128,
    base1: u128,
    steps: &[[Pair; 16]; 3],
) {
    let blocks = values.len() / 8;
    assert!(values.len().is_multiple_of(8) && (1..=BLOCKS_MAX).contains(&blocks));
    let (p2, p4) = (steps[0][0], steps[1][0]);
    let (m2_0, m1_0) = (precompute_mul_pair(base2), precompute_mul_pair(base1));
    let (m2_1, m1_1, m1_2) = (pair_xor(m2_0, p2), pair_xor(m1_0, p2), pair_xor(m1_0, p4));
    let m1_3 = pair_xor(m1_1, p4);
    unsafe {
        let mut m4 = broadcast(precompute_mul_pair(base4));
        let mut m2 = [broadcast(m2_0), broadcast(m2_1)];
        let mut m1 = [per_lane([m1_0, m1_1]), per_lane([m1_2, m1_3])];
        let first = values.as_mut_ptr().cast::<u128>();
        for block in 0..blocks {
            if TRANSPOSE {
                transpose_block_128(first.add(8 * block), m4, m2, m1);
            } else {
                block_128(first.add(8 * block), m4, m2, m1);
            }
            let next = block + 1;
            if next < blocks {
                let tz = (next.trailing_zeros() as usize) & 15;
                let (d4, d2, d1) =
                    (broadcast(steps[0][tz]), broadcast(steps[1][tz]), broadcast(steps[2][tz]));
                m4 = m4.xor(d4);
                m2 = [m2[0].xor(d2), m2[1].xor(d2)];
                m1 = [m1[0].xor(d1), m1[1].xor(d1)];
            }
        }
    }
    assert_eq!(values.len(), 8 * blocks);
}

#[inline(always)]
unsafe fn load_block_256(at: *const u128) -> [__m256i; 8] {
    unsafe {
        [
            YmmLane::load_run(at),
            YmmLane::load_run(at.add(2)),
            YmmLane::load_run(at.add(4)),
            YmmLane::load_run(at.add(6)),
            YmmLane::load_run(at.add(8)),
            YmmLane::load_run(at.add(10)),
            YmmLane::load_run(at.add(12)),
            YmmLane::load_run(at.add(14)),
        ]
    }
}

#[inline(always)]
pub(super) unsafe fn radix8_steps_256<const TRANSPOSE: bool>(
    values: &mut [Gf2_256],
    base4: u128,
    base2: u128,
    base1: u128,
    steps: &[[Pair; 16]; 3],
) {
    let blocks = values.len() / 8;
    assert!(values.len().is_multiple_of(8) && (1..=BLOCKS_MAX).contains(&blocks));
    let (p2, p4) = (steps[0][0], steps[1][0]);
    let (m2_0, m1_0) = (precompute_mul_pair(base2), precompute_mul_pair(base1));
    let (m2_1, m1_1, m1_2) = (pair_xor(m2_0, p2), pair_xor(m1_0, p2), pair_xor(m1_0, p4));
    let m1_3 = pair_xor(m1_1, p4);
    unsafe {
        let mut m4 = broadcast(precompute_mul_pair(base4));
        let mut m2 = [broadcast(m2_0), broadcast(m2_1)];
        let mut m1 = [broadcast(m1_0), broadcast(m1_1), broadcast(m1_2), broadcast(m1_3)];
        let first = values.as_mut_ptr().cast::<u128>();
        for block in 0..blocks {
            let at = first.add(16 * block);
            let mut v = load_block_256(at);
            if TRANSPOSE {
                transpose_radix8_8lanes_twiddles::<YmmLane>(&mut v, m4, m2, m1);
            } else {
                radix8_8lanes_twiddles::<YmmLane>(&mut v, m4, m2, m1);
            }
            for (k, &run) in v.iter().enumerate() {
                YmmLane::store_run(at.add(2 * k), run);
            }
            let next = block + 1;
            if next < blocks {
                let tz = (next.trailing_zeros() as usize) & 15;
                let (d4, d2, d1) =
                    (broadcast(steps[0][tz]), broadcast(steps[1][tz]), broadcast(steps[2][tz]));
                m4 = m4.xor(d4);
                m2 = [m2[0].xor(d2), m2[1].xor(d2)];
                m1 = [m1[0].xor(d1), m1[1].xor(d1), m1[2].xor(d1), m1[3].xor(d1)];
            }
        }
    }
    assert_eq!(values.len(), 8 * blocks);
}
