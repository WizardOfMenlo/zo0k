use super::MODULUS_LOW;
use crate::arch::gf2::lane128::{
    Lane128, Mul128, butterfly_step_v, precompute_mul_pair, transpose_butterfly_step_v,
};
use crate::field::{Gf2_128, Gf2_256};
use std::arch::x86_64::*;

const BLOCKS_MAX: usize = 64;

#[derive(Clone, Copy)]
pub(crate) struct ZmmLane;

impl Lane128 for ZmmLane {
    type V = __m512i;
    const HAS_CLMUL: bool = true;
    type W = Self;
    const LANES: usize = 4;

    #[inline(always)]
    unsafe fn load_run(p: *const u128) -> __m512i {
        unsafe { _mm512_loadu_si512(p.cast()) }
    }
    #[inline(always)]
    unsafe fn store_run(p: *mut u128, v: __m512i) {
        unsafe { _mm512_storeu_si512(p.cast(), v) }
    }
    #[inline(always)]
    unsafe fn zero() -> __m512i {
        unsafe { _mm512_setzero_si512() }
    }
    #[inline(always)]
    unsafe fn modulus() -> __m512i {
        unsafe { _mm512_set1_epi64(MODULUS_LOW) }
    }
    #[inline(always)]
    unsafe fn load(a: u128) -> __m512i {
        unsafe { _mm512_broadcast_i32x4(std::mem::transmute::<u128, __m128i>(a)) }
    }
    #[inline(always)]
    unsafe fn store(a: __m512i) -> u128 {
        unsafe { std::mem::transmute(_mm512_castsi512_si128(a)) }
    }
    #[inline(always)]
    unsafe fn xor(a: __m512i, b: __m512i) -> __m512i {
        unsafe { _mm512_xor_si512(a, b) }
    }
    #[inline(always)]
    unsafe fn xor3(a: __m512i, b: __m512i, c: __m512i) -> __m512i {
        unsafe { _mm512_ternarylogic_epi64::<0x96>(a, b, c) }
    }
    #[inline(always)]
    unsafe fn swap_lanes(a: __m512i) -> __m512i {
        unsafe { _mm512_shuffle_epi32::<0x4e>(a) }
    }
    #[inline(always)]
    unsafe fn zip_lo(a: __m512i, b: __m512i) -> __m512i {
        unsafe { _mm512_unpacklo_epi64(a, b) }
    }
    #[inline(always)]
    unsafe fn zip_hi(a: __m512i, b: __m512i) -> __m512i {
        unsafe { _mm512_unpackhi_epi64(a, b) }
    }
    #[inline(always)]
    unsafe fn mul_low(a: __m512i, b: __m512i) -> __m512i {
        unsafe { _mm512_clmulepi64_epi128::<0x00>(a, b) }
    }
    #[inline(always)]
    unsafe fn mul_high(a: __m512i, b: __m512i) -> __m512i {
        unsafe { _mm512_clmulepi64_epi128::<0x11>(a, b) }
    }
    #[inline(always)]
    unsafe fn shift_up(a: __m512i) -> __m512i {
        unsafe { _mm512_bslli_epi128::<8>(a) }
    }
    #[inline(always)]
    unsafe fn shift_down(a: __m512i) -> __m512i {
        unsafe { _mm512_bsrli_epi128::<8>(a) }
    }
    #[inline(always)]
    unsafe fn split_x7(a: __m512i) -> (__m512i, __m512i) {
        unsafe {
            let carried = _mm512_slli_epi64::<57>(a);
            (Self::shift_up(carried), _mm512_xor_si512(_mm512_srli_epi64::<7>(a), Self::shift_down(carried)))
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
unsafe fn broadcast(pair: Pair) -> Mul128<ZmmLane> {
    unsafe { Mul128::from_pair(pair.0, pair.1) }
}

#[inline(always)]
unsafe fn per_lane(pairs: [Pair; 4]) -> Mul128<ZmmLane> {
    let low = [pairs[0].0, pairs[1].0, pairs[2].0, pairs[3].0];
    let high = [pairs[0].1, pairs[1].1, pairs[2].1, pairs[3].1];
    unsafe { Mul128::from_v(ZmmLane::load_run(low.as_ptr()), ZmmLane::load_run(high.as_ptr())) }
}

#[inline(always)]
unsafe fn transpose_block_128(at: *mut u128, m4: Mul128<ZmmLane>, m2: Mul128<ZmmLane>, m1: Mul128<ZmmLane>) {
    unsafe {
        let low_half = _mm512_setr_epi64(0, 1, 8, 9, 4, 5, 12, 13);
        let high_half = _mm512_setr_epi64(2, 3, 10, 11, 6, 7, 14, 15);
        let low_pairs = _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11);
        let high_pairs = _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15);
        let (a, b) = (ZmmLane::load_run(at), ZmmLane::load_run(at.add(4)));
        let (s, t) = (_mm512_permutex2var_epi64(a, low_half, b), _mm512_permutex2var_epi64(a, high_half, b));
        let (s, t) = transpose_butterfly_step_v::<ZmmLane>(s, t, m1);
        let (r, q) =
            (_mm512_permutex2var_epi64(s, low_pairs, t), _mm512_permutex2var_epi64(s, high_pairs, t));
        let (r, q) = transpose_butterfly_step_v::<ZmmLane>(r, q, m2);
        let (a, b) = (_mm512_shuffle_i64x2::<0x44>(r, q), _mm512_shuffle_i64x2::<0xEE>(r, q));
        let (a, b) = transpose_butterfly_step_v::<ZmmLane>(a, b, m4);
        ZmmLane::store_run(at, a);
        ZmmLane::store_run(at.add(4), b);
    }
}

#[inline(always)]
unsafe fn transpose_block_256(
    at: *mut u128,
    m4: Mul128<ZmmLane>,
    m2: [Mul128<ZmmLane>; 2],
    m1: [Mul128<ZmmLane>; 2],
) {
    unsafe {
        let mut halves = [(ZmmLane::zero(), ZmmLane::zero()); 2];
        for half in 0..2 {
            let (b0, b1) = (ZmmLane::load_run(at.add(8 * half)), ZmmLane::load_run(at.add(8 * half + 4)));
            let (r, q) = (_mm512_shuffle_i64x2::<0x44>(b0, b1), _mm512_shuffle_i64x2::<0xEE>(b0, b1));
            let (r, q) = transpose_butterfly_step_v::<ZmmLane>(r, q, m1[half]);
            let (b0, b1) = (_mm512_shuffle_i64x2::<0x44>(r, q), _mm512_shuffle_i64x2::<0xEE>(r, q));
            halves[half] = transpose_butterfly_step_v::<ZmmLane>(b0, b1, m2[half]);
        }
        let (a0, a2) = transpose_butterfly_step_v::<ZmmLane>(halves[0].0, halves[1].0, m4);
        let (a1, a3) = transpose_butterfly_step_v::<ZmmLane>(halves[0].1, halves[1].1, m4);
        ZmmLane::store_run(at, a0);
        ZmmLane::store_run(at.add(4), a1);
        ZmmLane::store_run(at.add(8), a2);
        ZmmLane::store_run(at.add(12), a3);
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
        let mut m2 = per_lane([m2_0, m2_0, m2_1, m2_1]);
        let mut m1 = per_lane([m1_0, m1_2, m1_1, m1_3]);
        let low_half = _mm512_setr_epi64(0, 1, 8, 9, 4, 5, 12, 13);
        let high_half = _mm512_setr_epi64(2, 3, 10, 11, 6, 7, 14, 15);
        let first = values.as_mut_ptr().cast::<u128>();
        for block in 0..blocks {
            let at = first.add(8 * block);
            if TRANSPOSE {
                transpose_block_128(at, m4, m2, m1);
            } else {
                let (a, b) = (ZmmLane::load_run(at), ZmmLane::load_run(at.add(4)));
                let (a, b) = butterfly_step_v::<ZmmLane>(a, b, m4);
                let (r, q) = (_mm512_shuffle_i64x2::<0x44>(a, b), _mm512_shuffle_i64x2::<0xEE>(a, b));
                let (r, q) = butterfly_step_v::<ZmmLane>(r, q, m2);
                let (s, t) = (_mm512_shuffle_i64x2::<0x88>(r, q), _mm512_shuffle_i64x2::<0xDD>(r, q));
                let (s, t) = butterfly_step_v::<ZmmLane>(s, t, m1);
                ZmmLane::store_run(at, _mm512_permutex2var_epi64(s, low_half, t));
                ZmmLane::store_run(at.add(4), _mm512_permutex2var_epi64(s, high_half, t));
            }
            let next = block + 1;
            if next < blocks {
                let tz = (next.trailing_zeros() as usize) & 15;
                m4 = m4.xor(broadcast(steps[0][tz]));
                m2 = m2.xor(broadcast(steps[1][tz]));
                m1 = m1.xor(broadcast(steps[2][tz]));
            }
        }
    }
    assert_eq!(values.len(), 8 * blocks);
}

#[inline(always)]
unsafe fn block_256(at: *mut u128, m4: Mul128<ZmmLane>, m2: [Mul128<ZmmLane>; 2], m1: [Mul128<ZmmLane>; 2]) {
    unsafe {
        let (a0, a2) = butterfly_step_v::<ZmmLane>(ZmmLane::load_run(at), ZmmLane::load_run(at.add(8)), m4);
        let (a1, a3) =
            butterfly_step_v::<ZmmLane>(ZmmLane::load_run(at.add(4)), ZmmLane::load_run(at.add(12)), m4);
        let halves = [butterfly_step_v::<ZmmLane>(a0, a1, m2[0]), butterfly_step_v::<ZmmLane>(a2, a3, m2[1])];
        for half in 0..2 {
            let (b0, b1) = halves[half];
            let (r, q) = (_mm512_shuffle_i64x2::<0x44>(b0, b1), _mm512_shuffle_i64x2::<0xEE>(b0, b1));
            let (r, q) = butterfly_step_v::<ZmmLane>(r, q, m1[half]);
            ZmmLane::store_run(at.add(8 * half), _mm512_shuffle_i64x2::<0x44>(r, q));
            ZmmLane::store_run(at.add(8 * half + 4), _mm512_shuffle_i64x2::<0xEE>(r, q));
        }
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
        let mut m1 = [per_lane([m1_0, m1_0, m1_1, m1_1]), per_lane([m1_2, m1_2, m1_3, m1_3])];
        let first = values.as_mut_ptr().cast::<u128>();
        for block in 0..blocks {
            let at = first.add(16 * block);
            if TRANSPOSE {
                transpose_block_256(at, m4, m2, m1);
            } else {
                block_256(at, m4, m2, m1);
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
