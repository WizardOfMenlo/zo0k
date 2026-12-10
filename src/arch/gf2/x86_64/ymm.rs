use super::MODULUS_LOW;
use crate::arch::gf2::lane128::Lane128;
use std::arch::x86_64::*;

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
