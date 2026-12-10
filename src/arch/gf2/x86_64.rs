use super::lane128::Lane128;
use std::arch::x86_64::*;

const MODULUS_LOW: i64 = 0x87;

#[derive(Clone, Copy)]
pub(crate) struct SsePclmulLane;

impl Lane128 for SsePclmulLane {
    type V = __m128i;
    const HAS_CLMUL: bool = true;
    type W = Self;

    #[inline(always)]
    unsafe fn pack_v(v: __m128i) -> __m128i {
        v
    }
    #[inline(always)]
    unsafe fn zero() -> __m128i {
        unsafe { _mm_setzero_si128() }
    }
    #[inline(always)]
    unsafe fn modulus() -> __m128i {
        unsafe { _mm_set1_epi64x(MODULUS_LOW) }
    }
    #[inline(always)]
    unsafe fn load(a: u128) -> __m128i {
        unsafe { std::mem::transmute(a) }
    }
    #[inline(always)]
    unsafe fn store(a: __m128i) -> u128 {
        unsafe { std::mem::transmute(a) }
    }
    #[inline(always)]
    unsafe fn xor(a: __m128i, b: __m128i) -> __m128i {
        unsafe { _mm_xor_si128(a, b) }
    }
    #[inline(always)]
    unsafe fn xor3(a: __m128i, b: __m128i, c: __m128i) -> __m128i {
        unsafe { _mm_xor_si128(_mm_xor_si128(a, b), c) }
    }
    #[inline(always)]
    unsafe fn swap_lanes(a: __m128i) -> __m128i {
        unsafe { _mm_shuffle_epi32::<0x4e>(a) }
    }
    #[inline(always)]
    unsafe fn zip_lo(a: __m128i, b: __m128i) -> __m128i {
        unsafe { _mm_unpacklo_epi64(a, b) }
    }
    #[inline(always)]
    unsafe fn zip_hi(a: __m128i, b: __m128i) -> __m128i {
        unsafe { _mm_unpackhi_epi64(a, b) }
    }
    #[inline(always)]
    unsafe fn mul_low(a: __m128i, b: __m128i) -> __m128i {
        unsafe { _mm_clmulepi64_si128::<0x00>(a, b) }
    }
    #[inline(always)]
    unsafe fn mul_high(a: __m128i, b: __m128i) -> __m128i {
        unsafe { _mm_clmulepi64_si128::<0x11>(a, b) }
    }
    #[inline(always)]
    unsafe fn shift_up(a: __m128i) -> __m128i {
        unsafe { _mm_slli_si128::<8>(a) }
    }
    #[inline(always)]
    unsafe fn shift_down(a: __m128i) -> __m128i {
        unsafe { _mm_srli_si128::<8>(a) }
    }
    #[inline(always)]
    unsafe fn split_x7(a: __m128i) -> (__m128i, __m128i) {
        unsafe {
            let carried = _mm_slli_epi64::<57>(a);
            (Self::shift_up(carried), _mm_xor_si128(_mm_srli_epi64::<7>(a), Self::shift_down(carried)))
        }
    }
    #[inline(always)]
    unsafe fn reduce(low: __m128i, high: __m128i) -> __m128i {
        unsafe {
            let m = Self::modulus();
            let h1 = Self::mul_high(high, m);
            let h0 = Self::mul_low(Self::xor(high, Self::shift_down(h1)), m);
            Self::xor3(low, h0, Self::shift_up(h1))
        }
    }
    #[inline(always)]
    unsafe fn reduce_karatsuba(low_raw: __m128i, middle: __m128i, high_raw: __m128i) -> __m128i {
        unsafe {
            let m = Self::modulus();
            let h1 = Self::mul_high(high_raw, m);
            let mh = Self::xor(middle, h1);
            let h0 = Self::mul_low(Self::xor(high_raw, Self::shift_down(mh)), m);
            Self::xor3(low_raw, h0, Self::shift_up(mh))
        }
    }
    #[inline(always)]
    unsafe fn mul_x121(a: __m128i) -> __m128i {
        unsafe {
            let (low, high) = Self::split_x7(a);
            let m = Self::modulus();
            Self::xor3(low, Self::mul_low(high, m), Self::shift_up(Self::mul_high(high, m)))
        }
    }
}

pub(crate) mod sse {
    use super::super::isa_macro::define_gf2_isa_kernels;
    use super::SsePclmulLane;

    define_gf2_isa_kernels!(SsePclmulLane, #[target_feature(enable = "pclmulqdq")]);
}

pub(crate) mod avx2 {
    use super::super::isa_macro::define_gf2_isa_kernels;
    use super::SsePclmulLane;

    define_gf2_isa_kernels!(SsePclmulLane, #[target_feature(enable = "pclmulqdq,avx2")]);
}

pub(crate) mod avx2_vpclmul {
    use super::super::isa_macro::define_gf2_isa_kernels;
    use super::SsePclmulLane;

    define_gf2_isa_kernels!(SsePclmulLane, #[target_feature(enable = "pclmulqdq,avx2,vpclmulqdq")]);
}

pub(crate) mod avx512_vpclmul {
    use super::super::isa_macro::define_gf2_isa_kernels;
    use super::SsePclmulLane;

    define_gf2_isa_kernels!(
        SsePclmulLane,
        #[target_feature(enable = "pclmulqdq,avx2,vpclmulqdq,avx512f,avx512vl,avx512bw,avx512dq")]
    );
}
