use super::lane128::Lane128;
use std::arch::aarch64::*;

const MODULUS_LOW: u64 = 0x87;

#[inline(always)]
unsafe fn neon_pack_v(mut v: uint64x2_t) -> uint64x2_t {
    unsafe {
        std::arch::asm!(
            "/* {0:v} */",
            inout(vreg) v,
            options(pure, nomem, nostack, preserves_flags)
        );
    }
    v
}

#[derive(Clone, Copy)]
pub(crate) struct NeonAesLane;

impl Lane128 for NeonAesLane {
    type V = uint64x2_t;
    const HAS_CLMUL: bool = true;
    type W = Self;

    #[inline(always)]
    unsafe fn pack_v(v: uint64x2_t) -> uint64x2_t {
        unsafe { neon_pack_v(v) }
    }
    #[inline(always)]
    unsafe fn zero() -> uint64x2_t {
        unsafe { vdupq_n_u64(0) }
    }
    #[inline(always)]
    unsafe fn modulus() -> uint64x2_t {
        unsafe { neon_pack_v(vdupq_n_u64(MODULUS_LOW)) }
    }
    #[inline(always)]
    unsafe fn load(a: u128) -> uint64x2_t {
        unsafe { vreinterpretq_u64_p128(a) }
    }
    #[inline(always)]
    unsafe fn store(a: uint64x2_t) -> u128 {
        unsafe { vreinterpretq_p128_u64(a) }
    }
    #[inline(always)]
    unsafe fn xor(a: uint64x2_t, b: uint64x2_t) -> uint64x2_t {
        unsafe { veorq_u64(a, b) }
    }
    #[inline(always)]
    unsafe fn xor3(a: uint64x2_t, b: uint64x2_t, c: uint64x2_t) -> uint64x2_t {
        unsafe { veorq_u64(veorq_u64(a, b), c) }
    }
    #[inline(always)]
    unsafe fn swap_lanes(a: uint64x2_t) -> uint64x2_t {
        unsafe { vextq_u64::<1>(a, a) }
    }
    #[inline(always)]
    unsafe fn zip_lo(a: uint64x2_t, b: uint64x2_t) -> uint64x2_t {
        unsafe { vzip1q_u64(a, b) }
    }
    #[inline(always)]
    unsafe fn zip_hi(a: uint64x2_t, b: uint64x2_t) -> uint64x2_t {
        unsafe { vzip2q_u64(a, b) }
    }
    #[inline(always)]
    unsafe fn mul_low(a: uint64x2_t, b: uint64x2_t) -> uint64x2_t {
        unsafe { vreinterpretq_u64_p128(vmull_p64(vgetq_lane_u64::<0>(a), vgetq_lane_u64::<0>(b))) }
    }
    #[inline(always)]
    unsafe fn mul_high(a: uint64x2_t, b: uint64x2_t) -> uint64x2_t {
        unsafe { vreinterpretq_u64_p128(vmull_high_p64(vreinterpretq_p64_u64(a), vreinterpretq_p64_u64(b))) }
    }
    #[inline(always)]
    unsafe fn shift_up(a: uint64x2_t) -> uint64x2_t {
        unsafe { vextq_u64::<1>(vdupq_n_u64(0), a) }
    }
    #[inline(always)]
    unsafe fn shift_down(a: uint64x2_t) -> uint64x2_t {
        unsafe { vextq_u64::<1>(a, vdupq_n_u64(0)) }
    }
    #[inline(always)]
    unsafe fn split_x7(a: uint64x2_t) -> (uint64x2_t, uint64x2_t) {
        unsafe {
            let carried = vshlq_n_u64::<57>(a);
            (Self::shift_up(carried), veorq_u64(vshrq_n_u64::<7>(a), Self::shift_down(carried)))
        }
    }
    #[inline(always)]
    unsafe fn reduce(low: uint64x2_t, high: uint64x2_t) -> uint64x2_t {
        unsafe {
            let m = Self::modulus();
            let h1 = Self::mul_high(high, m);
            let h0 = Self::mul_low(Self::xor(high, Self::shift_down(h1)), m);
            Self::xor3(low, h0, Self::shift_up(h1))
        }
    }
    #[inline(always)]
    unsafe fn reduce_karatsuba(low_raw: uint64x2_t, middle: uint64x2_t, high_raw: uint64x2_t) -> uint64x2_t {
        unsafe {
            let m = Self::modulus();
            let h1 = Self::mul_high(high_raw, m);
            let mh = Self::xor(middle, h1);
            let h0 = Self::mul_low(Self::xor(high_raw, Self::shift_down(mh)), m);
            Self::xor3(low_raw, h0, Self::shift_up(mh))
        }
    }
    #[inline(always)]
    unsafe fn mul_x121(a: uint64x2_t) -> uint64x2_t {
        unsafe {
            let (low, high) = Self::split_x7(a);
            let m = Self::modulus();
            Self::xor3(low, Self::mul_low(high, m), Self::shift_up(Self::mul_high(high, m)))
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct NeonAesSha3Lane;

impl Lane128 for NeonAesSha3Lane {
    type V = uint64x2_t;
    const HAS_CLMUL: bool = true;
    type W = Self;

    #[inline(always)]
    unsafe fn pack_v(v: uint64x2_t) -> uint64x2_t {
        unsafe { NeonAesLane::pack_v(v) }
    }
    #[inline(always)]
    unsafe fn zero() -> uint64x2_t {
        unsafe { NeonAesLane::zero() }
    }
    #[inline(always)]
    unsafe fn modulus() -> uint64x2_t {
        unsafe { NeonAesLane::modulus() }
    }
    #[inline(always)]
    unsafe fn load(a: u128) -> uint64x2_t {
        unsafe { NeonAesLane::load(a) }
    }
    #[inline(always)]
    unsafe fn store(a: uint64x2_t) -> u128 {
        unsafe { NeonAesLane::store(a) }
    }
    #[inline(always)]
    unsafe fn xor(a: uint64x2_t, b: uint64x2_t) -> uint64x2_t {
        unsafe { NeonAesLane::xor(a, b) }
    }
    #[inline(always)]
    unsafe fn xor3(a: uint64x2_t, b: uint64x2_t, c: uint64x2_t) -> uint64x2_t {
        unsafe { veor3q_u64(a, b, c) }
    }
    #[inline(always)]
    unsafe fn swap_lanes(a: uint64x2_t) -> uint64x2_t {
        unsafe { NeonAesLane::swap_lanes(a) }
    }
    #[inline(always)]
    unsafe fn zip_lo(a: uint64x2_t, b: uint64x2_t) -> uint64x2_t {
        unsafe { NeonAesLane::zip_lo(a, b) }
    }
    #[inline(always)]
    unsafe fn zip_hi(a: uint64x2_t, b: uint64x2_t) -> uint64x2_t {
        unsafe { NeonAesLane::zip_hi(a, b) }
    }
    #[inline(always)]
    unsafe fn mul_low(a: uint64x2_t, b: uint64x2_t) -> uint64x2_t {
        unsafe { NeonAesLane::mul_low(a, b) }
    }
    #[inline(always)]
    unsafe fn mul_high(a: uint64x2_t, b: uint64x2_t) -> uint64x2_t {
        unsafe { NeonAesLane::mul_high(a, b) }
    }
    #[inline(always)]
    unsafe fn shift_up(a: uint64x2_t) -> uint64x2_t {
        unsafe { NeonAesLane::shift_up(a) }
    }
    #[inline(always)]
    unsafe fn shift_down(a: uint64x2_t) -> uint64x2_t {
        unsafe { NeonAesLane::shift_down(a) }
    }
    #[inline(always)]
    unsafe fn split_x7(a: uint64x2_t) -> (uint64x2_t, uint64x2_t) {
        unsafe { NeonAesLane::split_x7(a) }
    }
    #[inline(always)]
    unsafe fn reduce(low: uint64x2_t, high: uint64x2_t) -> uint64x2_t {
        unsafe {
            let m = Self::modulus();
            let h1 = Self::mul_high(high, m);
            let h0 = Self::mul_low(Self::xor(high, Self::shift_down(h1)), m);
            Self::xor3(low, h0, Self::shift_up(h1))
        }
    }
    #[inline(always)]
    unsafe fn reduce_karatsuba(low_raw: uint64x2_t, middle: uint64x2_t, high_raw: uint64x2_t) -> uint64x2_t {
        unsafe {
            let m = Self::modulus();
            let h1 = Self::mul_high(high_raw, m);
            let mh = Self::xor(middle, h1);
            let h0 = Self::mul_low(Self::xor(high_raw, Self::shift_down(mh)), m);
            Self::xor3(low_raw, h0, Self::shift_up(mh))
        }
    }
    #[inline(always)]
    unsafe fn mul_x121(a: uint64x2_t) -> uint64x2_t {
        unsafe {
            let (low, high) = Self::split_x7(a);
            let m = Self::modulus();
            Self::xor3(low, Self::mul_low(high, m), Self::shift_up(Self::mul_high(high, m)))
        }
    }
}

pub(crate) mod aes {
    use super::super::isa_macro::define_gf2_isa_kernels;
    use super::NeonAesLane;

    define_gf2_isa_kernels!(NeonAesLane, #[target_feature(enable = "neon,aes")]);
}

pub(crate) mod sha3 {
    use super::super::isa_macro::define_gf2_isa_kernels;
    use super::NeonAesSha3Lane;

    define_gf2_isa_kernels!(NeonAesSha3Lane, #[target_feature(enable = "neon,aes,sha3")]);
}
