use super::isa_macro::define_gf2_isa_kernels;
use super::lane128::Lane128;

const MODULUS_LOW: u128 = 0x87;

#[derive(Clone, Copy)]
pub(crate) struct PortableLane;

fn clmul(a: u64, mut b: u64) -> u128 {
    let mut product = 0;
    let mut shifted = a as u128;
    for _ in 0..64 {
        if b == 0 {
            break;
        }
        if b & 1 == 1 {
            product ^= shifted;
        }
        shifted <<= 1;
        b >>= 1;
    }
    product
}

impl Lane128 for PortableLane {
    type V = u128;
    const HAS_CLMUL: bool = false;
    type W = Self;

    #[inline(always)]
    unsafe fn pack_v(v: u128) -> u128 {
        v
    }
    #[inline(always)]
    unsafe fn zero() -> u128 {
        0
    }
    #[inline(always)]
    unsafe fn modulus() -> u128 {
        (MODULUS_LOW << 64) | MODULUS_LOW
    }
    #[inline(always)]
    unsafe fn load(a: u128) -> u128 {
        a
    }
    #[inline(always)]
    unsafe fn store(a: u128) -> u128 {
        a
    }
    #[inline(always)]
    unsafe fn xor(a: u128, b: u128) -> u128 {
        a ^ b
    }
    #[inline(always)]
    unsafe fn xor3(a: u128, b: u128, c: u128) -> u128 {
        a ^ b ^ c
    }
    #[inline(always)]
    unsafe fn swap_lanes(a: u128) -> u128 {
        a.rotate_left(64)
    }
    #[inline(always)]
    unsafe fn zip_lo(a: u128, b: u128) -> u128 {
        (a as u64 as u128) | ((b as u64 as u128) << 64)
    }
    #[inline(always)]
    unsafe fn zip_hi(a: u128, b: u128) -> u128 {
        (a >> 64) | (b & !((u64::MAX) as u128))
    }
    #[inline(always)]
    unsafe fn mul_low(a: u128, b: u128) -> u128 {
        clmul(a as u64, b as u64)
    }
    #[inline(always)]
    unsafe fn mul_high(a: u128, b: u128) -> u128 {
        clmul((a >> 64) as u64, (b >> 64) as u64)
    }
    #[inline(always)]
    unsafe fn shift_up(a: u128) -> u128 {
        a << 64
    }
    #[inline(always)]
    unsafe fn shift_down(a: u128) -> u128 {
        a >> 64
    }
    #[inline(always)]
    unsafe fn split_x7(a: u128) -> (u128, u128) {
        (a << 121, a >> 7)
    }
    #[inline(always)]
    unsafe fn reduce(low: u128, high: u128) -> u128 {
        let overflow = (high >> 121) ^ (high >> 126) ^ (high >> 127);
        let folded = high ^ overflow;
        low ^ folded ^ (folded << 1) ^ (folded << 2) ^ (folded << 7)
    }
    #[inline(always)]
    unsafe fn reduce_karatsuba(low_raw: u128, middle: u128, high_raw: u128) -> u128 {
        unsafe { Self::reduce(low_raw ^ (middle << 64), high_raw ^ (middle >> 64)) }
    }
    #[inline(always)]
    unsafe fn mul_x121(a: u128) -> u128 {
        let high = a >> 7;
        (a << 121) ^ (high << 7) ^ (high << 2) ^ (high << 1) ^ high
    }
}

define_gf2_isa_kernels!(PortableLane);
