use super::isa_macro::define_gf2_isa_kernels;
use super::lane128::Lane128;

const MODULUS_LOW: u128 = 0x87;
const HOLES: [u64; 4] =
    [0x1111_1111_1111_1111, 0x2222_2222_2222_2222, 0x4444_4444_4444_4444, 0x8888_8888_8888_8888];

const _: () = assert!(HOLES[0] ^ HOLES[1] ^ HOLES[2] ^ HOLES[3] == u64::MAX);
const _: () = assert!(HOLES[1] == HOLES[0] << 1 && HOLES[2] == HOLES[0] << 2 && HOLES[3] == HOLES[0] << 3);

#[derive(Clone, Copy)]
pub(crate) struct PortableLane;

#[inline(always)]
fn clmul_32(x: u32, y: u32) -> u64 {
    let (x, y) = (x as u64, y as u64);
    let (x0, x1, x2, x3) = (x & HOLES[0], x & HOLES[1], x & HOLES[2], x & HOLES[3]);
    let (y0, y1, y2, y3) = (y & HOLES[0], y & HOLES[1], y & HOLES[2], y & HOLES[3]);
    let z0 = x0.wrapping_mul(y0) ^ x1.wrapping_mul(y3) ^ x2.wrapping_mul(y2) ^ x3.wrapping_mul(y1);
    let z1 = x0.wrapping_mul(y1) ^ x1.wrapping_mul(y0) ^ x2.wrapping_mul(y3) ^ x3.wrapping_mul(y2);
    let z2 = x0.wrapping_mul(y2) ^ x1.wrapping_mul(y1) ^ x2.wrapping_mul(y0) ^ x3.wrapping_mul(y3);
    let z3 = x0.wrapping_mul(y3) ^ x1.wrapping_mul(y2) ^ x2.wrapping_mul(y1) ^ x3.wrapping_mul(y0);
    let product = (z0 & HOLES[0]) | (z1 & HOLES[1]) | (z2 & HOLES[2]) | (z3 & HOLES[3]);
    debug_assert!(product >> 63 == 0);
    debug_assert!(x != 1 || product == y);
    product
}

#[inline(always)]
fn clmul(a: u64, b: u64) -> u128 {
    let (a_low, a_high) = (a as u32, (a >> 32) as u32);
    let (b_low, b_high) = (b as u32, (b >> 32) as u32);
    let low = clmul_32(a_low, b_low);
    let high = clmul_32(a_high, b_high);
    let middle = clmul_32(a_low ^ a_high, b_low ^ b_high) ^ low ^ high;
    let product = ((low as u128) | ((high as u128) << 64)) ^ ((middle as u128) << 32);
    debug_assert!(middle >> 63 == 0);
    debug_assert!(product >> 127 == 0);
    product
}

#[cfg_attr(target_family = "wasm", inline(never))]
#[cfg_attr(not(target_family = "wasm"), inline(always))]
fn product_256(a: u128, b: u128) -> (u128, u128) {
    let (a_low, a_high) = (a as u64, (a >> 64) as u64);
    let (b_low, b_high) = (b as u64, (b >> 64) as u64);
    let low = clmul(a_low, b_low);
    let high = clmul(a_high, b_high);
    let middle = clmul(a_low ^ a_high, b_low ^ b_high) ^ low ^ high;
    debug_assert!(middle >> 127 == 0);
    debug_assert!(high >> 127 == 0);
    (low ^ (middle << 64), high ^ (middle >> 64))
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
    #[inline(always)]
    unsafe fn full_product(a: u128, b: u128) -> (u128, u128) {
        product_256(a, b)
    }
}

define_gf2_isa_kernels!(PortableLane);
