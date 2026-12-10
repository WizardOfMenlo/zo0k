use super::lane128::Lane128;
use std::arch::wasm32::*;

const HOLE_CLASSES: usize = 4;
const HOLES: [u32; HOLE_CLASSES] = [0x1111_1111, 0x2222_2222, 0x4444_4444, 0x8888_8888];
const HOLES_WIDE: [u64; HOLE_CLASSES] = [widen(HOLES[0]), widen(HOLES[1]), widen(HOLES[2]), widen(HOLES[3])];
const SLOT_TERMS_MAX: u32 = u32::BITS / HOLE_CLASSES as u32;
const _: () = assert!(HOLES[0] ^ HOLES[1] ^ HOLES[2] ^ HOLES[3] == u32::MAX);
const _: () = assert!(HOLES[1] == HOLES[0] << 1 && HOLES[2] == HOLES[0] << 2 && HOLES[3] == HOLES[0] << 3);
const _: () = assert!(HOLES[0].count_ones() == SLOT_TERMS_MAX && SLOT_TERMS_MAX < 1 << HOLE_CLASSES);

const fn widen(holes: u32) -> u64 {
    ((holes as u64) << 32) | holes as u64
}

#[derive(Clone, Copy)]
pub(crate) struct WasmSimd128Lane;

#[inline(always)]
fn to_v(a: u128) -> v128 {
    u64x2(a as u64, (a >> 64) as u64)
}

#[inline(always)]
fn to_u(a: v128) -> u128 {
    (u64x2_extract_lane::<0>(a) as u128) | ((u64x2_extract_lane::<1>(a) as u128) << 64)
}

#[inline(always)]
fn split(x: v128) -> [v128; HOLE_CLASSES] {
    [
        v128_and(x, u32x4_splat(HOLES[0])),
        v128_and(x, u32x4_splat(HOLES[1])),
        v128_and(x, u32x4_splat(HOLES[2])),
        v128_and(x, u32x4_splat(HOLES[3])),
    ]
}

#[inline(always)]
fn join(z: [v128; HOLE_CLASSES]) -> v128 {
    v128_or(
        v128_or(v128_and(z[0], u64x2_splat(HOLES_WIDE[0])), v128_and(z[1], u64x2_splat(HOLES_WIDE[1]))),
        v128_or(v128_and(z[2], u64x2_splat(HOLES_WIDE[2])), v128_and(z[3], u64x2_splat(HOLES_WIDE[3]))),
    )
}

#[inline(always)]
fn extmul<const HIGH: bool>(a: v128, b: v128) -> v128 {
    if HIGH { u64x2_extmul_high_u32x4(a, b) } else { u64x2_extmul_low_u32x4(a, b) }
}

#[inline(always)]
fn clmul_32_pair<const HIGH: bool>(x: [v128; HOLE_CLASSES], y: [v128; HOLE_CLASSES]) -> v128 {
    let p = extmul::<HIGH>;
    join([
        v128_xor(v128_xor(p(x[0], y[0]), p(x[1], y[3])), v128_xor(p(x[2], y[2]), p(x[3], y[1]))),
        v128_xor(v128_xor(p(x[0], y[1]), p(x[1], y[0])), v128_xor(p(x[2], y[3]), p(x[3], y[2]))),
        v128_xor(v128_xor(p(x[0], y[2]), p(x[1], y[1])), v128_xor(p(x[2], y[0]), p(x[3], y[3]))),
        v128_xor(v128_xor(p(x[0], y[3]), p(x[1], y[2])), v128_xor(p(x[2], y[1]), p(x[3], y[0]))),
    ])
}

#[inline(always)]
fn karatsuba_operands(x: v128) -> [[v128; HOLE_CLASSES]; 3] {
    let halves = v128_xor(i32x4_shuffle::<0, 2, 0, 1>(x, x), i32x4_shuffle::<1, 3, 2, 3>(x, x));
    let all = v128_xor(halves, i32x4_shuffle::<1, 0, 3, 2>(halves, halves));
    [split(x), split(halves), split(all)]
}

#[inline(always)]
fn karatsuba_64(low: u64, high: u64, cross: u64) -> u128 {
    let middle = cross ^ low ^ high;
    ((low ^ (middle << 32)) as u128) | ((((middle >> 32) ^ high) as u128) << 64)
}

#[inline(never)]
fn product_256(a: u128, b: u128) -> (u128, u128) {
    let (x, y) = (karatsuba_operands(to_v(a)), karatsuba_operands(to_v(b)));
    let limbs_low = clmul_32_pair::<false>(x[0], y[0]);
    let limbs_high = clmul_32_pair::<true>(x[0], y[0]);
    let halves_low = clmul_32_pair::<false>(x[1], y[1]);
    let halves_high = clmul_32_pair::<true>(x[1], y[1]);
    let all = clmul_32_pair::<false>(x[2], y[2]);
    let low = karatsuba_64(
        u64x2_extract_lane::<0>(limbs_low),
        u64x2_extract_lane::<1>(limbs_low),
        u64x2_extract_lane::<0>(halves_low),
    );
    let high = karatsuba_64(
        u64x2_extract_lane::<0>(limbs_high),
        u64x2_extract_lane::<1>(limbs_high),
        u64x2_extract_lane::<1>(halves_low),
    );
    let cross = karatsuba_64(
        u64x2_extract_lane::<0>(halves_high),
        u64x2_extract_lane::<1>(halves_high),
        u64x2_extract_lane::<0>(all),
    );
    let middle = cross ^ low ^ high;
    (low ^ (middle << 64), high ^ (middle >> 64))
}

#[inline(always)]
fn product_128(x: v128, y: v128) -> v128 {
    let (xs, ys) = (split(x), split(y));
    let limbs = clmul_32_pair::<false>(xs, ys);
    let cross = clmul_32_pair::<true>(xs, ys);
    to_v(karatsuba_64(
        u64x2_extract_lane::<0>(limbs),
        u64x2_extract_lane::<1>(limbs),
        u64x2_extract_lane::<0>(cross),
    ))
}

#[inline(always)]
fn reduce_wide(low: u128, high: u128) -> u128 {
    let overflow = (high >> 121) ^ (high >> 126) ^ (high >> 127);
    let folded = high ^ overflow;
    low ^ folded ^ (folded << 1) ^ (folded << 2) ^ (folded << 7)
}

impl Lane128 for WasmSimd128Lane {
    type V = v128;
    const HAS_CLMUL: bool = false;
    type W = Self;

    #[inline(always)]
    unsafe fn pack_v(v: v128) -> v128 {
        v
    }
    #[inline(always)]
    unsafe fn zero() -> v128 {
        u64x2_splat(0)
    }
    #[inline(always)]
    unsafe fn modulus() -> v128 {
        u64x2_splat(0x87)
    }
    #[inline(always)]
    unsafe fn load(a: u128) -> v128 {
        to_v(a)
    }
    #[inline(always)]
    unsafe fn store(a: v128) -> u128 {
        to_u(a)
    }
    #[inline(always)]
    unsafe fn xor(a: v128, b: v128) -> v128 {
        v128_xor(a, b)
    }
    #[inline(always)]
    unsafe fn xor3(a: v128, b: v128, c: v128) -> v128 {
        v128_xor(v128_xor(a, b), c)
    }
    #[inline(always)]
    unsafe fn swap_lanes(a: v128) -> v128 {
        u64x2_shuffle::<1, 0>(a, a)
    }
    #[inline(always)]
    unsafe fn zip_lo(a: v128, b: v128) -> v128 {
        u64x2_shuffle::<0, 2>(a, b)
    }
    #[inline(always)]
    unsafe fn zip_hi(a: v128, b: v128) -> v128 {
        u64x2_shuffle::<1, 3>(a, b)
    }
    #[inline(always)]
    unsafe fn mul_low(a: v128, b: v128) -> v128 {
        let a_cross = v128_xor(a, i32x4_shuffle::<1, 0, 3, 2>(a, a));
        let b_cross = v128_xor(b, i32x4_shuffle::<1, 0, 3, 2>(b, b));
        product_128(i32x4_shuffle::<0, 1, 4, 4>(a, a_cross), i32x4_shuffle::<0, 1, 4, 4>(b, b_cross))
    }
    #[inline(always)]
    unsafe fn mul_high(a: v128, b: v128) -> v128 {
        let a_cross = v128_xor(a, i32x4_shuffle::<1, 0, 3, 2>(a, a));
        let b_cross = v128_xor(b, i32x4_shuffle::<1, 0, 3, 2>(b, b));
        product_128(i32x4_shuffle::<2, 3, 6, 6>(a, a_cross), i32x4_shuffle::<2, 3, 6, 6>(b, b_cross))
    }
    #[inline(always)]
    unsafe fn shift_up(a: v128) -> v128 {
        u64x2_shuffle::<2, 0>(a, u64x2_splat(0))
    }
    #[inline(always)]
    unsafe fn shift_down(a: v128) -> v128 {
        u64x2_shuffle::<1, 2>(a, u64x2_splat(0))
    }
    #[inline(always)]
    unsafe fn split_x7(a: v128) -> (v128, v128) {
        let a = to_u(a);
        (to_v(a << 121), to_v(a >> 7))
    }
    #[inline(always)]
    unsafe fn reduce(low: v128, high: v128) -> v128 {
        to_v(reduce_wide(to_u(low), to_u(high)))
    }
    #[inline(always)]
    unsafe fn reduce_karatsuba(low_raw: v128, middle: v128, high_raw: v128) -> v128 {
        let middle = to_u(middle);
        to_v(reduce_wide(to_u(low_raw) ^ (middle << 64), to_u(high_raw) ^ (middle >> 64)))
    }
    #[inline(always)]
    unsafe fn mul_x121(a: v128) -> v128 {
        let a = to_u(a);
        let high = a >> 7;
        to_v((a << 121) ^ (high << 7) ^ (high << 2) ^ (high << 1) ^ high)
    }
    #[inline(always)]
    unsafe fn full_product(a: v128, b: v128) -> (v128, v128) {
        let (low, high) = product_256(to_u(a), to_u(b));
        (to_v(low), to_v(high))
    }
}

pub(crate) mod simd128 {
    use super::super::isa_macro::define_gf2_isa_kernels;
    use super::WasmSimd128Lane;

    define_gf2_isa_kernels!(WasmSimd128Lane);
}
