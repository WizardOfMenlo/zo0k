#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
pub(crate) mod aarch64;
pub(crate) mod generic;
mod isa_macro;
pub(crate) mod kernels_128;
pub(crate) mod kernels_256;
pub(crate) mod lane128;
pub(crate) mod portable;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(crate) mod wasm32;
#[cfg(target_arch = "x86_64")]
pub(crate) mod x86_64;

use crate::arch::Isa;
use crate::field::{BinaryField, Field, Gf2_128, Gf2_256};
use std::any::TypeId;
use std::mem::MaybeUninit;

pub(crate) use lane128::precompute_mul_pair;

#[inline(always)]
pub(crate) const fn has_compiled_carryless_mul() -> bool {
    cfg!(any(
        all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"),
        all(target_arch = "x86_64", target_feature = "pclmulqdq")
    ))
}

#[cfg(all(
    target_arch = "aarch64",
    target_endian = "little",
    target_feature = "neon",
    target_feature = "aes",
    target_feature = "sha3"
))]
type ScalarLane = aarch64::NeonAesSha3Lane;

#[cfg(all(
    target_arch = "aarch64",
    target_endian = "little",
    target_feature = "neon",
    target_feature = "aes",
    not(target_feature = "sha3")
))]
type ScalarLane = aarch64::NeonAesLane;

#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq"))]
type ScalarLane = x86_64::SsePclmulLane;

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
type ScalarLane = wasm32::WasmSimd128Lane;

#[cfg(not(any(
    all(target_arch = "aarch64", target_endian = "little", target_feature = "neon", target_feature = "aes"),
    all(target_arch = "x86_64", target_feature = "pclmulqdq"),
    all(target_arch = "wasm32", target_feature = "simd128"),
)))]
type ScalarLane = portable::PortableLane;

#[inline(always)]
pub(crate) fn mul_128_scalar(a: u128, b: u128) -> u128 {
    unsafe { lane128::mul_128::<ScalarLane>(a, b) }
}

#[inline(always)]
pub(crate) fn square_128_scalar(a: u128) -> u128 {
    unsafe { lane128::square_128::<ScalarLane>(a) }
}

#[inline(always)]
pub(crate) fn mul_256_scalar(lhs: Gf2_256, rhs: Gf2_256) -> Gf2_256 {
    unsafe { lane128::mul_256::<ScalarLane>(lhs, rhs) }
}

#[inline(always)]
pub(crate) fn square_256_scalar(x: Gf2_256) -> Gf2_256 {
    unsafe { lane128::square_256::<ScalarLane>(x) }
}

#[inline(always)]
pub(crate) fn mul_base_256_scalar(x: Gf2_256, w: u128) -> Gf2_256 {
    unsafe { lane128::mul_base_256::<ScalarLane>(x, w) }
}

pub(crate) fn fold_power_factor<F: Field>(base: F, num_variables: usize, challenges: &[F]) -> F {
    assert!(num_variables <= 60);
    if challenges.is_empty() {
        return F::ONE;
    }
    if is_same::<F, Gf2_256>() {
        let base256: Gf2_256 = cast_val(base);
        if base256.1 == 0 {
            let mut power = base256.0;
            for _ in 0..num_variables {
                power = square_128_scalar(power);
            }
            let ch = cast_slice::<F, Gf2_256>(challenges);
            let mut factor = Gf2_256::ONE;
            for (idx, &challenge) in ch.iter().rev().enumerate() {
                let term = mul_base_256_scalar(challenge, power ^ 1);
                factor *= Gf2_256(term.0 ^ 1, term.1);
                if idx + 1 < ch.len() {
                    power = square_128_scalar(power);
                }
            }
            return cast_val(factor);
        }
    }
    let mut power = base;
    for _ in 0..num_variables {
        power = power.square();
    }
    let mut factor = F::ONE;
    for (idx, &challenge) in challenges.iter().rev().enumerate() {
        factor *= F::ONE + (power - F::ONE) * challenge;
        if idx + 1 < challenges.len() {
            power = power.square();
        }
    }
    assert!(!challenges.is_empty());
    factor
}

macro_rules! dispatch_gf2 {
    ($isa:expr, $fn_name:ident $(, $arg:expr)*) => {{
        let isa: Isa = $isa;
        assert!(isa.is_supported());
        match isa {
            Isa::Portable | Isa::Neon => unsafe { portable::$fn_name($($arg),*) },
            #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
            Isa::NeonAes => unsafe { aarch64::aes::$fn_name($($arg),*) },
            #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
            Isa::NeonAesSha3 => unsafe { aarch64::sha3::$fn_name($($arg),*) },
            #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
            Isa::NeonAes | Isa::NeonAesSha3 => unreachable!(),
            #[cfg(target_arch = "x86_64")]
            Isa::SsePclmul => unsafe { x86_64::sse::$fn_name($($arg),*) },
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2Pclmul => unsafe { x86_64::avx2::$fn_name($($arg),*) },
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2Vpclmul => unsafe { x86_64::avx2_vpclmul::$fn_name($($arg),*) },
            #[cfg(target_arch = "x86_64")]
            Isa::Avx512Vpclmul => unsafe { x86_64::avx512_vpclmul::$fn_name($($arg),*) },
            #[cfg(not(target_arch = "x86_64"))]
            Isa::SsePclmul | Isa::Avx2Pclmul | Isa::Avx2Vpclmul | Isa::Avx512Vpclmul => unreachable!(),
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            Isa::WasmSimd128 => unsafe { wasm32::simd128::$fn_name($($arg),*) },
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
            Isa::WasmSimd128 => unreachable!(),
        }
    }};
}

#[inline]
pub(crate) fn lane_methods(
    isa: Isa,
    wide: bool,
    a: &[u128; lane128::LANES_MAX],
    b: &[u128; lane128::LANES_MAX],
    c: &[u128; lane128::LANES_MAX],
) -> lane128::LaneMethods {
    dispatch_gf2!(isa, lane_methods, wide, a, b, c)
}

#[inline(always)]
fn is_same<A: 'static, B: 'static>() -> bool {
    TypeId::of::<A>() == TypeId::of::<B>()
}

#[inline(always)]
fn cast_val<F: Copy + 'static, T: Copy + 'static>(v: F) -> T {
    assert!(is_same::<F, T>());
    unsafe { std::ptr::read((&v as *const F).cast::<T>()) }
}

#[inline(always)]
fn cast_slice<F: 'static, T: 'static>(s: &[F]) -> &[T] {
    assert!(is_same::<F, T>());
    unsafe { std::slice::from_raw_parts(s.as_ptr().cast::<T>(), s.len()) }
}

#[inline(always)]
fn cast_slice_mut<F: 'static, T: 'static>(s: &mut [F]) -> &mut [T] {
    assert!(is_same::<F, T>());
    unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr().cast::<T>(), s.len()) }
}

#[inline(always)]
fn cast_uninit_mut<F: 'static, T: 'static>(s: &mut [MaybeUninit<F>]) -> &mut [MaybeUninit<T>] {
    assert!(is_same::<F, T>());
    unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr().cast::<MaybeUninit<T>>(), s.len()) }
}

#[inline(always)]
fn cast_array8_ref<F: 'static, T: 'static>(s: [&[F]; 8]) -> [&[T]; 8] {
    s.map(cast_slice::<F, T>)
}

#[inline(always)]
fn cast_array8_mut<F: 'static, T: 'static>(s: [&mut [F]; 8]) -> [&mut [T]; 8] {
    s.map(cast_slice_mut::<F, T>)
}

#[inline(always)]
fn cast_array8_uninit_mut<F: 'static, T: 'static>(
    s: [&mut [MaybeUninit<F>]; 8],
) -> [&mut [MaybeUninit<T>]; 8] {
    s.map(cast_uninit_mut::<F, T>)
}

#[inline(always)]
fn cast_slice_of_uninit_mut<'a, 'b, F: 'static, T: 'static>(
    s: &'a mut [&'b mut [MaybeUninit<F>]],
) -> &'a mut [&'b mut [MaybeUninit<T>]] {
    assert!(is_same::<F, T>());
    unsafe { &mut *(s as *mut [&'b mut [MaybeUninit<F>]] as *mut [&'b mut [MaybeUninit<T>]]) }
}

#[inline(always)]
pub(crate) fn inner_product<F: Field>(isa: Isa, a: &[F], b: &[F]) -> F {
    if is_same::<F, Gf2_128>() {
        return cast_val(dispatch_gf2!(isa, inner_product_128, cast_slice(a), cast_slice(b)));
    }
    if is_same::<F, Gf2_256>() {
        return cast_val(dispatch_gf2!(isa, inner_product_256, cast_slice(a), cast_slice(b)));
    }
    F::inner_product_slice(a, b)
}

#[inline(always)]
pub(crate) fn round_coefficients<F: Field>(
    isa: Isa,
    a_low: &[F],
    a_high: &[F],
    b_low: &[F],
    b_high: &[F],
) -> (F, F) {
    if is_same::<F, Gf2_128>() {
        let (c, q) = dispatch_gf2!(
            isa,
            round_coefficients_128,
            cast_slice(a_low),
            cast_slice(a_high),
            cast_slice(b_low),
            cast_slice(b_high)
        );
        return (cast_val(c), cast_val(q));
    }
    if is_same::<F, Gf2_256>() {
        let (c, q) = dispatch_gf2!(
            isa,
            round_coefficients_256,
            cast_slice(a_low),
            cast_slice(a_high),
            cast_slice(b_low),
            cast_slice(b_high)
        );
        return (cast_val(c), cast_val(q));
    }
    F::round_coefficients_slice(a_low, a_high, b_low, b_high)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn r1cs_round_first<F: Field>(
    isa: Isa,
    a_low: &[F],
    a_high: &[F],
    b_low: &[F],
    b_high: &[F],
    eq_low: &[F],
    eq_high: &[F],
) -> [F; 4] {
    let len = a_low.len();
    assert!(a_high.len() == len && b_low.len() == len && b_high.len() == len);
    assert!(eq_low.len() == len && eq_high.len() == len);
    if is_same::<F, Gf2_128>() {
        let r = dispatch_gf2!(
            isa,
            r1cs_round_first_128,
            cast_slice(a_low),
            cast_slice(a_high),
            cast_slice(b_low),
            cast_slice(b_high),
            cast_slice(eq_low),
            cast_slice(eq_high)
        );
        return r.map(cast_val);
    }
    if is_same::<F, Gf2_256>() {
        let r = dispatch_gf2!(
            isa,
            r1cs_round_first_256,
            cast_slice(a_low),
            cast_slice(a_high),
            cast_slice(b_low),
            cast_slice(b_high),
            cast_slice(eq_low),
            cast_slice(eq_high)
        );
        return r.map(cast_val);
    }
    let mut sum_lo = F::ZERO;
    let mut sum_slope = F::ZERO;
    for i in 0..len {
        let r2 = (a_high[i] - a_low[i]) * (b_high[i] - b_low[i]);
        let e_lo = eq_low[i];
        sum_lo += r2 * e_lo;
        sum_slope += r2 * (eq_high[i] - e_lo);
    }
    [F::ZERO, -sum_lo, sum_lo - sum_slope, sum_slope]
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn r1cs_round_general<F: Field>(
    isa: Isa,
    a_low: &[F],
    a_high: &[F],
    b_low: &[F],
    b_high: &[F],
    c_low: &[F],
    c_high: &[F],
    eq_low: &[F],
    eq_high: &[F],
) -> [F; 4] {
    let len = a_low.len();
    assert!(a_high.len() == len && b_low.len() == len && b_high.len() == len);
    assert!(c_low.len() == len && c_high.len() == len && eq_low.len() == len && eq_high.len() == len);
    if is_same::<F, Gf2_128>() {
        let r = dispatch_gf2!(
            isa,
            r1cs_round_general_128,
            cast_slice(a_low),
            cast_slice(a_high),
            cast_slice(b_low),
            cast_slice(b_high),
            cast_slice(c_low),
            cast_slice(c_high),
            cast_slice(eq_low),
            cast_slice(eq_high)
        );
        return r.map(cast_val);
    }
    if is_same::<F, Gf2_256>() {
        let r = dispatch_gf2!(
            isa,
            r1cs_round_general_256,
            cast_slice(a_low),
            cast_slice(a_high),
            cast_slice(b_low),
            cast_slice(b_high),
            cast_slice(c_low),
            cast_slice(c_high),
            cast_slice(eq_low),
            cast_slice(eq_high)
        );
        return r.map(cast_val);
    }
    let mut round = [F::ZERO; 4];
    for i in 0..len {
        let (a_lo, a_hi) = (a_low[i], a_high[i]);
        let (b_lo, b_hi) = (b_low[i], b_high[i]);
        let (c_lo, c_hi) = (c_low[i], c_high[i]);
        let (e_lo, e_hi) = (eq_low[i], eq_high[i]);
        let e_slope = e_hi - e_lo;
        let r0 = a_lo * b_lo - c_lo;
        let r_at_1 = a_hi * b_hi - c_hi;
        let r2 = (a_hi - a_lo) * (b_hi - b_lo);
        let r1 = r_at_1 - r0 - r2;
        let p0 = r0 * e_lo;
        let p3 = r2 * e_slope;
        let p_at_1 = r_at_1 * e_hi;
        let p2 = r2 * e_lo + r1 * e_slope;
        round[0] += p0;
        round[1] += p_at_1 - p0 - p2 - p3;
        round[2] += p2;
        round[3] += p3;
    }
    round
}

#[inline(always)]
pub(crate) fn fold_slice<F: Field>(isa: Isa, low: &mut [F], high: &[F], challenge: F) {
    if is_same::<F, Gf2_128>() {
        dispatch_gf2!(isa, fold_slice_128, cast_slice_mut(low), cast_slice(high), cast_val(challenge));
        return;
    }
    if is_same::<F, Gf2_256>() {
        dispatch_gf2!(isa, fold_slice_256, cast_slice_mut(low), cast_slice(high), cast_val(challenge));
        return;
    }
    F::fold_slice(low, high, challenge);
}

#[inline(always)]
pub(crate) fn eq_extend_uninit<F: Field>(
    isa: Isa,
    low: &mut [F],
    high: &mut [MaybeUninit<F>],
    coordinate: F,
) {
    if is_same::<F, Gf2_128>() {
        dispatch_gf2!(
            isa,
            eq_extend_uninit_128,
            cast_slice_mut(low),
            cast_uninit_mut(high),
            cast_val(coordinate)
        );
        return;
    }
    if is_same::<F, Gf2_256>() {
        dispatch_gf2!(
            isa,
            eq_extend_uninit_256,
            cast_slice_mut(low),
            cast_uninit_mut(high),
            cast_val(coordinate)
        );
        return;
    }
    F::eq_extend_uninit(low, high, coordinate);
}

#[inline(always)]
pub(crate) fn add_scaled_slice<F: Field>(isa: Isa, dst: &mut [F], src: &[F], scale: F) {
    if is_same::<F, Gf2_128>() {
        dispatch_gf2!(isa, add_scaled_slice_128, cast_slice_mut(dst), cast_slice(src), cast_val(scale));
        return;
    }
    if is_same::<F, Gf2_256>() {
        dispatch_gf2!(isa, add_scaled_slice_256, cast_slice_mut(dst), cast_slice(src), cast_val(scale));
        return;
    }
    F::add_scaled_slice(dst, src, scale);
}

#[inline(always)]
pub(crate) fn scale_slice<F: Field>(isa: Isa, dst: &mut [F], scale: F) {
    if is_same::<F, Gf2_128>() {
        dispatch_gf2!(isa, scale_slice_128, cast_slice_mut(dst), cast_val(scale));
        return;
    }
    if is_same::<F, Gf2_256>() {
        dispatch_gf2!(isa, scale_slice_256, cast_slice_mut(dst), cast_val(scale));
        return;
    }
    F::scale_slice(dst, scale);
}

#[inline(always)]
pub(crate) fn scale_to_uninit<F: Field>(isa: Isa, dst: &mut [MaybeUninit<F>], src: &[F], scale: F) {
    if is_same::<F, Gf2_128>() {
        dispatch_gf2!(isa, scale_to_uninit_128, cast_uninit_mut(dst), cast_slice(src), cast_val(scale));
        return;
    }
    if is_same::<F, Gf2_256>() {
        dispatch_gf2!(isa, scale_to_uninit_256, cast_uninit_mut(dst), cast_slice(src), cast_val(scale));
        return;
    }
    F::scale_to_uninit(dst, src, scale);
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn add_scaled_4_slice<F: Field>(
    isa: Isa,
    dst: &mut [F],
    s0: &[F],
    w0: F,
    s1: &[F],
    w1: F,
    s2: &[F],
    w2: F,
    s3: &[F],
    w3: F,
) {
    if is_same::<F, Gf2_128>() {
        dispatch_gf2!(
            isa,
            add_scaled_4_slice_128,
            cast_slice_mut(dst),
            cast_slice(s0),
            cast_val(w0),
            cast_slice(s1),
            cast_val(w1),
            cast_slice(s2),
            cast_val(w2),
            cast_slice(s3),
            cast_val(w3)
        );
        return;
    }
    if is_same::<F, Gf2_256>() {
        dispatch_gf2!(
            isa,
            add_scaled_4_slice_256,
            cast_slice_mut(dst),
            cast_slice(s0),
            cast_val(w0),
            cast_slice(s1),
            cast_val(w1),
            cast_slice(s2),
            cast_val(w2),
            cast_slice(s3),
            cast_val(w3)
        );
        return;
    }
    F::add_scaled_4_slice(dst, s0, w0, s1, w1, s2, w2, s3, w3);
}

#[inline(always)]
pub(crate) fn eval_horner_slice<F: Field>(isa: Isa, coefficients: &[F], x: F) -> F {
    if is_same::<F, Gf2_128>() {
        let x128: Gf2_128 = cast_val(x);
        return cast_val(dispatch_gf2!(isa, eval_horner_base_128, cast_slice(coefficients), x128.0));
    }
    if is_same::<F, Gf2_256>() {
        return cast_val(dispatch_gf2!(isa, eval_horner_slice_256, cast_slice(coefficients), cast_val(x)));
    }
    F::eval_horner_slice(coefficients, x)
}

#[inline(always)]
pub(crate) fn add_powers_slice<F: Field>(isa: Isa, target: &mut [F], x: F, scale: F) {
    let _ = add_powers_slice_next(isa, target, x, scale);
}

#[inline(always)]
pub(crate) fn add_powers_slice_next<F: Field>(isa: Isa, target: &mut [F], x: F, scale: F) -> F {
    if is_same::<F, Gf2_128>() {
        return cast_val(dispatch_gf2!(
            isa,
            add_powers_slice_128,
            cast_slice_mut(target),
            cast_val(x),
            cast_val(scale)
        ));
    }
    if is_same::<F, Gf2_256>() {
        return cast_val(dispatch_gf2!(
            isa,
            add_powers_slice_256,
            cast_slice_mut(target),
            cast_val(x),
            cast_val(scale)
        ));
    }
    let mut cur = scale;
    for entry in target {
        *entry += cur;
        cur *= x;
    }
    cur
}

#[inline(always)]
pub(crate) fn xor_slice<F: Field>(isa: Isa, dst: &mut [F], src: &[F]) {
    if is_same::<F, Gf2_128>() {
        dispatch_gf2!(isa, xor_slice_128, cast_slice_mut(dst), cast_slice(src));
        return;
    }
    if is_same::<F, Gf2_256>() {
        dispatch_gf2!(isa, xor_slice_256, cast_slice_mut(dst), cast_slice(src));
        return;
    }
    F::xor_slice(dst, src);
}

#[inline(always)]
pub(crate) fn eval_horner_base<F: BinaryField>(isa: Isa, coefficients: &[F], x: u128) -> F {
    if is_same::<F, Gf2_128>() {
        return cast_val(dispatch_gf2!(isa, eval_horner_base_128, cast_slice(coefficients), x));
    }
    if is_same::<F, Gf2_256>() {
        return cast_val(dispatch_gf2!(isa, eval_horner_base_256, cast_slice(coefficients), x));
    }
    generic::eval_horner_base(coefficients, x)
}

#[inline(always)]
pub(crate) fn butterfly_slice<F: BinaryField>(isa: Isa, low: &mut [F], high: &mut [F], twiddle: u128) {
    if is_same::<F, Gf2_128>() {
        dispatch_gf2!(isa, butterfly_slice_128, cast_slice_mut(low), cast_slice_mut(high), twiddle);
        return;
    }
    if is_same::<F, Gf2_256>() {
        dispatch_gf2!(isa, butterfly_slice_256, cast_slice_mut(low), cast_slice_mut(high), twiddle);
        return;
    }
    generic::butterfly_slice(low, high, twiddle);
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn butterfly_radix4<F: BinaryField>(
    isa: Isa,
    v0: &mut [F],
    v1: &mut [F],
    v2: &mut [F],
    v3: &mut [F],
    w: u128,
    w0: u128,
    w1: u128,
) {
    if is_same::<F, Gf2_128>() {
        dispatch_gf2!(
            isa,
            butterfly_radix4_128,
            cast_slice_mut(v0),
            cast_slice_mut(v1),
            cast_slice_mut(v2),
            cast_slice_mut(v3),
            w,
            w0,
            w1
        );
        return;
    }
    if is_same::<F, Gf2_256>() {
        dispatch_gf2!(
            isa,
            butterfly_radix4_256,
            cast_slice_mut(v0),
            cast_slice_mut(v1),
            cast_slice_mut(v2),
            cast_slice_mut(v3),
            w,
            w0,
            w1
        );
        return;
    }
    generic::butterfly_radix4(v0, v1, v2, v3, w, w0, w1);
}

#[inline(always)]
pub(crate) fn butterfly_radix8_steps<F: BinaryField>(
    isa: Isa,
    values: &mut [F],
    base4: u128,
    base2: u128,
    base1: u128,
    steps: &[[(u128, u128); 16]; 3],
) {
    if is_same::<F, Gf2_128>() {
        dispatch_gf2!(isa, butterfly_radix8_steps_128, cast_slice_mut(values), base4, base2, base1, steps);
        return;
    }
    if is_same::<F, Gf2_256>() {
        dispatch_gf2!(isa, butterfly_radix8_steps_256, cast_slice_mut(values), base4, base2, base1, steps);
        return;
    }
    generic::radix8_steps::<F, false>(values, base4, base2, base1, steps);
}

#[inline(always)]
pub(crate) fn butterfly_radix8_stride8<F: BinaryField>(
    isa: Isa,
    values: &mut [F],
    base4: u128,
    base2: u128,
    base1: u128,
    steps: &[[(u128, u128); 16]; 3],
) {
    if is_same::<F, Gf2_128>() {
        dispatch_gf2!(isa, butterfly_radix8_stride8_128, cast_slice_mut(values), base4, base2, base1, steps);
        return;
    }
    if is_same::<F, Gf2_256>() {
        dispatch_gf2!(isa, butterfly_radix8_stride8_256, cast_slice_mut(values), base4, base2, base1, steps);
        return;
    }
    generic::radix8_stride8::<F, false>(values, base4, base2, base1, steps);
}

#[inline(always)]
pub(crate) fn butterfly_radix8_octants<F: BinaryField>(
    isa: Isa,
    octants: [&mut [F]; 8],
    w4: u128,
    w2: [u128; 2],
    w1: [u128; 4],
) {
    if is_same::<F, Gf2_128>() {
        dispatch_gf2!(isa, butterfly_radix8_octants_128, cast_array8_mut(octants), w4, w2, w1);
        return;
    }
    if is_same::<F, Gf2_256>() {
        dispatch_gf2!(isa, butterfly_radix8_octants_256, cast_array8_mut(octants), w4, w2, w1);
        return;
    }
    generic::butterfly_radix8_octants(octants, w4, w2, w1);
}

#[inline(always)]
pub(crate) fn butterfly_radix8_outer<F: BinaryField>(
    isa: Isa,
    values: &mut [F],
    w4: u128,
    w2_0: u128,
    w2_1: u128,
    w1: [u128; 4],
) {
    if is_same::<F, Gf2_128>() {
        dispatch_gf2!(isa, butterfly_radix8_outer_128, cast_slice_mut(values), w4, w2_0, w2_1, w1);
        return;
    }
    if is_same::<F, Gf2_256>() {
        dispatch_gf2!(isa, butterfly_radix8_outer_256, cast_slice_mut(values), w4, w2_0, w2_1, w1);
        return;
    }
    generic::butterfly_radix8_outer(values, w4, w2_0, w2_1, w1);
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn copy_radix8_strided_uninit<F: BinaryField>(
    isa: Isa,
    src: &[F],
    src_stride: usize,
    dst: &mut [MaybeUninit<F>],
    dst_stride: usize,
    len: usize,
    tw: &[(u128, u128); 5],
    zero_prefix: bool,
) {
    if is_same::<F, Gf2_128>() {
        dispatch_gf2!(
            isa,
            copy_radix8_strided_uninit_128,
            cast_slice(src),
            src_stride,
            cast_uninit_mut(dst),
            dst_stride,
            len,
            tw,
            zero_prefix
        );
        return;
    }
    if is_same::<F, Gf2_256>() {
        dispatch_gf2!(
            isa,
            copy_radix8_strided_uninit_256,
            cast_slice(src),
            src_stride,
            cast_uninit_mut(dst),
            dst_stride,
            len,
            tw,
            zero_prefix
        );
        return;
    }
    generic::copy_radix8_strided_uninit(src, src_stride, dst, dst_stride, len, tw);
}

#[inline(always)]
pub(crate) fn copy_radix8_from_strided_uninit<F: BinaryField>(
    isa: Isa,
    src: &[F],
    src_stride: usize,
    dst: [&mut [MaybeUninit<F>]; 8],
    tw: &[(u128, u128); 5],
    zero_prefix: bool,
) {
    if is_same::<F, Gf2_128>() {
        dispatch_gf2!(
            isa,
            copy_radix8_from_strided_uninit_128,
            cast_slice(src),
            src_stride,
            cast_array8_uninit_mut(dst),
            tw,
            zero_prefix
        );
        return;
    }
    if is_same::<F, Gf2_256>() {
        dispatch_gf2!(
            isa,
            copy_radix8_from_strided_uninit_256,
            cast_slice(src),
            src_stride,
            cast_array8_uninit_mut(dst),
            tw,
            zero_prefix
        );
        return;
    }
    generic::copy_radix8_from_strided_uninit(src, src_stride, dst, tw);
}

#[inline(always)]
pub(crate) fn copy_radix8_to_strided_uninit<F: BinaryField>(
    isa: Isa,
    src: [&[F]; 8],
    dst: &mut [MaybeUninit<F>],
    dst_stride: usize,
    tw: &[(u128, u128); 5],
    zero_prefix: bool,
) {
    if is_same::<F, Gf2_128>() {
        dispatch_gf2!(
            isa,
            copy_radix8_to_strided_uninit_128,
            cast_array8_ref(src),
            cast_uninit_mut(dst),
            dst_stride,
            tw,
            zero_prefix
        );
        return;
    }
    if is_same::<F, Gf2_256>() {
        dispatch_gf2!(
            isa,
            copy_radix8_to_strided_uninit_256,
            cast_array8_ref(src),
            cast_uninit_mut(dst),
            dst_stride,
            tw,
            zero_prefix
        );
        return;
    }
    generic::copy_radix8_to_strided_uninit(src, dst, dst_stride, tw);
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn copy_half_radix8_octants_uninit<F: BinaryField>(
    isa: Isa,
    novel_low: [&[F]; 8],
    novel_high: [&[F]; 8],
    dst: &mut [&mut [MaybeUninit<F>]],
    w_eff: u128,
    w4: u128,
    w2: [u128; 2],
    w1: [u128; 4],
) {
    if is_same::<F, Gf2_128>() {
        dispatch_gf2!(
            isa,
            copy_half_radix8_octants_uninit_128,
            cast_array8_ref(novel_low),
            cast_array8_ref(novel_high),
            cast_slice_of_uninit_mut(dst),
            w_eff,
            w4,
            w2,
            w1
        );
        return;
    }
    if is_same::<F, Gf2_256>() {
        dispatch_gf2!(
            isa,
            copy_half_radix8_octants_uninit_256,
            cast_array8_ref(novel_low),
            cast_array8_ref(novel_high),
            cast_slice_of_uninit_mut(dst),
            w_eff,
            w4,
            w2,
            w1
        );
        return;
    }
    generic::copy_half_radix8_octants_uninit(novel_low, novel_high, dst, w_eff, w4, w2, w1);
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn copy_half_radix8_partial_uninit<F: BinaryField>(
    isa: Isa,
    novel_low: &[F],
    novel_high: &[F],
    dst: &mut [MaybeUninit<F>],
    octants: usize,
    w_eff: u128,
    w4: u128,
    w2: [u128; 2],
    w1: [u128; 4],
) {
    if is_same::<F, Gf2_128>() {
        dispatch_gf2!(
            isa,
            copy_half_radix8_partial_uninit_128,
            cast_slice(novel_low),
            cast_slice(novel_high),
            cast_uninit_mut(dst),
            octants,
            w_eff,
            w4,
            w2,
            w1
        );
        return;
    }
    if is_same::<F, Gf2_256>() {
        dispatch_gf2!(
            isa,
            copy_half_radix8_partial_uninit_256,
            cast_slice(novel_low),
            cast_slice(novel_high),
            cast_uninit_mut(dst),
            octants,
            w_eff,
            w4,
            w2,
            w1
        );
        return;
    }
    generic::copy_half_radix8_partial_uninit(novel_low, novel_high, dst, octants, w_eff, w4, w2, w1);
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn copy_half_radix4_uninit<F: BinaryField>(
    isa: Isa,
    novel_low: &[F],
    novel_high: &[F],
    dst: &mut [MaybeUninit<F>],
    w_eff: u128,
    w: u128,
    w0: u128,
    w1: u128,
) {
    if is_same::<F, Gf2_128>() {
        dispatch_gf2!(
            isa,
            copy_half_radix4_uninit_128,
            cast_slice(novel_low),
            cast_slice(novel_high),
            cast_uninit_mut(dst),
            w_eff,
            w,
            w0,
            w1
        );
        return;
    }
    if is_same::<F, Gf2_256>() {
        dispatch_gf2!(
            isa,
            copy_half_radix4_uninit_256,
            cast_slice(novel_low),
            cast_slice(novel_high),
            cast_uninit_mut(dst),
            w_eff,
            w,
            w0,
            w1
        );
        return;
    }
    generic::copy_half_radix4_uninit(novel_low, novel_high, dst, w_eff, w, w0, w1);
}

#[inline(always)]
pub(crate) fn copy_half_uninit<F: BinaryField>(
    isa: Isa,
    novel_low: &[F],
    novel_high: &[F],
    dst: &mut [MaybeUninit<F>],
    w_eff: u128,
) {
    if is_same::<F, Gf2_128>() {
        dispatch_gf2!(
            isa,
            copy_half_uninit_128,
            cast_slice(novel_low),
            cast_slice(novel_high),
            cast_uninit_mut(dst),
            w_eff
        );
        return;
    }
    if is_same::<F, Gf2_256>() {
        dispatch_gf2!(
            isa,
            copy_half_uninit_256,
            cast_slice(novel_low),
            cast_slice(novel_high),
            cast_uninit_mut(dst),
            w_eff
        );
        return;
    }
    generic::copy_half_uninit(novel_low, novel_high, dst, w_eff);
}

#[inline(always)]
pub(crate) fn transpose_butterfly_slice<F: BinaryField>(
    isa: Isa,
    low: &mut [F],
    high: &mut [F],
    twiddle: u128,
) {
    if is_same::<F, Gf2_128>() {
        dispatch_gf2!(isa, transpose_butterfly_slice_128, cast_slice_mut(low), cast_slice_mut(high), twiddle);
        return;
    }
    if is_same::<F, Gf2_256>() {
        dispatch_gf2!(isa, transpose_butterfly_slice_256, cast_slice_mut(low), cast_slice_mut(high), twiddle);
        return;
    }
    generic::transpose_butterfly_slice(low, high, twiddle);
}

#[inline(always)]
pub(crate) fn transpose_from_low<F: BinaryField>(isa: Isa, low: &[F], high: &mut [F], twiddle: u128) {
    if is_same::<F, Gf2_128>() {
        dispatch_gf2!(isa, transpose_from_low_128, cast_slice(low), cast_slice_mut(high), twiddle);
        return;
    }
    if is_same::<F, Gf2_256>() {
        dispatch_gf2!(isa, transpose_from_low_256, cast_slice(low), cast_slice_mut(high), twiddle);
        return;
    }
    generic::transpose_from_low(low, high, twiddle);
}

#[inline(always)]
pub(crate) fn transpose_from_high<F: BinaryField>(isa: Isa, low: &mut [F], high: &mut [F], twiddle: u128) {
    if is_same::<F, Gf2_128>() {
        dispatch_gf2!(isa, transpose_from_high_128, cast_slice_mut(low), cast_slice_mut(high), twiddle);
        return;
    }
    if is_same::<F, Gf2_256>() {
        dispatch_gf2!(isa, transpose_from_high_256, cast_slice_mut(low), cast_slice_mut(high), twiddle);
        return;
    }
    generic::transpose_from_high(low, high, twiddle);
}

#[inline(always)]
pub(crate) fn transpose_radix8_steps<F: BinaryField>(
    isa: Isa,
    values: &mut [F],
    base4: u128,
    base2: u128,
    base1: u128,
    steps: &[[(u128, u128); 16]; 3],
) {
    if is_same::<F, Gf2_128>() {
        dispatch_gf2!(isa, transpose_radix8_steps_128, cast_slice_mut(values), base4, base2, base1, steps);
        return;
    }
    if is_same::<F, Gf2_256>() {
        dispatch_gf2!(isa, transpose_radix8_steps_256, cast_slice_mut(values), base4, base2, base1, steps);
        return;
    }
    generic::radix8_steps::<F, true>(values, base4, base2, base1, steps);
}

#[inline(always)]
pub(crate) fn transpose_radix8_stride8<F: BinaryField>(
    isa: Isa,
    values: &mut [F],
    base4: u128,
    base2: u128,
    base1: u128,
    steps: &[[(u128, u128); 16]; 3],
) {
    if is_same::<F, Gf2_128>() {
        dispatch_gf2!(isa, transpose_radix8_stride8_128, cast_slice_mut(values), base4, base2, base1, steps);
        return;
    }
    if is_same::<F, Gf2_256>() {
        dispatch_gf2!(isa, transpose_radix8_stride8_256, cast_slice_mut(values), base4, base2, base1, steps);
        return;
    }
    generic::radix8_stride8::<F, true>(values, base4, base2, base1, steps);
}

#[inline(always)]
pub(crate) fn transpose_radix8_outer<F: BinaryField>(
    isa: Isa,
    values: &mut [F],
    w4: u128,
    w2: [u128; 2],
    w1: [u128; 4],
) {
    if is_same::<F, Gf2_128>() {
        dispatch_gf2!(isa, transpose_radix8_outer_128, cast_slice_mut(values), w4, w2, w1);
        return;
    }
    if is_same::<F, Gf2_256>() {
        dispatch_gf2!(isa, transpose_radix8_outer_256, cast_slice_mut(values), w4, w2, w1);
        return;
    }
    generic::transpose_radix8_outer(values, w4, w2, w1);
}
