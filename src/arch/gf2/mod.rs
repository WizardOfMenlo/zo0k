#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
pub(crate) mod aarch64;
pub(crate) mod generic;
mod isa_macro;
pub(crate) mod kernels_128;
pub(crate) mod kernels_256;
pub(crate) mod lane128;
pub(crate) mod portable;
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

#[inline(always)]
pub(crate) fn mul_128_scalar(a: u128, b: u128) -> u128 {
    #[cfg(all(
        target_arch = "aarch64",
        target_endian = "little",
        target_feature = "neon",
        target_feature = "aes",
        target_feature = "sha3"
    ))]
    {
        unsafe { lane128::mul_128::<aarch64::NeonAesSha3Lane>(a, b) }
    }
    #[cfg(all(
        target_arch = "aarch64",
        target_endian = "little",
        target_feature = "neon",
        target_feature = "aes",
        not(target_feature = "sha3")
    ))]
    {
        unsafe { lane128::mul_128::<aarch64::NeonAesLane>(a, b) }
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq"))]
    {
        unsafe { lane128::mul_128::<x86_64::SsePclmulLane>(a, b) }
    }
    #[cfg(not(any(
        all(
            target_arch = "aarch64",
            target_endian = "little",
            target_feature = "neon",
            target_feature = "aes"
        ),
        all(target_arch = "x86_64", target_feature = "pclmulqdq"),
    )))]
    {
        unsafe { lane128::mul_128::<portable::PortableLane>(a, b) }
    }
}

#[inline(always)]
pub(crate) fn square_128_scalar(a: u128) -> u128 {
    #[cfg(all(
        target_arch = "aarch64",
        target_endian = "little",
        target_feature = "neon",
        target_feature = "aes",
        target_feature = "sha3"
    ))]
    {
        unsafe { lane128::square_128::<aarch64::NeonAesSha3Lane>(a) }
    }
    #[cfg(all(
        target_arch = "aarch64",
        target_endian = "little",
        target_feature = "neon",
        target_feature = "aes",
        not(target_feature = "sha3")
    ))]
    {
        unsafe { lane128::square_128::<aarch64::NeonAesLane>(a) }
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq"))]
    {
        unsafe { lane128::square_128::<x86_64::SsePclmulLane>(a) }
    }
    #[cfg(not(any(
        all(
            target_arch = "aarch64",
            target_endian = "little",
            target_feature = "neon",
            target_feature = "aes"
        ),
        all(target_arch = "x86_64", target_feature = "pclmulqdq"),
    )))]
    {
        unsafe { lane128::square_128::<portable::PortableLane>(a) }
    }
}

#[inline(always)]
pub(crate) fn mul_256_scalar(lhs: Gf2_256, rhs: Gf2_256) -> Gf2_256 {
    #[cfg(all(
        target_arch = "aarch64",
        target_endian = "little",
        target_feature = "neon",
        target_feature = "aes",
        target_feature = "sha3"
    ))]
    {
        unsafe { lane128::mul_256::<aarch64::NeonAesSha3Lane>(lhs, rhs) }
    }
    #[cfg(all(
        target_arch = "aarch64",
        target_endian = "little",
        target_feature = "neon",
        target_feature = "aes",
        not(target_feature = "sha3")
    ))]
    {
        unsafe { lane128::mul_256::<aarch64::NeonAesLane>(lhs, rhs) }
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq"))]
    {
        unsafe { lane128::mul_256::<x86_64::SsePclmulLane>(lhs, rhs) }
    }
    #[cfg(not(any(
        all(
            target_arch = "aarch64",
            target_endian = "little",
            target_feature = "neon",
            target_feature = "aes"
        ),
        all(target_arch = "x86_64", target_feature = "pclmulqdq"),
    )))]
    {
        unsafe { lane128::mul_256::<portable::PortableLane>(lhs, rhs) }
    }
}

#[inline(always)]
pub(crate) fn square_256_scalar(x: Gf2_256) -> Gf2_256 {
    #[cfg(all(
        target_arch = "aarch64",
        target_endian = "little",
        target_feature = "neon",
        target_feature = "aes",
        target_feature = "sha3"
    ))]
    {
        unsafe { lane128::square_256::<aarch64::NeonAesSha3Lane>(x) }
    }
    #[cfg(all(
        target_arch = "aarch64",
        target_endian = "little",
        target_feature = "neon",
        target_feature = "aes",
        not(target_feature = "sha3")
    ))]
    {
        unsafe { lane128::square_256::<aarch64::NeonAesLane>(x) }
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq"))]
    {
        unsafe { lane128::square_256::<x86_64::SsePclmulLane>(x) }
    }
    #[cfg(not(any(
        all(
            target_arch = "aarch64",
            target_endian = "little",
            target_feature = "neon",
            target_feature = "aes"
        ),
        all(target_arch = "x86_64", target_feature = "pclmulqdq"),
    )))]
    {
        unsafe { lane128::square_256::<portable::PortableLane>(x) }
    }
}

#[inline(always)]
pub(crate) fn mul_base_256_scalar(x: Gf2_256, w: u128) -> Gf2_256 {
    #[cfg(all(
        target_arch = "aarch64",
        target_endian = "little",
        target_feature = "neon",
        target_feature = "aes",
        target_feature = "sha3"
    ))]
    {
        unsafe { lane128::mul_base_256::<aarch64::NeonAesSha3Lane>(x, w) }
    }
    #[cfg(all(
        target_arch = "aarch64",
        target_endian = "little",
        target_feature = "neon",
        target_feature = "aes",
        not(target_feature = "sha3")
    ))]
    {
        unsafe { lane128::mul_base_256::<aarch64::NeonAesLane>(x, w) }
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq"))]
    {
        unsafe { lane128::mul_base_256::<x86_64::SsePclmulLane>(x, w) }
    }
    #[cfg(not(any(
        all(
            target_arch = "aarch64",
            target_endian = "little",
            target_feature = "neon",
            target_feature = "aes"
        ),
        all(target_arch = "x86_64", target_feature = "pclmulqdq"),
    )))]
    {
        unsafe { lane128::mul_base_256::<portable::PortableLane>(x, w) }
    }
}

macro_rules! dispatch_gf2 {
    ($isa:expr, $fn_name:ident $(, $arg:expr)*) => {{
        let isa: Isa = $isa;
        assert!(isa.is_supported());
        match isa {
            #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
            Isa::NeonAesSha3 => unsafe { aarch64::sha3::$fn_name($($arg),*) },
            #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
            Isa::NeonAes => unsafe { aarch64::aes::$fn_name($($arg),*) },
            #[cfg(target_arch = "x86_64")]
            Isa::SsePclmul | Isa::Avx2Pclmul | Isa::Avx2Vpclmul | Isa::Avx512Vpclmul => unsafe {
                x86_64::sse::$fn_name($($arg),*)
            },
            _ => unsafe { portable::$fn_name($($arg),*) },
        }
    }};
}

pub(crate) mod gf2_128 {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    use super::aarch64;
    use super::portable;
    #[cfg(target_arch = "x86_64")]
    use super::x86_64;
    use crate::arch::Isa;
    use crate::field::Gf2_128;
    use std::mem::MaybeUninit;

    #[inline(always)]
    pub(crate) fn inner_product(isa: Isa, a: &[Gf2_128], b: &[Gf2_128]) -> Gf2_128 {
        dispatch_gf2!(isa, inner_product_128, a, b)
    }

    #[inline(always)]
    pub(crate) fn round_coefficients(
        isa: Isa,
        a_low: &[Gf2_128],
        a_high: &[Gf2_128],
        b_low: &[Gf2_128],
        b_high: &[Gf2_128],
    ) -> (Gf2_128, Gf2_128) {
        dispatch_gf2!(isa, round_coefficients_128, a_low, a_high, b_low, b_high)
    }

    #[inline(always)]
    pub(crate) fn fold_slice(isa: Isa, low: &mut [Gf2_128], high: &[Gf2_128], challenge: Gf2_128) {
        dispatch_gf2!(isa, fold_slice_128, low, high, challenge)
    }

    #[inline(always)]
    pub(crate) fn eq_extend_uninit(
        isa: Isa,
        low: &mut [Gf2_128],
        high: &mut [MaybeUninit<Gf2_128>],
        coordinate: Gf2_128,
    ) {
        dispatch_gf2!(isa, eq_extend_uninit_128, low, high, coordinate)
    }

    #[inline(always)]
    pub(crate) fn add_scaled_slice(isa: Isa, dst: &mut [Gf2_128], src: &[Gf2_128], scale: Gf2_128) {
        dispatch_gf2!(isa, add_scaled_slice_128, dst, src, scale)
    }

    #[inline(always)]
    pub(crate) fn scale_slice(isa: Isa, dst: &mut [Gf2_128], scale: Gf2_128) {
        dispatch_gf2!(isa, scale_slice_128, dst, scale)
    }

    #[inline(always)]
    pub(crate) fn scale_to_uninit(
        isa: Isa,
        dst: &mut [MaybeUninit<Gf2_128>],
        src: &[Gf2_128],
        scale: Gf2_128,
    ) {
        dispatch_gf2!(isa, scale_to_uninit_128, dst, src, scale)
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn add_scaled_4_slice(
        isa: Isa,
        dst: &mut [Gf2_128],
        s0: &[Gf2_128],
        w0: Gf2_128,
        s1: &[Gf2_128],
        w1: Gf2_128,
        s2: &[Gf2_128],
        w2: Gf2_128,
        s3: &[Gf2_128],
        w3: Gf2_128,
    ) {
        dispatch_gf2!(isa, add_scaled_4_slice_128, dst, s0, w0, s1, w1, s2, w2, s3, w3)
    }

    #[inline(always)]
    pub(crate) fn eval_horner_base(isa: Isa, coefficients: &[Gf2_128], x: u128) -> Gf2_128 {
        dispatch_gf2!(isa, eval_horner_base_128, coefficients, x)
    }

    #[inline(always)]
    pub(crate) fn add_powers_slice(isa: Isa, target: &mut [Gf2_128], x: Gf2_128, scale: Gf2_128) {
        dispatch_gf2!(isa, add_powers_slice_128, target, x, scale)
    }

    #[inline(always)]
    pub(crate) fn xor_slice(isa: Isa, dst: &mut [Gf2_128], src: &[Gf2_128]) {
        dispatch_gf2!(isa, xor_slice_128, dst, src)
    }

    #[inline(always)]
    pub(crate) fn butterfly_slice(isa: Isa, low: &mut [Gf2_128], high: &mut [Gf2_128], twiddle: u128) {
        dispatch_gf2!(isa, butterfly_slice_128, low, high, twiddle)
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn butterfly_radix4(
        isa: Isa,
        v0: &mut [Gf2_128],
        v1: &mut [Gf2_128],
        v2: &mut [Gf2_128],
        v3: &mut [Gf2_128],
        w: u128,
        w0: u128,
        w1: u128,
    ) {
        dispatch_gf2!(isa, butterfly_radix4_128, v0, v1, v2, v3, w, w0, w1)
    }

    #[inline(always)]
    pub(crate) fn butterfly_radix8_steps(
        isa: Isa,
        values: &mut [Gf2_128],
        base4: u128,
        base2: u128,
        base1: u128,
        steps: &[[(u128, u128); 16]; 3],
    ) {
        dispatch_gf2!(isa, butterfly_radix8_steps_128, values, base4, base2, base1, steps)
    }

    #[inline(always)]
    pub(crate) fn butterfly_radix8_stride8(
        isa: Isa,
        values: &mut [Gf2_128],
        base4: u128,
        base2: u128,
        base1: u128,
        steps: &[[(u128, u128); 16]; 3],
    ) {
        dispatch_gf2!(isa, butterfly_radix8_stride8_128, values, base4, base2, base1, steps)
    }

    #[inline(always)]
    pub(crate) fn butterfly_radix8_octants(
        isa: Isa,
        octants: [&mut [Gf2_128]; 8],
        w4: u128,
        w2: [u128; 2],
        w1: [u128; 4],
    ) {
        dispatch_gf2!(isa, butterfly_radix8_octants_128, octants, w4, w2, w1)
    }

    #[inline(always)]
    pub(crate) fn butterfly_radix8_outer(
        isa: Isa,
        values: &mut [Gf2_128],
        w4: u128,
        w2_0: u128,
        w2_1: u128,
        w1: [u128; 4],
    ) {
        dispatch_gf2!(isa, butterfly_radix8_outer_128, values, w4, w2_0, w2_1, w1)
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn copy_radix8_strided_uninit(
        isa: Isa,
        src: &[Gf2_128],
        src_stride: usize,
        dst: &mut [MaybeUninit<Gf2_128>],
        dst_stride: usize,
        len: usize,
        tw: &[(u128, u128); 5],
        zero_prefix: bool,
    ) {
        dispatch_gf2!(
            isa,
            copy_radix8_strided_uninit_128,
            src,
            src_stride,
            dst,
            dst_stride,
            len,
            tw,
            zero_prefix
        )
    }

    #[inline(always)]
    pub(crate) fn copy_radix8_from_strided_uninit(
        isa: Isa,
        src: &[Gf2_128],
        src_stride: usize,
        dst: [&mut [MaybeUninit<Gf2_128>]; 8],
        tw: &[(u128, u128); 5],
        zero_prefix: bool,
    ) {
        dispatch_gf2!(isa, copy_radix8_from_strided_uninit_128, src, src_stride, dst, tw, zero_prefix)
    }

    #[inline(always)]
    pub(crate) fn copy_radix8_to_strided_uninit(
        isa: Isa,
        src: [&[Gf2_128]; 8],
        dst: &mut [MaybeUninit<Gf2_128>],
        dst_stride: usize,
        tw: &[(u128, u128); 5],
        zero_prefix: bool,
    ) {
        dispatch_gf2!(isa, copy_radix8_to_strided_uninit_128, src, dst, dst_stride, tw, zero_prefix)
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn copy_half_radix8_octants_uninit(
        isa: Isa,
        novel_low: [&[Gf2_128]; 8],
        novel_high: [&[Gf2_128]; 8],
        dst: &mut [&mut [MaybeUninit<Gf2_128>]],
        w_eff: u128,
        w4: u128,
        w2: [u128; 2],
        w1: [u128; 4],
    ) {
        dispatch_gf2!(isa, copy_half_radix8_octants_uninit_128, novel_low, novel_high, dst, w_eff, w4, w2, w1)
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn copy_half_radix8_partial_uninit(
        isa: Isa,
        novel_low: &[Gf2_128],
        novel_high: &[Gf2_128],
        dst: &mut [MaybeUninit<Gf2_128>],
        octants: usize,
        w_eff: u128,
        w4: u128,
        w2: [u128; 2],
        w1: [u128; 4],
    ) {
        dispatch_gf2!(
            isa,
            copy_half_radix8_partial_uninit_128,
            novel_low,
            novel_high,
            dst,
            octants,
            w_eff,
            w4,
            w2,
            w1
        )
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn copy_half_radix4_uninit(
        isa: Isa,
        novel_low: &[Gf2_128],
        novel_high: &[Gf2_128],
        dst: &mut [MaybeUninit<Gf2_128>],
        w_eff: u128,
        w: u128,
        w0: u128,
        w1: u128,
    ) {
        dispatch_gf2!(isa, copy_half_radix4_uninit_128, novel_low, novel_high, dst, w_eff, w, w0, w1)
    }

    #[inline(always)]
    pub(crate) fn copy_half_uninit(
        isa: Isa,
        novel_low: &[Gf2_128],
        novel_high: &[Gf2_128],
        dst: &mut [MaybeUninit<Gf2_128>],
        w_eff: u128,
    ) {
        dispatch_gf2!(isa, copy_half_uninit_128, novel_low, novel_high, dst, w_eff)
    }

    #[inline(always)]
    pub(crate) fn transpose_butterfly_slice(
        isa: Isa,
        low: &mut [Gf2_128],
        high: &mut [Gf2_128],
        twiddle: u128,
    ) {
        dispatch_gf2!(isa, transpose_butterfly_slice_128, low, high, twiddle)
    }

    #[inline(always)]
    pub(crate) fn transpose_from_low(isa: Isa, low: &[Gf2_128], high: &mut [Gf2_128], twiddle: u128) {
        dispatch_gf2!(isa, transpose_from_low_128, low, high, twiddle)
    }

    #[inline(always)]
    pub(crate) fn transpose_from_high(isa: Isa, low: &mut [Gf2_128], high: &mut [Gf2_128], twiddle: u128) {
        dispatch_gf2!(isa, transpose_from_high_128, low, high, twiddle)
    }

    #[inline(always)]
    pub(crate) fn transpose_radix8_steps(
        isa: Isa,
        values: &mut [Gf2_128],
        base4: u128,
        base2: u128,
        base1: u128,
        steps: &[[(u128, u128); 16]; 3],
    ) {
        dispatch_gf2!(isa, transpose_radix8_steps_128, values, base4, base2, base1, steps)
    }

    #[inline(always)]
    pub(crate) fn transpose_radix8_stride8(
        isa: Isa,
        values: &mut [Gf2_128],
        base4: u128,
        base2: u128,
        base1: u128,
        steps: &[[(u128, u128); 16]; 3],
    ) {
        dispatch_gf2!(isa, transpose_radix8_stride8_128, values, base4, base2, base1, steps)
    }

    #[inline(always)]
    pub(crate) fn transpose_radix8_outer(
        isa: Isa,
        values: &mut [Gf2_128],
        w4: u128,
        w2: [u128; 2],
        w1: [u128; 4],
    ) {
        dispatch_gf2!(isa, transpose_radix8_outer_128, values, w4, w2, w1)
    }
}

pub(crate) mod gf2_256 {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    use super::aarch64;
    use super::portable;
    #[cfg(target_arch = "x86_64")]
    use super::x86_64;
    use crate::arch::Isa;
    use crate::field::Gf2_256;
    use std::mem::MaybeUninit;

    #[inline(always)]
    pub(crate) fn inner_product(isa: Isa, a: &[Gf2_256], b: &[Gf2_256]) -> Gf2_256 {
        dispatch_gf2!(isa, inner_product_256, a, b)
    }

    #[inline(always)]
    pub(crate) fn round_coefficients(
        isa: Isa,
        a_low: &[Gf2_256],
        a_high: &[Gf2_256],
        b_low: &[Gf2_256],
        b_high: &[Gf2_256],
    ) -> (Gf2_256, Gf2_256) {
        dispatch_gf2!(isa, round_coefficients_256, a_low, a_high, b_low, b_high)
    }

    #[inline(always)]
    pub(crate) fn fold_slice(isa: Isa, low: &mut [Gf2_256], high: &[Gf2_256], challenge: Gf2_256) {
        dispatch_gf2!(isa, fold_slice_256, low, high, challenge)
    }

    #[inline(always)]
    pub(crate) fn eq_extend_uninit(
        isa: Isa,
        low: &mut [Gf2_256],
        high: &mut [MaybeUninit<Gf2_256>],
        coordinate: Gf2_256,
    ) {
        dispatch_gf2!(isa, eq_extend_uninit_256, low, high, coordinate)
    }

    #[inline(always)]
    pub(crate) fn add_scaled_slice(isa: Isa, dst: &mut [Gf2_256], src: &[Gf2_256], scale: Gf2_256) {
        dispatch_gf2!(isa, add_scaled_slice_256, dst, src, scale)
    }

    #[inline(always)]
    pub(crate) fn scale_slice(isa: Isa, dst: &mut [Gf2_256], scale: Gf2_256) {
        dispatch_gf2!(isa, scale_slice_256, dst, scale)
    }

    #[inline(always)]
    pub(crate) fn scale_to_uninit(
        isa: Isa,
        dst: &mut [MaybeUninit<Gf2_256>],
        src: &[Gf2_256],
        scale: Gf2_256,
    ) {
        dispatch_gf2!(isa, scale_to_uninit_256, dst, src, scale)
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn add_scaled_4_slice(
        isa: Isa,
        dst: &mut [Gf2_256],
        s0: &[Gf2_256],
        w0: Gf2_256,
        s1: &[Gf2_256],
        w1: Gf2_256,
        s2: &[Gf2_256],
        w2: Gf2_256,
        s3: &[Gf2_256],
        w3: Gf2_256,
    ) {
        dispatch_gf2!(isa, add_scaled_4_slice_256, dst, s0, w0, s1, w1, s2, w2, s3, w3)
    }

    #[inline(always)]
    pub(crate) fn eval_horner_slice(isa: Isa, coefficients: &[Gf2_256], x: Gf2_256) -> Gf2_256 {
        dispatch_gf2!(isa, eval_horner_slice_256, coefficients, x)
    }

    #[inline(always)]
    pub(crate) fn eval_horner_base(isa: Isa, coefficients: &[Gf2_256], x: u128) -> Gf2_256 {
        dispatch_gf2!(isa, eval_horner_base_256, coefficients, x)
    }

    #[inline(always)]
    pub(crate) fn add_powers_slice(isa: Isa, target: &mut [Gf2_256], x: Gf2_256, scale: Gf2_256) {
        dispatch_gf2!(isa, add_powers_slice_256, target, x, scale)
    }

    #[inline(always)]
    pub(crate) fn xor_slice(isa: Isa, dst: &mut [Gf2_256], src: &[Gf2_256]) {
        dispatch_gf2!(isa, xor_slice_256, dst, src)
    }

    #[inline(always)]
    pub(crate) fn butterfly_slice(isa: Isa, low: &mut [Gf2_256], high: &mut [Gf2_256], twiddle: u128) {
        dispatch_gf2!(isa, butterfly_slice_256, low, high, twiddle)
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn butterfly_radix4(
        isa: Isa,
        v0: &mut [Gf2_256],
        v1: &mut [Gf2_256],
        v2: &mut [Gf2_256],
        v3: &mut [Gf2_256],
        w: u128,
        w0: u128,
        w1: u128,
    ) {
        dispatch_gf2!(isa, butterfly_radix4_256, v0, v1, v2, v3, w, w0, w1)
    }

    #[inline(always)]
    pub(crate) fn butterfly_radix8_steps(
        isa: Isa,
        values: &mut [Gf2_256],
        base4: u128,
        base2: u128,
        base1: u128,
        steps: &[[(u128, u128); 16]; 3],
    ) {
        dispatch_gf2!(isa, butterfly_radix8_steps_256, values, base4, base2, base1, steps)
    }

    #[inline(always)]
    pub(crate) fn butterfly_radix8_stride8(
        isa: Isa,
        values: &mut [Gf2_256],
        base4: u128,
        base2: u128,
        base1: u128,
        steps: &[[(u128, u128); 16]; 3],
    ) {
        dispatch_gf2!(isa, butterfly_radix8_stride8_256, values, base4, base2, base1, steps)
    }

    #[inline(always)]
    pub(crate) fn butterfly_radix8_octants(
        isa: Isa,
        octants: [&mut [Gf2_256]; 8],
        w4: u128,
        w2: [u128; 2],
        w1: [u128; 4],
    ) {
        dispatch_gf2!(isa, butterfly_radix8_octants_256, octants, w4, w2, w1)
    }

    #[inline(always)]
    pub(crate) fn butterfly_radix8_outer(
        isa: Isa,
        values: &mut [Gf2_256],
        w4: u128,
        w2_0: u128,
        w2_1: u128,
        w1: [u128; 4],
    ) {
        dispatch_gf2!(isa, butterfly_radix8_outer_256, values, w4, w2_0, w2_1, w1)
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn copy_radix8_strided_uninit(
        isa: Isa,
        src: &[Gf2_256],
        src_stride: usize,
        dst: &mut [MaybeUninit<Gf2_256>],
        dst_stride: usize,
        len: usize,
        tw: &[(u128, u128); 5],
        zero_prefix: bool,
    ) {
        dispatch_gf2!(
            isa,
            copy_radix8_strided_uninit_256,
            src,
            src_stride,
            dst,
            dst_stride,
            len,
            tw,
            zero_prefix
        )
    }

    #[inline(always)]
    pub(crate) fn copy_radix8_from_strided_uninit(
        isa: Isa,
        src: &[Gf2_256],
        src_stride: usize,
        dst: [&mut [MaybeUninit<Gf2_256>]; 8],
        tw: &[(u128, u128); 5],
        zero_prefix: bool,
    ) {
        dispatch_gf2!(isa, copy_radix8_from_strided_uninit_256, src, src_stride, dst, tw, zero_prefix)
    }

    #[inline(always)]
    pub(crate) fn copy_radix8_to_strided_uninit(
        isa: Isa,
        src: [&[Gf2_256]; 8],
        dst: &mut [MaybeUninit<Gf2_256>],
        dst_stride: usize,
        tw: &[(u128, u128); 5],
        zero_prefix: bool,
    ) {
        dispatch_gf2!(isa, copy_radix8_to_strided_uninit_256, src, dst, dst_stride, tw, zero_prefix)
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn copy_half_radix8_octants_uninit(
        isa: Isa,
        novel_low: [&[Gf2_256]; 8],
        novel_high: [&[Gf2_256]; 8],
        dst: &mut [&mut [MaybeUninit<Gf2_256>]],
        w_eff: u128,
        w4: u128,
        w2: [u128; 2],
        w1: [u128; 4],
    ) {
        dispatch_gf2!(isa, copy_half_radix8_octants_uninit_256, novel_low, novel_high, dst, w_eff, w4, w2, w1)
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn copy_half_radix8_partial_uninit(
        isa: Isa,
        novel_low: &[Gf2_256],
        novel_high: &[Gf2_256],
        dst: &mut [MaybeUninit<Gf2_256>],
        octants: usize,
        w_eff: u128,
        w4: u128,
        w2: [u128; 2],
        w1: [u128; 4],
    ) {
        dispatch_gf2!(
            isa,
            copy_half_radix8_partial_uninit_256,
            novel_low,
            novel_high,
            dst,
            octants,
            w_eff,
            w4,
            w2,
            w1
        )
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn copy_half_radix4_uninit(
        isa: Isa,
        novel_low: &[Gf2_256],
        novel_high: &[Gf2_256],
        dst: &mut [MaybeUninit<Gf2_256>],
        w_eff: u128,
        w: u128,
        w0: u128,
        w1: u128,
    ) {
        dispatch_gf2!(isa, copy_half_radix4_uninit_256, novel_low, novel_high, dst, w_eff, w, w0, w1)
    }

    #[inline(always)]
    pub(crate) fn copy_half_uninit(
        isa: Isa,
        novel_low: &[Gf2_256],
        novel_high: &[Gf2_256],
        dst: &mut [MaybeUninit<Gf2_256>],
        w_eff: u128,
    ) {
        dispatch_gf2!(isa, copy_half_uninit_256, novel_low, novel_high, dst, w_eff)
    }

    #[inline(always)]
    pub(crate) fn transpose_butterfly_slice(
        isa: Isa,
        low: &mut [Gf2_256],
        high: &mut [Gf2_256],
        twiddle: u128,
    ) {
        dispatch_gf2!(isa, transpose_butterfly_slice_256, low, high, twiddle)
    }

    #[inline(always)]
    pub(crate) fn transpose_from_low(isa: Isa, low: &[Gf2_256], high: &mut [Gf2_256], twiddle: u128) {
        dispatch_gf2!(isa, transpose_from_low_256, low, high, twiddle)
    }

    #[inline(always)]
    pub(crate) fn transpose_from_high(isa: Isa, low: &mut [Gf2_256], high: &mut [Gf2_256], twiddle: u128) {
        dispatch_gf2!(isa, transpose_from_high_256, low, high, twiddle)
    }

    #[inline(always)]
    pub(crate) fn transpose_radix8_steps(
        isa: Isa,
        values: &mut [Gf2_256],
        base4: u128,
        base2: u128,
        base1: u128,
        steps: &[[(u128, u128); 16]; 3],
    ) {
        dispatch_gf2!(isa, transpose_radix8_steps_256, values, base4, base2, base1, steps)
    }

    #[inline(always)]
    pub(crate) fn transpose_radix8_stride8(
        isa: Isa,
        values: &mut [Gf2_256],
        base4: u128,
        base2: u128,
        base1: u128,
        steps: &[[(u128, u128); 16]; 3],
    ) {
        dispatch_gf2!(isa, transpose_radix8_stride8_256, values, base4, base2, base1, steps)
    }

    #[inline(always)]
    pub(crate) fn transpose_radix8_outer(
        isa: Isa,
        values: &mut [Gf2_256],
        w4: u128,
        w2: [u128; 2],
        w1: [u128; 4],
    ) {
        dispatch_gf2!(isa, transpose_radix8_outer_256, values, w4, w2, w1)
    }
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
        return cast_val(gf2_128::inner_product(isa, cast_slice(a), cast_slice(b)));
    }
    if is_same::<F, Gf2_256>() {
        return cast_val(gf2_256::inner_product(isa, cast_slice(a), cast_slice(b)));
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
        let (c, q) = gf2_128::round_coefficients(
            isa,
            cast_slice(a_low),
            cast_slice(a_high),
            cast_slice(b_low),
            cast_slice(b_high),
        );
        return (cast_val(c), cast_val(q));
    }
    if is_same::<F, Gf2_256>() {
        let (c, q) = gf2_256::round_coefficients(
            isa,
            cast_slice(a_low),
            cast_slice(a_high),
            cast_slice(b_low),
            cast_slice(b_high),
        );
        return (cast_val(c), cast_val(q));
    }
    F::round_coefficients_slice(a_low, a_high, b_low, b_high)
}

#[inline(always)]
pub(crate) fn fold_slice<F: Field>(isa: Isa, low: &mut [F], high: &[F], challenge: F) {
    if is_same::<F, Gf2_128>() {
        gf2_128::fold_slice(isa, cast_slice_mut(low), cast_slice(high), cast_val(challenge));
        return;
    }
    if is_same::<F, Gf2_256>() {
        gf2_256::fold_slice(isa, cast_slice_mut(low), cast_slice(high), cast_val(challenge));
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
        gf2_128::eq_extend_uninit(isa, cast_slice_mut(low), cast_uninit_mut(high), cast_val(coordinate));
        return;
    }
    if is_same::<F, Gf2_256>() {
        gf2_256::eq_extend_uninit(isa, cast_slice_mut(low), cast_uninit_mut(high), cast_val(coordinate));
        return;
    }
    F::eq_extend_uninit(low, high, coordinate);
}

#[inline(always)]
pub(crate) fn add_scaled_slice<F: Field>(isa: Isa, dst: &mut [F], src: &[F], scale: F) {
    if is_same::<F, Gf2_128>() {
        gf2_128::add_scaled_slice(isa, cast_slice_mut(dst), cast_slice(src), cast_val(scale));
        return;
    }
    if is_same::<F, Gf2_256>() {
        gf2_256::add_scaled_slice(isa, cast_slice_mut(dst), cast_slice(src), cast_val(scale));
        return;
    }
    F::add_scaled_slice(dst, src, scale);
}

#[inline(always)]
pub(crate) fn scale_slice<F: Field>(isa: Isa, dst: &mut [F], scale: F) {
    if is_same::<F, Gf2_128>() {
        gf2_128::scale_slice(isa, cast_slice_mut(dst), cast_val(scale));
        return;
    }
    if is_same::<F, Gf2_256>() {
        gf2_256::scale_slice(isa, cast_slice_mut(dst), cast_val(scale));
        return;
    }
    F::scale_slice(dst, scale);
}

#[inline(always)]
pub(crate) fn scale_to_uninit<F: Field>(isa: Isa, dst: &mut [MaybeUninit<F>], src: &[F], scale: F) {
    if is_same::<F, Gf2_128>() {
        gf2_128::scale_to_uninit(isa, cast_uninit_mut(dst), cast_slice(src), cast_val(scale));
        return;
    }
    if is_same::<F, Gf2_256>() {
        gf2_256::scale_to_uninit(isa, cast_uninit_mut(dst), cast_slice(src), cast_val(scale));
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
        gf2_128::add_scaled_4_slice(
            isa,
            cast_slice_mut(dst),
            cast_slice(s0),
            cast_val(w0),
            cast_slice(s1),
            cast_val(w1),
            cast_slice(s2),
            cast_val(w2),
            cast_slice(s3),
            cast_val(w3),
        );
        return;
    }
    if is_same::<F, Gf2_256>() {
        gf2_256::add_scaled_4_slice(
            isa,
            cast_slice_mut(dst),
            cast_slice(s0),
            cast_val(w0),
            cast_slice(s1),
            cast_val(w1),
            cast_slice(s2),
            cast_val(w2),
            cast_slice(s3),
            cast_val(w3),
        );
        return;
    }
    F::add_scaled_4_slice(dst, s0, w0, s1, w1, s2, w2, s3, w3);
}

#[inline(always)]
pub(crate) fn eval_horner_slice<F: Field>(isa: Isa, coefficients: &[F], x: F) -> F {
    if is_same::<F, Gf2_128>() {
        let x128: Gf2_128 = cast_val(x);
        return cast_val(gf2_128::eval_horner_base(isa, cast_slice(coefficients), x128.0));
    }
    if is_same::<F, Gf2_256>() {
        return cast_val(gf2_256::eval_horner_slice(isa, cast_slice(coefficients), cast_val(x)));
    }
    F::eval_horner_slice(coefficients, x)
}

#[inline(always)]
pub(crate) fn add_powers_slice<F: Field>(isa: Isa, target: &mut [F], x: F, scale: F) {
    if is_same::<F, Gf2_128>() {
        gf2_128::add_powers_slice(isa, cast_slice_mut(target), cast_val(x), cast_val(scale));
        return;
    }
    if is_same::<F, Gf2_256>() {
        gf2_256::add_powers_slice(isa, cast_slice_mut(target), cast_val(x), cast_val(scale));
        return;
    }
    F::add_powers_slice(target, x, scale);
}

#[inline(always)]
pub(crate) fn xor_slice<F: Field>(isa: Isa, dst: &mut [F], src: &[F]) {
    if is_same::<F, Gf2_128>() {
        gf2_128::xor_slice(isa, cast_slice_mut(dst), cast_slice(src));
        return;
    }
    if is_same::<F, Gf2_256>() {
        gf2_256::xor_slice(isa, cast_slice_mut(dst), cast_slice(src));
        return;
    }
    F::xor_slice(dst, src);
}

#[inline(always)]
pub(crate) fn eval_horner_base<F: BinaryField>(isa: Isa, coefficients: &[F], x: u128) -> F {
    if is_same::<F, Gf2_128>() {
        return cast_val(gf2_128::eval_horner_base(isa, cast_slice(coefficients), x));
    }
    if is_same::<F, Gf2_256>() {
        return cast_val(gf2_256::eval_horner_base(isa, cast_slice(coefficients), x));
    }
    generic::eval_horner_base(coefficients, x)
}

#[inline(always)]
pub(crate) fn butterfly_slice<F: BinaryField>(isa: Isa, low: &mut [F], high: &mut [F], twiddle: u128) {
    if is_same::<F, Gf2_128>() {
        gf2_128::butterfly_slice(isa, cast_slice_mut(low), cast_slice_mut(high), twiddle);
        return;
    }
    if is_same::<F, Gf2_256>() {
        gf2_256::butterfly_slice(isa, cast_slice_mut(low), cast_slice_mut(high), twiddle);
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
        gf2_128::butterfly_radix4(
            isa,
            cast_slice_mut(v0),
            cast_slice_mut(v1),
            cast_slice_mut(v2),
            cast_slice_mut(v3),
            w,
            w0,
            w1,
        );
        return;
    }
    if is_same::<F, Gf2_256>() {
        gf2_256::butterfly_radix4(
            isa,
            cast_slice_mut(v0),
            cast_slice_mut(v1),
            cast_slice_mut(v2),
            cast_slice_mut(v3),
            w,
            w0,
            w1,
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
        gf2_128::butterfly_radix8_steps(isa, cast_slice_mut(values), base4, base2, base1, steps);
        return;
    }
    if is_same::<F, Gf2_256>() {
        gf2_256::butterfly_radix8_steps(isa, cast_slice_mut(values), base4, base2, base1, steps);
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
        gf2_128::butterfly_radix8_stride8(isa, cast_slice_mut(values), base4, base2, base1, steps);
        return;
    }
    if is_same::<F, Gf2_256>() {
        gf2_256::butterfly_radix8_stride8(isa, cast_slice_mut(values), base4, base2, base1, steps);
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
        gf2_128::butterfly_radix8_octants(isa, cast_array8_mut(octants), w4, w2, w1);
        return;
    }
    if is_same::<F, Gf2_256>() {
        gf2_256::butterfly_radix8_octants(isa, cast_array8_mut(octants), w4, w2, w1);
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
        gf2_128::butterfly_radix8_outer(isa, cast_slice_mut(values), w4, w2_0, w2_1, w1);
        return;
    }
    if is_same::<F, Gf2_256>() {
        gf2_256::butterfly_radix8_outer(isa, cast_slice_mut(values), w4, w2_0, w2_1, w1);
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
        gf2_128::copy_radix8_strided_uninit(
            isa,
            cast_slice(src),
            src_stride,
            cast_uninit_mut(dst),
            dst_stride,
            len,
            tw,
            zero_prefix,
        );
        return;
    }
    if is_same::<F, Gf2_256>() {
        gf2_256::copy_radix8_strided_uninit(
            isa,
            cast_slice(src),
            src_stride,
            cast_uninit_mut(dst),
            dst_stride,
            len,
            tw,
            zero_prefix,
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
        gf2_128::copy_radix8_from_strided_uninit(
            isa,
            cast_slice(src),
            src_stride,
            cast_array8_uninit_mut(dst),
            tw,
            zero_prefix,
        );
        return;
    }
    if is_same::<F, Gf2_256>() {
        gf2_256::copy_radix8_from_strided_uninit(
            isa,
            cast_slice(src),
            src_stride,
            cast_array8_uninit_mut(dst),
            tw,
            zero_prefix,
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
        gf2_128::copy_radix8_to_strided_uninit(
            isa,
            cast_array8_ref(src),
            cast_uninit_mut(dst),
            dst_stride,
            tw,
            zero_prefix,
        );
        return;
    }
    if is_same::<F, Gf2_256>() {
        gf2_256::copy_radix8_to_strided_uninit(
            isa,
            cast_array8_ref(src),
            cast_uninit_mut(dst),
            dst_stride,
            tw,
            zero_prefix,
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
        gf2_128::copy_half_radix8_octants_uninit(
            isa,
            cast_array8_ref(novel_low),
            cast_array8_ref(novel_high),
            cast_slice_of_uninit_mut(dst),
            w_eff,
            w4,
            w2,
            w1,
        );
        return;
    }
    if is_same::<F, Gf2_256>() {
        gf2_256::copy_half_radix8_octants_uninit(
            isa,
            cast_array8_ref(novel_low),
            cast_array8_ref(novel_high),
            cast_slice_of_uninit_mut(dst),
            w_eff,
            w4,
            w2,
            w1,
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
        gf2_128::copy_half_radix8_partial_uninit(
            isa,
            cast_slice(novel_low),
            cast_slice(novel_high),
            cast_uninit_mut(dst),
            octants,
            w_eff,
            w4,
            w2,
            w1,
        );
        return;
    }
    if is_same::<F, Gf2_256>() {
        gf2_256::copy_half_radix8_partial_uninit(
            isa,
            cast_slice(novel_low),
            cast_slice(novel_high),
            cast_uninit_mut(dst),
            octants,
            w_eff,
            w4,
            w2,
            w1,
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
        gf2_128::copy_half_radix4_uninit(
            isa,
            cast_slice(novel_low),
            cast_slice(novel_high),
            cast_uninit_mut(dst),
            w_eff,
            w,
            w0,
            w1,
        );
        return;
    }
    if is_same::<F, Gf2_256>() {
        gf2_256::copy_half_radix4_uninit(
            isa,
            cast_slice(novel_low),
            cast_slice(novel_high),
            cast_uninit_mut(dst),
            w_eff,
            w,
            w0,
            w1,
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
        gf2_128::copy_half_uninit(
            isa,
            cast_slice(novel_low),
            cast_slice(novel_high),
            cast_uninit_mut(dst),
            w_eff,
        );
        return;
    }
    if is_same::<F, Gf2_256>() {
        gf2_256::copy_half_uninit(
            isa,
            cast_slice(novel_low),
            cast_slice(novel_high),
            cast_uninit_mut(dst),
            w_eff,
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
        gf2_128::transpose_butterfly_slice(isa, cast_slice_mut(low), cast_slice_mut(high), twiddle);
        return;
    }
    if is_same::<F, Gf2_256>() {
        gf2_256::transpose_butterfly_slice(isa, cast_slice_mut(low), cast_slice_mut(high), twiddle);
        return;
    }
    generic::transpose_butterfly_slice(low, high, twiddle);
}

#[inline(always)]
pub(crate) fn transpose_from_low<F: BinaryField>(isa: Isa, low: &[F], high: &mut [F], twiddle: u128) {
    if is_same::<F, Gf2_128>() {
        gf2_128::transpose_from_low(isa, cast_slice(low), cast_slice_mut(high), twiddle);
        return;
    }
    if is_same::<F, Gf2_256>() {
        gf2_256::transpose_from_low(isa, cast_slice(low), cast_slice_mut(high), twiddle);
        return;
    }
    generic::transpose_from_low(low, high, twiddle);
}

#[inline(always)]
pub(crate) fn transpose_from_high<F: BinaryField>(isa: Isa, low: &mut [F], high: &mut [F], twiddle: u128) {
    if is_same::<F, Gf2_128>() {
        gf2_128::transpose_from_high(isa, cast_slice_mut(low), cast_slice_mut(high), twiddle);
        return;
    }
    if is_same::<F, Gf2_256>() {
        gf2_256::transpose_from_high(isa, cast_slice_mut(low), cast_slice_mut(high), twiddle);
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
        gf2_128::transpose_radix8_steps(isa, cast_slice_mut(values), base4, base2, base1, steps);
        return;
    }
    if is_same::<F, Gf2_256>() {
        gf2_256::transpose_radix8_steps(isa, cast_slice_mut(values), base4, base2, base1, steps);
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
        gf2_128::transpose_radix8_stride8(isa, cast_slice_mut(values), base4, base2, base1, steps);
        return;
    }
    if is_same::<F, Gf2_256>() {
        gf2_256::transpose_radix8_stride8(isa, cast_slice_mut(values), base4, base2, base1, steps);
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
        gf2_128::transpose_radix8_outer(isa, cast_slice_mut(values), w4, w2, w1);
        return;
    }
    if is_same::<F, Gf2_256>() {
        gf2_256::transpose_radix8_outer(isa, cast_slice_mut(values), w4, w2, w1);
        return;
    }
    generic::transpose_radix8_outer(values, w4, w2, w1);
}
