use super::{BinaryField, Field, binary_inverse, impl_binary_field_operators};
use crate::arch::Isa;
use crate::arch::gf2::{self, gf2_128 as kernel};
use std::fmt;
use std::mem::MaybeUninit;
use std::ops::{Add, Mul};

#[repr(transparent)]
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct Gf2_128(pub(crate) u128);

impl Gf2_128 {
    pub const fn new(limb: u128) -> Self {
        Self(limb)
    }

    pub const fn limb(self) -> u128 {
        self.0
    }
}

impl Field for Gf2_128 {
    const ZERO: Self = Self(0);
    const ONE: Self = Self(1);
    const BITS: u32 = 128;
    const BYTES: usize = 16;
    const NAME: &'static str = "gf2_128";

    fn from_integer(n: usize) -> Self {
        Self((n & 1) as u128)
    }

    fn inverse(self) -> Self {
        binary_inverse(self)
    }

    #[inline(always)]
    fn write_bytes(self, bytes: &mut [u8]) {
        bytes.copy_from_slice(&self.0.to_le_bytes());
    }

    #[inline(always)]
    fn from_bytes(bytes: &[u8]) -> Option<Self> {
        Some(Self(u128::from_le_bytes(bytes.try_into().ok()?)))
    }

    fn sample(mut fill: impl FnMut(&mut [u8])) -> Self {
        let mut bytes = [0; 16];
        fill(&mut bytes);
        Self(u128::from_le_bytes(bytes))
    }

    #[inline(always)]
    fn square(self) -> Self {
        Self(gf2::square_128_scalar(self.0))
    }

    fn inner_product_slice(a: &[Self], b: &[Self]) -> Self {
        kernel::inner_product(Isa::detect(), a, b)
    }

    fn round_coefficients_slice(
        a_low: &[Self],
        a_high: &[Self],
        b_low: &[Self],
        b_high: &[Self],
    ) -> (Self, Self) {
        kernel::round_coefficients(Isa::detect(), a_low, a_high, b_low, b_high)
    }

    fn fold_slice(low: &mut [Self], high: &[Self], challenge: Self) {
        kernel::fold_slice(Isa::detect(), low, high, challenge);
    }

    fn eq_extend_uninit(low: &mut [Self], high: &mut [MaybeUninit<Self>], coordinate: Self) {
        kernel::eq_extend_uninit(Isa::detect(), low, high, coordinate);
    }

    fn add_scaled_slice(dst: &mut [Self], src: &[Self], scale: Self) {
        kernel::add_scaled_slice(Isa::detect(), dst, src, scale);
    }

    fn scale_slice(dst: &mut [Self], scale: Self) {
        kernel::scale_slice(Isa::detect(), dst, scale);
    }

    fn scale_to_uninit(dst: &mut [MaybeUninit<Self>], src: &[Self], scale: Self) {
        kernel::scale_to_uninit(Isa::detect(), dst, src, scale);
    }

    #[allow(clippy::too_many_arguments)]
    fn add_scaled_4_slice(
        dst: &mut [Self],
        s0: &[Self],
        w0: Self,
        s1: &[Self],
        w1: Self,
        s2: &[Self],
        w2: Self,
        s3: &[Self],
        w3: Self,
    ) {
        kernel::add_scaled_4_slice(Isa::detect(), dst, s0, w0, s1, w1, s2, w2, s3, w3);
    }

    fn eval_horner_slice(coefficients: &[Self], x: Self) -> Self {
        kernel::eval_horner_base(Isa::detect(), coefficients, x.0)
    }

    fn add_powers_slice(target: &mut [Self], x: Self, scale: Self) {
        kernel::add_powers_slice(Isa::detect(), target, x, scale);
    }

    fn xor_slice(dst: &mut [Self], src: &[Self]) {
        kernel::xor_slice(Isa::detect(), dst, src);
    }
}

impl BinaryField for Gf2_128 {
    #[inline(always)]
    fn from_base(limb: u128) -> Self {
        Self(limb)
    }

    #[inline(always)]
    fn mul_base(self, w: u128) -> Self {
        Self(gf2::mul_128_scalar(self.0, w))
    }
}

impl fmt::Debug for Gf2_128 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Gf2_128({:#x})", self.0)
    }
}

impl Add for Gf2_128 {
    type Output = Self;
    #[inline(always)]
    #[allow(clippy::suspicious_arithmetic_impl)]
    fn add(self, rhs: Self) -> Self {
        Self(self.0 ^ rhs.0)
    }
}

impl Mul for Gf2_128 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        Self(gf2::mul_128_scalar(self.0, rhs.0))
    }
}

impl_binary_field_operators!(Gf2_128);
