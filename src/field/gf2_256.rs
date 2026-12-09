use super::{BinaryField, Field, binary_inverse, impl_binary_field_operators};
use crate::arch::Isa;
use crate::arch::gf2::{self, gf2_256 as kernel};
use std::fmt;
use std::mem::MaybeUninit;
use std::ops::{Add, Mul};

#[repr(C)]
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct Gf2_256(pub(crate) u128, pub(crate) u128);

impl Gf2_256 {
    pub const fn new(a: u128, b: u128) -> Self {
        Self(a, b)
    }
}

impl Field for Gf2_256 {
    const ZERO: Self = Self(0, 0);
    const ONE: Self = Self(1, 0);
    const BITS: u32 = 256;
    const BYTES: usize = 32;
    const NAME: &'static str = "gf2_256";

    fn from_integer(n: usize) -> Self {
        Self((n & 1) as u128, 0)
    }

    fn inverse(self) -> Self {
        binary_inverse(self)
    }

    #[inline(always)]
    fn write_bytes(self, bytes: &mut [u8]) {
        let (a, b) = bytes.split_at_mut(16);
        a.copy_from_slice(&self.0.to_le_bytes());
        b.copy_from_slice(&self.1.to_le_bytes());
    }

    #[inline(always)]
    fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let (a, b) = bytes.split_at_checked(16)?;
        Some(Self(u128::from_le_bytes(a.try_into().ok()?), u128::from_le_bytes(b.try_into().ok()?)))
    }

    fn sample(mut fill: impl FnMut(&mut [u8])) -> Self {
        let mut bytes = [0; 32];
        fill(&mut bytes);
        Self::from_bytes(&bytes).expect("every string of 32 bytes encodes an element")
    }

    #[inline(always)]
    fn square(self) -> Self {
        gf2::square_256_scalar(self)
    }

    fn pow(mut self, mut exponent: u64) -> Self {
        if self.1 == 0 {
            let mut base = self.0;
            let mut res = 1u128;
            for _ in 0..64 {
                if exponent == 0 {
                    break;
                }
                if exponent & 1 == 1 {
                    res = gf2::mul_128_scalar(res, base);
                }
                base = gf2::square_128_scalar(base);
                exponent >>= 1;
            }
            assert_eq!(exponent, 0);
            return Self(res, 0);
        }
        let mut result = Self::ONE;
        for _ in 0..64 {
            if exponent == 0 {
                break;
            }
            if exponent & 1 == 1 {
                result *= self;
            }
            self = self.square();
            exponent >>= 1;
        }
        assert_eq!(exponent, 0);
        result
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
        kernel::eval_horner_slice(Isa::detect(), coefficients, x)
    }

    fn add_powers_slice(target: &mut [Self], x: Self, scale: Self) {
        kernel::add_powers_slice(Isa::detect(), target, x, scale);
    }

    fn xor_slice(dst: &mut [Self], src: &[Self]) {
        kernel::xor_slice(Isa::detect(), dst, src);
    }
}

impl BinaryField for Gf2_256 {
    #[inline(always)]
    fn from_base(limb: u128) -> Self {
        Self(limb, 0)
    }

    #[inline(always)]
    fn mul_base(self, w: u128) -> Self {
        gf2::mul_base_256_scalar(self, w)
    }
}

impl fmt::Debug for Gf2_256 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Gf2_256({:#x}, {:#x})", self.0, self.1)
    }
}

impl Add for Gf2_256 {
    type Output = Self;
    #[inline(always)]
    #[allow(clippy::suspicious_arithmetic_impl)]
    fn add(self, rhs: Self) -> Self {
        Self(self.0 ^ rhs.0, self.1 ^ rhs.1)
    }
}

impl Mul for Gf2_256 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        gf2::mul_256_scalar(self, rhs)
    }
}

impl_binary_field_operators!(Gf2_256);
