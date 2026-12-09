mod gf2_128;
mod gf2_256;

pub use gf2_128::Gf2_128;
pub use gf2_256::Gf2_256;

use std::fmt::Debug;
use std::iter::Sum;
use std::mem::MaybeUninit;
use std::ops::{Add, AddAssign, Mul, MulAssign, Neg, Sub, SubAssign};

pub trait Field:
    Copy
    + Debug
    + Default
    + Eq
    + Send
    + Sync
    + 'static
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Neg<Output = Self>
    + AddAssign
    + SubAssign
    + MulAssign
    + Sum
    + for<'a> Sum<&'a Self>
{
    const ZERO: Self;
    const ONE: Self;
    const BITS: u32;
    const BYTES: usize;
    const NAME: &'static str;
    const SIZE: FieldSize = FieldSize { bits: Self::BITS, bytes: Self::BYTES };

    fn from_integer(n: usize) -> Self;

    fn inverse(self) -> Self;

    fn write_bytes(self, bytes: &mut [u8]);

    fn from_bytes(bytes: &[u8]) -> Option<Self>;

    fn sample(fill: impl FnMut(&mut [u8])) -> Self;

    fn square(self) -> Self {
        self * self
    }

    fn pow(mut self, mut exponent: u64) -> Self {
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
        assert_eq!(a.len(), b.len());
        a.iter().zip(b).fold(Self::ZERO, |sum, (&x, &y)| sum + x * y)
    }

    fn round_coefficients_slice(
        a_low: &[Self],
        a_high: &[Self],
        b_low: &[Self],
        b_high: &[Self],
    ) -> (Self, Self) {
        assert_eq!(a_low.len(), a_high.len());
        assert_eq!(a_low.len(), b_low.len());
        assert_eq!(a_low.len(), b_high.len());
        let mut constant = Self::ZERO;
        let mut quadratic = Self::ZERO;
        for i in 0..a_low.len() {
            constant += a_low[i] * b_low[i];
            quadratic += (a_high[i] - a_low[i]) * (b_high[i] - b_low[i]);
        }
        (constant, quadratic)
    }

    fn fold_slice(low: &mut [Self], high: &[Self], challenge: Self) {
        assert_eq!(low.len(), high.len());
        for (l, &h) in low.iter_mut().zip(high) {
            *l += (h - *l) * challenge;
        }
    }

    fn eq_extend_uninit(low: &mut [Self], high: &mut [MaybeUninit<Self>], coordinate: Self) {
        assert_eq!(low.len(), high.len());
        for (l, h) in low.iter_mut().zip(high) {
            let scaled = *l * coordinate;
            h.write(scaled);
            *l -= scaled;
        }
    }

    fn add_scaled_slice(dst: &mut [Self], src: &[Self], scale: Self) {
        assert_eq!(dst.len(), src.len());
        for (d, &s) in dst.iter_mut().zip(src) {
            *d += s * scale;
        }
    }

    fn eval_horner_slice(coefficients: &[Self], x: Self) -> Self {
        coefficients.iter().rev().fold(Self::ZERO, |value, &c| value * x + c)
    }

    fn add_powers_slice(target: &mut [Self], x: Self, mut scale: Self) {
        for entry in target {
            *entry += scale;
            scale *= x;
        }
    }

    fn xor_slice(dst: &mut [Self], src: &[Self]) {
        assert_eq!(dst.len(), src.len());
        for (d, &s) in dst.iter_mut().zip(src) {
            *d += s;
        }
    }

    fn scale_slice(dst: &mut [Self], scale: Self) {
        if scale == Self::ONE {
            return;
        }
        if scale == Self::ZERO {
            dst.fill(Self::ZERO);
            return;
        }
        for d in dst {
            *d *= scale;
        }
    }

    fn scale_to_uninit(dst: &mut [MaybeUninit<Self>], src: &[Self], scale: Self) {
        assert_eq!(dst.len(), src.len());
        for (d, &s) in dst.iter_mut().zip(src) {
            d.write(s * scale);
        }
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
        let len = dst.len();
        assert!(s0.len() == len && s1.len() == len);
        assert!(s2.len() == len && s3.len() == len);
        Self::add_scaled_slice(dst, s0, w0);
        Self::add_scaled_slice(dst, s1, w1);
        Self::add_scaled_slice(dst, s2, w2);
        Self::add_scaled_slice(dst, s3, w3);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FieldSize {
    pub bits: u32,
    pub bytes: usize,
}

pub trait BinaryField: Field {
    fn from_base(limb: u128) -> Self;

    fn mul_base(self, w: u128) -> Self;
}

fn square_times<F: Field>(mut value: F, times: u32) -> F {
    assert!(times <= 256);
    for _ in 0..times {
        value = value.square();
    }
    value
}

fn binary_inverse<F: Field>(x: F) -> F {
    assert_ne!(x, F::ZERO, "zero has no inverse");
    let exponent = F::BITS - 1;
    assert!((1..512).contains(&exponent));
    let top_bit = u32::BITS - 1 - exponent.leading_zeros();
    let mut acc = x;
    let mut width = 1u32;
    for bit in (0..top_bit).rev() {
        acc = square_times(acc, width) * acc;
        width *= 2;
        if (exponent >> bit) & 1 == 1 {
            acc = acc.square() * x;
            width += 1;
        }
    }
    assert_eq!(width, exponent);
    acc.square()
}

macro_rules! impl_binary_field_operators {
    ($field:ty) => {
        impl std::ops::Sub for $field {
            type Output = Self;
            #[inline(always)]
            #[allow(clippy::suspicious_arithmetic_impl)]
            fn sub(self, rhs: Self) -> Self {
                self + rhs
            }
        }
        impl std::ops::Neg for $field {
            type Output = Self;
            #[inline(always)]
            fn neg(self) -> Self {
                self
            }
        }
        impl std::ops::AddAssign for $field {
            #[inline(always)]
            fn add_assign(&mut self, rhs: Self) {
                *self = *self + rhs;
            }
        }
        impl std::ops::SubAssign for $field {
            #[inline(always)]
            fn sub_assign(&mut self, rhs: Self) {
                *self = *self - rhs;
            }
        }
        impl std::ops::MulAssign for $field {
            #[inline(always)]
            fn mul_assign(&mut self, rhs: Self) {
                *self = *self * rhs;
            }
        }
        impl std::iter::Sum for $field {
            fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
                iter.fold(<Self as $crate::field::Field>::ZERO, std::ops::Add::add)
            }
        }
        impl<'a> std::iter::Sum<&'a $field> for $field {
            fn sum<I: Iterator<Item = &'a Self>>(iter: I) -> Self {
                iter.copied().sum()
            }
        }
    };
}
use impl_binary_field_operators;
