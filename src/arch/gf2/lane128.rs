use crate::field::{Gf2_128, Gf2_256};
use std::marker::PhantomData;
use std::mem::MaybeUninit;

pub(crate) trait Lane128: Copy + 'static {
    type V: Copy;
    const HAS_CLMUL: bool;
    type W: Lane128;
    const LANES: usize = 1;

    #[inline(always)]
    unsafe fn load_run(p: *const u128) -> Self::V {
        const { assert!(Self::LANES == 1) };
        unsafe { Self::load(p.read_unaligned()) }
    }
    #[inline(always)]
    unsafe fn store_run(p: *mut u128, v: Self::V) {
        const { assert!(Self::LANES == 1) };
        unsafe { p.write_unaligned(Self::store(v)) }
    }
    #[inline(always)]
    unsafe fn radix8_steps_wide<const TRANSPOSE: bool>(
        _values: &mut [Gf2_128],
        _base4: u128,
        _base2: u128,
        _base1: u128,
        _steps: &[[(u128, u128); 16]; 3],
    ) -> bool {
        false
    }
    #[inline(always)]
    unsafe fn radix8_steps_wide_256<const TRANSPOSE: bool>(
        _values: &mut [Gf2_256],
        _base4: u128,
        _base2: u128,
        _base1: u128,
        _steps: &[[(u128, u128); 16]; 3],
    ) -> bool {
        false
    }

    #[inline(always)]
    unsafe fn pack_v(v: Self::V) -> Self::V {
        v
    }
    unsafe fn zero() -> Self::V;
    unsafe fn modulus() -> Self::V;
    unsafe fn load(a: u128) -> Self::V;
    unsafe fn store(a: Self::V) -> u128;
    unsafe fn xor(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn xor3(a: Self::V, b: Self::V, c: Self::V) -> Self::V;
    unsafe fn swap_lanes(a: Self::V) -> Self::V;
    unsafe fn zip_lo(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn zip_hi(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn mul_low(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn mul_high(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn shift_up(a: Self::V) -> Self::V;
    unsafe fn shift_down(a: Self::V) -> Self::V;
    unsafe fn split_x7(a: Self::V) -> (Self::V, Self::V);
    #[inline(always)]
    unsafe fn reduce(low: Self::V, high: Self::V) -> Self::V {
        unsafe {
            let m = Self::modulus();
            let h1 = Self::mul_high(high, m);
            let h0 = Self::mul_low(Self::xor(high, Self::shift_down(h1)), m);
            Self::xor3(low, h0, Self::shift_up(h1))
        }
    }
    #[inline(always)]
    unsafe fn reduce_karatsuba(low_raw: Self::V, middle: Self::V, high_raw: Self::V) -> Self::V {
        unsafe {
            let m = Self::modulus();
            let h1 = Self::mul_high(high_raw, m);
            let mh = Self::xor(middle, h1);
            let h0 = Self::mul_low(Self::xor(high_raw, Self::shift_down(mh)), m);
            Self::xor3(low_raw, h0, Self::shift_up(mh))
        }
    }
    #[inline(always)]
    unsafe fn mul_x121(a: Self::V) -> Self::V {
        unsafe {
            let (low, high) = Self::split_x7(a);
            let m = Self::modulus();
            Self::xor3(low, Self::mul_low(high, m), Self::shift_up(Self::mul_high(high, m)))
        }
    }

    #[inline(always)]
    unsafe fn full_product(a: Self::V, b: Self::V) -> (Self::V, Self::V) {
        unsafe {
            let low = Self::mul_low(a, b);
            let high = Self::mul_high(a, b);
            let cross = Self::mul_low(Self::xor(a, Self::swap_lanes(a)), Self::xor(b, Self::swap_lanes(b)));
            let middle = Self::xor3(cross, low, high);
            (Self::xor(low, Self::shift_up(middle)), Self::xor(high, Self::shift_down(middle)))
        }
    }
}

pub(crate) trait KernelHooks<L: Lane128>: Copy + 'static {
    unsafe fn radix8_rows_compact(
        rows: &mut [[L::V; 8]],
        m4: Mul128<L>,
        m2_0: Mul128<L>,
        m1_0: Mul128<L>,
        p2: Mul128<L>,
        p4: Mul128<L>,
    );

    unsafe fn radix8_rows_partial(
        rows: &mut [[L::V; 8]],
        m4: Mul128<L>,
        m2_0: Mul128<L>,
        m1_0: Mul128<L>,
        p2: Mul128<L>,
        p4: Mul128<L>,
        octants: usize,
    );

    unsafe fn eval_horner_blocked_128(coefficients: &[Gf2_128], x: u128) -> Gf2_128;
    unsafe fn eval_horner_blocked_base_256(coefficients: &[Gf2_256], x: u128) -> Gf2_256;
    unsafe fn eval_horner_blocked_full_256(coefficients: &[Gf2_256], x: Gf2_256) -> Gf2_256;

    #[allow(clippy::too_many_arguments)]
    unsafe fn copy_radix8_full_128(
        novel_low: [&[Gf2_128]; 8],
        novel_high: [&[Gf2_128]; 8],
        dst: &mut [&mut [MaybeUninit<Gf2_128>]],
        len: usize,
        pw_eff: Mul128<L>,
        m4: Mul128<L>,
        m2_0: Mul128<L>,
        m1_0: Mul128<L>,
        p2: Mul128<L>,
        p4: Mul128<L>,
    );

    #[allow(clippy::too_many_arguments)]
    unsafe fn copy_radix8_ragged_128(
        novel_low: [&[Gf2_128]; 8],
        novel_high: [&[Gf2_128]; 8],
        dst: &mut [&mut [MaybeUninit<Gf2_128>]],
        start: usize,
        end: usize,
        pw_eff: Mul128<L>,
        tw: &[Mul128<L>; 5],
    );

    unsafe fn copy_radix8_pure_8_128(
        novel_low: [&[Gf2_128]; 8],
        dst: &mut [&mut [MaybeUninit<Gf2_128>]],
        start: usize,
        end: usize,
        tw: &[Mul128<L>; 5],
    );

    unsafe fn copy_radix8_pure_partial_128(
        novel_low: [&[Gf2_128]; 8],
        dst: &mut [&mut [MaybeUninit<Gf2_128>]],
        start: usize,
        end: usize,
        tw: &[Mul128<L>; 5],
    );

    unsafe fn copy_radix8_strided_8_128<const ZERO_PREFIX: bool>(
        src: &[Gf2_128],
        src_stride: usize,
        dst: &mut [MaybeUninit<Gf2_128>],
        dst_stride: usize,
        len: usize,
        tw: &[(u128, u128); 5],
    );

    #[allow(clippy::too_many_arguments)]
    unsafe fn copy_radix8_full_256(
        novel_low: [&[Gf2_256]; 8],
        novel_high: [&[Gf2_256]; 8],
        dst: &mut [&mut [MaybeUninit<Gf2_256>]],
        len: usize,
        pw_eff: Mul128<L>,
        m4: Mul128<L>,
        m2_0: Mul128<L>,
        m1_0: Mul128<L>,
        p2: Mul128<L>,
        p4: Mul128<L>,
    );

    #[allow(clippy::too_many_arguments)]
    unsafe fn copy_radix8_ragged_256(
        novel_low: [&[Gf2_256]; 8],
        novel_high: [&[Gf2_256]; 8],
        dst: &mut [&mut [MaybeUninit<Gf2_256>]],
        start: usize,
        end: usize,
        pw_eff: Mul128<L>,
        tw: &[Mul128<L>; 5],
    );

    unsafe fn copy_radix8_pure_8_256(
        novel_low: [&[Gf2_256]; 8],
        dst: &mut [&mut [MaybeUninit<Gf2_256>]],
        start: usize,
        end: usize,
        tw: &[Mul128<L>; 5],
    );

    unsafe fn copy_radix8_pure_partial_256(
        novel_low: [&[Gf2_256]; 8],
        dst: &mut [&mut [MaybeUninit<Gf2_256>]],
        start: usize,
        end: usize,
        tw: &[Mul128<L>; 5],
    );

    unsafe fn copy_radix8_strided_8_256<const ZERO_PREFIX: bool>(
        src: &[Gf2_256],
        src_stride: usize,
        dst: &mut [MaybeUninit<Gf2_256>],
        dst_stride: usize,
        len: usize,
        tw: &[(u128, u128); 5],
    );

    unsafe fn radix8_stride8_chunk_256<const TRANSPOSE: bool>(
        chunk: &mut [Gf2_256; 64],
        twiddles: &[Mul128<L>; 5],
    );
}

#[inline(always)]
pub(crate) const fn precompute_mul_pair(b: u128) -> (u128, u128) {
    let h = b >> 64;
    let b_x64 = (b << 64) ^ h ^ (h << 1) ^ (h << 2) ^ (h << 7);
    let lo = (b as u64 as u128) | ((b_x64 as u64 as u128) << 64);
    let hi = (b >> 64) | (b_x64 & !((u64::MAX) as u128));
    (lo, hi)
}

#[inline(always)]
pub(crate) const fn twiddle_from_mul_pair(pair: (u128, u128)) -> u128 {
    (pair.0 as u64 as u128) | ((pair.1 as u64 as u128) << 64)
}

pub(crate) struct Mul128<L: Lane128> {
    b_lo: L::V,
    b_hi: L::V,
    _lane: PhantomData<L>,
}

impl<L: Lane128> Clone for Mul128<L> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}

impl<L: Lane128> Copy for Mul128<L> {}

impl<L: Lane128> Mul128<L> {
    #[inline(always)]
    pub(crate) unsafe fn new(b: u128) -> Self {
        if !L::HAS_CLMUL {
            let (lo, hi) = precompute_mul_pair(b);
            return unsafe { Self::from_pair(lo, hi) };
        }
        unsafe {
            let b = L::load(b);
            let b_x64 = L::xor(L::shift_up(b), L::mul_high(b, L::modulus()));
            Self {
                b_lo: L::pack_v(L::zip_lo(b, b_x64)),
                b_hi: L::pack_v(L::zip_hi(b, b_x64)),
                _lane: PhantomData,
            }
        }
    }

    #[inline(always)]
    pub(crate) unsafe fn from_pair(lo: u128, hi: u128) -> Self {
        unsafe { Self { b_lo: L::load(lo), b_hi: L::load(hi), _lane: PhantomData } }
    }

    #[inline(always)]
    pub(crate) fn from_v(b_lo: L::V, b_hi: L::V) -> Self {
        Self { b_lo, b_hi, _lane: PhantomData }
    }

    #[inline(always)]
    pub(crate) unsafe fn widen(self) -> Mul128<L::W> {
        unsafe {
            let (lo, hi) = self.to_pair();
            Mul128::from_v(<L::W as Lane128>::load(lo), <L::W as Lane128>::load(hi))
        }
    }

    #[inline(always)]
    pub(crate) unsafe fn to_pair(self) -> (u128, u128) {
        unsafe { (L::store(self.b_lo), L::store(self.b_hi)) }
    }

    #[inline(always)]
    pub(crate) unsafe fn xor(self, other: Self) -> Self {
        unsafe {
            Self {
                b_lo: L::xor(self.b_lo, other.b_lo),
                b_hi: L::xor(self.b_hi, other.b_hi),
                _lane: PhantomData,
            }
        }
    }

    #[inline(always)]
    pub(crate) unsafe fn xor3(self, a: Self, b: Self) -> Self {
        unsafe {
            Self {
                b_lo: L::xor3(self.b_lo, a.b_lo, b.b_lo),
                b_hi: L::xor3(self.b_hi, a.b_hi, b.b_hi),
                _lane: PhantomData,
            }
        }
    }

    #[inline(always)]
    pub(crate) unsafe fn mul_lm(self, a: L::V) -> (L::V, L::V) {
        if !L::HAS_CLMUL {
            return unsafe { L::full_product(a, L::zip_lo(self.b_lo, self.b_hi)) };
        }
        unsafe {
            (
                L::xor(L::mul_low(a, self.b_lo), L::mul_high(a, self.b_lo)),
                L::xor(L::mul_low(a, self.b_hi), L::mul_high(a, self.b_hi)),
            )
        }
    }

    #[inline(always)]
    pub(crate) unsafe fn mul_v(self, a: L::V) -> L::V {
        unsafe {
            let (l, m) = self.mul_lm(a);
            reduce_lm::<L>(l, m)
        }
    }

    #[inline(always)]
    pub(crate) unsafe fn mul_xor_v(self, r: L::V, a: L::V) -> L::V {
        if !L::HAS_CLMUL {
            return unsafe {
                let (l, m) = self.mul_lm(a);
                reduce_lm::<L>(L::xor(r, l), m)
            };
        }
        unsafe {
            let l = L::xor3(r, L::mul_low(a, self.b_lo), L::mul_high(a, self.b_lo));
            let m = L::xor(L::mul_low(a, self.b_hi), L::mul_high(a, self.b_hi));
            reduce_lm::<L>(l, m)
        }
    }

    #[inline(always)]
    pub(crate) unsafe fn mul(self, a: u128) -> u128 {
        unsafe { L::store(self.mul_v(L::load(a))) }
    }
}

#[inline(always)]
pub(crate) unsafe fn reduce_lm<L: Lane128>(l: L::V, m: L::V) -> L::V {
    if !L::HAS_CLMUL {
        return unsafe { L::reduce(l, m) };
    }
    unsafe { L::xor3(l, L::shift_up(m), L::mul_high(m, L::modulus())) }
}

pub(crate) struct Mul256<L: Lane128> {
    c: Mul128<L>,
    dx: Mul128<L>,
    cd: Mul128<L>,
}

impl<L: Lane128> Clone for Mul256<L> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}

impl<L: Lane128> Copy for Mul256<L> {}

impl<L: Lane128> Mul256<L> {
    #[inline(always)]
    pub(crate) unsafe fn new(c: u128, d: u128) -> Self {
        unsafe {
            let dx = L::store(L::mul_x121(L::load(d)));
            Self { c: Mul128::new(c), dx: Mul128::new(dx), cd: Mul128::new(c ^ d) }
        }
    }

    #[inline(always)]
    #[allow(clippy::type_complexity)]
    pub(crate) unsafe fn mul_lm_pair(self, a: L::V, b: L::V) -> ((L::V, L::V), (L::V, L::V)) {
        unsafe {
            let (l0, m0) = self.c.mul_lm(a);
            let (l1, m1) = self.dx.mul_lm(b);
            let (l2, m2) = self.cd.mul_lm(L::xor(a, b));
            ((L::xor(l0, l1), L::xor(m0, m1)), (L::xor(l0, l2), L::xor(m0, m2)))
        }
    }

    #[inline(always)]
    pub(crate) unsafe fn mul_pair(self, a: L::V, b: L::V) -> (L::V, L::V) {
        unsafe {
            let ((l_lo, m_lo), (l_hi, m_hi)) = self.mul_lm_pair(a, b);
            (reduce_lm::<L>(l_lo, m_lo), reduce_lm::<L>(l_hi, m_hi))
        }
    }

    #[inline(always)]
    pub(crate) unsafe fn mul_xor_pair(self, r0: L::V, r1: L::V, a: L::V, b: L::V) -> (L::V, L::V) {
        unsafe {
            let (l0, m0) = self.c.mul_lm(a);
            let (l1, m1) = self.dx.mul_lm(b);
            let (l2, m2) = self.cd.mul_lm(L::xor(a, b));
            let lo = reduce_lm::<L>(L::xor3(r0, l0, l1), L::xor(m0, m1));
            let hi = reduce_lm::<L>(L::xor3(r1, l0, l2), L::xor(m0, m2));
            (lo, hi)
        }
    }
}

pub(crate) struct Acc128<L: Lane128> {
    lo: L::V,
    mid: L::V,
    hi: L::V,
    _lane: PhantomData<L>,
}

impl<L: Lane128> Clone for Acc128<L> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}

impl<L: Lane128> Copy for Acc128<L> {}

impl<L: Lane128> Acc128<L> {
    #[inline(always)]
    pub(crate) unsafe fn zero() -> Self {
        unsafe { Self { lo: L::zero(), mid: L::zero(), hi: L::zero(), _lane: PhantomData } }
    }

    #[inline(always)]
    pub(crate) unsafe fn precompute_aux(b: L::V) -> L::V {
        unsafe { if L::HAS_CLMUL { L::swap_lanes(b) } else { L::xor(b, L::swap_lanes(b)) } }
    }

    #[inline(always)]
    pub(crate) unsafe fn add_product_pre(&mut self, a: L::V, b: L::V, b_aux: L::V) {
        unsafe {
            if !L::HAS_CLMUL {
                let (low, high) = L::full_product(a, b);
                self.lo = L::xor(self.lo, low);
                self.hi = L::xor(self.hi, high);
                return;
            }
            self.lo = L::xor(self.lo, L::mul_low(a, b));
            self.hi = L::xor(self.hi, L::mul_high(a, b));
            self.mid = L::xor3(self.mid, L::mul_low(a, b_aux), L::mul_high(a, b_aux));
        }
    }

    #[inline(always)]
    pub(crate) unsafe fn add_product(&mut self, a: L::V, b: L::V) {
        unsafe { self.add_product_pre(a, b, Self::precompute_aux(b)) };
    }

    #[inline(always)]
    pub(crate) unsafe fn merge(self, other: Self) -> Self {
        unsafe {
            Self {
                lo: L::xor(self.lo, other.lo),
                mid: L::xor(self.mid, other.mid),
                hi: L::xor(self.hi, other.hi),
                _lane: PhantomData,
            }
        }
    }

    #[inline(always)]
    pub(crate) unsafe fn fold_wide(wide: Acc128<L::W>) -> Self {
        unsafe {
            Self {
                lo: L::load(fold_lanes::<L::W>(wide.lo)),
                mid: L::load(fold_lanes::<L::W>(wide.mid)),
                hi: L::load(fold_lanes::<L::W>(wide.hi)),
                _lane: PhantomData,
            }
        }
    }

    #[inline(always)]
    pub(crate) unsafe fn to_wide(self) -> (L::V, L::V) {
        unsafe { (L::xor(self.lo, L::shift_up(self.mid)), L::xor(self.hi, L::shift_down(self.mid))) }
    }

    #[inline(always)]
    pub(crate) unsafe fn reduce(self) -> L::V {
        unsafe { L::reduce_karatsuba(self.lo, self.mid, self.hi) }
    }
}

pub(crate) struct WideAcc256<L: Lane128> {
    ac: Acc128<L>,
    bd: Acc128<L>,
    cross: Acc128<L>,
}

impl<L: Lane128> Clone for WideAcc256<L> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}

impl<L: Lane128> Copy for WideAcc256<L> {}

impl<L: Lane128> WideAcc256<L> {
    #[inline(always)]
    pub(crate) unsafe fn zero() -> Self {
        unsafe { Self { ac: Acc128::zero(), bd: Acc128::zero(), cross: Acc128::zero() } }
    }

    #[inline(always)]
    pub(crate) unsafe fn add_product(&mut self, x: Gf2_256, y: Gf2_256) {
        unsafe {
            let (a, b) = (L::load(x.0), L::load(x.1));
            let (c, d) = (L::load(y.0), L::load(y.1));
            self.ac.add_product(a, c);
            self.bd.add_product(b, d);
            self.cross.add_product(L::xor(a, b), L::xor(c, d));
        }
    }

    #[inline(always)]
    pub(crate) unsafe fn add_product_v(&mut self, a: L::V, b: L::V, c: L::V, d: L::V) {
        unsafe {
            self.ac.add_product(a, c);
            self.bd.add_product(b, d);
            self.cross.add_product(L::xor(a, b), L::xor(c, d));
        }
    }

    #[inline(always)]
    pub(crate) unsafe fn merge(self, other: Self) -> Self {
        unsafe {
            Self {
                ac: self.ac.merge(other.ac),
                bd: self.bd.merge(other.bd),
                cross: self.cross.merge(other.cross),
            }
        }
    }

    #[inline(always)]
    pub(crate) unsafe fn finish(self) -> Gf2_256 {
        unsafe {
            let (lo, hi) = reduce_256::<L>(self.ac.to_wide(), self.bd.to_wide(), self.cross.to_wide());
            Gf2_256(L::store(lo), L::store(hi))
        }
    }
}

#[inline(always)]
pub(crate) unsafe fn mul_wide<L: Lane128>(a: L::V, b: L::V) -> (L::V, L::V) {
    unsafe {
        if !L::HAS_CLMUL {
            return L::full_product(a, b);
        }
        let low = L::mul_low(a, b);
        let high = L::mul_high(a, b);
        let bs = L::swap_lanes(b);
        let middle = L::xor(L::mul_low(a, bs), L::mul_high(a, bs));
        (L::xor(low, L::shift_up(middle)), L::xor(high, L::shift_down(middle)))
    }
}

#[inline(always)]
pub(crate) unsafe fn reduce_256<L: Lane128>(
    ac: (L::V, L::V),
    bd: (L::V, L::V),
    cross: (L::V, L::V),
) -> (L::V, L::V) {
    unsafe {
        let (bd0_lo, bd0_hi) = L::split_x7(bd.0);
        let low = L::reduce(L::xor(ac.0, bd0_lo), L::xor3(ac.1, bd0_hi, L::mul_x121(bd.1)));
        let high = L::reduce(L::xor(ac.0, cross.0), L::xor(ac.1, cross.1));
        (low, high)
    }
}

#[inline(always)]
pub(crate) unsafe fn mul_128_v<L: Lane128>(a: L::V, b: L::V) -> L::V {
    unsafe {
        if !L::HAS_CLMUL {
            let (low, high) = L::full_product(a, b);
            return L::reduce(low, high);
        }
        let low_raw = L::mul_low(a, b);
        let high_raw = L::mul_high(a, b);
        let bs = L::swap_lanes(b);
        let middle = L::xor(L::mul_low(a, bs), L::mul_high(a, bs));
        L::reduce_karatsuba(low_raw, middle, high_raw)
    }
}

#[inline(always)]
pub(crate) unsafe fn mul_128<L: Lane128>(a: u128, b: u128) -> u128 {
    unsafe { L::store(mul_128_v::<L>(L::load(a), L::load(b))) }
}

#[inline(always)]
pub(crate) unsafe fn square_128<L: Lane128>(a: u128) -> u128 {
    unsafe {
        let a = L::load(a);
        L::store(L::reduce(L::mul_low(a, a), L::mul_high(a, a)))
    }
}

#[inline(always)]
pub(crate) unsafe fn mul_256_v<L: Lane128>(a: L::V, b: L::V, c: L::V, d: L::V) -> (L::V, L::V) {
    unsafe {
        let ac = mul_wide::<L>(a, c);
        let bd = mul_wide::<L>(b, d);
        let cross = mul_wide::<L>(L::xor(a, b), L::xor(c, d));
        reduce_256::<L>(ac, bd, cross)
    }
}

#[inline(always)]
pub(crate) unsafe fn mul_256<L: Lane128>(lhs: Gf2_256, rhs: Gf2_256) -> Gf2_256 {
    unsafe {
        let (lo, hi) = mul_256_v::<L>(L::load(lhs.0), L::load(lhs.1), L::load(rhs.0), L::load(rhs.1));
        Gf2_256(L::store(lo), L::store(hi))
    }
}

#[inline(always)]
pub(crate) unsafe fn square_256<L: Lane128>(x: Gf2_256) -> Gf2_256 {
    unsafe {
        if x.1 == 0 {
            return Gf2_256(square_128::<L>(x.0), 0);
        }
        let a = square_128::<L>(x.0);
        let b = square_128::<L>(x.1);
        Gf2_256(L::store(L::xor(L::load(a), L::mul_x121(L::load(b)))), b)
    }
}

#[inline(always)]
pub(crate) unsafe fn mul_base_256<L: Lane128>(x: Gf2_256, w: u128) -> Gf2_256 {
    unsafe {
        let p = Mul128::<L>::new(w);
        Gf2_256(p.mul(x.0), p.mul(x.1))
    }
}

#[inline(always)]
pub(crate) unsafe fn butterfly_step_v<L: Lane128>(r: L::V, q: L::V, p: Mul128<L>) -> (L::V, L::V) {
    unsafe {
        let nr = p.mul_xor_v(r, q);
        (nr, L::xor(q, nr))
    }
}

#[inline(always)]
pub(crate) unsafe fn transpose_butterfly_step_v<L: Lane128>(u: L::V, v: L::V, p: Mul128<L>) -> (L::V, L::V) {
    unsafe {
        let nu = L::xor(u, v);
        (nu, p.mul_xor_v(v, nu))
    }
}

#[inline(always)]
pub(crate) unsafe fn radix8_8lanes_zero_prefix<L: Lane128>(
    v: &mut [L::V; 8],
    m2_1: Mul128<L>,
    m1_1: Mul128<L>,
    m1_2: Mul128<L>,
    m1_3: Mul128<L>,
) {
    unsafe {
        for j in 0..4 {
            v[j + 4] = L::xor(v[j + 4], v[j]);
        }
        for j in 0..2 {
            v[j + 2] = L::xor(v[j + 2], v[j]);
            (v[j + 4], v[j + 6]) = butterfly_step_v(v[j + 4], v[j + 6], m2_1);
        }
        v[1] = L::xor(v[1], v[0]);
        (v[2], v[3]) = butterfly_step_v(v[2], v[3], m1_1);
        (v[4], v[5]) = butterfly_step_v(v[4], v[5], m1_2);
        (v[6], v[7]) = butterfly_step_v(v[6], v[7], m1_3);
    }
}

#[inline(always)]
pub(crate) unsafe fn radix8_8lanes_partial<L: Lane128>(
    v: &mut [L::V; 8],
    m4: Mul128<L>,
    m2_0: Mul128<L>,
    m1_0: Mul128<L>,
    p2: Mul128<L>,
    p4: Mul128<L>,
    octants: usize,
) {
    assert!((1..=8).contains(&octants));
    unsafe {
        if octants <= 4 {
            for j in 0..4 {
                v[j] = m4.mul_xor_v(v[j], v[j + 4]);
            }
        } else {
            for j in 0..4 {
                (v[j], v[j + 4]) = butterfly_step_v(v[j], v[j + 4], m4);
            }
        }
        if octants <= 2 {
            for j in 0..2 {
                v[j] = m2_0.mul_xor_v(v[j], v[j + 2]);
            }
        } else {
            for j in 0..2 {
                (v[j], v[j + 2]) = butterfly_step_v(v[j], v[j + 2], m2_0);
            }
        }
        if octants > 4 {
            let m2_1 = m2_0.xor(p2);
            if octants <= 6 {
                for j in 0..2 {
                    v[j + 4] = m2_1.mul_xor_v(v[j + 4], v[j + 6]);
                }
            } else {
                for j in 0..2 {
                    (v[j + 4], v[j + 6]) = butterfly_step_v(v[j + 4], v[j + 6], m2_1);
                }
            }
        }
        let m1 = [m1_0, m1_0.xor(p2), m1_0.xor(p4), m1_0.xor3(p2, p4)];
        let pairs = octants.div_ceil(2);
        assert!((1..=4).contains(&pairs));
        for j in 0..pairs {
            if 2 * j + 1 < octants {
                (v[2 * j], v[2 * j + 1]) = butterfly_step_v(v[2 * j], v[2 * j + 1], m1[j]);
            } else {
                v[2 * j] = m1[j].mul_xor_v(v[2 * j], v[2 * j + 1]);
            }
        }
    }
}

#[inline(always)]
pub(crate) unsafe fn radix8_8lanes_twiddles<L: Lane128>(
    v: &mut [L::V; 8],
    m4: Mul128<L>,
    m2: [Mul128<L>; 2],
    m1: [Mul128<L>; 4],
) {
    unsafe {
        for j in 0..4 {
            (v[j], v[j + 4]) = butterfly_step_v(v[j], v[j + 4], m4);
        }
        for j in 0..2 {
            (v[j], v[j + 2]) = butterfly_step_v(v[j], v[j + 2], m2[0]);
            (v[j + 4], v[j + 6]) = butterfly_step_v(v[j + 4], v[j + 6], m2[1]);
        }
        for j in 0..4 {
            (v[2 * j], v[2 * j + 1]) = butterfly_step_v(v[2 * j], v[2 * j + 1], m1[j]);
        }
    }
}

#[inline(always)]
pub(crate) unsafe fn transpose_radix8_8lanes_twiddles<L: Lane128>(
    v: &mut [L::V; 8],
    m4: Mul128<L>,
    m2: [Mul128<L>; 2],
    m1: [Mul128<L>; 4],
) {
    unsafe {
        for j in 0..4 {
            (v[2 * j], v[2 * j + 1]) = transpose_butterfly_step_v(v[2 * j], v[2 * j + 1], m1[j]);
        }
        for j in 0..2 {
            (v[j], v[j + 2]) = transpose_butterfly_step_v(v[j], v[j + 2], m2[0]);
            (v[j + 4], v[j + 6]) = transpose_butterfly_step_v(v[j + 4], v[j + 6], m2[1]);
        }
        for j in 0..4 {
            (v[j], v[j + 4]) = transpose_butterfly_step_v(v[j], v[j + 4], m4);
        }
    }
}

#[inline(always)]
pub(crate) unsafe fn radix8_rows_compact_body<L: Lane128>(
    rows: &mut [[L::V; 8]],
    m4: Mul128<L>,
    m2_0: Mul128<L>,
    m1_0: Mul128<L>,
    p2: Mul128<L>,
    p4: Mul128<L>,
) {
    let len = rows.len();
    assert!(len >= 1);
    unsafe {
        let m2_1 = m2_0.xor(p2);
        let m1_1 = m1_0.xor(p2);
        let m1_2 = m1_0.xor(p4);
        let m1_3 = m1_1.xor(p4);
        let m2 = [m2_0, m2_1];
        let m1 = [m1_0, m1_1, m1_2, m1_3];
        for row in rows.iter_mut() {
            radix8_8lanes_twiddles(row, m4, m2, m1);
        }
    }
    assert_eq!(rows.len(), len);
}

#[inline(always)]
pub(crate) unsafe fn radix8_rows_partial_body<L: Lane128>(
    rows: &mut [[L::V; 8]],
    m4: Mul128<L>,
    m2_0: Mul128<L>,
    m1_0: Mul128<L>,
    p2: Mul128<L>,
    p4: Mul128<L>,
    octants: usize,
) {
    let len = rows.len();
    assert!(len >= 1 && (1..=8).contains(&octants));
    unsafe {
        for row in rows.iter_mut() {
            radix8_8lanes_partial(row, m4, m2_0, m1_0, p2, p4, octants);
        }
    }
    assert_eq!(rows.len(), len);
}

#[inline(always)]
pub(crate) unsafe fn radix8_8lanes_compact<L: Lane128>(
    v: &mut [L::V; 8],
    m4: Mul128<L>,
    m2_0: Mul128<L>,
    m1_0: Mul128<L>,
    p2: Mul128<L>,
    p4: Mul128<L>,
) {
    unsafe {
        for j in 0..4 {
            (v[j], v[j + 4]) = butterfly_step_v(v[j], v[j + 4], m4);
        }
        let m2_1 = m2_0.xor(p2);
        for j in 0..2 {
            (v[j], v[j + 2]) = butterfly_step_v(v[j], v[j + 2], m2_0);
            (v[j + 4], v[j + 6]) = butterfly_step_v(v[j + 4], v[j + 6], m2_1);
        }
        (v[0], v[1]) = butterfly_step_v(v[0], v[1], m1_0);
        let m1_1 = m1_0.xor(p2);
        (v[2], v[3]) = butterfly_step_v(v[2], v[3], m1_1);
        let m1_3 = m1_1.xor(p4);
        (v[6], v[7]) = butterfly_step_v(v[6], v[7], m1_3);
        let m1_2 = m1_0.xor(p4);
        (v[4], v[5]) = butterfly_step_v(v[4], v[5], m1_2);
    }
}

#[inline(always)]
pub(crate) unsafe fn transpose_radix8_8lanes_compact<L: Lane128>(
    v: &mut [L::V; 8],
    m4: Mul128<L>,
    m2_0: Mul128<L>,
    m1_0: Mul128<L>,
    p2: Mul128<L>,
    p4: Mul128<L>,
) {
    unsafe {
        (v[0], v[1]) = transpose_butterfly_step_v(v[0], v[1], m1_0);
        let m1_1 = m1_0.xor(p2);
        (v[2], v[3]) = transpose_butterfly_step_v(v[2], v[3], m1_1);
        let m1_3 = m1_1.xor(p4);
        (v[6], v[7]) = transpose_butterfly_step_v(v[6], v[7], m1_3);
        let m1_2 = m1_0.xor(p4);
        (v[4], v[5]) = transpose_butterfly_step_v(v[4], v[5], m1_2);
        let m2_1 = m2_0.xor(p2);
        for j in 0..2 {
            (v[j], v[j + 2]) = transpose_butterfly_step_v(v[j], v[j + 2], m2_0);
            (v[j + 4], v[j + 6]) = transpose_butterfly_step_v(v[j + 4], v[j + 6], m2_1);
        }
        for j in 0..4 {
            (v[j], v[j + 4]) = transpose_butterfly_step_v(v[j], v[j + 4], m4);
        }
    }
}

#[inline(always)]
pub(crate) unsafe fn strided_rows(first: *const u128, stride: usize, len: usize) -> [*const u128; 8] {
    if len == 0 {
        return [first; 8];
    }
    assert!(len <= stride);
    unsafe {
        [
            first,
            first.add(stride),
            first.add(2 * stride),
            first.add(3 * stride),
            first.add(4 * stride),
            first.add(5 * stride),
            first.add(6 * stride),
            first.add(7 * stride),
        ]
    }
}

#[inline(always)]
pub(crate) unsafe fn strided_rows_mut(first: *mut u128, stride: usize, len: usize) -> [*mut u128; 8] {
    unsafe { strided_rows(first, stride, len).map(<*const u128>::cast_mut) }
}

#[inline(always)]
unsafe fn load_runs_8<W: Lane128>(rows: [*const u128; 8], at: usize) -> [W::V; 8] {
    unsafe {
        [
            W::load_run(rows[0].add(at)),
            W::load_run(rows[1].add(at)),
            W::load_run(rows[2].add(at)),
            W::load_run(rows[3].add(at)),
            W::load_run(rows[4].add(at)),
            W::load_run(rows[5].add(at)),
            W::load_run(rows[6].add(at)),
            W::load_run(rows[7].add(at)),
        ]
    }
}

#[inline(always)]
unsafe fn store_runs_8<W: Lane128>(rows: [*mut u128; 8], at: usize, runs: [W::V; 8]) {
    unsafe {
        for k in 0..8 {
            W::store_run(rows[k].add(at), runs[k]);
        }
    }
}

#[inline(always)]
pub(crate) unsafe fn wide_butterfly<L: Lane128, const TRANSPOSE: bool>(
    lp: *mut u128,
    hp: *mut u128,
    len: usize,
    p: Mul128<L>,
) -> usize {
    const { assert!(size_of::<<L::W as Lane128>::V>() == 16 * <L::W as Lane128>::LANES) };
    let lanes = <L::W as Lane128>::LANES;
    if lanes == 1 {
        return 0;
    }
    let runs = len / lanes;
    unsafe {
        let wp = p.widen();
        for run in 0..runs {
            let at = run * lanes;
            let (a, b) = (<L::W as Lane128>::load_run(lp.add(at)), <L::W as Lane128>::load_run(hp.add(at)));
            let (na, nb) = if TRANSPOSE {
                transpose_butterfly_step_v::<L::W>(a, b, wp)
            } else {
                butterfly_step_v::<L::W>(a, b, wp)
            };
            <L::W as Lane128>::store_run(lp.add(at), na);
            <L::W as Lane128>::store_run(hp.add(at), nb);
        }
    }
    let done = runs * lanes;
    assert!(done.is_multiple_of(lanes) && done <= len && len - done < lanes);
    done
}

#[inline(always)]
pub(crate) unsafe fn wide_radix8_twiddles<L: Lane128, const TRANSPOSE: bool>(
    sp: [*const u128; 8],
    dp: [*mut u128; 8],
    len: usize,
    m4: Mul128<L>,
    m2: [Mul128<L>; 2],
    m1: [Mul128<L>; 4],
) -> usize {
    const { assert!(size_of::<<L::W as Lane128>::V>() == 16 * <L::W as Lane128>::LANES) };
    let lanes = <L::W as Lane128>::LANES;
    if lanes == 1 {
        return 0;
    }
    let runs = len / lanes;
    unsafe {
        let wm4 = m4.widen();
        let wm2 = [m2[0].widen(), m2[1].widen()];
        let wm1 = [m1[0].widen(), m1[1].widen(), m1[2].widen(), m1[3].widen()];
        for run in 0..runs {
            let at = run * lanes;
            let mut v = load_runs_8::<L::W>(sp, at);
            if TRANSPOSE {
                transpose_radix8_8lanes_twiddles::<L::W>(&mut v, wm4, wm2, wm1);
            } else {
                radix8_8lanes_twiddles::<L::W>(&mut v, wm4, wm2, wm1);
            }
            store_runs_8::<L::W>(dp, at, v);
        }
    }
    let done = runs * lanes;
    assert!(done.is_multiple_of(lanes) && done <= len && len - done < lanes);
    done
}

#[inline(always)]
pub(crate) unsafe fn wide_radix8_zero_prefix<L: Lane128>(
    sp: [*const u128; 8],
    dp: [*mut u128; 8],
    len: usize,
    m2_1: Mul128<L>,
    m1_1: Mul128<L>,
    m1_2: Mul128<L>,
    m1_3: Mul128<L>,
) -> usize {
    const { assert!(size_of::<<L::W as Lane128>::V>() == 16 * <L::W as Lane128>::LANES) };
    let lanes = <L::W as Lane128>::LANES;
    if lanes == 1 {
        return 0;
    }
    let runs = len / lanes;
    unsafe {
        let (w2_1, w1_1, w1_2, w1_3) = (m2_1.widen(), m1_1.widen(), m1_2.widen(), m1_3.widen());
        for run in 0..runs {
            let at = run * lanes;
            let mut v = load_runs_8::<L::W>(sp, at);
            radix8_8lanes_zero_prefix::<L::W>(&mut v, w2_1, w1_1, w1_2, w1_3);
            store_runs_8::<L::W>(dp, at, v);
        }
    }
    let done = runs * lanes;
    assert!(done.is_multiple_of(lanes) && done <= len && len - done < lanes);
    done
}

pub const LANES_MAX: usize = 4;

#[inline(always)]
pub(crate) unsafe fn fold_lanes<W: Lane128>(v: W::V) -> u128 {
    const { assert!(W::LANES <= LANES_MAX && size_of::<W::V>() == 16 * W::LANES) };
    let mut lanes = [0u128; LANES_MAX];
    unsafe { W::store_run(lanes.as_mut_ptr(), v) };
    assert!(lanes[W::LANES..].iter().all(|&lane| lane == 0));
    lanes[0] ^ lanes[1] ^ lanes[2] ^ lanes[3]
}

#[inline(always)]
pub(crate) unsafe fn wide_xor<L: Lane128>(dp: *mut u128, sp: *const u128, len: usize) -> usize {
    const { assert!(size_of::<<L::W as Lane128>::V>() == 16 * <L::W as Lane128>::LANES) };
    let lanes = <L::W as Lane128>::LANES;
    if lanes == 1 {
        return 0;
    }
    let head = ((dp.addr() / 16).wrapping_neg() % lanes).min(len);
    let runs = (len - head) / lanes;
    let tail = head + runs * lanes;
    unsafe {
        for i in 0..head {
            *dp.add(i) ^= *sp.add(i);
        }
        for quad in 0..runs / 4 {
            for k in 0..4 {
                let at = head + (4 * quad + k) * lanes;
                let (d, s) =
                    (<L::W as Lane128>::load_run(dp.add(at)), <L::W as Lane128>::load_run(sp.add(at)));
                <L::W as Lane128>::store_run(dp.add(at), <L::W as Lane128>::xor(d, s));
            }
        }
        for run in runs / 4 * 4..runs {
            let at = head + run * lanes;
            let (d, s) = (<L::W as Lane128>::load_run(dp.add(at)), <L::W as Lane128>::load_run(sp.add(at)));
            <L::W as Lane128>::store_run(dp.add(at), <L::W as Lane128>::xor(d, s));
        }
        for i in tail..len {
            *dp.add(i) ^= *sp.add(i);
        }
    }
    assert!(head < lanes && tail <= len && len - tail < lanes);
    len
}

#[inline(always)]
pub(crate) unsafe fn wide_scale<L: Lane128>(
    sp: *const u128,
    dp: *mut u128,
    len: usize,
    p: Mul128<L>,
) -> usize {
    const { assert!(size_of::<<L::W as Lane128>::V>() == 16 * <L::W as Lane128>::LANES) };
    let lanes = <L::W as Lane128>::LANES;
    if lanes == 1 {
        return 0;
    }
    let runs = len / lanes;
    unsafe {
        let wp = p.widen();
        for run in 0..runs {
            let at = run * lanes;
            <L::W as Lane128>::store_run(dp.add(at), wp.mul_v(<L::W as Lane128>::load_run(sp.add(at))));
        }
    }
    let done = runs * lanes;
    assert!(done.is_multiple_of(lanes) && done <= len && len - done < lanes);
    done
}

#[inline(always)]
pub(crate) unsafe fn wide_copy_scale<L: Lane128>(
    lp: *mut u128,
    hp: *mut u128,
    len: usize,
    p: Mul128<L>,
) -> usize {
    const { assert!(size_of::<<L::W as Lane128>::V>() == 16 * <L::W as Lane128>::LANES) };
    let lanes = <L::W as Lane128>::LANES;
    if lanes == 1 {
        return 0;
    }
    let runs = len / lanes;
    unsafe {
        let wp = p.widen();
        for run in 0..runs {
            let at = run * lanes;
            let v = <L::W as Lane128>::load_run(hp.add(at));
            <L::W as Lane128>::store_run(lp.add(at), v);
            <L::W as Lane128>::store_run(hp.add(at), wp.mul_v(v));
        }
    }
    let done = runs * lanes;
    assert!(done.is_multiple_of(lanes) && done <= len && len - done < lanes);
    done
}

#[inline(always)]
pub(crate) unsafe fn wide_radix4<L: Lane128, const ZERO_PREFIX: bool>(
    rows: [*mut u128; 4],
    len: usize,
    p: [Mul128<L>; 3],
) -> usize {
    const { assert!(size_of::<<L::W as Lane128>::V>() == 16 * <L::W as Lane128>::LANES) };
    let lanes = <L::W as Lane128>::LANES;
    if lanes == 1 {
        return 0;
    }
    let runs = len / lanes;
    unsafe {
        let (wp, wp0, wp1) = (p[0].widen(), p[1].widen(), p[2].widen());
        for run in 0..runs {
            let at = run * lanes;
            let (a0, a1) =
                (<L::W as Lane128>::load_run(rows[0].add(at)), <L::W as Lane128>::load_run(rows[1].add(at)));
            let (a2, a3) =
                (<L::W as Lane128>::load_run(rows[2].add(at)), <L::W as Lane128>::load_run(rows[3].add(at)));
            let (b1, (b2, b3)) = if ZERO_PREFIX {
                let (t2, t3) = (<L::W as Lane128>::xor(a2, a0), <L::W as Lane128>::xor(a3, a1));
                (<L::W as Lane128>::xor(a1, a0), butterfly_step_v::<L::W>(t2, t3, wp1))
            } else {
                let (t0, t2) = butterfly_step_v::<L::W>(a0, a2, wp);
                let (t1, t3) = butterfly_step_v::<L::W>(a1, a3, wp);
                let (b0, b1) = butterfly_step_v::<L::W>(t0, t1, wp0);
                <L::W as Lane128>::store_run(rows[0].add(at), b0);
                (b1, butterfly_step_v::<L::W>(t2, t3, wp1))
            };
            <L::W as Lane128>::store_run(rows[1].add(at), b1);
            <L::W as Lane128>::store_run(rows[2].add(at), b2);
            <L::W as Lane128>::store_run(rows[3].add(at), b3);
        }
    }
    let done = runs * lanes;
    assert!(done.is_multiple_of(lanes) && done <= len && len - done < lanes);
    done
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LaneMethods {
    pub lanes: usize,
    pub has_carryless_mul: bool,
    pub zero: [u128; LANES_MAX],
    pub modulus: [u128; LANES_MAX],
    pub broadcast: [u128; LANES_MAX],
    pub first: u128,
    pub pack_v: [u128; LANES_MAX],
    pub xor: [u128; LANES_MAX],
    pub xor3: [u128; LANES_MAX],
    pub swap_lanes: [u128; LANES_MAX],
    pub zip_lo: [u128; LANES_MAX],
    pub zip_hi: [u128; LANES_MAX],
    pub mul_low: [u128; LANES_MAX],
    pub mul_high: [u128; LANES_MAX],
    pub shift_up: [u128; LANES_MAX],
    pub shift_down: [u128; LANES_MAX],
    pub split_x7: [[u128; LANES_MAX]; 2],
    pub reduce: [u128; LANES_MAX],
    pub reduce_karatsuba: [u128; LANES_MAX],
    pub mul_x121: [u128; LANES_MAX],
    pub full_product: [[u128; LANES_MAX]; 2],
    pub product_karatsuba: [u128; LANES_MAX],
    pub product_twiddle: [u128; LANES_MAX],
}

#[inline(always)]
unsafe fn store_lanes<L: Lane128>(v: L::V) -> [u128; LANES_MAX] {
    const { assert!(L::LANES >= 1 && L::LANES <= LANES_MAX && size_of::<L::V>() == 16 * L::LANES) };
    let mut lanes = [0u128; LANES_MAX];
    unsafe { L::store_run(lanes.as_mut_ptr(), v) };
    assert!(lanes[L::LANES..].iter().all(|&lane| lane == 0));
    lanes
}

#[inline(always)]
unsafe fn product_karatsuba<L: Lane128>(a: L::V, b: L::V) -> L::V {
    unsafe {
        let bs = L::swap_lanes(b);
        let middle = L::xor(L::mul_low(a, bs), L::mul_high(a, bs));
        L::reduce_karatsuba(L::mul_low(a, b), middle, L::mul_high(a, b))
    }
}

#[inline(always)]
unsafe fn product_twiddle<L: Lane128>(a: L::V, b: L::V) -> L::V {
    unsafe {
        let m = L::modulus();
        let b_x64 = L::xor(L::shift_up(b), L::mul_high(b, m));
        let (b_lo, b_hi) = (L::pack_v(L::zip_lo(b, b_x64)), L::pack_v(L::zip_hi(b, b_x64)));
        let low = L::xor(L::mul_low(a, b_lo), L::mul_high(a, b_lo));
        let middle = L::xor(L::mul_low(a, b_hi), L::mul_high(a, b_hi));
        L::xor3(low, L::shift_up(middle), L::mul_high(middle, m))
    }
}

#[inline(always)]
pub(crate) unsafe fn lane_methods<L: Lane128>(
    a: &[u128; LANES_MAX],
    b: &[u128; LANES_MAX],
    c: &[u128; LANES_MAX],
) -> LaneMethods {
    const { assert!(L::LANES >= 1 && L::LANES <= LANES_MAX) };
    unsafe {
        let (x, y, z) = (L::load_run(a.as_ptr()), L::load_run(b.as_ptr()), L::load_run(c.as_ptr()));
        let (split_low, split_high) = L::split_x7(x);
        let (product_low, product_high) = L::full_product(x, y);
        let methods = LaneMethods {
            lanes: L::LANES,
            has_carryless_mul: L::HAS_CLMUL,
            zero: store_lanes::<L>(L::zero()),
            modulus: store_lanes::<L>(L::modulus()),
            broadcast: store_lanes::<L>(L::load(a[0])),
            first: L::store(x),
            pack_v: store_lanes::<L>(L::pack_v(x)),
            xor: store_lanes::<L>(L::xor(x, y)),
            xor3: store_lanes::<L>(L::xor3(x, y, z)),
            swap_lanes: store_lanes::<L>(L::swap_lanes(x)),
            zip_lo: store_lanes::<L>(L::zip_lo(x, y)),
            zip_hi: store_lanes::<L>(L::zip_hi(x, y)),
            mul_low: store_lanes::<L>(L::mul_low(x, y)),
            mul_high: store_lanes::<L>(L::mul_high(x, y)),
            shift_up: store_lanes::<L>(L::shift_up(x)),
            shift_down: store_lanes::<L>(L::shift_down(x)),
            split_x7: [store_lanes::<L>(split_low), store_lanes::<L>(split_high)],
            reduce: store_lanes::<L>(L::reduce(x, y)),
            reduce_karatsuba: store_lanes::<L>(L::reduce_karatsuba(x, y, z)),
            mul_x121: store_lanes::<L>(L::mul_x121(x)),
            full_product: [store_lanes::<L>(product_low), store_lanes::<L>(product_high)],
            product_karatsuba: store_lanes::<L>(product_karatsuba::<L>(x, y)),
            product_twiddle: store_lanes::<L>(product_twiddle::<L>(x, y)),
        };
        assert!(methods.lanes == L::LANES && methods.has_carryless_mul == L::HAS_CLMUL);
        methods
    }
}
