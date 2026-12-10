use super::lane128::{
    Acc128, KernelHooks, Lane128, Mul128, Mul256, WideAcc256, radix8_8lanes_compact, radix8_8lanes_partial,
    radix8_8lanes_twiddles, radix8_8lanes_zero_prefix, reduce_256, reduce_lm, square_128, square_256,
    strided_rows, strided_rows_mut, transpose_butterfly_step_v, transpose_radix8_8lanes_compact,
    transpose_radix8_8lanes_twiddles, wide_butterfly, wide_copy_scale, wide_radix4, wide_radix8_twiddles,
    wide_radix8_zero_prefix, wide_scale, wide_xor,
};
use crate::field::{Field, Gf2_256};
use std::mem::MaybeUninit;

#[inline(always)]
unsafe fn load_256<L: Lane128>(x: Gf2_256) -> (L::V, L::V) {
    unsafe { (L::load(x.0), L::load(x.1)) }
}

#[inline(always)]
unsafe fn store_256<L: Lane128>(x: (L::V, L::V)) -> Gf2_256 {
    unsafe { Gf2_256(L::store(x.0), L::store(x.1)) }
}

#[inline(always)]
fn elements_done(limbs_done: usize, len: usize) -> usize {
    assert!(limbs_done.is_multiple_of(2) && limbs_done <= 2 * len);
    limbs_done / 2
}

#[inline(always)]
unsafe fn load_tw5<L: Lane128>(tw: &[(u128, u128); 5]) -> [Mul128<L>; 5] {
    unsafe {
        [
            Mul128::from_pair(tw[0].0, tw[0].1),
            Mul128::from_pair(tw[1].0, tw[1].1),
            Mul128::from_pair(tw[2].0, tw[2].1),
            Mul128::from_pair(tw[3].0, tw[3].1),
            Mul128::from_pair(tw[4].0, tw[4].1),
        ]
    }
}

#[inline(always)]
fn split_octants_mut(values: &mut [Gf2_256]) -> [&mut [Gf2_256]; 8] {
    let e = values.len() / 8;
    let (a, b) = values.split_at_mut(4 * e);
    let (a0, a1) = a.split_at_mut(2 * e);
    let (b0, b1) = b.split_at_mut(2 * e);
    let (v0, v1) = a0.split_at_mut(e);
    let (v2, v3) = a1.split_at_mut(e);
    let (v4, v5) = b0.split_at_mut(e);
    let (v6, v7) = b1.split_at_mut(e);
    [v0, v1, v2, v3, v4, v5, v6, v7]
}

#[inline(always)]
fn split_octants_ref(values: &[Gf2_256]) -> [&[Gf2_256]; 8] {
    let e = values.len() / 8;
    [
        &values[0..e],
        &values[e..2 * e],
        &values[2 * e..3 * e],
        &values[3 * e..4 * e],
        &values[4 * e..5 * e],
        &values[5 * e..6 * e],
        &values[6 * e..7 * e],
        &values[7 * e..8 * e],
    ]
}

#[inline(always)]
fn split_high_octants(novel_high: &[Gf2_256], e: usize) -> [&[Gf2_256]; 8] {
    std::array::from_fn(|k| {
        let start = k * e;
        if start < novel_high.len() { &novel_high[start..novel_high.len().min(start + e)] } else { &[] }
    })
}

#[inline(always)]
unsafe fn eval_horner_4way_base<L: Lane128>(coefficients: &[Gf2_256], x: u128) -> Gf2_256 {
    let len = coefficients.len();
    assert!(len >= 4);
    unsafe {
        let px = Mul128::<L>::new(x);
        let px4 = Mul128::<L>::new(square_128::<L>(square_128::<L>(x)));
        let rem = len & 3;
        let full = len - rem;
        let mut a0 = [L::zero(); 4];
        let mut a1 = [L::zero(); 4];
        for k in 0..rem {
            let (c0, c1) = load_256::<L>(coefficients[full + k]);
            a0[k] = c0;
            a1[k] = c1;
        }
        let (chunks, _) = coefficients[..full].as_chunks::<4>();
        assert_eq!(chunks.len() * 4, full);
        for chunk in chunks.iter().rev() {
            for k in 0..4 {
                let (c0, c1) = load_256::<L>(chunk[k]);
                a0[k] = px4.mul_xor_v(c0, a0[k]);
                a1[k] = px4.mul_xor_v(c1, a1[k]);
            }
        }
        let (mut r0, mut r1) = (L::zero(), L::zero());
        for k in (0..4).rev() {
            r0 = px.mul_xor_v(a0[k], r0);
            r1 = px.mul_xor_v(a1[k], r1);
        }
        store_256::<L>((r0, r1))
    }
}

#[inline(always)]
pub(crate) unsafe fn eval_horner_blocked_base_body<L: Lane128>(coefficients: &[Gf2_256], x: u128) -> Gf2_256 {
    const BLOCK: usize = 32;
    let len = coefficients.len();
    assert!(len >= 2 * BLOCK);
    unsafe {
        let px = Mul128::<L>::new(x);
        let mut p = [L::zero(); BLOCK];
        let mut ps = [L::zero(); BLOCK];
        let mut cur = L::load(1);
        for k in 0..BLOCK {
            p[k] = L::pack_v(cur);
            ps[k] = L::pack_v(Acc128::<L>::precompute_aux(cur));
            cur = px.mul_v(cur);
        }
        let px32 = Mul128::<L>::new(L::store(cur));
        let rem = len % BLOCK;
        let full = len - rem;
        let mut t0 = Acc128::<L>::zero();
        let mut t1 = Acc128::<L>::zero();
        for k in 0..rem {
            t0.add_product_pre(L::load(coefficients[full + k].0), p[k], ps[k]);
            t1.add_product_pre(L::load(coefficients[full + k].1), p[k], ps[k]);
        }
        let mut acc0 = t0.reduce();
        let mut acc1 = t1.reduce();
        let (blocks, _) = coefficients[..full].as_chunks::<BLOCK>();
        assert_eq!(blocks.len() * BLOCK, full);
        for chunk in blocks.iter().rev() {
            let mut a0 = Acc128::<L>::zero();
            let mut b0 = Acc128::<L>::zero();
            let mut a1 = Acc128::<L>::zero();
            let mut b1 = Acc128::<L>::zero();
            for j in 0..(BLOCK / 4) {
                let k = 4 * j;
                a0.add_product_pre(L::load(chunk[k].0), p[k], ps[k]);
                b0.add_product_pre(L::load(chunk[k].1), p[k], ps[k]);
                a1.add_product_pre(L::load(chunk[k + 1].0), p[k + 1], ps[k + 1]);
                b1.add_product_pre(L::load(chunk[k + 1].1), p[k + 1], ps[k + 1]);
                a0.add_product_pre(L::load(chunk[k + 2].0), p[k + 2], ps[k + 2]);
                b0.add_product_pre(L::load(chunk[k + 2].1), p[k + 2], ps[k + 2]);
                a1.add_product_pre(L::load(chunk[k + 3].0), p[k + 3], ps[k + 3]);
                b1.add_product_pre(L::load(chunk[k + 3].1), p[k + 3], ps[k + 3]);
            }
            acc0 = px32.mul_xor_v(a0.merge(a1).reduce(), acc0);
            acc1 = px32.mul_xor_v(b0.merge(b1).reduce(), acc1);
        }
        store_256::<L>((acc0, acc1))
    }
}

#[inline(always)]
pub(crate) unsafe fn eval_horner_blocked_full_body<L: Lane128>(
    coefficients: &[Gf2_256],
    x: Gf2_256,
) -> Gf2_256 {
    const BLOCK: usize = 32;
    let len = coefficients.len();
    assert!(len >= 2 * BLOCK);
    unsafe {
        let px = Mul256::<L>::new(x.0, x.1);
        let mut p0 = [L::zero(); BLOCK];
        let mut p1 = [L::zero(); BLOCK];
        let mut p01 = [L::zero(); BLOCK];
        let mut p0s = [L::zero(); BLOCK];
        let mut p1s = [L::zero(); BLOCK];
        let mut p01s = [L::zero(); BLOCK];
        let mut cur = (L::load(1), L::zero());
        for k in 0..BLOCK {
            let sum = L::xor(cur.0, cur.1);
            p0[k] = L::pack_v(cur.0);
            p1[k] = L::pack_v(cur.1);
            p01[k] = L::pack_v(sum);
            p0s[k] = L::pack_v(Acc128::<L>::precompute_aux(cur.0));
            p1s[k] = L::pack_v(Acc128::<L>::precompute_aux(cur.1));
            p01s[k] = L::pack_v(Acc128::<L>::precompute_aux(sum));
            cur = px.mul_pair(cur.0, cur.1);
        }
        let px32 = Mul256::<L>::new(L::store(cur.0), L::store(cur.1));
        let rem = len % BLOCK;
        let full = len - rem;
        let mut tac = Acc128::<L>::zero();
        let mut tbd = Acc128::<L>::zero();
        let mut tcr = Acc128::<L>::zero();
        for k in 0..rem {
            let (a, b) = load_256::<L>(coefficients[full + k]);
            tac.add_product_pre(a, p0[k], p0s[k]);
            tbd.add_product_pre(b, p1[k], p1s[k]);
            tcr.add_product_pre(L::xor(a, b), p01[k], p01s[k]);
        }
        let mut acc = reduce_256::<L>(tac.to_wide(), tbd.to_wide(), tcr.to_wide());
        let (blocks, _) = coefficients[..full].as_chunks::<BLOCK>();
        assert_eq!(blocks.len() * BLOCK, full);
        for chunk in blocks.iter().rev() {
            let mut ac = Acc128::<L>::zero();
            let mut bd = Acc128::<L>::zero();
            let mut cr = Acc128::<L>::zero();
            for k in 0..BLOCK {
                let (a, b) = load_256::<L>(chunk[k]);
                ac.add_product_pre(a, p0[k], p0s[k]);
                bd.add_product_pre(b, p1[k], p1s[k]);
                cr.add_product_pre(L::xor(a, b), p01[k], p01s[k]);
            }
            let (b_lo, b_hi) = reduce_256::<L>(ac.to_wide(), bd.to_wide(), cr.to_wide());
            acc = px32.mul_xor_pair(b_lo, b_hi, acc.0, acc.1);
        }
        store_256::<L>(acc)
    }
}

#[inline(always)]
pub(crate) unsafe fn inner_product<L: Lane128>(a: &[Gf2_256], b: &[Gf2_256]) -> Gf2_256 {
    assert_eq!(a.len(), b.len());
    unsafe {
        let mut acc0 = WideAcc256::<L>::zero();
        let mut acc1 = WideAcc256::<L>::zero();
        let (ac, ar) = a.as_chunks::<2>();
        let (bc, br) = b.as_chunks::<2>();
        for (x, y) in ac.iter().zip(bc) {
            acc0.add_product(x[0], y[0]);
            acc1.add_product(x[1], y[1]);
        }
        let mut acc = acc0.merge(acc1);
        for (x, y) in ar.iter().zip(br) {
            acc.add_product(*x, *y);
        }
        assert_eq!(ar.len(), br.len());
        acc.finish()
    }
}

#[inline(always)]
pub(crate) unsafe fn round_coefficients<L: Lane128>(
    a_low: &[Gf2_256],
    a_high: &[Gf2_256],
    b_low: &[Gf2_256],
    b_high: &[Gf2_256],
) -> (Gf2_256, Gf2_256) {
    let len = a_low.len();
    assert!(a_high.len() == len && b_low.len() == len && b_high.len() == len);
    unsafe {
        let mut c_acc = WideAcc256::<L>::zero();
        let mut q_acc = WideAcc256::<L>::zero();
        let (al_c, al_r) = a_low.as_chunks::<2>();
        let (ah_c, ah_r) = a_high.as_chunks::<2>();
        let (bl_c, bl_r) = b_low.as_chunks::<2>();
        let (bh_c, bh_r) = b_high.as_chunks::<2>();
        for (((al, ah), bl), bh) in al_c.iter().zip(ah_c).zip(bl_c).zip(bh_c) {
            for k in 0..2 {
                let (al0, al1) = load_256::<L>(al[k]);
                let (ah0, ah1) = load_256::<L>(ah[k]);
                let (bl0, bl1) = load_256::<L>(bl[k]);
                let (bh0, bh1) = load_256::<L>(bh[k]);
                c_acc.add_product_v(al0, al1, bl0, bl1);
                q_acc.add_product_v(L::xor(ah0, al0), L::xor(ah1, al1), L::xor(bh0, bl0), L::xor(bh1, bl1));
            }
        }
        for i in 0..al_r.len() {
            let (al0, al1) = load_256::<L>(al_r[i]);
            let (ah0, ah1) = load_256::<L>(ah_r[i]);
            let (bl0, bl1) = load_256::<L>(bl_r[i]);
            let (bh0, bh1) = load_256::<L>(bh_r[i]);
            c_acc.add_product_v(al0, al1, bl0, bl1);
            q_acc.add_product_v(L::xor(ah0, al0), L::xor(ah1, al1), L::xor(bh0, bl0), L::xor(bh1, bl1));
        }
        assert_eq!(al_r.len(), bh_r.len());
        (c_acc.finish(), q_acc.finish())
    }
}

#[inline(always)]
pub(crate) unsafe fn fold_slice<L: Lane128>(low: &mut [Gf2_256], high: &[Gf2_256], challenge: Gf2_256) {
    let len = low.len();
    assert_eq!(len, high.len());
    if challenge == Gf2_256::ZERO {
        return;
    }
    unsafe {
        let p = Mul256::<L>::new(challenge.0, challenge.1);
        let (lc, lr) = low.as_chunks_mut::<2>();
        let (hc, hr) = high.as_chunks::<2>();
        for (lo, hi) in lc.iter_mut().zip(hc) {
            for k in 0..2 {
                let (l0, l1) = load_256::<L>(lo[k]);
                let (h0, h1) = load_256::<L>(hi[k]);
                lo[k] = store_256::<L>(p.mul_xor_pair(l0, l1, L::xor(h0, l0), L::xor(h1, l1)));
            }
        }
        for (lo, hi) in lr.iter_mut().zip(hr) {
            let (l0, l1) = load_256::<L>(*lo);
            let (h0, h1) = load_256::<L>(*hi);
            *lo = store_256::<L>(p.mul_xor_pair(l0, l1, L::xor(h0, l0), L::xor(h1, l1)));
        }
        assert_eq!(lr.len(), hr.len());
    }
}

#[inline(always)]
pub(crate) unsafe fn eq_extend_uninit<L: Lane128>(
    low: &mut [Gf2_256],
    high: &mut [MaybeUninit<Gf2_256>],
    coordinate: Gf2_256,
) {
    let len = low.len();
    assert_eq!(len, high.len());
    unsafe {
        let p = Mul256::<L>::new(coordinate.0, coordinate.1);
        let (lc, lr) = low.as_chunks_mut::<2>();
        let (hc, hr) = high.as_chunks_mut::<2>();
        for (lo, hi) in lc.iter_mut().zip(hc) {
            for k in 0..2 {
                let (l0, l1) = load_256::<L>(lo[k]);
                let (h0, h1) = p.mul_pair(l0, l1);
                hi[k].write(store_256::<L>((h0, h1)));
                lo[k] = store_256::<L>((L::xor(l0, h0), L::xor(l1, h1)));
            }
        }
        for (lo, hi) in lr.iter_mut().zip(&mut *hr) {
            let (l0, l1) = load_256::<L>(*lo);
            let (h0, h1) = p.mul_pair(l0, l1);
            hi.write(store_256::<L>((h0, h1)));
            *lo = store_256::<L>((L::xor(l0, h0), L::xor(l1, h1)));
        }
        assert_eq!(lr.len(), hr.len());
    }
}

#[inline(always)]
pub(crate) unsafe fn add_scaled_slice<L: Lane128>(dst: &mut [Gf2_256], src: &[Gf2_256], scale: Gf2_256) {
    let len = dst.len();
    assert_eq!(len, src.len());
    if scale == Gf2_256::ZERO {
        return;
    }
    unsafe {
        let p = Mul256::<L>::new(scale.0, scale.1);
        let (dc, dr) = dst.as_chunks_mut::<2>();
        let (sc, sr) = src.as_chunks::<2>();
        for (d, s) in dc.iter_mut().zip(sc) {
            for k in 0..2 {
                let (d0, d1) = load_256::<L>(d[k]);
                let (s0, s1) = load_256::<L>(s[k]);
                d[k] = store_256::<L>(p.mul_xor_pair(d0, d1, s0, s1));
            }
        }
        for (d, s) in dr.iter_mut().zip(sr) {
            let (d0, d1) = load_256::<L>(*d);
            let (s0, s1) = load_256::<L>(*s);
            *d = store_256::<L>(p.mul_xor_pair(d0, d1, s0, s1));
        }
        assert_eq!(dr.len(), sr.len());
    }
}

#[inline(always)]
pub(crate) unsafe fn scale_slice<L: Lane128>(dst: &mut [Gf2_256], scale: Gf2_256) {
    let len = dst.len();
    if scale == Gf2_256::ONE {
        return;
    }
    if scale == Gf2_256::ZERO {
        dst.fill(Gf2_256::ZERO);
        return;
    }
    unsafe {
        let p = Mul256::<L>::new(scale.0, scale.1);
        let (dc, dr) = dst.as_chunks_mut::<2>();
        for d in dc {
            for entry in d.iter_mut() {
                let (v0, v1) = load_256::<L>(*entry);
                *entry = store_256::<L>(p.mul_pair(v0, v1));
            }
        }
        for d in &mut *dr {
            let (v0, v1) = load_256::<L>(*d);
            *d = store_256::<L>(p.mul_pair(v0, v1));
        }
        assert!(len >= dr.len());
        assert!(dr.len() < 2);
    }
}

#[inline(always)]
pub(crate) unsafe fn scale_to_uninit<L: Lane128>(
    dst: &mut [MaybeUninit<Gf2_256>],
    src: &[Gf2_256],
    scale: Gf2_256,
) {
    let len = dst.len();
    assert_eq!(len, src.len());
    if scale == Gf2_256::ZERO {
        for d in dst {
            d.write(Gf2_256::ZERO);
        }
        return;
    }
    unsafe {
        let p = Mul256::<L>::new(scale.0, scale.1);
        let (dc, dr) = dst.as_chunks_mut::<2>();
        let (sc, sr) = src.as_chunks::<2>();
        for (d, s) in dc.iter_mut().zip(sc) {
            for k in 0..2 {
                let (s0, s1) = load_256::<L>(s[k]);
                d[k].write(store_256::<L>(p.mul_pair(s0, s1)));
            }
        }
        for (d, s) in dr.iter_mut().zip(sr) {
            let (s0, s1) = load_256::<L>(*s);
            d.write(store_256::<L>(p.mul_pair(s0, s1)));
        }
        assert_eq!(dr.len(), sr.len());
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn add_scaled_4_slice<L: Lane128>(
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
    let len = dst.len();
    assert!(s0.len() == len && s1.len() == len && s2.len() == len && s3.len() == len);
    unsafe {
        let p0 = Mul256::<L>::new(w0.0, w0.1);
        let p1 = Mul256::<L>::new(w1.0, w1.1);
        let p2 = Mul256::<L>::new(w2.0, w2.1);
        let p3 = Mul256::<L>::new(w3.0, w3.1);
        for i in 0..len {
            let (d0, d1) = load_256::<L>(dst[i]);
            let (a0, a1) = load_256::<L>(s0[i]);
            let (b0, b1) = load_256::<L>(s1[i]);
            let (c0, c1) = load_256::<L>(s2[i]);
            let (e0, e1) = load_256::<L>(s3[i]);
            let (r0_lo, r0_hi) = p0.mul_lm_pair(a0, a1);
            let (r1_lo, r1_hi) = p1.mul_lm_pair(b0, b1);
            let (r2_lo, r2_hi) = p2.mul_lm_pair(c0, c1);
            let (r3_lo, r3_hi) = p3.mul_lm_pair(e0, e1);
            let lo_l = L::xor3(d0, L::xor(r0_lo.0, r1_lo.0), L::xor(r2_lo.0, r3_lo.0));
            let lo_m = L::xor(L::xor(r0_lo.1, r1_lo.1), L::xor(r2_lo.1, r3_lo.1));
            let hi_l = L::xor3(d1, L::xor(r0_hi.0, r1_hi.0), L::xor(r2_hi.0, r3_hi.0));
            let hi_m = L::xor(L::xor(r0_hi.1, r1_hi.1), L::xor(r2_hi.1, r3_hi.1));
            dst[i] = store_256::<L>((reduce_lm::<L>(lo_l, lo_m), reduce_lm::<L>(hi_l, hi_m)));
        }
        assert_eq!(dst.len(), s3.len());
    }
}

#[inline(always)]
pub(crate) unsafe fn eval_horner_base<L: Lane128, H: KernelHooks<L>>(
    coefficients: &[Gf2_256],
    x: u128,
) -> Gf2_256 {
    let len = coefficients.len();
    if len <= 1 {
        return coefficients.first().copied().unwrap_or(Gf2_256::ZERO);
    }
    unsafe {
        if len >= 160 {
            return H::eval_horner_blocked_base_256(coefficients, x);
        }
        if len >= 4 {
            return eval_horner_4way_base::<L>(coefficients, x);
        }
        let px = Mul128::<L>::new(x);
        let acc = coefficients.iter().rev().fold((L::zero(), L::zero()), |acc, c| {
            (px.mul_xor_v(L::load(c.0), acc.0), px.mul_xor_v(L::load(c.1), acc.1))
        });
        assert!(len < 4);
        store_256::<L>(acc)
    }
}

#[inline(always)]
pub(crate) unsafe fn eval_horner_slice<L: Lane128, H: KernelHooks<L>>(
    coefficients: &[Gf2_256],
    x: Gf2_256,
) -> Gf2_256 {
    unsafe {
        if x.1 == 0 {
            return eval_horner_base::<L, H>(coefficients, x.0);
        }
        let len = coefficients.len();
        if len <= 1 {
            return coefficients.first().copied().unwrap_or(Gf2_256::ZERO);
        }
        if len >= 64 {
            return H::eval_horner_blocked_full_256(coefficients, x);
        }
        let px = Mul256::<L>::new(x.0, x.1);
        let acc = coefficients.iter().rev().fold((L::zero(), L::zero()), |acc, c| {
            let (c0, c1) = load_256::<L>(*c);
            px.mul_xor_pair(c0, c1, acc.0, acc.1)
        });
        assert!(len < 64);
        store_256::<L>(acc)
    }
}

#[inline(always)]
unsafe fn add_powers_base<L: Lane128>(target: &mut [Gf2_256], x: u128, scale: Gf2_256) {
    let len = target.len();
    assert!(len >= 1);
    unsafe {
        let px = Mul128::<L>::new(x);
        if len < 8 {
            let mut cur = load_256::<L>(scale);
            for entry in target {
                let (t0, t1) = load_256::<L>(*entry);
                *entry = store_256::<L>((L::xor(t0, cur.0), L::xor(t1, cur.1)));
                cur = (px.mul_v(cur.0), px.mul_v(cur.1));
            }
            assert!(len < 8);
            return;
        }
        let mut s = [load_256::<L>(scale); 4];
        for k in 1..4 {
            s[k] = (px.mul_v(s[k - 1].0), px.mul_v(s[k - 1].1));
        }
        let px4 = Mul128::<L>::new(square_128::<L>(square_128::<L>(x)));
        let (chunks, rem) = target.as_chunks_mut::<4>();
        for chunk in chunks {
            for k in 0..4 {
                let (t0, t1) = load_256::<L>(chunk[k]);
                chunk[k] = store_256::<L>((L::xor(t0, s[k].0), L::xor(t1, s[k].1)));
                s[k] = (px4.mul_v(s[k].0), px4.mul_v(s[k].1));
            }
        }
        let mut cur = s[0];
        for entry in &mut *rem {
            let (t0, t1) = load_256::<L>(*entry);
            *entry = store_256::<L>((L::xor(t0, cur.0), L::xor(t1, cur.1)));
            cur = (px.mul_v(cur.0), px.mul_v(cur.1));
        }
        assert!(rem.len() < 4);
    }
}

#[inline(always)]
pub(crate) unsafe fn add_powers_slice<L: Lane128>(target: &mut [Gf2_256], x: Gf2_256, scale: Gf2_256) {
    let len = target.len();
    if len == 0 {
        return;
    }
    if len == 1 {
        target[0] += scale;
        return;
    }
    unsafe {
        if x.1 == 0 {
            return add_powers_base::<L>(target, x.0, scale);
        }
        let px = Mul256::<L>::new(x.0, x.1);
        if len < 8 {
            let mut cur = load_256::<L>(scale);
            for entry in target {
                let (t0, t1) = load_256::<L>(*entry);
                *entry = store_256::<L>((L::xor(t0, cur.0), L::xor(t1, cur.1)));
                cur = px.mul_pair(cur.0, cur.1);
            }
            assert!(len < 8);
            return;
        }
        let mut s = [load_256::<L>(scale); 4];
        for k in 1..4 {
            s[k] = px.mul_pair(s[k - 1].0, s[k - 1].1);
        }
        let x4 = square_256::<L>(square_256::<L>(x));
        let px4 = Mul256::<L>::new(x4.0, x4.1);
        let (chunks, rem) = target.as_chunks_mut::<4>();
        for chunk in chunks {
            for k in 0..4 {
                let (t0, t1) = load_256::<L>(chunk[k]);
                chunk[k] = store_256::<L>((L::xor(t0, s[k].0), L::xor(t1, s[k].1)));
                s[k] = px4.mul_pair(s[k].0, s[k].1);
            }
        }
        let mut cur = s[0];
        for entry in &mut *rem {
            let (t0, t1) = load_256::<L>(*entry);
            *entry = store_256::<L>((L::xor(t0, cur.0), L::xor(t1, cur.1)));
            cur = px.mul_pair(cur.0, cur.1);
        }
        assert!(rem.len() < 4);
    }
}

#[inline(always)]
pub(crate) unsafe fn xor_slice<L: Lane128>(dst: &mut [Gf2_256], src: &[Gf2_256]) {
    let len = dst.len();
    assert_eq!(len, src.len());
    unsafe {
        let limbs = wide_xor::<L>(dst.as_mut_ptr().cast(), src.as_ptr().cast(), 2 * len);
        let done = elements_done(limbs, len);
        let (dst, src) = (&mut dst[done..], &src[done..]);
        let (dc, dr) = dst.as_chunks_mut::<4>();
        let (sc, sr) = src.as_chunks::<4>();
        for (d, s) in dc.iter_mut().zip(sc) {
            for k in 0..4 {
                let (d0, d1) = load_256::<L>(d[k]);
                let (s0, s1) = load_256::<L>(s[k]);
                d[k] = store_256::<L>((L::xor(d0, s0), L::xor(d1, s1)));
            }
        }
        for (d, s) in dr.iter_mut().zip(sr) {
            let (d0, d1) = load_256::<L>(*d);
            let (s0, s1) = load_256::<L>(*s);
            *d = store_256::<L>((L::xor(d0, s0), L::xor(d1, s1)));
        }
        assert_eq!(dr.len(), sr.len());
    }
}

#[inline(always)]
#[allow(clippy::type_complexity)]
unsafe fn butterfly_step_256<L: Lane128>(
    r: (L::V, L::V),
    q: (L::V, L::V),
    p: Mul128<L>,
) -> ((L::V, L::V), (L::V, L::V)) {
    unsafe {
        let nr0 = p.mul_xor_v(r.0, q.0);
        let nr1 = p.mul_xor_v(r.1, q.1);
        ((nr0, nr1), (L::xor(q.0, nr0), L::xor(q.1, nr1)))
    }
}

#[inline(always)]
#[allow(clippy::type_complexity)]
unsafe fn transpose_butterfly_step_256<L: Lane128>(
    u: (L::V, L::V),
    v: (L::V, L::V),
    p: Mul128<L>,
) -> ((L::V, L::V), (L::V, L::V)) {
    unsafe {
        let (nu0, nv0) = transpose_butterfly_step_v(u.0, v.0, p);
        let (nu1, nv1) = transpose_butterfly_step_v(u.1, v.1, p);
        ((nu0, nu1), (nv0, nv1))
    }
}

#[inline(always)]
pub(crate) unsafe fn butterfly_slice<L: Lane128>(low: &mut [Gf2_256], high: &mut [Gf2_256], twiddle: u128) {
    let len = low.len();
    assert_eq!(len, high.len());
    unsafe {
        if twiddle == 0 {
            xor_slice::<L>(high, low);
            return;
        }
        let p = Mul128::<L>::new(twiddle);
        let limbs = wide_butterfly::<L, false>(low.as_mut_ptr().cast(), high.as_mut_ptr().cast(), 2 * len, p);
        let done = elements_done(limbs, len);
        assert!(done == 0 || done == len);
        let (low, high) = (&mut low[done..], &mut high[done..]);
        let (lc, lr) = low.as_chunks_mut::<2>();
        let (hc, hr) = high.as_chunks_mut::<2>();
        for (lo, hi) in lc.iter_mut().zip(hc) {
            for k in 0..2 {
                let (nr, nq) = butterfly_step_256(load_256::<L>(lo[k]), load_256::<L>(hi[k]), p);
                lo[k] = store_256::<L>(nr);
                hi[k] = store_256::<L>(nq);
            }
        }
        for (lo, hi) in lr.iter_mut().zip(&mut *hr) {
            let (nr, nq) = butterfly_step_256(load_256::<L>(*lo), load_256::<L>(*hi), p);
            *lo = store_256::<L>(nr);
            *hi = store_256::<L>(nq);
        }
        assert_eq!(lr.len(), hr.len());
    }
}

#[inline(always)]
unsafe fn butterfly_radix4_nonzero<L: Lane128>(
    v0: &mut [Gf2_256],
    v1: &mut [Gf2_256],
    v2: &mut [Gf2_256],
    v3: &mut [Gf2_256],
    pw: Mul128<L>,
    pw0: Mul128<L>,
    pw1: Mul128<L>,
) {
    let len = v0.len();
    assert!(v1.len() == len && v2.len() == len && v3.len() == len);
    unsafe {
        let rows =
            [v0.as_mut_ptr().cast(), v1.as_mut_ptr().cast(), v2.as_mut_ptr().cast(), v3.as_mut_ptr().cast()];
        let limbs = wide_radix4::<L, false>(rows, 2 * len, [pw, pw0, pw1]);
        let done = elements_done(limbs, len);
        assert!(done == 0 || done == len);
        for i in done..len {
            let (a0, a2) = butterfly_step_256(load_256::<L>(v0[i]), load_256::<L>(v2[i]), pw);
            let (a1, a3) = butterfly_step_256(load_256::<L>(v1[i]), load_256::<L>(v3[i]), pw);
            let (b0, b1) = butterfly_step_256(a0, a1, pw0);
            let (b2, b3) = butterfly_step_256(a2, a3, pw1);
            v0[i] = store_256::<L>(b0);
            v1[i] = store_256::<L>(b1);
            v2[i] = store_256::<L>(b2);
            v3[i] = store_256::<L>(b3);
        }
    }
    assert_eq!(v0.len(), len);
}

#[inline(always)]
unsafe fn butterfly_radix4_zero_prefix<L: Lane128>(
    v0: &mut [Gf2_256],
    v1: &mut [Gf2_256],
    v2: &mut [Gf2_256],
    v3: &mut [Gf2_256],
    pw1: Mul128<L>,
) {
    let len = v0.len();
    assert!(v1.len() == len && v2.len() == len && v3.len() == len);
    unsafe {
        let rows =
            [v0.as_mut_ptr().cast(), v1.as_mut_ptr().cast(), v2.as_mut_ptr().cast(), v3.as_mut_ptr().cast()];
        let limbs = wide_radix4::<L, true>(rows, 2 * len, [pw1, pw1, pw1]);
        let done = elements_done(limbs, len);
        assert!(done == 0 || done == len);
        let (v0, v1, v2, v3) = (&mut v0[done..], &mut v1[done..], &mut v2[done..], &mut v3[done..]);
        let (c0, r0) = v0.as_chunks_mut::<2>();
        let (c1, r1) = v1.as_chunks_mut::<2>();
        let (c2, r2) = v2.as_chunks_mut::<2>();
        let (c3, r3) = v3.as_chunks_mut::<2>();
        for i in 0..c0.len() {
            for k in 0..2 {
                let a0 = load_256::<L>(c0[i][k]);
                let a1 = load_256::<L>(c1[i][k]);
                let t2 = load_256::<L>(c2[i][k]);
                let t3 = load_256::<L>(c3[i][k]);
                let a2 = (L::xor(t2.0, a0.0), L::xor(t2.1, a0.1));
                let a3 = (L::xor(t3.0, a1.0), L::xor(t3.1, a1.1));
                let (b2, b3) = butterfly_step_256(a2, a3, pw1);
                c1[i][k] = store_256::<L>((L::xor(a1.0, a0.0), L::xor(a1.1, a0.1)));
                c2[i][k] = store_256::<L>(b2);
                c3[i][k] = store_256::<L>(b3);
            }
        }
        for i in 0..r0.len() {
            let a0 = load_256::<L>(r0[i]);
            let a1 = load_256::<L>(r1[i]);
            let t2 = load_256::<L>(r2[i]);
            let t3 = load_256::<L>(r3[i]);
            let a2 = (L::xor(t2.0, a0.0), L::xor(t2.1, a0.1));
            let a3 = (L::xor(t3.0, a1.0), L::xor(t3.1, a1.1));
            let (b2, b3) = butterfly_step_256(a2, a3, pw1);
            r1[i] = store_256::<L>((L::xor(a1.0, a0.0), L::xor(a1.1, a0.1)));
            r2[i] = store_256::<L>(b2);
            r3[i] = store_256::<L>(b3);
        }
        assert_eq!(r0.len(), r3.len());
    }
}

#[inline(always)]
pub(crate) unsafe fn butterfly_radix4<L: Lane128>(
    v0: &mut [Gf2_256],
    v1: &mut [Gf2_256],
    v2: &mut [Gf2_256],
    v3: &mut [Gf2_256],
    w: u128,
    w0: u128,
    w1: u128,
) {
    assert!(v0.len() == v1.len() && v0.len() == v2.len() && v0.len() == v3.len());
    unsafe {
        if w != 0 && w0 != 0 && w1 != 0 {
            butterfly_radix4_nonzero(
                v0,
                v1,
                v2,
                v3,
                Mul128::<L>::new(w),
                Mul128::<L>::new(w0),
                Mul128::<L>::new(w1),
            );
        } else if w == 0 && w0 == 0 && w1 != 0 {
            butterfly_radix4_zero_prefix(v0, v1, v2, v3, Mul128::<L>::new(w1));
        } else {
            butterfly_slice::<L>(v0, v2, w);
            butterfly_slice::<L>(v1, v3, w);
            butterfly_slice::<L>(v0, v1, w0);
            butterfly_slice::<L>(v2, v3, w1);
        }
    }
    assert_eq!(v0.len(), v3.len());
}

#[inline(always)]
unsafe fn apply_radix8_block_compact<L: Lane128, const TRANSPOSE: bool>(
    block: &mut [Gf2_256; 8],
    m4: Mul128<L>,
    m2_0: Mul128<L>,
    m1_0: Mul128<L>,
    p2: Mul128<L>,
    p4: Mul128<L>,
) {
    unsafe {
        let mut v0 = std::array::from_fn(|j| L::load(block[j].0));
        if TRANSPOSE {
            transpose_radix8_8lanes_compact(&mut v0, m4, m2_0, m1_0, p2, p4);
        } else {
            radix8_8lanes_compact(&mut v0, m4, m2_0, m1_0, p2, p4);
        }
        for j in 0..8 {
            block[j].0 = L::store(v0[j]);
        }
        let mut v1 = std::array::from_fn(|j| L::load(block[j].1));
        if TRANSPOSE {
            transpose_radix8_8lanes_compact(&mut v1, m4, m2_0, m1_0, p2, p4);
        } else {
            radix8_8lanes_compact(&mut v1, m4, m2_0, m1_0, p2, p4);
        }
        for j in 0..8 {
            block[j].1 = L::store(v1[j]);
        }
    }
}

#[inline(always)]
pub(crate) unsafe fn radix8_steps<L: Lane128, const TRANSPOSE: bool>(
    values: &mut [Gf2_256],
    base4: u128,
    base2: u128,
    base1: u128,
    steps: &[[(u128, u128); 16]; 3],
) {
    unsafe {
        if L::radix8_steps_wide_256::<TRANSPOSE>(values, base4, base2, base1, steps) {
            return;
        }
        let p2 = Mul128::<L>::from_pair(steps[0][0].0, steps[0][0].1);
        let p4 = Mul128::<L>::from_pair(steps[1][0].0, steps[1][0].1);
        let mut m4 = Mul128::<L>::new(base4);
        let mut m2_0 = Mul128::<L>::new(base2);
        let mut m1_0 = Mul128::<L>::new(base1);
        let (blocks, remainder) = values.as_chunks_mut::<8>();
        let n = blocks.len();
        assert!(remainder.is_empty());
        assert!((1..=65536).contains(&n));
        for (i, block) in blocks.iter_mut().enumerate() {
            apply_radix8_block_compact::<L, TRANSPOSE>(block, m4, m2_0, m1_0, p2, p4);
            let next = i + 1;
            if next < n {
                let tz = (next.trailing_zeros() as usize) & 15;
                m4 = m4.xor(Mul128::<L>::from_pair(steps[0][tz].0, steps[0][tz].1));
                m2_0 = m2_0.xor(Mul128::<L>::from_pair(steps[1][tz].0, steps[1][tz].1));
                m1_0 = m1_0.xor(Mul128::<L>::from_pair(steps[2][tz].0, steps[2][tz].1));
            }
        }
    }
}

#[inline(always)]
pub(crate) unsafe fn radix8_stride8_chunk_body<L: Lane128, const TRANSPOSE: bool>(
    chunk: &mut [Gf2_256; 64],
    twiddles: &[Mul128<L>; 5],
) {
    assert_eq!(chunk.len(), 64);
    let [m4, m2_0, m1_0, p2, p4] = *twiddles;
    unsafe {
        let m2 = [m2_0, m2_0.xor(p2)];
        let m1_1 = m1_0.xor(p2);
        let m1 = [m1_0, m1_1, m1_0.xor(p4), m1_1.xor(p4)];
        let rows = strided_rows_mut(chunk.as_mut_ptr().cast(), 16, 16);
        let limbs =
            wide_radix8_twiddles::<L, TRANSPOSE>(rows.map(<*mut u128>::cast_const), rows, 16, m4, m2, m1);
        assert!(limbs == 0 || limbs == 16);
        if limbs == 16 {
            return;
        }
        for off in 0..8 {
            let mut v0: [L::V; 8] = std::array::from_fn(|k| L::load(chunk[k * 8 + off].0));
            if TRANSPOSE {
                transpose_radix8_8lanes_twiddles(&mut v0, m4, m2, m1);
            } else {
                radix8_8lanes_twiddles(&mut v0, m4, m2, m1);
            }
            for k in 0..8 {
                chunk[k * 8 + off].0 = L::store(v0[k]);
            }
        }
        for off in 0..8 {
            let mut v1: [L::V; 8] = std::array::from_fn(|k| L::load(chunk[k * 8 + off].1));
            if TRANSPOSE {
                transpose_radix8_8lanes_twiddles(&mut v1, m4, m2, m1);
            } else {
                radix8_8lanes_twiddles(&mut v1, m4, m2, m1);
            }
            for k in 0..8 {
                chunk[k * 8 + off].1 = L::store(v1[k]);
            }
        }
    }
    assert_eq!(twiddles.len(), 5);
}

#[inline(always)]
pub(crate) unsafe fn radix8_stride8<L: Lane128, H: KernelHooks<L>, const TRANSPOSE: bool>(
    values: &mut [Gf2_256],
    base4: u128,
    base2: u128,
    base1: u128,
    steps: &[[(u128, u128); 16]; 3],
) {
    unsafe {
        let mut twiddles = [
            Mul128::<L>::new(base4),
            Mul128::<L>::new(base2),
            Mul128::<L>::new(base1),
            Mul128::<L>::from_pair(steps[0][0].0, steps[0][0].1),
            Mul128::<L>::from_pair(steps[1][0].0, steps[1][0].1),
        ];
        let (chunks, remainder) = values.as_chunks_mut::<64>();
        let n = chunks.len();
        assert!(remainder.is_empty());
        assert!((1..=65536).contains(&n));
        for (i, chunk) in chunks.iter_mut().enumerate() {
            H::radix8_stride8_chunk_256::<TRANSPOSE>(chunk, &twiddles);
            let next = i + 1;
            if next < n {
                let tz = (next.trailing_zeros() as usize) & 15;
                twiddles[0] = twiddles[0].xor(Mul128::<L>::from_pair(steps[0][tz].0, steps[0][tz].1));
                twiddles[1] = twiddles[1].xor(Mul128::<L>::from_pair(steps[1][tz].0, steps[1][tz].1));
                twiddles[2] = twiddles[2].xor(Mul128::<L>::from_pair(steps[2][tz].0, steps[2][tz].1));
            }
        }
    }
}

#[inline(always)]
pub(crate) unsafe fn butterfly_radix8_octants<L: Lane128>(
    octants: [&mut [Gf2_256]; 8],
    w4: u128,
    w2: [u128; 2],
    w1: [u128; 4],
) {
    let e = octants[0].len();
    assert!(octants.iter().all(|s| s.len() == e));
    let p2_w = w2[0] ^ w2[1];
    let p4_w = w1[0] ^ w1[2];
    assert!(w1[1] == (w1[0] ^ p2_w) && w1[3] == (w1[1] ^ p4_w));
    unsafe {
        let m4 = Mul128::<L>::new(w4);
        let m2_0 = Mul128::<L>::new(w2[0]);
        let m1_0 = Mul128::<L>::new(w1[0]);
        let p2 = Mul128::<L>::new(p2_w);
        let p4 = Mul128::<L>::new(p4_w);
        let rows: [*mut u128; 8] = std::array::from_fn(|k| octants[k].as_mut_ptr().cast());
        let from = rows.map(<*mut u128>::cast_const);
        if w4 == 0 && w2[0] == 0 && w1[0] == 0 {
            let m2_1 = m2_0.xor(p2);
            let m1_1 = m1_0.xor(p2);
            let m1_2 = m1_0.xor(p4);
            let m1_3 = m1_1.xor(p4);
            let limbs = wide_radix8_zero_prefix::<L>(from, rows, 2 * e, m2_1, m1_1, m1_2, m1_3);
            for i in elements_done(limbs, e)..e {
                let mut v0: [L::V; 8] = std::array::from_fn(|k| L::load(octants[k][i].0));
                radix8_8lanes_zero_prefix(&mut v0, m2_1, m1_1, m1_2, m1_3);
                for k in 1..8 {
                    octants[k][i].0 = L::store(v0[k]);
                }
                let mut v1: [L::V; 8] = std::array::from_fn(|k| L::load(octants[k][i].1));
                radix8_8lanes_zero_prefix(&mut v1, m2_1, m1_1, m1_2, m1_3);
                for k in 1..8 {
                    octants[k][i].1 = L::store(v1[k]);
                }
            }
        } else {
            let m2 = [m2_0, m2_0.xor(p2)];
            let m1_1 = m1_0.xor(p2);
            let m1 = [m1_0, m1_1, m1_0.xor(p4), m1_1.xor(p4)];
            let limbs = wide_radix8_twiddles::<L, false>(from, rows, 2 * e, m4, m2, m1);
            for i in elements_done(limbs, e)..e {
                let mut v0: [L::V; 8] = std::array::from_fn(|k| L::load(octants[k][i].0));
                radix8_8lanes_compact(&mut v0, m4, m2_0, m1_0, p2, p4);
                for k in 0..8 {
                    octants[k][i].0 = L::store(v0[k]);
                }
                let mut v1: [L::V; 8] = std::array::from_fn(|k| L::load(octants[k][i].1));
                radix8_8lanes_compact(&mut v1, m4, m2_0, m1_0, p2, p4);
                for k in 0..8 {
                    octants[k][i].1 = L::store(v1[k]);
                }
            }
        }
    }
    assert_eq!(octants[7].len(), e);
}

#[inline(always)]
pub(crate) unsafe fn butterfly_radix8_outer<L: Lane128>(
    values: &mut [Gf2_256],
    w4: u128,
    w2_0: u128,
    w2_1: u128,
    w1: [u128; 4],
) {
    let len = values.len();
    assert!(len >= 8 && len.is_multiple_of(8));
    unsafe { butterfly_radix8_octants::<L>(split_octants_mut(values), w4, [w2_0, w2_1], w1) };
    assert_eq!(values.len(), len);
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn copy_radix8_full_body<L: Lane128, H: KernelHooks<L>>(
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
) {
    let octants = dst.len();
    assert!((1..=8).contains(&octants));
    let tiles = len / 8;
    unsafe {
        let mut tile0 = [[L::zero(); 8]; 8];
        let mut tile1 = [[L::zero(); 8]; 8];
        for tile in 0..tiles {
            let base = tile * 8;
            for k in 0..8 {
                let lo = &novel_low[k][base..base + 8];
                let hi = &novel_high[k][base..base + 8];
                for t in 0..8 {
                    let (l0, l1) = load_256::<L>(lo[t]);
                    let (h0, h1) = load_256::<L>(hi[t]);
                    tile0[t][k] = pw_eff.mul_xor_v(l0, h0);
                    tile1[t][k] = pw_eff.mul_xor_v(l1, h1);
                }
            }
            if octants == 8 {
                H::radix8_rows_compact(&mut tile0, m4, m2_0, m1_0, p2, p4);
                H::radix8_rows_compact(&mut tile1, m4, m2_0, m1_0, p2, p4);
            } else {
                H::radix8_rows_partial(&mut tile0, m4, m2_0, m1_0, p2, p4, octants);
                H::radix8_rows_partial(&mut tile1, m4, m2_0, m1_0, p2, p4, octants);
            }
            for (k, out_oct) in dst.iter_mut().enumerate() {
                let out = &mut out_oct[base..base + 8];
                for t in 0..8 {
                    out[t].write(store_256::<L>((tile0[t][k], tile1[t][k])));
                }
            }
        }
        let rem_start = tiles * 8;
        for i in rem_start..len {
            let mut v0: [L::V; 8] = std::array::from_fn(|k| {
                pw_eff.mul_xor_v(L::load(novel_low[k][i].0), L::load(novel_high[k][i].0))
            });
            let mut v1: [L::V; 8] = std::array::from_fn(|k| {
                pw_eff.mul_xor_v(L::load(novel_low[k][i].1), L::load(novel_high[k][i].1))
            });
            radix8_8lanes_partial(&mut v0, m4, m2_0, m1_0, p2, p4, octants);
            radix8_8lanes_partial(&mut v1, m4, m2_0, m1_0, p2, p4, octants);
            for (k, out_oct) in dst.iter_mut().enumerate() {
                out_oct[i].write(store_256::<L>((v0[k], v1[k])));
            }
        }
        assert!(rem_start <= len);
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn copy_radix8_ragged_body<L: Lane128>(
    novel_low: [&[Gf2_256]; 8],
    novel_high: [&[Gf2_256]; 8],
    dst: &mut [&mut [MaybeUninit<Gf2_256>]],
    start: usize,
    end: usize,
    pw_eff: Mul128<L>,
    tw: &[Mul128<L>; 5],
) {
    let octants = dst.len();
    assert!((1..=8).contains(&octants) && start <= end);
    assert!(novel_low.iter().all(|s| s.len() >= end) && dst.iter().all(|s| s.len() >= end));
    let [m4, m2_0, m1_0, p2, p4] = *tw;
    unsafe {
        for i in start..end {
            let mut v0 = [L::zero(); 8];
            let mut v1 = [L::zero(); 8];
            for k in 0..8 {
                let lo = load_256::<L>(novel_low[k][i]);
                if i < novel_high[k].len() {
                    let hi = load_256::<L>(novel_high[k][i]);
                    v0[k] = pw_eff.mul_xor_v(lo.0, hi.0);
                    v1[k] = pw_eff.mul_xor_v(lo.1, hi.1);
                } else {
                    v0[k] = lo.0;
                    v1[k] = lo.1;
                }
            }
            radix8_8lanes_partial(&mut v0, m4, m2_0, m1_0, p2, p4, octants);
            radix8_8lanes_partial(&mut v1, m4, m2_0, m1_0, p2, p4, octants);
            for (k, out_oct) in dst.iter_mut().enumerate() {
                out_oct[i].write(store_256::<L>((v0[k], v1[k])));
            }
        }
    }
}

#[inline(always)]
pub(crate) unsafe fn copy_radix8_pure_8_body<L: Lane128>(
    novel_low: [&[Gf2_256]; 8],
    dst: &mut [&mut [MaybeUninit<Gf2_256>]],
    start: usize,
    end: usize,
    tw: &[Mul128<L>; 5],
) {
    assert!(dst.len() == 8 && start <= end);
    assert!(novel_low.iter().all(|s| s.len() >= end) && dst.iter().all(|s| s.len() >= end));
    let [m4, m2_0, m1_0, p2, p4] = *tw;
    unsafe {
        let m2 = [m2_0, m2_0.xor(p2)];
        let m1_1 = m1_0.xor(p2);
        let m1 = [m1_0, m1_1, m1_0.xor(p4), m1_1.xor(p4)];
        let len = end - start;
        let sp: [*const Gf2_256; 8] = std::array::from_fn(|k| novel_low[k].as_ptr().add(start));
        let dp: [*mut Gf2_256; 8] = std::array::from_fn(|k| dst[k].as_mut_ptr().add(start).cast());
        let (src_rows, dst_rows) = (sp.map(<*const Gf2_256>::cast), dp.map(<*mut Gf2_256>::cast));
        let limbs = wide_radix8_twiddles::<L, false>(src_rows, dst_rows, 2 * len, m4, m2, m1);
        for i in elements_done(limbs, len)..len {
            let mut v0: [L::V; 8] = std::array::from_fn(|k| L::load((*sp[k].add(i)).0));
            radix8_8lanes_twiddles(&mut v0, m4, m2, m1);
            for (k, &val) in v0.iter().enumerate() {
                std::ptr::write(&raw mut (*dp[k].add(i)).0, L::store(val));
            }
            let mut v1: [L::V; 8] = std::array::from_fn(|k| L::load((*sp[k].add(i)).1));
            radix8_8lanes_twiddles(&mut v1, m4, m2, m1);
            for (k, &val) in v1.iter().enumerate() {
                std::ptr::write(&raw mut (*dp[k].add(i)).1, L::store(val));
            }
        }
    }
}

#[inline(always)]
pub(crate) unsafe fn copy_radix8_pure_partial_body<L: Lane128>(
    novel_low: [&[Gf2_256]; 8],
    dst: &mut [&mut [MaybeUninit<Gf2_256>]],
    start: usize,
    end: usize,
    tw: &[Mul128<L>; 5],
) {
    let octants = dst.len();
    assert!((1..8).contains(&octants) && start <= end);
    assert!(novel_low.iter().all(|s| s.len() >= end) && dst.iter().all(|s| s.len() >= end));
    let [m4, m2_0, m1_0, p2, p4] = *tw;
    unsafe {
        for i in start..end {
            let mut v0: [L::V; 8] = std::array::from_fn(|k| L::load(novel_low[k][i].0));
            radix8_8lanes_partial(&mut v0, m4, m2_0, m1_0, p2, p4, octants);
            for (k, out_oct) in dst.iter_mut().enumerate() {
                let ptr = out_oct.as_mut_ptr().cast::<Gf2_256>();
                std::ptr::write(&raw mut (*ptr.add(i)).0, L::store(v0[k]));
            }
            let mut v1: [L::V; 8] = std::array::from_fn(|k| L::load(novel_low[k][i].1));
            radix8_8lanes_partial(&mut v1, m4, m2_0, m1_0, p2, p4, octants);
            for (k, out_oct) in dst.iter_mut().enumerate() {
                let ptr = out_oct.as_mut_ptr().cast::<Gf2_256>();
                std::ptr::write(&raw mut (*ptr.add(i)).1, L::store(v1[k]));
            }
        }
    }
}

#[inline(always)]
pub(crate) unsafe fn copy_radix8_strided_8_zero_body<L: Lane128>(
    src: &[Gf2_256],
    src_stride: usize,
    dst: &mut [MaybeUninit<Gf2_256>],
    dst_stride: usize,
    len: usize,
    tw: &[(u128, u128); 5],
) {
    assert!(len == 0 || 7 * src_stride + len <= src.len());
    assert!(len == 0 || 7 * dst_stride + len <= dst.len());
    unsafe {
        let [_, m2_0, m1_0, p2, p4] = load_tw5::<L>(tw);
        let m2_1 = m2_0.xor(p2);
        let m1_1 = m1_0.xor(p2);
        let m1_2 = m1_0.xor(p4);
        let m1_3 = m1_1.xor(p4);
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr().cast::<Gf2_256>();
        let (src_rows, dst_rows) = (
            strided_rows(sp.cast(), 2 * src_stride, 2 * len),
            strided_rows_mut(dp.cast(), 2 * dst_stride, 2 * len),
        );
        let limbs = wide_radix8_zero_prefix::<L>(src_rows, dst_rows, 2 * len, m2_1, m1_1, m1_2, m1_3);
        let mut base = elements_done(limbs, len);
        for _ in 0..(len - base).div_ceil(64) {
            let end = (base + 64).min(len);
            for i in base..end {
                let mut v0: [L::V; 8] = std::array::from_fn(|k| L::load((*sp.add(k * src_stride + i)).0));
                radix8_8lanes_zero_prefix(&mut v0, m2_1, m1_1, m1_2, m1_3);
                for (k, &val) in v0.iter().enumerate() {
                    std::ptr::write(&raw mut (*dp.add(k * dst_stride + i)).0, L::store(val));
                }
            }
            for i in base..end {
                let mut v1: [L::V; 8] = std::array::from_fn(|k| L::load((*sp.add(k * src_stride + i)).1));
                radix8_8lanes_zero_prefix(&mut v1, m2_1, m1_1, m1_2, m1_3);
                for (k, &val) in v1.iter().enumerate() {
                    std::ptr::write(&raw mut (*dp.add(k * dst_stride + i)).1, L::store(val));
                }
            }
            base = end;
        }
    }
}

#[inline(always)]
pub(crate) unsafe fn copy_radix8_strided_8_nonzero_body<L: Lane128>(
    src: &[Gf2_256],
    src_stride: usize,
    dst: &mut [MaybeUninit<Gf2_256>],
    dst_stride: usize,
    len: usize,
    tw: &[(u128, u128); 5],
) {
    assert!(len == 0 || 7 * src_stride + len <= src.len());
    assert!(len == 0 || 7 * dst_stride + len <= dst.len());
    unsafe {
        let [m4, m2_0, m1_0, p2, p4] = load_tw5::<L>(tw);
        let m2 = [m2_0, m2_0.xor(p2)];
        let m1_1 = m1_0.xor(p2);
        let m1 = [m1_0, m1_1, m1_0.xor(p4), m1_1.xor(p4)];
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr().cast::<Gf2_256>();
        let (src_rows, dst_rows) = (
            strided_rows(sp.cast(), 2 * src_stride, 2 * len),
            strided_rows_mut(dp.cast(), 2 * dst_stride, 2 * len),
        );
        let limbs = wide_radix8_twiddles::<L, false>(src_rows, dst_rows, 2 * len, m4, m2, m1);
        let mut base = elements_done(limbs, len);
        for _ in 0..(len - base).div_ceil(64) {
            let end = (base + 64).min(len);
            for i in base..end {
                let mut v0: [L::V; 8] = std::array::from_fn(|k| L::load((*sp.add(k * src_stride + i)).0));
                radix8_8lanes_twiddles(&mut v0, m4, m2, m1);
                for (k, &val) in v0.iter().enumerate() {
                    std::ptr::write(&raw mut (*dp.add(k * dst_stride + i)).0, L::store(val));
                }
            }
            for i in base..end {
                let mut v1: [L::V; 8] = std::array::from_fn(|k| L::load((*sp.add(k * src_stride + i)).1));
                radix8_8lanes_twiddles(&mut v1, m4, m2, m1);
                for (k, &val) in v1.iter().enumerate() {
                    std::ptr::write(&raw mut (*dp.add(k * dst_stride + i)).1, L::store(val));
                }
            }
            base = end;
        }
    }
}

#[inline(always)]
pub(crate) unsafe fn copy_radix8_from_strided_zero_body<L: Lane128>(
    src: &[Gf2_256],
    src_stride: usize,
    dst: [&mut [MaybeUninit<Gf2_256>]; 8],
    tw: &[(u128, u128); 5],
) {
    let len = dst[0].len();
    assert!(dst.iter().all(|s| s.len() == len));
    assert!(len == 0 || 7 * src_stride + len <= src.len());
    unsafe {
        let [_, m2_0, m1_0, p2, p4] = load_tw5::<L>(tw);
        let m2_1 = m2_0.xor(p2);
        let m1_1 = m1_0.xor(p2);
        let m1_2 = m1_0.xor(p4);
        let m1_3 = m1_1.xor(p4);
        let sp = src.as_ptr();
        let dp: [*mut Gf2_256; 8] = std::array::from_fn(|k| dst[k].as_mut_ptr().cast());
        let (src_rows, dst_rows) =
            (strided_rows(sp.cast(), 2 * src_stride, 2 * len), dp.map(<*mut Gf2_256>::cast));
        let limbs = wide_radix8_zero_prefix::<L>(src_rows, dst_rows, 2 * len, m2_1, m1_1, m1_2, m1_3);
        let mut base = elements_done(limbs, len);
        for _ in 0..(len - base).div_ceil(64) {
            let end = (base + 64).min(len);
            for i in base..end {
                let mut v0: [L::V; 8] = std::array::from_fn(|k| L::load((*sp.add(k * src_stride + i)).0));
                radix8_8lanes_zero_prefix(&mut v0, m2_1, m1_1, m1_2, m1_3);
                for (k, &val) in v0.iter().enumerate() {
                    std::ptr::write(&raw mut (*dp[k].add(i)).0, L::store(val));
                }
            }
            for i in base..end {
                let mut v1: [L::V; 8] = std::array::from_fn(|k| L::load((*sp.add(k * src_stride + i)).1));
                radix8_8lanes_zero_prefix(&mut v1, m2_1, m1_1, m1_2, m1_3);
                for (k, &val) in v1.iter().enumerate() {
                    std::ptr::write(&raw mut (*dp[k].add(i)).1, L::store(val));
                }
            }
            base = end;
        }
    }
}

#[inline(always)]
pub(crate) unsafe fn copy_radix8_from_strided_nonzero_body<L: Lane128>(
    src: &[Gf2_256],
    src_stride: usize,
    dst: [&mut [MaybeUninit<Gf2_256>]; 8],
    tw: &[(u128, u128); 5],
) {
    let len = dst[0].len();
    assert!(dst.iter().all(|s| s.len() == len));
    assert!(len == 0 || 7 * src_stride + len <= src.len());
    unsafe {
        let [m4, m2_0, m1_0, p2, p4] = load_tw5::<L>(tw);
        let m2 = [m2_0, m2_0.xor(p2)];
        let m1_1 = m1_0.xor(p2);
        let m1 = [m1_0, m1_1, m1_0.xor(p4), m1_1.xor(p4)];
        let sp = src.as_ptr();
        let dp: [*mut Gf2_256; 8] = std::array::from_fn(|k| dst[k].as_mut_ptr().cast());
        let (src_rows, dst_rows) =
            (strided_rows(sp.cast(), 2 * src_stride, 2 * len), dp.map(<*mut Gf2_256>::cast));
        let limbs = wide_radix8_twiddles::<L, false>(src_rows, dst_rows, 2 * len, m4, m2, m1);
        let mut base = elements_done(limbs, len);
        for _ in 0..(len - base).div_ceil(64) {
            let end = (base + 64).min(len);
            for i in base..end {
                let mut v0: [L::V; 8] = std::array::from_fn(|k| L::load((*sp.add(k * src_stride + i)).0));
                radix8_8lanes_twiddles(&mut v0, m4, m2, m1);
                for (k, &val) in v0.iter().enumerate() {
                    std::ptr::write(&raw mut (*dp[k].add(i)).0, L::store(val));
                }
            }
            for i in base..end {
                let mut v1: [L::V; 8] = std::array::from_fn(|k| L::load((*sp.add(k * src_stride + i)).1));
                radix8_8lanes_twiddles(&mut v1, m4, m2, m1);
                for (k, &val) in v1.iter().enumerate() {
                    std::ptr::write(&raw mut (*dp[k].add(i)).1, L::store(val));
                }
            }
            base = end;
        }
    }
}

#[inline(always)]
pub(crate) unsafe fn copy_radix8_to_strided_zero_body<L: Lane128>(
    src: [&[Gf2_256]; 8],
    dst: &mut [MaybeUninit<Gf2_256>],
    dst_stride: usize,
    tw: &[(u128, u128); 5],
) {
    let len = src[0].len();
    assert!(src.iter().all(|s| s.len() == len));
    assert!(len == 0 || 7 * dst_stride + len <= dst.len());
    unsafe {
        let [_, m2_0, m1_0, p2, p4] = load_tw5::<L>(tw);
        let m2_1 = m2_0.xor(p2);
        let m1_1 = m1_0.xor(p2);
        let m1_2 = m1_0.xor(p4);
        let m1_3 = m1_1.xor(p4);
        let sp: [*const Gf2_256; 8] = std::array::from_fn(|k| src[k].as_ptr());
        let dp = dst.as_mut_ptr().cast::<Gf2_256>();
        let (src_rows, dst_rows) =
            (sp.map(<*const Gf2_256>::cast), strided_rows_mut(dp.cast(), 2 * dst_stride, 2 * len));
        let limbs = wide_radix8_zero_prefix::<L>(src_rows, dst_rows, 2 * len, m2_1, m1_1, m1_2, m1_3);
        let mut base = elements_done(limbs, len);
        for _ in 0..(len - base).div_ceil(64) {
            let end = (base + 64).min(len);
            for i in base..end {
                let mut v0: [L::V; 8] = std::array::from_fn(|k| L::load((*sp[k].add(i)).0));
                radix8_8lanes_zero_prefix(&mut v0, m2_1, m1_1, m1_2, m1_3);
                for (k, &val) in v0.iter().enumerate() {
                    std::ptr::write(&raw mut (*dp.add(k * dst_stride + i)).0, L::store(val));
                }
            }
            for i in base..end {
                let mut v1: [L::V; 8] = std::array::from_fn(|k| L::load((*sp[k].add(i)).1));
                radix8_8lanes_zero_prefix(&mut v1, m2_1, m1_1, m1_2, m1_3);
                for (k, &val) in v1.iter().enumerate() {
                    std::ptr::write(&raw mut (*dp.add(k * dst_stride + i)).1, L::store(val));
                }
            }
            base = end;
        }
    }
}

#[inline(always)]
pub(crate) unsafe fn copy_radix8_to_strided_nonzero_body<L: Lane128>(
    src: [&[Gf2_256]; 8],
    dst: &mut [MaybeUninit<Gf2_256>],
    dst_stride: usize,
    tw: &[(u128, u128); 5],
) {
    let len = src[0].len();
    assert!(src.iter().all(|s| s.len() == len));
    assert!(len == 0 || 7 * dst_stride + len <= dst.len());
    unsafe {
        let [m4, m2_0, m1_0, p2, p4] = load_tw5::<L>(tw);
        let m2 = [m2_0, m2_0.xor(p2)];
        let m1_1 = m1_0.xor(p2);
        let m1 = [m1_0, m1_1, m1_0.xor(p4), m1_1.xor(p4)];
        let sp: [*const Gf2_256; 8] = std::array::from_fn(|k| src[k].as_ptr());
        let dp = dst.as_mut_ptr().cast::<Gf2_256>();
        let (src_rows, dst_rows) =
            (sp.map(<*const Gf2_256>::cast), strided_rows_mut(dp.cast(), 2 * dst_stride, 2 * len));
        let limbs = wide_radix8_twiddles::<L, false>(src_rows, dst_rows, 2 * len, m4, m2, m1);
        let mut base = elements_done(limbs, len);
        for _ in 0..(len - base).div_ceil(64) {
            let end = (base + 64).min(len);
            for i in base..end {
                let mut v0: [L::V; 8] = std::array::from_fn(|k| L::load((*sp[k].add(i)).0));
                radix8_8lanes_twiddles(&mut v0, m4, m2, m1);
                for (k, &val) in v0.iter().enumerate() {
                    std::ptr::write(&raw mut (*dp.add(k * dst_stride + i)).0, L::store(val));
                }
            }
            for i in base..end {
                let mut v1: [L::V; 8] = std::array::from_fn(|k| L::load((*sp[k].add(i)).1));
                radix8_8lanes_twiddles(&mut v1, m4, m2, m1);
                for (k, &val) in v1.iter().enumerate() {
                    std::ptr::write(&raw mut (*dp.add(k * dst_stride + i)).1, L::store(val));
                }
            }
            base = end;
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn copy_half_radix8_octants_uninit<L: Lane128, H: KernelHooks<L>>(
    novel_low: [&[Gf2_256]; 8],
    novel_high: [&[Gf2_256]; 8],
    dst: &mut [&mut [MaybeUninit<Gf2_256>]],
    w_eff: u128,
    w4: u128,
    w2: [u128; 2],
    w1: [u128; 4],
) {
    let octants = dst.len();
    let e = novel_low[0].len();
    assert!((1..=8).contains(&octants));
    assert!(novel_low.iter().all(|s| s.len() == e) && dst.iter().all(|s| s.len() == e));
    let p2_w = w2[0] ^ w2[1];
    let p4_w = w1[0] ^ w1[2];
    assert!(w1[1] == (w1[0] ^ p2_w) && w1[3] == (w1[1] ^ p4_w));
    unsafe {
        let pw_eff = Mul128::<L>::new(w_eff);
        let m4 = Mul128::<L>::new(w4);
        let m2_0 = Mul128::<L>::new(w2[0]);
        let m1_0 = Mul128::<L>::new(w1[0]);
        let p2 = Mul128::<L>::new(p2_w);
        let p4 = Mul128::<L>::new(p4_w);
        let tw = [m4, m2_0, m1_0, p2, p4];
        let min_hi = novel_high.iter().map(|s| s.len()).min().unwrap_or(0);
        let max_hi = novel_high.iter().map(|s| s.len()).max().unwrap_or(0);
        if min_hi > 0 {
            H::copy_radix8_full_256(novel_low, novel_high, dst, min_hi, pw_eff, m4, m2_0, m1_0, p2, p4);
        }
        if min_hi < max_hi {
            H::copy_radix8_ragged_256(novel_low, novel_high, dst, min_hi, max_hi, pw_eff, &tw);
        }
        if max_hi < e {
            if octants == 8 {
                H::copy_radix8_pure_8_256(novel_low, dst, max_hi, e, &tw);
            } else {
                H::copy_radix8_pure_partial_256(novel_low, dst, max_hi, e, &tw);
            }
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn copy_half_radix8_partial_uninit<L: Lane128, H: KernelHooks<L>>(
    novel_low: &[Gf2_256],
    novel_high: &[Gf2_256],
    dst: &mut [MaybeUninit<Gf2_256>],
    octants: usize,
    w_eff: u128,
    w4: u128,
    w2: [u128; 2],
    w1: [u128; 4],
) {
    let half = novel_low.len();
    assert!(half >= 8 && half.is_multiple_of(8) && (1..=8).contains(&octants));
    let e = half / 8;
    assert!(dst.len() == octants * e && novel_high.len() <= half);
    unsafe {
        if octants == 8 && novel_high.len() < e {
            let p2_w = w2[0] ^ w2[1];
            let p4_w = w1[0] ^ w1[2];
            assert!(w1[1] == (w1[0] ^ p2_w) && w1[3] == (w1[1] ^ p4_w));
            let tw = [
                Mul128::<L>::new(w4),
                Mul128::<L>::new(w2[0]),
                Mul128::<L>::new(w1[0]),
                Mul128::<L>::new(p2_w),
                Mul128::<L>::new(p4_w),
            ];
            let max_hi = novel_high.len();
            if max_hi > 0 {
                let low_oct = split_octants_ref(novel_low);
                let high_oct = split_high_octants(novel_high, e);
                let mut dst_vec: [&mut [MaybeUninit<Gf2_256>]; 8] = Default::default();
                let mut rest = &mut *dst;
                for slot in &mut dst_vec {
                    let (head, tail) = rest.split_at_mut(e);
                    *slot = head;
                    rest = tail;
                }
                H::copy_radix8_ragged_256(
                    low_oct,
                    high_oct,
                    &mut dst_vec,
                    0,
                    max_hi,
                    Mul128::<L>::new(w_eff),
                    &tw,
                );
            }
            let tw_pairs =
                [tw[0].to_pair(), tw[1].to_pair(), tw[2].to_pair(), tw[3].to_pair(), tw[4].to_pair()];
            if w4 == 0 && w2[0] == 0 && w1[0] == 0 {
                H::copy_radix8_strided_8_zero_256(
                    &novel_low[max_hi..],
                    e,
                    &mut dst[max_hi..],
                    e,
                    e - max_hi,
                    &tw_pairs,
                );
            } else {
                H::copy_radix8_strided_8_nonzero_256(
                    &novel_low[max_hi..],
                    e,
                    &mut dst[max_hi..],
                    e,
                    e - max_hi,
                    &tw_pairs,
                );
            }
            return;
        }
        let low_oct = split_octants_ref(novel_low);
        let high_oct = split_high_octants(novel_high, e);
        let mut dst_vec: [&mut [MaybeUninit<Gf2_256>]; 8] = Default::default();
        let mut rest = dst;
        for slot in dst_vec.iter_mut().take(octants) {
            let (head, tail) = rest.split_at_mut(e);
            *slot = head;
            rest = tail;
        }
        copy_half_radix8_octants_uninit::<L, H>(
            low_oct,
            high_oct,
            &mut dst_vec[..octants],
            w_eff,
            w4,
            w2,
            w1,
        );
    }
}

#[inline(always)]
unsafe fn write_radix4<L: Lane128>(
    d0: &mut [MaybeUninit<Gf2_256>],
    d1: &mut [MaybeUninit<Gf2_256>],
    d2: &mut [MaybeUninit<Gf2_256>],
    d3: &mut [MaybeUninit<Gf2_256>],
    i: usize,
    a: [(L::V, L::V); 4],
    p: [Mul128<L>; 3],
) {
    unsafe {
        let (t0, t2) = butterfly_step_256(a[0], a[2], p[0]);
        let (t1, t3) = butterfly_step_256(a[1], a[3], p[0]);
        let (b0, b1) = butterfly_step_256(t0, t1, p[1]);
        let (b2, b3) = butterfly_step_256(t2, t3, p[2]);
        d0[i].write(store_256::<L>(b0));
        d1[i].write(store_256::<L>(b1));
        d2[i].write(store_256::<L>(b2));
        d3[i].write(store_256::<L>(b3));
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn copy_half_radix4_uninit<L: Lane128>(
    novel_low: &[Gf2_256],
    novel_high: &[Gf2_256],
    dst: &mut [MaybeUninit<Gf2_256>],
    w_eff: u128,
    w: u128,
    w0: u128,
    w1: u128,
) {
    let half = dst.len();
    assert!(half >= 4 && half.is_multiple_of(4) && novel_low.len() == half);
    assert!(novel_high.len() <= half);
    let q = half / 4;
    let qcount = novel_high.len();
    unsafe {
        let pw_eff = Mul128::<L>::new(w_eff);
        let p = [Mul128::<L>::new(w), Mul128::<L>::new(w0), Mul128::<L>::new(w1)];
        let (d01, d23) = dst.split_at_mut(2 * q);
        let (d0, d1) = d01.split_at_mut(q);
        let (d2, d3) = d23.split_at_mut(q);
        if qcount <= q {
            for i in 0..qcount {
                let (lo, hi) = (load_256::<L>(novel_low[i]), load_256::<L>(novel_high[i]));
                let a = [
                    (pw_eff.mul_xor_v(lo.0, hi.0), pw_eff.mul_xor_v(lo.1, hi.1)),
                    load_256::<L>(novel_low[q + i]),
                    load_256::<L>(novel_low[2 * q + i]),
                    load_256::<L>(novel_low[3 * q + i]),
                ];
                write_radix4(d0, d1, d2, d3, i, a, p);
            }
            for i in qcount..q {
                let a = [
                    load_256::<L>(novel_low[i]),
                    load_256::<L>(novel_low[q + i]),
                    load_256::<L>(novel_low[2 * q + i]),
                    load_256::<L>(novel_low[3 * q + i]),
                ];
                write_radix4(d0, d1, d2, d3, i, a, p);
            }
            return;
        }
        for i in 0..q {
            let load_at = |idx: usize| -> (L::V, L::V) {
                let lo = load_256::<L>(novel_low[idx]);
                if idx < qcount {
                    let hi = load_256::<L>(novel_high[idx]);
                    (pw_eff.mul_xor_v(lo.0, hi.0), pw_eff.mul_xor_v(lo.1, hi.1))
                } else {
                    lo
                }
            };
            let a = [load_at(i), load_at(q + i), load_at(2 * q + i), load_at(3 * q + i)];
            write_radix4(d0, d1, d2, d3, i, a, p);
        }
    }
}

#[inline(always)]
pub(crate) unsafe fn copy_half_uninit<L: Lane128>(
    novel_low: &[Gf2_256],
    novel_high: &[Gf2_256],
    dst: &mut [MaybeUninit<Gf2_256>],
    w_eff: u128,
) {
    let half = dst.len();
    assert!(novel_low.len() == half && novel_high.len() <= half);
    let qcount = novel_high.len();
    unsafe {
        let p = Mul128::<L>::new(w_eff);
        let (dc, dr) = dst[..qcount].as_chunks_mut::<2>();
        let (lc, lr) = novel_low[..qcount].as_chunks::<2>();
        let (hc, hr) = novel_high.as_chunks::<2>();
        for ((d, l), h) in dc.iter_mut().zip(lc).zip(hc) {
            for k in 0..2 {
                let lo = load_256::<L>(l[k]);
                let hi = load_256::<L>(h[k]);
                d[k].write(store_256::<L>((p.mul_xor_v(lo.0, hi.0), p.mul_xor_v(lo.1, hi.1))));
            }
        }
        for ((d, l), h) in dr.iter_mut().zip(lr).zip(hr) {
            let lo = load_256::<L>(*l);
            let hi = load_256::<L>(*h);
            d.write(store_256::<L>((p.mul_xor_v(lo.0, hi.0), p.mul_xor_v(lo.1, hi.1))));
        }
        if qcount < half {
            std::ptr::copy_nonoverlapping(
                novel_low.as_ptr().add(qcount),
                dst.as_mut_ptr().add(qcount).cast::<Gf2_256>(),
                half - qcount,
            );
        }
    }
    assert_eq!(dst.len(), half);
}

#[inline(always)]
pub(crate) unsafe fn transpose_butterfly_slice<L: Lane128>(
    low: &mut [Gf2_256],
    high: &mut [Gf2_256],
    twiddle: u128,
) {
    let len = low.len();
    assert_eq!(len, high.len());
    unsafe {
        if twiddle == 0 {
            xor_slice::<L>(low, high);
            return;
        }
        let p = Mul128::<L>::new(twiddle);
        let limbs = wide_butterfly::<L, true>(low.as_mut_ptr().cast(), high.as_mut_ptr().cast(), 2 * len, p);
        let done = elements_done(limbs, len);
        assert!(done == 0 || done == len);
        let (low, high) = (&mut low[done..], &mut high[done..]);
        let (lc, lr) = low.as_chunks_mut::<2>();
        let (hc, hr) = high.as_chunks_mut::<2>();
        for (lo, hi) in lc.iter_mut().zip(hc) {
            for k in 0..2 {
                let (nu, nv) = transpose_butterfly_step_256(load_256::<L>(lo[k]), load_256::<L>(hi[k]), p);
                lo[k] = store_256::<L>(nu);
                hi[k] = store_256::<L>(nv);
            }
        }
        for (lo, hi) in lr.iter_mut().zip(&mut *hr) {
            let (nu, nv) = transpose_butterfly_step_256(load_256::<L>(*lo), load_256::<L>(*hi), p);
            *lo = store_256::<L>(nu);
            *hi = store_256::<L>(nv);
        }
        assert_eq!(lr.len(), hr.len());
    }
}

#[inline(always)]
pub(crate) unsafe fn transpose_from_low<L: Lane128>(low: &[Gf2_256], high: &mut [Gf2_256], twiddle: u128) {
    let len = low.len();
    assert_eq!(len, high.len());
    if twiddle == 0 {
        high.fill(Gf2_256::ZERO);
        return;
    }
    unsafe {
        let p = Mul128::<L>::new(twiddle);
        let limbs = wide_scale::<L>(low.as_ptr().cast(), high.as_mut_ptr().cast(), 2 * len, p);
        let done = elements_done(limbs, len);
        assert!(done == 0 || done == len);
        let (low, high) = (&low[done..], &mut high[done..]);
        let (lc, lr) = low.as_chunks::<2>();
        let (hc, hr) = high.as_chunks_mut::<2>();
        for (lo, hi) in lc.iter().zip(hc) {
            for k in 0..2 {
                let (v0, v1) = load_256::<L>(lo[k]);
                hi[k] = store_256::<L>((p.mul_v(v0), p.mul_v(v1)));
            }
        }
        for (lo, hi) in lr.iter().zip(&mut *hr) {
            let (v0, v1) = load_256::<L>(*lo);
            *hi = store_256::<L>((p.mul_v(v0), p.mul_v(v1)));
        }
        assert_eq!(lr.len(), hr.len());
    }
}

#[inline(always)]
pub(crate) unsafe fn transpose_from_high<L: Lane128>(
    low: &mut [Gf2_256],
    high: &mut [Gf2_256],
    twiddle: u128,
) {
    let len = low.len();
    assert_eq!(len, high.len());
    if twiddle == 0 {
        low.copy_from_slice(high);
        return;
    }
    unsafe {
        let p = Mul128::<L>::new(twiddle ^ 1);
        let limbs = wide_copy_scale::<L>(low.as_mut_ptr().cast(), high.as_mut_ptr().cast(), 2 * len, p);
        let done = elements_done(limbs, len);
        assert!(done == 0 || done == len);
        let (low, high) = (&mut low[done..], &mut high[done..]);
        let (lc, lr) = low.as_chunks_mut::<2>();
        let (hc, hr) = high.as_chunks_mut::<2>();
        for (lo, hi) in lc.iter_mut().zip(hc) {
            for k in 0..2 {
                let (v0, v1) = load_256::<L>(hi[k]);
                lo[k] = store_256::<L>((v0, v1));
                hi[k] = store_256::<L>((p.mul_v(v0), p.mul_v(v1)));
            }
        }
        for (lo, hi) in lr.iter_mut().zip(&mut *hr) {
            let (v0, v1) = load_256::<L>(*hi);
            *lo = store_256::<L>((v0, v1));
            *hi = store_256::<L>((p.mul_v(v0), p.mul_v(v1)));
        }
        assert_eq!(lr.len(), hr.len());
    }
}

#[inline(always)]
pub(crate) unsafe fn transpose_radix8_outer<L: Lane128>(
    values: &mut [Gf2_256],
    w4: u128,
    w2: [u128; 2],
    w1: [u128; 4],
) {
    let len = values.len();
    assert!(len >= 8 && len.is_multiple_of(8));
    let p2_w = w2[0] ^ w2[1];
    let p4_w = w1[0] ^ w1[2];
    assert!(w1[1] == (w1[0] ^ p2_w) && w1[3] == (w1[1] ^ p4_w));
    unsafe {
        let (m4, m2_0, m1_0) = (Mul128::<L>::new(w4), Mul128::<L>::new(w2[0]), Mul128::<L>::new(w1[0]));
        let (p2, p4) = (Mul128::<L>::new(p2_w), Mul128::<L>::new(p4_w));
        let octants = split_octants_mut(values);
        let e = len / 8;
        let rows: [*mut u128; 8] = std::array::from_fn(|k| octants[k].as_mut_ptr().cast());
        let m2 = [m2_0, m2_0.xor(p2)];
        let m1_1 = m1_0.xor(p2);
        let m1 = [m1_0, m1_1, m1_0.xor(p4), m1_1.xor(p4)];
        let limbs =
            wide_radix8_twiddles::<L, true>(rows.map(<*mut u128>::cast_const), rows, 2 * e, m4, m2, m1);
        let done = elements_done(limbs, e);
        assert!(done == 0 || done == e);
        for i in done..e {
            let mut v0: [L::V; 8] = std::array::from_fn(|k| L::load(octants[k][i].0));
            transpose_radix8_8lanes_compact(&mut v0, m4, m2_0, m1_0, p2, p4);
            for k in 0..8 {
                octants[k][i].0 = L::store(v0[k]);
            }
            let mut v1: [L::V; 8] = std::array::from_fn(|k| L::load(octants[k][i].1));
            transpose_radix8_8lanes_compact(&mut v1, m4, m2_0, m1_0, p2, p4);
            for k in 0..8 {
                octants[k][i].1 = L::store(v1[k]);
            }
        }
        assert_eq!(e * 8, len);
    }
}
