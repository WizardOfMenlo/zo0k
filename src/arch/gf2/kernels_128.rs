use super::lane128::{
    Acc128, KernelHooks, LANES_MAX, Lane128, Mul128, butterfly_step_v, fold_lanes, mul_128_v,
    radix8_8lanes_compact, radix8_8lanes_partial, radix8_8lanes_twiddles, radix8_8lanes_zero_prefix,
    reduce_lm, square_128, strided_rows, strided_rows_mut, transpose_butterfly_step_v,
    transpose_radix8_8lanes_compact, transpose_radix8_8lanes_twiddles, wide_butterfly, wide_copy_scale,
    wide_radix4, wide_radix8_twiddles, wide_radix8_zero_prefix, wide_scale, wide_xor,
};
use crate::field::{Field, Gf2_128};
use std::mem::MaybeUninit;

#[inline(always)]
unsafe fn load_tile_8<L: Lane128>(src: &[Gf2_128; 8]) -> [L::V; 8] {
    unsafe {
        [
            L::load(src[0].0),
            L::load(src[1].0),
            L::load(src[2].0),
            L::load(src[3].0),
            L::load(src[4].0),
            L::load(src[5].0),
            L::load(src[6].0),
            L::load(src[7].0),
        ]
    }
}

#[inline(always)]
unsafe fn store_tile_8<L: Lane128>(dst: &mut [Gf2_128; 8], vals: [L::V; 8]) {
    unsafe {
        for t in 0..8 {
            dst[t] = Gf2_128(L::store(vals[t]));
        }
    }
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
fn split_octants_mut(values: &mut [Gf2_128]) -> [&mut [Gf2_128]; 8] {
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
fn split_octants_ref(values: &[Gf2_128]) -> [&[Gf2_128]; 8] {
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
fn split_high_octants(novel_high: &[Gf2_128], e: usize) -> [&[Gf2_128]; 8] {
    std::array::from_fn(|k| {
        let start = k * e;
        if start < novel_high.len() { &novel_high[start..novel_high.len().min(start + e)] } else { &[] }
    })
}

const WIDE_POWER_VECTORS: usize = 4;
const WIDE_HORNER_CHAINS: usize = 8;

#[inline(always)]
unsafe fn wide_inner_product<L: Lane128>(ap: *const u128, bp: *const u128, len: usize) -> (usize, Acc128<L>) {
    const { assert!(size_of::<<L::W as Lane128>::V>() == 16 * <L::W as Lane128>::LANES) };
    let lanes = <L::W as Lane128>::LANES;
    unsafe {
        if lanes == 1 {
            return (0, Acc128::zero());
        }
        let runs = len / lanes;
        let mut acc0 = Acc128::<L::W>::zero();
        let mut acc1 = Acc128::<L::W>::zero();
        for pair in 0..runs / 2 {
            let at = 2 * pair * lanes;
            let (a0, b0) = (<L::W as Lane128>::load_run(ap.add(at)), <L::W as Lane128>::load_run(bp.add(at)));
            acc0.add_product(a0, b0);
            let (a1, b1) = (
                <L::W as Lane128>::load_run(ap.add(at + lanes)),
                <L::W as Lane128>::load_run(bp.add(at + lanes)),
            );
            acc1.add_product(a1, b1);
        }
        if runs % 2 == 1 {
            let at = (runs - 1) * lanes;
            acc0.add_product(
                <L::W as Lane128>::load_run(ap.add(at)),
                <L::W as Lane128>::load_run(bp.add(at)),
            );
        }
        let done = runs * lanes;
        assert!(done.is_multiple_of(lanes) && done <= len && len - done < lanes);
        (done, Acc128::fold_wide(acc0.merge(acc1)))
    }
}

#[inline(always)]
unsafe fn wide_round_coefficients<L: Lane128>(
    low: [*const u128; 2],
    high: [*const u128; 2],
    len: usize,
) -> (usize, Acc128<L>, Acc128<L>) {
    const { assert!(size_of::<<L::W as Lane128>::V>() == 16 * <L::W as Lane128>::LANES) };
    let lanes = <L::W as Lane128>::LANES;
    unsafe {
        if lanes == 1 {
            return (0, Acc128::zero(), Acc128::zero());
        }
        let runs = len / lanes;
        let mut c = Acc128::<L::W>::zero();
        let mut q = Acc128::<L::W>::zero();
        for run in 0..runs {
            let at = run * lanes;
            let (x, y) =
                (<L::W as Lane128>::load_run(low[0].add(at)), <L::W as Lane128>::load_run(low[1].add(at)));
            let (xh, yh) =
                (<L::W as Lane128>::load_run(high[0].add(at)), <L::W as Lane128>::load_run(high[1].add(at)));
            c.add_product(x, y);
            q.add_product(<L::W as Lane128>::xor(xh, x), <L::W as Lane128>::xor(yh, y));
        }
        let done = runs * lanes;
        assert!(done.is_multiple_of(lanes) && done <= len && len - done < lanes);
        (done, Acc128::fold_wide(c), Acc128::fold_wide(q))
    }
}

#[inline(always)]
unsafe fn wide_fold<L: Lane128>(lp: *mut u128, hp: *const u128, len: usize, p: Mul128<L>) -> usize {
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
            let (l, h) = (<L::W as Lane128>::load_run(lp.add(at)), <L::W as Lane128>::load_run(hp.add(at)));
            <L::W as Lane128>::store_run(lp.add(at), wp.mul_xor_v(l, <L::W as Lane128>::xor(h, l)));
        }
    }
    let done = runs * lanes;
    assert!(done.is_multiple_of(lanes) && done <= len && len - done < lanes);
    done
}

#[inline(always)]
unsafe fn wide_eq_extend<L: Lane128>(lp: *mut u128, hp: *mut u128, len: usize, p: Mul128<L>) -> usize {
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
            let l = <L::W as Lane128>::load_run(lp.add(at));
            let h = wp.mul_v(l);
            <L::W as Lane128>::store_run(hp.add(at), h);
            <L::W as Lane128>::store_run(lp.add(at), <L::W as Lane128>::xor(l, h));
        }
    }
    let done = runs * lanes;
    assert!(done.is_multiple_of(lanes) && done <= len && len - done < lanes);
    done
}

#[inline(always)]
unsafe fn wide_add_scaled<L: Lane128>(dp: *mut u128, sp: *const u128, len: usize, p: Mul128<L>) -> usize {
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
            let (d, s) = (<L::W as Lane128>::load_run(dp.add(at)), <L::W as Lane128>::load_run(sp.add(at)));
            <L::W as Lane128>::store_run(dp.add(at), wp.mul_xor_v(d, s));
        }
    }
    let done = runs * lanes;
    assert!(done.is_multiple_of(lanes) && done <= len && len - done < lanes);
    done
}

#[inline(always)]
unsafe fn wide_add_scaled_4<L: Lane128>(
    dp: *mut u128,
    sp: [*const u128; 4],
    len: usize,
    p: [Mul128<L>; 4],
) -> usize {
    const { assert!(size_of::<<L::W as Lane128>::V>() == 16 * <L::W as Lane128>::LANES) };
    let lanes = <L::W as Lane128>::LANES;
    if lanes == 1 {
        return 0;
    }
    let runs = len / lanes;
    unsafe {
        let wp = [p[0].widen(), p[1].widen(), p[2].widen(), p[3].widen()];
        for run in 0..runs {
            let at = run * lanes;
            let (l0, m0) = wp[0].mul_lm(<L::W as Lane128>::load_run(sp[0].add(at)));
            let (l1, m1) = wp[1].mul_lm(<L::W as Lane128>::load_run(sp[1].add(at)));
            let (l2, m2) = wp[2].mul_lm(<L::W as Lane128>::load_run(sp[2].add(at)));
            let (l3, m3) = wp[3].mul_lm(<L::W as Lane128>::load_run(sp[3].add(at)));
            let d = <L::W as Lane128>::load_run(dp.add(at));
            let l =
                <L::W as Lane128>::xor3(d, <L::W as Lane128>::xor(l0, l1), <L::W as Lane128>::xor(l2, l3));
            let m = <L::W as Lane128>::xor(<L::W as Lane128>::xor(m0, m1), <L::W as Lane128>::xor(m2, m3));
            <L::W as Lane128>::store_run(dp.add(at), reduce_lm::<L::W>(l, m));
        }
    }
    let done = runs * lanes;
    assert!(done.is_multiple_of(lanes) && done <= len && len - done < lanes);
    done
}

#[inline(always)]
unsafe fn wide_add_powers<L: Lane128>(tp: *mut u128, len: usize, x: u128, scale: u128) -> (usize, u128) {
    const { assert!(size_of::<<L::W as Lane128>::V>() == 16 * <L::W as Lane128>::LANES) };
    const { assert!(<L::W as Lane128>::LANES <= LANES_MAX && <L::W as Lane128>::LANES.is_power_of_two()) };
    let lanes = <L::W as Lane128>::LANES;
    let chains = WIDE_POWER_VECTORS * lanes;
    if lanes == 1 || len < 2 * chains {
        return (0, scale);
    }
    let steps = len / chains;
    unsafe {
        let mut powers = [0u128; WIDE_POWER_VECTORS * LANES_MAX];
        powers[0] = scale;
        let (mut filled, mut stride) = (1, x);
        for _ in 0..chains.trailing_zeros() {
            let by_stride = Mul128::<L>::new(stride);
            for k in 0..filled {
                powers[filled + k] = by_stride.mul(powers[k]);
            }
            stride = square_128::<L>(stride);
            filled *= 2;
        }
        assert_eq!(filled, chains);
        let by_chains = Mul128::<L>::new(stride).widen();
        let mut s = [<L::W as Lane128>::zero(); WIDE_POWER_VECTORS];
        for (v, power) in s.iter_mut().enumerate() {
            *power = <L::W as Lane128>::load_run(powers.as_ptr().add(v * lanes));
        }
        for step in 0..steps {
            for (v, power) in s.iter_mut().enumerate() {
                let at = tp.add(step * chains + v * lanes);
                <L::W as Lane128>::store_run(
                    at,
                    <L::W as Lane128>::xor(<L::W as Lane128>::load_run(at), *power),
                );
                *power = by_chains.mul_v(*power);
            }
        }
        let done = steps * chains;
        assert!(done <= len && len - done < chains);
        (done, <L::W as Lane128>::store(s[0]))
    }
}

#[inline(always)]
unsafe fn wide_horner_8way<L: Lane128>(chunks: &[[Gf2_128; 8]], px8: Mul128<L>, a: &mut [L::V; 8]) -> bool {
    const { assert!(size_of::<<L::W as Lane128>::V>() == 16 * <L::W as Lane128>::LANES) };
    const { assert!(<L::W as Lane128>::LANES <= LANES_MAX && <L::W as Lane128>::LANES.is_power_of_two()) };
    let lanes = <L::W as Lane128>::LANES;
    if lanes == 1 {
        return false;
    }
    let vectors = WIDE_HORNER_CHAINS / lanes;
    assert!(vectors * lanes == WIDE_HORNER_CHAINS && vectors <= WIDE_HORNER_CHAINS / 2);
    unsafe {
        let mut sums = [0u128; WIDE_HORNER_CHAINS];
        for k in 0..WIDE_HORNER_CHAINS {
            sums[k] = L::store(a[k]);
        }
        let mut w = [<L::W as Lane128>::zero(); WIDE_HORNER_CHAINS / 2];
        let w = &mut w[..vectors];
        for (v, sum) in w.iter_mut().enumerate() {
            *sum = <L::W as Lane128>::load_run(sums.as_ptr().add(v * lanes));
        }
        let wp = px8.widen();
        for chunk in chunks.iter().rev() {
            let at = chunk.as_ptr().cast::<u128>();
            for (v, sum) in w.iter_mut().enumerate() {
                *sum = wp.mul_xor_v(<L::W as Lane128>::load_run(at.add(v * lanes)), *sum);
            }
        }
        for (v, sum) in w.iter().enumerate() {
            <L::W as Lane128>::store_run(sums.as_mut_ptr().add(v * lanes), *sum);
        }
        for k in 0..WIDE_HORNER_CHAINS {
            a[k] = L::load(sums[k]);
        }
    }
    true
}

#[inline(always)]
unsafe fn eval_horner_blocked_wide<L: Lane128>(coefficients: &[Gf2_128], x: u128) -> Gf2_128 {
    const BLOCK: usize = 32;
    const VECTORS_MAX: usize = BLOCK / 2;
    const { assert!(size_of::<<L::W as Lane128>::V>() == 16 * <L::W as Lane128>::LANES) };
    let (len, lanes) = (coefficients.len(), <L::W as Lane128>::LANES);
    let vectors = BLOCK / lanes;
    assert!(len >= 2 * BLOCK && lanes >= 2 && vectors * lanes == BLOCK && vectors.is_multiple_of(2));
    unsafe {
        let px = Mul128::<L>::new(x);
        let mut powers = [0u128; BLOCK];
        let mut cur = L::load(1);
        for power in &mut powers {
            *power = L::store(cur);
            cur = px.mul_v(cur);
        }
        let px32 = Mul128::<L>::new(L::store(cur)).widen();
        let mut p = [<L::W as Lane128>::zero(); VECTORS_MAX];
        let mut ps = [<L::W as Lane128>::zero(); VECTORS_MAX];
        for v in 0..vectors {
            let run = <L::W as Lane128>::load_run(powers.as_ptr().add(v * lanes));
            p[v] = <L::W as Lane128>::pack_v(run);
            ps[v] = <L::W as Lane128>::pack_v(Acc128::<L::W>::precompute_aux(run));
        }
        let rem = len % BLOCK;
        let full = len - rem;
        let mut tail_acc = Acc128::<L>::zero();
        for k in 0..rem {
            tail_acc.add_product(L::load(coefficients[full + k].0), L::load(powers[k]));
        }
        let mut seed = [0u128; LANES_MAX];
        seed[0] = L::store(tail_acc.reduce());
        let mut acc = <L::W as Lane128>::load_run(seed.as_ptr());
        let first = coefficients.as_ptr().cast::<u128>();
        for block in (0..full / BLOCK).rev() {
            let at = first.add(block * BLOCK);
            let mut a0 = Acc128::<L::W>::zero();
            let mut a1 = Acc128::<L::W>::zero();
            for pair in 0..vectors / 2 {
                let (even, odd) = (2 * pair, 2 * pair + 1);
                a0.add_product_pre(<L::W as Lane128>::load_run(at.add(even * lanes)), p[even], ps[even]);
                a1.add_product_pre(<L::W as Lane128>::load_run(at.add(odd * lanes)), p[odd], ps[odd]);
            }
            acc = px32.mul_xor_v(a0.merge(a1).reduce(), acc);
        }
        assert!(full >= BLOCK && full <= len);
        Gf2_128(fold_lanes::<L::W>(acc))
    }
}

#[inline(always)]
unsafe fn eval_horner_8way<L: Lane128>(coefficients: &[Gf2_128], x: u128) -> Gf2_128 {
    let len = coefficients.len();
    assert!(len >= 8);
    unsafe {
        let px = Mul128::<L>::new(x);
        let x2 = square_128::<L>(x);
        let x4 = square_128::<L>(x2);
        let px8 = Mul128::<L>::new(square_128::<L>(x4));
        let rem = len & 7;
        let full = len - rem;
        let mut a = [L::zero(); 8];
        for k in 0..rem {
            a[k] = L::load(coefficients[full + k].0);
        }
        let (chunks, _) = coefficients[..full].as_chunks::<8>();
        assert_eq!(chunks.len() * 8, full);
        if !wide_horner_8way::<L>(chunks, px8, &mut a) {
            for chunk in chunks.iter().rev() {
                for k in 0..8 {
                    a[k] = px8.mul_xor_v(L::load(chunk[k].0), a[k]);
                }
            }
        }
        let mut acc = L::zero();
        for k in (0..8).rev() {
            acc = px.mul_xor_v(a[k], acc);
        }
        Gf2_128(L::store(acc))
    }
}

#[inline(always)]
pub(crate) unsafe fn eval_horner_blocked_body<L: Lane128>(coefficients: &[Gf2_128], x: u128) -> Gf2_128 {
    const BLOCK: usize = 32;
    let len = coefficients.len();
    assert!(len >= 2 * BLOCK);
    unsafe {
        if <L::W as Lane128>::LANES > 1 {
            return eval_horner_blocked_wide::<L>(coefficients, x);
        }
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
        let mut tail_acc = Acc128::<L>::zero();
        for k in 0..rem {
            tail_acc.add_product_pre(L::load(coefficients[full + k].0), p[k], ps[k]);
        }
        let mut acc = tail_acc.reduce();
        let (blocks, _) = coefficients[..full].as_chunks::<BLOCK>();
        assert_eq!(blocks.len() * BLOCK, full);
        for chunk in blocks.iter().rev() {
            let mut a0 = Acc128::<L>::zero();
            let mut a1 = Acc128::<L>::zero();
            let mut a2 = Acc128::<L>::zero();
            let mut a3 = Acc128::<L>::zero();
            for j in 0..(BLOCK / 4) {
                let k = 4 * j;
                a0.add_product_pre(L::load(chunk[k].0), p[k], ps[k]);
                a1.add_product_pre(L::load(chunk[k + 1].0), p[k + 1], ps[k + 1]);
                a2.add_product_pre(L::load(chunk[k + 2].0), p[k + 2], ps[k + 2]);
                a3.add_product_pre(L::load(chunk[k + 3].0), p[k + 3], ps[k + 3]);
            }
            let block_sum = a0.merge(a1).merge(a2.merge(a3)).reduce();
            acc = px32.mul_xor_v(block_sum, acc);
        }
        Gf2_128(L::store(acc))
    }
}

#[inline(always)]
pub(crate) unsafe fn inner_product<L: Lane128>(a: &[Gf2_128], b: &[Gf2_128]) -> Gf2_128 {
    assert_eq!(a.len(), b.len());
    unsafe {
        let (done, mut acc0) = wide_inner_product::<L>(a.as_ptr().cast(), b.as_ptr().cast(), a.len());
        let (a, b) = (&a[done..], &b[done..]);
        let mut acc1 = Acc128::<L>::zero();
        let mut acc2 = Acc128::<L>::zero();
        let mut acc3 = Acc128::<L>::zero();
        let (ac, ar) = a.as_chunks::<4>();
        let (bc, br) = b.as_chunks::<4>();
        for (x, y) in ac.iter().zip(bc) {
            acc0.add_product(L::load(x[0].0), L::load(y[0].0));
            acc1.add_product(L::load(x[1].0), L::load(y[1].0));
            acc2.add_product(L::load(x[2].0), L::load(y[2].0));
            acc3.add_product(L::load(x[3].0), L::load(y[3].0));
        }
        let mut acc = acc0.merge(acc1).merge(acc2.merge(acc3));
        for (x, y) in ar.iter().zip(br) {
            acc.add_product(L::load(x.0), L::load(y.0));
        }
        assert_eq!(ar.len(), br.len());
        Gf2_128(L::store(acc.reduce()))
    }
}

#[inline(always)]
pub(crate) unsafe fn round_coefficients<L: Lane128>(
    a_low: &[Gf2_128],
    a_high: &[Gf2_128],
    b_low: &[Gf2_128],
    b_high: &[Gf2_128],
) -> (Gf2_128, Gf2_128) {
    let len = a_low.len();
    assert!(a_high.len() == len && b_low.len() == len && b_high.len() == len);
    unsafe {
        let low = [a_low.as_ptr().cast(), b_low.as_ptr().cast()];
        let high = [a_high.as_ptr().cast(), b_high.as_ptr().cast()];
        let (done, mut c0, mut q0) = wide_round_coefficients::<L>(low, high, len);
        let (a_low, a_high, b_low, b_high) =
            (&a_low[done..], &a_high[done..], &b_low[done..], &b_high[done..]);
        let mut c1 = Acc128::<L>::zero();
        let mut q1 = Acc128::<L>::zero();
        let (al_c, al_r) = a_low.as_chunks::<4>();
        let (ah_c, ah_r) = a_high.as_chunks::<4>();
        let (bl_c, bl_r) = b_low.as_chunks::<4>();
        let (bh_c, bh_r) = b_high.as_chunks::<4>();
        for (((al, ah), bl), bh) in al_c.iter().zip(ah_c).zip(bl_c).zip(bh_c) {
            for k in 0..2 {
                let (x0, y0) = (L::load(al[2 * k].0), L::load(bl[2 * k].0));
                let (x1, y1) = (L::load(al[2 * k + 1].0), L::load(bl[2 * k + 1].0));
                c0.add_product(x0, y0);
                q0.add_product(L::xor(L::load(ah[2 * k].0), x0), L::xor(L::load(bh[2 * k].0), y0));
                c1.add_product(x1, y1);
                q1.add_product(L::xor(L::load(ah[2 * k + 1].0), x1), L::xor(L::load(bh[2 * k + 1].0), y1));
            }
        }
        let mut c_acc = c0.merge(c1);
        let mut q_acc = q0.merge(q1);
        for i in 0..al_r.len() {
            let (al, ah) = (L::load(al_r[i].0), L::load(ah_r[i].0));
            let (bl, bh) = (L::load(bl_r[i].0), L::load(bh_r[i].0));
            c_acc.add_product(al, bl);
            q_acc.add_product(L::xor(ah, al), L::xor(bh, bl));
        }
        assert_eq!(al_r.len(), bh_r.len());
        (Gf2_128(L::store(c_acc.reduce())), Gf2_128(L::store(q_acc.reduce())))
    }
}

#[inline(always)]
unsafe fn wide_r1cs_round_first<L: Lane128>(
    low: [*const u128; 3],
    high: [*const u128; 3],
    len: usize,
) -> (usize, Acc128<L>, Acc128<L>) {
    const { assert!(size_of::<<L::W as Lane128>::V>() == 16 * <L::W as Lane128>::LANES) };
    let lanes = <L::W as Lane128>::LANES;
    unsafe {
        if lanes == 1 {
            return (0, Acc128::zero(), Acc128::zero());
        }
        let runs = len / lanes;
        let mut s_lo = Acc128::<L::W>::zero();
        let mut s_sl = Acc128::<L::W>::zero();
        for run in 0..runs {
            let at = run * lanes;
            let da = <L::W as Lane128>::xor(
                <L::W as Lane128>::load_run(high[0].add(at)),
                <L::W as Lane128>::load_run(low[0].add(at)),
            );
            let db = <L::W as Lane128>::xor(
                <L::W as Lane128>::load_run(high[1].add(at)),
                <L::W as Lane128>::load_run(low[1].add(at)),
            );
            let r2 = mul_128_v::<L::W>(da, db);
            let el = <L::W as Lane128>::load_run(low[2].add(at));
            let es = <L::W as Lane128>::xor(<L::W as Lane128>::load_run(high[2].add(at)), el);
            s_lo.add_product(r2, el);
            s_sl.add_product(r2, es);
        }
        let done = runs * lanes;
        assert!(done.is_multiple_of(lanes) && done <= len && len - done < lanes);
        (done, Acc128::fold_wide(s_lo), Acc128::fold_wide(s_sl))
    }
}

#[inline(always)]
unsafe fn wide_r1cs_round_general<L: Lane128>(
    low: [*const u128; 4],
    high: [*const u128; 4],
    len: usize,
) -> (usize, [Acc128<L>; 4]) {
    const { assert!(size_of::<<L::W as Lane128>::V>() == 16 * <L::W as Lane128>::LANES) };
    let lanes = <L::W as Lane128>::LANES;
    unsafe {
        if lanes == 1 {
            return (0, [Acc128::zero(); 4]);
        }
        let runs = len / lanes;
        let (mut p0, mut p2, mut p3, mut p1t) =
            (Acc128::<L::W>::zero(), Acc128::<L::W>::zero(), Acc128::<L::W>::zero(), Acc128::<L::W>::zero());
        for run in 0..runs {
            let at = run * lanes;
            let (al, ah) =
                (<L::W as Lane128>::load_run(low[0].add(at)), <L::W as Lane128>::load_run(high[0].add(at)));
            let (bl, bh) =
                (<L::W as Lane128>::load_run(low[1].add(at)), <L::W as Lane128>::load_run(high[1].add(at)));
            let (cl, ch) =
                (<L::W as Lane128>::load_run(low[2].add(at)), <L::W as Lane128>::load_run(high[2].add(at)));
            let (el, eh) =
                (<L::W as Lane128>::load_run(low[3].add(at)), <L::W as Lane128>::load_run(high[3].add(at)));
            let r0 = <L::W as Lane128>::xor(mul_128_v::<L::W>(al, bl), cl);
            let r_at_1 = <L::W as Lane128>::xor(mul_128_v::<L::W>(ah, bh), ch);
            let r2 = mul_128_v::<L::W>(<L::W as Lane128>::xor(ah, al), <L::W as Lane128>::xor(bh, bl));
            let r1 = <L::W as Lane128>::xor3(r_at_1, r0, r2);
            let es = <L::W as Lane128>::xor(eh, el);
            p0.add_product(r0, el);
            p3.add_product(r2, es);
            p1t.add_product(r_at_1, eh);
            p2.add_product(r2, el);
            p2.add_product(r1, es);
        }
        let done = runs * lanes;
        assert!(done.is_multiple_of(lanes) && done <= len && len - done < lanes);
        (done, [Acc128::fold_wide(p0), Acc128::fold_wide(p2), Acc128::fold_wide(p3), Acc128::fold_wide(p1t)])
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn r1cs_round_first<L: Lane128>(
    a_low: &[Gf2_128],
    a_high: &[Gf2_128],
    b_low: &[Gf2_128],
    b_high: &[Gf2_128],
    eq_low: &[Gf2_128],
    eq_high: &[Gf2_128],
) -> [Gf2_128; 4] {
    let len = a_low.len();
    assert!(a_high.len() == len && b_low.len() == len && b_high.len() == len);
    assert!(eq_low.len() == len && eq_high.len() == len);
    unsafe {
        let low = [a_low.as_ptr().cast(), b_low.as_ptr().cast(), eq_low.as_ptr().cast()];
        let high = [a_high.as_ptr().cast(), b_high.as_ptr().cast(), eq_high.as_ptr().cast()];
        let (done, mut s_lo0, mut s_sl0) = wide_r1cs_round_first::<L>(low, high, len);
        let (mut s_lo1, mut s_sl1) = (Acc128::<L>::zero(), Acc128::<L>::zero());
        let mut i = done;
        while i + 2 <= len {
            let da0 = L::xor(L::load(a_high[i].0), L::load(a_low[i].0));
            let db0 = L::xor(L::load(b_high[i].0), L::load(b_low[i].0));
            let r20 = mul_128_v::<L>(da0, db0);
            let el0 = L::load(eq_low[i].0);
            s_lo0.add_product(r20, el0);
            s_sl0.add_product(r20, L::xor(L::load(eq_high[i].0), el0));
            let da1 = L::xor(L::load(a_high[i + 1].0), L::load(a_low[i + 1].0));
            let db1 = L::xor(L::load(b_high[i + 1].0), L::load(b_low[i + 1].0));
            let r21 = mul_128_v::<L>(da1, db1);
            let el1 = L::load(eq_low[i + 1].0);
            s_lo1.add_product(r21, el1);
            s_sl1.add_product(r21, L::xor(L::load(eq_high[i + 1].0), el1));
            i += 2;
        }
        let (mut s_lo, mut s_sl) = (s_lo0.merge(s_lo1), s_sl0.merge(s_sl1));
        if i < len {
            let r2 = mul_128_v::<L>(
                L::xor(L::load(a_high[i].0), L::load(a_low[i].0)),
                L::xor(L::load(b_high[i].0), L::load(b_low[i].0)),
            );
            let el = L::load(eq_low[i].0);
            s_lo.add_product(r2, el);
            s_sl.add_product(r2, L::xor(L::load(eq_high[i].0), el));
        }
        let sum_lo = Gf2_128(L::store(s_lo.reduce()));
        let sum_slope = Gf2_128(L::store(s_sl.reduce()));
        [Gf2_128::ZERO, sum_lo, sum_lo + sum_slope, sum_slope]
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn r1cs_round_general<L: Lane128>(
    a_low: &[Gf2_128],
    a_high: &[Gf2_128],
    b_low: &[Gf2_128],
    b_high: &[Gf2_128],
    c_low: &[Gf2_128],
    c_high: &[Gf2_128],
    eq_low: &[Gf2_128],
    eq_high: &[Gf2_128],
) -> [Gf2_128; 4] {
    let len = a_low.len();
    assert!(a_high.len() == len && b_low.len() == len && b_high.len() == len);
    assert!(c_low.len() == len && c_high.len() == len && eq_low.len() == len && eq_high.len() == len);
    unsafe {
        let low =
            [a_low.as_ptr().cast(), b_low.as_ptr().cast(), c_low.as_ptr().cast(), eq_low.as_ptr().cast()];
        let high =
            [a_high.as_ptr().cast(), b_high.as_ptr().cast(), c_high.as_ptr().cast(), eq_high.as_ptr().cast()];
        let (done, [mut p0_acc, mut p2_acc, mut p3_acc, mut p1t_acc]) =
            wide_r1cs_round_general::<L>(low, high, len);
        for i in done..len {
            let (al, ah) = (L::load(a_low[i].0), L::load(a_high[i].0));
            let (bl, bh) = (L::load(b_low[i].0), L::load(b_high[i].0));
            let (cl, ch) = (L::load(c_low[i].0), L::load(c_high[i].0));
            let (el, eh) = (L::load(eq_low[i].0), L::load(eq_high[i].0));
            let r0 = L::xor(mul_128_v::<L>(al, bl), cl);
            let r_at_1 = L::xor(mul_128_v::<L>(ah, bh), ch);
            let r2 = mul_128_v::<L>(L::xor(ah, al), L::xor(bh, bl));
            let r1 = L::xor3(r_at_1, r0, r2);
            let es = L::xor(eh, el);
            p0_acc.add_product(r0, el);
            p3_acc.add_product(r2, es);
            p1t_acc.add_product(r_at_1, eh);
            p2_acc.add_product(r2, el);
            p2_acc.add_product(r1, es);
        }
        let p0 = Gf2_128(L::store(p0_acc.reduce()));
        let p2 = Gf2_128(L::store(p2_acc.reduce()));
        let p3 = Gf2_128(L::store(p3_acc.reduce()));
        let p_at_1 = Gf2_128(L::store(p1t_acc.reduce()));
        [p0, p_at_1 + p0 + p2 + p3, p2, p3]
    }
}

#[inline(always)]
pub(crate) unsafe fn fold_slice<L: Lane128>(low: &mut [Gf2_128], high: &[Gf2_128], challenge: Gf2_128) {
    let len = low.len();
    assert_eq!(len, high.len());
    if challenge.0 == 0 {
        return;
    }
    unsafe {
        let p = Mul128::<L>::new(challenge.0);
        let done = wide_fold::<L>(low.as_mut_ptr().cast(), high.as_ptr().cast(), len, p);
        let (low, high) = (&mut low[done..], &high[done..]);
        let (lc, lr) = low.as_chunks_mut::<4>();
        let (hc, hr) = high.as_chunks::<4>();
        for (lo, hi) in lc.iter_mut().zip(hc) {
            for k in 0..4 {
                let l = L::load(lo[k].0);
                let h = L::load(hi[k].0);
                lo[k] = Gf2_128(L::store(p.mul_xor_v(l, L::xor(h, l))));
            }
        }
        for (lo, hi) in lr.iter_mut().zip(hr) {
            let l = L::load(lo.0);
            let h = L::load(hi.0);
            *lo = Gf2_128(L::store(p.mul_xor_v(l, L::xor(h, l))));
        }
        assert_eq!(lr.len(), hr.len());
    }
}

#[inline(always)]
pub(crate) unsafe fn eq_extend_uninit<L: Lane128>(
    low: &mut [Gf2_128],
    high: &mut [MaybeUninit<Gf2_128>],
    coordinate: Gf2_128,
) {
    let len = low.len();
    assert_eq!(len, high.len());
    unsafe {
        let p = Mul128::<L>::new(coordinate.0);
        let done = wide_eq_extend::<L>(low.as_mut_ptr().cast(), high.as_mut_ptr().cast(), len, p);
        let (low, high) = (&mut low[done..], &mut high[done..]);
        let (lc, lr) = low.as_chunks_mut::<4>();
        let (hc, hr) = high.as_chunks_mut::<4>();
        for (lo, hi) in lc.iter_mut().zip(hc) {
            for k in 0..4 {
                let l = L::load(lo[k].0);
                let h = p.mul_v(l);
                hi[k].write(Gf2_128(L::store(h)));
                lo[k] = Gf2_128(L::store(L::xor(l, h)));
            }
        }
        for (lo, hi) in lr.iter_mut().zip(&mut *hr) {
            let l = L::load(lo.0);
            let h = p.mul_v(l);
            hi.write(Gf2_128(L::store(h)));
            *lo = Gf2_128(L::store(L::xor(l, h)));
        }
        assert_eq!(lr.len(), hr.len());
    }
}

#[inline(always)]
pub(crate) unsafe fn add_scaled_slice<L: Lane128>(dst: &mut [Gf2_128], src: &[Gf2_128], scale: Gf2_128) {
    let len = dst.len();
    assert_eq!(len, src.len());
    if scale.0 == 0 {
        return;
    }
    unsafe {
        let p = Mul128::<L>::new(scale.0);
        let done = wide_add_scaled::<L>(dst.as_mut_ptr().cast(), src.as_ptr().cast(), len, p);
        let (dst, src) = (&mut dst[done..], &src[done..]);
        let (dc, dr) = dst.as_chunks_mut::<4>();
        let (sc, sr) = src.as_chunks::<4>();
        for (d, s) in dc.iter_mut().zip(sc) {
            for k in 0..4 {
                d[k] = Gf2_128(L::store(p.mul_xor_v(L::load(d[k].0), L::load(s[k].0))));
            }
        }
        for (d, s) in dr.iter_mut().zip(sr) {
            *d = Gf2_128(L::store(p.mul_xor_v(L::load(d.0), L::load(s.0))));
        }
        assert_eq!(dr.len(), sr.len());
    }
}

#[inline(always)]
pub(crate) unsafe fn scale_slice<L: Lane128>(dst: &mut [Gf2_128], scale: Gf2_128) {
    let len = dst.len();
    if scale.0 == 1 {
        return;
    }
    if scale.0 == 0 {
        dst.fill(Gf2_128::ZERO);
        return;
    }
    unsafe {
        let p = Mul128::<L>::new(scale.0);
        let dp: *mut u128 = dst.as_mut_ptr().cast();
        let done = wide_scale::<L>(dp.cast_const(), dp, len, p);
        let dst = &mut dst[done..];
        let (dc, dr) = dst.as_chunks_mut::<4>();
        for d in dc {
            for entry in d.iter_mut() {
                *entry = Gf2_128(L::store(p.mul_v(L::load(entry.0))));
            }
        }
        for d in &mut *dr {
            *d = Gf2_128(L::store(p.mul_v(L::load(d.0))));
        }
        assert!(len >= dr.len());
        assert!(dr.len() < 4);
    }
}

#[inline(always)]
pub(crate) unsafe fn scale_to_uninit<L: Lane128>(
    dst: &mut [MaybeUninit<Gf2_128>],
    src: &[Gf2_128],
    scale: Gf2_128,
) {
    let len = dst.len();
    assert_eq!(len, src.len());
    if scale.0 == 0 {
        for d in dst {
            d.write(Gf2_128::ZERO);
        }
        return;
    }
    unsafe {
        let p = Mul128::<L>::new(scale.0);
        let done = wide_scale::<L>(src.as_ptr().cast(), dst.as_mut_ptr().cast(), len, p);
        let (dst, src) = (&mut dst[done..], &src[done..]);
        let (dc, dr) = dst.as_chunks_mut::<4>();
        let (sc, sr) = src.as_chunks::<4>();
        for (d, s) in dc.iter_mut().zip(sc) {
            for k in 0..4 {
                d[k].write(Gf2_128(L::store(p.mul_v(L::load(s[k].0)))));
            }
        }
        for (d, s) in dr.iter_mut().zip(sr) {
            d.write(Gf2_128(L::store(p.mul_v(L::load(s.0)))));
        }
        assert_eq!(dr.len(), sr.len());
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn add_scaled_4_one<L: Lane128>(
    d: Gf2_128,
    s0: Gf2_128,
    s1: Gf2_128,
    s2: Gf2_128,
    s3: Gf2_128,
    p0: Mul128<L>,
    p1: Mul128<L>,
    p2: Mul128<L>,
    p3: Mul128<L>,
) -> Gf2_128 {
    unsafe {
        let (l0, m0) = p0.mul_lm(L::load(s0.0));
        let (l1, m1) = p1.mul_lm(L::load(s1.0));
        let (l2, m2) = p2.mul_lm(L::load(s2.0));
        let (l3, m3) = p3.mul_lm(L::load(s3.0));
        let l = L::xor3(L::load(d.0), L::xor(l0, l1), L::xor(l2, l3));
        let m = L::xor(L::xor(m0, m1), L::xor(m2, m3));
        Gf2_128(L::store(reduce_lm::<L>(l, m)))
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn add_scaled_4_slice<L: Lane128>(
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
    let len = dst.len();
    assert!(s0.len() == len && s1.len() == len && s2.len() == len && s3.len() == len);
    unsafe {
        let (p0, p1, p2, p3) =
            (Mul128::<L>::new(w0.0), Mul128::<L>::new(w1.0), Mul128::<L>::new(w2.0), Mul128::<L>::new(w3.0));
        let sources = [s0.as_ptr().cast(), s1.as_ptr().cast(), s2.as_ptr().cast(), s3.as_ptr().cast()];
        let done = wide_add_scaled_4::<L>(dst.as_mut_ptr().cast(), sources, len, [p0, p1, p2, p3]);
        let (dst, s0, s1, s2, s3) = (&mut dst[done..], &s0[done..], &s1[done..], &s2[done..], &s3[done..]);
        let (dc, dr) = dst.as_chunks_mut::<2>();
        let (c0, r0) = s0.as_chunks::<2>();
        let (c1, r1) = s1.as_chunks::<2>();
        let (c2, r2) = s2.as_chunks::<2>();
        let (c3, r3) = s3.as_chunks::<2>();
        for i in 0..dc.len() {
            for k in 0..2 {
                dc[i][k] =
                    add_scaled_4_one::<L>(dc[i][k], c0[i][k], c1[i][k], c2[i][k], c3[i][k], p0, p1, p2, p3);
            }
        }
        for i in 0..dr.len() {
            dr[i] = add_scaled_4_one::<L>(dr[i], r0[i], r1[i], r2[i], r3[i], p0, p1, p2, p3);
        }
        assert_eq!(dr.len(), r3.len());
    }
}

#[inline(always)]
pub(crate) unsafe fn add_powers_slice<L: Lane128>(
    target: &mut [Gf2_128],
    x: Gf2_128,
    scale: Gf2_128,
) -> Gf2_128 {
    let len = target.len();
    if len == 0 {
        return scale;
    }
    if len == 1 {
        target[0] += scale;
        return scale * x;
    }
    unsafe {
        let px = Mul128::<L>::new(x.0);
        let (done, power) = wide_add_powers::<L>(target.as_mut_ptr().cast(), len, x.0, scale.0);
        let (target, scale, len) = (&mut target[done..], Gf2_128(power), len - done);
        if len < 16 {
            let mut cur = L::load(scale.0);
            for entry in target {
                *entry = Gf2_128(L::store(L::xor(L::load(entry.0), cur)));
                cur = px.mul_v(cur);
            }
            assert!(len < 16);
            return Gf2_128(L::store(cur));
        }
        let mut s = [L::load(scale.0); 8];
        for k in 1..8 {
            s[k] = px.mul_v(s[k - 1]);
        }
        let x2 = square_128::<L>(x.0);
        let x4 = square_128::<L>(x2);
        let px8 = Mul128::<L>::new(square_128::<L>(x4));
        let (chunks, rem) = target.as_chunks_mut::<8>();
        for chunk in chunks {
            for k in 0..8 {
                chunk[k] = Gf2_128(L::store(L::xor(L::load(chunk[k].0), s[k])));
                s[k] = px8.mul_v(s[k]);
            }
        }
        let mut cur = s[0];
        for entry in &mut *rem {
            *entry = Gf2_128(L::store(L::xor(L::load(entry.0), cur)));
            cur = px.mul_v(cur);
        }
        assert!(rem.len() < 8);
        Gf2_128(L::store(cur))
    }
}

#[inline(always)]
pub(crate) unsafe fn xor_slice<L: Lane128>(dst: &mut [Gf2_128], src: &[Gf2_128]) {
    let len = dst.len();
    assert_eq!(len, src.len());
    unsafe {
        let done = wide_xor::<L>(dst.as_mut_ptr().cast(), src.as_ptr().cast(), len);
        let (dst, src) = (&mut dst[done..], &src[done..]);
        let (dc, dr) = dst.as_chunks_mut::<8>();
        let (sc, sr) = src.as_chunks::<8>();
        for (d, s) in dc.iter_mut().zip(sc) {
            for k in 0..8 {
                let v = L::xor(L::load(d[k].0), L::load(s[k].0));
                d[k] = Gf2_128(L::store(v));
            }
        }
        for (d, s) in dr.iter_mut().zip(sr) {
            let v = L::xor(L::load(d.0), L::load(s.0));
            *d = Gf2_128(L::store(v));
        }
        assert_eq!(dr.len(), sr.len());
    }
}

#[inline(always)]
pub(crate) unsafe fn eval_horner_base<L: Lane128, H: KernelHooks<L>>(
    coefficients: &[Gf2_128],
    x: u128,
) -> Gf2_128 {
    let len = coefficients.len();
    if len <= 1 {
        return coefficients.first().copied().unwrap_or(Gf2_128::ZERO);
    }
    unsafe {
        if len >= 768 {
            return H::eval_horner_blocked_128(coefficients, x);
        }
        if len >= 8 {
            return eval_horner_8way::<L>(coefficients, x);
        }
        let px = Mul128::<L>::new(x);
        let acc = coefficients.iter().rev().fold(L::zero(), |acc, c| px.mul_xor_v(L::load(c.0), acc));
        assert!(len < 8);
        Gf2_128(L::store(acc))
    }
}

#[inline(always)]
pub(crate) unsafe fn butterfly_slice<L: Lane128>(low: &mut [Gf2_128], high: &mut [Gf2_128], twiddle: u128) {
    let len = low.len();
    assert_eq!(len, high.len());
    unsafe {
        if twiddle == 0 {
            xor_slice::<L>(high, low);
            return;
        }
        let p = Mul128::<L>::new(twiddle);
        let done = wide_butterfly::<L, false>(low.as_mut_ptr().cast(), high.as_mut_ptr().cast(), len, p);
        assert!(done <= len);
        let (low, high) = (&mut low[done..], &mut high[done..]);
        let (lc, lr) = low.as_chunks_mut::<4>();
        let (hc, hr) = high.as_chunks_mut::<4>();
        for (lo, hi) in lc.iter_mut().zip(hc) {
            for k in 0..4 {
                let (nr, nq) = butterfly_step_v(L::load(lo[k].0), L::load(hi[k].0), p);
                lo[k] = Gf2_128(L::store(nr));
                hi[k] = Gf2_128(L::store(nq));
            }
        }
        for (lo, hi) in lr.iter_mut().zip(&mut *hr) {
            let (nr, nq) = butterfly_step_v(L::load(lo.0), L::load(hi.0), p);
            *lo = Gf2_128(L::store(nr));
            *hi = Gf2_128(L::store(nq));
        }
        assert_eq!(lr.len(), hr.len());
    }
}

#[inline(always)]
unsafe fn butterfly_radix4_nonzero<L: Lane128>(
    v0: &mut [Gf2_128],
    v1: &mut [Gf2_128],
    v2: &mut [Gf2_128],
    v3: &mut [Gf2_128],
    pw: Mul128<L>,
    pw0: Mul128<L>,
    pw1: Mul128<L>,
) {
    let len = v0.len();
    assert!(v1.len() == len && v2.len() == len && v3.len() == len);
    unsafe {
        let rows =
            [v0.as_mut_ptr().cast(), v1.as_mut_ptr().cast(), v2.as_mut_ptr().cast(), v3.as_mut_ptr().cast()];
        let done = wide_radix4::<L, false>(rows, len, [pw, pw0, pw1]);
        assert!(done <= len);
        let (v0, v1, v2, v3) = (&mut v0[done..], &mut v1[done..], &mut v2[done..], &mut v3[done..]);
        let (c0, r0) = v0.as_chunks_mut::<2>();
        let (c1, r1) = v1.as_chunks_mut::<2>();
        let (c2, r2) = v2.as_chunks_mut::<2>();
        let (c3, r3) = v3.as_chunks_mut::<2>();
        for i in 0..c0.len() {
            for k in 0..2 {
                let (a0, a2) = butterfly_step_v(L::load(c0[i][k].0), L::load(c2[i][k].0), pw);
                let (a1, a3) = butterfly_step_v(L::load(c1[i][k].0), L::load(c3[i][k].0), pw);
                let (b0, b1) = butterfly_step_v(a0, a1, pw0);
                let (b2, b3) = butterfly_step_v(a2, a3, pw1);
                c0[i][k] = Gf2_128(L::store(b0));
                c1[i][k] = Gf2_128(L::store(b1));
                c2[i][k] = Gf2_128(L::store(b2));
                c3[i][k] = Gf2_128(L::store(b3));
            }
        }
        for i in 0..r0.len() {
            let (a0, a2) = butterfly_step_v(L::load(r0[i].0), L::load(r2[i].0), pw);
            let (a1, a3) = butterfly_step_v(L::load(r1[i].0), L::load(r3[i].0), pw);
            let (b0, b1) = butterfly_step_v(a0, a1, pw0);
            let (b2, b3) = butterfly_step_v(a2, a3, pw1);
            r0[i] = Gf2_128(L::store(b0));
            r1[i] = Gf2_128(L::store(b1));
            r2[i] = Gf2_128(L::store(b2));
            r3[i] = Gf2_128(L::store(b3));
        }
        assert_eq!(r0.len(), r3.len());
    }
}

#[inline(always)]
unsafe fn butterfly_radix4_zero_prefix<L: Lane128>(
    v0: &mut [Gf2_128],
    v1: &mut [Gf2_128],
    v2: &mut [Gf2_128],
    v3: &mut [Gf2_128],
    pw1: Mul128<L>,
) {
    let len = v0.len();
    assert!(v1.len() == len && v2.len() == len && v3.len() == len);
    unsafe {
        let rows =
            [v0.as_mut_ptr().cast(), v1.as_mut_ptr().cast(), v2.as_mut_ptr().cast(), v3.as_mut_ptr().cast()];
        let done = wide_radix4::<L, true>(rows, len, [pw1, pw1, pw1]);
        assert!(done <= len);
        let (v0, v1, v2, v3) = (&mut v0[done..], &mut v1[done..], &mut v2[done..], &mut v3[done..]);
        let (c0, r0) = v0.as_chunks_mut::<4>();
        let (c1, r1) = v1.as_chunks_mut::<4>();
        let (c2, r2) = v2.as_chunks_mut::<4>();
        let (c3, r3) = v3.as_chunks_mut::<4>();
        for i in 0..c0.len() {
            for k in 0..4 {
                let a0 = L::load(c0[i][k].0);
                let a1 = L::load(c1[i][k].0);
                let a2 = L::xor(L::load(c2[i][k].0), a0);
                let a3 = L::xor(L::load(c3[i][k].0), a1);
                let (b2, b3) = butterfly_step_v(a2, a3, pw1);
                c1[i][k] = Gf2_128(L::store(L::xor(a1, a0)));
                c2[i][k] = Gf2_128(L::store(b2));
                c3[i][k] = Gf2_128(L::store(b3));
            }
        }
        for i in 0..r0.len() {
            let a0 = L::load(r0[i].0);
            let a1 = L::load(r1[i].0);
            let a2 = L::xor(L::load(r2[i].0), a0);
            let a3 = L::xor(L::load(r3[i].0), a1);
            let (b2, b3) = butterfly_step_v(a2, a3, pw1);
            r1[i] = Gf2_128(L::store(L::xor(a1, a0)));
            r2[i] = Gf2_128(L::store(b2));
            r3[i] = Gf2_128(L::store(b3));
        }
        assert_eq!(r0.len(), r3.len());
    }
}

#[inline(always)]
pub(crate) unsafe fn butterfly_radix4<L: Lane128>(
    v0: &mut [Gf2_128],
    v1: &mut [Gf2_128],
    v2: &mut [Gf2_128],
    v3: &mut [Gf2_128],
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
unsafe fn apply_radix8_block<L: Lane128, const TRANSPOSE: bool>(
    block: &mut [Gf2_128; 8],
    m4: Mul128<L>,
    m2: [Mul128<L>; 2],
    m1: [Mul128<L>; 4],
) {
    unsafe {
        let mut v = load_tile_8::<L>(block);
        if TRANSPOSE {
            transpose_radix8_8lanes_twiddles(&mut v, m4, m2, m1);
        } else {
            radix8_8lanes_twiddles(&mut v, m4, m2, m1);
        }
        store_tile_8::<L>(block, v);
    }
}

#[inline(always)]
pub(crate) unsafe fn radix8_steps<L: Lane128, const TRANSPOSE: bool>(
    values: &mut [Gf2_128],
    base4: u128,
    base2: u128,
    base1: u128,
    steps: &[[(u128, u128); 16]; 3],
) {
    unsafe {
        if L::radix8_steps_wide::<TRANSPOSE>(values, base4, base2, base1, steps) {
            return;
        }
        let p2 = Mul128::<L>::from_pair(steps[0][0].0, steps[0][0].1);
        let p4 = Mul128::<L>::from_pair(steps[1][0].0, steps[1][0].1);
        let mut m4 = Mul128::<L>::new(base4);
        let m2_0 = Mul128::<L>::new(base2);
        let mut m2 = [m2_0, m2_0.xor(p2)];
        let m1_0 = Mul128::<L>::new(base1);
        let m1_1 = m1_0.xor(p2);
        let mut m1 = [m1_0, m1_1, m1_0.xor(p4), m1_1.xor(p4)];
        let (blocks, remainder) = values.as_chunks_mut::<8>();
        let n = blocks.len();
        assert!(remainder.is_empty());
        assert!((1..=65536).contains(&n));
        for (i, block) in blocks.iter_mut().enumerate() {
            apply_radix8_block::<L, TRANSPOSE>(block, m4, m2, m1);
            let next = i + 1;
            if next < n {
                let tz = (next.trailing_zeros() as usize) & 15;
                let d4 = Mul128::<L>::from_pair(steps[0][tz].0, steps[0][tz].1);
                let d2 = Mul128::<L>::from_pair(steps[1][tz].0, steps[1][tz].1);
                let d1 = Mul128::<L>::from_pair(steps[2][tz].0, steps[2][tz].1);
                m4 = m4.xor(d4);
                m2 = [m2[0].xor(d2), m2[1].xor(d2)];
                m1 = [m1[0].xor(d1), m1[1].xor(d1), m1[2].xor(d1), m1[3].xor(d1)];
            }
        }
    }
}

#[inline(always)]
pub(crate) unsafe fn radix8_stride8<L: Lane128, const TRANSPOSE: bool>(
    values: &mut [Gf2_128],
    base4: u128,
    base2: u128,
    base1: u128,
    steps: &[[(u128, u128); 16]; 3],
) {
    unsafe {
        let p2 = Mul128::<L>::from_pair(steps[0][0].0, steps[0][0].1);
        let p4 = Mul128::<L>::from_pair(steps[1][0].0, steps[1][0].1);
        let mut m4 = Mul128::<L>::new(base4);
        let m2_0 = Mul128::<L>::new(base2);
        let mut m2 = [m2_0, m2_0.xor(p2)];
        let m1_0 = Mul128::<L>::new(base1);
        let m1_1 = m1_0.xor(p2);
        let mut m1 = [m1_0, m1_1, m1_0.xor(p4), m1_1.xor(p4)];
        let (chunks, remainder) = values.as_chunks_mut::<64>();
        let n = chunks.len();
        assert!(remainder.is_empty());
        assert!((1..=65536).contains(&n));
        for (i, chunk) in chunks.iter_mut().enumerate() {
            let rows = strided_rows_mut(chunk.as_mut_ptr().cast(), 8, 8);
            let done =
                wide_radix8_twiddles::<L, TRANSPOSE>(rows.map(<*mut u128>::cast_const), rows, 8, m4, m2, m1);
            for off in done..8 {
                let mut v: [L::V; 8] = std::array::from_fn(|k| L::load(chunk[k * 8 + off].0));
                if TRANSPOSE {
                    transpose_radix8_8lanes_twiddles(&mut v, m4, m2, m1);
                } else {
                    radix8_8lanes_twiddles(&mut v, m4, m2, m1);
                }
                for k in 0..8 {
                    chunk[k * 8 + off] = Gf2_128(L::store(v[k]));
                }
            }
            let next = i + 1;
            if next < n {
                let tz = (next.trailing_zeros() as usize) & 15;
                let d4 = Mul128::<L>::from_pair(steps[0][tz].0, steps[0][tz].1);
                let d2 = Mul128::<L>::from_pair(steps[1][tz].0, steps[1][tz].1);
                let d1 = Mul128::<L>::from_pair(steps[2][tz].0, steps[2][tz].1);
                m4 = m4.xor(d4);
                m2 = [m2[0].xor(d2), m2[1].xor(d2)];
                m1 = [m1[0].xor(d1), m1[1].xor(d1), m1[2].xor(d1), m1[3].xor(d1)];
            }
        }
    }
}

#[inline(always)]
pub(crate) unsafe fn butterfly_radix8_octants<L: Lane128>(
    octants: [&mut [Gf2_128]; 8],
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
        if w4 == 0 && w2[0] == 0 && w1[0] == 0 {
            let m2_1 = m2_0.xor(p2);
            let m1_1 = m1_0.xor(p2);
            let m1_2 = m1_0.xor(p4);
            let m1_3 = m1_1.xor(p4);
            let done = wide_radix8_zero_prefix::<L>(
                rows.map(<*mut u128>::cast_const),
                rows,
                e,
                m2_1,
                m1_1,
                m1_2,
                m1_3,
            );
            for i in done..e {
                let mut v: [L::V; 8] = std::array::from_fn(|k| L::load(octants[k][i].0));
                radix8_8lanes_zero_prefix(&mut v, m2_1, m1_1, m1_2, m1_3);
                for k in 1..8 {
                    octants[k][i] = Gf2_128(L::store(v[k]));
                }
            }
        } else {
            let m2 = [m2_0, m2_0.xor(p2)];
            let m1_1 = m1_0.xor(p2);
            let m1 = [m1_0, m1_1, m1_0.xor(p4), m1_1.xor(p4)];
            let done =
                wide_radix8_twiddles::<L, false>(rows.map(<*mut u128>::cast_const), rows, e, m4, m2, m1);
            for i in done..e {
                let mut v: [L::V; 8] = std::array::from_fn(|k| L::load(octants[k][i].0));
                radix8_8lanes_compact(&mut v, m4, m2_0, m1_0, p2, p4);
                for k in 0..8 {
                    octants[k][i] = Gf2_128(L::store(v[k]));
                }
            }
        }
    }
    assert_eq!(octants[7].len(), e);
}

#[inline(always)]
pub(crate) unsafe fn butterfly_radix8_outer<L: Lane128>(
    values: &mut [Gf2_128],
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
) {
    let octants = dst.len();
    assert!((1..=8).contains(&octants));
    let tiles = len / 8;
    unsafe {
        let mut tile_buf = [[L::zero(); 8]; 8];
        for tile in 0..tiles {
            let base = tile * 8;
            for k in 0..8 {
                let lo = &novel_low[k][base..base + 8];
                let hi = &novel_high[k][base..base + 8];
                for t in 0..8 {
                    tile_buf[t][k] = pw_eff.mul_xor_v(L::load(lo[t].0), L::load(hi[t].0));
                }
            }
            if octants == 8 {
                H::radix8_rows_compact(&mut tile_buf, m4, m2_0, m1_0, p2, p4);
            } else {
                H::radix8_rows_partial(&mut tile_buf, m4, m2_0, m1_0, p2, p4, octants);
            }
            for (k, out_oct) in dst.iter_mut().enumerate() {
                let out = &mut out_oct[base..base + 8];
                for t in 0..8 {
                    out[t].write(Gf2_128(L::store(tile_buf[t][k])));
                }
            }
        }
        let rem_start = tiles * 8;
        for i in rem_start..len {
            let mut v: [L::V; 8] = std::array::from_fn(|k| {
                pw_eff.mul_xor_v(L::load(novel_low[k][i].0), L::load(novel_high[k][i].0))
            });
            if octants == 8 {
                radix8_8lanes_compact(&mut v, m4, m2_0, m1_0, p2, p4);
            } else {
                radix8_8lanes_partial(&mut v, m4, m2_0, m1_0, p2, p4, octants);
            }
            for (k, out_oct) in dst.iter_mut().enumerate() {
                out_oct[i].write(Gf2_128(L::store(v[k])));
            }
        }
        assert!(rem_start <= len);
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn copy_radix8_ragged_body<L: Lane128>(
    novel_low: [&[Gf2_128]; 8],
    novel_high: [&[Gf2_128]; 8],
    dst: &mut [&mut [MaybeUninit<Gf2_128>]],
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
            let mut v = [L::zero(); 8];
            for k in 0..8 {
                let lo = L::load(novel_low[k][i].0);
                v[k] = if i < novel_high[k].len() {
                    pw_eff.mul_xor_v(lo, L::load(novel_high[k][i].0))
                } else {
                    lo
                };
            }
            radix8_8lanes_partial(&mut v, m4, m2_0, m1_0, p2, p4, octants);
            for (k, out_oct) in dst.iter_mut().enumerate() {
                out_oct[i].write(Gf2_128(L::store(v[k])));
            }
        }
    }
}

#[inline(always)]
pub(crate) unsafe fn copy_radix8_pure_8_body<L: Lane128>(
    novel_low: [&[Gf2_128]; 8],
    dst: &mut [&mut [MaybeUninit<Gf2_128>]],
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
        let sp: [*const Gf2_128; 8] = std::array::from_fn(|k| novel_low[k].as_ptr().add(start));
        let dp: [*mut Gf2_128; 8] = std::array::from_fn(|k| dst[k].as_mut_ptr().add(start).cast());
        let (src_rows, dst_rows) = (sp.map(<*const Gf2_128>::cast), dp.map(<*mut Gf2_128>::cast));
        let done = wide_radix8_twiddles::<L, false>(src_rows, dst_rows, len, m4, m2, m1);
        for i in done..len {
            let mut v: [L::V; 8] = std::array::from_fn(|k| L::load((*sp[k].add(i)).0));
            radix8_8lanes_twiddles(&mut v, m4, m2, m1);
            for (k, &val) in v.iter().enumerate() {
                std::ptr::write(dp[k].add(i), Gf2_128(L::store(val)));
            }
        }
    }
}

#[inline(always)]
pub(crate) unsafe fn copy_radix8_pure_partial_body<L: Lane128>(
    novel_low: [&[Gf2_128]; 8],
    dst: &mut [&mut [MaybeUninit<Gf2_128>]],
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
            let mut v: [L::V; 8] = std::array::from_fn(|k| L::load(novel_low[k][i].0));
            radix8_8lanes_partial(&mut v, m4, m2_0, m1_0, p2, p4, octants);
            for (k, out_oct) in dst.iter_mut().enumerate() {
                out_oct[i].write(Gf2_128(L::store(v[k])));
            }
        }
    }
}

#[inline(always)]
unsafe fn copy_radix8_rows<L: Lane128, const ZERO_PREFIX: bool>(
    src_rows: [*const u128; 8],
    dst_rows: [*mut u128; 8],
    len: usize,
    tw: &[(u128, u128); 5],
) {
    assert!(len >= 1);
    unsafe {
        let [m4, m2_0, m1_0, p2, p4] = load_tw5::<L>(tw);
        let m2_1 = m2_0.xor(p2);
        let m1_1 = m1_0.xor(p2);
        let m1_2 = m1_0.xor(p4);
        let m1_3 = m1_1.xor(p4);
        let m2 = [m2_0, m2_1];
        let m1 = [m1_0, m1_1, m1_2, m1_3];
        let done = if ZERO_PREFIX {
            wide_radix8_zero_prefix::<L>(src_rows, dst_rows, len, m2_1, m1_1, m1_2, m1_3)
        } else {
            wide_radix8_twiddles::<L, false>(src_rows, dst_rows, len, m4, m2, m1)
        };
        assert!(done <= len);
        for i in done..len {
            let mut v: [L::V; 8] = std::array::from_fn(|k| L::load(*src_rows[k].add(i)));
            if ZERO_PREFIX {
                radix8_8lanes_zero_prefix(&mut v, m2_1, m1_1, m1_2, m1_3);
            } else {
                radix8_8lanes_twiddles(&mut v, m4, m2, m1);
            }
            for (k, &val) in v.iter().enumerate() {
                std::ptr::write(dst_rows[k].add(i), L::store(val));
            }
        }
    }
}

#[inline(always)]
pub(crate) unsafe fn copy_radix8_strided_8_body<L: Lane128, const ZERO_PREFIX: bool>(
    src: &[Gf2_128],
    src_stride: usize,
    dst: &mut [MaybeUninit<Gf2_128>],
    dst_stride: usize,
    len: usize,
    tw: &[(u128, u128); 5],
) {
    assert!(len == 0 || 7 * src_stride + len <= src.len());
    assert!(len == 0 || 7 * dst_stride + len <= dst.len());
    if len == 0 {
        return;
    }
    unsafe {
        let src_rows = strided_rows(src.as_ptr().cast(), src_stride, len);
        let dst_rows = strided_rows_mut(dst.as_mut_ptr().cast(), dst_stride, len);
        copy_radix8_rows::<L, ZERO_PREFIX>(src_rows, dst_rows, len, tw);
    }
}

#[inline(always)]
pub(crate) unsafe fn copy_radix8_from_strided_body<L: Lane128, const ZERO_PREFIX: bool>(
    src: &[Gf2_128],
    src_stride: usize,
    dst: [&mut [MaybeUninit<Gf2_128>]; 8],
    tw: &[(u128, u128); 5],
) {
    let len = dst[0].len();
    assert!(dst.iter().all(|s| s.len() == len));
    assert!(len == 0 || 7 * src_stride + len <= src.len());
    if len == 0 {
        return;
    }
    unsafe {
        let src_rows = strided_rows(src.as_ptr().cast(), src_stride, len);
        let dst_rows: [*mut u128; 8] = std::array::from_fn(|k| dst[k].as_mut_ptr().cast());
        copy_radix8_rows::<L, ZERO_PREFIX>(src_rows, dst_rows, len, tw);
    }
}

#[inline(always)]
pub(crate) unsafe fn copy_radix8_to_strided_body<L: Lane128, const ZERO_PREFIX: bool>(
    src: [&[Gf2_128]; 8],
    dst: &mut [MaybeUninit<Gf2_128>],
    dst_stride: usize,
    tw: &[(u128, u128); 5],
) {
    let len = src[0].len();
    assert!(src.iter().all(|s| s.len() == len));
    assert!(len == 0 || 7 * dst_stride + len <= dst.len());
    if len == 0 {
        return;
    }
    unsafe {
        let src_rows: [*const u128; 8] = std::array::from_fn(|k| src[k].as_ptr().cast());
        let dst_rows = strided_rows_mut(dst.as_mut_ptr().cast(), dst_stride, len);
        copy_radix8_rows::<L, ZERO_PREFIX>(src_rows, dst_rows, len, tw);
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn copy_half_radix8_octants_uninit<L: Lane128, H: KernelHooks<L>>(
    novel_low: [&[Gf2_128]; 8],
    novel_high: [&[Gf2_128]; 8],
    dst: &mut [&mut [MaybeUninit<Gf2_128>]],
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
            H::copy_radix8_full_128(novel_low, novel_high, dst, min_hi, pw_eff, m4, m2_0, m1_0, p2, p4);
        }
        if min_hi < max_hi {
            H::copy_radix8_ragged_128(novel_low, novel_high, dst, min_hi, max_hi, pw_eff, &tw);
        }
        if max_hi < e {
            if octants == 8 {
                H::copy_radix8_pure_8_128(novel_low, dst, max_hi, e, &tw);
            } else {
                H::copy_radix8_pure_partial_128(novel_low, dst, max_hi, e, &tw);
            }
        }
    }
}

#[inline(always)]
unsafe fn copy_half_radix8_short_high<L: Lane128, H: KernelHooks<L>>(
    novel_low: &[Gf2_128],
    novel_high: &[Gf2_128],
    dst: &mut [MaybeUninit<Gf2_128>],
    w_eff: u128,
    w4: u128,
    w2: [u128; 2],
    w1: [u128; 4],
) {
    let e = novel_low.len() / 8;
    let max_hi = novel_high.len();
    assert!(e >= 1 && novel_low.len() == 8 * e && dst.len() == 8 * e && max_hi < e);
    let p2_w = w2[0] ^ w2[1];
    let p4_w = w1[0] ^ w1[2];
    assert!(w1[1] == (w1[0] ^ p2_w) && w1[3] == (w1[1] ^ p4_w));
    unsafe {
        let tw = [
            Mul128::<L>::new(w4),
            Mul128::<L>::new(w2[0]),
            Mul128::<L>::new(w1[0]),
            Mul128::<L>::new(p2_w),
            Mul128::<L>::new(p4_w),
        ];
        if max_hi > 0 {
            let low_oct = split_octants_ref(novel_low);
            let high_oct = split_high_octants(novel_high, e);
            let mut dst_vec: [&mut [MaybeUninit<Gf2_128>]; 8] = Default::default();
            let mut rest = &mut *dst;
            for slot in &mut dst_vec {
                let (head, tail) = rest.split_at_mut(e);
                *slot = head;
                rest = tail;
            }
            H::copy_radix8_ragged_128(
                low_oct,
                high_oct,
                &mut dst_vec,
                0,
                max_hi,
                Mul128::<L>::new(w_eff),
                &tw,
            );
        }
        let tw_pairs = [tw[0].to_pair(), tw[1].to_pair(), tw[2].to_pair(), tw[3].to_pair(), tw[4].to_pair()];
        let (low_rest, dst_rest) = (&novel_low[max_hi..], &mut dst[max_hi..]);
        if w4 == 0 && w2[0] == 0 && w1[0] == 0 {
            H::copy_radix8_strided_8_128::<true>(low_rest, e, dst_rest, e, e - max_hi, &tw_pairs);
        } else {
            H::copy_radix8_strided_8_128::<false>(low_rest, e, dst_rest, e, e - max_hi, &tw_pairs);
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn copy_half_radix8_partial_uninit<L: Lane128, H: KernelHooks<L>>(
    novel_low: &[Gf2_128],
    novel_high: &[Gf2_128],
    dst: &mut [MaybeUninit<Gf2_128>],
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
            copy_half_radix8_short_high::<L, H>(novel_low, novel_high, dst, w_eff, w4, w2, w1);
            return;
        }
        let low_oct = split_octants_ref(novel_low);
        let high_oct = split_high_octants(novel_high, e);
        let mut dst_vec: [&mut [MaybeUninit<Gf2_128>]; 8] = Default::default();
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
    d0: &mut [MaybeUninit<Gf2_128>],
    d1: &mut [MaybeUninit<Gf2_128>],
    d2: &mut [MaybeUninit<Gf2_128>],
    d3: &mut [MaybeUninit<Gf2_128>],
    i: usize,
    a: [L::V; 4],
    p: [Mul128<L>; 3],
) {
    unsafe {
        let (t0, t2) = butterfly_step_v(a[0], a[2], p[0]);
        let (t1, t3) = butterfly_step_v(a[1], a[3], p[0]);
        let (b0, b1) = butterfly_step_v(t0, t1, p[1]);
        let (b2, b3) = butterfly_step_v(t2, t3, p[2]);
        d0[i].write(Gf2_128(L::store(b0)));
        d1[i].write(Gf2_128(L::store(b1)));
        d2[i].write(Gf2_128(L::store(b2)));
        d3[i].write(Gf2_128(L::store(b3)));
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn copy_half_radix4_uninit<L: Lane128>(
    novel_low: &[Gf2_128],
    novel_high: &[Gf2_128],
    dst: &mut [MaybeUninit<Gf2_128>],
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
                let a = [
                    pw_eff.mul_xor_v(L::load(novel_low[i].0), L::load(novel_high[i].0)),
                    L::load(novel_low[q + i].0),
                    L::load(novel_low[2 * q + i].0),
                    L::load(novel_low[3 * q + i].0),
                ];
                write_radix4(d0, d1, d2, d3, i, a, p);
            }
            for i in qcount..q {
                let a = [
                    L::load(novel_low[i].0),
                    L::load(novel_low[q + i].0),
                    L::load(novel_low[2 * q + i].0),
                    L::load(novel_low[3 * q + i].0),
                ];
                write_radix4(d0, d1, d2, d3, i, a, p);
            }
            return;
        }
        for i in 0..q {
            let load_at = |idx: usize| -> L::V {
                let lo = L::load(novel_low[idx].0);
                if idx < qcount { pw_eff.mul_xor_v(lo, L::load(novel_high[idx].0)) } else { lo }
            };
            let a = [load_at(i), load_at(q + i), load_at(2 * q + i), load_at(3 * q + i)];
            write_radix4(d0, d1, d2, d3, i, a, p);
        }
    }
}

#[inline(always)]
pub(crate) unsafe fn copy_half_uninit<L: Lane128>(
    novel_low: &[Gf2_128],
    novel_high: &[Gf2_128],
    dst: &mut [MaybeUninit<Gf2_128>],
    w_eff: u128,
) {
    let half = dst.len();
    assert!(novel_low.len() == half && novel_high.len() <= half);
    let qcount = novel_high.len();
    unsafe {
        let p = Mul128::<L>::new(w_eff);
        let (dc, dr) = dst[..qcount].as_chunks_mut::<4>();
        let (lc, lr) = novel_low[..qcount].as_chunks::<4>();
        let (hc, hr) = novel_high.as_chunks::<4>();
        for ((d, l), h) in dc.iter_mut().zip(lc).zip(hc) {
            for k in 0..4 {
                d[k].write(Gf2_128(L::store(p.mul_xor_v(L::load(l[k].0), L::load(h[k].0)))));
            }
        }
        for ((d, l), h) in dr.iter_mut().zip(lr).zip(hr) {
            d.write(Gf2_128(L::store(p.mul_xor_v(L::load(l.0), L::load(h.0)))));
        }
        if qcount < half {
            std::ptr::copy_nonoverlapping(
                novel_low.as_ptr().add(qcount),
                dst.as_mut_ptr().add(qcount).cast::<Gf2_128>(),
                half - qcount,
            );
        }
    }
    assert_eq!(dst.len(), half);
}

#[inline(always)]
pub(crate) unsafe fn transpose_butterfly_slice<L: Lane128>(
    low: &mut [Gf2_128],
    high: &mut [Gf2_128],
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
        let done = wide_butterfly::<L, true>(low.as_mut_ptr().cast(), high.as_mut_ptr().cast(), len, p);
        assert!(done <= len);
        let (low, high) = (&mut low[done..], &mut high[done..]);
        let (lc, lr) = low.as_chunks_mut::<4>();
        let (hc, hr) = high.as_chunks_mut::<4>();
        for (lo, hi) in lc.iter_mut().zip(hc) {
            for k in 0..4 {
                let (nu, nv) = transpose_butterfly_step_v(L::load(lo[k].0), L::load(hi[k].0), p);
                lo[k] = Gf2_128(L::store(nu));
                hi[k] = Gf2_128(L::store(nv));
            }
        }
        for (lo, hi) in lr.iter_mut().zip(&mut *hr) {
            let (nu, nv) = transpose_butterfly_step_v(L::load(lo.0), L::load(hi.0), p);
            *lo = Gf2_128(L::store(nu));
            *hi = Gf2_128(L::store(nv));
        }
        assert_eq!(lr.len(), hr.len());
    }
}

#[inline(always)]
pub(crate) unsafe fn transpose_from_low<L: Lane128>(low: &[Gf2_128], high: &mut [Gf2_128], twiddle: u128) {
    let len = low.len();
    assert_eq!(len, high.len());
    if twiddle == 0 {
        high.fill(Gf2_128::ZERO);
        return;
    }
    unsafe {
        let p = Mul128::<L>::new(twiddle);
        let done = wide_scale::<L>(low.as_ptr().cast(), high.as_mut_ptr().cast(), len, p);
        assert!(done <= len);
        let (low, high) = (&low[done..], &mut high[done..]);
        let (lc, lr) = low.as_chunks::<4>();
        let (hc, hr) = high.as_chunks_mut::<4>();
        for (lo, hi) in lc.iter().zip(hc) {
            for k in 0..4 {
                hi[k] = Gf2_128(L::store(p.mul_v(L::load(lo[k].0))));
            }
        }
        for (lo, hi) in lr.iter().zip(&mut *hr) {
            *hi = Gf2_128(L::store(p.mul_v(L::load(lo.0))));
        }
        assert_eq!(lr.len(), hr.len());
    }
}

#[inline(always)]
pub(crate) unsafe fn transpose_from_high<L: Lane128>(
    low: &mut [Gf2_128],
    high: &mut [Gf2_128],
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
        let done = wide_copy_scale::<L>(low.as_mut_ptr().cast(), high.as_mut_ptr().cast(), len, p);
        assert!(done <= len);
        let (low, high) = (&mut low[done..], &mut high[done..]);
        let (lc, lr) = low.as_chunks_mut::<4>();
        let (hc, hr) = high.as_chunks_mut::<4>();
        for (lo, hi) in lc.iter_mut().zip(hc) {
            for k in 0..4 {
                let v = L::load(hi[k].0);
                lo[k] = Gf2_128(L::store(v));
                hi[k] = Gf2_128(L::store(p.mul_v(v)));
            }
        }
        for (lo, hi) in lr.iter_mut().zip(&mut *hr) {
            let v = L::load(hi.0);
            *lo = Gf2_128(L::store(v));
            *hi = Gf2_128(L::store(p.mul_v(v)));
        }
        assert_eq!(lr.len(), hr.len());
    }
}

#[inline(always)]
pub(crate) unsafe fn transpose_radix8_outer<L: Lane128>(
    values: &mut [Gf2_128],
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
        let done = wide_radix8_twiddles::<L, true>(rows.map(<*mut u128>::cast_const), rows, e, m4, m2, m1);
        assert!(done <= e);
        for i in done..e {
            let mut v: [L::V; 8] = std::array::from_fn(|k| L::load(octants[k][i].0));
            transpose_radix8_8lanes_compact(&mut v, m4, m2_0, m1_0, p2, p4);
            for k in 0..8 {
                octants[k][i] = Gf2_128(L::store(v[k]));
            }
        }
        assert_eq!(e * 8, len);
    }
}
