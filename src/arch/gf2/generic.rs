use super::lane128::twiddle_from_mul_pair;
use crate::field::BinaryField;
use std::mem::MaybeUninit;

#[inline(always)]
fn butterfly_step<F: BinaryField>(r: F, q: F, w: u128) -> (F, F) {
    let nr = if w == 0 { r } else { r + q.mul_base(w) };
    (nr, q + nr)
}

#[inline(always)]
fn transpose_butterfly_step<F: BinaryField>(u: F, v: F, w: u128) -> (F, F) {
    let nu = u + v;
    let nv = if w == 0 { v } else { v + nu.mul_base(w) };
    (nu, nv)
}

#[inline(always)]
fn radix8_8lanes<F: BinaryField>(v: &mut [F; 8], w4: u128, w2: [u128; 2], w1: [u128; 4]) {
    for j in 0..4 {
        (v[j], v[j + 4]) = butterfly_step(v[j], v[j + 4], w4);
    }
    for j in 0..2 {
        (v[j], v[j + 2]) = butterfly_step(v[j], v[j + 2], w2[0]);
        (v[j + 4], v[j + 6]) = butterfly_step(v[j + 4], v[j + 6], w2[1]);
    }
    for j in 0..4 {
        (v[2 * j], v[2 * j + 1]) = butterfly_step(v[2 * j], v[2 * j + 1], w1[j]);
    }
}

#[inline(always)]
fn transpose_radix8_8lanes<F: BinaryField>(v: &mut [F; 8], w4: u128, w2: [u128; 2], w1: [u128; 4]) {
    for j in 0..4 {
        (v[2 * j], v[2 * j + 1]) = transpose_butterfly_step(v[2 * j], v[2 * j + 1], w1[j]);
    }
    for j in 0..2 {
        (v[j], v[j + 2]) = transpose_butterfly_step(v[j], v[j + 2], w2[0]);
        (v[j + 4], v[j + 6]) = transpose_butterfly_step(v[j + 4], v[j + 6], w2[1]);
    }
    for j in 0..4 {
        (v[j], v[j + 4]) = transpose_butterfly_step(v[j], v[j + 4], w4);
    }
}

#[inline(always)]
fn twiddles_from_pairs(tw: &[(u128, u128); 5]) -> (u128, [u128; 2], [u128; 4]) {
    let w4 = twiddle_from_mul_pair(tw[0]);
    let w2_0 = twiddle_from_mul_pair(tw[1]);
    let w1_0 = twiddle_from_mul_pair(tw[2]);
    let p2 = twiddle_from_mul_pair(tw[3]);
    let p4 = twiddle_from_mul_pair(tw[4]);
    (w4, [w2_0, w2_0 ^ p2], [w1_0, w1_0 ^ p2, w1_0 ^ p4, w1_0 ^ p2 ^ p4])
}

pub(crate) fn eval_horner_base<F: BinaryField>(coefficients: &[F], x: u128) -> F {
    coefficients.iter().rev().fold(F::ZERO, |value, &c| value.mul_base(x) + c)
}

pub(crate) fn eval_horner_base_batch<F: BinaryField>(coefficients: &[F], points: &[u128], out: &mut [F]) {
    assert_eq!(points.len(), out.len());
    for (&x, dst) in points.iter().zip(out.iter_mut()) {
        *dst = eval_horner_base(coefficients, x);
    }
    assert_eq!(points.len(), out.len());
}

pub(crate) fn butterfly_slice<F: BinaryField>(low: &mut [F], high: &mut [F], twiddle: u128) {
    assert_eq!(low.len(), high.len());
    if twiddle == 0 {
        for (r, q) in low.iter_mut().zip(high) {
            *q += *r;
        }
    } else {
        for (r, q) in low.iter_mut().zip(high) {
            *r += q.mul_base(twiddle);
            *q += *r;
        }
    }
}

pub(crate) fn butterfly_radix4<F: BinaryField>(
    v0: &mut [F],
    v1: &mut [F],
    v2: &mut [F],
    v3: &mut [F],
    w: u128,
    w0: u128,
    w1: u128,
) {
    let len = v0.len();
    assert!(v1.len() == len && v2.len() == len && v3.len() == len);
    for i in 0..len {
        let (a0, a2) = butterfly_step(v0[i], v2[i], w);
        let (a1, a3) = butterfly_step(v1[i], v3[i], w);
        let (b0, b1) = butterfly_step(a0, a1, w0);
        let (b2, b3) = butterfly_step(a2, a3, w1);
        (v0[i], v1[i], v2[i], v3[i]) = (b0, b1, b2, b3);
    }
    assert_eq!(v3.len(), len);
}

pub(crate) fn radix8_steps<F: BinaryField, const TRANSPOSE: bool>(
    values: &mut [F],
    base4: u128,
    base2: u128,
    base1: u128,
    steps: &[[(u128, u128); 16]; 3],
) {
    let p2 = twiddle_from_mul_pair(steps[0][0]);
    let p4 = twiddle_from_mul_pair(steps[1][0]);
    let mut w4 = base4;
    let mut w2_0 = base2;
    let mut w1_0 = base1;
    let (blocks, remainder) = values.as_chunks_mut::<8>();
    let n = blocks.len();
    assert!(remainder.is_empty());
    assert!((1..=65536).contains(&n));
    for (i, block) in blocks.iter_mut().enumerate() {
        let w2 = [w2_0, w2_0 ^ p2];
        let w1 = [w1_0, w1_0 ^ p2, w1_0 ^ p4, w1_0 ^ p2 ^ p4];
        if TRANSPOSE {
            transpose_radix8_8lanes(block, w4, w2, w1);
        } else {
            radix8_8lanes(block, w4, w2, w1);
        }
        let next = i + 1;
        if next < n {
            let tz = (next.trailing_zeros() as usize) & 15;
            w4 ^= twiddle_from_mul_pair(steps[0][tz]);
            w2_0 ^= twiddle_from_mul_pair(steps[1][tz]);
            w1_0 ^= twiddle_from_mul_pair(steps[2][tz]);
        }
    }
}

pub(crate) fn radix8_stride8<F: BinaryField, const TRANSPOSE: bool>(
    values: &mut [F],
    base4: u128,
    base2: u128,
    base1: u128,
    steps: &[[(u128, u128); 16]; 3],
) {
    let p2 = twiddle_from_mul_pair(steps[0][0]);
    let p4 = twiddle_from_mul_pair(steps[1][0]);
    let mut w4 = base4;
    let mut w2_0 = base2;
    let mut w1_0 = base1;
    let (chunks, remainder) = values.as_chunks_mut::<64>();
    let n = chunks.len();
    assert!(remainder.is_empty());
    assert!((1..=65536).contains(&n));
    for (i, chunk) in chunks.iter_mut().enumerate() {
        let w2 = [w2_0, w2_0 ^ p2];
        let w1 = [w1_0, w1_0 ^ p2, w1_0 ^ p4, w1_0 ^ p2 ^ p4];
        for off in 0..8 {
            let mut v: [F; 8] = std::array::from_fn(|k| chunk[k * 8 + off]);
            if TRANSPOSE {
                transpose_radix8_8lanes(&mut v, w4, w2, w1);
            } else {
                radix8_8lanes(&mut v, w4, w2, w1);
            }
            for k in 0..8 {
                chunk[k * 8 + off] = v[k];
            }
        }
        let next = i + 1;
        if next < n {
            let tz = (next.trailing_zeros() as usize) & 15;
            w4 ^= twiddle_from_mul_pair(steps[0][tz]);
            w2_0 ^= twiddle_from_mul_pair(steps[1][tz]);
            w1_0 ^= twiddle_from_mul_pair(steps[2][tz]);
        }
    }
}

pub(crate) fn butterfly_radix8_octants<F: BinaryField>(
    octants: [&mut [F]; 8],
    w4: u128,
    w2: [u128; 2],
    w1: [u128; 4],
) {
    let e = octants[0].len();
    assert!(octants.iter().all(|s| s.len() == e));
    for i in 0..e {
        let mut v: [F; 8] = std::array::from_fn(|k| octants[k][i]);
        radix8_8lanes(&mut v, w4, w2, w1);
        for k in 0..8 {
            octants[k][i] = v[k];
        }
    }
    assert_eq!(octants[7].len(), e);
}

pub(crate) fn butterfly_radix8_outer<F: BinaryField>(
    values: &mut [F],
    w4: u128,
    w2_0: u128,
    w2_1: u128,
    w1: [u128; 4],
) {
    let len = values.len();
    assert!(len >= 8 && len.is_multiple_of(8));
    let e = len / 8;
    let (lo, hi) = values.split_at_mut(4 * e);
    let (v01, v23) = lo.split_at_mut(2 * e);
    let (v45, v67) = hi.split_at_mut(2 * e);
    let (v0, v1) = v01.split_at_mut(e);
    let (v2, v3) = v23.split_at_mut(e);
    let (v4, v5) = v45.split_at_mut(e);
    let (v6, v7) = v67.split_at_mut(e);
    butterfly_radix8_octants([v0, v1, v2, v3, v4, v5, v6, v7], w4, [w2_0, w2_1], w1);
    assert_eq!(values.len(), len);
}

pub(crate) fn copy_radix8_strided_uninit<F: BinaryField>(
    src: &[F],
    src_stride: usize,
    dst: &mut [MaybeUninit<F>],
    dst_stride: usize,
    len: usize,
    tw: &[(u128, u128); 5],
) {
    assert!(len == 0 || 7 * src_stride + len <= src.len());
    assert!(len == 0 || 7 * dst_stride + len <= dst.len());
    let (w4, w2, w1) = twiddles_from_pairs(tw);
    for i in 0..len {
        let mut v: [F; 8] = std::array::from_fn(|k| src[k * src_stride + i]);
        radix8_8lanes(&mut v, w4, w2, w1);
        for (k, &val) in v.iter().enumerate() {
            dst[k * dst_stride + i].write(val);
        }
    }
}

pub(crate) fn copy_radix8_from_strided_uninit<F: BinaryField>(
    src: &[F],
    src_stride: usize,
    dst: [&mut [MaybeUninit<F>]; 8],
    tw: &[(u128, u128); 5],
) {
    let len = dst[0].len();
    assert!(dst.iter().all(|s| s.len() == len));
    assert!(len == 0 || 7 * src_stride + len <= src.len());
    let (w4, w2, w1) = twiddles_from_pairs(tw);
    for i in 0..len {
        let mut v: [F; 8] = std::array::from_fn(|k| src[k * src_stride + i]);
        radix8_8lanes(&mut v, w4, w2, w1);
        for (k, &val) in v.iter().enumerate() {
            dst[k][i].write(val);
        }
    }
}

pub(crate) fn copy_radix8_to_strided_uninit<F: BinaryField>(
    src: [&[F]; 8],
    dst: &mut [MaybeUninit<F>],
    dst_stride: usize,
    tw: &[(u128, u128); 5],
) {
    let len = src[0].len();
    assert!(src.iter().all(|s| s.len() == len));
    assert!(len == 0 || 7 * dst_stride + len <= dst.len());
    let (w4, w2, w1) = twiddles_from_pairs(tw);
    for i in 0..len {
        let mut v: [F; 8] = std::array::from_fn(|k| src[k][i]);
        radix8_8lanes(&mut v, w4, w2, w1);
        for (k, &val) in v.iter().enumerate() {
            dst[k * dst_stride + i].write(val);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn copy_half_radix8_octants_uninit<F: BinaryField>(
    novel_low: [&[F]; 8],
    novel_high: [&[F]; 8],
    dst: &mut [&mut [MaybeUninit<F>]],
    w_eff: u128,
    w4: u128,
    w2: [u128; 2],
    w1: [u128; 4],
) {
    let octants = dst.len();
    let e = novel_low[0].len();
    assert!((1..=8).contains(&octants));
    assert!(novel_low.iter().all(|s| s.len() == e) && dst.iter().all(|s| s.len() == e));
    for i in 0..e {
        let mut v: [F; 8] = std::array::from_fn(|k| {
            let lo = novel_low[k][i];
            if i < novel_high[k].len() { lo + novel_high[k][i].mul_base(w_eff) } else { lo }
        });
        radix8_8lanes(&mut v, w4, w2, w1);
        for (k, out_oct) in dst.iter_mut().enumerate() {
            out_oct[i].write(v[k]);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn copy_half_radix8_partial_uninit<F: BinaryField>(
    novel_low: &[F],
    novel_high: &[F],
    dst: &mut [MaybeUninit<F>],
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
    let low_oct: [&[F]; 8] = std::array::from_fn(|k| &novel_low[k * e..(k + 1) * e]);
    let high_oct: [&[F]; 8] = std::array::from_fn(|k| {
        let start = k * e;
        if start < novel_high.len() { &novel_high[start..novel_high.len().min(start + e)] } else { &[] }
    });
    let mut dst_vec: [&mut [MaybeUninit<F>]; 8] = Default::default();
    let mut rest = dst;
    for slot in dst_vec.iter_mut().take(octants) {
        let (head, tail) = rest.split_at_mut(e);
        *slot = head;
        rest = tail;
    }
    copy_half_radix8_octants_uninit(low_oct, high_oct, &mut dst_vec[..octants], w_eff, w4, w2, w1);
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn copy_half_radix4_uninit<F: BinaryField>(
    novel_low: &[F],
    novel_high: &[F],
    dst: &mut [MaybeUninit<F>],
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
    let (d01, d23) = dst.split_at_mut(2 * q);
    let (d0, d1) = d01.split_at_mut(q);
    let (d2, d3) = d23.split_at_mut(q);
    for i in 0..q {
        let load = |idx: usize| -> F {
            if idx < qcount { novel_low[idx] + novel_high[idx].mul_base(w_eff) } else { novel_low[idx] }
        };
        let (a0, a2) = butterfly_step(load(i), load(2 * q + i), w);
        let (a1, a3) = butterfly_step(load(q + i), load(3 * q + i), w);
        let (b0, b1) = butterfly_step(a0, a1, w0);
        let (b2, b3) = butterfly_step(a2, a3, w1);
        d0[i].write(b0);
        d1[i].write(b1);
        d2[i].write(b2);
        d3[i].write(b3);
    }
}

pub(crate) fn copy_half_uninit<F: BinaryField>(
    novel_low: &[F],
    novel_high: &[F],
    dst: &mut [MaybeUninit<F>],
    w_eff: u128,
) {
    let half = dst.len();
    assert!(novel_low.len() == half && novel_high.len() <= half);
    let qcount = novel_high.len();
    for i in 0..qcount {
        dst[i].write(novel_low[i] + novel_high[i].mul_base(w_eff));
    }
    for i in qcount..half {
        dst[i].write(novel_low[i]);
    }
}

pub(crate) fn transpose_butterfly_slice<F: BinaryField>(low: &mut [F], high: &mut [F], twiddle: u128) {
    assert_eq!(low.len(), high.len());
    if twiddle == 0 {
        for (u, v) in low.iter_mut().zip(high) {
            *u += *v;
        }
    } else {
        for (u, v) in low.iter_mut().zip(high) {
            *u += *v;
            *v += u.mul_base(twiddle);
        }
    }
}

pub(crate) fn transpose_from_low<F: BinaryField>(low: &[F], high: &mut [F], twiddle: u128) {
    assert_eq!(low.len(), high.len());
    if twiddle == 0 {
        high.fill(F::ZERO);
        return;
    }
    for (h, &l) in high.iter_mut().zip(low) {
        *h = l.mul_base(twiddle);
    }
}

pub(crate) fn transpose_from_high<F: BinaryField>(low: &mut [F], high: &mut [F], twiddle: u128) {
    assert_eq!(low.len(), high.len());
    if twiddle == 0 {
        low.copy_from_slice(high);
        return;
    }
    let w1 = twiddle ^ 1;
    for (l, h) in low.iter_mut().zip(high) {
        let v = *h;
        *l = v;
        *h = v.mul_base(w1);
    }
}

pub(crate) fn transpose_radix8_outer<F: BinaryField>(
    values: &mut [F],
    w4: u128,
    w2: [u128; 2],
    w1: [u128; 4],
) {
    let len = values.len();
    assert!(len >= 8 && len.is_multiple_of(8));
    let half = len / 2;
    let q = len / 4;
    let e = len / 8;
    let (lo, hi) = values.split_at_mut(half);
    let (v01, v23) = lo.split_at_mut(q);
    let (v45, v67) = hi.split_at_mut(q);
    let (v0, v1) = v01.split_at_mut(e);
    let (v2, v3) = v23.split_at_mut(e);
    let (v4, v5) = v45.split_at_mut(e);
    let (v6, v7) = v67.split_at_mut(e);
    transpose_butterfly_slice(v0, v1, w1[0]);
    transpose_butterfly_slice(v2, v3, w1[1]);
    transpose_butterfly_slice(v4, v5, w1[2]);
    transpose_butterfly_slice(v6, v7, w1[3]);
    transpose_butterfly_slice(v01, v23, w2[0]);
    transpose_butterfly_slice(v45, v67, w2[1]);
    transpose_butterfly_slice(lo, hi, w4);
    assert_eq!(lo.len(), half);
}
