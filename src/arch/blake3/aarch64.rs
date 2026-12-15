use super::portable::{
    self, BLOCK_LEN, CHUNK_END, CHUNK_LEN, CHUNK_START, CV_STACK_LEN_MAX, IV, KEYED_HASH, MSG_SCHEDULE,
    OUT_LEN, PARENT, ROOT,
};
use crate::hash::Digest;
use std::arch::aarch64::*;

type V = uint32x4_t;

const ROT8_MASK: [u8; 16] = [1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8, 13, 14, 15, 12];
const CHUNK_BLOCKS: usize = CHUNK_LEN / BLOCK_LEN;

#[inline]
#[target_feature(enable = "neon")]
unsafe fn rotr16(x: V) -> V {
    vreinterpretq_u32_u16(vrev32q_u16(vreinterpretq_u16_u32(x)))
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn rotr12(x: V) -> V {
    vsliq_n_u32::<20>(vshrq_n_u32::<12>(x), x)
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn rotr8(x: V, mask: uint8x16_t) -> V {
    vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(x), mask))
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn rotr7(x: V) -> V {
    vsliq_n_u32::<25>(vshrq_n_u32::<7>(x), x)
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn load_u32x4(ptr: *const u8) -> V {
    unsafe { vreinterpretq_u32_u8(vld1q_u8(ptr)) }
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn store_u32x4(ptr: *mut u8, v: V) {
    unsafe { vst1q_u8(ptr, vreinterpretq_u8_u32(v)) }
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn transpose_4x4(a: V, b: V, c: V, d: V) -> [V; 4] {
    let ab_lo = vreinterpretq_u64_u32(vzip1q_u32(a, b));
    let ab_hi = vreinterpretq_u64_u32(vzip2q_u32(a, b));
    let cd_lo = vreinterpretq_u64_u32(vzip1q_u32(c, d));
    let cd_hi = vreinterpretq_u64_u32(vzip2q_u32(c, d));
    [
        vreinterpretq_u32_u64(vzip1q_u64(ab_lo, cd_lo)),
        vreinterpretq_u32_u64(vzip2q_u64(ab_lo, cd_lo)),
        vreinterpretq_u32_u64(vzip1q_u64(ab_hi, cd_hi)),
        vreinterpretq_u32_u64(vzip2q_u64(ab_hi, cd_hi)),
    ]
}

#[inline]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn g4(s: &mut [V; 16], a: usize, b: usize, c: usize, d: usize, mx: V, my: V, rot8: uint8x16_t) {
    unsafe {
        s[a] = vaddq_u32(vaddq_u32(s[a], mx), s[b]);
        s[d] = rotr16(veorq_u32(s[d], s[a]));
        s[c] = vaddq_u32(s[c], s[d]);
        s[b] = rotr12(veorq_u32(s[b], s[c]));
        s[a] = vaddq_u32(vaddq_u32(s[a], my), s[b]);
        s[d] = rotr8(veorq_u32(s[d], s[a]), rot8);
        s[c] = vaddq_u32(s[c], s[d]);
        s[b] = rotr7(veorq_u32(s[b], s[c]));
    }
}

#[inline]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn g4_8b<const WX: usize, const WY: usize>(
    s: &mut [V; 16],
    a: usize,
    b: usize,
    c: usize,
    d: usize,
    m0: V,
    m1: V,
    rot8: uint8x16_t,
) {
    unsafe {
        s[a] = if WX == 0 {
            vaddq_u32(vaddq_u32(s[a], m0), s[b])
        } else if WX == 1 {
            vaddq_u32(vaddq_u32(s[a], m1), s[b])
        } else {
            vaddq_u32(s[a], s[b])
        };
        s[d] = rotr16(veorq_u32(s[d], s[a]));
        s[c] = vaddq_u32(s[c], s[d]);
        s[b] = rotr12(veorq_u32(s[b], s[c]));
        s[a] = if WY == 0 {
            vaddq_u32(vaddq_u32(s[a], m0), s[b])
        } else if WY == 1 {
            vaddq_u32(vaddq_u32(s[a], m1), s[b])
        } else {
            vaddq_u32(s[a], s[b])
        };
        s[d] = rotr8(veorq_u32(s[d], s[a]), rot8);
        s[c] = vaddq_u32(s[c], s[d]);
        s[b] = rotr7(veorq_u32(s[b], s[c]));
    }
}

#[inline]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn g8(
    s0: &mut [V; 16],
    s1: &mut [V; 16],
    a: usize,
    b: usize,
    c: usize,
    d: usize,
    x0: V,
    y0: V,
    x1: V,
    y1: V,
    rot8: uint8x16_t,
) {
    unsafe {
        s0[a] = vaddq_u32(vaddq_u32(s0[a], x0), s0[b]);
        s1[a] = vaddq_u32(vaddq_u32(s1[a], x1), s1[b]);
        s0[d] = rotr16(veorq_u32(s0[d], s0[a]));
        s1[d] = rotr16(veorq_u32(s1[d], s1[a]));
        s0[c] = vaddq_u32(s0[c], s0[d]);
        s1[c] = vaddq_u32(s1[c], s1[d]);
        s0[b] = rotr12(veorq_u32(s0[b], s0[c]));
        s1[b] = rotr12(veorq_u32(s1[b], s1[c]));
        s0[a] = vaddq_u32(vaddq_u32(s0[a], y0), s0[b]);
        s1[a] = vaddq_u32(vaddq_u32(s1[a], y1), s1[b]);
        s0[d] = rotr8(veorq_u32(s0[d], s0[a]), rot8);
        s1[d] = rotr8(veorq_u32(s1[d], s1[a]), rot8);
        s0[c] = vaddq_u32(s0[c], s0[d]);
        s1[c] = vaddq_u32(s1[c], s1[d]);
        s0[b] = rotr7(veorq_u32(s0[b], s0[c]));
        s1[b] = rotr7(veorq_u32(s1[b], s1[c]));
    }
}

#[inline]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn g8_8b<const WX: usize, const WY: usize>(
    s0: &mut [V; 16],
    s1: &mut [V; 16],
    a: usize,
    b: usize,
    c: usize,
    d: usize,
    m00: V,
    m01: V,
    m10: V,
    m11: V,
    rot8: uint8x16_t,
) {
    unsafe {
        if WX == 0 {
            s0[a] = vaddq_u32(vaddq_u32(s0[a], m00), s0[b]);
            s1[a] = vaddq_u32(vaddq_u32(s1[a], m10), s1[b]);
        } else if WX == 1 {
            s0[a] = vaddq_u32(vaddq_u32(s0[a], m01), s0[b]);
            s1[a] = vaddq_u32(vaddq_u32(s1[a], m11), s1[b]);
        } else {
            s0[a] = vaddq_u32(s0[a], s0[b]);
            s1[a] = vaddq_u32(s1[a], s1[b]);
        }
        s0[d] = rotr16(veorq_u32(s0[d], s0[a]));
        s1[d] = rotr16(veorq_u32(s1[d], s1[a]));
        s0[c] = vaddq_u32(s0[c], s0[d]);
        s1[c] = vaddq_u32(s1[c], s1[d]);
        s0[b] = rotr12(veorq_u32(s0[b], s0[c]));
        s1[b] = rotr12(veorq_u32(s1[b], s1[c]));
        if WY == 0 {
            s0[a] = vaddq_u32(vaddq_u32(s0[a], m00), s0[b]);
            s1[a] = vaddq_u32(vaddq_u32(s1[a], m10), s1[b]);
        } else if WY == 1 {
            s0[a] = vaddq_u32(vaddq_u32(s0[a], m01), s0[b]);
            s1[a] = vaddq_u32(vaddq_u32(s1[a], m11), s1[b]);
        } else {
            s0[a] = vaddq_u32(s0[a], s0[b]);
            s1[a] = vaddq_u32(s1[a], s1[b]);
        }
        s0[d] = rotr8(veorq_u32(s0[d], s0[a]), rot8);
        s1[d] = rotr8(veorq_u32(s1[d], s1[a]), rot8);
        s0[c] = vaddq_u32(s0[c], s0[d]);
        s1[c] = vaddq_u32(s1[c], s1[d]);
        s0[b] = rotr7(veorq_u32(s0[b], s0[c]));
        s1[b] = rotr7(veorq_u32(s1[b], s1[c]));
    }
}

macro_rules! round4_8b {
    ($r:expr, $s:expr, $m0:expr, $m1:expr, $rot8:expr) => {
        g4_8b::<{ MSG_SCHEDULE[$r][0] }, { MSG_SCHEDULE[$r][1] }>($s, 0, 4, 8, 12, $m0, $m1, $rot8);
        g4_8b::<{ MSG_SCHEDULE[$r][2] }, { MSG_SCHEDULE[$r][3] }>($s, 1, 5, 9, 13, $m0, $m1, $rot8);
        g4_8b::<{ MSG_SCHEDULE[$r][4] }, { MSG_SCHEDULE[$r][5] }>($s, 2, 6, 10, 14, $m0, $m1, $rot8);
        g4_8b::<{ MSG_SCHEDULE[$r][6] }, { MSG_SCHEDULE[$r][7] }>($s, 3, 7, 11, 15, $m0, $m1, $rot8);
        g4_8b::<{ MSG_SCHEDULE[$r][8] }, { MSG_SCHEDULE[$r][9] }>($s, 0, 5, 10, 15, $m0, $m1, $rot8);
        g4_8b::<{ MSG_SCHEDULE[$r][10] }, { MSG_SCHEDULE[$r][11] }>($s, 1, 6, 11, 12, $m0, $m1, $rot8);
        g4_8b::<{ MSG_SCHEDULE[$r][12] }, { MSG_SCHEDULE[$r][13] }>($s, 2, 7, 8, 13, $m0, $m1, $rot8);
        g4_8b::<{ MSG_SCHEDULE[$r][14] }, { MSG_SCHEDULE[$r][15] }>($s, 3, 4, 9, 14, $m0, $m1, $rot8);
    };
}

macro_rules! round8_full {
    ($r:expr, $s0:expr, $s1:expr, $m0:expr, $m1:expr, $rot8:expr) => {
        g8(
            $s0,
            $s1,
            0,
            4,
            8,
            12,
            $m0[MSG_SCHEDULE[$r][0]],
            $m0[MSG_SCHEDULE[$r][1]],
            $m1[MSG_SCHEDULE[$r][0]],
            $m1[MSG_SCHEDULE[$r][1]],
            $rot8,
        );
        g8(
            $s0,
            $s1,
            1,
            5,
            9,
            13,
            $m0[MSG_SCHEDULE[$r][2]],
            $m0[MSG_SCHEDULE[$r][3]],
            $m1[MSG_SCHEDULE[$r][2]],
            $m1[MSG_SCHEDULE[$r][3]],
            $rot8,
        );
        g8(
            $s0,
            $s1,
            2,
            6,
            10,
            14,
            $m0[MSG_SCHEDULE[$r][4]],
            $m0[MSG_SCHEDULE[$r][5]],
            $m1[MSG_SCHEDULE[$r][4]],
            $m1[MSG_SCHEDULE[$r][5]],
            $rot8,
        );
        g8(
            $s0,
            $s1,
            3,
            7,
            11,
            15,
            $m0[MSG_SCHEDULE[$r][6]],
            $m0[MSG_SCHEDULE[$r][7]],
            $m1[MSG_SCHEDULE[$r][6]],
            $m1[MSG_SCHEDULE[$r][7]],
            $rot8,
        );
        g8(
            $s0,
            $s1,
            0,
            5,
            10,
            15,
            $m0[MSG_SCHEDULE[$r][8]],
            $m0[MSG_SCHEDULE[$r][9]],
            $m1[MSG_SCHEDULE[$r][8]],
            $m1[MSG_SCHEDULE[$r][9]],
            $rot8,
        );
        g8(
            $s0,
            $s1,
            1,
            6,
            11,
            12,
            $m0[MSG_SCHEDULE[$r][10]],
            $m0[MSG_SCHEDULE[$r][11]],
            $m1[MSG_SCHEDULE[$r][10]],
            $m1[MSG_SCHEDULE[$r][11]],
            $rot8,
        );
        g8(
            $s0,
            $s1,
            2,
            7,
            8,
            13,
            $m0[MSG_SCHEDULE[$r][12]],
            $m0[MSG_SCHEDULE[$r][13]],
            $m1[MSG_SCHEDULE[$r][12]],
            $m1[MSG_SCHEDULE[$r][13]],
            $rot8,
        );
        g8(
            $s0,
            $s1,
            3,
            4,
            9,
            14,
            $m0[MSG_SCHEDULE[$r][14]],
            $m0[MSG_SCHEDULE[$r][15]],
            $m1[MSG_SCHEDULE[$r][14]],
            $m1[MSG_SCHEDULE[$r][15]],
            $rot8,
        );
    };
}

macro_rules! round8_8b {
    ($r:expr, $s0:expr, $s1:expr, $m00:expr, $m01:expr, $m10:expr, $m11:expr, $rot8:expr) => {
        g8_8b::<{ MSG_SCHEDULE[$r][0] }, { MSG_SCHEDULE[$r][1] }>(
            $s0, $s1, 0, 4, 8, 12, $m00, $m01, $m10, $m11, $rot8,
        );
        g8_8b::<{ MSG_SCHEDULE[$r][2] }, { MSG_SCHEDULE[$r][3] }>(
            $s0, $s1, 1, 5, 9, 13, $m00, $m01, $m10, $m11, $rot8,
        );
        g8_8b::<{ MSG_SCHEDULE[$r][4] }, { MSG_SCHEDULE[$r][5] }>(
            $s0, $s1, 2, 6, 10, 14, $m00, $m01, $m10, $m11, $rot8,
        );
        g8_8b::<{ MSG_SCHEDULE[$r][6] }, { MSG_SCHEDULE[$r][7] }>(
            $s0, $s1, 3, 7, 11, 15, $m00, $m01, $m10, $m11, $rot8,
        );
        g8_8b::<{ MSG_SCHEDULE[$r][8] }, { MSG_SCHEDULE[$r][9] }>(
            $s0, $s1, 0, 5, 10, 15, $m00, $m01, $m10, $m11, $rot8,
        );
        g8_8b::<{ MSG_SCHEDULE[$r][10] }, { MSG_SCHEDULE[$r][11] }>(
            $s0, $s1, 1, 6, 11, 12, $m00, $m01, $m10, $m11, $rot8,
        );
        g8_8b::<{ MSG_SCHEDULE[$r][12] }, { MSG_SCHEDULE[$r][13] }>(
            $s0, $s1, 2, 7, 8, 13, $m00, $m01, $m10, $m11, $rot8,
        );
        g8_8b::<{ MSG_SCHEDULE[$r][14] }, { MSG_SCHEDULE[$r][15] }>(
            $s0, $s1, 3, 4, 9, 14, $m00, $m01, $m10, $m11, $rot8,
        );
    };
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn init_state(cv: &[V; 8], t_lo: V, t_hi: V, len: u32, flags: u32) -> [V; 16] {
    [
        cv[0],
        cv[1],
        cv[2],
        cv[3],
        cv[4],
        cv[5],
        cv[6],
        cv[7],
        vdupq_n_u32(IV[0]),
        vdupq_n_u32(IV[1]),
        vdupq_n_u32(IV[2]),
        vdupq_n_u32(IV[3]),
        t_lo,
        t_hi,
        vdupq_n_u32(len),
        vdupq_n_u32(flags),
    ]
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn broadcast_key(key: &[u32; 8]) -> [V; 8] {
    [
        vdupq_n_u32(key[0]),
        vdupq_n_u32(key[1]),
        vdupq_n_u32(key[2]),
        vdupq_n_u32(key[3]),
        vdupq_n_u32(key[4]),
        vdupq_n_u32(key[5]),
        vdupq_n_u32(key[6]),
        vdupq_n_u32(key[7]),
    ]
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn counter_vecs(base: u64) -> (V, V) {
    let lo =
        [base as u32, base.wrapping_add(1) as u32, base.wrapping_add(2) as u32, base.wrapping_add(3) as u32];
    let hi = [
        (base >> 32) as u32,
        (base.wrapping_add(1) >> 32) as u32,
        (base.wrapping_add(2) >> 32) as u32,
        (base.wrapping_add(3) >> 32) as u32,
    ];
    unsafe { (vld1q_u32(lo.as_ptr()), vld1q_u32(hi.as_ptr())) }
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn compress_cv_4x(
    cv: &mut [V; 8],
    m: &[V; 16],
    t_lo: V,
    t_hi: V,
    len: u32,
    flags: u32,
    rot8: uint8x16_t,
) {
    assert!(len <= BLOCK_LEN as u32);
    const { assert!(MSG_SCHEDULE.len() == 7) };
    unsafe {
        let mut s = init_state(cv, t_lo, t_hi, len, flags);
        for sc in &MSG_SCHEDULE {
            g4(&mut s, 0, 4, 8, 12, m[sc[0]], m[sc[1]], rot8);
            g4(&mut s, 1, 5, 9, 13, m[sc[2]], m[sc[3]], rot8);
            g4(&mut s, 2, 6, 10, 14, m[sc[4]], m[sc[5]], rot8);
            g4(&mut s, 3, 7, 11, 15, m[sc[6]], m[sc[7]], rot8);
            g4(&mut s, 0, 5, 10, 15, m[sc[8]], m[sc[9]], rot8);
            g4(&mut s, 1, 6, 11, 12, m[sc[10]], m[sc[11]], rot8);
            g4(&mut s, 2, 7, 8, 13, m[sc[12]], m[sc[13]], rot8);
            g4(&mut s, 3, 4, 9, 14, m[sc[14]], m[sc[15]], rot8);
        }
        for i in 0..8 {
            cv[i] = veorq_u32(s[i], s[i + 8]);
        }
    }
}

#[inline]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn compress_cv_4x_8b(cv: &mut [V; 8], m0: V, m1: V, counter: u64, flags: u32, rot8: uint8x16_t) {
    const { assert!(MSG_SCHEDULE.len() == 7) };
    unsafe {
        let mut s =
            init_state(cv, vdupq_n_u32(counter as u32), vdupq_n_u32((counter >> 32) as u32), 8, flags);
        round4_8b!(0, &mut s, m0, m1, rot8);
        round4_8b!(1, &mut s, m0, m1, rot8);
        round4_8b!(2, &mut s, m0, m1, rot8);
        round4_8b!(3, &mut s, m0, m1, rot8);
        round4_8b!(4, &mut s, m0, m1, rot8);
        round4_8b!(5, &mut s, m0, m1, rot8);
        round4_8b!(6, &mut s, m0, m1, rot8);
        for i in 0..8 {
            cv[i] = veorq_u32(s[i], s[i + 8]);
        }
    }
}

#[inline]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn compress_cv_8x_vecs(
    cv0: &mut [V; 8],
    cv1: &mut [V; 8],
    m0: &[V; 16],
    m1: &[V; 16],
    lo0: V,
    hi0: V,
    lo1: V,
    hi1: V,
    len: u32,
    flags: u32,
    rot8: uint8x16_t,
) {
    assert!(len <= BLOCK_LEN as u32);
    const { assert!(MSG_SCHEDULE.len() == 7) };
    unsafe {
        let mut s0 = init_state(cv0, lo0, hi0, len, flags);
        let mut s1 = init_state(cv1, lo1, hi1, len, flags);
        round8_full!(0, &mut s0, &mut s1, m0, m1, rot8);
        round8_full!(1, &mut s0, &mut s1, m0, m1, rot8);
        round8_full!(2, &mut s0, &mut s1, m0, m1, rot8);
        round8_full!(3, &mut s0, &mut s1, m0, m1, rot8);
        round8_full!(4, &mut s0, &mut s1, m0, m1, rot8);
        round8_full!(5, &mut s0, &mut s1, m0, m1, rot8);
        round8_full!(6, &mut s0, &mut s1, m0, m1, rot8);
        for i in 0..8 {
            cv0[i] = veorq_u32(s0[i], s0[i + 8]);
            cv1[i] = veorq_u32(s1[i], s1[i + 8]);
        }
    }
}

#[inline]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn compress_cv_8x(
    cv0: &mut [V; 8],
    cv1: &mut [V; 8],
    m0: &[V; 16],
    m1: &[V; 16],
    counter: u64,
    len: u32,
    flags: u32,
    rot8: uint8x16_t,
) {
    unsafe {
        let t_lo = vdupq_n_u32(counter as u32);
        let t_hi = vdupq_n_u32((counter >> 32) as u32);
        compress_cv_8x_vecs(cv0, cv1, m0, m1, t_lo, t_hi, t_lo, t_hi, len, flags, rot8);
    }
}

#[inline]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn compress_cv_8x_8b(
    cv0: &mut [V; 8],
    cv1: &mut [V; 8],
    m00: V,
    m01: V,
    m10: V,
    m11: V,
    counter: u64,
    flags: u32,
    rot8: uint8x16_t,
) {
    const { assert!(MSG_SCHEDULE.len() == 7) };
    unsafe {
        let t_lo = vdupq_n_u32(counter as u32);
        let t_hi = vdupq_n_u32((counter >> 32) as u32);
        let mut s0 = init_state(cv0, t_lo, t_hi, 8, flags);
        let mut s1 = init_state(cv1, t_lo, t_hi, 8, flags);
        round8_8b!(0, &mut s0, &mut s1, m00, m01, m10, m11, rot8);
        round8_8b!(1, &mut s0, &mut s1, m00, m01, m10, m11, rot8);
        round8_8b!(2, &mut s0, &mut s1, m00, m01, m10, m11, rot8);
        round8_8b!(3, &mut s0, &mut s1, m00, m01, m10, m11, rot8);
        round8_8b!(4, &mut s0, &mut s1, m00, m01, m10, m11, rot8);
        round8_8b!(5, &mut s0, &mut s1, m00, m01, m10, m11, rot8);
        round8_8b!(6, &mut s0, &mut s1, m00, m01, m10, m11, rot8);
        for i in 0..8 {
            cv0[i] = veorq_u32(s0[i], s0[i + 8]);
            cv1[i] = veorq_u32(s1[i], s1[i + 8]);
        }
    }
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn load_4_blocks(p0: *const u8, p1: *const u8, p2: *const u8, p3: *const u8) -> [V; 16] {
    unsafe {
        let mut m = [vdupq_n_u32(0); 16];
        for group in 0..4 {
            let off = group * 16;
            let [w0, w1, w2, w3] = transpose_4x4(
                load_u32x4(p0.add(off)),
                load_u32x4(p1.add(off)),
                load_u32x4(p2.add(off)),
                load_u32x4(p3.add(off)),
            );
            m[group * 4] = w0;
            m[group * 4 + 1] = w1;
            m[group * 4 + 2] = w2;
            m[group * 4 + 3] = w3;
        }
        m
    }
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn load_4_tail_8(b0: &[u8], b1: &[u8], b2: &[u8], b3: &[u8]) -> (V, V) {
    assert!(b0.len() == 8 && b1.len() == 8 && b2.len() == 8 && b3.len() == 8);
    let w0 = [
        u32::from_le_bytes([b0[0], b0[1], b0[2], b0[3]]),
        u32::from_le_bytes([b1[0], b1[1], b1[2], b1[3]]),
        u32::from_le_bytes([b2[0], b2[1], b2[2], b2[3]]),
        u32::from_le_bytes([b3[0], b3[1], b3[2], b3[3]]),
    ];
    let w1 = [
        u32::from_le_bytes([b0[4], b0[5], b0[6], b0[7]]),
        u32::from_le_bytes([b1[4], b1[5], b1[6], b1[7]]),
        u32::from_le_bytes([b2[4], b2[5], b2[6], b2[7]]),
        u32::from_le_bytes([b3[4], b3[5], b3[6], b3[7]]),
    ];
    unsafe { (vld1q_u32(w0.as_ptr()), vld1q_u32(w1.as_ptr())) }
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn load_4_partial_blocks(b0: &[u8], b1: &[u8], b2: &[u8], b3: &[u8]) -> [V; 16] {
    let len = b0.len();
    assert!(len <= BLOCK_LEN && b1.len() == len && b2.len() == len && b3.len() == len);
    let mut p0 = [0u8; BLOCK_LEN];
    let mut p1 = [0u8; BLOCK_LEN];
    let mut p2 = [0u8; BLOCK_LEN];
    let mut p3 = [0u8; BLOCK_LEN];
    p0[..len].copy_from_slice(b0);
    p1[..len].copy_from_slice(b1);
    p2[..len].copy_from_slice(b2);
    p3[..len].copy_from_slice(b3);
    unsafe { load_4_blocks(p0.as_ptr(), p1.as_ptr(), p2.as_ptr(), p3.as_ptr()) }
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn store_4_digests(cv: &[V; 8], out: &mut [[u8; OUT_LEN]; 4]) {
    unsafe {
        let lo = transpose_4x4(cv[0], cv[1], cv[2], cv[3]);
        let hi = transpose_4x4(cv[4], cv[5], cv[6], cv[7]);
        for lane in 0..4 {
            store_u32x4(out[lane].as_mut_ptr(), lo[lane]);
            store_u32x4(out[lane].as_mut_ptr().add(16), hi[lane]);
        }
    }
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn store_16_words_4x(s: &[V; 16], base_cv: &[V; 8], out: &mut [u8]) {
    assert!(out.len() == 4 * BLOCK_LEN);
    unsafe {
        let mut w = [vdupq_n_u32(0); 16];
        for i in 0..8 {
            w[i] = veorq_u32(s[i], s[i + 8]);
            w[i + 8] = veorq_u32(s[i + 8], base_cv[i]);
        }
        for group in 0..4 {
            let q = transpose_4x4(w[group * 4], w[group * 4 + 1], w[group * 4 + 2], w[group * 4 + 3]);
            for (lane, &vec) in q.iter().enumerate() {
                store_u32x4(out.as_mut_ptr().add(lane * BLOCK_LEN + group * 16), vec);
            }
        }
    }
}

#[inline(never)]
#[target_feature(enable = "neon")]
pub unsafe fn root_blocks_8x(
    cv_words: &[u32; 8],
    block_words: &[u32; 16],
    start_counter: u64,
    block_len: u32,
    flags: u32,
    out: &mut [u8],
) {
    assert!(out.len() == 8 * BLOCK_LEN);
    assert!(block_len <= BLOCK_LEN as u32);
    unsafe {
        let rot8 = vld1q_u8(ROT8_MASK.as_ptr());
        let base_cv = broadcast_key(cv_words);
        let mut m = [vdupq_n_u32(0); 16];
        for (dst, &word) in m.iter_mut().zip(block_words) {
            *dst = vdupq_n_u32(word);
        }
        let (lo0, hi0) = counter_vecs(start_counter);
        let (lo1, hi1) = counter_vecs(start_counter.wrapping_add(4));
        let mut s0 = init_state(&base_cv, lo0, hi0, block_len, flags);
        let mut s1 = init_state(&base_cv, lo1, hi1, block_len, flags);
        round8_full!(0, &mut s0, &mut s1, &m, &m, rot8);
        round8_full!(1, &mut s0, &mut s1, &m, &m, rot8);
        round8_full!(2, &mut s0, &mut s1, &m, &m, rot8);
        round8_full!(3, &mut s0, &mut s1, &m, &m, rot8);
        round8_full!(4, &mut s0, &mut s1, &m, &m, rot8);
        round8_full!(5, &mut s0, &mut s1, &m, &m, rot8);
        round8_full!(6, &mut s0, &mut s1, &m, &m, rot8);
        store_16_words_4x(&s0, &base_cv, &mut out[..4 * BLOCK_LEN]);
        store_16_words_4x(&s1, &base_cv, &mut out[4 * BLOCK_LEN..]);
    }
}

#[inline(never)]
#[target_feature(enable = "neon")]
pub unsafe fn compress_8_chunks(
    key: &[u32; 8],
    chunks: &[u8],
    start_counter: u64,
    flags: u32,
    out: &mut [[u32; 8]; 8],
) {
    assert!(chunks.len() == 8 * CHUNK_LEN);
    const { assert!(CHUNK_BLOCKS == 16) };
    unsafe {
        let rot8 = vld1q_u8(ROT8_MASK.as_ptr());
        let mut cv0 = broadcast_key(key);
        let mut cv1 = cv0;
        let (lo0, hi0) = counter_vecs(start_counter);
        let (lo1, hi1) = counter_vecs(start_counter.wrapping_add(4));
        let ptr = chunks.as_ptr();
        for block in 0..CHUNK_BLOCKS {
            let off = block * BLOCK_LEN;
            let m0 = load_4_blocks(
                ptr.add(off),
                ptr.add(CHUNK_LEN + off),
                ptr.add(2 * CHUNK_LEN + off),
                ptr.add(3 * CHUNK_LEN + off),
            );
            let m1 = load_4_blocks(
                ptr.add(4 * CHUNK_LEN + off),
                ptr.add(5 * CHUNK_LEN + off),
                ptr.add(6 * CHUNK_LEN + off),
                ptr.add(7 * CHUNK_LEN + off),
            );
            let mut bflags = flags;
            if block == 0 {
                bflags |= CHUNK_START;
            }
            if block == CHUNK_BLOCKS - 1 {
                bflags |= CHUNK_END;
            }
            compress_cv_8x_vecs(
                &mut cv0,
                &mut cv1,
                &m0,
                &m1,
                lo0,
                hi0,
                lo1,
                hi1,
                BLOCK_LEN as u32,
                bflags,
                rot8,
            );
        }
        for (c, base) in [(cv0, 0), (cv1, 4)] {
            let lo = transpose_4x4(c[0], c[1], c[2], c[3]);
            let hi = transpose_4x4(c[4], c[5], c[6], c[7]);
            for lane in 0..4 {
                vst1q_u32(out[base + lane].as_mut_ptr(), lo[lane]);
                vst1q_u32(out[base + lane].as_mut_ptr().add(4), hi[lane]);
            }
        }
    }
}

#[inline(never)]
#[target_feature(enable = "neon")]
pub unsafe fn compress_4_chunks(
    key: &[u32; 8],
    chunks: &[u8],
    start_counter: u64,
    flags: u32,
    out: &mut [[u32; 8]; 4],
) {
    assert!(chunks.len() == 4 * CHUNK_LEN);
    const { assert!(CHUNK_BLOCKS == 16) };
    unsafe {
        let rot8 = vld1q_u8(ROT8_MASK.as_ptr());
        let mut cv = broadcast_key(key);
        let (t_lo, t_hi) = counter_vecs(start_counter);
        let ptr = chunks.as_ptr();
        for block in 0..CHUNK_BLOCKS {
            let off = block * BLOCK_LEN;
            let m = load_4_blocks(
                ptr.add(off),
                ptr.add(CHUNK_LEN + off),
                ptr.add(2 * CHUNK_LEN + off),
                ptr.add(3 * CHUNK_LEN + off),
            );
            let mut bflags = flags;
            if block == 0 {
                bflags |= CHUNK_START;
            }
            if block == CHUNK_BLOCKS - 1 {
                bflags |= CHUNK_END;
            }
            compress_cv_4x(&mut cv, &m, t_lo, t_hi, BLOCK_LEN as u32, bflags, rot8);
        }
        let lo = transpose_4x4(cv[0], cv[1], cv[2], cv[3]);
        let hi = transpose_4x4(cv[4], cv[5], cv[6], cv[7]);
        for lane in 0..4 {
            vst1q_u32(out[lane].as_mut_ptr(), lo[lane]);
            vst1q_u32(out[lane].as_mut_ptr().add(4), hi[lane]);
        }
    }
}

#[inline(never)]
#[target_feature(enable = "neon")]
unsafe fn keyed_hash_parent_8x(key: &[u32; 8], children: &[[u8; 32]; 16], out: &mut [[u8; OUT_LEN]; 8]) {
    const { assert!(BLOCK_LEN == 64 && OUT_LEN == 32) };
    unsafe {
        let rot8 = vld1q_u8(ROT8_MASK.as_ptr());
        let key_v = broadcast_key(key);
        let mut cv0 = key_v;
        let mut cv1 = key_v;
        let m0 = load_4_blocks(
            children[0].as_ptr(),
            children[2].as_ptr(),
            children[4].as_ptr(),
            children[6].as_ptr(),
        );
        let m1 = load_4_blocks(
            children[8].as_ptr(),
            children[10].as_ptr(),
            children[12].as_ptr(),
            children[14].as_ptr(),
        );
        compress_cv_8x(
            &mut cv0,
            &mut cv1,
            &m0,
            &m1,
            0,
            BLOCK_LEN as u32,
            KEYED_HASH | CHUNK_START | CHUNK_END | ROOT,
            rot8,
        );
        let chunks = out.as_chunks_mut::<4>().0;
        store_4_digests(&cv0, &mut chunks[0]);
        store_4_digests(&cv1, &mut chunks[1]);
    }
}

#[inline(never)]
#[target_feature(enable = "neon")]
unsafe fn keyed_hash_parent_4x(key: &[u32; 8], children: &[[u8; 32]; 8], out: &mut [[u8; OUT_LEN]; 4]) {
    const { assert!(BLOCK_LEN == 64 && OUT_LEN == 32) };
    unsafe {
        let rot8 = vld1q_u8(ROT8_MASK.as_ptr());
        let zero = vdupq_n_u32(0);
        let mut cv = broadcast_key(key);
        let m = load_4_blocks(
            children[0].as_ptr(),
            children[2].as_ptr(),
            children[4].as_ptr(),
            children[6].as_ptr(),
        );
        compress_cv_4x(
            &mut cv,
            &m,
            zero,
            zero,
            BLOCK_LEN as u32,
            KEYED_HASH | CHUNK_START | CHUNK_END | ROOT,
            rot8,
        );
        store_4_digests(&cv, out);
    }
}

#[inline(never)]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn compress_cv_8x_ni(
    cv0: &mut [V; 8],
    cv1: &mut [V; 8],
    m0: &[V; 16],
    m1: &[V; 16],
    counter: u64,
    len: u32,
    flags: u32,
) {
    unsafe {
        let rot8 = vld1q_u8(ROT8_MASK.as_ptr());
        compress_cv_8x(cv0, cv1, m0, m1, counter, len, flags, rot8);
    }
}

#[inline(never)]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn compress_cv_8x_8b_ni(
    cv0: &mut [V; 8],
    cv1: &mut [V; 8],
    m00: V,
    m01: V,
    m10: V,
    m11: V,
    counter: u64,
    flags: u32,
) {
    unsafe {
        let rot8 = vld1q_u8(ROT8_MASK.as_ptr());
        compress_cv_8x_8b(cv0, cv1, m00, m01, m10, m11, counter, flags, rot8);
    }
}

#[inline(never)]
#[target_feature(enable = "neon")]
unsafe fn parent_cv_8x(
    left: &([V; 8], [V; 8]),
    right: &([V; 8], [V; 8]),
    key_v: &[V; 8],
    flags: u32,
) -> ([V; 8], [V; 8]) {
    unsafe {
        let mut m0 = [vdupq_n_u32(0); 16];
        let mut m1 = [vdupq_n_u32(0); 16];
        m0[..8].copy_from_slice(&left.0);
        m0[8..].copy_from_slice(&right.0);
        m1[..8].copy_from_slice(&left.1);
        m1[8..].copy_from_slice(&right.1);
        let mut cv0 = *key_v;
        let mut cv1 = *key_v;
        compress_cv_8x_ni(&mut cv0, &mut cv1, &m0, &m1, 0, BLOCK_LEN as u32, flags | PARENT);
        (cv0, cv1)
    }
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn push_chunk_cv_8x(
    stack: &mut [([V; 8], [V; 8]); CV_STACK_LEN_MAX],
    stack_len: &mut usize,
    mut cv: ([V; 8], [V; 8]),
    completed_chunks: u64,
    key_v: &[V; 8],
) {
    let mut merges = completed_chunks.trailing_zeros();
    while merges > 0 {
        assert!(*stack_len > 0);
        *stack_len -= 1;
        cv = unsafe { parent_cv_8x(&stack[*stack_len], &cv, key_v, KEYED_HASH) };
        merges -= 1;
    }
    assert!(*stack_len < CV_STACK_LEN_MAX);
    stack[*stack_len] = cv;
    *stack_len += 1;
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn finish_stack_8x(
    stack: &mut [([V; 8], [V; 8]); CV_STACK_LEN_MAX],
    mut stack_len: usize,
    key_v: &[V; 8],
) -> ([V; 8], [V; 8]) {
    assert!((1..=CV_STACK_LEN_MAX).contains(&stack_len));
    let mut right = stack[stack_len - 1];
    stack_len -= 1;
    while stack_len > 1 {
        stack_len -= 1;
        right = unsafe { parent_cv_8x(&stack[stack_len], &right, key_v, KEYED_HASH) };
    }
    assert!(stack_len == 1);
    unsafe { parent_cv_8x(&stack[0], &right, key_v, KEYED_HASH | ROOT) }
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn compress_chunk_8x(
    key_v: &[V; 8],
    inputs: &[&[u8]; 8],
    cstart: usize,
    cend: usize,
    chunk_idx: u64,
    extra_end_flags: u32,
) -> ([V; 8], [V; 8]) {
    let clen = cend - cstart;
    assert!(clen <= CHUNK_LEN);
    unsafe {
        let mut cv0 = *key_v;
        let mut cv1 = *key_v;
        let full_len = clen.saturating_sub(1) / BLOCK_LEN * BLOCK_LEN;
        let mut off = 0;
        while off < full_len {
            let pos = cstart + off;
            let m0 = load_4_blocks(
                inputs[0].as_ptr().add(pos),
                inputs[1].as_ptr().add(pos),
                inputs[2].as_ptr().add(pos),
                inputs[3].as_ptr().add(pos),
            );
            let m1 = load_4_blocks(
                inputs[4].as_ptr().add(pos),
                inputs[5].as_ptr().add(pos),
                inputs[6].as_ptr().add(pos),
                inputs[7].as_ptr().add(pos),
            );
            let flags = KEYED_HASH | if off == 0 { CHUNK_START } else { 0 };
            compress_cv_8x_ni(&mut cv0, &mut cv1, &m0, &m1, chunk_idx, BLOCK_LEN as u32, flags);
            off += BLOCK_LEN;
        }
        let end_flags = KEYED_HASH | if off == 0 { CHUNK_START } else { 0 } | CHUNK_END | extra_end_flags;
        let rem = clen - off;
        let pos = cstart + off;
        if rem == 8 {
            let (m00, m01) = load_4_tail_8(
                &inputs[0][pos..cend],
                &inputs[1][pos..cend],
                &inputs[2][pos..cend],
                &inputs[3][pos..cend],
            );
            let (m10, m11) = load_4_tail_8(
                &inputs[4][pos..cend],
                &inputs[5][pos..cend],
                &inputs[6][pos..cend],
                &inputs[7][pos..cend],
            );
            compress_cv_8x_8b_ni(&mut cv0, &mut cv1, m00, m01, m10, m11, chunk_idx, end_flags);
        } else {
            let m0 = load_4_partial_blocks(
                &inputs[0][pos..cend],
                &inputs[1][pos..cend],
                &inputs[2][pos..cend],
                &inputs[3][pos..cend],
            );
            let m1 = load_4_partial_blocks(
                &inputs[4][pos..cend],
                &inputs[5][pos..cend],
                &inputs[6][pos..cend],
                &inputs[7][pos..cend],
            );
            compress_cv_8x_ni(&mut cv0, &mut cv1, &m0, &m1, chunk_idx, rem as u32, end_flags);
        }
        (cv0, cv1)
    }
}

#[inline(never)]
#[target_feature(enable = "neon")]
unsafe fn keyed_hash_8x_multi(key: &[u32; 8], inputs: &[&[u8]; 8], out: &mut [[u8; OUT_LEN]; 8]) {
    let len = inputs[0].len();
    assert!(len > CHUNK_LEN && inputs.iter().all(|s| s.len() == len));
    unsafe {
        let key_v = broadcast_key(key);
        let total_chunks = len.div_ceil(CHUNK_LEN);
        let zero_cv = [vdupq_n_u32(0); 8];
        let mut stack = [(zero_cv, zero_cv); CV_STACK_LEN_MAX];
        let mut stack_len = 0usize;
        for chunk_idx in 0..total_chunks {
            let cstart = chunk_idx * CHUNK_LEN;
            let cend = (cstart + CHUNK_LEN).min(len);
            let cv = compress_chunk_8x(&key_v, inputs, cstart, cend, chunk_idx as u64, 0);
            if chunk_idx + 1 < total_chunks {
                push_chunk_cv_8x(&mut stack, &mut stack_len, cv, (chunk_idx + 1) as u64, &key_v);
            } else {
                stack[stack_len] = cv;
                stack_len += 1;
            }
        }
        let (cv0, cv1) = finish_stack_8x(&mut stack, stack_len, &key_v);
        let chunks = out.as_chunks_mut::<4>().0;
        store_4_digests(&cv0, &mut chunks[0]);
        store_4_digests(&cv1, &mut chunks[1]);
    }
}

#[inline(never)]
#[target_feature(enable = "neon")]
unsafe fn keyed_hash_8x(key: &[u32; 8], inputs: [&[u8]; 8], out: &mut [[u8; OUT_LEN]; 8]) {
    let len = inputs[0].len();
    assert!(inputs.iter().all(|s| s.len() == len));
    if len > CHUNK_LEN {
        unsafe { keyed_hash_8x_multi(key, &inputs, out) };
        return;
    }
    unsafe {
        let key_v = broadcast_key(key);
        let (cv0, cv1) = compress_chunk_8x(&key_v, &inputs, 0, len, 0, ROOT);
        let chunks = out.as_chunks_mut::<4>().0;
        store_4_digests(&cv0, &mut chunks[0]);
        store_4_digests(&cv1, &mut chunks[1]);
    }
}

#[inline(never)]
#[target_feature(enable = "neon")]
unsafe fn keyed_hash_4x(key: &[u32; 8], inputs: [&[u8]; 4], out: &mut [[u8; OUT_LEN]; 4]) {
    let len = inputs[0].len();
    assert!(len <= CHUNK_LEN && inputs.iter().all(|s| s.len() == len));
    unsafe {
        let rot8 = vld1q_u8(ROT8_MASK.as_ptr());
        let zero = vdupq_n_u32(0);
        let mut cv = broadcast_key(key);
        let full_len = len.saturating_sub(1) / BLOCK_LEN * BLOCK_LEN;
        let mut off = 0;
        while off < full_len {
            let m = load_4_blocks(
                inputs[0].as_ptr().add(off),
                inputs[1].as_ptr().add(off),
                inputs[2].as_ptr().add(off),
                inputs[3].as_ptr().add(off),
            );
            let flags = KEYED_HASH | if off == 0 { CHUNK_START } else { 0 };
            compress_cv_4x(&mut cv, &m, zero, zero, BLOCK_LEN as u32, flags, rot8);
            off += BLOCK_LEN;
        }
        let end_flags = KEYED_HASH | if off == 0 { CHUNK_START } else { 0 } | CHUNK_END | ROOT;
        let rem = len - off;
        if rem == 8 {
            let (m0, m1) =
                load_4_tail_8(&inputs[0][off..], &inputs[1][off..], &inputs[2][off..], &inputs[3][off..]);
            compress_cv_4x_8b(&mut cv, m0, m1, 0, end_flags, rot8);
        } else {
            let m = load_4_partial_blocks(
                &inputs[0][off..],
                &inputs[1][off..],
                &inputs[2][off..],
                &inputs[3][off..],
            );
            compress_cv_4x(&mut cv, &m, zero, zero, rem as u32, end_flags, rot8);
        }
        store_4_digests(&cv, out);
    }
}

pub(crate) unsafe fn hash_parents(key: &[u32; 8], children: &[Digest], out: &mut [Digest]) -> usize {
    assert!(out.len() == children.len().div_ceil(2));
    let (c8, c_rem8) = children.as_chunks::<16>();
    let (o8, o_rem8) = out.split_at_mut(c8.len() * 8);
    for (grp, dst) in c8.iter().zip(o8.as_chunks_mut::<8>().0.iter_mut()) {
        unsafe { keyed_hash_parent_8x(key, grp, dst) };
    }
    let (c4, c_rem4) = c_rem8.as_chunks::<8>();
    let (o4, o_rem4) = o_rem8.split_at_mut(c4.len() * 4);
    for (grp, dst) in c4.iter().zip(o4.as_chunks_mut::<4>().0.iter_mut()) {
        unsafe { keyed_hash_parent_4x(key, grp, dst) };
    }
    let mut done = c8.len() * 8 + c4.len() * 4;
    let rem_pairs = c_rem4.len() / 2;
    if rem_pairs >= 2 {
        let mut padded = [[0u8; 32]; 8];
        padded[..rem_pairs * 2].copy_from_slice(&c_rem4[..rem_pairs * 2]);
        let mut tmp = [[0u8; OUT_LEN]; 4];
        unsafe { keyed_hash_parent_4x(key, &padded, &mut tmp) };
        o_rem4[..rem_pairs].copy_from_slice(&tmp[..rem_pairs]);
        done += rem_pairs;
    }
    assert!(done <= children.len() / 2);
    done
}

pub(crate) unsafe fn hash_batch(
    key: &[u32; 8],
    inputs: &[u8],
    input_len: usize,
    out: &mut [Digest],
) -> usize {
    assert!(inputs.len() == input_len * out.len());
    let (o8, o_rem8) = out.as_chunks_mut::<8>();
    let mut offset = 0;
    for dst in o8.iter_mut() {
        let slices = std::array::from_fn(|i| {
            let s = offset + i * input_len;
            &inputs[s..s + input_len]
        });
        unsafe { keyed_hash_8x(key, slices, dst) };
        offset += 8 * input_len;
    }
    let mut done = o8.len() * 8;
    if input_len <= CHUNK_LEN {
        let (o4, o_rem4) = o_rem8.as_chunks_mut::<4>();
        for dst in o4.iter_mut() {
            let slices = std::array::from_fn(|i| {
                let s = offset + i * input_len;
                &inputs[s..s + input_len]
            });
            unsafe { keyed_hash_4x(key, slices, dst) };
            offset += 4 * input_len;
        }
        done += o4.len() * 4;
        let rem = o_rem4.len();
        if rem >= 2 {
            let slices = std::array::from_fn(|i| {
                let idx = i.min(rem - 1);
                let s = offset + idx * input_len;
                &inputs[s..s + input_len]
            });
            let mut tmp = [[0u8; OUT_LEN]; 4];
            unsafe { keyed_hash_4x(key, slices, &mut tmp) };
            o_rem4.copy_from_slice(&tmp[..rem]);
            offset += rem * input_len;
            done += rem;
        }
    }
    assert!(done <= out.len() && offset == done * input_len);
    done
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn load_row_4x_32<F: crate::field::Field>(row: &[F], base: usize) -> [V; 8] {
    assert!(F::BYTES == 32 && base + 4 <= row.len());
    let mut raw = [0u8; 128];
    for lane in 0..4 {
        row[base + lane].write_bytes(&mut raw[lane * 32..lane * 32 + 32]);
    }
    unsafe {
        let ptr = raw.as_ptr();
        let lo = transpose_4x4(
            load_u32x4(ptr),
            load_u32x4(ptr.add(32)),
            load_u32x4(ptr.add(64)),
            load_u32x4(ptr.add(96)),
        );
        let hi = transpose_4x4(
            load_u32x4(ptr.add(16)),
            load_u32x4(ptr.add(48)),
            load_u32x4(ptr.add(80)),
            load_u32x4(ptr.add(112)),
        );
        [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]]
    }
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn load_row_4x_16<F: crate::field::Field>(row: &[F], base: usize) -> [V; 4] {
    assert!(F::BYTES == 16 && base + 4 <= row.len());
    let mut raw = [0u8; 64];
    for lane in 0..4 {
        row[base + lane].write_bytes(&mut raw[lane * 16..lane * 16 + 16]);
    }
    unsafe {
        let ptr = raw.as_ptr();
        transpose_4x4(
            load_u32x4(ptr),
            load_u32x4(ptr.add(16)),
            load_u32x4(ptr.add(32)),
            load_u32x4(ptr.add(48)),
        )
    }
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn build_block_f32<F: crate::field::Field>(
    r0: &[F],
    r1: &[F],
    base: usize,
    carry: &mut [V; 2],
) -> [V; 16] {
    unsafe {
        let a = load_row_4x_32(r0, base);
        let b = load_row_4x_32(r1, base);
        let m = [
            carry[0], carry[1], a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], b[0], b[1], b[2], b[3], b[4],
            b[5],
        ];
        *carry = [b[6], b[7]];
        m
    }
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn build_block_f16<F: crate::field::Field, S: AsRef<[F]>>(
    rows: &[S],
    base: usize,
    carry: &mut [V; 2],
) -> [V; 16] {
    assert!(rows.len() >= 4);
    unsafe {
        let r0 = load_row_4x_16(rows[0].as_ref(), base);
        let r1 = load_row_4x_16(rows[1].as_ref(), base);
        let r2 = load_row_4x_16(rows[2].as_ref(), base);
        let r3 = load_row_4x_16(rows[3].as_ref(), base);
        let m = [
            carry[0], carry[1], r0[0], r0[1], r0[2], r0[3], r1[0], r1[1], r1[2], r1[3], r2[0], r2[1], r2[2],
            r2[3], r3[0], r3[1],
        ];
        *carry = [r3[2], r3[3]];
        m
    }
}

struct Rows8State {
    cv0: [V; 8],
    cv1: [V; 8],
    stack: [([V; 8], [V; 8]); CV_STACK_LEN_MAX],
    stack_len: usize,
    block_in_chunk: usize,
    chunk_counter: u64,
    key_v: [V; 8],
}

impl Rows8State {
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn new(key: &[u32; 8]) -> Self {
        unsafe {
            let key_v = broadcast_key(key);
            let zero_cv = [vdupq_n_u32(0); 8];
            Self {
                cv0: key_v,
                cv1: key_v,
                stack: [(zero_cv, zero_cv); CV_STACK_LEN_MAX],
                stack_len: 0,
                block_in_chunk: 0,
                chunk_counter: 0,
                key_v,
            }
        }
    }

    #[inline(always)]
    fn reset(&mut self) {
        self.cv0 = self.key_v;
        self.cv1 = self.key_v;
        self.stack_len = 0;
        self.block_in_chunk = 0;
        self.chunk_counter = 0;
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn push_full_block(&mut self, m0: &[V; 16], m1: &[V; 16]) {
        let mut flags = KEYED_HASH;
        if self.block_in_chunk == 0 {
            flags |= CHUNK_START;
        }
        let is_end = self.block_in_chunk == CHUNK_BLOCKS - 1;
        if is_end {
            flags |= CHUNK_END;
        }
        unsafe {
            compress_cv_8x_ni(
                &mut self.cv0,
                &mut self.cv1,
                m0,
                m1,
                self.chunk_counter,
                BLOCK_LEN as u32,
                flags,
            );
        }
        if is_end {
            self.chunk_counter += 1;
            unsafe {
                push_chunk_cv_8x(
                    &mut self.stack,
                    &mut self.stack_len,
                    (self.cv0, self.cv1),
                    self.chunk_counter,
                    &self.key_v,
                );
            }
            self.cv0 = self.key_v;
            self.cv1 = self.key_v;
            self.block_in_chunk = 0;
        } else {
            self.block_in_chunk += 1;
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn finish_common(&mut self, out: &mut [[u8; OUT_LEN]; 8]) {
        unsafe {
            let (cv0, cv1) = if self.stack_len == 0 {
                (self.cv0, self.cv1)
            } else {
                self.stack[self.stack_len] = (self.cv0, self.cv1);
                finish_stack_8x(&mut self.stack, self.stack_len + 1, &self.key_v)
            };
            let chunks = out.as_chunks_mut::<4>().0;
            store_4_digests(&cv0, &mut chunks[0]);
            store_4_digests(&cv1, &mut chunks[1]);
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn finish_8b(&mut self, c0: [V; 2], c1: [V; 2], out: &mut [[u8; OUT_LEN]; 8]) {
        let mut flags = KEYED_HASH | CHUNK_END;
        if self.block_in_chunk == 0 {
            flags |= CHUNK_START;
        }
        if self.stack_len == 0 {
            flags |= ROOT;
        }
        unsafe {
            compress_cv_8x_8b_ni(
                &mut self.cv0,
                &mut self.cv1,
                c0[0],
                c0[1],
                c1[0],
                c1[1],
                self.chunk_counter,
                flags,
            );
            self.finish_common(out);
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn finish_block(
        &mut self,
        m0: &[V; 16],
        m1: &[V; 16],
        tail_len: u32,
        out: &mut [[u8; OUT_LEN]; 8],
    ) {
        let mut flags = KEYED_HASH | CHUNK_END;
        if self.block_in_chunk == 0 {
            flags |= CHUNK_START;
        }
        if self.stack_len == 0 {
            flags |= ROOT;
        }
        unsafe {
            compress_cv_8x_ni(&mut self.cv0, &mut self.cv1, m0, m1, self.chunk_counter, tail_len, flags);
            self.finish_common(out);
        }
    }
}

#[inline(never)]
#[target_feature(enable = "neon")]
unsafe fn hash_rows_8x_f32_single<F: crate::field::Field, S: AsRef<[F]>>(
    key: &[u32; 8],
    rows: &[S],
    slice_start: usize,
    leaf_start: usize,
    out: &mut [[[u8; OUT_LEN]; 8]],
) {
    assert!(F::BYTES == 32 && !rows.is_empty());
    assert!(8 + rows.len() * 32 <= CHUNK_LEN && slice_start + out.len() * 8 <= rows[0].as_ref().len());
    unsafe {
        let rot8 = vld1q_u8(ROT8_MASK.as_ptr());
        let zero = vdupq_n_u32(0);
        let key_v = broadcast_key(key);
        let pairs = rows.len() / 2;
        let odd = rows.len() % 2 == 1;
        let end_flags = KEYED_HASH | if pairs == 0 { CHUNK_START } else { 0 } | CHUNK_END | ROOT;
        for (group, dst) in out.iter_mut().enumerate() {
            let base = slice_start + group * 8;
            let leaf_base = leaf_start + group * 8;
            let mut cv0 = key_v;
            let mut cv1 = key_v;
            let (lo0, hi0) = counter_vecs(leaf_base as u64);
            let (lo1, hi1) = counter_vecs((leaf_base + 4) as u64);
            let mut c0 = [lo0, hi0];
            let mut c1 = [lo1, hi1];
            for p in 0..pairs {
                let (r0, r1) = (rows[2 * p].as_ref(), rows[2 * p + 1].as_ref());
                let m0 = build_block_f32(r0, r1, base, &mut c0);
                let m1 = build_block_f32(r0, r1, base + 4, &mut c1);
                let flags = KEYED_HASH | if p == 0 { CHUNK_START } else { 0 };
                compress_cv_8x(&mut cv0, &mut cv1, &m0, &m1, 0, BLOCK_LEN as u32, flags, rot8);
            }
            if !odd {
                compress_cv_8x_8b(&mut cv0, &mut cv1, c0[0], c0[1], c1[0], c1[1], 0, end_flags, rot8);
            } else {
                let last = rows[rows.len() - 1].as_ref();
                let (mut m0, mut m1) = ([zero; 16], [zero; 16]);
                m0[0] = c0[0];
                m0[1] = c0[1];
                m1[0] = c1[0];
                m1[1] = c1[1];
                m0[2..10].copy_from_slice(&load_row_4x_32(last, base));
                m1[2..10].copy_from_slice(&load_row_4x_32(last, base + 4));
                compress_cv_8x_ni(&mut cv0, &mut cv1, &m0, &m1, 0, 40, end_flags);
            }
            let chunks = dst.as_chunks_mut::<4>().0;
            store_4_digests(&cv0, &mut chunks[0]);
            store_4_digests(&cv1, &mut chunks[1]);
        }
    }
}

#[inline(never)]
#[target_feature(enable = "neon")]
unsafe fn hash_rows_8x_f16_single<F: crate::field::Field, S: AsRef<[F]>>(
    key: &[u32; 8],
    rows: &[S],
    slice_start: usize,
    leaf_start: usize,
    out: &mut [[[u8; OUT_LEN]; 8]],
) {
    assert!(F::BYTES == 16 && !rows.is_empty());
    assert!(8 + rows.len() * 16 <= CHUNK_LEN && slice_start + out.len() * 8 <= rows[0].as_ref().len());
    unsafe {
        let rot8 = vld1q_u8(ROT8_MASK.as_ptr());
        let zero = vdupq_n_u32(0);
        let key_v = broadcast_key(key);
        let quads = rows.len() / 4;
        let rem = rows.len() % 4;
        let end_flags = KEYED_HASH | if quads == 0 { CHUNK_START } else { 0 } | CHUNK_END | ROOT;
        for (group, dst) in out.iter_mut().enumerate() {
            let base = slice_start + group * 8;
            let leaf_base = leaf_start + group * 8;
            let mut cv0 = key_v;
            let mut cv1 = key_v;
            let (lo0, hi0) = counter_vecs(leaf_base as u64);
            let (lo1, hi1) = counter_vecs((leaf_base + 4) as u64);
            let mut c0 = [lo0, hi0];
            let mut c1 = [lo1, hi1];
            for q in 0..quads {
                let slice = &rows[q * 4..q * 4 + 4];
                let m0 = build_block_f16(slice, base, &mut c0);
                let m1 = build_block_f16(slice, base + 4, &mut c1);
                let flags = KEYED_HASH | if q == 0 { CHUNK_START } else { 0 };
                compress_cv_8x(&mut cv0, &mut cv1, &m0, &m1, 0, BLOCK_LEN as u32, flags, rot8);
            }
            if rem == 0 {
                compress_cv_8x_8b(&mut cv0, &mut cv1, c0[0], c0[1], c1[0], c1[1], 0, end_flags, rot8);
            } else {
                let (mut m0, mut m1) = ([zero; 16], [zero; 16]);
                m0[0] = c0[0];
                m0[1] = c0[1];
                m1[0] = c1[0];
                m1[1] = c1[1];
                for r in 0..rem {
                    let row = rows[quads * 4 + r].as_ref();
                    m0[2 + r * 4..6 + r * 4].copy_from_slice(&load_row_4x_16(row, base));
                    m1[2 + r * 4..6 + r * 4].copy_from_slice(&load_row_4x_16(row, base + 4));
                }
                compress_cv_8x_ni(&mut cv0, &mut cv1, &m0, &m1, 0, (8 + rem * 16) as u32, end_flags);
            }
            let chunks = dst.as_chunks_mut::<4>().0;
            store_4_digests(&cv0, &mut chunks[0]);
            store_4_digests(&cv1, &mut chunks[1]);
        }
    }
}

#[cold]
#[inline(never)]
#[target_feature(enable = "neon")]
unsafe fn hash_rows_8x_f32_multi<F: crate::field::Field, S: AsRef<[F]>>(
    key: &[u32; 8],
    rows: &[S],
    slice_start: usize,
    leaf_start: usize,
    out: &mut [[[u8; OUT_LEN]; 8]],
) {
    assert!(F::BYTES == 32 && 8 + rows.len() * 32 > CHUNK_LEN);
    assert!(slice_start + out.len() * 8 <= rows[0].as_ref().len());
    unsafe {
        let mut st = Rows8State::new(key);
        let zero = vdupq_n_u32(0);
        let pairs = rows.len() / 2;
        let odd = rows.len() % 2 == 1;
        for (group, dst) in out.iter_mut().enumerate() {
            st.reset();
            let base = slice_start + group * 8;
            let leaf_base = leaf_start + group * 8;
            let (lo0, hi0) = counter_vecs(leaf_base as u64);
            let (lo1, hi1) = counter_vecs((leaf_base + 4) as u64);
            let mut c0 = [lo0, hi0];
            let mut c1 = [lo1, hi1];
            for p in 0..pairs {
                let (r0, r1) = (rows[2 * p].as_ref(), rows[2 * p + 1].as_ref());
                let m0 = build_block_f32(r0, r1, base, &mut c0);
                let m1 = build_block_f32(r0, r1, base + 4, &mut c1);
                st.push_full_block(&m0, &m1);
            }
            if !odd {
                st.finish_8b(c0, c1, dst);
            } else {
                let last = rows[rows.len() - 1].as_ref();
                let (mut m0, mut m1) = ([zero; 16], [zero; 16]);
                m0[0] = c0[0];
                m0[1] = c0[1];
                m1[0] = c1[0];
                m1[1] = c1[1];
                m0[2..10].copy_from_slice(&load_row_4x_32(last, base));
                m1[2..10].copy_from_slice(&load_row_4x_32(last, base + 4));
                st.finish_block(&m0, &m1, 40, dst);
            }
        }
    }
}

#[cold]
#[inline(never)]
#[target_feature(enable = "neon")]
unsafe fn hash_rows_8x_f16_multi<F: crate::field::Field, S: AsRef<[F]>>(
    key: &[u32; 8],
    rows: &[S],
    slice_start: usize,
    leaf_start: usize,
    out: &mut [[[u8; OUT_LEN]; 8]],
) {
    assert!(F::BYTES == 16 && 8 + rows.len() * 16 > CHUNK_LEN);
    assert!(slice_start + out.len() * 8 <= rows[0].as_ref().len());
    unsafe {
        let mut st = Rows8State::new(key);
        let zero = vdupq_n_u32(0);
        let quads = rows.len() / 4;
        let rem = rows.len() % 4;
        for (group, dst) in out.iter_mut().enumerate() {
            st.reset();
            let base = slice_start + group * 8;
            let leaf_base = leaf_start + group * 8;
            let (lo0, hi0) = counter_vecs(leaf_base as u64);
            let (lo1, hi1) = counter_vecs((leaf_base + 4) as u64);
            let mut c0 = [lo0, hi0];
            let mut c1 = [lo1, hi1];
            for q in 0..quads {
                let slice = &rows[q * 4..q * 4 + 4];
                let m0 = build_block_f16(slice, base, &mut c0);
                let m1 = build_block_f16(slice, base + 4, &mut c1);
                st.push_full_block(&m0, &m1);
            }
            if rem == 0 {
                st.finish_8b(c0, c1, dst);
            } else {
                let (mut m0, mut m1) = ([zero; 16], [zero; 16]);
                m0[0] = c0[0];
                m0[1] = c0[1];
                m1[0] = c1[0];
                m1[1] = c1[1];
                for r in 0..rem {
                    let row = rows[quads * 4 + r].as_ref();
                    m0[2 + r * 4..6 + r * 4].copy_from_slice(&load_row_4x_16(row, base));
                    m1[2 + r * 4..6 + r * 4].copy_from_slice(&load_row_4x_16(row, base + 4));
                }
                st.finish_block(&m0, &m1, (8 + rem * 16) as u32, dst);
            }
        }
    }
}

#[target_feature(enable = "neon")]
pub unsafe fn hash_rows_8x_direct<F: crate::field::Field, S: AsRef<[F]>>(
    key: &[u32; 8],
    rows: &[S],
    slice_start: usize,
    leaf_start: usize,
    out: &mut [[[u8; OUT_LEN]; 8]],
) {
    assert!(F::BYTES == 16 || F::BYTES == 32);
    assert!(!rows.is_empty());
    let single = 8 + rows.len() * F::BYTES <= CHUNK_LEN;
    unsafe {
        if F::BYTES == 32 {
            if single {
                hash_rows_8x_f32_single(key, rows, slice_start, leaf_start, out);
            } else {
                hash_rows_8x_f32_multi(key, rows, slice_start, leaf_start, out);
            }
        } else if single {
            hash_rows_8x_f16_single(key, rows, slice_start, leaf_start, out);
        } else {
            hash_rows_8x_f16_multi(key, rows, slice_start, leaf_start, out);
        }
    }
}

#[inline]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn g16_pow<const WX: usize, const WY: usize>(
    s: &mut [[V; 16]; 4],
    a: usize,
    b: usize,
    c: usize,
    d: usize,
    seed: &[V; 8],
    nonces: &[V; 4],
    rot8: uint8x16_t,
) {
    unsafe {
        for (st, &nn) in s.iter_mut().zip(nonces) {
            st[a] = if WX < 8 {
                vaddq_u32(vaddq_u32(st[a], seed[WX]), st[b])
            } else if WX == 8 {
                vaddq_u32(vaddq_u32(st[a], nn), st[b])
            } else {
                vaddq_u32(st[a], st[b])
            };
        }
        for st in s.iter_mut() {
            st[d] = rotr16(veorq_u32(st[d], st[a]));
        }
        for st in s.iter_mut() {
            st[c] = vaddq_u32(st[c], st[d]);
        }
        for st in s.iter_mut() {
            st[b] = rotr12(veorq_u32(st[b], st[c]));
        }
        for (st, &nn) in s.iter_mut().zip(nonces) {
            st[a] = if WY < 8 {
                vaddq_u32(vaddq_u32(st[a], seed[WY]), st[b])
            } else if WY == 8 {
                vaddq_u32(vaddq_u32(st[a], nn), st[b])
            } else {
                vaddq_u32(st[a], st[b])
            };
        }
        for st in s.iter_mut() {
            st[d] = rotr8(veorq_u32(st[d], st[a]), rot8);
        }
        for st in s.iter_mut() {
            st[c] = vaddq_u32(st[c], st[d]);
        }
        for st in s.iter_mut() {
            st[b] = rotr7(veorq_u32(st[b], st[c]));
        }
    }
}

macro_rules! round16_pow {
    ($r:expr, $s:expr, $seed:expr, $n:expr, $rot8:expr) => {
        g16_pow::<{ MSG_SCHEDULE[$r][0] }, { MSG_SCHEDULE[$r][1] }>($s, 0, 4, 8, 12, $seed, $n, $rot8);
        g16_pow::<{ MSG_SCHEDULE[$r][2] }, { MSG_SCHEDULE[$r][3] }>($s, 1, 5, 9, 13, $seed, $n, $rot8);
        g16_pow::<{ MSG_SCHEDULE[$r][4] }, { MSG_SCHEDULE[$r][5] }>($s, 2, 6, 10, 14, $seed, $n, $rot8);
        g16_pow::<{ MSG_SCHEDULE[$r][6] }, { MSG_SCHEDULE[$r][7] }>($s, 3, 7, 11, 15, $seed, $n, $rot8);
        g16_pow::<{ MSG_SCHEDULE[$r][8] }, { MSG_SCHEDULE[$r][9] }>($s, 0, 5, 10, 15, $seed, $n, $rot8);
        g16_pow::<{ MSG_SCHEDULE[$r][10] }, { MSG_SCHEDULE[$r][11] }>($s, 1, 6, 11, 12, $seed, $n, $rot8);
        g16_pow::<{ MSG_SCHEDULE[$r][12] }, { MSG_SCHEDULE[$r][13] }>($s, 2, 7, 8, 13, $seed, $n, $rot8);
        g16_pow::<{ MSG_SCHEDULE[$r][14] }, { MSG_SCHEDULE[$r][15] }>($s, 3, 4, 9, 14, $seed, $n, $rot8);
    };
}

fn precompute_pow_r0(key: &[u32; 8], seed_words: &[u32; 8]) -> [u32; 16] {
    let mut s = [
        key[0],
        key[1],
        key[2],
        key[3],
        key[4],
        key[5],
        key[6],
        key[7],
        IV[0],
        IV[1],
        IV[2],
        IV[3],
        0,
        0,
        40,
        KEYED_HASH | CHUNK_START | CHUNK_END | ROOT,
    ];
    portable::g(&mut s, 0, 4, 8, 12, seed_words[0], seed_words[1]);
    portable::g(&mut s, 1, 5, 9, 13, seed_words[2], seed_words[3]);
    portable::g(&mut s, 2, 6, 10, 14, seed_words[4], seed_words[5]);
    portable::g(&mut s, 3, 7, 11, 15, seed_words[6], seed_words[7]);
    portable::g(&mut s, 1, 6, 11, 12, 0, 0);
    portable::g(&mut s, 2, 7, 8, 13, 0, 0);
    portable::g(&mut s, 3, 4, 9, 14, 0, 0);
    s
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn round6_pow_16x(s: &mut [[V; 16]; 4], seed: &[V; 8], nonces: &[V; 4], rot8: uint8x16_t) {
    const { assert!(MSG_SCHEDULE[6][8] == 14 && MSG_SCHEDULE[6][9] == 10) };
    const { assert!(MSG_SCHEDULE[6][12] == 3 && MSG_SCHEDULE[6][13] == 4) };
    unsafe {
        g16_pow::<{ MSG_SCHEDULE[6][0] }, { MSG_SCHEDULE[6][1] }>(s, 0, 4, 8, 12, seed, nonces, rot8);
        g16_pow::<{ MSG_SCHEDULE[6][2] }, { MSG_SCHEDULE[6][3] }>(s, 1, 5, 9, 13, seed, nonces, rot8);
        g16_pow::<{ MSG_SCHEDULE[6][4] }, { MSG_SCHEDULE[6][5] }>(s, 2, 6, 10, 14, seed, nonces, rot8);
        g16_pow::<{ MSG_SCHEDULE[6][6] }, { MSG_SCHEDULE[6][7] }>(s, 3, 7, 11, 15, seed, nonces, rot8);
        for st in s.iter_mut() {
            st[0] = vaddq_u32(st[0], st[5]);
            st[15] = rotr16(veorq_u32(st[15], st[0]));
            st[10] = vaddq_u32(st[10], st[15]);
            st[5] = rotr12(veorq_u32(st[5], st[10]));
            st[0] = vaddq_u32(st[0], st[5]);
            st[2] = vaddq_u32(vaddq_u32(st[2], seed[3]), st[7]);
            st[13] = rotr16(veorq_u32(st[13], st[2]));
            st[8] = vaddq_u32(st[8], st[13]);
            st[7] = rotr12(veorq_u32(st[7], st[8]));
            st[2] = vaddq_u32(vaddq_u32(st[2], seed[4]), st[7]);
            st[13] = rotr8(veorq_u32(st[13], st[2]), rot8);
            st[8] = vaddq_u32(st[8], st[13]);
        }
    }
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn init_pow_nonces_32(start: u32) -> [V; 4] {
    unsafe {
        let mut nonces = [vdupq_n_u32(0); 4];
        for (grp, slot) in nonces.iter_mut().enumerate() {
            let b = start.wrapping_add((grp * 4) as u32);
            let arr = [b, b.wrapping_add(1), b.wrapping_add(2), b.wrapping_add(3)];
            *slot = vld1q_u32(arr.as_ptr());
        }
        nonces
    }
}

#[inline(never)]
#[target_feature(enable = "neon")]
unsafe fn find_pow_nonce_16x_fast32(
    key: &[u32; 8],
    seed: &[u8; 32],
    bits: u32,
    start: u32,
    groups: usize,
) -> Option<u64> {
    assert!(bits > 0 && bits <= 64);
    let seed_words = portable::words_from_key(seed);
    let r0_scalar = precompute_pow_r0(key, &seed_words);
    let mask_be = if bits >= 32 { !0u32 } else { !0u32 << (32 - bits) };
    let mask_le = mask_be.swap_bytes();
    unsafe {
        let rot8 = vld1q_u8(ROT8_MASK.as_ptr());
        let mut r0 = [vdupq_n_u32(0); 16];
        for (dst, &word) in r0.iter_mut().zip(&r0_scalar) {
            *dst = vdupq_n_u32(word);
        }
        let seed_v = broadcast_key(&seed_words);
        let mask_v = vdupq_n_u32(mask_le);
        let step_v = vdupq_n_u32(16);
        let mut nonces = init_pow_nonces_32(start);
        for grp in 0..groups {
            let mut s = [r0; 4];
            g16_pow::<8, 9>(&mut s, 0, 5, 10, 15, &seed_v, &nonces, rot8);
            round16_pow!(1, &mut s, &seed_v, &nonces, rot8);
            round16_pow!(2, &mut s, &seed_v, &nonces, rot8);
            round16_pow!(3, &mut s, &seed_v, &nonces, rot8);
            round16_pow!(4, &mut s, &seed_v, &nonces, rot8);
            round16_pow!(5, &mut s, &seed_v, &nonces, rot8);
            round6_pow_16x(&mut s, &seed_v, &nonces, rot8);
            let w0 = vandq_u32(veorq_u32(s[0][0], s[0][8]), mask_v);
            let w1 = vandq_u32(veorq_u32(s[1][0], s[1][8]), mask_v);
            let w2 = vandq_u32(veorq_u32(s[2][0], s[2][8]), mask_v);
            let w3 = vandq_u32(veorq_u32(s[3][0], s[3][8]), mask_v);
            if vminvq_u32(vminq_u32(vminq_u32(w0, w1), vminq_u32(w2, w3))) == 0 {
                let base = start as u64 + (grp as u64) * 16;
                for lane in 0..16u64 {
                    if portable::pow_bits_with_key_words(key, seed, base + lane) >= bits {
                        return Some(base + lane);
                    }
                }
            }
            for n in &mut nonces {
                *n = vaddq_u32(*n, step_v);
            }
        }
    }
    None
}

#[cold]
#[inline(never)]
#[target_feature(enable = "neon")]
unsafe fn find_pow_nonce_8x_general(
    key: &[u32; 8],
    seed: &[u8; 32],
    bits: u32,
    start: u64,
    groups: usize,
) -> Option<u64> {
    assert!(bits > 0 && bits <= 64);
    let seed_words = portable::words_from_key(seed);
    let mask_lo = if bits >= 32 { !0u32 } else { (!0u32 << (32 - bits)).swap_bytes() };
    unsafe {
        let rot8 = vld1q_u8(ROT8_MASK.as_ptr());
        let key_v = broadcast_key(key);
        let mut m0 = [vdupq_n_u32(0); 16];
        for (dst, &word) in m0[..8].iter_mut().zip(&seed_words) {
            *dst = vdupq_n_u32(word);
        }
        let mut m1 = m0;
        let mask_v = vdupq_n_u32(mask_lo);
        for grp in 0..groups {
            let base = start + (grp as u64) * 8;
            (m0[8], m0[9]) = counter_vecs(base);
            (m1[8], m1[9]) = counter_vecs(base + 4);
            let mut cv0 = key_v;
            let mut cv1 = key_v;
            compress_cv_8x(
                &mut cv0,
                &mut cv1,
                &m0,
                &m1,
                0,
                40,
                KEYED_HASH | CHUNK_START | CHUNK_END | ROOT,
                rot8,
            );
            let w0 = vandq_u32(cv0[0], mask_v);
            let w1 = vandq_u32(cv1[0], mask_v);
            if vminvq_u32(vminq_u32(w0, w1)) == 0 {
                for lane in 0..8u64 {
                    if portable::pow_bits_with_key_words(key, seed, base + lane) >= bits {
                        return Some(base + lane);
                    }
                }
            }
        }
    }
    None
}

#[target_feature(enable = "neon")]
pub unsafe fn find_pow_nonce_16x(
    key: &[u32; 8],
    seed: &[u8; 32],
    bits: u32,
    start: u64,
    count: usize,
) -> Option<u64> {
    assert!(bits <= 64);
    assert!(count == 0 || start <= u64::MAX - (count as u64 - 1));
    if count == 0 {
        return None;
    }
    if bits == 0 {
        return Some(start);
    }
    let end = start + (count as u64 - 1);
    let done = if end <= u32::MAX as u64 {
        let groups = count / 16;
        if let Some(found) = unsafe { find_pow_nonce_16x_fast32(key, seed, bits, start as u32, groups) } {
            return Some(found);
        }
        groups * 16
    } else {
        let groups = count / 8;
        if let Some(found) = unsafe { find_pow_nonce_8x_general(key, seed, bits, start, groups) } {
            return Some(found);
        }
        groups * 8
    };
    for offset in done..count {
        let nonce = start + offset as u64;
        if portable::pow_bits_with_key_words(key, seed, nonce) >= bits {
            return Some(nonce);
        }
    }
    None
}
