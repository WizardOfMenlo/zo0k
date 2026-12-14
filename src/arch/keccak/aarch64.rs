use super::portable::{
    self, LANES, OUT_LEN, RATE_BYTES, RATE_LANES, ROUND_CONSTANTS, digest_from_words,
    final_round_lane0_scalar, final_round_row0_scalar, lanes_from_32, round_scalar_inplace,
};
use crate::hash::Digest;
use std::arch::aarch64::*;

type V = uint64x2_t;

#[inline]
#[target_feature(enable = "neon,sha3")]
unsafe fn pair(x: u64, y: u64) -> V {
    vsetq_lane_u64::<1>(y, vdupq_n_u64(x))
}

#[inline]
#[target_feature(enable = "neon,sha3")]
unsafe fn round(a: &mut [V; LANES], round_constant: u64) {
    let c = [
        veor3q_u64(veor3q_u64(a[0], a[5], a[10]), a[15], a[20]),
        veor3q_u64(veor3q_u64(a[1], a[6], a[11]), a[16], a[21]),
        veor3q_u64(veor3q_u64(a[2], a[7], a[12]), a[17], a[22]),
        veor3q_u64(veor3q_u64(a[3], a[8], a[13]), a[18], a[23]),
        veor3q_u64(veor3q_u64(a[4], a[9], a[14]), a[19], a[24]),
    ];
    let d = [
        vrax1q_u64(c[4], c[1]),
        vrax1q_u64(c[0], c[2]),
        vrax1q_u64(c[1], c[3]),
        vrax1q_u64(c[2], c[4]),
        vrax1q_u64(c[3], c[0]),
    ];
    let b = [
        veorq_u64(a[0], d[0]),
        vxarq_u64::<20>(a[6], d[1]),
        vxarq_u64::<21>(a[12], d[2]),
        vxarq_u64::<43>(a[18], d[3]),
        vxarq_u64::<50>(a[24], d[4]),
        vxarq_u64::<36>(a[3], d[3]),
        vxarq_u64::<44>(a[9], d[4]),
        vxarq_u64::<61>(a[10], d[0]),
        vxarq_u64::<19>(a[16], d[1]),
        vxarq_u64::<3>(a[22], d[2]),
        vxarq_u64::<63>(a[1], d[1]),
        vxarq_u64::<58>(a[7], d[2]),
        vxarq_u64::<39>(a[13], d[3]),
        vxarq_u64::<56>(a[19], d[4]),
        vxarq_u64::<46>(a[20], d[0]),
        vxarq_u64::<37>(a[4], d[4]),
        vxarq_u64::<28>(a[5], d[0]),
        vxarq_u64::<54>(a[11], d[1]),
        vxarq_u64::<49>(a[17], d[2]),
        vxarq_u64::<8>(a[23], d[3]),
        vxarq_u64::<2>(a[2], d[2]),
        vxarq_u64::<9>(a[8], d[3]),
        vxarq_u64::<25>(a[14], d[4]),
        vxarq_u64::<23>(a[15], d[0]),
        vxarq_u64::<62>(a[21], d[1]),
    ];
    for y in 0..5 {
        for x in 0..5 {
            a[5 * y + x] = vbcaxq_u64(b[5 * y + x], b[5 * y + (x + 2) % 5], b[5 * y + (x + 1) % 5]);
        }
    }
    a[0] = veorq_u64(a[0], vdupq_n_u64(round_constant));
}

#[inline]
#[target_feature(enable = "neon,sha3")]
unsafe fn final_round_row0_2x(a: &[V; LANES]) -> [V; 4] {
    let c0 = veor3q_u64(veor3q_u64(a[0], a[5], a[10]), a[15], a[20]);
    let c1 = veor3q_u64(veor3q_u64(a[1], a[6], a[11]), a[16], a[21]);
    let c2 = veor3q_u64(veor3q_u64(a[2], a[7], a[12]), a[17], a[22]);
    let c3 = veor3q_u64(veor3q_u64(a[3], a[8], a[13]), a[18], a[23]);
    let c4 = veor3q_u64(veor3q_u64(a[4], a[9], a[14]), a[19], a[24]);
    let d0 = vrax1q_u64(c4, c1);
    let d1 = vrax1q_u64(c0, c2);
    let d2 = vrax1q_u64(c1, c3);
    let d3 = vrax1q_u64(c2, c4);
    let d4 = vrax1q_u64(c3, c0);
    let b0 = veorq_u64(a[0], d0);
    let b1 = vxarq_u64::<20>(a[6], d1);
    let b2 = vxarq_u64::<21>(a[12], d2);
    let b3 = vxarq_u64::<43>(a[18], d3);
    let b4 = vxarq_u64::<50>(a[24], d4);
    [
        veorq_u64(vbcaxq_u64(b0, b2, b1), vdupq_n_u64(ROUND_CONSTANTS[23])),
        vbcaxq_u64(b1, b3, b2),
        vbcaxq_u64(b2, b4, b3),
        vbcaxq_u64(b3, b0, b4),
    ]
}

#[inline]
#[target_feature(enable = "neon,sha3")]
unsafe fn final_round_lane0_2x(a: &[V; LANES]) -> V {
    let c0 = veor3q_u64(veor3q_u64(a[0], a[5], a[10]), a[15], a[20]);
    let c1 = veor3q_u64(veor3q_u64(a[1], a[6], a[11]), a[16], a[21]);
    let c2 = veor3q_u64(veor3q_u64(a[2], a[7], a[12]), a[17], a[22]);
    let c3 = veor3q_u64(veor3q_u64(a[3], a[8], a[13]), a[18], a[23]);
    let c4 = veor3q_u64(veor3q_u64(a[4], a[9], a[14]), a[19], a[24]);
    let d0 = vrax1q_u64(c4, c1);
    let d1 = vrax1q_u64(c0, c2);
    let d2 = vrax1q_u64(c1, c3);
    let b0 = veorq_u64(a[0], d0);
    let b1 = vxarq_u64::<20>(a[6], d1);
    let b2 = vxarq_u64::<21>(a[12], d2);
    veorq_u64(vbcaxq_u64(b0, b2, b1), vdupq_n_u64(ROUND_CONSTANTS[23]))
}

#[inline]
#[target_feature(enable = "neon,sha3")]
unsafe fn extract_2_digests(row0: &[V; 4]) -> [[u8; OUT_LEN]; 2] {
    let mut out = [[0u8; OUT_LEN]; 2];
    unsafe {
        let lo0 = vzip1q_u64(row0[0], row0[1]);
        let lo1 = vzip2q_u64(row0[0], row0[1]);
        let hi0 = vzip1q_u64(row0[2], row0[3]);
        let hi1 = vzip2q_u64(row0[2], row0[3]);
        vst1q_u8(out[0].as_mut_ptr(), vreinterpretq_u8_u64(lo0));
        vst1q_u8(out[0].as_mut_ptr().add(16), vreinterpretq_u8_u64(hi0));
        vst1q_u8(out[1].as_mut_ptr(), vreinterpretq_u8_u64(lo1));
        vst1q_u8(out[1].as_mut_ptr().add(16), vreinterpretq_u8_u64(hi1));
    }
    out
}

#[inline(never)]
#[target_feature(enable = "neon,sha3")]
unsafe fn permute_2x(a: &mut [V; LANES]) {
    for &rc in &ROUND_CONSTANTS {
        unsafe { round(a, rc) };
    }
}

#[inline(never)]
#[target_feature(enable = "neon,sha3")]
unsafe fn permute_3x(a: &mut [V; LANES], s: &mut [u64; LANES]) {
    for &rc in &ROUND_CONSTANTS {
        unsafe { round(a, rc) };
        round_scalar_inplace(s, rc);
    }
}

#[inline(never)]
#[target_feature(enable = "neon,sha3")]
unsafe fn permute_to_2_digests(a: &mut [V; LANES]) -> [[u8; OUT_LEN]; 2] {
    for &rc in &ROUND_CONSTANTS[..23] {
        unsafe { round(a, rc) };
    }
    unsafe { extract_2_digests(&final_round_row0_2x(a)) }
}

#[inline(never)]
#[target_feature(enable = "neon,sha3")]
unsafe fn permute_to_3_digests(a: &mut [V; LANES], s: &mut [u64; LANES]) -> [[u8; OUT_LEN]; 3] {
    for &rc in &ROUND_CONSTANTS[..23] {
        unsafe { round(a, rc) };
        round_scalar_inplace(s, rc);
    }
    let d01 = unsafe { extract_2_digests(&final_round_row0_2x(a)) };
    let d2 = digest_from_words(&final_round_row0_scalar(s));
    [d01[0], d01[1], d2]
}

#[inline]
#[target_feature(enable = "neon,sha3")]
unsafe fn load_pair2(p0: *const u8, p1: *const u8) -> (V, V) {
    unsafe {
        let a = vreinterpretq_u64_u8(vld1q_u8(p0));
        let b = vreinterpretq_u64_u8(vld1q_u8(p1));
        (vzip1q_u64(a, b), vzip2q_u64(a, b))
    }
}

#[inline]
#[target_feature(enable = "neon,sha3")]
unsafe fn xor_full_block_1x(a: &mut [V; LANES], block: &[u8; RATE_BYTES]) {
    unsafe {
        let p = block.as_ptr();
        for pair_idx in 0..8 {
            let q = vreinterpretq_u64_u8(vld1q_u8(p.add(pair_idx * 16)));
            a[2 * pair_idx] = veorq_u64(a[2 * pair_idx], q);
            a[2 * pair_idx + 1] = veorq_u64(a[2 * pair_idx + 1], vextq_u64::<1>(q, q));
        }
        let w16 = u64::from_le_bytes(block[128..136].try_into().expect("last lane"));
        a[16] = veorq_u64(a[16], vdupq_n_u64(w16));
    }
}

#[inline]
#[target_feature(enable = "neon,sha3")]
unsafe fn xor_first_payload_1x(a: &mut [V; LANES], block: &[u8; 104]) {
    unsafe {
        let p = block.as_ptr();
        for pair_idx in 0..6 {
            let q = vreinterpretq_u64_u8(vld1q_u8(p.add(pair_idx * 16)));
            a[4 + 2 * pair_idx] = q;
            a[5 + 2 * pair_idx] = vextq_u64::<1>(q, q);
        }
        let w16 = u64::from_le_bytes(block[96..104].try_into().expect("last lane"));
        a[16] = vdupq_n_u64(w16);
    }
}

#[inline]
#[target_feature(enable = "neon,sha3")]
unsafe fn extract_1_digest(row0: &[V; 4]) -> [u8; OUT_LEN] {
    let mut out = [0u8; OUT_LEN];
    unsafe {
        let lo = vzip1q_u64(row0[0], row0[1]);
        let hi = vzip1q_u64(row0[2], row0[3]);
        vst1q_u8(out.as_mut_ptr(), vreinterpretq_u8_u64(lo));
        vst1q_u8(out.as_mut_ptr().add(16), vreinterpretq_u8_u64(hi));
    }
    out
}

#[target_feature(enable = "neon,sha3")]
pub unsafe fn keccak_f1600(state: &mut [u64; LANES]) {
    const { assert!(ROUND_CONSTANTS.len() == 24) };
    let mut lanes = [vdupq_n_u64(0); LANES];
    for i in 0..LANES {
        lanes[i] = unsafe { vld1q_dup_u64(&state[i]) };
    }
    for &rc in &ROUND_CONSTANTS {
        unsafe { round(&mut lanes, rc) };
    }
    for (word, &lane) in state.iter_mut().zip(lanes.iter()) {
        *word = vgetq_lane_u64::<0>(lane);
    }
}

#[target_feature(enable = "neon,sha3")]
pub unsafe fn absorb_blocks(state: &mut [u64; LANES], blocks: &[[u8; RATE_BYTES]]) {
    const { assert!(ROUND_CONSTANTS.len() == 24 && RATE_BYTES == 136) };
    assert!(!blocks.is_empty());
    let mut lanes = [vdupq_n_u64(0); LANES];
    for i in 0..LANES {
        lanes[i] = unsafe { vld1q_dup_u64(&state[i]) };
    }
    for block in blocks {
        unsafe { xor_full_block_1x(&mut lanes, block) };
        for &rc in &ROUND_CONSTANTS {
            unsafe { round(&mut lanes, rc) };
        }
    }
    for (word, &lane) in state.iter_mut().zip(lanes.iter()) {
        *word = vgetq_lane_u64::<0>(lane);
    }
}

#[target_feature(enable = "neon,sha3")]
pub unsafe fn keccak256_with_key_lanes(key_lanes: &[u64; 4], input: &[u8]) -> [u8; OUT_LEN] {
    const FIRST_PAYLOAD: usize = RATE_BYTES - 32;
    const { assert!(FIRST_PAYLOAD == 104 && ROUND_CONSTANTS.len() == 24) };
    unsafe {
        let mut a = [vdupq_n_u64(0); LANES];
        for i in 0..4 {
            a[i] = vld1q_dup_u64(&key_lanes[i]);
        }
        if input.len() < FIRST_PAYLOAD {
            let mut tail = [0u8; FIRST_PAYLOAD];
            tail[..input.len()].copy_from_slice(input);
            tail[input.len()] ^= 0x01;
            tail[FIRST_PAYLOAD - 1] ^= 0x80;
            xor_first_payload_1x(&mut a, &tail);
            for &rc in &ROUND_CONSTANTS[..23] {
                round(&mut a, rc);
            }
            return extract_1_digest(&final_round_row0_2x(&a));
        }
        let (head, rest) = input.split_first_chunk::<FIRST_PAYLOAD>().expect("first payload fits");
        xor_first_payload_1x(&mut a, head);
        for &rc in &ROUND_CONSTANTS {
            round(&mut a, rc);
        }
        let (blocks, tail) = rest.as_chunks::<RATE_BYTES>();
        for block in blocks {
            xor_full_block_1x(&mut a, block);
            for &rc in &ROUND_CONSTANTS {
                round(&mut a, rc);
            }
        }
        assert!(tail.len() < RATE_BYTES);
        let mut last = [0u8; RATE_BYTES];
        last[..tail.len()].copy_from_slice(tail);
        last[tail.len()] ^= 0x01;
        last[RATE_BYTES - 1] ^= 0x80;
        xor_full_block_1x(&mut a, &last);
        for &rc in &ROUND_CONSTANTS[..23] {
            round(&mut a, rc);
        }
        extract_1_digest(&final_round_row0_2x(&a))
    }
}

#[inline(never)]
#[target_feature(enable = "neon,sha3")]
unsafe fn keccak256_node_pair_3x(key_lanes: &[u64; 4], children: &[[u8; 32]; 6]) -> [[u8; OUT_LEN]; 3] {
    const { assert!(RATE_BYTES == 136 && OUT_LEN == 32) };
    unsafe {
        let mut a = [vdupq_n_u64(0); LANES];
        let mut s = [0u64; LANES];
        for i in 0..4 {
            a[i] = vld1q_dup_u64(&key_lanes[i]);
            s[i] = key_lanes[i];
        }
        (a[4], a[5]) = load_pair2(children[0].as_ptr(), children[2].as_ptr());
        (a[6], a[7]) = load_pair2(children[0].as_ptr().add(16), children[2].as_ptr().add(16));
        (a[8], a[9]) = load_pair2(children[1].as_ptr(), children[3].as_ptr());
        (a[10], a[11]) = load_pair2(children[1].as_ptr().add(16), children[3].as_ptr().add(16));
        a[12] = vdupq_n_u64(0x01);
        a[16] = vdupq_n_u64(0x8000_0000_0000_0000);
        s[4..8].copy_from_slice(&lanes_from_32(&children[4]));
        s[8..12].copy_from_slice(&lanes_from_32(&children[5]));
        s[12] = 0x01;
        s[16] = 0x8000_0000_0000_0000;
        permute_to_3_digests(&mut a, &mut s)
    }
}

#[inline(never)]
#[target_feature(enable = "neon,sha3")]
unsafe fn keccak256_node_pair_2x(key_lanes: &[u64; 4], children: &[[u8; 32]; 4]) -> [[u8; OUT_LEN]; 2] {
    const { assert!(RATE_BYTES == 136 && OUT_LEN == 32) };
    unsafe {
        let mut a = [vdupq_n_u64(0); LANES];
        for i in 0..4 {
            a[i] = vld1q_dup_u64(&key_lanes[i]);
        }
        (a[4], a[5]) = load_pair2(children[0].as_ptr(), children[2].as_ptr());
        (a[6], a[7]) = load_pair2(children[0].as_ptr().add(16), children[2].as_ptr().add(16));
        (a[8], a[9]) = load_pair2(children[1].as_ptr(), children[3].as_ptr());
        (a[10], a[11]) = load_pair2(children[1].as_ptr().add(16), children[3].as_ptr().add(16));
        a[12] = vdupq_n_u64(0x01);
        a[16] = vdupq_n_u64(0x8000_0000_0000_0000);
        permute_to_2_digests(&mut a)
    }
}

#[inline]
#[target_feature(enable = "neon,sha3")]
unsafe fn load_row_2x_32<F: crate::field::Field>(row: &[F], base: usize) -> [V; 4] {
    assert!(F::BYTES == 32 && base + 2 <= row.len());
    let mut raw0 = [0u8; 32];
    let mut raw1 = [0u8; 32];
    row[base].write_bytes(&mut raw0);
    row[base + 1].write_bytes(&mut raw1);
    unsafe {
        let (v0, v1) = load_pair2(raw0.as_ptr(), raw1.as_ptr());
        let (v2, v3) = load_pair2(raw0.as_ptr().add(16), raw1.as_ptr().add(16));
        [v0, v1, v2, v3]
    }
}

#[inline(always)]
fn load_row_1x_32<F: crate::field::Field>(row: &[F], index: usize) -> [u64; 4] {
    assert!(F::BYTES == 32 && index < row.len());
    let mut raw = [0u8; 32];
    row[index].write_bytes(&mut raw);
    lanes_from_32(&raw)
}

#[inline]
#[target_feature(enable = "neon,sha3")]
unsafe fn load_row_2x_16<F: crate::field::Field>(row: &[F], base: usize) -> [V; 2] {
    assert!(F::BYTES == 16 && base + 2 <= row.len());
    let mut raw0 = [0u8; 16];
    let mut raw1 = [0u8; 16];
    row[base].write_bytes(&mut raw0);
    row[base + 1].write_bytes(&mut raw1);
    unsafe {
        let (v0, v1) = load_pair2(raw0.as_ptr(), raw1.as_ptr());
        [v0, v1]
    }
}

#[inline(always)]
fn load_row_1x_16<F: crate::field::Field>(row: &[F], index: usize) -> [u64; 2] {
    assert!(F::BYTES == 16 && index < row.len());
    let mut raw = [0u8; 16];
    row[index].write_bytes(&mut raw);
    [
        u64::from_le_bytes(raw[0..8].try_into().expect("eight bytes")),
        u64::from_le_bytes(raw[8..16].try_into().expect("eight bytes")),
    ]
}

#[inline]
#[target_feature(enable = "neon,sha3")]
unsafe fn xor4_2x(a: &mut [V; LANES], start: usize, v: [V; 4]) {
    assert!(start + 4 <= RATE_LANES);
    a[start] = veorq_u64(a[start], v[0]);
    a[start + 1] = veorq_u64(a[start + 1], v[1]);
    a[start + 2] = veorq_u64(a[start + 2], v[2]);
    a[start + 3] = veorq_u64(a[start + 3], v[3]);
}

#[inline(always)]
fn xor4_1x(s: &mut [u64; LANES], start: usize, v: [u64; 4]) {
    assert!(start + 4 <= RATE_LANES);
    s[start] ^= v[0];
    s[start + 1] ^= v[1];
    s[start + 2] ^= v[2];
    s[start + 3] ^= v[3];
}

#[inline]
#[target_feature(enable = "neon,sha3")]
unsafe fn xor2_2x(a: &mut [V; LANES], start: usize, v: [V; 2]) {
    assert!(start + 2 <= RATE_LANES);
    a[start] = veorq_u64(a[start], v[0]);
    a[start + 1] = veorq_u64(a[start + 1], v[1]);
}

#[inline]
#[target_feature(enable = "neon,sha3")]
unsafe fn absorb_f32_blocks_2x<F: crate::field::Field>(
    a: &mut [V; LANES],
    rows: &[Vec<F>],
    base: usize,
) -> (usize, usize) {
    assert!(rows.len() >= 3);
    unsafe {
        for (i, row) in rows.iter().enumerate().take(3) {
            a[5 + 4 * i..9 + 4 * i].copy_from_slice(&load_row_2x_32(row, base));
        }
        permute_2x(a);
        let mut idx = 3usize;
        let mut phase = 0usize;
        let mut carry = [vdupq_n_u64(0); 3];
        for _ in 0..(rows.len() / 4 + 2) {
            let carry_len = (4 - phase) & 3;
            for i in 0..carry_len {
                a[i] = veorq_u64(a[i], carry[i]);
            }
            if idx + 4 + usize::from(phase == 0) > rows.len() {
                return (idx, carry_len);
            }
            let full_rows = if phase == 0 || phase == 3 { 4 } else { 3 };
            for i in 0..full_rows {
                xor4_2x(a, carry_len + 4 * i, load_row_2x_32(&rows[idx + i], base));
            }
            if phase != 3 {
                let rv = load_row_2x_32(&rows[idx + full_rows], base);
                let take = phase + 1;
                for j in 0..take {
                    a[RATE_LANES - take + j] = veorq_u64(a[RATE_LANES - take + j], rv[j]);
                }
                let carry_rem = 4 - take;
                carry[..carry_rem].copy_from_slice(&rv[take..]);
                idx += full_rows + 1;
            } else {
                idx += 4;
            }
            permute_2x(a);
            phase = (phase + 1) & 3;
        }
        unreachable!("bounded loop finishes all rows")
    }
}

#[inline(never)]
#[target_feature(enable = "neon,sha3")]
unsafe fn hash_rows_2x_f32<F: crate::field::Field>(
    key_lanes: &[u64; 4],
    rows: &[Vec<F>],
    start: usize,
    out: &mut [[[u8; OUT_LEN]; 2]],
) {
    assert!(F::BYTES == 32 && !rows.is_empty());
    assert!(start + out.len() * 2 <= rows[0].len());
    unsafe {
        for (group, dst) in out.iter_mut().enumerate() {
            let base = start + group * 2;
            let mut a = [vdupq_n_u64(0); LANES];
            for i in 0..4 {
                a[i] = vld1q_dup_u64(&key_lanes[i]);
            }
            a[4] = pair(base as u64, (base + 1) as u64);
            let (idx, mut pos) =
                if rows.len() >= 3 { absorb_f32_blocks_2x(&mut a, rows, base) } else { (0, 5) };
            for row in &rows[idx..] {
                xor4_2x(&mut a, pos, load_row_2x_32(row, base));
                pos += 4;
            }
            a[pos] = veorq_u64(a[pos], vdupq_n_u64(0x01));
            a[RATE_LANES - 1] = veorq_u64(a[RATE_LANES - 1], vdupq_n_u64(0x8000_0000_0000_0000));
            *dst = permute_to_2_digests(&mut a);
        }
    }
}

#[inline]
#[target_feature(enable = "neon,sha3")]
unsafe fn absorb_f16_blocks_2x<F: crate::field::Field>(
    a: &mut [V; LANES],
    rows: &[Vec<F>],
    base: usize,
) -> (usize, usize) {
    assert!(rows.len() >= 6);
    unsafe {
        for (i, row) in rows.iter().enumerate().take(6) {
            let rv = load_row_2x_16(row, base);
            a[5 + 2 * i] = rv[0];
            a[6 + 2 * i] = rv[1];
        }
        permute_2x(a);
        let mut idx = 6usize;
        let mut phase = 0usize;
        let mut carry = vdupq_n_u64(0);
        for _ in 0..(rows.len() / 8 + 2) {
            if phase == 1 {
                a[0] = veorq_u64(a[0], carry);
            }
            let need = 9 - phase;
            if idx + need > rows.len() {
                return (idx, phase);
            }
            for i in 0..8 {
                xor2_2x(a, phase + 2 * i, load_row_2x_16(&rows[idx + i], base));
            }
            if phase == 0 {
                let rv = load_row_2x_16(&rows[idx + 8], base);
                a[16] = veorq_u64(a[16], rv[0]);
                carry = rv[1];
            }
            idx += need;
            permute_2x(a);
            phase ^= 1;
        }
        unreachable!("bounded loop finishes all rows")
    }
}

#[inline(never)]
#[target_feature(enable = "neon,sha3")]
unsafe fn hash_rows_2x_f16<F: crate::field::Field>(
    key_lanes: &[u64; 4],
    rows: &[Vec<F>],
    start: usize,
    out: &mut [[[u8; OUT_LEN]; 2]],
) {
    assert!(F::BYTES == 16 && !rows.is_empty());
    assert!(start + out.len() * 2 <= rows[0].len());
    unsafe {
        for (group, dst) in out.iter_mut().enumerate() {
            let base = start + group * 2;
            let mut a = [vdupq_n_u64(0); LANES];
            for i in 0..4 {
                a[i] = vld1q_dup_u64(&key_lanes[i]);
            }
            a[4] = pair(base as u64, (base + 1) as u64);
            let (idx, mut pos) =
                if rows.len() >= 6 { absorb_f16_blocks_2x(&mut a, rows, base) } else { (0, 5) };
            for row in &rows[idx..] {
                xor2_2x(&mut a, pos, load_row_2x_16(row, base));
                pos += 2;
            }
            a[pos] = veorq_u64(a[pos], vdupq_n_u64(0x01));
            a[RATE_LANES - 1] = veorq_u64(a[RATE_LANES - 1], vdupq_n_u64(0x8000_0000_0000_0000));
            *dst = permute_to_2_digests(&mut a);
        }
    }
}

#[target_feature(enable = "neon,sha3")]
pub unsafe fn hash_rows_2x_direct<F: crate::field::Field>(
    key_lanes: &[u64; 4],
    rows: &[Vec<F>],
    start: usize,
    out: &mut [[[u8; OUT_LEN]; 2]],
) {
    assert!(F::BYTES == 16 || F::BYTES == 32);
    assert!(!rows.is_empty());
    unsafe {
        if F::BYTES == 32 {
            hash_rows_2x_f32(key_lanes, rows, start, out);
        } else {
            hash_rows_2x_f16(key_lanes, rows, start, out);
        }
    }
}

#[inline]
#[target_feature(enable = "neon,sha3")]
unsafe fn absorb_f32_blocks_3x<F: crate::field::Field>(
    a: &mut [V; LANES],
    s: &mut [u64; LANES],
    rows: &[Vec<F>],
    base: usize,
) -> (usize, usize) {
    assert!(rows.len() >= 3);
    unsafe {
        for (i, row) in rows.iter().enumerate().take(3) {
            a[5 + 4 * i..9 + 4 * i].copy_from_slice(&load_row_2x_32(row, base));
            s[5 + 4 * i..9 + 4 * i].copy_from_slice(&load_row_1x_32(row, base + 2));
        }
        permute_3x(a, s);
        let mut idx = 3usize;
        let mut phase = 0usize;
        let mut carry_v = [vdupq_n_u64(0); 3];
        let mut carry_s = [0u64; 3];
        for _ in 0..(rows.len() / 4 + 2) {
            let carry_len = (4 - phase) & 3;
            for i in 0..carry_len {
                a[i] = veorq_u64(a[i], carry_v[i]);
                s[i] ^= carry_s[i];
            }
            if idx + 4 + usize::from(phase == 0) > rows.len() {
                return (idx, carry_len);
            }
            let full_rows = if phase == 0 || phase == 3 { 4 } else { 3 };
            for i in 0..full_rows {
                xor4_2x(a, carry_len + 4 * i, load_row_2x_32(&rows[idx + i], base));
                xor4_1x(s, carry_len + 4 * i, load_row_1x_32(&rows[idx + i], base + 2));
            }
            if phase != 3 {
                let rv = load_row_2x_32(&rows[idx + full_rows], base);
                let rs = load_row_1x_32(&rows[idx + full_rows], base + 2);
                let take = phase + 1;
                for j in 0..take {
                    a[RATE_LANES - take + j] = veorq_u64(a[RATE_LANES - take + j], rv[j]);
                    s[RATE_LANES - take + j] ^= rs[j];
                }
                let carry_rem = 4 - take;
                carry_v[..carry_rem].copy_from_slice(&rv[take..]);
                carry_s[..carry_rem].copy_from_slice(&rs[take..]);
                idx += full_rows + 1;
            } else {
                idx += 4;
            }
            permute_3x(a, s);
            phase = (phase + 1) & 3;
        }
        unreachable!("bounded loop finishes all rows")
    }
}

#[inline(never)]
#[target_feature(enable = "neon,sha3")]
unsafe fn hash_rows_3x_f32<F: crate::field::Field>(
    key_lanes: &[u64; 4],
    rows: &[Vec<F>],
    start: usize,
    out: &mut [[[u8; OUT_LEN]; 3]],
) {
    assert!(F::BYTES == 32 && !rows.is_empty());
    assert!(start + out.len() * 3 <= rows[0].len());
    unsafe {
        for (group, dst) in out.iter_mut().enumerate() {
            let base = start + group * 3;
            let mut a = [vdupq_n_u64(0); LANES];
            let mut s = [0u64; LANES];
            for i in 0..4 {
                a[i] = vld1q_dup_u64(&key_lanes[i]);
                s[i] = key_lanes[i];
            }
            a[4] = pair(base as u64, (base + 1) as u64);
            s[4] = (base + 2) as u64;
            let (idx, mut pos) =
                if rows.len() >= 3 { absorb_f32_blocks_3x(&mut a, &mut s, rows, base) } else { (0, 5) };
            for row in &rows[idx..] {
                xor4_2x(&mut a, pos, load_row_2x_32(row, base));
                xor4_1x(&mut s, pos, load_row_1x_32(row, base + 2));
                pos += 4;
            }
            a[pos] = veorq_u64(a[pos], vdupq_n_u64(0x01));
            a[RATE_LANES - 1] = veorq_u64(a[RATE_LANES - 1], vdupq_n_u64(0x8000_0000_0000_0000));
            s[pos] ^= 0x01;
            s[RATE_LANES - 1] ^= 0x8000_0000_0000_0000;
            *dst = permute_to_3_digests(&mut a, &mut s);
        }
    }
}

#[inline]
#[target_feature(enable = "neon,sha3")]
unsafe fn absorb_f16_blocks_3x<F: crate::field::Field>(
    a: &mut [V; LANES],
    s: &mut [u64; LANES],
    rows: &[Vec<F>],
    base: usize,
) -> (usize, usize) {
    assert!(rows.len() >= 6);
    unsafe {
        for (i, row) in rows.iter().enumerate().take(6) {
            let rv = load_row_2x_16(row, base);
            let rs = load_row_1x_16(row, base + 2);
            a[5 + 2 * i] = rv[0];
            a[6 + 2 * i] = rv[1];
            s[5 + 2 * i] = rs[0];
            s[6 + 2 * i] = rs[1];
        }
        permute_3x(a, s);
        let mut idx = 6usize;
        let mut phase = 0usize;
        let mut carry_v = vdupq_n_u64(0);
        let mut carry_s = 0u64;
        for _ in 0..(rows.len() / 8 + 2) {
            if phase == 1 {
                a[0] = veorq_u64(a[0], carry_v);
                s[0] ^= carry_s;
            }
            let need = 9 - phase;
            if idx + need > rows.len() {
                return (idx, phase);
            }
            for i in 0..8 {
                let rv = load_row_2x_16(&rows[idx + i], base);
                let rs = load_row_1x_16(&rows[idx + i], base + 2);
                xor2_2x(a, phase + 2 * i, rv);
                s[phase + 2 * i] ^= rs[0];
                s[phase + 2 * i + 1] ^= rs[1];
            }
            if phase == 0 {
                let rv = load_row_2x_16(&rows[idx + 8], base);
                let rs = load_row_1x_16(&rows[idx + 8], base + 2);
                a[16] = veorq_u64(a[16], rv[0]);
                s[16] ^= rs[0];
                carry_v = rv[1];
                carry_s = rs[1];
            }
            idx += need;
            permute_3x(a, s);
            phase ^= 1;
        }
        unreachable!("bounded loop finishes all rows")
    }
}

#[inline(never)]
#[target_feature(enable = "neon,sha3")]
unsafe fn hash_rows_3x_f16<F: crate::field::Field>(
    key_lanes: &[u64; 4],
    rows: &[Vec<F>],
    start: usize,
    out: &mut [[[u8; OUT_LEN]; 3]],
) {
    assert!(F::BYTES == 16 && !rows.is_empty());
    assert!(start + out.len() * 3 <= rows[0].len());
    unsafe {
        for (group, dst) in out.iter_mut().enumerate() {
            let base = start + group * 3;
            let mut a = [vdupq_n_u64(0); LANES];
            let mut s = [0u64; LANES];
            for i in 0..4 {
                a[i] = vld1q_dup_u64(&key_lanes[i]);
                s[i] = key_lanes[i];
            }
            a[4] = pair(base as u64, (base + 1) as u64);
            s[4] = (base + 2) as u64;
            let (idx, mut pos) =
                if rows.len() >= 6 { absorb_f16_blocks_3x(&mut a, &mut s, rows, base) } else { (0, 5) };
            for row in &rows[idx..] {
                let rv = load_row_2x_16(row, base);
                let rs = load_row_1x_16(row, base + 2);
                xor2_2x(&mut a, pos, rv);
                s[pos] ^= rs[0];
                s[pos + 1] ^= rs[1];
                pos += 2;
            }
            a[pos] = veorq_u64(a[pos], vdupq_n_u64(0x01));
            a[RATE_LANES - 1] = veorq_u64(a[RATE_LANES - 1], vdupq_n_u64(0x8000_0000_0000_0000));
            s[pos] ^= 0x01;
            s[RATE_LANES - 1] ^= 0x8000_0000_0000_0000;
            *dst = permute_to_3_digests(&mut a, &mut s);
        }
    }
}

#[target_feature(enable = "neon,sha3")]
pub unsafe fn hash_rows_3x_direct<F: crate::field::Field>(
    key_lanes: &[u64; 4],
    rows: &[Vec<F>],
    start: usize,
    out: &mut [[[u8; OUT_LEN]; 3]],
) {
    assert!(F::BYTES == 16 || F::BYTES == 32);
    assert!(!rows.is_empty());
    unsafe {
        if F::BYTES == 32 {
            hash_rows_3x_f32(key_lanes, rows, start, out);
        } else {
            hash_rows_3x_f16(key_lanes, rows, start, out);
        }
    }
}

#[inline]
#[target_feature(enable = "neon,sha3")]
unsafe fn xor_full_block_2x(a: &mut [V; LANES], b0: &[u8; RATE_BYTES], b1: &[u8; RATE_BYTES]) {
    unsafe {
        let p0 = b0.as_ptr();
        let p1 = b1.as_ptr();
        for pair_idx in 0..8 {
            let off = pair_idx * 16;
            let (v0, v1) = load_pair2(p0.add(off), p1.add(off));
            a[2 * pair_idx] = veorq_u64(a[2 * pair_idx], v0);
            a[2 * pair_idx + 1] = veorq_u64(a[2 * pair_idx + 1], v1);
        }
        let w0 = u64::from_le_bytes(b0[128..136].try_into().expect("last lane"));
        let w1 = u64::from_le_bytes(b1[128..136].try_into().expect("last lane"));
        a[16] = veorq_u64(a[16], pair(w0, w1));
    }
}

#[inline]
#[target_feature(enable = "neon,sha3")]
unsafe fn load_first_payload_2x(a: &mut [V; LANES], b0: &[u8; 104], b1: &[u8; 104]) {
    unsafe {
        let p0 = b0.as_ptr();
        let p1 = b1.as_ptr();
        for pair_idx in 0..6 {
            let off = pair_idx * 16;
            (a[4 + 2 * pair_idx], a[5 + 2 * pair_idx]) = load_pair2(p0.add(off), p1.add(off));
        }
        let w0 = u64::from_le_bytes(b0[96..104].try_into().expect("last lane"));
        let w1 = u64::from_le_bytes(b1[96..104].try_into().expect("last lane"));
        a[16] = pair(w0, w1);
    }
}

#[inline(never)]
#[target_feature(enable = "neon,sha3")]
unsafe fn keccak256_domain_2x(key_lanes: &[u64; 4], in0: &[u8], in1: &[u8]) -> [[u8; OUT_LEN]; 2] {
    assert!(in0.len() == in1.len());
    const FIRST_PAYLOAD: usize = RATE_BYTES - 32;
    const { assert!(FIRST_PAYLOAD == 104) };
    unsafe {
        let mut a = [vdupq_n_u64(0); LANES];
        for i in 0..4 {
            a[i] = vld1q_dup_u64(&key_lanes[i]);
        }
        if in0.len() < FIRST_PAYLOAD {
            let (mut p0, mut p1) = ([0u8; FIRST_PAYLOAD], [0u8; FIRST_PAYLOAD]);
            p0[..in0.len()].copy_from_slice(in0);
            p1[..in1.len()].copy_from_slice(in1);
            p0[in0.len()] ^= 0x01;
            p1[in1.len()] ^= 0x01;
            p0[FIRST_PAYLOAD - 1] ^= 0x80;
            p1[FIRST_PAYLOAD - 1] ^= 0x80;
            load_first_payload_2x(&mut a, &p0, &p1);
            return permute_to_2_digests(&mut a);
        }
        let (h0, mut r0) = in0.split_first_chunk::<FIRST_PAYLOAD>().expect("first payload");
        let (h1, mut r1) = in1.split_first_chunk::<FIRST_PAYLOAD>().expect("first payload");
        load_first_payload_2x(&mut a, h0, h1);
        permute_2x(&mut a);
        while let (Some((b0, t0)), Some((b1, t1))) =
            (r0.split_first_chunk::<RATE_BYTES>(), r1.split_first_chunk::<RATE_BYTES>())
        {
            xor_full_block_2x(&mut a, b0, b1);
            permute_2x(&mut a);
            r0 = t0;
            r1 = t1;
        }
        assert!(r0.len() < RATE_BYTES);
        let (mut b0, mut b1) = ([0u8; RATE_BYTES], [0u8; RATE_BYTES]);
        b0[..r0.len()].copy_from_slice(r0);
        b1[..r1.len()].copy_from_slice(r1);
        b0[r0.len()] ^= 0x01;
        b1[r1.len()] ^= 0x01;
        b0[RATE_BYTES - 1] ^= 0x80;
        b1[RATE_BYTES - 1] ^= 0x80;
        xor_full_block_2x(&mut a, &b0, &b1);
        permute_to_2_digests(&mut a)
    }
}

#[inline(always)]
fn xor_full_block_1x_scalar(s: &mut [u64; LANES], block: &[u8; RATE_BYTES]) {
    for (lane, bytes) in s[..RATE_LANES].iter_mut().zip(block.as_chunks::<8>().0) {
        *lane ^= u64::from_le_bytes(*bytes);
    }
}

#[inline(always)]
fn load_first_payload_1x_scalar(s: &mut [u64; LANES], block: &[u8; 104]) {
    for (lane, bytes) in s[4..RATE_LANES].iter_mut().zip(block.as_chunks::<8>().0) {
        *lane = u64::from_le_bytes(*bytes);
    }
}

#[inline(never)]
#[target_feature(enable = "neon,sha3")]
unsafe fn keccak256_domain_3x(
    key_lanes: &[u64; 4],
    in0: &[u8],
    in1: &[u8],
    in2: &[u8],
) -> [[u8; OUT_LEN]; 3] {
    assert!(in0.len() == in1.len() && in0.len() == in2.len());
    const FIRST_PAYLOAD: usize = RATE_BYTES - 32;
    const { assert!(FIRST_PAYLOAD == 104) };
    unsafe {
        let mut a = [vdupq_n_u64(0); LANES];
        let mut s = [0u64; LANES];
        for i in 0..4 {
            a[i] = vld1q_dup_u64(&key_lanes[i]);
            s[i] = key_lanes[i];
        }
        if in0.len() < FIRST_PAYLOAD {
            let (mut p0, mut p1, mut p2) = ([0u8; FIRST_PAYLOAD], [0u8; FIRST_PAYLOAD], [0u8; FIRST_PAYLOAD]);
            p0[..in0.len()].copy_from_slice(in0);
            p1[..in1.len()].copy_from_slice(in1);
            p2[..in2.len()].copy_from_slice(in2);
            p0[in0.len()] ^= 0x01;
            p1[in1.len()] ^= 0x01;
            p2[in2.len()] ^= 0x01;
            p0[FIRST_PAYLOAD - 1] ^= 0x80;
            p1[FIRST_PAYLOAD - 1] ^= 0x80;
            p2[FIRST_PAYLOAD - 1] ^= 0x80;
            load_first_payload_2x(&mut a, &p0, &p1);
            load_first_payload_1x_scalar(&mut s, &p2);
            return permute_to_3_digests(&mut a, &mut s);
        }
        let (h0, mut r0) = in0.split_first_chunk::<FIRST_PAYLOAD>().expect("first payload");
        let (h1, mut r1) = in1.split_first_chunk::<FIRST_PAYLOAD>().expect("first payload");
        let (h2, mut r2) = in2.split_first_chunk::<FIRST_PAYLOAD>().expect("first payload");
        load_first_payload_2x(&mut a, h0, h1);
        load_first_payload_1x_scalar(&mut s, h2);
        permute_3x(&mut a, &mut s);
        while let (Some((b0, t0)), Some((b1, t1)), Some((b2, t2))) = (
            r0.split_first_chunk::<RATE_BYTES>(),
            r1.split_first_chunk::<RATE_BYTES>(),
            r2.split_first_chunk::<RATE_BYTES>(),
        ) {
            xor_full_block_2x(&mut a, b0, b1);
            xor_full_block_1x_scalar(&mut s, b2);
            permute_3x(&mut a, &mut s);
            r0 = t0;
            r1 = t1;
            r2 = t2;
        }
        assert!(r0.len() < RATE_BYTES);
        let (mut b0, mut b1, mut b2) = ([0u8; RATE_BYTES], [0u8; RATE_BYTES], [0u8; RATE_BYTES]);
        b0[..r0.len()].copy_from_slice(r0);
        b1[..r1.len()].copy_from_slice(r1);
        b2[..r2.len()].copy_from_slice(r2);
        b0[r0.len()] ^= 0x01;
        b1[r1.len()] ^= 0x01;
        b2[r2.len()] ^= 0x01;
        b0[RATE_BYTES - 1] ^= 0x80;
        b1[RATE_BYTES - 1] ^= 0x80;
        b2[RATE_BYTES - 1] ^= 0x80;
        xor_full_block_2x(&mut a, &b0, &b1);
        xor_full_block_1x_scalar(&mut s, &b2);
        permute_to_3_digests(&mut a, &mut s)
    }
}

pub(crate) unsafe fn node_pairs(key_lanes: &[u64; 4], children: &[Digest], out: &mut [Digest]) -> usize {
    assert!(out.len() == children.len().div_ceil(2));
    let (c3, rem3) = children.as_chunks::<6>();
    let (o3, o_rem3) = out.split_at_mut(c3.len() * 3);
    for (grp, dst) in c3.iter().zip(o3.as_chunks_mut::<3>().0.iter_mut()) {
        *dst = unsafe { keccak256_node_pair_3x(key_lanes, grp) };
    }
    let (c2, _) = rem3.as_chunks::<4>();
    let (o2, _) = o_rem3.split_at_mut(c2.len() * 2);
    for (grp, dst) in c2.iter().zip(o2.as_chunks_mut::<2>().0.iter_mut()) {
        *dst = unsafe { keccak256_node_pair_2x(key_lanes, grp) };
    }
    let done = c3.len() * 3 + c2.len() * 2;
    assert!(done <= children.len() / 2);
    done
}

pub(crate) unsafe fn hash_batch(
    key_lanes: &[u64; 4],
    inputs: &[u8],
    input_len: usize,
    out: &mut [Digest],
) -> usize {
    assert!(inputs.len() == input_len * out.len());
    let (o3, o_rem3) = out.as_chunks_mut::<3>();
    let mut offset = 0;
    for dst in o3.iter_mut() {
        let s0 = &inputs[offset..offset + input_len];
        let s1 = &inputs[offset + input_len..offset + 2 * input_len];
        let s2 = &inputs[offset + 2 * input_len..offset + 3 * input_len];
        *dst = unsafe { keccak256_domain_3x(key_lanes, s0, s1, s2) };
        offset += 3 * input_len;
    }
    let (o2, _) = o_rem3.as_chunks_mut::<2>();
    for dst in o2.iter_mut() {
        let s0 = &inputs[offset..offset + input_len];
        let s1 = &inputs[offset + input_len..offset + 2 * input_len];
        *dst = unsafe { keccak256_domain_2x(key_lanes, s0, s1) };
        offset += 2 * input_len;
    }
    let done = o3.len() * 3 + o2.len() * 2;
    assert!(done <= out.len() && offset == done * input_len);
    done
}

struct PowPrep {
    bs: [u64; LANES],
    bv: [V; LANES],
    d2_s: u64,
    d3_s: u64,
    d4_s: u64,
    a2_s: u64,
    a4_s: u64,
    a7_s: u64,
    d2_v: V,
    d3_v: V,
    d4_v: V,
    a2_v: V,
    a4_v: V,
    a7_v: V,
    one_v: V,
}

#[target_feature(enable = "neon,sha3")]
unsafe fn build_pow_prep(key_lanes: &[u64; 4], seed_lanes: &[u64; 4]) -> PowPrep {
    let (a0, a1, a2, a3) = (key_lanes[0], key_lanes[1], key_lanes[2], key_lanes[3]);
    let (a4, a5, a6, a7) = (seed_lanes[0], seed_lanes[1], seed_lanes[2], seed_lanes[3]);
    let a16 = 0x8000_0000_0000_0000u64;
    let c0 = a0 ^ a5;
    let c1 = a1 ^ a6 ^ a16;
    let c2 = a2 ^ a7;
    let c3 = a3;
    let c4 = a4 ^ 1;
    let d0 = c4 ^ c1.rotate_left(1);
    let d1 = c0 ^ c2.rotate_left(1);
    let d2_s = c1 ^ c3.rotate_left(1);
    let d3_s = c2 ^ c4.rotate_left(1);
    let d4_s = c3 ^ c0.rotate_left(1);
    let bs = [
        a0 ^ d0,
        (a6 ^ d1).rotate_left(44),
        0,
        d3_s.rotate_left(21),
        0,
        (a3 ^ d3_s).rotate_left(28),
        0,
        d0.rotate_left(3),
        (a16 ^ d1).rotate_left(45),
        0,
        (a1 ^ d1).rotate_left(1),
        0,
        d3_s.rotate_left(25),
        0,
        d0.rotate_left(18),
        0,
        (a5 ^ d0).rotate_left(36),
        d1.rotate_left(10),
        0,
        d3_s.rotate_left(56),
        0,
        0,
        0,
        d0.rotate_left(41),
        d1.rotate_left(2),
    ];
    let mut bv = [vdupq_n_u64(0); LANES];
    for i in 0..LANES {
        bv[i] = vdupq_n_u64(bs[i]);
    }
    PowPrep {
        bs,
        bv,
        d2_s,
        d3_s,
        d4_s,
        a2_s: a2,
        a4_s: a4,
        a7_s: a7,
        d2_v: vdupq_n_u64(d2_s),
        d3_v: vdupq_n_u64(d3_s),
        d4_v: vdupq_n_u64(d4_s),
        a2_v: vdupq_n_u64(a2),
        a4_v: vdupq_n_u64(a4),
        a7_v: vdupq_n_u64(a7),
        one_v: vdupq_n_u64(1),
    }
}

#[inline]
#[target_feature(enable = "neon,sha3")]
unsafe fn pow_r0_2x(p: &PowPrep, nv: V, zero: V, rc0: V) -> [V; LANES] {
    let d2 = vrax1q_u64(p.d2_v, nv);
    let d4 = veorq_u64(p.d4_v, nv);
    let mut b = p.bv;
    b[2] = vxarq_u64::<21>(zero, d2);
    b[4] = vxarq_u64::<50>(zero, d4);
    b[6] = vxarq_u64::<44>(p.one_v, d4);
    b[9] = vxarq_u64::<3>(zero, d2);
    b[11] = vxarq_u64::<58>(p.a7_v, d2);
    b[13] = vxarq_u64::<56>(zero, d4);
    b[15] = vxarq_u64::<37>(p.a4_v, d4);
    b[18] = vxarq_u64::<49>(zero, d2);
    b[20] = vxarq_u64::<2>(p.a2_v, d2);
    b[21] = vxarq_u64::<9>(nv, p.d3_v);
    b[22] = vxarq_u64::<25>(zero, d4);
    let mut a = [zero; LANES];
    for y in 0..5 {
        for x in 0..5 {
            a[5 * y + x] = vbcaxq_u64(b[5 * y + x], b[5 * y + (x + 2) % 5], b[5 * y + (x + 1) % 5]);
        }
    }
    a[0] = veorq_u64(a[0], rc0);
    a
}

#[inline(always)]
fn pow_r0_1x(p: &PowPrep, ns: u64) -> [u64; LANES] {
    let d2 = p.d2_s ^ ns.rotate_left(1);
    let d4 = p.d4_s ^ ns;
    let mut b = p.bs;
    b[2] = d2.rotate_left(43);
    b[4] = d4.rotate_left(14);
    b[6] = (1 ^ d4).rotate_left(20);
    b[9] = d2.rotate_left(61);
    b[11] = (p.a7_s ^ d2).rotate_left(6);
    b[13] = d4.rotate_left(8);
    b[15] = (p.a4_s ^ d4).rotate_left(27);
    b[18] = d2.rotate_left(15);
    b[20] = (p.a2_s ^ d2).rotate_left(62);
    b[21] = (ns ^ p.d3_s).rotate_left(55);
    b[22] = d4.rotate_left(39);
    let mut s = [0u64; LANES];
    for y in 0..5 {
        for x in 0..5 {
            s[5 * y + x] = b[5 * y + x] ^ (!b[5 * y + (x + 1) % 5] & b[5 * y + (x + 2) % 5]);
        }
    }
    s[0] ^= ROUND_CONSTANTS[0];
    s
}

#[inline(never)]
#[target_feature(enable = "neon,sha3")]
pub unsafe fn find_pow_nonce_3x(
    key_lanes: &[u64; 4],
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
    let seed_lanes = lanes_from_32(seed);
    let mask_be = if bits == 64 { !0u64 } else { !0u64 << (64 - bits) };
    let mask_le = mask_be.swap_bytes();
    let triples = count / 3;
    unsafe {
        let prep = build_pow_prep(key_lanes, &seed_lanes);
        let zero = vdupq_n_u64(0);
        let rc0 = vdupq_n_u64(ROUND_CONSTANTS[0]);
        let mask_v = vdupq_n_u64(mask_le);
        let step_v = vdupq_n_u64(3);
        let mut nv = pair(start, start.wrapping_add(1));
        let mut ns = start.wrapping_add(2);
        for step in 0..triples {
            let mut a = pow_r0_2x(&prep, nv, zero, rc0);
            let mut s = pow_r0_1x(&prep, ns);
            for &rc in &ROUND_CONSTANTS[1..23] {
                round(&mut a, rc);
                round_scalar_inplace(&mut s, rc);
            }
            let a0 = vandq_u64(final_round_lane0_2x(&a), mask_v);
            let s0 = final_round_lane0_scalar(&s) & mask_le;
            if vgetq_lane_u64::<0>(a0) == 0 {
                return Some(start + (step as u64) * 3);
            }
            if vgetq_lane_u64::<1>(a0) == 0 {
                return Some(start + (step as u64) * 3 + 1);
            }
            if s0 == 0 {
                return Some(start + (step as u64) * 3 + 2);
            }
            nv = vaddq_u64(nv, step_v);
            ns = ns.wrapping_add(3);
        }
    }
    for offset in (triples * 3)..count {
        let nonce = start + offset as u64;
        if portable::pow_bits(key_lanes, seed, nonce, portable::keccak_f1600) >= bits {
            return Some(nonce);
        }
    }
    None
}
