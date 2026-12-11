use super::portable::{self, LANES, OUT_LEN, RATE_BYTES, RATE_LANES, ROUND_CONSTANTS};
use crate::arch::Isa;
use crate::hash::Digest;
use std::arch::wasm32::*;

const WAYS: usize = 3;
const KEY_LANES: usize = 4;
const FIRST_PAYLOAD_BYTES: usize = RATE_BYTES - 8 * KEY_LANES;
const PAD_FIRST: u64 = 0x01;
const PAD_LAST: u64 = 0x80 << 56;
const POW_FILTER_BITS_MAX: u32 = 32;
const _: () = assert!(FIRST_PAYLOAD_BYTES == 104 && OUT_LEN == 8 * KEY_LANES && RATE_LANES == 17);
const _: () = assert!(ROUND_CONSTANTS.len() == 24 && LANES == 25 && size_of::<v128>() == 16);

#[inline(always)]
fn rol(x: v128, left_bits: u32) -> v128 {
    v128_or(u64x2_shl(x, left_bits), u64x2_shr(x, 64 - left_bits))
}

#[inline(always)]
fn xor5(a: v128, b: v128, c: v128, d: v128, e: v128) -> v128 {
    v128_xor(v128_xor(v128_xor(a, b), v128_xor(c, d)), e)
}

#[inline(always)]
fn chi(a: v128, b: v128, c: v128) -> v128 {
    v128_xor(a, v128_andnot(c, b))
}

#[inline(always)]
fn round_pair(a: &mut [v128; LANES], round_constant: u64) {
    let c0 = xor5(a[0], a[5], a[10], a[15], a[20]);
    let c1 = xor5(a[1], a[6], a[11], a[16], a[21]);
    let c2 = xor5(a[2], a[7], a[12], a[17], a[22]);
    let c3 = xor5(a[3], a[8], a[13], a[18], a[23]);
    let c4 = xor5(a[4], a[9], a[14], a[19], a[24]);
    let d0 = v128_xor(c4, rol(c1, 1));
    let d1 = v128_xor(c0, rol(c2, 1));
    let d2 = v128_xor(c1, rol(c3, 1));
    let d3 = v128_xor(c2, rol(c4, 1));
    let d4 = v128_xor(c3, rol(c0, 1));
    let b = [
        v128_xor(a[0], d0),
        rol(v128_xor(a[6], d1), 44),
        rol(v128_xor(a[12], d2), 43),
        rol(v128_xor(a[18], d3), 21),
        rol(v128_xor(a[24], d4), 14),
        rol(v128_xor(a[3], d3), 28),
        rol(v128_xor(a[9], d4), 20),
        rol(v128_xor(a[10], d0), 3),
        rol(v128_xor(a[16], d1), 45),
        rol(v128_xor(a[22], d2), 61),
        rol(v128_xor(a[1], d1), 1),
        rol(v128_xor(a[7], d2), 6),
        rol(v128_xor(a[13], d3), 25),
        rol(v128_xor(a[19], d4), 8),
        rol(v128_xor(a[20], d0), 18),
        rol(v128_xor(a[4], d4), 27),
        rol(v128_xor(a[5], d0), 36),
        rol(v128_xor(a[11], d1), 10),
        rol(v128_xor(a[17], d2), 15),
        rol(v128_xor(a[23], d3), 56),
        rol(v128_xor(a[2], d2), 62),
        rol(v128_xor(a[8], d3), 55),
        rol(v128_xor(a[14], d4), 39),
        rol(v128_xor(a[15], d0), 41),
        rol(v128_xor(a[21], d1), 2),
    ];
    for row in 0..5 {
        let y = 5 * row;
        a[y] = chi(b[y], b[y + 1], b[y + 2]);
        a[y + 1] = chi(b[y + 1], b[y + 2], b[y + 3]);
        a[y + 2] = chi(b[y + 2], b[y + 3], b[y + 4]);
        a[y + 3] = chi(b[y + 3], b[y + 4], b[y]);
        a[y + 4] = chi(b[y + 4], b[y], b[y + 1]);
    }
    a[0] = v128_xor(a[0], u64x2_splat(round_constant));
}

#[inline(always)]
fn permute_3x(pair: &mut [v128; LANES], single: &mut [u64; LANES]) {
    for &round_constant in &ROUND_CONSTANTS {
        round_pair(pair, round_constant);
        portable::round_scalar_inplace(single, round_constant);
    }
}

#[inline(always)]
fn set_lane(pair: &mut [v128; LANES], single: &mut [u64; LANES], lane: usize, value: u64) {
    pair[lane] = u64x2_splat(value);
    single[lane] = value;
}

#[inline(always)]
fn keyed_states(key_lanes: &[u64; KEY_LANES]) -> ([v128; LANES], [u64; LANES]) {
    let (mut pair, mut single) = ([u64x2_splat(0); LANES], [0u64; LANES]);
    for (lane, &key) in key_lanes.iter().enumerate() {
        set_lane(&mut pair, &mut single, lane, key);
    }
    (pair, single)
}

#[inline(always)]
fn absorb_lanes(
    pair: &mut [v128; LANES],
    single: &mut [u64; LANES],
    lane_start: usize,
    inputs: [&[u8]; WAYS],
) {
    let lane_end = lane_start + inputs[0].len() / 8;
    assert!(lane_end <= RATE_LANES);
    assert!(inputs.iter().all(|input| input.len() == 8 * (lane_end - lane_start)));
    let words = inputs.map(|input| input.as_chunks::<8>().0);
    let ways = words[0].iter().zip(words[1]).zip(words[2]);
    let lanes = pair[lane_start..lane_end].iter_mut().zip(&mut single[lane_start..lane_end]);
    for ((wide, narrow), ((first, second), third)) in lanes.zip(ways) {
        *wide = v128_xor(*wide, u64x2(u64::from_le_bytes(*first), u64::from_le_bytes(*second)));
        *narrow ^= u64::from_le_bytes(*third);
    }
}

#[inline(always)]
fn absorb_tail(pair: &mut [v128; LANES], single: &mut [u64; LANES], lane_start: usize, tails: [&[u8]; WAYS]) {
    let tail_len = tails[0].len();
    let (full_lanes, rest_bytes) = (tail_len / 8, tail_len % 8);
    let pad_lane = lane_start + full_lanes;
    assert!(pad_lane < RATE_LANES);
    assert!(tails.iter().all(|tail| tail.len() == tail_len));
    absorb_lanes(pair, single, lane_start, tails.map(|tail| &tail[..8 * full_lanes]));
    let mut last = [0u64; WAYS];
    for (lane, tail) in last.iter_mut().zip(tails) {
        let mut bytes = [0u8; 8];
        bytes[..rest_bytes].copy_from_slice(&tail[8 * full_lanes..]);
        *lane = u64::from_le_bytes(bytes) ^ (PAD_FIRST << (8 * rest_bytes));
    }
    pair[pad_lane] = v128_xor(pair[pad_lane], u64x2(last[0], last[1]));
    single[pad_lane] ^= last[2];
    pair[RATE_LANES - 1] = v128_xor(pair[RATE_LANES - 1], u64x2_splat(PAD_LAST));
    single[RATE_LANES - 1] ^= PAD_LAST;
}

#[inline(always)]
fn squeeze(pair: &[v128; LANES], single: &[u64; LANES]) -> [Digest; WAYS] {
    let first: [u64; KEY_LANES] = std::array::from_fn(|lane| u64x2_extract_lane::<0>(pair[lane]));
    let second: [u64; KEY_LANES] = std::array::from_fn(|lane| u64x2_extract_lane::<1>(pair[lane]));
    [
        portable::digest_from_words(&first),
        portable::digest_from_words(&second),
        portable::digest_from_state(single),
    ]
}

#[inline(never)]
fn node_pairs_groups(key_lanes: &[u64; KEY_LANES], children: &[Digest], out: &mut [Digest]) {
    assert!(out.len().is_multiple_of(WAYS) && children.len() == 2 * out.len());
    let families = children.as_chunks::<{ 2 * WAYS }>().0;
    let groups = out.as_chunks_mut::<WAYS>().0;
    assert!(families.len() == groups.len());
    let (keyed_pair, keyed_single) = keyed_states(key_lanes);
    for (family, parents) in families.iter().zip(groups) {
        let (mut pair, mut single) = (keyed_pair, keyed_single);
        let lefts = [&family[0][..], &family[2], &family[4]];
        let rights = [&family[1][..], &family[3], &family[5]];
        absorb_lanes(&mut pair, &mut single, KEY_LANES, lefts);
        absorb_lanes(&mut pair, &mut single, 2 * KEY_LANES, rights);
        set_lane(&mut pair, &mut single, 3 * KEY_LANES, PAD_FIRST);
        set_lane(&mut pair, &mut single, RATE_LANES - 1, PAD_LAST);
        permute_3x(&mut pair, &mut single);
        *parents = squeeze(&pair, &single);
    }
}

#[inline(never)]
fn hash_batch_groups(key_lanes: &[u64; KEY_LANES], inputs: &[u8], input_len: usize, out: &mut [Digest]) {
    assert!(out.len().is_multiple_of(WAYS) && inputs.len() == input_len * out.len());
    let (blocks_full, tail_len) = match input_len.checked_sub(FIRST_PAYLOAD_BYTES) {
        Some(later_bytes) => (1 + later_bytes / RATE_BYTES, later_bytes % RATE_BYTES),
        None => (0, input_len),
    };
    assert!(tail_len < RATE_BYTES && (blocks_full > 0 || tail_len < FIRST_PAYLOAD_BYTES));
    let (keyed_pair, keyed_single) = keyed_states(key_lanes);
    for (group, digests) in out.as_chunks_mut::<WAYS>().0.iter_mut().enumerate() {
        let group_inputs = &inputs[group * WAYS * input_len..(group + 1) * WAYS * input_len];
        let (first, rest) = group_inputs.split_at(input_len);
        let (second, third) = rest.split_at(input_len);
        let (mut pair, mut single) = (keyed_pair, keyed_single);
        let (mut lane_start, mut offset) = (KEY_LANES, 0);
        for _ in 0..blocks_full {
            let end = offset + 8 * (RATE_LANES - lane_start);
            let blocks = [&first[offset..end], &second[offset..end], &third[offset..end]];
            absorb_lanes(&mut pair, &mut single, lane_start, blocks);
            permute_3x(&mut pair, &mut single);
            (lane_start, offset) = (0, end);
        }
        assert!(offset + tail_len == input_len);
        let tails = [&first[offset..], &second[offset..], &third[offset..]];
        absorb_tail(&mut pair, &mut single, lane_start, tails);
        permute_3x(&mut pair, &mut single);
        *digests = squeeze(&pair, &single);
    }
}

#[inline(never)]
fn find_pow_nonce_groups(
    key_lanes: &[u64; KEY_LANES],
    seed: &[u8; 32],
    bits: u32,
    start: u64,
    groups: usize,
) -> Option<u64> {
    assert!(bits <= 64 && groups >= 1);
    assert!(start <= u64::MAX - (groups * WAYS - 1) as u64);
    let filter_bits = bits.min(POW_FILTER_BITS_MAX).saturating_sub(1);
    let filter = if filter_bits == 0 { 0 } else { (u64::MAX << (64 - filter_bits)).swap_bytes() };
    assert!(filter_bits < POW_FILTER_BITS_MAX && filter >> POW_FILTER_BITS_MAX == 0);
    let (mut seeded_pair, mut seeded_single) = keyed_states(key_lanes);
    for (index, &word) in portable::lanes_from_32(seed).iter().enumerate() {
        set_lane(&mut seeded_pair, &mut seeded_single, KEY_LANES + index, word);
    }
    set_lane(&mut seeded_pair, &mut seeded_single, 2 * KEY_LANES + 1, PAD_FIRST);
    set_lane(&mut seeded_pair, &mut seeded_single, RATE_LANES - 1, PAD_LAST);
    for group in 0..groups {
        let first = start + (group * WAYS) as u64;
        let (mut pair, mut single) = (seeded_pair, seeded_single);
        pair[2 * KEY_LANES] = u64x2(first, first + 1);
        single[2 * KEY_LANES] = first + 2;
        permute_3x(&mut pair, &mut single);
        let lanes = [u64x2_extract_lane::<0>(pair[0]), u64x2_extract_lane::<1>(pair[0]), single[0]];
        for (way, lane) in lanes.into_iter().enumerate() {
            let nonce = first + way as u64;
            if lane & filter == 0
                && portable::pow_bits(key_lanes, seed, nonce, portable::keccak_f1600) >= bits
            {
                return Some(nonce);
            }
        }
    }
    None
}

pub(crate) fn node_pairs(isa: Isa, key_lanes: &[u64; 4], children: &[Digest], out: &mut [Digest]) -> usize {
    assert!(isa.is_supported());
    assert!(out.len() == children.len().div_ceil(2));
    if isa != Isa::WasmSimd128 {
        return 0;
    }
    let done = children.len() / (2 * WAYS) * WAYS;
    if done > 0 {
        node_pairs_groups(key_lanes, &children[..2 * done], &mut out[..done]);
    }
    assert!(done.is_multiple_of(WAYS) && 2 * done <= children.len());
    done
}

pub(crate) fn hash_batch(
    isa: Isa,
    key_lanes: &[u64; 4],
    inputs: &[u8],
    input_len: usize,
    out: &mut [Digest],
) -> usize {
    assert!(isa.is_supported());
    assert!(inputs.len() == input_len * out.len());
    if isa != Isa::WasmSimd128 {
        return 0;
    }
    let done = out.len() / WAYS * WAYS;
    if done > 0 {
        hash_batch_groups(key_lanes, &inputs[..done * input_len], input_len, &mut out[..done]);
    }
    assert!(done.is_multiple_of(WAYS) && done <= out.len());
    done
}

pub(crate) fn find_pow_nonce(
    isa: Isa,
    key_lanes: &[u64; 4],
    seed: &[u8; 32],
    bits: u32,
    start: u64,
    count: usize,
) -> Option<u64> {
    assert!(isa.is_supported());
    assert!(bits <= 64 && (count == 0 || start <= u64::MAX - (count as u64 - 1)));
    let wide = if isa == Isa::WasmSimd128 { count - count % WAYS } else { 0 };
    if wide > 0
        && let Some(nonce) = find_pow_nonce_groups(key_lanes, seed, bits, start, wide / WAYS)
    {
        return Some(nonce);
    }
    let from = start.wrapping_add(wide as u64);
    let found = portable::find_pow_nonce(key_lanes, seed, bits, from, count - wide);
    assert!(found.is_none_or(|nonce| nonce >= start && nonce - start < count as u64));
    found
}
