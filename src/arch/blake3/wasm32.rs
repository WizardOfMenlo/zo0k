use super::portable::{
    self, BLOCK_LEN, CHUNK_END, CHUNK_LEN, CHUNK_START, IV, KEYED_HASH, MSG_SCHEDULE, ROOT,
};
use crate::arch::Isa;
use crate::hash::Digest;
use std::arch::wasm32::*;

const WAYS: usize = 4;
const ROW_LEN_BYTES: usize = 16;
const ONE_BLOCK_FLAGS: u32 = KEYED_HASH | CHUNK_START | CHUNK_END | ROOT;
const POW_INPUT_LEN_BYTES: u32 = 40;
const POW_FILTER_BITS_MAX: u32 = 32;
const _: () = assert!(size_of::<v128>() == ROW_LEN_BYTES && size_of::<Digest>() == 2 * ROW_LEN_BYTES);
const _: () = assert!(BLOCK_LEN == WAYS * ROW_LEN_BYTES && CHUNK_LEN == 1024 && MSG_SCHEDULE.len() == 7);
const _: () = {
    let mut word = 0;
    while word < 16 {
        assert!(MSG_SCHEDULE[0][word] == word);
        word += 1;
    }
};

macro_rules! round {
    ($r:expr, $s:expr, $m:expr, $mask:expr) => {
        g($s, 0, 4, 8, 12, $m[const { MSG_SCHEDULE[$r][0] }], $m[const { MSG_SCHEDULE[$r][1] }], $mask);
        g($s, 1, 5, 9, 13, $m[const { MSG_SCHEDULE[$r][2] }], $m[const { MSG_SCHEDULE[$r][3] }], $mask);
        g($s, 2, 6, 10, 14, $m[const { MSG_SCHEDULE[$r][4] }], $m[const { MSG_SCHEDULE[$r][5] }], $mask);
        g($s, 3, 7, 11, 15, $m[const { MSG_SCHEDULE[$r][6] }], $m[const { MSG_SCHEDULE[$r][7] }], $mask);
        g($s, 0, 5, 10, 15, $m[const { MSG_SCHEDULE[$r][8] }], $m[const { MSG_SCHEDULE[$r][9] }], $mask);
        g($s, 1, 6, 11, 12, $m[const { MSG_SCHEDULE[$r][10] }], $m[const { MSG_SCHEDULE[$r][11] }], $mask);
        g($s, 2, 7, 8, 13, $m[const { MSG_SCHEDULE[$r][12] }], $m[const { MSG_SCHEDULE[$r][13] }], $mask);
        g($s, 3, 4, 9, 14, $m[const { MSG_SCHEDULE[$r][14] }], $m[const { MSG_SCHEDULE[$r][15] }], $mask);
    };
}

#[inline(always)]
fn rot8_mask() -> v128 {
    std::hint::black_box(u8x16(1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8, 13, 14, 15, 12))
}

#[inline(always)]
fn rot16(x: v128) -> v128 {
    i8x16_shuffle::<2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13>(x, x)
}

#[inline(always)]
fn rot12(x: v128) -> v128 {
    v128_or(u32x4_shr(x, 12), u32x4_shl(x, 20))
}

#[inline(always)]
fn rot8(x: v128, mask: v128) -> v128 {
    u8x16_swizzle(x, mask)
}

#[inline(always)]
fn rot7(x: v128) -> v128 {
    v128_or(u32x4_shr(x, 7), u32x4_shl(x, 25))
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn g(s: &mut [v128; 16], a: usize, b: usize, c: usize, d: usize, mx: v128, my: v128, mask: v128) {
    s[a] = u32x4_add(u32x4_add(s[a], s[b]), mx);
    s[d] = rot16(v128_xor(s[d], s[a]));
    s[c] = u32x4_add(s[c], s[d]);
    s[b] = rot12(v128_xor(s[b], s[c]));
    s[a] = u32x4_add(u32x4_add(s[a], s[b]), my);
    s[d] = rot8(v128_xor(s[d], s[a]), mask);
    s[c] = u32x4_add(s[c], s[d]);
    s[b] = rot7(v128_xor(s[b], s[c]));
}

#[inline(always)]
fn broadcast(words: &[u32; 8]) -> [v128; 8] {
    words.map(|word| u32x4_splat(word))
}

#[inline(always)]
fn compress(cv: &[v128; 8], m: &[v128; 16], block_len: u32, flags: u32, mask: v128) -> [v128; 8] {
    assert!(block_len >= 1 && block_len <= BLOCK_LEN as u32);
    assert!(flags & KEYED_HASH != 0);
    let counter = u32x4_splat(0);
    let mut s = [
        cv[0],
        cv[1],
        cv[2],
        cv[3],
        cv[4],
        cv[5],
        cv[6],
        cv[7],
        u32x4_splat(IV[0]),
        u32x4_splat(IV[1]),
        u32x4_splat(IV[2]),
        u32x4_splat(IV[3]),
        counter,
        counter,
        u32x4_splat(block_len),
        u32x4_splat(flags),
    ];
    round!(0, &mut s, m, mask);
    round!(1, &mut s, m, mask);
    round!(2, &mut s, m, mask);
    round!(3, &mut s, m, mask);
    round!(4, &mut s, m, mask);
    round!(5, &mut s, m, mask);
    round!(6, &mut s, m, mask);
    [
        v128_xor(s[0], s[8]),
        v128_xor(s[1], s[9]),
        v128_xor(s[2], s[10]),
        v128_xor(s[3], s[11]),
        v128_xor(s[4], s[12]),
        v128_xor(s[5], s[13]),
        v128_xor(s[6], s[14]),
        v128_xor(s[7], s[15]),
    ]
}

#[inline(always)]
fn pow_prefix(key: &[u32; 8], seed_words: &[u32; 8]) -> [v128; 16] {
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
        POW_INPUT_LEN_BYTES,
        ONE_BLOCK_FLAGS,
    ];
    portable::g(&mut s, 0, 4, 8, 12, seed_words[0], seed_words[1]);
    portable::g(&mut s, 1, 5, 9, 13, seed_words[2], seed_words[3]);
    portable::g(&mut s, 2, 6, 10, 14, seed_words[4], seed_words[5]);
    portable::g(&mut s, 3, 7, 11, 15, seed_words[6], seed_words[7]);
    portable::g(&mut s, 1, 6, 11, 12, 0, 0);
    portable::g(&mut s, 2, 7, 8, 13, 0, 0);
    portable::g(&mut s, 3, 4, 9, 14, 0, 0);
    s.map(|word| u32x4_splat(word))
}

#[inline(always)]
fn pow_first_words(prefix: &[v128; 16], m: &[v128; 16], mask: v128) -> v128 {
    let mut s = *prefix;
    g(&mut s, 0, 5, 10, 15, m[8], m[9], mask);
    round!(1, &mut s, m, mask);
    round!(2, &mut s, m, mask);
    round!(3, &mut s, m, mask);
    round!(4, &mut s, m, mask);
    round!(5, &mut s, m, mask);
    round!(6, &mut s, m, mask);
    v128_xor(s[0], s[8])
}

#[inline(always)]
fn transpose(a: v128, b: v128, c: v128, d: v128) -> [v128; WAYS] {
    let (ab_low, ab_high) = (i32x4_shuffle::<0, 4, 1, 5>(a, b), i32x4_shuffle::<2, 6, 3, 7>(a, b));
    let (cd_low, cd_high) = (i32x4_shuffle::<0, 4, 1, 5>(c, d), i32x4_shuffle::<2, 6, 3, 7>(c, d));
    [
        i64x2_shuffle::<0, 2>(ab_low, cd_low),
        i64x2_shuffle::<1, 3>(ab_low, cd_low),
        i64x2_shuffle::<0, 2>(ab_high, cd_high),
        i64x2_shuffle::<1, 3>(ab_high, cd_high),
    ]
}

#[inline(always)]
fn block(bytes: &[u8], index: usize) -> &[u8; BLOCK_LEN] {
    &bytes.as_chunks::<BLOCK_LEN>().0[index]
}

#[inline(always)]
fn load_row(block: &[u8; BLOCK_LEN], row: usize) -> v128 {
    let value = u128::from_le_bytes(block.as_chunks::<ROW_LEN_BYTES>().0[row]);
    u64x2(value as u64, (value >> 64) as u64)
}

#[inline(always)]
fn load_msg(blocks: [&[u8; BLOCK_LEN]; WAYS]) -> [v128; 16] {
    let mut m = [u32x4_splat(0); 16];
    for (row, words) in m.as_chunks_mut::<WAYS>().0.iter_mut().enumerate() {
        *words = transpose(
            load_row(blocks[0], row),
            load_row(blocks[1], row),
            load_row(blocks[2], row),
            load_row(blocks[3], row),
        );
    }
    m
}

#[inline(always)]
fn store_row(row: v128, out: &mut [u8; ROW_LEN_BYTES]) {
    let value = u64x2_extract_lane::<0>(row) as u128 | (u64x2_extract_lane::<1>(row) as u128) << 64;
    *out = value.to_le_bytes();
}

#[inline(always)]
fn store_digests(cv: &[v128; 8], out: &mut [Digest; WAYS]) {
    let low = transpose(cv[0], cv[1], cv[2], cv[3]);
    let high = transpose(cv[4], cv[5], cv[6], cv[7]);
    for (digest, (low_row, high_row)) in out.iter_mut().zip(low.into_iter().zip(high)) {
        let (halves, _) = digest.as_chunks_mut::<ROW_LEN_BYTES>();
        store_row(low_row, &mut halves[0]);
        store_row(high_row, &mut halves[1]);
    }
}

#[inline(always)]
fn nonce_lanes(first: u64) -> (v128, v128) {
    let low_first = u32x4_splat(first as u32);
    let low = u32x4_add(low_first, u32x4(0, 1, 2, 3));
    let carry = u32x4_lt(low, low_first);
    (low, u32x4_sub(u32x4_splat((first >> 32) as u32), carry))
}

#[inline(never)]
pub(crate) fn hash_parents(isa: Isa, key: &[u32; 8], children: &[Digest], out: &mut [Digest]) -> usize {
    assert!(isa.is_supported());
    assert!(out.len() == children.len().div_ceil(2));
    if isa != Isa::WasmSimd128 {
        return 0;
    }
    let (mask, key_lanes) = (rot8_mask(), broadcast(key));
    let mut done = 0;
    for (group, digests) in children.as_chunks::<{ 2 * WAYS }>().0.iter().zip(out.as_chunks_mut::<WAYS>().0) {
        let bytes = group.as_flattened();
        let m = load_msg([block(bytes, 0), block(bytes, 1), block(bytes, 2), block(bytes, 3)]);
        store_digests(&compress(&key_lanes, &m, BLOCK_LEN as u32, ONE_BLOCK_FLAGS, mask), digests);
        done += WAYS;
    }
    assert!(done == children.len() / (2 * WAYS) * WAYS);
    done
}

#[inline(never)]
pub(crate) fn hash_batch(
    isa: Isa,
    key: &[u32; 8],
    inputs: &[u8],
    input_len: usize,
    out: &mut [Digest],
) -> usize {
    assert!(isa.is_supported());
    assert!(inputs.len() == input_len * out.len());
    if isa != Isa::WasmSimd128 || input_len == 0 || input_len > CHUNK_LEN {
        return 0;
    }
    let full_blocks = (input_len - 1) / BLOCK_LEN;
    let tail_len = input_len - full_blocks * BLOCK_LEN;
    assert!((1..=BLOCK_LEN).contains(&tail_len) && full_blocks < CHUNK_LEN / BLOCK_LEN);
    let tail_flags = if full_blocks == 0 { ONE_BLOCK_FLAGS } else { KEYED_HASH | CHUNK_END | ROOT };
    let (mask, key_lanes) = (rot8_mask(), broadcast(key));
    let mut tails = [[0u8; BLOCK_LEN]; WAYS];
    let mut done = 0;
    for (group, digests) in inputs.chunks_exact(WAYS * input_len).zip(out.as_chunks_mut::<WAYS>().0) {
        let lanes: [&[u8]; WAYS] =
            std::array::from_fn(|lane| &group[lane * input_len..(lane + 1) * input_len]);
        let mut cv = key_lanes;
        for index in 0..full_blocks {
            let flags = if index == 0 { KEYED_HASH | CHUNK_START } else { KEYED_HASH };
            let m = load_msg(lanes.map(|lane| block(lane, index)));
            cv = compress(&cv, &m, BLOCK_LEN as u32, flags, mask);
        }
        for (tail, lane) in tails.iter_mut().zip(lanes) {
            tail[..tail_len].copy_from_slice(&lane[full_blocks * BLOCK_LEN..]);
        }
        cv = compress(&cv, &load_msg(tails.each_ref()), tail_len as u32, tail_flags, mask);
        store_digests(&cv, digests);
        done += WAYS;
    }
    assert!(done == out.len() / WAYS * WAYS);
    done
}

#[inline(never)]
pub(crate) fn find_pow_nonce(
    isa: Isa,
    key: &[u32; 8],
    seed: &[u8; 32],
    bits: u32,
    start: u64,
    count: usize,
) -> Option<u64> {
    assert!(isa.is_supported());
    assert!(bits <= 64 && (count == 0 || start <= u64::MAX - (count as u64 - 1)));
    if isa != Isa::WasmSimd128 || bits == 0 {
        return portable::find_pow_nonce(key, seed, bits, start, count);
    }
    let filter_bits = bits.min(POW_FILTER_BITS_MAX) - 1;
    let filter = u32x4_splat((!(u32::MAX >> filter_bits)).swap_bytes());
    let (mask, zero, seed_words) = (rot8_mask(), u32x4_splat(0), portable::words_from_key(seed));
    let prefix = pow_prefix(key, &seed_words);
    let mut m = [zero; 16];
    m[..8].copy_from_slice(&broadcast(&seed_words));
    let groups = count / WAYS;
    for group in 0..groups {
        let first = start + (group * WAYS) as u64;
        (m[8], m[9]) = nonce_lanes(first);
        let first_words = pow_first_words(&prefix, &m, mask);
        let hits = u32x4_bitmask(u32x4_eq(v128_and(first_words, filter), zero));
        if hits == 0 {
            continue;
        }
        for lane in 0..WAYS {
            let nonce = first + lane as u64;
            if (hits >> lane) & 1 == 1 && portable::pow_bits_with_key_words(key, seed, nonce) >= bits {
                return Some(nonce);
            }
        }
    }
    let done = groups * WAYS;
    assert!(count - done < WAYS);
    if done == count {
        return None;
    }
    portable::find_pow_nonce(key, seed, bits, start + done as u64, count - done)
}
