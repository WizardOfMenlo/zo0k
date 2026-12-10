#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
pub(crate) mod aarch64;
pub(crate) mod portable;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(crate) mod wasm32;
#[cfg(target_arch = "x86_64")]
pub(crate) mod wide;
#[cfg(target_arch = "x86_64")]
pub(crate) mod x86_64;

use crate::arch::Isa;
use crate::field::Field;
use crate::hash::Digest;

pub use portable::{
    BLOCK_LEN, CHUNK_END, CHUNK_LEN, CHUNK_START, CV_STACK_LEN_MAX, IV, KEY_LEN, KEYED_HASH, OUT_LEN, PARENT,
    ROOT, bytes_from_words, compress, compress_chunk, first_8_words, hash_challenge_words, keyed_hash_block,
    parent_cv, pow_bits_with_key_words, words_from_block, words_from_key,
};

#[inline(always)]
pub fn supports_multi_chunk(isa: Isa) -> bool {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        matches!(isa, Isa::Neon | Isa::NeonAes | Isa::NeonAesSha3)
    }
    #[cfg(target_arch = "x86_64")]
    {
        matches!(isa, Isa::SsePclmul | Isa::Avx2Pclmul | Isa::Avx2Vpclmul | Isa::Avx512Vpclmul)
    }
    #[cfg(not(any(all(target_arch = "aarch64", target_endian = "little"), target_arch = "x86_64")))]
    {
        let _ = isa;
        false
    }
}

#[inline(always)]
pub fn supports_xof_blocks(isa: Isa) -> bool {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        matches!(isa, Isa::Neon | Isa::NeonAes | Isa::NeonAesSha3)
    }
    #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
    {
        let _ = isa;
        false
    }
}

#[inline(always)]
pub fn compress_8_chunks(
    isa: Isa,
    key: &[u32; 8],
    chunks: &[u8],
    start_counter: u64,
    flags: u32,
    out: &mut [[u32; 8]; 8],
) {
    assert!(isa.is_supported());
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if matches!(isa, Isa::Neon | Isa::NeonAes | Isa::NeonAesSha3) {
        unsafe { aarch64::compress_8_chunks(key, chunks, start_counter, flags, out) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if isa != Isa::Portable {
        let done = x86_64::compress_chunks(isa, key, chunks, start_counter, flags, out);
        assert!(done == out.len());
        return;
    }
    portable::compress_8_chunks(key, chunks, start_counter, flags, out);
}

#[inline(always)]
pub fn compress_4_chunks(
    isa: Isa,
    key: &[u32; 8],
    chunks: &[u8],
    start_counter: u64,
    flags: u32,
    out: &mut [[u32; 8]; 4],
) {
    assert!(isa.is_supported());
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if matches!(isa, Isa::Neon | Isa::NeonAes | Isa::NeonAesSha3) {
        unsafe { aarch64::compress_4_chunks(key, chunks, start_counter, flags, out) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if isa != Isa::Portable {
        let done = x86_64::compress_chunks(isa, key, chunks, start_counter, flags, out);
        assert!(done == out.len());
        return;
    }
    portable::compress_4_chunks(key, chunks, start_counter, flags, out);
}

#[inline(always)]
pub fn root_blocks_8x(
    isa: Isa,
    cv_words: &[u32; 8],
    block_words: &[u32; 16],
    start_counter: u64,
    block_len: u32,
    flags: u32,
    out: &mut [u8],
) {
    assert!(isa.is_supported());
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if matches!(isa, Isa::Neon | Isa::NeonAes | Isa::NeonAesSha3) {
        unsafe { aarch64::root_blocks_8x(cv_words, block_words, start_counter, block_len, flags, out) };
        return;
    }
    portable::root_blocks_8x(cv_words, block_words, start_counter, block_len, flags, out);
}

#[inline(always)]
pub fn keyed_hash_parent_8x(
    isa: Isa,
    key: &[u32; 8],
    children: &[[u8; 32]; 16],
    out: &mut [[u8; OUT_LEN]; 8],
) {
    assert!(isa.is_supported());
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if matches!(isa, Isa::Neon | Isa::NeonAes | Isa::NeonAesSha3) {
        unsafe { aarch64::keyed_hash_parent_8x(key, children, out) };
        return;
    }
    portable::keyed_hash_parent_8x(key, children, out);
}

#[inline(always)]
pub fn keyed_hash_parent_4x(
    isa: Isa,
    key: &[u32; 8],
    children: &[[u8; 32]; 8],
    out: &mut [[u8; OUT_LEN]; 4],
) {
    assert!(isa.is_supported());
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if matches!(isa, Isa::Neon | Isa::NeonAes | Isa::NeonAesSha3) {
        unsafe { aarch64::keyed_hash_parent_4x(key, children, out) };
        return;
    }
    portable::keyed_hash_parent_4x(key, children, out);
}

#[inline(always)]
pub fn keyed_hash_8x(isa: Isa, key: &[u32; 8], inputs: [&[u8]; 8], out: &mut [[u8; OUT_LEN]; 8]) {
    assert!(isa.is_supported());
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if matches!(isa, Isa::Neon | Isa::NeonAes | Isa::NeonAesSha3) {
        unsafe { aarch64::keyed_hash_8x(key, inputs, out) };
        return;
    }
    portable::keyed_hash_8x(key, inputs, out);
}

#[inline(always)]
pub fn keyed_hash_4x(isa: Isa, key: &[u32; 8], inputs: [&[u8]; 4], out: &mut [[u8; OUT_LEN]; 4]) {
    assert!(isa.is_supported());
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if matches!(isa, Isa::Neon | Isa::NeonAes | Isa::NeonAesSha3) {
        unsafe { aarch64::keyed_hash_4x(key, inputs, out) };
        return;
    }
    portable::keyed_hash_4x(key, inputs, out);
}

#[inline(always)]
pub fn hash_rows_direct<F: Field>(
    isa: Isa,
    key: &[u32; 8],
    rows: &[Vec<F>],
    start: usize,
    out: &mut [Digest],
) -> usize {
    assert!(isa.is_supported());
    assert!(!rows.is_empty());
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if matches!(isa, Isa::Neon | Isa::NeonAes | Isa::NeonAesSha3) && (F::BYTES == 16 || F::BYTES == 32) {
        let (o8, _) = out.as_chunks_mut::<8>();
        if !o8.is_empty() {
            unsafe { aarch64::hash_rows_8x_direct(key, rows, start, o8) };
        }
        return o8.len() * 8;
    }
    let _ = (key, start, out);
    0
}

#[inline(always)]
pub fn find_pow_nonce(
    isa: Isa,
    key: &[u32; 8],
    seed: &[u8; 32],
    bits: u32,
    start: u64,
    count: usize,
) -> Option<u64> {
    assert!(isa.is_supported());
    assert!(bits <= 64);
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if matches!(isa, Isa::Neon | Isa::NeonAes | Isa::NeonAesSha3) {
        return unsafe { aarch64::find_pow_nonce_16x(key, seed, bits, start, count) };
    }
    #[cfg(target_arch = "x86_64")]
    if isa != Isa::Portable {
        return x86_64::find_pow_nonce(isa, key, seed, bits, start, count);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if isa != Isa::Portable {
        return wasm32::find_pow_nonce(isa, key, seed, bits, start, count);
    }
    portable::find_pow_nonce(key, seed, bits, start, count)
}

#[inline(always)]
fn wide_parents(isa: Isa, key: &[u32; 8], children: &[Digest], out: &mut [Digest]) -> usize {
    assert!(out.len() == children.len().div_ceil(2));
    #[cfg(target_arch = "x86_64")]
    let done = x86_64::hash_parents(isa, key, children, out);
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let done = wasm32::hash_parents(isa, key, children, out);
    #[cfg(not(any(target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128"))))]
    let done = {
        let _ = (isa, key);
        0
    };
    assert!(done <= children.len() / 2);
    done
}

#[inline(always)]
fn wide_batch(isa: Isa, key: &[u32; 8], inputs: &[u8], input_len: usize, out: &mut [Digest]) -> usize {
    assert!(inputs.len() == input_len * out.len());
    #[cfg(target_arch = "x86_64")]
    let done = x86_64::hash_batch(isa, key, inputs, input_len, out);
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let done = wasm32::hash_batch(isa, key, inputs, input_len, out);
    #[cfg(not(any(target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128"))))]
    let done = {
        let _ = (isa, key);
        0
    };
    assert!(done <= out.len());
    done
}

pub fn hash_nodes(isa: Isa, key: &[u32; 8], children: &[Digest], out: &mut [Digest]) {
    assert!(out.len() == children.len().div_ceil(2));
    assert!(isa.is_supported());
    let done = wide_parents(isa, key, children, out);
    let (children, out) = (&children[2 * done..], &mut out[done..]);
    let (c8, c_rem8) = children.as_chunks::<16>();
    let (o8, o_rem8) = out.split_at_mut(c8.len() * 8);
    for (grp, dst) in c8.iter().zip(o8.as_chunks_mut::<8>().0.iter_mut()) {
        keyed_hash_parent_8x(isa, key, grp, dst);
    }
    let (c4, c_rem4) = c_rem8.as_chunks::<8>();
    let (o4, o_rem4) = o_rem8.split_at_mut(c4.len() * 4);
    for (grp, dst) in c4.iter().zip(o4.as_chunks_mut::<4>().0.iter_mut()) {
        keyed_hash_parent_4x(isa, key, grp, dst);
    }
    let (pairs, single) = c_rem4.as_chunks::<2>();
    assert!(o_rem4.len() == pairs.len() + single.len());
    for (pair, dst) in pairs.iter().zip(o_rem4.iter_mut()) {
        let mut block = [0u8; BLOCK_LEN];
        block[..32].copy_from_slice(&pair[0]);
        block[32..].copy_from_slice(&pair[1]);
        *dst = keyed_hash_block(key, &block);
    }
    if let Some(last) = single.first() {
        o_rem4[pairs.len()] = crate::blake3::keyed_hash_words_with_isa(isa, key, last);
    }
}

pub fn hash_equal_len_batch(isa: Isa, key: &[u32; 8], inputs: &[u8], input_len: usize, out: &mut [Digest]) {
    assert!(inputs.len() == input_len * out.len());
    assert!(isa.is_supported());
    let done = wide_batch(isa, key, inputs, input_len, out);
    let (inputs, out) = (&inputs[done * input_len..], &mut out[done..]);
    let (o8, o_rem8) = out.as_chunks_mut::<8>();
    let mut offset = 0;
    for dst in o8 {
        let slices = std::array::from_fn(|i| {
            let s = offset + i * input_len;
            &inputs[s..s + input_len]
        });
        keyed_hash_8x(isa, key, slices, dst);
        offset += 8 * input_len;
    }
    let (o4, o_rem4) = o_rem8.as_chunks_mut::<4>();
    for dst in o4 {
        let slices = std::array::from_fn(|i| {
            let s = offset + i * input_len;
            &inputs[s..s + input_len]
        });
        keyed_hash_4x(isa, key, slices, dst);
        offset += 4 * input_len;
    }
    for dst in o_rem4 {
        *dst = crate::blake3::keyed_hash_words_with_isa(isa, key, &inputs[offset..offset + input_len]);
        offset += input_len;
    }
    assert!(offset == inputs.len());
}
