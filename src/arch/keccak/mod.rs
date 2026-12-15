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
    LANES, OUT_LEN, RATE_BYTES, RATE_LANES, digest_from_state, keccak_f1600 as keccak_f1600_portable,
    lanes_from_32,
};

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[inline(always)]
fn permute_sha3(state: &mut [u64; LANES]) {
    unsafe { aarch64::keccak_f1600(state) }
}

#[inline(always)]
pub fn permute_fn(isa: Isa) -> fn(&mut [u64; LANES]) {
    assert!(isa.is_supported());
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if isa == Isa::NeonAesSha3 {
        return permute_sha3;
    }
    portable::keccak_f1600
}

#[inline(always)]
pub fn keccak_f1600(isa: Isa, state: &mut [u64; LANES]) {
    assert!(isa.is_supported());
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if isa == Isa::NeonAesSha3 {
        unsafe { aarch64::keccak_f1600(state) };
        return;
    }
    portable::keccak_f1600(state);
}

#[inline(always)]
pub fn absorb_blocks(isa: Isa, state: &mut [u64; LANES], blocks: &[[u8; RATE_BYTES]]) {
    assert!(isa.is_supported());
    if blocks.is_empty() {
        return;
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if isa == Isa::NeonAesSha3 {
        unsafe { aarch64::absorb_blocks(state, blocks) };
        return;
    }
    for block in blocks {
        for (lane, bytes) in state[..RATE_LANES].iter_mut().zip(block.as_chunks::<8>().0) {
            *lane ^= u64::from_le_bytes(*bytes);
        }
        portable::keccak_f1600(state);
    }
}

#[inline(always)]
pub fn keccak256_with_key_lanes(isa: Isa, key_lanes: &[u64; 4], input: &[u8]) -> [u8; OUT_LEN] {
    assert!(isa.is_supported());
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if isa == Isa::NeonAesSha3 {
        return unsafe { aarch64::keccak256_with_key_lanes(key_lanes, input) };
    }
    portable::keccak256_with_key_lanes(key_lanes, input, permute_fn(isa))
}

#[inline(always)]
pub fn hash_challenge_lanes(isa: Isa, key_lanes: &[u64; 4], seed: &[u8; 32], counter: u64) -> [u8; OUT_LEN] {
    portable::hash_challenge_lanes(key_lanes, seed, counter, permute_fn(isa))
}

#[inline(always)]
pub fn pow_bits(isa: Isa, key_lanes: &[u64; 4], seed: &[u8; 32], nonce: u64) -> u32 {
    portable::pow_bits(key_lanes, seed, nonce, permute_fn(isa))
}

#[inline(always)]
pub fn find_pow_nonce(
    isa: Isa,
    key_lanes: &[u64; 4],
    seed: &[u8; 32],
    bits: u32,
    start: u64,
    count: usize,
) -> Option<u64> {
    assert!(isa.is_supported());
    assert!(bits <= 64);
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if isa == Isa::NeonAesSha3 {
        return unsafe { aarch64::find_pow_nonce_3x(key_lanes, seed, bits, start, count) };
    }
    #[cfg(target_arch = "x86_64")]
    if isa != Isa::Portable {
        return x86_64::find_pow_nonce(isa, key_lanes, seed, bits, start, count);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if isa != Isa::Portable {
        return wasm32::find_pow_nonce(key_lanes, seed, bits, start, count);
    }
    portable::find_pow_nonce(key_lanes, seed, bits, start, count)
}

#[inline(always)]
pub fn hash_rows_direct<F: Field, S: AsRef<[F]>>(
    isa: Isa,
    key_lanes: &[u64; 4],
    rows: &[S],
    slice_start: usize,
    leaf_start: usize,
    out: &mut [Digest],
) -> usize {
    assert!(isa.is_supported());
    assert!(!rows.is_empty());
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if isa == Isa::NeonAesSha3 && (F::BYTES == 16 || F::BYTES == 32) {
        let (o3, rem3) = out.as_chunks_mut::<3>();
        if !o3.is_empty() {
            unsafe { aarch64::hash_rows_3x_direct(key_lanes, rows, slice_start, leaf_start, o3) };
        }
        let d3 = o3.len() * 3;
        let (o2, _) = rem3.as_chunks_mut::<2>();
        if !o2.is_empty() {
            unsafe { aarch64::hash_rows_2x_direct(key_lanes, rows, slice_start + d3, leaf_start + d3, o2) };
        }
        return d3 + o2.len() * 2;
    }
    let _ = (key_lanes, slice_start, leaf_start, out);
    0
}

#[inline(always)]
fn wide_parents(isa: Isa, key_lanes: &[u64; 4], children: &[Digest], out: &mut [Digest]) -> usize {
    assert!(out.len() == children.len().div_ceil(2));
    let mut done = 0;
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if isa == Isa::NeonAesSha3 {
        done = unsafe { aarch64::node_pairs(key_lanes, children, out) };
    }
    #[cfg(target_arch = "x86_64")]
    if isa != Isa::Portable {
        done = x86_64::node_pairs(isa, key_lanes, children, out);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if isa != Isa::Portable {
        done = wasm32::node_pairs(key_lanes, children, out);
    }
    let _ = (isa, key_lanes, &mut done);
    assert!(done <= children.len() / 2);
    done
}

#[inline(always)]
fn wide_batch(isa: Isa, key_lanes: &[u64; 4], inputs: &[u8], input_len: usize, out: &mut [Digest]) -> usize {
    assert!(inputs.len() == input_len * out.len());
    let mut done = 0;
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if isa == Isa::NeonAesSha3 {
        done = unsafe { aarch64::hash_batch(key_lanes, inputs, input_len, out) };
    }
    #[cfg(target_arch = "x86_64")]
    if isa != Isa::Portable {
        done = x86_64::hash_batch(isa, key_lanes, inputs, input_len, out);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if isa != Isa::Portable {
        done = wasm32::hash_batch(key_lanes, inputs, input_len, out);
    }
    let _ = (isa, key_lanes, &mut done);
    assert!(done <= out.len());
    done
}

pub fn hash_nodes(isa: Isa, key_lanes: &[u64; 4], children: &[Digest], out: &mut [Digest]) {
    assert!(out.len() == children.len().div_ceil(2));
    assert!(isa.is_supported());
    let done = wide_parents(isa, key_lanes, children, out);
    let permute = permute_fn(isa);
    let (pairs, single) = children[2 * done..].as_chunks::<2>();
    let rem = &mut out[done..];
    assert!(rem.len() == pairs.len() + single.len());
    for (pair, dst) in pairs.iter().zip(rem.iter_mut()) {
        *dst = portable::keccak256_node_pair(key_lanes, &pair[0], &pair[1], permute);
    }
    if let Some(last) = single.first() {
        rem[pairs.len()] = portable::keccak256_with_key_lanes(key_lanes, last, permute);
    }
}

pub fn hash_equal_len_batch(
    isa: Isa,
    key_lanes: &[u64; 4],
    inputs: &[u8],
    input_len: usize,
    out: &mut [Digest],
) {
    assert!(inputs.len() == input_len * out.len());
    assert!(isa.is_supported());
    let done = wide_batch(isa, key_lanes, inputs, input_len, out);
    let permute = permute_fn(isa);
    let mut offset = done * input_len;
    for dst in &mut out[done..] {
        *dst = portable::keccak256_with_key_lanes(key_lanes, &inputs[offset..offset + input_len], permute);
        offset += input_len;
    }
    assert!(offset == inputs.len());
}
