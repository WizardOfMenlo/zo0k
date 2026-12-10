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
pub fn keccak256_with_key_lanes(isa: Isa, key_lanes: &[u64; 4], input: &[u8]) -> [u8; OUT_LEN] {
    portable::keccak256_with_key_lanes(key_lanes, input, permute_fn(isa))
}

#[inline(always)]
pub fn keccak256_node_pair(
    isa: Isa,
    key_lanes: &[u64; 4],
    left: &[u8; 32],
    right: &[u8; 32],
) -> [u8; OUT_LEN] {
    portable::keccak256_node_pair(key_lanes, left, right, permute_fn(isa))
}

#[inline(always)]
pub fn keccak256_node_pair_2x(
    isa: Isa,
    key_lanes: &[u64; 4],
    children: &[[u8; 32]; 4],
) -> [[u8; OUT_LEN]; 2] {
    assert!(isa.is_supported());
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if isa == Isa::NeonAesSha3 {
        return unsafe { aarch64::keccak256_node_pair_2x(key_lanes, children) };
    }
    portable::keccak256_node_pair_2x(key_lanes, children, portable::keccak_f1600)
}

#[inline(always)]
pub fn keccak256_domain_2x(isa: Isa, key_lanes: &[u64; 4], in0: &[u8], in1: &[u8]) -> [[u8; OUT_LEN]; 2] {
    assert!(isa.is_supported());
    assert!(in0.len() == in1.len());
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if isa == Isa::NeonAesSha3 {
        return unsafe { aarch64::keccak256_domain_2x(key_lanes, in0, in1) };
    }
    portable::keccak256_domain_2x(key_lanes, in0, in1, portable::keccak_f1600)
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
        return wasm32::find_pow_nonce(isa, key_lanes, seed, bits, start, count);
    }
    portable::find_pow_nonce(key_lanes, seed, bits, start, count)
}

#[inline(always)]
pub fn hash_rows_direct<F: Field>(
    isa: Isa,
    key_lanes: &[u64; 4],
    rows: &[Vec<F>],
    start: usize,
    out: &mut [Digest],
) -> usize {
    assert!(isa.is_supported());
    assert!(!rows.is_empty());
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if isa == Isa::NeonAesSha3 && (F::BYTES == 16 || F::BYTES == 32) {
        let (o3, rem3) = out.as_chunks_mut::<3>();
        if !o3.is_empty() {
            unsafe { aarch64::hash_rows_3x_direct(key_lanes, rows, start, o3) };
        }
        let d3 = o3.len() * 3;
        let (o2, _) = rem3.as_chunks_mut::<2>();
        if !o2.is_empty() {
            unsafe { aarch64::hash_rows_2x_direct(key_lanes, rows, start + d3, o2) };
        }
        return d3 + o2.len() * 2;
    }
    let _ = (key_lanes, start, out);
    0
}

#[inline(always)]
fn wide_parents(isa: Isa, key_lanes: &[u64; 4], children: &[Digest], out: &mut [Digest]) -> usize {
    assert!(out.len() == children.len().div_ceil(2));
    #[cfg(target_arch = "x86_64")]
    let done = x86_64::node_pairs(isa, key_lanes, children, out);
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let done = wasm32::node_pairs(isa, key_lanes, children, out);
    #[cfg(not(any(target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128"))))]
    let done = {
        let _ = (isa, key_lanes);
        0
    };
    assert!(done <= children.len() / 2);
    done
}

#[inline(always)]
fn wide_batch(isa: Isa, key_lanes: &[u64; 4], inputs: &[u8], input_len: usize, out: &mut [Digest]) -> usize {
    assert!(inputs.len() == input_len * out.len());
    #[cfg(target_arch = "x86_64")]
    let done = x86_64::hash_batch(isa, key_lanes, inputs, input_len, out);
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let done = wasm32::hash_batch(isa, key_lanes, inputs, input_len, out);
    #[cfg(not(any(target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128"))))]
    let done = {
        let _ = (isa, key_lanes);
        0
    };
    assert!(done <= out.len());
    done
}

pub fn hash_nodes(isa: Isa, key_lanes: &[u64; 4], children: &[Digest], out: &mut [Digest]) {
    assert!(out.len() == children.len().div_ceil(2));
    assert!(isa.is_supported());
    let done = wide_parents(isa, key_lanes, children, out);
    let (children, out) = (&children[2 * done..], &mut out[done..]);
    let (c2, c_rem2) = children.as_chunks::<4>();
    let (o2, o_rem2) = out.split_at_mut(c2.len() * 2);
    for (grp, dst) in c2.iter().zip(o2.as_chunks_mut::<2>().0.iter_mut()) {
        *dst = keccak256_node_pair_2x(isa, key_lanes, grp);
    }
    let (pairs, single) = c_rem2.as_chunks::<2>();
    assert!(o_rem2.len() == pairs.len() + single.len());
    for (pair, dst) in pairs.iter().zip(o_rem2.iter_mut()) {
        *dst = keccak256_node_pair(isa, key_lanes, &pair[0], &pair[1]);
    }
    if let Some(last) = single.first() {
        o_rem2[pairs.len()] = keccak256_with_key_lanes(isa, key_lanes, last);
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
    let (inputs, out) = (&inputs[done * input_len..], &mut out[done..]);
    let (o2, o_rem2) = out.as_chunks_mut::<2>();
    let mut offset = 0;
    for dst in o2 {
        let s0 = &inputs[offset..offset + input_len];
        let s1 = &inputs[offset + input_len..offset + 2 * input_len];
        *dst = keccak256_domain_2x(isa, key_lanes, s0, s1);
        offset += 2 * input_len;
    }
    for dst in o_rem2 {
        *dst = keccak256_with_key_lanes(isa, key_lanes, &inputs[offset..offset + input_len]);
        offset += input_len;
    }
    assert!(offset == inputs.len());
}
