use super::portable::{self, LANES, OUT_LEN};
use crate::arch::Isa;

#[inline(always)]
pub fn keccak_f1600(_isa: Isa, state: &mut [u64; LANES]) {
    portable::keccak_f1600(state);
}

#[inline(always)]
pub fn keccak256_node_pair_2x(
    _isa: Isa,
    key_lanes: &[u64; 4],
    children: &[[u8; 32]; 4],
) -> [[u8; OUT_LEN]; 2] {
    portable::keccak256_node_pair_2x(key_lanes, children, portable::keccak_f1600)
}

#[inline(always)]
pub fn keccak256_domain_2x(_isa: Isa, key_lanes: &[u64; 4], in0: &[u8], in1: &[u8]) -> [[u8; OUT_LEN]; 2] {
    portable::keccak256_domain_2x(key_lanes, in0, in1, portable::keccak_f1600)
}

#[inline(always)]
pub fn find_pow_nonce(
    _isa: Isa,
    key_lanes: &[u64; 4],
    seed: &[u8; 32],
    bits: u32,
    start: u64,
    count: usize,
) -> Option<u64> {
    portable::find_pow_nonce(key_lanes, seed, bits, start, count)
}
