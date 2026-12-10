use super::portable;
use crate::arch::Isa;
use crate::hash::Digest;

pub(crate) fn node_pairs(isa: Isa, key_lanes: &[u64; 4], children: &[Digest], out: &mut [Digest]) -> usize {
    assert!(isa.is_supported());
    assert!(out.len() == children.len().div_ceil(2));
    let _ = key_lanes;
    0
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
    let _ = key_lanes;
    0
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
    portable::find_pow_nonce(key_lanes, seed, bits, start, count)
}
