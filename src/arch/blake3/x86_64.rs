use super::portable::{self, OUT_LEN};
use crate::arch::Isa;

#[inline(always)]
pub fn keyed_hash_parent_8x(
    _isa: Isa,
    key: &[u32; 8],
    children: &[[u8; 32]; 16],
    out: &mut [[u8; OUT_LEN]; 8],
) {
    portable::keyed_hash_parent_8x(key, children, out);
}

#[inline(always)]
pub fn keyed_hash_parent_4x(
    _isa: Isa,
    key: &[u32; 8],
    children: &[[u8; 32]; 8],
    out: &mut [[u8; OUT_LEN]; 4],
) {
    portable::keyed_hash_parent_4x(key, children, out);
}

#[inline(always)]
pub fn keyed_hash_8x(_isa: Isa, key: &[u32; 8], inputs: [&[u8]; 8], out: &mut [[u8; OUT_LEN]; 8]) {
    portable::keyed_hash_8x(key, inputs, out);
}

#[inline(always)]
pub fn keyed_hash_4x(_isa: Isa, key: &[u32; 8], inputs: [&[u8]; 4], out: &mut [[u8; OUT_LEN]; 4]) {
    portable::keyed_hash_4x(key, inputs, out);
}

#[inline(always)]
pub fn find_pow_nonce(
    _isa: Isa,
    key: &[u32; 8],
    seed: &[u8; 32],
    bits: u32,
    start: u64,
    count: usize,
) -> Option<u64> {
    portable::find_pow_nonce(key, seed, bits, start, count)
}
