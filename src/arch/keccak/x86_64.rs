mod avx2;
mod avx512;

use super::portable;
use crate::arch::Isa;
use crate::hash::Digest;

const _: () = assert!(avx512::WAYS == 2 * avx2::WAYS && avx2::WAYS == 4);

fn runs_eight_ways(isa: Isa) -> bool {
    match isa {
        Isa::Avx512Vpclmul => true,
        Isa::Avx2Vpclmul | Isa::Avx2Pclmul | Isa::SsePclmul => false,
        Isa::Portable | Isa::Neon | Isa::NeonAes | Isa::NeonAesSha3 | Isa::WasmSimd128 => false,
    }
}

fn runs_four_ways(isa: Isa) -> bool {
    match isa {
        Isa::Avx512Vpclmul | Isa::Avx2Vpclmul | Isa::Avx2Pclmul => true,
        Isa::SsePclmul => false,
        Isa::Portable | Isa::Neon | Isa::NeonAes | Isa::NeonAesSha3 | Isa::WasmSimd128 => false,
    }
}

pub(crate) fn node_pairs(isa: Isa, key_lanes: &[u64; 4], children: &[Digest], out: &mut [Digest]) -> usize {
    assert!(out.len() == children.len().div_ceil(2));
    let mut done = 0;
    if runs_eight_ways(isa) {
        done += unsafe { avx512::node_pairs(key_lanes, children, out) };
    }
    if runs_four_ways(isa) {
        done += unsafe { avx2::node_pairs(key_lanes, &children[2 * done..], &mut out[done..]) };
    }
    assert!(done <= children.len() / 2);
    done
}

pub(crate) fn hash_batch(
    isa: Isa,
    key_lanes: &[u64; 4],
    inputs: &[u8],
    input_len: usize,
    out: &mut [Digest],
) -> usize {
    assert!(inputs.len() == input_len * out.len());
    let mut done = 0;
    if runs_eight_ways(isa) {
        done += unsafe { avx512::hash_batch(key_lanes, inputs, input_len, out) };
    }
    if runs_four_ways(isa) {
        done +=
            unsafe { avx2::hash_batch(key_lanes, &inputs[done * input_len..], input_len, &mut out[done..]) };
    }
    assert!(done <= out.len());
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
    assert!(bits <= 64 && (count == 0 || start <= u64::MAX - (count as u64 - 1)));
    let (mut from, mut left) = (start, count);
    if runs_eight_ways(isa) {
        let groups = left / avx512::WAYS;
        if let Some(nonce) = unsafe { avx512::find_pow_nonce(key_lanes, seed, bits, from, groups) } {
            return Some(nonce);
        }
        let wide = groups * avx512::WAYS;
        (from, left) = (from.wrapping_add(wide as u64), left - wide);
    }
    if runs_four_ways(isa) {
        let groups = left / avx2::WAYS;
        if let Some(nonce) = unsafe { avx2::find_pow_nonce(key_lanes, seed, bits, from, groups) } {
            return Some(nonce);
        }
        let wide = groups * avx2::WAYS;
        (from, left) = (from.wrapping_add(wide as u64), left - wide);
    }
    assert!(left <= count && from.wrapping_sub(start) == (count - left) as u64);
    portable::find_pow_nonce(key_lanes, seed, bits, from, left)
}
