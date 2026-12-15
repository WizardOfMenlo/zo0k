pub use super::gf2::lane128::{LANES_MAX, LaneMethods};
use super::{CacheProfile, Isa, blake3 as blake3_arch, gf2, keccak as keccak_arch};
use crate::backend::Cpu;
use crate::field::{BinaryField, Field};
use crate::hash::{Blake3, Digest, Domain, Hasher, Keccak256};
use crate::merkle::MerkleTree;
use crate::reed_solomon::{self, RsField};
use std::any::TypeId;
use std::mem::MaybeUninit;

const NODE_KEY_WORDS: [u32; 8] = Domain::MerkleNode.key_words();
const NODE_KEY_LANES: [u64; 4] = Domain::MerkleNode.key_lanes();
const LEAF_KEY_WORDS: [u32; 8] = Domain::MerkleLeaf.key_words();
const LEAF_KEY_LANES: [u64; 4] = Domain::MerkleLeaf.key_lanes();
const WORK_KEY_WORDS: [u32; 8] = Domain::ProofOfWork.key_words();
const WORK_KEY_LANES: [u64; 4] = Domain::ProofOfWork.key_lanes();

#[inline(always)]
fn is_hasher<H: Hasher, T: Hasher>() -> bool {
    TypeId::of::<H>() == TypeId::of::<T>()
}

fn as_uninit_mut<F: Field>(values: &mut [F]) -> &mut [MaybeUninit<F>] {
    unsafe { std::slice::from_raw_parts_mut(values.as_mut_ptr().cast::<MaybeUninit<F>>(), values.len()) }
}

#[inline]
pub fn inner_product<F: Field>(isa: Isa, a: &[F], b: &[F]) -> F {
    assert_eq!(a.len(), b.len());
    gf2::inner_product(isa, a, b)
}

#[inline]
pub fn round_coefficients<F: Field>(
    isa: Isa,
    a_low: &[F],
    a_high: &[F],
    b_low: &[F],
    b_high: &[F],
) -> (F, F) {
    assert!(a_low.len() == a_high.len() && b_low.len() == b_high.len() && a_low.len() == b_low.len());
    gf2::round_coefficients(isa, a_low, a_high, b_low, b_high)
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn r1cs_round_first<F: Field>(
    isa: Isa,
    a_low: &[F],
    a_high: &[F],
    b_low: &[F],
    b_high: &[F],
    eq_low: &[F],
    eq_high: &[F],
) -> [F; 4] {
    assert!(a_low.len() == a_high.len() && b_low.len() == b_high.len() && a_low.len() == b_low.len());
    assert!(eq_low.len() == eq_high.len() && eq_low.len() == a_low.len());
    gf2::r1cs_round_first(isa, a_low, a_high, b_low, b_high, eq_low, eq_high)
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn r1cs_round_general<F: Field>(
    isa: Isa,
    a_low: &[F],
    a_high: &[F],
    b_low: &[F],
    b_high: &[F],
    c_low: &[F],
    c_high: &[F],
    eq_low: &[F],
    eq_high: &[F],
) -> [F; 4] {
    assert!(a_low.len() == a_high.len() && b_low.len() == b_high.len() && a_low.len() == b_low.len());
    assert!(c_low.len() == c_high.len() && eq_low.len() == eq_high.len() && c_low.len() == a_low.len());
    assert!(eq_low.len() == a_low.len());
    gf2::r1cs_round_general(isa, a_low, a_high, b_low, b_high, c_low, c_high, eq_low, eq_high)
}

#[inline]
pub fn fold_slice<F: Field>(isa: Isa, low: &mut [F], high: &[F], challenge: F) {
    assert_eq!(low.len(), high.len());
    gf2::fold_slice(isa, low, high, challenge);
}

#[inline]
pub fn eq_extend_uninit<F: Field>(isa: Isa, low: &mut [F], high: &mut [MaybeUninit<F>], coordinate: F) {
    assert_eq!(low.len(), high.len());
    gf2::eq_extend_uninit(isa, low, high, coordinate);
}

#[inline]
pub fn eq_extend<F: Field>(isa: Isa, low: &mut [F], high: &mut [F], coordinate: F) {
    eq_extend_uninit(isa, low, as_uninit_mut(high), coordinate);
}

#[inline]
pub fn add_scaled_slice<F: Field>(isa: Isa, dst: &mut [F], src: &[F], scale: F) {
    assert_eq!(dst.len(), src.len());
    gf2::add_scaled_slice(isa, dst, src, scale);
}

#[inline]
pub fn add_scaled_4_slice<F: Field>(isa: Isa, dst: &mut [F], sources: [&[F]; 4], weights: [F; 4]) {
    assert!(sources.iter().all(|source| source.len() == dst.len()));
    let [s0, s1, s2, s3] = sources;
    let [w0, w1, w2, w3] = weights;
    gf2::add_scaled_4_slice(isa, dst, s0, w0, s1, w1, s2, w2, s3, w3);
}

#[inline]
pub fn scale_slice<F: Field>(isa: Isa, dst: &mut [F], scale: F) {
    gf2::scale_slice(isa, dst, scale);
}

#[inline]
pub fn scale_to_uninit<F: Field>(isa: Isa, dst: &mut [MaybeUninit<F>], src: &[F], scale: F) {
    assert_eq!(dst.len(), src.len());
    gf2::scale_to_uninit(isa, dst, src, scale);
}

#[inline]
pub fn scale_to<F: Field>(isa: Isa, dst: &mut [F], src: &[F], scale: F) {
    scale_to_uninit(isa, as_uninit_mut(dst), src, scale);
}

#[inline]
pub fn eval_horner<F: Field>(isa: Isa, coefficients: &[F], x: F) -> F {
    gf2::eval_horner_slice(isa, coefficients, x)
}

#[inline]
pub fn add_powers_slice<F: Field>(isa: Isa, target: &mut [F], x: F, scale: F) {
    gf2::add_powers_slice(isa, target, x, scale);
}

#[inline]
pub fn add_powers_next<F: Field>(isa: Isa, target: &mut [F], x: F, scale: F) -> F {
    gf2::add_powers_slice_next(isa, target, x, scale)
}

#[inline]
pub fn fold_power_factor<F: Field>(base: F, num_variables: usize, challenges: &[F]) -> F {
    gf2::fold_power_factor(base, num_variables, challenges)
}

#[inline]
pub fn xor_slice<F: Field>(isa: Isa, dst: &mut [F], src: &[F]) {
    assert_eq!(dst.len(), src.len());
    gf2::xor_slice(isa, dst, src);
}

#[inline]
pub fn butterfly_slice<F: BinaryField>(isa: Isa, low: &mut [F], high: &mut [F], twiddle: u128) {
    assert_eq!(low.len(), high.len());
    gf2::butterfly_slice(isa, low, high, twiddle);
}

#[inline]
pub fn butterfly_radix4<F: BinaryField>(isa: Isa, rows: [&mut [F]; 4], twiddles: [u128; 3]) {
    assert!(rows.iter().all(|row| row.len() == rows[0].len()));
    let [v0, v1, v2, v3] = rows;
    let [w, w0, w1] = twiddles;
    gf2::butterfly_radix4(isa, v0, v1, v2, v3, w, w0, w1);
}

#[inline]
pub fn transpose_butterfly_slice<F: BinaryField>(isa: Isa, low: &mut [F], high: &mut [F], twiddle: u128) {
    assert_eq!(low.len(), high.len());
    gf2::transpose_butterfly_slice(isa, low, high, twiddle);
}

#[inline]
pub fn transpose_from_low<F: BinaryField>(isa: Isa, low: &[F], high: &mut [F], twiddle: u128) {
    assert_eq!(low.len(), high.len());
    gf2::transpose_from_low(isa, low, high, twiddle);
}

#[inline]
pub fn transpose_from_high<F: BinaryField>(isa: Isa, low: &mut [F], high: &mut [F], twiddle: u128) {
    assert_eq!(low.len(), high.len());
    gf2::transpose_from_high(isa, low, high, twiddle);
}

#[inline]
pub fn transpose_radix8_outer<F: BinaryField>(
    isa: Isa,
    values: &mut [F],
    w4: u128,
    w2: [u128; 2],
    w1: [u128; 4],
) {
    assert!(values.len() >= 8 && values.len().is_multiple_of(8));
    assert!(w1[1] == (w1[0] ^ w2[0] ^ w2[1]) && w1[3] == (w1[1] ^ w1[0] ^ w1[2]));
    gf2::transpose_radix8_outer(isa, values, w4, w2, w1);
}

#[inline]
pub fn lane_methods(
    isa: Isa,
    wide: bool,
    a: &[u128; LANES_MAX],
    b: &[u128; LANES_MAX],
    c: &[u128; LANES_MAX],
) -> LaneMethods {
    let methods = gf2::lane_methods(isa, wide, a, b, c);
    assert!((1..=LANES_MAX).contains(&methods.lanes) && (wide || methods.lanes == 1));
    methods
}

pub fn encode_parts<F: RsField>(isa: Isa, profile: CacheProfile, parts: &[&[F]], len: usize) -> Vec<F> {
    assert!(isa.is_supported() && profile.is_valid());
    assert!(len as u64 <= reed_solomon::MAX_DOMAIN_SIZE);
    assert!(parts.iter().map(|part| part.len()).sum::<usize>() <= len);
    let encoded = reed_solomon::encode_parts_rs(parts, len, true, isa, profile);
    assert_eq!(encoded.len(), len);
    encoded
}

pub fn encode_batch<F: RsField, const P: usize>(
    isa: Isa,
    profile: CacheProfile,
    rows: &[[&[F]; P]],
    len: usize,
) -> Vec<Vec<F>> {
    assert!(isa.is_supported() && profile.is_valid());
    assert!(!rows.is_empty() && len as u64 <= reed_solomon::MAX_DOMAIN_SIZE);
    let encoded = reed_solomon::encode_batch_rs(rows, len, isa, profile);
    assert_eq!(encoded.len(), rows.len());
    encoded
}

pub fn encode_and_commit_batch<F: RsField, H: Hasher, const P: usize>(
    cpu: &Cpu,
    rows: &[[&[F]; P]],
    len: usize,
) -> (Vec<Vec<F>>, MerkleTree) {
    assert!(!rows.is_empty() && len > 0 && len as u64 <= reed_solomon::MAX_DOMAIN_SIZE);
    let (encoded, tree) = reed_solomon::encode_and_commit_batch_rs::<F, H, P>(rows, len, cpu);
    assert_eq!(encoded.len(), rows.len());
    (encoded, tree)
}

#[inline]
pub fn evaluate_at<F: RsField>(isa: Isa, coefficients: &[F], index: usize) -> F {
    assert!(isa.is_supported());
    assert!((index as u64) < reed_solomon::MAX_DOMAIN_SIZE);
    reed_solomon::evaluate_at_rs(coefficients, index, isa)
}

#[inline]
pub fn evaluate_at_batch<F: RsField>(
    isa: Isa,
    profile: CacheProfile,
    coefficients: &[F],
    positions: &[usize],
    out: &mut [F],
) {
    assert!(isa.is_supported() && profile.is_valid());
    assert_eq!(positions.len(), out.len());
    assert!(positions.iter().all(|&pos| (pos as u64) < reed_solomon::MAX_DOMAIN_SIZE));
    reed_solomon::evaluate_at_batch_rs(coefficients, positions, out, isa, profile);
}

pub fn add_transposed_queries<F: RsField>(
    isa: Isa,
    profile: CacheProfile,
    dst: &mut [F],
    queries: &[(usize, F)],
) {
    assert!(isa.is_supported() && profile.is_valid());
    assert!(queries.iter().all(|&(position, _)| (position as u64) < reed_solomon::MAX_DOMAIN_SIZE));
    reed_solomon::add_transposed_queries_rs(dst, queries, isa, profile);
}

pub fn hash<H: Hasher>(isa: Isa, domain: Domain, bytes: &[u8]) -> Digest {
    assert!(isa.is_supported());
    if is_hasher::<H, Blake3>() {
        return crate::blake3::keyed_hash_words_with_isa(isa, &domain.key_words(), bytes);
    }
    if is_hasher::<H, Keccak256>() {
        return keccak_arch::keccak256_with_key_lanes(isa, &domain.key_lanes(), bytes);
    }
    H::hash(domain, bytes)
}

#[inline]
pub fn hash_nodes<H: Hasher>(isa: Isa, children: &[Digest], out: &mut [Digest]) {
    assert_eq!(out.len(), children.len().div_ceil(2));
    if is_hasher::<H, Blake3>() {
        blake3_arch::hash_nodes(isa, &NODE_KEY_WORDS, children, out);
        return;
    }
    if is_hasher::<H, Keccak256>() {
        keccak_arch::hash_nodes(isa, &NODE_KEY_LANES, children, out);
        return;
    }
    assert!(isa.is_supported());
    H::hash_nodes(children, out);
}

#[inline]
pub fn hash_equal_len_batch<H: Hasher>(
    isa: Isa,
    domain: Domain,
    inputs: &[u8],
    input_len: usize,
    out: &mut [Digest],
) {
    assert_eq!(inputs.len(), input_len * out.len());
    if is_hasher::<H, Blake3>() {
        blake3_arch::hash_equal_len_batch(isa, &domain.key_words(), inputs, input_len, out);
        return;
    }
    if is_hasher::<H, Keccak256>() {
        keccak_arch::hash_equal_len_batch(isa, &domain.key_lanes(), inputs, input_len, out);
        return;
    }
    assert!(isa.is_supported());
    H::hash_equal_len_batch(domain, inputs, input_len, out);
}

fn hash_rows_direct<H: Hasher, F: Field, S: AsRef<[F]>>(
    isa: Isa,
    rows: &[S],
    slice_start: usize,
    leaf_start: usize,
    out: &mut [Digest],
) -> usize {
    assert!(!rows.is_empty());
    let done = if is_hasher::<H, Blake3>() {
        blake3_arch::hash_rows_direct(isa, &LEAF_KEY_WORDS, rows, slice_start, leaf_start, out)
    } else if is_hasher::<H, Keccak256>() {
        keccak_arch::hash_rows_direct(isa, &LEAF_KEY_LANES, rows, slice_start, leaf_start, out)
    } else {
        0
    };
    assert!(done <= out.len());
    done
}

pub fn hash_row_slices<H: Hasher, F: Field, S: AsRef<[F]>>(
    isa: Isa,
    profile: CacheProfile,
    rows: &[S],
    slice_start: usize,
    leaf_start: usize,
    scratch: &mut Vec<u8>,
    out: &mut [Digest],
) {
    assert!(isa.is_supported() && profile.is_valid());
    assert!(!rows.is_empty() && rows.iter().all(|row| slice_start + out.len() <= row.as_ref().len()));
    let count = out.len();
    let done = hash_rows_direct::<H, F, S>(isa, rows, slice_start, leaf_start, out);
    if done == count {
        return;
    }
    crate::merkle::hash_rows_scratch_with(
        rows,
        slice_start + done,
        leaf_start + done,
        count - done,
        profile,
        isa.hash_lanes(),
        scratch,
        &mut out[done..],
        |inputs, input_len, dst| hash_equal_len_batch::<H>(isa, Domain::MerkleLeaf, inputs, input_len, dst),
    );
}

pub fn hash_rows<H: Hasher, F: Field>(
    isa: Isa,
    profile: CacheProfile,
    rows: &[Vec<F>],
    start: usize,
    scratch: &mut Vec<u8>,
    out: &mut [Digest],
) {
    assert!(isa.is_supported() && profile.is_valid());
    assert!(!rows.is_empty() && rows.iter().all(|row| start + out.len() <= row.len()));
    if !is_hasher::<H, Blake3>() && !is_hasher::<H, Keccak256>() {
        H::hash_rows_range(rows, start, out.len(), scratch, out);
        return;
    }
    hash_row_slices::<H, F, Vec<F>>(isa, profile, rows, start, start, scratch, out);
}

#[inline]
pub fn pow_bits<H: Hasher>(isa: Isa, seed: &Digest, nonce: u64) -> u32 {
    assert!(isa.is_supported());
    let bits = if is_hasher::<H, Keccak256>() {
        keccak_arch::pow_bits(isa, &WORK_KEY_LANES, seed, nonce)
    } else {
        H::pow_bits(seed, nonce)
    };
    assert!(bits <= 64);
    bits
}

#[inline]
pub fn find_pow_nonce<H: Hasher>(
    isa: Isa,
    seed: &Digest,
    bits: u32,
    start: u64,
    count: usize,
) -> Option<u64> {
    assert!(bits <= 64 && (count == 0 || start <= u64::MAX - (count as u64 - 1)));
    if is_hasher::<H, Blake3>() {
        return blake3_arch::find_pow_nonce(isa, &WORK_KEY_WORDS, seed, bits, start, count);
    }
    if is_hasher::<H, Keccak256>() {
        return keccak_arch::find_pow_nonce(isa, &WORK_KEY_LANES, seed, bits, start, count);
    }
    assert!(isa.is_supported());
    H::find_pow_nonce(seed, bits, start, count)
}
