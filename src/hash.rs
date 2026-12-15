use crate::arch::blake3 as blake3_arch;
use crate::arch::keccak as keccak_arch;
use crate::arch::{CacheProfile, Isa};
use crate::field::Field;

pub type Digest = [u8; DIGEST_BYTES];

pub const DIGEST_BYTES: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Domain {
    MerkleLeaf,
    MerkleNode,
    Transcript,
    Challenge,
    ProofOfWork,
}

impl Domain {
    const fn key(self) -> [u8; 32] {
        let label = match self {
            Self::MerkleLeaf => "zo0k/merkle-leaf",
            Self::MerkleNode => "zo0k/merkle-node",
            Self::Transcript => "zo0k/transcript",
            Self::Challenge => "zo0k/challenge",
            Self::ProofOfWork => "zo0k/proof-of-work",
        }
        .as_bytes();
        let mut key = [b'.'; 32];
        let mut i = 0;
        while i < label.len() {
            key[i] = label[i];
            i += 1;
        }
        key
    }

    pub(crate) const fn key_words(self) -> [u32; 8] {
        crate::blake3::words_from_key(&self.key())
    }

    pub(crate) const fn key_lanes(self) -> [u64; 4] {
        crate::keccak::lanes_from_32(&self.key())
    }
}

fn hash_rows_scratch<H: Hasher, F: Field>(
    rows: &[Vec<F>],
    start: usize,
    count: usize,
    scratch: &mut Vec<u8>,
    out: &mut [Digest],
) {
    assert!(!rows.is_empty());
    assert!(out.len() == count);
    crate::merkle::hash_rows_scratch_with(
        rows,
        start,
        start,
        count,
        CacheProfile::detect(),
        Isa::detect().hash_lanes(),
        scratch,
        out,
        |inputs, input_len, dst| H::hash_equal_len_batch(Domain::MerkleLeaf, inputs, input_len, dst),
    );
}

pub trait Hasher: Clone + Send + Sync + 'static {
    const NAME: &'static str;
    const POW_CHUNK_NONCES: usize = 1024;

    fn new(domain: Domain) -> Self;

    fn update(&mut self, bytes: &[u8]);

    fn finalize(self) -> Digest;

    fn hash(domain: Domain, bytes: &[u8]) -> Digest {
        let mut hasher = Self::new(domain);
        hasher.update(bytes);
        hasher.finalize()
    }

    fn hash_challenge(seed: &Digest, counter: u64) -> Digest {
        let mut input = [0u8; DIGEST_BYTES + 8];
        input[..DIGEST_BYTES].copy_from_slice(seed);
        input[DIGEST_BYTES..].copy_from_slice(&counter.to_le_bytes());
        Self::hash(Domain::Challenge, &input)
    }

    fn hash_nodes(children: &[Digest], out: &mut [Digest]) {
        assert!(out.len() == children.len().div_ceil(2));
        for (dst, pair) in out.iter_mut().zip(children.chunks(2)) {
            *dst = Self::hash(Domain::MerkleNode, pair.as_flattened());
        }
    }

    fn hash_equal_len_batch(domain: Domain, inputs: &[u8], input_len: usize, out: &mut [Digest]) {
        assert!(inputs.len() == input_len * out.len());
        if input_len == 0 {
            let digest = Self::hash(domain, &[]);
            out.fill(digest);
            return;
        }
        for (dst, chunk) in out.iter_mut().zip(inputs.chunks_exact(input_len)) {
            *dst = Self::hash(domain, chunk);
        }
    }

    fn hash_rows_range<F: Field>(
        rows: &[Vec<F>],
        start: usize,
        count: usize,
        scratch: &mut Vec<u8>,
        out: &mut [Digest],
    ) {
        hash_rows_scratch::<Self, F>(rows, start, count, scratch, out);
    }

    fn pow_bits(seed: &Digest, nonce: u64) -> u32 {
        let mut input = [0u8; DIGEST_BYTES + 8];
        input[..DIGEST_BYTES].copy_from_slice(seed);
        input[DIGEST_BYTES..].copy_from_slice(&nonce.to_le_bytes());
        let digest = Self::hash(Domain::ProofOfWork, &input);
        let bits = u64::from_be_bytes(digest[..8].try_into().expect("eight bytes")).leading_zeros();
        assert!(bits <= 64);
        bits
    }

    fn find_pow_nonce(seed: &Digest, bits: u32, start: u64, count: usize) -> Option<u64> {
        assert!(bits <= 64);
        assert!(count == 0 || start <= u64::MAX - (count as u64 - 1));
        for offset in 0..count {
            let nonce = start + offset as u64;
            if Self::pow_bits(seed, nonce) >= bits {
                return Some(nonce);
            }
        }
        None
    }
}

#[derive(Clone)]
pub struct Blake3(crate::blake3::Hasher);

impl Hasher for Blake3 {
    const NAME: &'static str = "blake3";
    const POW_CHUNK_NONCES: usize = 4096;

    fn new(domain: Domain) -> Self {
        Self(crate::blake3::Hasher::new_keyed_words(domain.key_words()))
    }

    fn update(&mut self, bytes: &[u8]) {
        self.0.update(bytes);
    }

    fn finalize(self) -> Digest {
        self.0.finalize()
    }

    fn hash(domain: Domain, bytes: &[u8]) -> Digest {
        crate::blake3::keyed_hash_words(&domain.key_words(), bytes)
    }

    fn hash_challenge(seed: &Digest, counter: u64) -> Digest {
        const KEY: [u32; 8] = Domain::Challenge.key_words();
        blake3_arch::hash_challenge_words(&KEY, seed, counter)
    }

    fn hash_nodes(children: &[Digest], out: &mut [Digest]) {
        const KEY: [u32; 8] = Domain::MerkleNode.key_words();
        blake3_arch::hash_nodes(Isa::detect(), &KEY, children, out);
    }

    fn hash_equal_len_batch(domain: Domain, inputs: &[u8], input_len: usize, out: &mut [Digest]) {
        let key = domain.key_words();
        blake3_arch::hash_equal_len_batch(Isa::detect(), &key, inputs, input_len, out);
    }

    fn hash_rows_range<F: Field>(
        rows: &[Vec<F>],
        start: usize,
        count: usize,
        scratch: &mut Vec<u8>,
        out: &mut [Digest],
    ) {
        assert!(!rows.is_empty());
        assert!(out.len() == count);
        const KEY: [u32; 8] = Domain::MerkleLeaf.key_words();
        let done = blake3_arch::hash_rows_direct(Isa::detect(), &KEY, rows, start, start, out);
        if done < count {
            hash_rows_scratch::<Self, F>(rows, start + done, count - done, scratch, &mut out[done..]);
        }
    }

    fn pow_bits(seed: &Digest, nonce: u64) -> u32 {
        const KEY: [u32; 8] = Domain::ProofOfWork.key_words();
        blake3_arch::pow_bits_with_key_words(&KEY, seed, nonce)
    }

    fn find_pow_nonce(seed: &Digest, bits: u32, start: u64, count: usize) -> Option<u64> {
        const KEY: [u32; 8] = Domain::ProofOfWork.key_words();
        blake3_arch::find_pow_nonce(Isa::detect(), &KEY, seed, bits, start, count)
    }
}

#[derive(Clone)]
pub struct Keccak256(crate::keccak::Keccak256);

impl Hasher for Keccak256 {
    const NAME: &'static str = "keccak256";
    const POW_CHUNK_NONCES: usize = 768;

    fn new(domain: Domain) -> Self {
        Self(crate::keccak::Keccak256::new_with_prefix(&domain.key()))
    }

    fn update(&mut self, bytes: &[u8]) {
        self.0.update(bytes);
    }

    fn finalize(self) -> Digest {
        self.0.finalize()
    }

    fn hash(domain: Domain, bytes: &[u8]) -> Digest {
        keccak_arch::keccak256_with_key_lanes(Isa::detect(), &domain.key_lanes(), bytes)
    }

    fn hash_challenge(seed: &Digest, counter: u64) -> Digest {
        const KEY: [u64; 4] = Domain::Challenge.key_lanes();
        keccak_arch::hash_challenge_lanes(Isa::detect(), &KEY, seed, counter)
    }

    fn hash_nodes(children: &[Digest], out: &mut [Digest]) {
        const KEY: [u64; 4] = Domain::MerkleNode.key_lanes();
        keccak_arch::hash_nodes(Isa::detect(), &KEY, children, out);
    }

    fn hash_equal_len_batch(domain: Domain, inputs: &[u8], input_len: usize, out: &mut [Digest]) {
        let key = domain.key_lanes();
        keccak_arch::hash_equal_len_batch(Isa::detect(), &key, inputs, input_len, out);
    }

    fn hash_rows_range<F: Field>(
        rows: &[Vec<F>],
        start: usize,
        count: usize,
        scratch: &mut Vec<u8>,
        out: &mut [Digest],
    ) {
        assert!(!rows.is_empty());
        assert!(out.len() == count);
        const KEY: [u64; 4] = Domain::MerkleLeaf.key_lanes();
        let done = keccak_arch::hash_rows_direct(Isa::detect(), &KEY, rows, start, start, out);
        if done < count {
            hash_rows_scratch::<Self, F>(rows, start + done, count - done, scratch, &mut out[done..]);
        }
    }

    fn pow_bits(seed: &Digest, nonce: u64) -> u32 {
        const KEY: [u64; 4] = Domain::ProofOfWork.key_lanes();
        keccak_arch::pow_bits(Isa::detect(), &KEY, seed, nonce)
    }

    fn find_pow_nonce(seed: &Digest, bits: u32, start: u64, count: usize) -> Option<u64> {
        const KEY: [u64; 4] = Domain::ProofOfWork.key_lanes();
        keccak_arch::find_pow_nonce(Isa::detect(), &KEY, seed, bits, start, count)
    }
}
