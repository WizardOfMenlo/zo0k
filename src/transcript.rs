use crate::arch::{Isa, kernels};
use crate::backend::Cpu;
use crate::error::{Error, Result};
use crate::field::Field;
use crate::gpu::{Gpu, limits};
use crate::hash::{DIGEST_BYTES, Digest, Domain, Hasher};
use crate::parallel;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicU64, Ordering};

pub const NONCE_BYTES: usize = 8;

const PROTOCOL_TAG: &[u8] = b"zo0k/v1";
const SPONGE_FLUSH_BYTES: usize = 64 * 1024 + 64;
const POW_SEQUENTIAL_BITS_MAX: u32 = 11;
const POW_SEQUENTIAL_PREFIX: usize = 1536;
const POW_WINDOW_NONCES: u64 = 1u64 << 44;
const POW_GPU_SPAN_SHIFT: u32 = 6;

#[repr(align(128))]
struct CachePadded<T>(T);

struct Sponge<H> {
    hasher: Option<H>,
    buffer: Vec<u8>,
}

impl<H: Hasher> Sponge<H> {
    fn new(statement: &[u8], hint_bytes: usize) -> Self {
        let cap = statement.len().saturating_add(64).saturating_add(hint_bytes).min(SPONGE_FLUSH_BYTES);
        let mut sponge = Self { hasher: None, buffer: Vec::with_capacity(cap) };
        sponge.absorb(PROTOCOL_TAG);
        sponge.absorb(statement);
        sponge
    }

    fn flush_into_hasher(&mut self) {
        let hasher = self.hasher.get_or_insert_with(|| H::new(Domain::Transcript));
        if !self.buffer.is_empty() {
            hasher.update(&self.buffer);
            self.buffer.clear();
        }
        assert!(self.buffer.is_empty());
    }

    fn absorb(&mut self, message: &[u8]) {
        self.buffer.extend_from_slice(&(message.len() as u64).to_le_bytes());
        if self.buffer.len() + message.len() >= SPONGE_FLUSH_BYTES {
            self.flush_into_hasher();
            if message.len() >= SPONGE_FLUSH_BYTES {
                self.hasher.as_mut().expect("hasher initialized").update(message);
                return;
            }
        }
        self.buffer.extend_from_slice(message);
    }

    fn squeeze(&mut self) -> ChallengeStream<H> {
        let seed = if let Some(mut hasher) = self.hasher.take() {
            if !self.buffer.is_empty() {
                hasher.update(&self.buffer);
                self.buffer.clear();
            }
            hasher.finalize()
        } else {
            let digest = H::hash(Domain::Transcript, &self.buffer);
            self.buffer.clear();
            digest
        };
        assert!(self.hasher.is_none() && self.buffer.is_empty());
        self.buffer.extend_from_slice(&seed);
        ChallengeStream {
            seed,
            counter: 0,
            block: [0; DIGEST_BYTES],
            used: DIGEST_BYTES,
            hasher: PhantomData,
        }
    }
}

pub struct ChallengeStream<H> {
    seed: Digest,
    counter: u64,
    block: Digest,
    used: usize,
    hasher: PhantomData<H>,
}

impl<H: Hasher> ChallengeStream<H> {
    pub fn fill(&mut self, bytes: &mut [u8]) {
        let mut filled = 0;
        while filled < bytes.len() {
            if self.used == DIGEST_BYTES {
                self.block = H::hash_challenge(&self.seed, self.counter);
                self.counter += 1;
                self.used = 0;
            }
            let take = (DIGEST_BYTES - self.used).min(bytes.len() - filled);
            bytes[filled..filled + take].copy_from_slice(&self.block[self.used..self.used + take]);
            self.used += take;
            filled += take;
        }
        assert!(filled == bytes.len());
        assert!(self.used <= DIGEST_BYTES);
    }
}

pub trait Challenges {
    type Hasher: Hasher;

    fn challenge_stream(&mut self) -> ChallengeStream<Self::Hasher>;

    fn challenge_field<F: Field>(&mut self) -> F {
        let mut stream = self.challenge_stream();
        F::sample(|bytes| stream.fill(bytes))
    }

    fn challenge_fields<F: Field>(&mut self, count: usize) -> Vec<F> {
        let mut stream = self.challenge_stream();
        (0..count).map(|_| F::sample(|bytes| stream.fill(bytes))).collect()
    }

    fn challenge_nonzero_vector<F: Field>(&mut self, count: usize) -> Vec<F> {
        assert!(count > 0);
        let mut stream = self.challenge_stream();
        loop {
            let vector: Vec<F> = (0..count).map(|_| F::sample(|bytes| stream.fill(bytes))).collect();
            if vector.iter().any(|&entry| entry != F::ZERO) {
                return vector;
            }
        }
    }

    fn challenge_positions(&mut self, bound: usize, count: usize) -> Vec<usize> {
        assert!(bound > 0);
        let mask = (bound as u64).next_power_of_two() - 1;
        let mut stream = self.challenge_stream();
        (0..count)
            .map(|_| {
                loop {
                    let mut bytes = [0; 8];
                    stream.fill(&mut bytes);
                    let draw = u64::from_le_bytes(bytes) & mask;
                    if draw < bound as u64 {
                        break draw as usize;
                    }
                }
            })
            .collect()
    }
}

fn search_nonce_window<H: Hasher>(isa: Isa, seed: &Digest, bits: u32, start: u64, span: u64) -> Option<u64> {
    assert!(bits > 0 && bits <= 64);
    assert!(span > 0 && span <= POW_WINDOW_NONCES);
    let chunk = (H::POW_CHUNK_NONCES as u64).max(1);
    let workers = parallel::threads();
    if workers == 1 {
        let mut off = 0u64;
        let steps = span.div_ceil(chunk);
        for _ in 0..steps {
            let count = (span - off).min(chunk) as usize;
            if let Some(nonce) = kernels::find_pow_nonce::<H>(isa, seed, bits, start + off, count) {
                return Some(nonce);
            }
            off += count as u64;
        }
        return None;
    }
    let next_off = CachePadded(AtomicU64::new(0));
    let best_off = CachePadded(AtomicU64::new(u64::MAX));
    let max_iters = span.div_ceil(chunk).saturating_add(1);
    parallel::map_range(workers, 1, |_| {
        for _ in 0..max_iters {
            let off = next_off.0.fetch_add(chunk, Ordering::Relaxed);
            if off >= span || off >= best_off.0.load(Ordering::Relaxed) {
                break;
            }
            let count = (span - off).min(chunk) as usize;
            if let Some(nonce) = kernels::find_pow_nonce::<H>(isa, seed, bits, start + off, count) {
                best_off.0.fetch_min(nonce - start, Ordering::Relaxed);
                break;
            }
        }
    });
    let found_off = best_off.0.into_inner();
    (found_off < span).then(|| start + found_off)
}

fn search_nonce_gpu<H: Hasher>(isa: Isa, gpu: &Gpu, seed: &Digest, bits: u32) -> Option<u64> {
    assert!((limits::POW_BITS_FLOOR..=64).contains(&bits));
    let span = 1u64 << (bits + POW_GPU_SPAN_SHIFT).min(POW_WINDOW_NONCES.trailing_zeros());
    let nonce = gpu.find_pow_nonce::<H>(seed, bits, 0, span).ok().flatten()?;
    assert!(nonce < span && span <= POW_WINDOW_NONCES);
    if kernels::pow_bits::<H>(isa, seed, nonce) < bits {
        gpu.retire();
        assert!(gpu.is_retired());
        return None;
    }
    Some(nonce)
}

fn search_nonce<H: Hasher>(isa: Isa, gpu: Option<&Gpu>, seed: &Digest, bits: u32) -> u64 {
    assert!(bits <= 64, "a proof-of-work hash has 64 bits");
    if let Some(gpu) = gpu
        && gpu.pow_bits_min::<H>(isa, parallel::threads()).is_some_and(|min| bits >= min)
        && let Some(nonce) = search_nonce_gpu::<H>(isa, gpu, seed, bits)
    {
        return nonce;
    }
    let nonce = search_nonce_cpu::<H>(isa, seed, bits);
    assert!(kernels::pow_bits::<H>(isa, seed, nonce) >= bits);
    nonce
}

fn search_nonce_cpu<H: Hasher>(isa: Isa, seed: &Digest, bits: u32) -> u64 {
    assert!(bits <= 64, "a proof-of-work hash has 64 bits");
    if bits == 0 {
        return 0;
    }
    let mut start = 0u64;
    if bits <= POW_SEQUENTIAL_BITS_MAX {
        if let Some(nonce) = kernels::find_pow_nonce::<H>(isa, seed, bits, 0, POW_SEQUENTIAL_PREFIX) {
            return nonce;
        }
        start = POW_SEQUENTIAL_PREFIX as u64;
    }
    let max_windows = u64::MAX / POW_WINDOW_NONCES + 2;
    for _ in 0..max_windows {
        let remaining = u64::MAX - start;
        let span = if remaining >= POW_WINDOW_NONCES { POW_WINDOW_NONCES } else { remaining };
        if span > 0
            && let Some(nonce) = search_nonce_window::<H>(isa, seed, bits, start, span)
        {
            assert!(kernels::pow_bits::<H>(isa, seed, nonce) >= bits);
            return nonce;
        }
        if remaining < POW_WINDOW_NONCES {
            if kernels::pow_bits::<H>(isa, seed, u64::MAX) >= bits {
                return u64::MAX;
            }
            break;
        }
        start += POW_WINDOW_NONCES;
    }
    panic!("some nonce meets the difficulty")
}

pub struct ProverTranscript<H> {
    sponge: Sponge<H>,
    proof: Vec<u8>,
    gpu: Option<Gpu>,
}

impl<H: Hasher> ProverTranscript<H> {
    pub fn new(statement: &[u8]) -> Self {
        Self { sponge: Sponge::new(statement, 0), proof: Vec::new(), gpu: None }
    }

    pub fn with_gpu(mut self, gpu: Option<Gpu>) -> Self {
        self.gpu = gpu;
        self
    }

    pub fn send_bytes(&mut self, message: &[u8]) {
        self.sponge.absorb(message);
        self.proof.extend_from_slice(message);
    }

    pub fn send_digest(&mut self, digest: &Digest) {
        self.send_bytes(digest);
    }

    pub fn send_field<F: Field>(&mut self, element: F) {
        self.send_fields(&[element]);
    }

    pub fn send_fields<F: Field>(&mut self, elements: &[F]) {
        let start = self.proof.len();
        let len_bytes = elements.len().checked_mul(F::BYTES).expect("encoded fields fit in memory");
        self.proof.resize(start + len_bytes, 0);
        for (chunk, element) in self.proof[start..].chunks_exact_mut(F::BYTES).zip(elements) {
            element.write_bytes(chunk);
        }
        self.sponge.absorb(&self.proof[start..]);
        assert!(self.proof.len() == start + len_bytes);
    }

    pub fn prove_work(&mut self, cpu: &Cpu, bits: u32) {
        if bits == 0 {
            return;
        }
        let mut seed = [0; DIGEST_BYTES];
        self.sponge.squeeze().fill(&mut seed);
        let nonce = search_nonce::<H>(cpu.isa(), self.gpu.as_ref(), &seed, bits);
        self.send_bytes(&nonce.to_le_bytes());
    }

    pub fn finish(self) -> Vec<u8> {
        self.proof
    }
}

impl<H: Hasher> Challenges for ProverTranscript<H> {
    type Hasher = H;

    fn challenge_stream(&mut self) -> ChallengeStream<H> {
        self.sponge.squeeze()
    }
}

pub struct VerifierTranscript<'a, H> {
    sponge: Sponge<H>,
    proof: &'a [u8],
}

impl<'a, H: Hasher> VerifierTranscript<'a, H> {
    pub fn new(statement: &[u8], proof: &'a [u8]) -> Self {
        Self { sponge: Sponge::new(statement, proof.len()), proof }
    }

    pub fn remaining_len_bytes(&self) -> usize {
        self.proof.len()
    }

    pub fn read_bytes(&mut self, len: usize) -> Result<&'a [u8]> {
        let (message, rest) =
            self.proof.split_at_checked(len).ok_or(Error::InvalidProof("the proof is too short"))?;
        self.proof = rest;
        self.sponge.absorb(message);
        Ok(message)
    }

    pub fn read_digest(&mut self) -> Result<Digest> {
        Ok(self.read_bytes(DIGEST_BYTES)?.try_into().unwrap())
    }

    pub fn read_field<F: Field>(&mut self) -> Result<F> {
        let bytes = self.read_bytes(F::BYTES)?;
        F::from_bytes(bytes).ok_or(Error::InvalidProof("a field element is not encoded canonically"))
    }

    pub fn read_fields<F: Field>(&mut self, count: usize) -> Result<Vec<F>> {
        let len = count.checked_mul(F::BYTES).ok_or(Error::InvalidProof("the proof is too short"))?;
        self.read_bytes(len)?
            .chunks_exact(F::BYTES)
            .map(|chunk| {
                F::from_bytes(chunk).ok_or(Error::InvalidProof("a field element is not encoded canonically"))
            })
            .collect()
    }

    pub fn check_work(&mut self, bits: u32) -> Result<()> {
        if bits == 0 {
            return Ok(());
        }
        let mut seed = [0; DIGEST_BYTES];
        self.sponge.squeeze().fill(&mut seed);
        let nonce = u64::from_le_bytes(self.read_bytes(NONCE_BYTES)?.try_into().unwrap());
        if H::pow_bits(&seed, nonce) < bits {
            return Err(Error::InvalidProof("the proof of work is invalid"));
        }
        Ok(())
    }

    pub fn finish(self) -> Result<()> {
        if self.proof.is_empty() { Ok(()) } else { Err(Error::InvalidProof("the proof is too long")) }
    }
}

impl<H: Hasher> Challenges for VerifierTranscript<'_, H> {
    type Hasher = H;

    fn challenge_stream(&mut self) -> ChallengeStream<H> {
        self.sponge.squeeze()
    }
}
