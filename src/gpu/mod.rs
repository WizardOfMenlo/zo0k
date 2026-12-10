use crate::arch::blake3::portable::{CHUNK_END, CHUNK_START, IV, KEYED_HASH, ROOT};
use crate::error::{Error, Result};
use crate::field::{Field, Gf2_128, Gf2_256};
use crate::hash::{Blake3, Digest, Domain, Hasher, Keccak256};
use std::any::TypeId;
use std::fmt;
use std::sync::Arc;

#[cfg(not(target_os = "macos"))]
mod absent;
#[cfg(target_os = "macos")]
mod metal;
#[cfg(target_os = "macos")]
mod shaders;

#[cfg(not(target_os = "macos"))]
use absent::Device;
#[cfg(target_os = "macos")]
use metal::Device;

pub const POW_DISPATCH_NONCES_MAX: u64 = 1 << 26;
pub const POW_DISPATCH_NONCES_MIN: u64 = 1 << 16;
const POW_THREAD_NONCES: u32 = 4;
pub const POW_THREAD_NONCES_FROM: u64 = 1 << 20;
const POW_DISPATCH_SHIFT: u32 = 1;
const POW_INPUT_BYTES: u32 = 40;
const BLAKE3_PARAMS_BYTES: usize = 128;
const KECCAK_PARAMS_BYTES: usize = 88;
const MERKLE_PARAMS_BYTES: usize = 96;
pub const MERKLE_ROWS_MAX: usize = 512;
pub const MERKLE_SKIP_MAX: usize = 5;
pub const MERKLE_GPU_BYTES_MIN: usize = 8 << 20;

pub(crate) const fn interleave_u64(x: u64) -> [u32; 2] {
    const fn compact(mut v: u32) -> u32 {
        v &= 0x5555_5555;
        v = (v | (v >> 1)) & 0x3333_3333;
        v = (v | (v >> 2)) & 0x0f0f_0f0f;
        v = (v | (v >> 4)) & 0x00ff_00ff;
        (v | (v >> 8)) & 0x0000_ffff
    }
    let lo = x as u32;
    let hi = (x >> 32) as u32;
    [compact(lo) | (compact(hi) << 16), compact(lo >> 1) | (compact(hi >> 1) << 16)]
}

fn blake3_g(state: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize, x: u32, y: u32) {
    assert!(a < 16 && b < 16 && c < 16 && d < 16);
    state[a] = state[a].wrapping_add(state[b]).wrapping_add(x);
    state[d] = (state[d] ^ state[a]).rotate_right(16);
    state[c] = state[c].wrapping_add(state[d]);
    state[b] = (state[b] ^ state[c]).rotate_right(12);
    state[a] = state[a].wrapping_add(state[b]).wrapping_add(y);
    state[d] = (state[d] ^ state[a]).rotate_right(8);
    state[c] = state[c].wrapping_add(state[d]);
    state[b] = (state[b] ^ state[c]).rotate_right(7);
}

fn blake3_round0_init(key: [u32; 8], seed: [u32; 8]) -> [u32; 16] {
    let flags = KEYED_HASH | CHUNK_START | CHUNK_END | ROOT;
    let mut state = [
        key[0],
        key[1],
        key[2],
        key[3],
        key[4],
        key[5],
        key[6],
        key[7],
        IV[0],
        IV[1],
        IV[2],
        IV[3],
        0,
        0,
        POW_INPUT_BYTES,
        flags,
    ];
    blake3_g(&mut state, 0, 4, 8, 12, seed[0], seed[1]);
    blake3_g(&mut state, 1, 5, 9, 13, seed[2], seed[3]);
    blake3_g(&mut state, 2, 6, 10, 14, seed[4], seed[5]);
    blake3_g(&mut state, 3, 7, 11, 15, seed[6], seed[7]);
    blake3_g(&mut state, 1, 6, 11, 12, 0, 0);
    blake3_g(&mut state, 2, 7, 8, 13, 0, 0);
    blake3_g(&mut state, 3, 4, 9, 14, 0, 0);
    assert!(state[14] != POW_INPUT_BYTES || state[15] != flags);
    state
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kernel {
    PowBlake3,
    PowKeccak256,
    MerkleBlake3Single,
    MerkleBlake3,
    MerkleKeccak256,
}

impl Kernel {
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    pub(crate) const fn slot(self) -> usize {
        match self {
            Self::PowBlake3 => 0,
            Self::PowKeccak256 => 1,
            Self::MerkleBlake3Single => 2,
            Self::MerkleBlake3 => 3,
            Self::MerkleKeccak256 => 4,
        }
    }

    fn pow_of<H: Hasher>() -> Option<Self> {
        let hasher = TypeId::of::<H>();
        if hasher == TypeId::of::<Blake3>() {
            return Some(Self::PowBlake3);
        }
        (hasher == TypeId::of::<Keccak256>()).then_some(Self::PowKeccak256)
    }

    fn merkle_of<H: Hasher>() -> Option<Self> {
        let hasher = TypeId::of::<H>();
        if hasher == TypeId::of::<Blake3>() {
            return Some(Self::MerkleBlake3);
        }
        (hasher == TypeId::of::<Keccak256>()).then_some(Self::MerkleKeccak256)
    }
}

fn is_merkle_field<F: Field>() -> bool {
    cfg!(target_endian = "little")
        && (TypeId::of::<F>() == TypeId::of::<Gf2_128>() || TypeId::of::<F>() == TypeId::of::<Gf2_256>())
}

struct PowParams {
    bytes: [u8; BLAKE3_PARAMS_BYTES],
    len_bytes: usize,
}

impl PowParams {
    fn new(kernel: Kernel, seed: &Digest, bits: u32, start: u64, count: u32, thread_nonces: u32) -> Self {
        assert!((1..=64).contains(&bits));
        assert!(count >= 1 && thread_nonces >= 1);
        let mask = !0u64 << (64 - bits);
        let mut bytes = [0u8; BLAKE3_PARAMS_BYTES];
        let len_bytes = match kernel {
            Kernel::PowBlake3 => {
                let key = Domain::ProofOfWork.key_words();
                let seed_words: [u32; 8] =
                    std::array::from_fn(|i| u32::from_le_bytes(seed[4 * i..4 * i + 4].try_into().unwrap()));
                let init = blake3_round0_init(key, seed_words);
                for (chunk, word) in bytes[..64].as_chunks_mut::<4>().0.iter_mut().zip(init) {
                    *chunk = word.to_le_bytes();
                }
                bytes[64..96].copy_from_slice(seed);
                bytes[96..104].copy_from_slice(&start.to_le_bytes());
                bytes[104..108].copy_from_slice(&((mask >> 32) as u32).to_be_bytes());
                bytes[108..112].copy_from_slice(&(mask as u32).to_be_bytes());
                bytes[112..116].copy_from_slice(&count.to_le_bytes());
                bytes[116..120].copy_from_slice(&thread_nonces.to_le_bytes());
                BLAKE3_PARAMS_BYTES
            }
            Kernel::PowKeccak256 => {
                let key = Domain::ProofOfWork.key_lanes();
                for (chunk, lane) in bytes[..32].as_chunks_mut::<8>().0.iter_mut().zip(key) {
                    let [even, odd] = interleave_u64(lane);
                    chunk[..4].copy_from_slice(&even.to_le_bytes());
                    chunk[4..].copy_from_slice(&odd.to_le_bytes());
                }
                for (chunk, raw) in
                    bytes[32..64].as_chunks_mut::<8>().0.iter_mut().zip(seed.as_chunks::<8>().0)
                {
                    let [even, odd] = interleave_u64(u64::from_le_bytes(*raw));
                    chunk[..4].copy_from_slice(&even.to_le_bytes());
                    chunk[4..].copy_from_slice(&odd.to_le_bytes());
                }
                let mask_le = u64::from_le_bytes(mask.to_be_bytes());
                let [mask_even, mask_odd] = interleave_u64(mask_le);
                bytes[64..68].copy_from_slice(&mask_even.to_le_bytes());
                bytes[68..72].copy_from_slice(&mask_odd.to_le_bytes());
                bytes[72..80].copy_from_slice(&start.to_le_bytes());
                bytes[80..84].copy_from_slice(&count.to_le_bytes());
                bytes[84..88].copy_from_slice(&thread_nonces.to_le_bytes());
                KECCAK_PARAMS_BYTES
            }
            Kernel::MerkleBlake3Single | Kernel::MerkleBlake3 | Kernel::MerkleKeccak256 => {
                unreachable!("a pow kernel")
            }
        };
        assert!(len_bytes <= bytes.len());
        Self { bytes, len_bytes }
    }

    fn bytes(&self) -> &[u8] {
        &self.bytes[..self.len_bytes]
    }
}

fn merkle_params_template(
    kernel: Kernel,
    num_rows: usize,
    elem_bytes: usize,
    skip_levels: usize,
) -> [u8; MERKLE_PARAMS_BYTES] {
    assert!((1..=MERKLE_ROWS_MAX).contains(&num_rows));
    assert!((elem_bytes == 16 || elem_bytes == 32) && skip_levels <= MERKLE_SKIP_MAX);
    let mut bytes = [0u8; MERKLE_PARAMS_BYTES];
    let elem_units = match kernel {
        Kernel::MerkleBlake3Single | Kernel::MerkleBlake3 => {
            for (chunk, word) in
                bytes[..32].as_chunks_mut::<4>().0.iter_mut().zip(Domain::MerkleLeaf.key_words())
            {
                *chunk = word.to_le_bytes();
            }
            for (chunk, word) in
                bytes[32..64].as_chunks_mut::<4>().0.iter_mut().zip(Domain::MerkleNode.key_words())
            {
                *chunk = word.to_le_bytes();
            }
            (elem_bytes / 4) as u32
        }
        Kernel::MerkleKeccak256 => {
            for (chunk, lane) in
                bytes[..32].as_chunks_mut::<8>().0.iter_mut().zip(Domain::MerkleLeaf.key_lanes())
            {
                let [even, odd] = interleave_u64(lane);
                chunk[..4].copy_from_slice(&even.to_le_bytes());
                chunk[4..].copy_from_slice(&odd.to_le_bytes());
            }
            for (chunk, lane) in
                bytes[32..64].as_chunks_mut::<8>().0.iter_mut().zip(Domain::MerkleNode.key_lanes())
            {
                let [even, odd] = interleave_u64(lane);
                chunk[..4].copy_from_slice(&even.to_le_bytes());
                chunk[4..].copy_from_slice(&odd.to_le_bytes());
            }
            (elem_bytes / 8) as u32
        }
        Kernel::PowBlake3 | Kernel::PowKeccak256 => unreachable!("a merkle kernel"),
    };
    bytes[72..76].copy_from_slice(&(num_rows as u32).to_le_bytes());
    bytes[76..80].copy_from_slice(&elem_units.to_le_bytes());
    bytes[84..88].copy_from_slice(&(skip_levels as u32).to_le_bytes());
    bytes[88..92].copy_from_slice(&(1u32 << skip_levels).to_le_bytes());
    bytes
}

pub fn pow_dispatch_nonces(bits: u32) -> u64 {
    assert!((1..=64).contains(&bits));
    let expected = 1u64 << bits.saturating_add(POW_DISPATCH_SHIFT).min(62);
    let nonces = expected.clamp(POW_DISPATCH_NONCES_MIN, POW_DISPATCH_NONCES_MAX);
    assert!(nonces.is_power_of_two());
    nonces
}

#[derive(Clone)]
pub struct Gpu {
    device: Arc<Device>,
}

impl fmt::Debug for Gpu {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Gpu").field(&self.name()).finish()
    }
}

impl Gpu {
    pub fn detect() -> Option<Self> {
        Device::detect().map(|device| Self { device: Arc::new(device) })
    }

    pub fn name(&self) -> &str {
        self.device.name()
    }

    pub fn dispatches(&self) -> u64 {
        self.device.dispatches()
    }

    pub fn has_pow_kernel<H: Hasher>() -> bool {
        Kernel::pow_of::<H>().is_some()
    }

    pub fn has_merkle_kernel<H: Hasher, F: Field>() -> bool {
        Kernel::merkle_of::<H>().is_some() && is_merkle_field::<F>()
    }

    pub fn supports_merkle(&self) -> bool {
        self.device.supports_merkle()
    }

    pub fn find_pow_nonce<H: Hasher>(
        &self,
        seed: &Digest,
        bits: u32,
        start: u64,
        count: u64,
    ) -> Result<Option<u64>> {
        if bits > 64 {
            return Err(Error::InvalidInput("proof-of-work difficulty exceeds 64 bits"));
        }
        if count > 0 && start > u64::MAX - (count - 1) {
            return Err(Error::InvalidInput("proof-of-work nonce range overflows u64"));
        }
        let Some(kernel) = Kernel::pow_of::<H>() else {
            return Err(Error::InvalidInput("the gpu has no proof-of-work kernel for this hash"));
        };
        if count == 0 {
            return Ok(None);
        }
        if bits == 0 {
            return Ok(Some(start));
        }
        assert!((1..=64).contains(&bits) && count >= 1);
        let window = pow_dispatch_nonces(bits);
        let mut done = 0u64;
        for _ in 0..count.div_ceil(window) {
            let span = (count - done).min(window);
            let thread_nonces = if span >= POW_THREAD_NONCES_FROM { POW_THREAD_NONCES } else { 1 };
            let params = PowParams::new(kernel, seed, bits, start + done, span as u32, thread_nonces);
            let threads = span.div_ceil(thread_nonces as u64) as usize;
            if let Some(offset) = self.device.search(kernel, params.bytes(), threads)? {
                if offset as u64 >= span {
                    return Err(Error::Device("the gpu reports a nonce outside its window".into()));
                }
                return Ok(Some(start + done + offset as u64));
            }
            done += span;
        }
        assert!(done == count);
        Ok(None)
    }

    pub fn hash_merkle_blocks<H: Hasher, F: Field>(
        &self,
        rows: &[Vec<F>],
        start: usize,
        skip_levels: usize,
        out: &mut [Digest],
    ) -> Result<()> {
        let Some(kernel) = Kernel::merkle_of::<H>() else {
            return Err(Error::InvalidInput("the gpu has no merkle kernel for this hash"));
        };
        if !is_merkle_field::<F>() || size_of::<F>() != F::BYTES {
            return Err(Error::InvalidInput("the gpu has no merkle kernel for this field"));
        }
        if rows.is_empty() || rows.len() > MERKLE_ROWS_MAX {
            return Err(Error::InvalidInput("the row count is outside the gpu merkle limit"));
        }
        if skip_levels > MERKLE_SKIP_MAX {
            return Err(Error::InvalidInput("the skip level exceeds the gpu merkle limit"));
        }
        let block_size = 1usize << skip_levels;
        let needed = out
            .len()
            .checked_mul(block_size)
            .and_then(|cols| cols.checked_add(start))
            .ok_or(Error::InvalidInput("the merkle column range overflows"))?;
        let row_len = rows[0].len();
        if row_len < needed || rows.iter().any(|row| row.len() != row_len) {
            return Err(Error::InvalidInput("the rows do not cover the requested merkle blocks"));
        }
        if out.is_empty() {
            return Ok(());
        }
        let leaf_bytes = 8 + rows.len() * F::BYTES;
        let kernel = if kernel == Kernel::MerkleBlake3 && leaf_bytes <= 1024 {
            Kernel::MerkleBlake3Single
        } else {
            kernel
        };
        let template = merkle_params_template(kernel, rows.len(), F::BYTES, skip_levels);
        let row_bytes = row_len * F::BYTES;
        let raw_rows: Vec<(*const u8, usize)> =
            rows.iter().map(|row| (row.as_ptr().cast::<u8>(), row_bytes)).collect();
        self.device.merkle_blocks(kernel, &template, &raw_rows, start, F::BYTES, skip_levels, out)
    }
}
