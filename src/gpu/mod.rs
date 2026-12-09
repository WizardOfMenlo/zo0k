use crate::error::{Error, Result};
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
const BLAKE3_PARAMS_BYTES: usize = 96;
const KECCAK_PARAMS_BYTES: usize = 88;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PowKernel {
    Blake3,
    Keccak256,
}

impl PowKernel {
    fn of<H: Hasher>() -> Option<Self> {
        let hasher = TypeId::of::<H>();
        if hasher == TypeId::of::<Blake3>() {
            return Some(Self::Blake3);
        }
        (hasher == TypeId::of::<Keccak256>()).then_some(Self::Keccak256)
    }
}

struct PowParams {
    bytes: [u8; BLAKE3_PARAMS_BYTES],
    len_bytes: usize,
}

impl PowParams {
    fn new(kernel: PowKernel, seed: &Digest, bits: u32, start: u64, count: u32, thread_nonces: u32) -> Self {
        assert!((1..=64).contains(&bits));
        assert!(count >= 1 && thread_nonces >= 1);
        let mask = !0u64 << (64 - bits);
        let mut bytes = [0u8; BLAKE3_PARAMS_BYTES];
        let len_bytes = match kernel {
            PowKernel::Blake3 => {
                let key = Domain::ProofOfWork.key_words();
                for (chunk, word) in bytes[..32].as_chunks_mut::<4>().0.iter_mut().zip(key) {
                    *chunk = word.to_le_bytes();
                }
                bytes[32..64].copy_from_slice(seed);
                bytes[64..72].copy_from_slice(&start.to_le_bytes());
                bytes[72..76].copy_from_slice(&((mask >> 32) as u32).to_be_bytes());
                bytes[76..80].copy_from_slice(&(mask as u32).to_be_bytes());
                bytes[80..84].copy_from_slice(&count.to_le_bytes());
                bytes[84..88].copy_from_slice(&thread_nonces.to_le_bytes());
                BLAKE3_PARAMS_BYTES
            }
            PowKernel::Keccak256 => {
                let key = Domain::ProofOfWork.key_lanes();
                for (chunk, lane) in bytes[..32].as_chunks_mut::<8>().0.iter_mut().zip(key) {
                    *chunk = lane.to_le_bytes();
                }
                bytes[32..64].copy_from_slice(seed);
                bytes[64..72].copy_from_slice(&start.to_le_bytes());
                bytes[72..80].copy_from_slice(&mask.to_be_bytes());
                bytes[80..84].copy_from_slice(&count.to_le_bytes());
                bytes[84..88].copy_from_slice(&thread_nonces.to_le_bytes());
                KECCAK_PARAMS_BYTES
            }
        };
        assert!(len_bytes <= bytes.len());
        Self { bytes, len_bytes }
    }

    fn bytes(&self) -> &[u8] {
        &self.bytes[..self.len_bytes]
    }
}

pub fn pow_dispatch_nonces(bits: u32) -> u64 {
    assert!((1..=64).contains(&bits));
    let expected = 1u64 << bits.min(62);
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
        PowKernel::of::<H>().is_some()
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
        let Some(kernel) = PowKernel::of::<H>() else {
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
}
