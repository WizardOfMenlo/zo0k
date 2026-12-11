use crate::arch::blake3::portable::{CHUNK_END, CHUNK_START, IV, KEYED_HASH, ROOT};
use crate::arch::{Isa, kernels};
use crate::error::{Error, Result};
use crate::field::{Field, Gf2_128, Gf2_256};
use crate::hash::{Blake3, Digest, Domain, Hasher, Keccak256};
use crate::reed_solomon::RsField;
use std::any::TypeId;
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

#[cfg(not(any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))))]
mod absent;
pub mod cuda;
pub mod limits;
#[cfg(target_os = "macos")]
mod metal;
#[cfg(any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64")))]
pub mod opencl;
pub mod shaders;

#[cfg(not(any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))))]
use absent::Device;
#[cfg(target_os = "macos")]
use metal::Device;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use opencl::Device;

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
pub const STAGING_BYTES_MIN: usize = 4 << 20;
pub const STAGING_BYTES_MAX: usize = 32 << 20;
const FAULT_NEVER: u64 = u64::MAX;
const METER_UPDATES_MAX: usize = 1 << 16;
pub const SELF_TEST_SEED: Digest = [0x5a; 32];
pub const SELF_TEST_BITS: u32 = 8;
pub const SELF_TEST_HIGH_WORD_FROM: u64 = 1 << 32;
pub const SELF_TEST_WINDOWS: [(u64, u64, u64); 2] =
    [(0, 1 << 16, 0), (SELF_TEST_HIGH_WORD_FROM - 4, 1 << 20, SELF_TEST_HIGH_WORD_FROM)];
const SELF_TEST_NONCES_MIN: u64 = 1 << 16;
pub const SELF_TEST_SCAN_MAX: u64 = 1 << 12;
const SELF_TEST_DEEP: [(u8, u64, u32); limits::HASHES] = [(0, 2_013_919_052, 33), (32, 2_449_924_364, 32)];
const SELF_TEST_DEEP_BEFORE: u64 = 5;
const SELF_TEST_DEEP_NONCES: u64 = 8;
const SELF_TEST_FAILS: &str = "the gpu proof-of-work kernel fails its self-test";
const RETIRED: &str = "the gpu is retired";
const NO_COMMIT_FIELD: &str = "the gpu has no device commit for this field";
const NO_COMMIT_HASH: &str = "the gpu device commit has no merkle kernel for this hash";
const OTHER_FIELD: &str = "the device rows hold another field";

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
pub enum Kernel {
    PowBlake3,
    PowKeccak256,
    MerkleBlake3Single,
    MerkleBlake3,
    MerkleKeccak256,
}

impl Kernel {
    pub const ALL: [Self; 5] = [
        Self::PowBlake3,
        Self::PowKeccak256,
        Self::MerkleBlake3Single,
        Self::MerkleBlake3,
        Self::MerkleKeccak256,
    ];

    const fn limits_index(self) -> usize {
        match self {
            Self::PowBlake3 | Self::MerkleBlake3Single | Self::MerkleBlake3 => limits::BLAKE3,
            Self::PowKeccak256 | Self::MerkleKeccak256 => limits::KECCAK256,
        }
    }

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

pub fn merkle_chunk_blocks(
    total_blocks: usize,
    num_rows: usize,
    elem_bytes: usize,
    skip_levels: usize,
) -> usize {
    assert!((1..=MERKLE_ROWS_MAX).contains(&num_rows));
    assert!((elem_bytes == 16 || elem_bytes == 32) && skip_levels <= MERKLE_SKIP_MAX);
    let block_size = 1usize << skip_levels;
    let column_bytes = num_rows * elem_bytes;
    let total_bytes = total_blocks.saturating_mul(block_size).saturating_mul(column_bytes);
    let budget_bytes = (total_bytes / 4).clamp(STAGING_BYTES_MIN, STAGING_BYTES_MAX);
    let blocks = ((budget_bytes / column_bytes).max(block_size) >> skip_levels).max(1);
    let chunk_bytes = blocks * block_size * column_bytes;
    assert!(blocks >= 1 && chunk_bytes <= budget_bytes.max(block_size * column_bytes));
    blocks
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fault {
    Fail { from_dispatch: u64 },
    Lose { from_dispatch: u64 },
    LieNonce { from_dispatch: u64 },
    LieWindow { from_dispatch: u64 },
    LieBlocks { from_dispatch: u64 },
    Refuse { from_request: u64 },
    Build,
    Corrupt,
    CorruptRow,
}

pub(crate) struct Meter {
    dispatches: AtomicU64,
    fail_from: AtomicU64,
    lose_from: AtomicU64,
    lie_nonce_from: AtomicU64,
    lie_window_from: AtomicU64,
    lie_blocks_from: AtomicU64,
    requests: AtomicU64,
    refuse_from: AtomicU64,
    refusals: AtomicU64,
    poison_build: AtomicBool,
    corrupt: AtomicBool,
    corrupt_row: AtomicBool,
    retired: AtomicBool,
    commit_bytes_seam: AtomicUsize,
    commits: AtomicU64,
    pow_proven: [OnceLock<std::result::Result<(), String>>; limits::HASHES],
}

#[cfg_attr(not(any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))), allow(dead_code))]
impl Meter {
    pub(crate) fn new() -> Self {
        let meter = Self {
            dispatches: AtomicU64::new(0),
            fail_from: AtomicU64::new(FAULT_NEVER),
            lose_from: AtomicU64::new(FAULT_NEVER),
            lie_nonce_from: AtomicU64::new(FAULT_NEVER),
            lie_window_from: AtomicU64::new(FAULT_NEVER),
            lie_blocks_from: AtomicU64::new(FAULT_NEVER),
            requests: AtomicU64::new(0),
            refuse_from: AtomicU64::new(FAULT_NEVER),
            refusals: AtomicU64::new(0),
            poison_build: AtomicBool::new(false),
            corrupt: AtomicBool::new(false),
            corrupt_row: AtomicBool::new(false),
            retired: AtomicBool::new(false),
            commit_bytes_seam: AtomicUsize::new(usize::MAX),
            commits: AtomicU64::new(0),
            pow_proven: [const { OnceLock::new() }; limits::HASHES],
        };
        assert!(meter.dispatches() == 0 && !meter.is_retired());
        assert!(meter.requests() == 0 && meter.refusals() == 0);
        meter
    }

    pub(crate) fn requests(&self) -> u64 {
        self.requests.load(Ordering::Relaxed)
    }

    pub(crate) fn refusals(&self) -> u64 {
        self.refusals.load(Ordering::Relaxed)
    }

    #[cfg_attr(not(all(target_os = "linux", target_arch = "x86_64")), allow(dead_code))]
    pub(crate) fn admits(&self) -> bool {
        let index = self.requests.fetch_add(1, Ordering::Relaxed);
        assert!(index < u64::MAX);
        index < self.refuse_from.load(Ordering::Relaxed)
    }

    #[cfg_attr(not(all(target_os = "linux", target_arch = "x86_64")), allow(dead_code))]
    pub(crate) fn starve(&self) {
        let before = self.refusals.fetch_add(1, Ordering::Relaxed);
        assert!(before < u64::MAX && self.refusals() > 0);
    }

    pub(crate) fn dispatches(&self) -> u64 {
        self.dispatches.load(Ordering::Relaxed)
    }

    pub(crate) fn is_retired(&self) -> bool {
        self.retired.load(Ordering::Relaxed)
    }

    pub(crate) fn alive(&self) -> Result<()> {
        if self.is_retired() {
            return Err(Error::Device("the gpu is retired".into()));
        }
        Ok(())
    }

    pub(crate) fn complete(&self) -> Result<()> {
        let fail_from = self.fail_from.load(Ordering::Relaxed);
        let mut index = self.dispatches.load(Ordering::Relaxed);
        for _ in 0..METER_UPDATES_MAX {
            if index >= fail_from {
                break;
            }
            let next = index + 1;
            match self.dispatches.compare_exchange(index, next, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => return Ok(()),
                Err(seen) => index = seen,
            }
        }
        self.retire();
        assert!(self.is_retired());
        if index >= fail_from {
            return Err(Error::Device("an injected fault fails the gpu dispatch".into()));
        }
        Err(Error::Device("the gpu dispatch counter is contended".into()))
    }

    pub(crate) fn retire(&self) {
        self.retired.store(true, Ordering::Relaxed);
    }

    pub(crate) fn poisoned(&self) -> bool {
        self.poison_build.load(Ordering::Relaxed)
    }

    #[cfg_attr(not(all(target_os = "linux", target_arch = "x86_64")), allow(dead_code))]
    pub(crate) fn corrupts(&self) -> bool {
        self.corrupt.load(Ordering::Relaxed)
    }

    #[cfg_attr(not(all(target_os = "linux", target_arch = "x86_64")), allow(dead_code))]
    pub(crate) fn corrupts_row(&self) -> bool {
        self.corrupt_row.load(Ordering::Relaxed)
    }

    pub(crate) fn loses(&self) -> bool {
        self.dispatches() >= self.lose_from.load(Ordering::Relaxed)
    }

    fn nonce_lies(&self) -> bool {
        self.dispatches() > self.lie_nonce_from.load(Ordering::Relaxed)
    }

    fn window_lies(&self) -> bool {
        self.dispatches() > self.lie_window_from.load(Ordering::Relaxed)
    }

    fn blocks_lie(&self) -> bool {
        self.dispatches() > self.lie_blocks_from.load(Ordering::Relaxed)
    }
}

pub fn self_test_answer<H: Hasher>(start: u64, answer_from: u64) -> Option<u64> {
    if start > u64::MAX - SELF_TEST_SCAN_MAX {
        return None;
    }
    let scan = SELF_TEST_SCAN_MAX as usize;
    let found = kernels::find_pow_nonce::<H>(Isa::Portable, &SELF_TEST_SEED, SELF_TEST_BITS, start, scan)?;
    assert!(found >= start && found - start < SELF_TEST_SCAN_MAX);
    assert!(kernels::pow_bits::<H>(Isa::Portable, &SELF_TEST_SEED, found) >= SELF_TEST_BITS);
    (found >= answer_from).then_some(found)
}

#[derive(Clone)]
pub struct Gpu {
    device: Arc<Device>,
    commit: Arc<cuda::Companion>,
}

pub struct DeviceRows {
    gpu: Gpu,
    rows: cuda::Rows,
    field: TypeId,
}

const _: fn() = || {
    fn shared<T: Send + Sync>() {}
    shared::<DeviceRows>();
};

impl fmt::Debug for Gpu {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Gpu").field(&self.name()).finish()
    }
}

impl Gpu {
    pub fn detect() -> Option<Self> {
        Device::detect()
            .map(|device| Self { device: Arc::new(device), commit: Arc::new(cuda::Companion::new()) })
    }

    pub fn name(&self) -> &str {
        self.device.name()
    }

    pub fn backend(&self) -> &'static str {
        self.device.backend()
    }

    pub fn class(&self) -> limits::Class {
        self.device.class()
    }

    pub fn dispatches(&self) -> u64 {
        self.device.meter().dispatches()
    }

    pub fn is_retired(&self) -> bool {
        self.device.meter().is_retired() || self.device.is_dead()
    }

    pub(crate) fn retire(&self) {
        self.device.meter().retire();
    }

    pub(crate) fn is_same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.device, &other.device)
    }

    pub fn memory_requests(&self) -> u64 {
        self.device.meter().requests()
    }

    pub fn inject(&self, fault: Fault) {
        let meter = self.device.meter();
        match fault {
            Fault::Fail { from_dispatch } => meter.fail_from.store(from_dispatch, Ordering::Relaxed),
            Fault::Lose { from_dispatch } => meter.lose_from.store(from_dispatch, Ordering::Relaxed),
            Fault::LieNonce { from_dispatch } => meter.lie_nonce_from.store(from_dispatch, Ordering::Relaxed),
            Fault::LieWindow { from_dispatch } => {
                meter.lie_window_from.store(from_dispatch, Ordering::Relaxed);
            }
            Fault::LieBlocks { from_dispatch } => {
                meter.lie_blocks_from.store(from_dispatch, Ordering::Relaxed);
            }
            Fault::Refuse { from_request } => meter.refuse_from.store(from_request, Ordering::Relaxed),
            Fault::Build => meter.poison_build.store(true, Ordering::Relaxed),
            Fault::Corrupt => meter.corrupt.store(true, Ordering::Relaxed),
            Fault::CorruptRow => meter.corrupt_row.store(true, Ordering::Relaxed),
        }
        assert!(!matches!(fault, Fault::Build) || meter.poisoned());
        assert!(!matches!(fault, Fault::Corrupt) || meter.corrupts());
    }

    pub fn pow_bits_min<H: Hasher>(&self, isa: Isa, threads: usize) -> Option<u32> {
        if self.is_retired() {
            return None;
        }
        let kernel = Kernel::pow_of::<H>()?;
        let entry = limits::of(self.class(), isa, threads).pow_bits_min[kernel.limits_index()]?;
        let bits = entry.max(limits::POW_BITS_FLOOR);
        assert!(bits >= limits::POW_BITS_FLOOR && bits >= entry);
        Some(bits)
    }

    pub fn merkle_bytes_min<H: Hasher>(&self, isa: Isa, threads: usize) -> Option<usize> {
        if self.is_retired() || !self.supports_merkle() {
            return None;
        }
        let kernel = Kernel::merkle_of::<H>()?;
        let entry = limits::of(self.class(), isa, threads).merkle_bytes_min[kernel.limits_index()]?;
        let bytes = entry.max(limits::MERKLE_BYTES_FLOOR);
        assert!(bytes >= limits::MERKLE_BYTES_FLOOR && bytes >= entry);
        Some(bytes)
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

    pub fn warm<H: Hasher>(&self) -> Result<()> {
        let Some(kernel) = Kernel::pow_of::<H>() else {
            return Err(Error::InvalidInput("the gpu has no proof-of-work kernel for this hash"));
        };
        if self.is_retired() {
            return Err(Error::Device(RETIRED.into()));
        }
        self.pow_ready::<H>(kernel)?;
        if self.supports_merkle()
            && let Some(merkle) = Kernel::merkle_of::<H>()
        {
            self.device.prepare(merkle)?;
            if merkle == Kernel::MerkleBlake3 {
                self.device.prepare(Kernel::MerkleBlake3Single)?;
            }
        }
        assert!(self.pow_proven::<H>(kernel).is_ok());
        Ok(())
    }

    fn pow_ready<H: Hasher>(&self, kernel: Kernel) -> Result<()> {
        assert!(Kernel::pow_of::<H>() == Some(kernel));
        self.device.prepare(kernel)?;
        self.pow_proven::<H>(kernel).map_err(Error::Device)
    }

    fn pow_proven<H: Hasher>(&self, kernel: Kernel) -> std::result::Result<(), String> {
        let slot = kernel.slot();
        assert!(slot < limits::HASHES && Kernel::pow_of::<H>() == Some(kernel));
        self.device.meter().pow_proven[slot].get_or_init(|| self.pow_self_test::<H>(kernel)).clone()
    }

    fn pow_self_test<H: Hasher>(&self, kernel: Kernel) -> std::result::Result<(), String> {
        const {
            let [(low_start, low_span, low_from), (high_start, high_span, high_from)] = SELF_TEST_WINDOWS;
            assert!(low_span >= SELF_TEST_NONCES_MIN && low_span < POW_THREAD_NONCES_FROM);
            assert!(high_span >= POW_THREAD_NONCES_FROM && high_span <= POW_DISPATCH_NONCES_MAX);
            assert!(low_start < 1 << 32 && high_start < 1 << 32 && high_start + high_span > 1 << 32);
            assert!(low_from <= low_start && high_from == SELF_TEST_HIGH_WORD_FROM && high_from == 1 << 32);
            assert!(high_start + SELF_TEST_SCAN_MAX > high_from && SELF_TEST_SCAN_MAX <= high_span);
            assert!(SELF_TEST_SCAN_MAX <= low_span && SELF_TEST_DEEP_BEFORE < SELF_TEST_DEEP_NONCES);
        };
        assert!(Kernel::pow_of::<H>() == Some(kernel) && kernel.slot() < SELF_TEST_DEEP.len());
        for (start, span, answer_from) in SELF_TEST_WINDOWS {
            let Some(expected) = self_test_answer::<H>(start, answer_from) else {
                return Err(format!(
                    "{SELF_TEST_FAILS}: the cpu has no answer from {answer_from:#x} in the window from {start:#x}"
                ));
            };
            self.self_test_window(kernel, &SELF_TEST_SEED, SELF_TEST_BITS, (start, span), expected)?;
        }
        let (seed_start, nonce, bits) = SELF_TEST_DEEP[kernel.slot()];
        let seed: Digest = std::array::from_fn(|index| seed_start + index as u8);
        assert!(nonce >= SELF_TEST_DEEP_BEFORE && (1..=64).contains(&bits));
        if kernels::pow_bits::<H>(Isa::Portable, &seed, nonce) < bits {
            return Err(format!("{SELF_TEST_FAILS}: the cpu rejects the nonce {nonce} at {bits} bits"));
        }
        let window = (nonce - SELF_TEST_DEEP_BEFORE, SELF_TEST_DEEP_NONCES);
        self.self_test_window(kernel, &seed, bits, window, nonce)
    }

    fn self_test_window(
        &self,
        kernel: Kernel,
        seed: &Digest,
        bits: u32,
        (start, span): (u64, u64),
        expected: u64,
    ) -> std::result::Result<(), String> {
        assert!((1..=64).contains(&bits));
        assert!(expected >= start && expected - start < span);
        match self.search_window(kernel, seed, bits, start, span) {
            Ok(Some(nonce)) if nonce == expected => Ok(()),
            Ok(found) => Err(format!(
                "{SELF_TEST_FAILS}: it finds {found:?} in the {span} nonces from {start:#x}, the cpu {expected}"
            )),
            Err(error) => Err(format!("{SELF_TEST_FAILS}: {error}")),
        }
    }

    fn search_window(
        &self,
        kernel: Kernel,
        seed: &Digest,
        bits: u32,
        start: u64,
        span: u64,
    ) -> Result<Option<u64>> {
        assert!((1..=64).contains(&bits));
        assert!((1..=POW_DISPATCH_NONCES_MAX).contains(&span) && start <= u64::MAX - (span - 1));
        let thread_nonces = if span >= POW_THREAD_NONCES_FROM { POW_THREAD_NONCES } else { 1 };
        let params = PowParams::new(kernel, seed, bits, start, span as u32, thread_nonces);
        let threads = span.div_ceil(thread_nonces as u64) as usize;
        let found = self.device.search(kernel, params.bytes(), threads)?;
        let found = if self.device.meter().window_lies() { Some(span as u32) } else { found };
        let Some(found) = found else {
            return Ok(None);
        };
        let mut offset = found as u64;
        if offset >= span {
            self.retire();
            assert!(self.is_retired());
            return Err(Error::Device("the gpu reports a nonce outside its window".into()));
        }
        if span > 1 && self.device.meter().nonce_lies() {
            offset = (offset + 1) % span;
        }
        assert!(offset < span);
        Ok(Some(start + offset))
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
        self.pow_ready::<H>(kernel)?;
        let window = pow_dispatch_nonces(bits);
        let mut done = 0u64;
        for _ in 0..count.div_ceil(window) {
            let span = (count - done).min(window);
            if let Some(nonce) = self.search_window(kernel, seed, bits, start + done, span)? {
                assert!(nonce >= start && nonce - start < count);
                return Ok(Some(nonce));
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

    pub fn has_commit_kernel<H: Hasher, F: Field>() -> bool {
        TypeId::of::<H>() == TypeId::of::<Blake3>() && cuda::field_words::<F>().is_some()
    }

    pub fn commit_bytes_min<H: Hasher, F: Field>(&self, isa: Isa, threads: usize) -> Option<usize> {
        if self.is_retired() || !Self::has_commit_kernel::<H, F>() {
            return None;
        }
        let words = cuda::field_words::<F>()?;
        assert!(words == 2 || words == 4);
        let entry = limits::of(self.class(), isa, threads).commit_bytes_min[limits::BLAKE3]?;
        if self.commit.failed(words) {
            return None;
        }
        let bytes = entry.max(limits::COMMIT_BYTES_FLOOR);
        assert!(bytes >= limits::COMMIT_BYTES_FLOOR && bytes >= entry);
        Some(bytes.min(self.device.meter().commit_bytes_seam.load(Ordering::Relaxed)))
    }

    pub fn lower_commit_bytes_min(&self, bytes: usize) {
        let seam = &self.device.meter().commit_bytes_seam;
        let lowered = seam.fetch_min(bytes, Ordering::Relaxed).min(bytes);
        assert!(lowered <= bytes && seam.load(Ordering::Relaxed) <= lowered);
    }

    pub fn commits(&self) -> u64 {
        self.device.meter().commits.load(Ordering::Relaxed)
    }

    pub fn commit_soft_only(&self) {
        self.commit.force_soft();
    }

    pub fn commit_tier<F: Field>(&self) -> Option<cuda::Tier> {
        let words = cuda::field_words::<F>()?;
        self.commit.tier(words)
    }

    pub fn commit_capability(&self) -> Option<(u32, u32)> {
        if self.is_retired() {
            return None;
        }
        self.commit.capability(self.name(), self.device.meter())
    }

    pub fn commit_memory_free(&self) -> Option<usize> {
        if self.is_retired() {
            return None;
        }
        self.commit.memory_free(self.name(), self.device.meter())
    }

    pub fn load_commit_image<F: Field>(&self, image: &[u8]) -> Result<()> {
        let Some(words) = cuda::field_words::<F>() else {
            return Err(Error::InvalidInput(NO_COMMIT_FIELD));
        };
        if self.is_retired() {
            return Err(Error::Device(RETIRED.into()));
        }
        self.commit.load_image(self.name(), self.device.meter(), words, image)
    }

    pub fn warm_commit<F: Field>(&self) -> Result<()> {
        let Some(words) = cuda::field_words::<F>() else {
            return Err(Error::InvalidInput(NO_COMMIT_FIELD));
        };
        if self.is_retired() {
            return Err(Error::Device(RETIRED.into()));
        }
        self.commit.warm(self.name(), self.device.meter(), words)
    }

    pub fn encode_rows<F: RsField, const P: usize>(
        &self,
        parts: &[[&[F]; P]],
        len: usize,
    ) -> Result<DeviceRows> {
        let Some(words) = cuda::field_words::<F>() else {
            return Err(Error::InvalidInput(NO_COMMIT_FIELD));
        };
        if self.is_retired() {
            return Err(Error::Device(RETIRED.into()));
        }
        let flat: Vec<&[u8]> = parts.iter().flatten().map(|part| cuda::bytes_of(part)).collect();
        assert!(flat.len() == parts.len() * P && (words == 2 || words == 4));
        let input = cuda::Input { parts: &flat, per_row: P, len };
        let rows = self.commit.encode(self.name(), self.device.meter(), words, &input)?;
        assert!(rows.shape() == (parts.len(), len) && rows.words() == words);
        Ok(DeviceRows { gpu: self.clone(), rows, field: TypeId::of::<F>() })
    }
}

impl fmt::Debug for DeviceRows {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("DeviceRows").field(&self.rows.shape()).finish()
    }
}

impl DeviceRows {
    pub fn shape(&self) -> (usize, usize) {
        let (rows, len) = self.rows.shape();
        assert!(rows >= 1 && len >= 2);
        (rows, len)
    }

    pub(crate) fn committed(&self) {
        let commits = &self.gpu.device.meter().commits;
        let before = commits.fetch_add(1, Ordering::Relaxed);
        assert!(before < u64::MAX && self.gpu.commits() > 0);
    }

    pub(crate) fn distrust(&self) {
        self.gpu.retire();
        assert!(self.gpu.is_retired());
    }

    pub(crate) fn gpu(&self) -> &Gpu {
        &self.gpu
    }

    pub(crate) fn holds<F: Field>(&self) -> Result<()> {
        assert!(self.rows.words() == 2 || self.rows.words() == 4);
        if TypeId::of::<F>() != self.field || cuda::field_words::<F>() != Some(self.rows.words()) {
            return Err(Error::InvalidInput(OTHER_FIELD));
        }
        Ok(())
    }

    pub fn block_roots<H: Hasher>(&self, skip_levels: usize) -> Result<Vec<Digest>> {
        if TypeId::of::<H>() != TypeId::of::<Blake3>() {
            return Err(Error::InvalidInput(NO_COMMIT_HASH));
        }
        if skip_levels > MERKLE_SKIP_MAX {
            return Err(Error::InvalidInput("the skip level exceeds the gpu merkle limit"));
        }
        let roots = self.rows.roots(self.gpu.device.meter(), skip_levels)?;
        assert_eq!(roots.len(), self.shape().1.div_ceil(1 << skip_levels));
        Ok(roots)
    }

    pub fn read_blocks<F: Field>(&self, blocks: &[usize], skip_levels: usize) -> Result<Vec<Vec<F>>> {
        self.holds::<F>()?;
        if skip_levels > MERKLE_SKIP_MAX {
            return Err(Error::InvalidInput("the skip level exceeds the gpu merkle limit"));
        }
        let (rows, len) = self.shape();
        let block_len = 1usize << skip_levels;
        if blocks.iter().any(|&block| block >= len.div_ceil(block_len)) {
            return Err(Error::InvalidInput("a block lies outside the device rows"));
        }
        let Some(staging_len) = blocks.len().checked_mul(block_len * rows) else {
            return Err(Error::InvalidInput("the blocks exceed the address space"));
        };
        let mut staging = vec![F::ZERO; staging_len];
        let meter = self.gpu.device.meter();
        assert!(rows >= 1 && staging.len() == blocks.len() * block_len * rows);
        self.rows.blocks(meter, blocks, skip_levels, cuda::bytes_of_mut(&mut staging))?;
        if meter.blocks_lie()
            && let Some(byte) = cuda::bytes_of_mut(&mut staging).first_mut()
        {
            *byte ^= 1;
        }
        let read: Vec<Vec<F>> = blocks
            .iter()
            .enumerate()
            .map(|(slot, &block)| {
                let positions = ((block + 1) * block_len).min(len) - block * block_len;
                staging[slot * block_len * rows..][..positions * rows].to_vec()
            })
            .collect();
        assert_eq!(read.len(), blocks.len());
        Ok(read)
    }

    pub fn download<F: Field>(&self) -> Result<Vec<Vec<F>>> {
        self.holds::<F>()?;
        let (rows, len) = self.shape();
        let mut code = vec![vec![F::ZERO; len]; rows];
        let mut views: Vec<&mut [u8]> = code.iter_mut().map(|row| cuda::bytes_of_mut(row)).collect();
        self.rows.download(self.gpu.device.meter(), &mut views)?;
        assert!(code.len() == rows && code.iter().all(|row| row.len() == len));
        Ok(code)
    }
}
