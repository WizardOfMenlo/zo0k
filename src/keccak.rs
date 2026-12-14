use crate::arch::Isa;
use crate::arch::keccak as kernel;

pub(crate) use crate::arch::keccak::lanes_from_32;
pub use crate::arch::keccak::{LANES, OUT_LEN, RATE_BYTES, keccak_f1600_portable};

use kernel::{RATE_LANES, digest_from_state};

pub fn keccak_f1600(state: &mut [u64; LANES]) {
    kernel::keccak_f1600(Isa::detect(), state);
}

#[inline(always)]
fn absorb_block(state: &mut [u64; LANES], block: &[u8; RATE_BYTES]) {
    const { assert!(RATE_LANES * 8 == RATE_BYTES) };
    for (lane, bytes) in state[..RATE_LANES].iter_mut().zip(block.as_chunks::<8>().0) {
        *lane ^= u64::from_le_bytes(*bytes);
    }
    keccak_f1600(state);
}

#[derive(Clone)]
pub struct Keccak256 {
    state: [u64; LANES],
    buffer: [u8; RATE_BYTES],
    buffer_len: usize,
}

impl Keccak256 {
    pub fn new() -> Self {
        Self { state: [0; LANES], buffer: [0; RATE_BYTES], buffer_len: 0 }
    }

    pub(crate) fn new_with_prefix(prefix: &[u8; 32]) -> Self {
        const { assert!(32 < RATE_BYTES) };
        let mut buffer = [0; RATE_BYTES];
        buffer[..32].copy_from_slice(prefix);
        Self { state: [0; LANES], buffer, buffer_len: 32 }
    }

    pub fn update(&mut self, mut input: &[u8]) -> &mut Self {
        assert!(self.buffer_len < RATE_BYTES);
        if self.buffer_len > 0 {
            let take = (RATE_BYTES - self.buffer_len).min(input.len());
            self.buffer[self.buffer_len..self.buffer_len + take].copy_from_slice(&input[..take]);
            self.buffer_len += take;
            input = &input[take..];
            if self.buffer_len < RATE_BYTES {
                return self;
            }
            let block = self.buffer;
            absorb_block(&mut self.state, &block);
            self.buffer_len = 0;
        }
        let (blocks, rest) = input.as_chunks::<RATE_BYTES>();
        if !blocks.is_empty() {
            kernel::absorb_blocks(Isa::detect(), &mut self.state, blocks);
            input = rest;
        }
        assert!(input.len() < RATE_BYTES);
        self.buffer[..input.len()].copy_from_slice(input);
        self.buffer_len = input.len();
        assert!(self.buffer_len < RATE_BYTES);
        self
    }

    pub fn finalize(&self) -> [u8; OUT_LEN] {
        assert!(self.buffer_len < RATE_BYTES);
        let mut state = self.state;
        let mut block = [0; RATE_BYTES];
        block[..self.buffer_len].copy_from_slice(&self.buffer[..self.buffer_len]);
        block[self.buffer_len] ^= 0x01;
        block[RATE_BYTES - 1] ^= 0x80;
        absorb_block(&mut state, &block);
        digest_from_state(&state)
    }
}

impl Default for Keccak256 {
    fn default() -> Self {
        Self::new()
    }
}

pub fn keccak256(input: &[u8]) -> [u8; OUT_LEN] {
    let mut hasher = Keccak256::new();
    hasher.update(input);
    hasher.finalize()
}
