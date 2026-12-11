use crate::arch::Isa;
use crate::arch::blake3 as kernel;

pub(crate) use crate::arch::blake3::words_from_key;
pub use crate::arch::blake3::{BLOCK_LEN, CHUNK_LEN, KEY_LEN, OUT_LEN};

use kernel::{
    CHUNK_END, CHUNK_START, CV_STACK_LEN_MAX, IV, KEYED_HASH, PARENT, ROOT, bytes_from_words, compress,
    compress_chunk, first_8_words, parent_cv, words_from_block,
};

#[derive(Clone)]
struct Output {
    input_chaining_value: [u32; 8],
    block_words: [u32; 16],
    counter: u64,
    block_len: u32,
    flags: u32,
}

impl Output {
    fn chaining_value(&self) -> [u32; 8] {
        first_8_words(compress(
            &self.input_chaining_value,
            &self.block_words,
            self.counter,
            self.block_len,
            self.flags,
        ))
    }

    fn root_output_bytes(&self, out_slice: &mut [u8]) {
        for (output_block_counter, out_block) in out_slice.chunks_mut(2 * OUT_LEN).enumerate() {
            let words = compress(
                &self.input_chaining_value,
                &self.block_words,
                output_block_counter as u64,
                self.block_len,
                self.flags | ROOT,
            );
            for (word, out_word) in words.iter().zip(out_block.chunks_mut(4)) {
                out_word.copy_from_slice(&word.to_le_bytes()[..out_word.len()]);
            }
        }
    }
}

#[derive(Clone)]
struct ChunkState {
    chaining_value: [u32; 8],
    chunk_counter: u64,
    block: [u8; BLOCK_LEN],
    block_len: u8,
    blocks_compressed: u8,
    flags: u32,
}

impl ChunkState {
    fn new(key_words: [u32; 8], chunk_counter: u64, flags: u32) -> Self {
        Self {
            chaining_value: key_words,
            chunk_counter,
            block: [0; BLOCK_LEN],
            block_len: 0,
            blocks_compressed: 0,
            flags,
        }
    }

    fn len(&self) -> usize {
        BLOCK_LEN * self.blocks_compressed as usize + self.block_len as usize
    }

    fn start_flag(&self) -> u32 {
        if self.blocks_compressed == 0 { CHUNK_START } else { 0 }
    }

    fn update(&mut self, mut input: &[u8]) {
        while !input.is_empty() {
            if self.block_len as usize == BLOCK_LEN {
                let block_words = words_from_block(&self.block);
                self.chaining_value = first_8_words(compress(
                    &self.chaining_value,
                    &block_words,
                    self.chunk_counter,
                    BLOCK_LEN as u32,
                    self.flags | self.start_flag(),
                ));
                self.blocks_compressed += 1;
                self.block = [0; BLOCK_LEN];
                self.block_len = 0;
            }
            let take = (BLOCK_LEN - self.block_len as usize).min(input.len());
            self.block[self.block_len as usize..self.block_len as usize + take]
                .copy_from_slice(&input[..take]);
            self.block_len += take as u8;
            input = &input[take..];
        }
    }

    fn output(&self) -> Output {
        let block_words = words_from_block(&self.block);
        Output {
            input_chaining_value: self.chaining_value,
            block_words,
            counter: self.chunk_counter,
            block_len: self.block_len as u32,
            flags: self.flags | self.start_flag() | CHUNK_END,
        }
    }
}

fn parent_output(
    left_child_cv: [u32; 8],
    right_child_cv: [u32; 8],
    key_words: [u32; 8],
    flags: u32,
) -> Output {
    let mut block_words = [0u32; 16];
    block_words[..8].copy_from_slice(&left_child_cv);
    block_words[8..].copy_from_slice(&right_child_cv);
    Output {
        input_chaining_value: key_words,
        block_words,
        counter: 0,
        block_len: BLOCK_LEN as u32,
        flags: PARENT | flags,
    }
}

#[derive(Clone)]
pub struct Hasher {
    chunk_state: ChunkState,
    key_words: [u32; 8],
    cv_stack: [[u32; 8]; CV_STACK_LEN_MAX],
    cv_stack_len: u8,
    flags: u32,
}

impl Hasher {
    fn new_internal(key_words: [u32; 8], flags: u32) -> Self {
        Self {
            chunk_state: ChunkState::new(key_words, 0, flags),
            key_words,
            cv_stack: [[0; 8]; CV_STACK_LEN_MAX],
            cv_stack_len: 0,
            flags,
        }
    }

    pub fn new() -> Self {
        Self::new_internal(IV, 0)
    }

    pub fn new_keyed(key: &[u8; KEY_LEN]) -> Self {
        Self::new_internal(words_from_key(key), KEYED_HASH)
    }

    pub(crate) fn new_keyed_words(key_words: [u32; 8]) -> Self {
        Self::new_internal(key_words, KEYED_HASH)
    }

    fn push_stack(&mut self, cv: [u32; 8]) {
        assert!((self.cv_stack_len as usize) < CV_STACK_LEN_MAX);
        self.cv_stack[self.cv_stack_len as usize] = cv;
        self.cv_stack_len += 1;
    }

    fn pop_stack(&mut self) -> [u32; 8] {
        assert!(self.cv_stack_len > 0);
        self.cv_stack_len -= 1;
        self.cv_stack[self.cv_stack_len as usize]
    }

    fn add_chunk_chaining_value(&mut self, mut new_cv: [u32; 8], mut total_chunks: u64) {
        while total_chunks & 1 == 0 {
            let left = self.pop_stack();
            new_cv = parent_cv(&left, &new_cv, &self.key_words, self.flags);
            total_chunks >>= 1;
        }
        self.push_stack(new_cv);
    }

    pub fn update_with_isa(&mut self, isa: Isa, mut input: &[u8]) -> &mut Self {
        assert!(isa.is_supported());
        let multi_chunk = kernel::supports_multi_chunk(isa);
        while !input.is_empty() {
            if self.chunk_state.len() == CHUNK_LEN {
                let chunk_cv = self.chunk_state.output().chaining_value();
                let total_chunks = self.chunk_state.chunk_counter + 1;
                self.add_chunk_chaining_value(chunk_cv, total_chunks);
                self.chunk_state = ChunkState::new(self.key_words, total_chunks, self.flags);
            }
            if multi_chunk && self.chunk_state.len() == 0 && input.len() > 4 * CHUNK_LEN {
                while input.len() > 8 * CHUNK_LEN {
                    let mut cvs = [[0u32; 8]; 8];
                    let start = self.chunk_state.chunk_counter;
                    kernel::compress_8_chunks(
                        isa,
                        &self.key_words,
                        &input[..8 * CHUNK_LEN],
                        start,
                        self.flags,
                        &mut cvs,
                    );
                    for (i, cv) in cvs.into_iter().enumerate() {
                        self.add_chunk_chaining_value(cv, start + i as u64 + 1);
                    }
                    self.chunk_state = ChunkState::new(self.key_words, start + 8, self.flags);
                    input = &input[8 * CHUNK_LEN..];
                }
                while input.len() > 4 * CHUNK_LEN {
                    let mut cvs = [[0u32; 8]; 4];
                    let start = self.chunk_state.chunk_counter;
                    kernel::compress_4_chunks(
                        isa,
                        &self.key_words,
                        &input[..4 * CHUNK_LEN],
                        start,
                        self.flags,
                        &mut cvs,
                    );
                    for (i, cv) in cvs.into_iter().enumerate() {
                        self.add_chunk_chaining_value(cv, start + i as u64 + 1);
                    }
                    self.chunk_state = ChunkState::new(self.key_words, start + 4, self.flags);
                    input = &input[4 * CHUNK_LEN..];
                }
                continue;
            }
            let take = (CHUNK_LEN - self.chunk_state.len()).min(input.len());
            self.chunk_state.update(&input[..take]);
            input = &input[take..];
        }
        self
    }

    pub fn update(&mut self, input: &[u8]) -> &mut Self {
        self.update_with_isa(Isa::detect(), input)
    }

    fn root_output(&self) -> Output {
        let mut output = self.chunk_state.output();
        let mut parent_nodes_remaining = self.cv_stack_len as usize;
        while parent_nodes_remaining > 0 {
            parent_nodes_remaining -= 1;
            output = parent_output(
                self.cv_stack[parent_nodes_remaining],
                output.chaining_value(),
                self.key_words,
                self.flags,
            );
        }
        output
    }

    pub fn finalize(&self) -> [u8; OUT_LEN] {
        let mut out = [0u8; OUT_LEN];
        self.root_output().root_output_bytes(&mut out);
        out
    }

    pub fn finalize_xof(&self) -> OutputReader {
        OutputReader::new(self.root_output())
    }
}

impl Default for Hasher {
    fn default() -> Self {
        Self::new()
    }
}

fn hash_with_key_words_isa(isa: Isa, key: [u32; 8], flags: u32, input: &[u8]) -> [u8; OUT_LEN] {
    if input.len() <= CHUNK_LEN {
        return bytes_from_words(&compress_chunk(&key, input, 0, flags, ROOT));
    }
    let mut hasher = Hasher::new_internal(key, flags);
    hasher.update_with_isa(isa, input);
    hasher.finalize()
}

pub(crate) fn keyed_hash_words_with_isa(isa: Isa, key: &[u32; 8], input: &[u8]) -> [u8; OUT_LEN] {
    hash_with_key_words_isa(isa, *key, KEYED_HASH, input)
}

pub(crate) fn keyed_hash_words(key: &[u32; 8], input: &[u8]) -> [u8; OUT_LEN] {
    keyed_hash_words_with_isa(Isa::detect(), key, input)
}

pub fn hash(input: &[u8]) -> [u8; OUT_LEN] {
    hash_with_key_words_isa(Isa::detect(), IV, 0, input)
}

pub fn keyed_hash_with_isa(isa: Isa, key: &[u8; KEY_LEN], input: &[u8]) -> [u8; OUT_LEN] {
    assert!(isa.is_supported());
    hash_with_key_words_isa(isa, words_from_key(key), KEYED_HASH, input)
}

pub fn keyed_hash(key: &[u8; KEY_LEN], input: &[u8]) -> [u8; OUT_LEN] {
    keyed_hash_with_isa(Isa::detect(), key, input)
}

pub fn chunk_chaining_values_with_isa(
    isa: Isa,
    key: &[u8; KEY_LEN],
    chunks: &[u8],
    start_counter: u64,
) -> Vec<[u8; OUT_LEN]> {
    assert!(isa.is_supported() && chunks.len().is_multiple_of(CHUNK_LEN));
    let count = chunks.len() / CHUNK_LEN;
    assert!(start_counter <= u64::MAX - count as u64);
    let key_words = words_from_key(key);
    let (eights, rest) = chunks.as_chunks::<{ 8 * CHUNK_LEN }>();
    let (fours, rest) = rest.as_chunks::<{ 4 * CHUNK_LEN }>();
    let (singles, _) = rest.as_chunks::<CHUNK_LEN>();
    let mut values = Vec::new();
    for group in eights {
        let (counter, mut cvs) = (start_counter + values.len() as u64, [[0u32; 8]; 8]);
        kernel::compress_8_chunks(isa, &key_words, group, counter, KEYED_HASH, &mut cvs);
        values.extend(cvs.iter().map(bytes_from_words));
    }
    for group in fours {
        let (counter, mut cvs) = (start_counter + values.len() as u64, [[0u32; 8]; 4]);
        kernel::compress_4_chunks(isa, &key_words, group, counter, KEYED_HASH, &mut cvs);
        values.extend(cvs.iter().map(bytes_from_words));
    }
    for chunk in singles {
        let counter = start_counter + values.len() as u64;
        values.push(bytes_from_words(&compress_chunk(&key_words, chunk, counter, KEYED_HASH, 0)));
    }
    assert!(values.len() == count);
    values
}

#[derive(Clone)]
pub struct OutputReader {
    output: Output,
    block_counter: u64,
    buffer: [u8; 8 * BLOCK_LEN],
    buffer_position: usize,
    buffer_len: usize,
}

impl OutputReader {
    fn new(output: Output) -> Self {
        assert!(output.flags & ROOT == 0);
        Self { output, block_counter: 0, buffer: [0; 8 * BLOCK_LEN], buffer_position: 0, buffer_len: 0 }
    }

    pub fn position(&self) -> u64 {
        assert!(self.buffer_position <= self.buffer_len);
        assert!(self.buffer_len <= 8 * BLOCK_LEN);
        self.block_counter * BLOCK_LEN as u64 - (self.buffer_len - self.buffer_position) as u64
    }

    fn refill(&mut self) {
        assert!(self.buffer_position == self.buffer_len);
        assert!(self.block_counter < u64::MAX);
        let isa = Isa::detect();
        if kernel::supports_xof_blocks(isa) && self.block_counter <= u64::MAX - 8 {
            kernel::root_blocks_8x(
                isa,
                &self.output.input_chaining_value,
                &self.output.block_words,
                self.block_counter,
                self.output.block_len,
                self.output.flags | ROOT,
                &mut self.buffer,
            );
            self.block_counter += 8;
            self.buffer_position = 0;
            self.buffer_len = 8 * BLOCK_LEN;
            return;
        }
        let words = compress(
            &self.output.input_chaining_value,
            &self.output.block_words,
            self.block_counter,
            self.output.block_len,
            self.output.flags | ROOT,
        );
        for (dst, &word) in self.buffer[..BLOCK_LEN].as_chunks_mut::<4>().0.iter_mut().zip(&words) {
            *dst = word.to_le_bytes();
        }
        self.block_counter += 1;
        self.buffer_position = 0;
        self.buffer_len = BLOCK_LEN;
    }

    pub fn fill(&mut self, mut out: &mut [u8]) {
        while !out.is_empty() {
            if self.buffer_position == self.buffer_len {
                self.refill();
            }
            let take = (self.buffer_len - self.buffer_position).min(out.len());
            out[..take].copy_from_slice(&self.buffer[self.buffer_position..self.buffer_position + take]);
            self.buffer_position += take;
            out = &mut out[take..];
        }
        assert!(self.buffer_position <= self.buffer_len);
    }

    pub fn seek(&mut self, position: u64) {
        self.block_counter = position / BLOCK_LEN as u64;
        self.buffer_position = (position % BLOCK_LEN as u64) as usize;
        if self.buffer_position == 0 {
            self.buffer_len = 0;
            return;
        }
        let words = compress(
            &self.output.input_chaining_value,
            &self.output.block_words,
            self.block_counter,
            self.output.block_len,
            self.output.flags | ROOT,
        );
        for (dst, &word) in self.buffer[..BLOCK_LEN].as_chunks_mut::<4>().0.iter_mut().zip(&words) {
            *dst = word.to_le_bytes();
        }
        self.block_counter += 1;
        self.buffer_len = BLOCK_LEN;
        assert!(self.position() == position);
    }
}
