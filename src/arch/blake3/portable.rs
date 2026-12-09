pub const KEY_LEN: usize = 32;
pub const OUT_LEN: usize = 32;
pub const BLOCK_LEN: usize = 64;
pub const CHUNK_LEN: usize = 1024;

pub const CHUNK_START: u32 = 1 << 0;
pub const CHUNK_END: u32 = 1 << 1;
pub const PARENT: u32 = 1 << 2;
pub const ROOT: u32 = 1 << 3;
pub const KEYED_HASH: u32 = 1 << 4;
pub const CV_STACK_LEN_MAX: usize = 54;

pub const IV: [u32; 8] =
    [0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A, 0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19];

const MSG_PERMUTATION: [usize; 16] = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];

pub const MSG_SCHEDULE: [[usize; 16]; 7] = {
    let mut table = [[0usize; 16]; 7];
    let mut word = 0;
    while word < 16 {
        table[0][word] = word;
        word += 1;
    }
    let mut round = 1;
    while round < 7 {
        let mut word = 0;
        while word < 16 {
            table[round][word] = table[round - 1][MSG_PERMUTATION[word]];
            word += 1;
        }
        round += 1;
    }
    table
};

#[inline(always)]
pub fn g(state: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize, mx: u32, my: u32) {
    state[a] = state[a].wrapping_add(state[b]).wrapping_add(mx);
    state[d] = (state[d] ^ state[a]).rotate_right(16);
    state[c] = state[c].wrapping_add(state[d]);
    state[b] = (state[b] ^ state[c]).rotate_right(12);
    state[a] = state[a].wrapping_add(state[b]).wrapping_add(my);
    state[d] = (state[d] ^ state[a]).rotate_right(8);
    state[c] = state[c].wrapping_add(state[d]);
    state[b] = (state[b] ^ state[c]).rotate_right(7);
}

#[inline(always)]
fn round(state: &mut [u32; 16], m: &[u32; 16], schedule: &[usize; 16]) {
    g(state, 0, 4, 8, 12, m[schedule[0]], m[schedule[1]]);
    g(state, 1, 5, 9, 13, m[schedule[2]], m[schedule[3]]);
    g(state, 2, 6, 10, 14, m[schedule[4]], m[schedule[5]]);
    g(state, 3, 7, 11, 15, m[schedule[6]], m[schedule[7]]);
    g(state, 0, 5, 10, 15, m[schedule[8]], m[schedule[9]]);
    g(state, 1, 6, 11, 12, m[schedule[10]], m[schedule[11]]);
    g(state, 2, 7, 8, 13, m[schedule[12]], m[schedule[13]]);
    g(state, 3, 4, 9, 14, m[schedule[14]], m[schedule[15]]);
}

pub fn compress(
    chaining_value: &[u32; 8],
    block_words: &[u32; 16],
    counter: u64,
    block_len: u32,
    flags: u32,
) -> [u32; 16] {
    assert!(block_len <= BLOCK_LEN as u32);
    const { assert!(MSG_SCHEDULE.len() == 7) };
    let mut state = [
        chaining_value[0],
        chaining_value[1],
        chaining_value[2],
        chaining_value[3],
        chaining_value[4],
        chaining_value[5],
        chaining_value[6],
        chaining_value[7],
        IV[0],
        IV[1],
        IV[2],
        IV[3],
        counter as u32,
        (counter >> 32) as u32,
        block_len,
        flags,
    ];
    for schedule in &MSG_SCHEDULE {
        round(&mut state, block_words, schedule);
    }
    for i in 0..8 {
        state[i] ^= state[i + 8];
        state[i + 8] ^= chaining_value[i];
    }
    state
}

#[inline(always)]
pub fn first_8_words(compression_output: [u32; 16]) -> [u32; 8] {
    compression_output[0..8].try_into().expect("eight words")
}

#[inline(always)]
pub fn words_from_block(block: &[u8; BLOCK_LEN]) -> [u32; 16] {
    let mut words = [0u32; 16];
    for (word, chunk) in words.iter_mut().zip(block.as_chunks::<4>().0) {
        *word = u32::from_le_bytes(*chunk);
    }
    words
}

#[inline(always)]
pub fn words_from_partial_block(block: &[u8]) -> [u32; 16] {
    assert!(block.len() <= BLOCK_LEN);
    let mut padded = [0u8; BLOCK_LEN];
    padded[..block.len()].copy_from_slice(block);
    words_from_block(&padded)
}

pub const fn words_from_key(key: &[u8; KEY_LEN]) -> [u32; 8] {
    let mut words = [0u32; 8];
    let mut index = 0;
    while index < 8 {
        let base = index * 4;
        words[index] = u32::from_le_bytes([key[base], key[base + 1], key[base + 2], key[base + 3]]);
        index += 1;
    }
    words
}

#[inline(always)]
pub fn bytes_from_words(words: &[u32; 8]) -> [u8; OUT_LEN] {
    let mut out = [0u8; OUT_LEN];
    for (dst, &word) in out.as_chunks_mut::<4>().0.iter_mut().zip(words) {
        *dst = word.to_le_bytes();
    }
    out
}

#[inline(always)]
pub fn compress_chunk(
    key: &[u32; 8],
    chunk: &[u8],
    chunk_counter: u64,
    flags: u32,
    extra_end_flags: u32,
) -> [u32; 8] {
    assert!(chunk.len() <= CHUNK_LEN);
    let mut cv = *key;
    let mut offset = 0;
    let full_len = chunk.len().saturating_sub(1) / BLOCK_LEN * BLOCK_LEN;
    while offset < full_len {
        let block: &[u8; BLOCK_LEN] = chunk[offset..offset + BLOCK_LEN].try_into().expect("full block");
        let block_flags = flags | if offset == 0 { CHUNK_START } else { 0 };
        cv = first_8_words(compress(
            &cv,
            &words_from_block(block),
            chunk_counter,
            BLOCK_LEN as u32,
            block_flags,
        ));
        offset += BLOCK_LEN;
    }
    let tail = &chunk[offset..];
    assert!(tail.len() <= BLOCK_LEN);
    let end_flags = flags | if offset == 0 { CHUNK_START } else { 0 } | CHUNK_END | extra_end_flags;
    first_8_words(compress(&cv, &words_from_partial_block(tail), chunk_counter, tail.len() as u32, end_flags))
}

#[inline(always)]
pub fn parent_cv(
    left_child_cv: &[u32; 8],
    right_child_cv: &[u32; 8],
    key: &[u32; 8],
    flags: u32,
) -> [u32; 8] {
    let mut block_words = [0u32; 16];
    block_words[..8].copy_from_slice(left_child_cv);
    block_words[8..].copy_from_slice(right_child_cv);
    first_8_words(compress(key, &block_words, 0, BLOCK_LEN as u32, flags | PARENT))
}

pub fn keyed_hash_block(key: &[u32; 8], block: &[u8; BLOCK_LEN]) -> [u8; OUT_LEN] {
    const { assert!(BLOCK_LEN == 64 && OUT_LEN == 32) };
    let words = words_from_block(block);
    let out = compress(key, &words, 0, BLOCK_LEN as u32, KEYED_HASH | CHUNK_START | CHUNK_END | ROOT);
    bytes_from_words(&first_8_words(out))
}

pub fn hash_challenge_words(key: &[u32; 8], seed: &[u8; 32], counter: u64) -> [u8; OUT_LEN] {
    const { assert!(OUT_LEN == 32) };
    let mut block_words = [0u32; 16];
    block_words[..8].copy_from_slice(&words_from_key(seed));
    block_words[8] = counter as u32;
    block_words[9] = (counter >> 32) as u32;
    let out = compress(key, &block_words, 0, 40, KEYED_HASH | CHUNK_START | CHUNK_END | ROOT);
    bytes_from_words(&first_8_words(out))
}

pub fn pow_bits_with_key_words(key: &[u32; 8], seed: &[u8; 32], nonce: u64) -> u32 {
    const { assert!(OUT_LEN == 32) };
    let mut block_words = [0u32; 16];
    block_words[..8].copy_from_slice(&words_from_key(seed));
    block_words[8] = nonce as u32;
    block_words[9] = (nonce >> 32) as u32;
    let out = compress(key, &block_words, 0, 40, KEYED_HASH | CHUNK_START | CHUNK_END | ROOT);
    let hi = (out[0].swap_bytes() as u64) << 32 | (out[1].swap_bytes() as u64);
    let bits = hi.leading_zeros();
    assert!(bits <= 64);
    bits
}

pub fn keyed_hash_one(key: &[u32; 8], input: &[u8]) -> [u8; OUT_LEN] {
    if input.len() <= CHUNK_LEN {
        return bytes_from_words(&compress_chunk(key, input, 0, KEYED_HASH, ROOT));
    }
    let mut stack = [[0u32; 8]; CV_STACK_LEN_MAX];
    let mut stack_len = 0usize;
    let total_chunks = input.len().div_ceil(CHUNK_LEN);
    assert!(total_chunks >= 2);
    for chunk_idx in 0..total_chunks {
        let start = chunk_idx * CHUNK_LEN;
        let end = (start + CHUNK_LEN).min(input.len());
        let mut cv = compress_chunk(key, &input[start..end], chunk_idx as u64, KEYED_HASH, 0);
        if chunk_idx + 1 < total_chunks {
            let mut merges = (chunk_idx as u64 + 1).trailing_zeros();
            while merges > 0 {
                assert!(stack_len > 0);
                stack_len -= 1;
                cv = parent_cv(&stack[stack_len], &cv, key, KEYED_HASH);
                merges -= 1;
            }
        }
        assert!(stack_len < CV_STACK_LEN_MAX);
        stack[stack_len] = cv;
        stack_len += 1;
    }
    assert!(stack_len >= 2);
    let mut right = stack[stack_len - 1];
    stack_len -= 1;
    while stack_len > 1 {
        stack_len -= 1;
        right = parent_cv(&stack[stack_len], &right, key, KEYED_HASH);
    }
    assert_eq!(stack_len, 1);
    let mut block_words = [0u32; 16];
    block_words[..8].copy_from_slice(&stack[0]);
    block_words[8..].copy_from_slice(&right);
    bytes_from_words(&first_8_words(compress(
        key,
        &block_words,
        0,
        BLOCK_LEN as u32,
        KEYED_HASH | PARENT | ROOT,
    )))
}

pub fn keyed_hash_parent_8x(key: &[u32; 8], children: &[[u8; 32]; 16], out: &mut [[u8; OUT_LEN]; 8]) {
    assert_eq!(children.len(), 16);
    assert_eq!(out.len(), 8);
    for (pair, dst) in children.as_chunks::<2>().0.iter().zip(out.iter_mut()) {
        let mut block = [0u8; BLOCK_LEN];
        block[..32].copy_from_slice(&pair[0]);
        block[32..].copy_from_slice(&pair[1]);
        *dst = keyed_hash_block(key, &block);
    }
}

pub fn keyed_hash_parent_4x(key: &[u32; 8], children: &[[u8; 32]; 8], out: &mut [[u8; OUT_LEN]; 4]) {
    assert_eq!(children.len(), 8);
    assert_eq!(out.len(), 4);
    for (pair, dst) in children.as_chunks::<2>().0.iter().zip(out.iter_mut()) {
        let mut block = [0u8; BLOCK_LEN];
        block[..32].copy_from_slice(&pair[0]);
        block[32..].copy_from_slice(&pair[1]);
        *dst = keyed_hash_block(key, &block);
    }
}

pub fn keyed_hash_8x(key: &[u32; 8], inputs: [&[u8]; 8], out: &mut [[u8; OUT_LEN]; 8]) {
    assert_eq!(inputs.len(), 8);
    assert_eq!(out.len(), 8);
    for (dst, input) in out.iter_mut().zip(inputs) {
        *dst = keyed_hash_one(key, input);
    }
}

pub fn keyed_hash_4x(key: &[u32; 8], inputs: [&[u8]; 4], out: &mut [[u8; OUT_LEN]; 4]) {
    assert_eq!(inputs.len(), 4);
    assert_eq!(out.len(), 4);
    for (dst, input) in out.iter_mut().zip(inputs) {
        *dst = keyed_hash_one(key, input);
    }
}

pub fn find_pow_nonce(key: &[u32; 8], seed: &[u8; 32], bits: u32, start: u64, count: usize) -> Option<u64> {
    assert!(bits <= 64);
    assert!(count == 0 || start <= u64::MAX - (count as u64 - 1));
    for offset in 0..count {
        let nonce = start + offset as u64;
        if pow_bits_with_key_words(key, seed, nonce) >= bits {
            return Some(nonce);
        }
    }
    None
}

pub fn compress_8_chunks(
    key: &[u32; 8],
    chunks: &[u8],
    start_counter: u64,
    flags: u32,
    out: &mut [[u32; 8]; 8],
) {
    assert_eq!(chunks.len(), 8 * CHUNK_LEN);
    assert_eq!(out.len(), 8);
    for (i, dst) in out.iter_mut().enumerate() {
        let chunk = &chunks[i * CHUNK_LEN..(i + 1) * CHUNK_LEN];
        *dst = compress_chunk(key, chunk, start_counter + i as u64, flags, 0);
    }
}

pub fn compress_4_chunks(
    key: &[u32; 8],
    chunks: &[u8],
    start_counter: u64,
    flags: u32,
    out: &mut [[u32; 8]; 4],
) {
    assert_eq!(chunks.len(), 4 * CHUNK_LEN);
    assert_eq!(out.len(), 4);
    for (i, dst) in out.iter_mut().enumerate() {
        let chunk = &chunks[i * CHUNK_LEN..(i + 1) * CHUNK_LEN];
        *dst = compress_chunk(key, chunk, start_counter + i as u64, flags, 0);
    }
}

pub fn root_blocks_8x(
    cv_words: &[u32; 8],
    block_words: &[u32; 16],
    start_counter: u64,
    block_len: u32,
    flags: u32,
    out: &mut [u8],
) {
    assert_eq!(out.len(), 8 * BLOCK_LEN);
    assert!(block_len <= BLOCK_LEN as u32);
    for (i, block_out) in out.as_chunks_mut::<BLOCK_LEN>().0.iter_mut().enumerate() {
        let words = compress(cv_words, block_words, start_counter + i as u64, block_len, flags);
        for (dst, &word) in block_out.as_chunks_mut::<4>().0.iter_mut().zip(&words) {
            *dst = word.to_le_bytes();
        }
    }
}
