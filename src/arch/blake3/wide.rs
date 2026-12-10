macro_rules! blake3_wide_round {
    ($r:expr, $s:expr, $m:expr) => {
        g($s, 0, 4, 8, 12, $m[const { MSG_SCHEDULE[$r][0] }], $m[const { MSG_SCHEDULE[$r][1] }]);
        g($s, 1, 5, 9, 13, $m[const { MSG_SCHEDULE[$r][2] }], $m[const { MSG_SCHEDULE[$r][3] }]);
        g($s, 2, 6, 10, 14, $m[const { MSG_SCHEDULE[$r][4] }], $m[const { MSG_SCHEDULE[$r][5] }]);
        g($s, 3, 7, 11, 15, $m[const { MSG_SCHEDULE[$r][6] }], $m[const { MSG_SCHEDULE[$r][7] }]);
        g($s, 0, 5, 10, 15, $m[const { MSG_SCHEDULE[$r][8] }], $m[const { MSG_SCHEDULE[$r][9] }]);
        g($s, 1, 6, 11, 12, $m[const { MSG_SCHEDULE[$r][10] }], $m[const { MSG_SCHEDULE[$r][11] }]);
        g($s, 2, 7, 8, 13, $m[const { MSG_SCHEDULE[$r][12] }], $m[const { MSG_SCHEDULE[$r][13] }]);
        g($s, 3, 4, 9, 14, $m[const { MSG_SCHEDULE[$r][14] }], $m[const { MSG_SCHEDULE[$r][15] }]);
    };
}

pub(crate) const HASH_BATCH_CHUNKS_MAX: usize = 8;

macro_rules! define_blake3_wide_kernels {
    ($(#[$attr:meta])+) => {
        use $crate::arch::blake3::portable::{
            self, BLOCK_LEN, CHUNK_END, CHUNK_LEN, CHUNK_START, IV, KEYED_HASH, MSG_SCHEDULE, PARENT, ROOT,
        };
        use $crate::arch::blake3::wide::{HASH_BATCH_CHUNKS_MAX, blake3_wide_round};
        use $crate::hash::Digest;

        const ONE_BLOCK_FLAGS: u32 = KEYED_HASH | CHUNK_START | CHUNK_END | ROOT;
        const POW_INPUT_LEN_BYTES: u32 = 40;
        const POW_FILTER_BITS_MAX: u32 = 32;
        const LOW_WORD_NONCES: u64 = 1 << 32;
        const CHUNK_BLOCKS: usize = CHUNK_LEN / BLOCK_LEN;
        const CV_STACK_LEN_MAX: usize = HASH_BATCH_CHUNKS_MAX.ilog2() as usize;
        const _: () = assert!(WAYS.is_power_of_two() && size_of::<V>() == 4 * WAYS);
        const _: () = assert!(size_of::<Digest>() == 32 && BLOCK_LEN == 64 && CHUNK_LEN == 1024);
        const _: () = assert!(HASH_BATCH_CHUNKS_MAX.is_power_of_two() && CHUNK_BLOCKS == 16);
        const _: () = assert!(size_of::<[u32; 8]>() == size_of::<Digest>() && cfg!(target_endian = "little"));

        #[inline(always)]
        unsafe fn g(s: &mut [V; 16], a: usize, b: usize, c: usize, d: usize, mx: V, my: V) {
            unsafe {
                s[a] = add(add(s[a], s[b]), mx);
                s[d] = rot16(xor(s[d], s[a]));
                s[c] = add(s[c], s[d]);
                s[b] = rot12(xor(s[b], s[c]));
                s[a] = add(add(s[a], s[b]), my);
                s[d] = rot8(xor(s[d], s[a]));
                s[c] = add(s[c], s[d]);
                s[b] = rot7(xor(s[b], s[c]));
            }
        }

        #[inline(always)]
        unsafe fn broadcast(words: &[u32; 8]) -> [V; 8] {
            unsafe {
                [
                    set1(words[0]),
                    set1(words[1]),
                    set1(words[2]),
                    set1(words[3]),
                    set1(words[4]),
                    set1(words[5]),
                    set1(words[6]),
                    set1(words[7]),
                ]
            }
        }

        #[inline(always)]
        unsafe fn compress(cv: &[V; 8], m: &[V; 16], counter: &[V; 2], block_len: u32, flags: u32) -> [V; 8] {
            const { assert!(MSG_SCHEDULE.len() == 7) };
            unsafe {
                let mut s = [
                    cv[0],
                    cv[1],
                    cv[2],
                    cv[3],
                    cv[4],
                    cv[5],
                    cv[6],
                    cv[7],
                    set1(IV[0]),
                    set1(IV[1]),
                    set1(IV[2]),
                    set1(IV[3]),
                    counter[0],
                    counter[1],
                    set1(block_len),
                    set1(flags),
                ];
                blake3_wide_round!(0, &mut s, m);
                blake3_wide_round!(1, &mut s, m);
                blake3_wide_round!(2, &mut s, m);
                blake3_wide_round!(3, &mut s, m);
                blake3_wide_round!(4, &mut s, m);
                blake3_wide_round!(5, &mut s, m);
                blake3_wide_round!(6, &mut s, m);
                [
                    xor(s[0], s[8]),
                    xor(s[1], s[9]),
                    xor(s[2], s[10]),
                    xor(s[3], s[11]),
                    xor(s[4], s[12]),
                    xor(s[5], s[13]),
                    xor(s[6], s[14]),
                    xor(s[7], s[15]),
                ]
            }
        }

        #[inline(always)]
        unsafe fn full_chunk_cv(
            key_lanes: &[V; 8],
            first: *const u8,
            stride: usize,
            counter: &[V; 2],
            flags: u32,
        ) -> [V; 8] {
            assert!(stride >= CHUNK_LEN);
            assert!(flags & (CHUNK_START | CHUNK_END | PARENT | ROOT) == 0);
            unsafe {
                let mut cv = *key_lanes;
                for block in 0..CHUNK_BLOCKS {
                    let m = load_msg(first.add(block * BLOCK_LEN), stride);
                    let start = if block == 0 { CHUNK_START } else { 0 };
                    let end = if block == CHUNK_BLOCKS - 1 { CHUNK_END } else { 0 };
                    cv = compress(&cv, &m, counter, BLOCK_LEN as u32, flags | start | end);
                }
                cv
            }
        }

        #[inline(always)]
        unsafe fn last_chunk_cv(
            key_lanes: &[V; 8],
            first: *const u8,
            stride: usize,
            len: usize,
            chunk: usize,
            end_flags: u32,
            tails: &mut [u8; BLOCK_LEN * WAYS],
        ) -> [V; 8] {
            assert!((1..=CHUNK_LEN).contains(&len) && stride >= len && chunk < HASH_BATCH_CHUNKS_MAX);
            let full_blocks = (len - 1) / BLOCK_LEN;
            let tail_len = len - full_blocks * BLOCK_LEN;
            assert!((1..=BLOCK_LEN).contains(&tail_len) && full_blocks < CHUNK_BLOCKS);
            unsafe {
                for lane in 0..WAYS {
                    let tail = first.add(lane * stride + full_blocks * BLOCK_LEN);
                    let padded = tails.as_mut_ptr().add(lane * BLOCK_LEN);
                    std::ptr::copy_nonoverlapping(tail, padded, tail_len);
                }
                let counter = [set1(chunk as u32), set1(0)];
                let mut cv = *key_lanes;
                for block in 0..full_blocks {
                    let m = load_msg(first.add(block * BLOCK_LEN), stride);
                    let flags = if block == 0 { KEYED_HASH | CHUNK_START } else { KEYED_HASH };
                    cv = compress(&cv, &m, &counter, BLOCK_LEN as u32, flags);
                }
                let m = load_msg(tails.as_ptr(), BLOCK_LEN);
                let start = if full_blocks == 0 { CHUNK_START } else { 0 };
                compress(&cv, &m, &counter, tail_len as u32, KEYED_HASH | start | CHUNK_END | end_flags)
            }
        }

        #[inline(always)]
        unsafe fn parent_cv(key_lanes: &[V; 8], left: &[V; 8], right: &[V; 8], flags: u32) -> [V; 8] {
            assert!(flags & (CHUNK_START | CHUNK_END | PARENT) == 0);
            unsafe {
                let zero = set1(0);
                let mut m = [zero; 16];
                m[..8].copy_from_slice(left);
                m[8..].copy_from_slice(right);
                compress(key_lanes, &m, &[zero, zero], BLOCK_LEN as u32, flags | PARENT)
            }
        }

        #[inline(never)]
        $(#[$attr])+
        pub(crate) unsafe fn hash_parents(key: &[u32; 8], children: &[Digest], out: &mut [Digest]) -> usize {
            assert!(out.len() == children.len().div_ceil(2));
            let groups = children.len() / (2 * WAYS);
            assert!(groups * WAYS <= out.len());
            unsafe {
                let key_lanes = broadcast(key);
                let counter = [set1(0), set1(0)];
                for group in 0..groups {
                    let blocks = children.as_ptr().add(group * 2 * WAYS).cast::<u8>();
                    let m = load_msg(blocks, BLOCK_LEN);
                    let digests = compress(&key_lanes, &m, &counter, BLOCK_LEN as u32, ONE_BLOCK_FLAGS);
                    store_cv(&digests, out.as_mut_ptr().add(group * WAYS).cast::<u8>());
                }
            }
            groups * WAYS
        }

        #[inline(never)]
        $(#[$attr])+
        pub(crate) unsafe fn hash_batch(
            key: &[u32; 8],
            inputs: &[u8],
            input_len: usize,
            out: &mut [Digest],
        ) -> usize {
            assert!((1..=HASH_BATCH_CHUNKS_MAX * CHUNK_LEN).contains(&input_len));
            assert!(inputs.len() == input_len * out.len());
            let groups = out.len() / WAYS;
            let chunks = input_len.div_ceil(CHUNK_LEN);
            let last_len = input_len - (chunks - 1) * CHUNK_LEN;
            assert!((1..=HASH_BATCH_CHUNKS_MAX).contains(&chunks) && (1..=CHUNK_LEN).contains(&last_len));
            let end_flags = if chunks == 1 { ROOT } else { 0 };
            let mut tails = [0u8; BLOCK_LEN * WAYS];
            unsafe {
                let key_lanes = broadcast(key);
                let zero = set1(0);
                for group in 0..groups {
                    let first = inputs.as_ptr().add(group * WAYS * input_len);
                    let mut stack = [[zero; 8]; CV_STACK_LEN_MAX];
                    let mut stack_len = 0;
                    for chunk in 0..chunks - 1 {
                        let counter = [set1(chunk as u32), zero];
                        let chunk_first = first.add(chunk * CHUNK_LEN);
                        let mut cv = full_chunk_cv(&key_lanes, chunk_first, input_len, &counter, KEYED_HASH);
                        for _ in 0..(chunk + 1).trailing_zeros() {
                            stack_len -= 1;
                            cv = parent_cv(&key_lanes, &stack[stack_len], &cv, KEYED_HASH);
                        }
                        stack[stack_len] = cv;
                        stack_len += 1;
                    }
                    assert!(stack_len == (chunks - 1).count_ones() as usize);
                    let last_first = first.add((chunks - 1) * CHUNK_LEN);
                    let mut cv = last_chunk_cv(
                        &key_lanes, last_first, input_len, last_len, chunks - 1, end_flags, &mut tails,
                    );
                    for left in (0..stack_len).rev() {
                        let root = if left == 0 { ROOT } else { 0 };
                        cv = parent_cv(&key_lanes, &stack[left], &cv, KEYED_HASH | root);
                    }
                    store_cv(&cv, out.as_mut_ptr().add(group * WAYS).cast::<u8>());
                }
            }
            groups * WAYS
        }

        #[inline(never)]
        $(#[$attr])+
        pub(crate) unsafe fn compress_chunks(
            key: &[u32; 8],
            chunks: &[u8],
            start_counter: u64,
            flags: u32,
            out: &mut [[u32; 8]],
        ) -> usize {
            assert!(chunks.len() == out.len() * CHUNK_LEN);
            assert!(flags & (CHUNK_START | CHUNK_END | PARENT | ROOT) == 0);
            let groups = out.len() / WAYS;
            unsafe {
                let key_lanes = broadcast(key);
                for group in 0..groups {
                    let group_counter = start_counter + (group * WAYS) as u64;
                    let lows: [u32; WAYS] = std::array::from_fn(|lane| (group_counter + lane as u64) as u32);
                    let highs: [u32; WAYS] =
                        std::array::from_fn(|lane| ((group_counter + lane as u64) >> 32) as u32);
                    let counter = [load_words(&lows), load_words(&highs)];
                    let first = chunks.as_ptr().add(group * WAYS * CHUNK_LEN);
                    let cvs = full_chunk_cv(&key_lanes, first, CHUNK_LEN, &counter, flags);
                    store_cv(&cvs, out.as_mut_ptr().add(group * WAYS).cast::<u8>());
                }
            }
            groups * WAYS
        }

        #[inline(never)]
        $(#[$attr])+
        pub(crate) unsafe fn find_pow_nonce(
            key: &[u32; 8],
            seed: &[u8; 32],
            bits: u32,
            start: u64,
            groups: usize,
        ) -> Option<u64> {
            assert!((1..=64).contains(&bits));
            assert!(groups as u64 <= (LOW_WORD_NONCES - start % LOW_WORD_NONCES) / WAYS as u64);
            let filter_bits = bits.min(POW_FILTER_BITS_MAX) - 1;
            let filter = (!(u32::MAX >> filter_bits)).swap_bytes();
            let seed_words = portable::words_from_key(seed);
            unsafe {
                let key_lanes = broadcast(key);
                let seed_lanes = broadcast(&seed_words);
                let zero = set1(0);
                let counter = [zero, zero];
                let mut m = [zero; 16];
                m[..8].copy_from_slice(&seed_lanes);
                m[9] = set1((start >> 32) as u32);
                for group in 0..groups {
                    let first = start + (group * WAYS) as u64;
                    m[8] = counter_lanes(first as u32);
                    let digests = compress(&key_lanes, &m, &counter, POW_INPUT_LEN_BYTES, ONE_BLOCK_FLAGS);
                    let hits = hit_mask(digests[0], filter);
                    if hits == 0 {
                        continue;
                    }
                    for lane in 0..WAYS {
                        let nonce = first + lane as u64;
                        let flagged = (hits >> lane) & 1 == 1;
                        if flagged && portable::pow_bits_with_key_words(key, seed, nonce) >= bits {
                            return Some(nonce);
                        }
                    }
                }
            }
            None
        }
    };
}

pub(crate) use {blake3_wide_round, define_blake3_wide_kernels};
