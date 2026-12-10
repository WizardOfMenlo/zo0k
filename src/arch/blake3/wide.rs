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

macro_rules! define_blake3_wide_kernels {
    ($(#[$attr:meta])+) => {
        use $crate::arch::blake3::portable::{
            self, BLOCK_LEN, CHUNK_END, CHUNK_LEN, CHUNK_START, IV, KEYED_HASH, MSG_SCHEDULE, ROOT,
        };
        use $crate::arch::blake3::wide::blake3_wide_round;
        use $crate::hash::Digest;

        const ONE_BLOCK_FLAGS: u32 = KEYED_HASH | CHUNK_START | CHUNK_END | ROOT;
        const POW_INPUT_LEN_BYTES: u32 = 40;
        const POW_FILTER_BITS_MAX: u32 = 32;
        const LOW_WORD_NONCES: u64 = 1 << 32;
        const _: () = assert!(WAYS.is_power_of_two() && size_of::<V>() == 4 * WAYS);
        const _: () = assert!(size_of::<Digest>() == 32 && BLOCK_LEN == 64 && CHUNK_LEN == 1024);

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
        unsafe fn compress(cv: &[V; 8], m: &[V; 16], block_len: u32, flags: u32) -> [V; 8] {
            const { assert!(MSG_SCHEDULE.len() == 7) };
            unsafe {
                let counter = set1(0);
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
                    counter,
                    counter,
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

        #[inline(never)]
        $(#[$attr])+
        pub(crate) unsafe fn hash_parents(key: &[u32; 8], children: &[Digest], out: &mut [Digest]) -> usize {
            assert!(out.len() == children.len().div_ceil(2));
            let groups = children.len() / (2 * WAYS);
            assert!(groups * WAYS <= out.len());
            unsafe {
                let key_lanes = broadcast(key);
                for group in 0..groups {
                    let blocks = children.as_ptr().add(group * 2 * WAYS).cast::<u8>();
                    let m = load_msg(blocks, BLOCK_LEN);
                    let digests = compress(&key_lanes, &m, BLOCK_LEN as u32, ONE_BLOCK_FLAGS);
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
            assert!((1..=CHUNK_LEN).contains(&input_len));
            assert!(inputs.len() == input_len * out.len());
            let groups = out.len() / WAYS;
            let full_blocks = (input_len - 1) / BLOCK_LEN;
            let tail_len = input_len - full_blocks * BLOCK_LEN;
            assert!((1..=BLOCK_LEN).contains(&tail_len) && full_blocks < CHUNK_LEN / BLOCK_LEN);
            let tail_flags = if full_blocks == 0 { ONE_BLOCK_FLAGS } else { KEYED_HASH | CHUNK_END | ROOT };
            let mut tails = [0u8; BLOCK_LEN * WAYS];
            unsafe {
                let key_lanes = broadcast(key);
                for group in 0..groups {
                    let first = inputs.as_ptr().add(group * WAYS * input_len);
                    for lane in 0..WAYS {
                        let tail = first.add(lane * input_len + full_blocks * BLOCK_LEN);
                        let padded = tails.as_mut_ptr().add(lane * BLOCK_LEN);
                        std::ptr::copy_nonoverlapping(tail, padded, tail_len);
                    }
                    let mut cv = key_lanes;
                    for block in 0..full_blocks {
                        let m = load_msg(first.add(block * BLOCK_LEN), input_len);
                        let flags = if block == 0 { KEYED_HASH | CHUNK_START } else { KEYED_HASH };
                        cv = compress(&cv, &m, BLOCK_LEN as u32, flags);
                    }
                    let m = load_msg(tails.as_ptr(), BLOCK_LEN);
                    let digests = compress(&cv, &m, tail_len as u32, tail_flags);
                    store_cv(&digests, out.as_mut_ptr().add(group * WAYS).cast::<u8>());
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
                let mut m = [zero; 16];
                m[..8].copy_from_slice(&seed_lanes);
                m[9] = set1((start >> 32) as u32);
                for group in 0..groups {
                    let first = start + (group * WAYS) as u64;
                    m[8] = counter_lanes(first as u32);
                    let digests = compress(&key_lanes, &m, POW_INPUT_LEN_BYTES, ONE_BLOCK_FLAGS);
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
