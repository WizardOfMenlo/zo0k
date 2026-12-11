macro_rules! keccak_wide_round {
    ($a:ident, $round_constant:expr) => {{
        let c0 = xor5($a[0], $a[5], $a[10], $a[15], $a[20]);
        let c1 = xor5($a[1], $a[6], $a[11], $a[16], $a[21]);
        let c2 = xor5($a[2], $a[7], $a[12], $a[17], $a[22]);
        let c3 = xor5($a[3], $a[8], $a[13], $a[18], $a[23]);
        let c4 = xor5($a[4], $a[9], $a[14], $a[19], $a[24]);
        let d0 = xor(c4, rol!(c1, 1));
        let d1 = xor(c0, rol!(c2, 1));
        let d2 = xor(c1, rol!(c3, 1));
        let d3 = xor(c2, rol!(c4, 1));
        let d4 = xor(c3, rol!(c0, 1));
        let b = [
            xor($a[0], d0),
            rol!(xor($a[6], d1), 44),
            rol!(xor($a[12], d2), 43),
            rol!(xor($a[18], d3), 21),
            rol!(xor($a[24], d4), 14),
            rol!(xor($a[3], d3), 28),
            rol!(xor($a[9], d4), 20),
            rol!(xor($a[10], d0), 3),
            rol!(xor($a[16], d1), 45),
            rol!(xor($a[22], d2), 61),
            rol!(xor($a[1], d1), 1),
            rol!(xor($a[7], d2), 6),
            rol!(xor($a[13], d3), 25),
            rol!(xor($a[19], d4), 8),
            rol!(xor($a[20], d0), 18),
            rol!(xor($a[4], d4), 27),
            rol!(xor($a[5], d0), 36),
            rol!(xor($a[11], d1), 10),
            rol!(xor($a[17], d2), 15),
            rol!(xor($a[23], d3), 56),
            rol!(xor($a[2], d2), 62),
            rol!(xor($a[8], d3), 55),
            rol!(xor($a[14], d4), 39),
            rol!(xor($a[15], d0), 41),
            rol!(xor($a[21], d1), 2),
        ];
        $a[0] = xor(chi(b[0], b[1], b[2]), set1($round_constant));
        $a[1] = chi(b[1], b[2], b[3]);
        $a[2] = chi(b[2], b[3], b[4]);
        $a[3] = chi(b[3], b[4], b[0]);
        $a[4] = chi(b[4], b[0], b[1]);
        $a[5] = chi(b[5], b[6], b[7]);
        $a[6] = chi(b[6], b[7], b[8]);
        $a[7] = chi(b[7], b[8], b[9]);
        $a[8] = chi(b[8], b[9], b[5]);
        $a[9] = chi(b[9], b[5], b[6]);
        $a[10] = chi(b[10], b[11], b[12]);
        $a[11] = chi(b[11], b[12], b[13]);
        $a[12] = chi(b[12], b[13], b[14]);
        $a[13] = chi(b[13], b[14], b[10]);
        $a[14] = chi(b[14], b[10], b[11]);
        $a[15] = chi(b[15], b[16], b[17]);
        $a[16] = chi(b[16], b[17], b[18]);
        $a[17] = chi(b[17], b[18], b[19]);
        $a[18] = chi(b[18], b[19], b[15]);
        $a[19] = chi(b[19], b[15], b[16]);
        $a[20] = chi(b[20], b[21], b[22]);
        $a[21] = chi(b[21], b[22], b[23]);
        $a[22] = chi(b[22], b[23], b[24]);
        $a[23] = chi(b[23], b[24], b[20]);
        $a[24] = chi(b[24], b[20], b[21]);
    }};
}
pub(crate) use keccak_wide_round;

macro_rules! define_keccak_wide_kernels {
    ($(#[$attr:meta])+) => {
        use $crate::arch::keccak::portable::{self, LANES, OUT_LEN, RATE_BYTES, RATE_LANES, ROUND_CONSTANTS};
        use $crate::hash::Digest;

        const KEY_LANES: usize = 4;
        const FIRST_PAYLOAD_BYTES: usize = RATE_BYTES - 8 * KEY_LANES;
        const PAD_FIRST: u64 = 0x01;
        const PAD_LAST: u64 = 0x80 << 56;
        const POW_FILTER_BITS_MAX: u32 = 32;
        const _: () = assert!(WAYS.is_power_of_two() && WAYS >= 2 && size_of::<V>() == 8 * WAYS);
        const _: () = assert!(FIRST_PAYLOAD_BYTES == 104 && OUT_LEN == 8 * KEY_LANES && RATE_LANES == 17);

        #[inline(always)]
        unsafe fn permute(state: &mut [V; LANES]) {
            const { assert!(ROUND_CONSTANTS.len() == 24 && LANES == 25) };
            let mut a = *state;
            for &round_constant in &ROUND_CONSTANTS {
                unsafe { $crate::arch::keccak::wide::keccak_wide_round!(a, round_constant) };
            }
            *state = a;
        }

        #[inline(always)]
        unsafe fn keyed_state(key_lanes: &[u64; KEY_LANES]) -> [V; LANES] {
            let mut state = [unsafe { set1(0) }; LANES];
            for (lane, &key) in state[..KEY_LANES].iter_mut().zip(key_lanes) {
                *lane = unsafe { set1(key) };
            }
            state
        }

        #[inline(always)]
        unsafe fn absorb_lanes(
            state: &mut [V; LANES],
            lane_start: usize,
            count: usize,
            src: *const u8,
            stride: usize,
        ) {
            assert!(lane_start + count <= RATE_LANES);
            for (index, lane) in state[lane_start..lane_start + count].iter_mut().enumerate() {
                *lane = unsafe { xor(*lane, load_lanes(src.add(8 * index), stride)) };
            }
        }

        #[inline(always)]
        unsafe fn absorb_tail(
            state: &mut [V; LANES],
            lane_start: usize,
            tails: &[u8],
            stride: usize,
            tail_len: usize,
        ) {
            let (full_lanes, rest_bytes) = (tail_len / 8, tail_len % 8);
            assert!(lane_start + full_lanes < RATE_LANES);
            assert!(tails.len() == (WAYS - 1) * stride + tail_len);
            let mut last = [0u64; WAYS];
            for (way, lane) in last.iter_mut().enumerate() {
                let at = way * stride + 8 * full_lanes;
                let mut bytes = [0u8; 8];
                bytes[..rest_bytes].copy_from_slice(&tails[at..at + rest_bytes]);
                *lane = u64::from_le_bytes(bytes) ^ (PAD_FIRST << (8 * rest_bytes));
            }
            let pad_lane = lane_start + full_lanes;
            unsafe {
                absorb_lanes(state, lane_start, full_lanes, tails.as_ptr(), stride);
                state[pad_lane] = xor(state[pad_lane], load_lanes(last.as_ptr().cast(), 8));
                state[RATE_LANES - 1] = xor(state[RATE_LANES - 1], set1(PAD_LAST));
            }
        }

        #[inline(always)]
        unsafe fn squeeze(state: &[V; LANES], digests: &mut [Digest]) {
            assert!(digests.len() == WAYS);
            let dst = digests.as_mut_ptr().cast::<u8>();
            for (index, &lane) in state[..KEY_LANES].iter().enumerate() {
                unsafe { store_lanes(dst.add(8 * index), OUT_LEN, lane) };
            }
        }

        #[inline(never)]
        $(#[$attr])+
        unsafe fn node_pairs_impl(key_lanes: &[u64; KEY_LANES], children: &[Digest], out: &mut [Digest]) {
            assert!(out.len() % WAYS == 0 && children.len() == 2 * out.len());
            let keyed = unsafe { keyed_state(key_lanes) };
            for (pairs, parents) in children.chunks_exact(2 * WAYS).zip(out.chunks_exact_mut(WAYS)) {
                let mut state = keyed;
                unsafe {
                    absorb_lanes(&mut state, KEY_LANES, 2 * KEY_LANES, pairs.as_ptr().cast(), 2 * OUT_LEN);
                    state[3 * KEY_LANES] = set1(PAD_FIRST);
                    state[RATE_LANES - 1] = set1(PAD_LAST);
                    permute(&mut state);
                    squeeze(&state, parents);
                }
            }
        }

        #[inline(never)]
        $(#[$attr])+
        unsafe fn hash_batch_impl(
            key_lanes: &[u64; KEY_LANES],
            inputs: &[u8],
            input_len: usize,
            out: &mut [Digest],
        ) {
            assert!(out.len() % WAYS == 0 && inputs.len() == input_len * out.len());
            let (blocks_full, tail_len) = match input_len.checked_sub(FIRST_PAYLOAD_BYTES) {
                Some(later_bytes) => (1 + later_bytes / RATE_BYTES, later_bytes % RATE_BYTES),
                None => (0, input_len),
            };
            assert!(tail_len < RATE_BYTES && (blocks_full > 0 || tail_len < FIRST_PAYLOAD_BYTES));
            let keyed = unsafe { keyed_state(key_lanes) };
            for (group, digests) in out.chunks_exact_mut(WAYS).enumerate() {
                let group_inputs = &inputs[group * WAYS * input_len..(group + 1) * WAYS * input_len];
                let mut state = keyed;
                let (mut lane_start, mut offset) = (KEY_LANES, 0);
                for _ in 0..blocks_full {
                    let lanes = RATE_LANES - lane_start;
                    unsafe {
                        let block = group_inputs.as_ptr().add(offset);
                        absorb_lanes(&mut state, lane_start, lanes, block, input_len);
                        permute(&mut state);
                    }
                    offset += 8 * lanes;
                    lane_start = 0;
                }
                assert!(offset + tail_len == input_len);
                unsafe {
                    absorb_tail(&mut state, lane_start, &group_inputs[offset..], input_len, tail_len);
                    permute(&mut state);
                    squeeze(&state, digests);
                }
            }
        }

        #[inline(never)]
        $(#[$attr])+
        unsafe fn find_pow_nonce_impl(
            key_lanes: &[u64; KEY_LANES],
            seed: &[u8; 32],
            bits: u32,
            start: u64,
            groups: usize,
        ) -> Option<u64> {
            assert!(bits <= 64 && groups >= 1);
            assert!(start <= u64::MAX - (groups * WAYS - 1) as u64);
            let filter_bits = bits.min(POW_FILTER_BITS_MAX).saturating_sub(1);
            let filter = if filter_bits == 0 { 0 } else { (u64::MAX << (64 - filter_bits)).swap_bytes() };
            assert!(filter_bits < POW_FILTER_BITS_MAX && filter >> POW_FILTER_BITS_MAX == 0);
            let mut seeded = unsafe { keyed_state(key_lanes) };
            let seed_lanes = portable::lanes_from_32(seed);
            for (lane, &word) in seeded[KEY_LANES..2 * KEY_LANES].iter_mut().zip(&seed_lanes) {
                *lane = unsafe { set1(word) };
            }
            seeded[2 * KEY_LANES + 1] = unsafe { set1(PAD_FIRST) };
            seeded[RATE_LANES - 1] = unsafe { set1(PAD_LAST) };
            for group in 0..groups {
                let first = start + (group * WAYS) as u64;
                let mut state = seeded;
                let flagged = unsafe {
                    state[2 * KEY_LANES] = nonce_lanes(first);
                    permute(&mut state);
                    zero_lanes_mask(state[0], filter)
                };
                assert!(flagged >> WAYS == 0);
                for way in (0..WAYS).filter(|way| flagged >> way & 1 == 1) {
                    let nonce = first + way as u64;
                    if portable::pow_bits(key_lanes, seed, nonce, portable::keccak_f1600) >= bits {
                        return Some(nonce);
                    }
                }
            }
            None
        }

        pub(crate) fn node_pairs(
            key_lanes: &[u64; KEY_LANES],
            children: &[Digest],
            out: &mut [Digest],
        ) -> usize {
            assert!(is_available());
            assert!(out.len() >= children.len() / 2);
            let done = children.len() / (2 * WAYS) * WAYS;
            if done > 0 {
                unsafe { node_pairs_impl(key_lanes, &children[..2 * done], &mut out[..done]) };
            }
            assert!(done % WAYS == 0 && 2 * done <= children.len());
            done
        }

        pub(crate) fn hash_batch(
            key_lanes: &[u64; KEY_LANES],
            inputs: &[u8],
            input_len: usize,
            out: &mut [Digest],
        ) -> usize {
            assert!(is_available());
            assert!(inputs.len() == input_len * out.len());
            let done = out.len() / WAYS * WAYS;
            if done > 0 {
                let wide_inputs = &inputs[..done * input_len];
                unsafe { hash_batch_impl(key_lanes, wide_inputs, input_len, &mut out[..done]) };
            }
            assert!(done % WAYS == 0 && done <= out.len());
            done
        }

        pub(crate) fn find_pow_nonce(
            key_lanes: &[u64; KEY_LANES],
            seed: &[u8; 32],
            bits: u32,
            start: u64,
            count: usize,
        ) -> Option<u64> {
            assert!(is_available());
            assert!(bits <= 64 && count % WAYS == 0);
            assert!(count == 0 || start <= u64::MAX - (count as u64 - 1));
            if count == 0 {
                return None;
            }
            let found = unsafe { find_pow_nonce_impl(key_lanes, seed, bits, start, count / WAYS) };
            assert!(found.is_none_or(|nonce| nonce >= start && nonce - start < count as u64));
            found
        }
    };
}
pub(crate) use define_keccak_wide_kernels;
