pub const OUT_LEN: usize = 32;
pub const RATE_BYTES: usize = 136;

pub const RATE_LANES: usize = RATE_BYTES / 8;
pub const LANES: usize = 25;
pub const ROUNDS: usize = 24;

pub const ROUND_CONSTANTS: [u64; ROUNDS] = [
    0x0000000000000001,
    0x0000000000008082,
    0x800000000000808a,
    0x8000000080008000,
    0x000000000000808b,
    0x0000000080000001,
    0x8000000080008081,
    0x8000000000008009,
    0x000000000000008a,
    0x0000000000000088,
    0x0000000080008009,
    0x000000008000000a,
    0x000000008000808b,
    0x800000000000008b,
    0x8000000000008089,
    0x8000000000008003,
    0x8000000000008002,
    0x8000000000000080,
    0x000000000000800a,
    0x800000008000000a,
    0x8000000080008081,
    0x8000000000008080,
    0x0000000080000001,
    0x8000000080008008,
];

#[inline(always)]
pub fn round_scalar_inplace(a: &mut [u64; LANES], round_constant: u64) {
    let c0 = a[0] ^ a[5] ^ a[10] ^ a[15] ^ a[20];
    let c1 = a[1] ^ a[6] ^ a[11] ^ a[16] ^ a[21];
    let c2 = a[2] ^ a[7] ^ a[12] ^ a[17] ^ a[22];
    let c3 = a[3] ^ a[8] ^ a[13] ^ a[18] ^ a[23];
    let c4 = a[4] ^ a[9] ^ a[14] ^ a[19] ^ a[24];
    let d = [
        c4 ^ c1.rotate_left(1),
        c0 ^ c2.rotate_left(1),
        c1 ^ c3.rotate_left(1),
        c2 ^ c4.rotate_left(1),
        c3 ^ c0.rotate_left(1),
    ];
    for x in 0..5 {
        a[x] ^= d[x];
        a[x + 5] ^= d[x];
        a[x + 10] ^= d[x];
        a[x + 15] ^= d[x];
        a[x + 20] ^= d[x];
    }
    let mut t = a[1];
    macro_rules! rho_pi {
        ($i:expr, $r:expr) => {
            let next = a[$i];
            a[$i] = t.rotate_left($r);
            t = next;
        };
    }
    rho_pi!(10, 1);
    rho_pi!(7, 3);
    rho_pi!(11, 6);
    rho_pi!(17, 10);
    rho_pi!(18, 15);
    rho_pi!(3, 21);
    rho_pi!(5, 28);
    rho_pi!(16, 36);
    rho_pi!(8, 45);
    rho_pi!(21, 55);
    rho_pi!(24, 2);
    rho_pi!(4, 14);
    rho_pi!(15, 27);
    rho_pi!(23, 41);
    rho_pi!(19, 56);
    rho_pi!(13, 8);
    rho_pi!(12, 25);
    rho_pi!(2, 43);
    rho_pi!(20, 62);
    rho_pi!(14, 18);
    rho_pi!(22, 39);
    rho_pi!(9, 61);
    rho_pi!(6, 20);
    a[1] = t.rotate_left(44);
    for row in 0..5 {
        let y = row * 5;
        let (b0, b1, b2, b3, b4) = (a[y], a[y + 1], a[y + 2], a[y + 3], a[y + 4]);
        a[y] = b0 ^ (!b1 & b2);
        a[y + 1] = b1 ^ (!b2 & b3);
        a[y + 2] = b2 ^ (!b3 & b4);
        a[y + 3] = b3 ^ (!b4 & b0);
        a[y + 4] = b4 ^ (!b0 & b1);
    }
    a[0] ^= round_constant;
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[inline(always)]
pub fn final_round_row0_scalar(a: &[u64; LANES]) -> [u64; 4] {
    let c0 = a[0] ^ a[5] ^ a[10] ^ a[15] ^ a[20];
    let c1 = a[1] ^ a[6] ^ a[11] ^ a[16] ^ a[21];
    let c2 = a[2] ^ a[7] ^ a[12] ^ a[17] ^ a[22];
    let c3 = a[3] ^ a[8] ^ a[13] ^ a[18] ^ a[23];
    let c4 = a[4] ^ a[9] ^ a[14] ^ a[19] ^ a[24];
    let d0 = c4 ^ c1.rotate_left(1);
    let d1 = c0 ^ c2.rotate_left(1);
    let d2 = c1 ^ c3.rotate_left(1);
    let d3 = c2 ^ c4.rotate_left(1);
    let d4 = c3 ^ c0.rotate_left(1);
    let b0 = a[0] ^ d0;
    let b1 = (a[6] ^ d1).rotate_left(44);
    let b2 = (a[12] ^ d2).rotate_left(43);
    let b3 = (a[18] ^ d3).rotate_left(21);
    let b4 = (a[24] ^ d4).rotate_left(14);
    [(b0 ^ (!b1 & b2)) ^ ROUND_CONSTANTS[23], b1 ^ (!b2 & b3), b2 ^ (!b3 & b4), b3 ^ (!b4 & b0)]
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[inline(always)]
pub fn final_round_lane0_scalar(a: &[u64; LANES]) -> u64 {
    let c0 = a[0] ^ a[5] ^ a[10] ^ a[15] ^ a[20];
    let c1 = a[1] ^ a[6] ^ a[11] ^ a[16] ^ a[21];
    let c2 = a[2] ^ a[7] ^ a[12] ^ a[17] ^ a[22];
    let c3 = a[3] ^ a[8] ^ a[13] ^ a[18] ^ a[23];
    let c4 = a[4] ^ a[9] ^ a[14] ^ a[19] ^ a[24];
    let d0 = c4 ^ c1.rotate_left(1);
    let d1 = c0 ^ c2.rotate_left(1);
    let d2 = c1 ^ c3.rotate_left(1);
    let b0 = a[0] ^ d0;
    let b1 = (a[6] ^ d1).rotate_left(44);
    let b2 = (a[12] ^ d2).rotate_left(43);
    (b0 ^ (!b1 & b2)) ^ ROUND_CONSTANTS[23]
}

pub fn keccak_f1600(state: &mut [u64; LANES]) {
    const { assert!(ROUND_CONSTANTS.len() == ROUNDS) };
    for &round_constant in &ROUND_CONSTANTS {
        round_scalar_inplace(state, round_constant);
    }
}

pub const fn lanes_from_32(bytes: &[u8; 32]) -> [u64; 4] {
    let mut lanes = [0u64; 4];
    let mut index = 0;
    while index < 4 {
        let base = index * 8;
        lanes[index] = u64::from_le_bytes([
            bytes[base],
            bytes[base + 1],
            bytes[base + 2],
            bytes[base + 3],
            bytes[base + 4],
            bytes[base + 5],
            bytes[base + 6],
            bytes[base + 7],
        ]);
        index += 1;
    }
    lanes
}

#[inline(always)]
pub fn digest_from_words(words: &[u64; 4]) -> [u8; OUT_LEN] {
    let mut digest = [0u8; OUT_LEN];
    for (bytes, &lane) in digest.as_chunks_mut::<8>().0.iter_mut().zip(words) {
        *bytes = lane.to_le_bytes();
    }
    digest
}

#[inline(always)]
pub fn digest_from_state(state: &[u64; LANES]) -> [u8; OUT_LEN] {
    digest_from_words(&[state[0], state[1], state[2], state[3]])
}

#[inline(always)]
fn absorb_block(state: &mut [u64; LANES], block: &[u8; RATE_BYTES], permute: fn(&mut [u64; LANES])) {
    const { assert!(RATE_LANES * 8 == RATE_BYTES) };
    for (lane, bytes) in state[..RATE_LANES].iter_mut().zip(block.as_chunks::<8>().0) {
        *lane ^= u64::from_le_bytes(*bytes);
    }
    permute(state);
}

#[inline(always)]
pub fn keccak256_with_key_lanes(
    key_lanes: &[u64; 4],
    mut input: &[u8],
    permute: fn(&mut [u64; LANES]),
) -> [u8; OUT_LEN] {
    const FIRST_PAYLOAD: usize = RATE_BYTES - 32;
    const { assert!(FIRST_PAYLOAD == 104) };
    let mut state = [0u64; LANES];
    state[..4].copy_from_slice(key_lanes);
    if input.len() < FIRST_PAYLOAD {
        let mut tail = [0u8; FIRST_PAYLOAD];
        tail[..input.len()].copy_from_slice(input);
        tail[input.len()] ^= 0x01;
        tail[FIRST_PAYLOAD - 1] ^= 0x80;
        for (lane, bytes) in state[4..RATE_LANES].iter_mut().zip(tail.as_chunks::<8>().0) {
            *lane ^= u64::from_le_bytes(*bytes);
        }
        permute(&mut state);
        return digest_from_state(&state);
    }
    let (head, rest) = input.split_first_chunk::<FIRST_PAYLOAD>().expect("first payload fits");
    for (lane, bytes) in state[4..RATE_LANES].iter_mut().zip(head.as_chunks::<8>().0) {
        *lane ^= u64::from_le_bytes(*bytes);
    }
    permute(&mut state);
    input = rest;
    while let Some((block, rest)) = input.split_first_chunk::<RATE_BYTES>() {
        absorb_block(&mut state, block, permute);
        input = rest;
    }
    assert!(input.len() < RATE_BYTES);
    let mut block = [0u8; RATE_BYTES];
    block[..input.len()].copy_from_slice(input);
    block[input.len()] ^= 0x01;
    block[RATE_BYTES - 1] ^= 0x80;
    absorb_block(&mut state, &block, permute);
    digest_from_state(&state)
}

#[inline(always)]
pub fn keccak256_node_pair(
    key_lanes: &[u64; 4],
    left: &[u8; 32],
    right: &[u8; 32],
    permute: fn(&mut [u64; LANES]),
) -> [u8; OUT_LEN] {
    const { assert!(RATE_BYTES == 136 && OUT_LEN == 32) };
    let mut state = [0u64; LANES];
    state[..4].copy_from_slice(key_lanes);
    state[4..8].copy_from_slice(&lanes_from_32(left));
    state[8..12].copy_from_slice(&lanes_from_32(right));
    state[12] = 0x01;
    state[16] = 0x8000_0000_0000_0000;
    permute(&mut state);
    digest_from_state(&state)
}

pub fn keccak256_node_pair_2x(
    key_lanes: &[u64; 4],
    children: &[[u8; 32]; 4],
    permute: fn(&mut [u64; LANES]),
) -> [[u8; OUT_LEN]; 2] {
    assert_eq!(children.len(), 4);
    assert_eq!(key_lanes.len(), 4);
    [
        keccak256_node_pair(key_lanes, &children[0], &children[1], permute),
        keccak256_node_pair(key_lanes, &children[2], &children[3], permute),
    ]
}

pub fn keccak256_domain_2x(
    key_lanes: &[u64; 4],
    in0: &[u8],
    in1: &[u8],
    permute: fn(&mut [u64; LANES]),
) -> [[u8; OUT_LEN]; 2] {
    assert_eq!(in0.len(), in1.len());
    assert_eq!(key_lanes.len(), 4);
    [keccak256_with_key_lanes(key_lanes, in0, permute), keccak256_with_key_lanes(key_lanes, in1, permute)]
}

#[inline(always)]
pub fn hash_challenge_lanes(
    key_lanes: &[u64; 4],
    seed: &[u8; 32],
    counter: u64,
    permute: fn(&mut [u64; LANES]),
) -> [u8; OUT_LEN] {
    const { assert!(RATE_BYTES == 136 && OUT_LEN == 32) };
    let mut state = [0u64; LANES];
    state[..4].copy_from_slice(key_lanes);
    state[4..8].copy_from_slice(&lanes_from_32(seed));
    state[8] = counter;
    state[9] = 0x01;
    state[16] = 0x8000_0000_0000_0000;
    permute(&mut state);
    digest_from_state(&state)
}

#[inline(always)]
pub fn pow_bits(key_lanes: &[u64; 4], seed: &[u8; 32], nonce: u64, permute: fn(&mut [u64; LANES])) -> u32 {
    const { assert!(RATE_BYTES == 136 && OUT_LEN == 32) };
    let mut state = [0u64; LANES];
    state[..4].copy_from_slice(key_lanes);
    state[4..8].copy_from_slice(&lanes_from_32(seed));
    state[8] = nonce;
    state[9] = 0x01;
    state[16] = 0x8000_0000_0000_0000;
    permute(&mut state);
    let bits = state[0].swap_bytes().leading_zeros();
    assert!(bits <= 64);
    bits
}

pub fn find_pow_nonce(
    key_lanes: &[u64; 4],
    seed: &[u8; 32],
    bits: u32,
    start: u64,
    count: usize,
) -> Option<u64> {
    assert!(bits <= 64);
    assert!(count == 0 || start <= u64::MAX - (count as u64 - 1));
    for offset in 0..count {
        let nonce = start + offset as u64;
        if pow_bits(key_lanes, seed, nonce, keccak_f1600) >= bits {
            return Some(nonce);
        }
    }
    None
}
