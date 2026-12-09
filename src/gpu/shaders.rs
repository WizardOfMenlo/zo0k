use super::PowKernel;
use crate::arch::blake3::portable::{BLOCK_LEN, CHUNK_END, CHUNK_START, IV, KEYED_HASH, MSG_SCHEDULE, ROOT};
use crate::arch::keccak::portable::{LANES, ROUND_CONSTANTS, ROUNDS};
use std::fmt::Write;

const POW_INPUT_BYTES: u32 = 40;
const BLAKE3_QUARTERS: [[usize; 4]; 8] = [
    [0, 4, 8, 12],
    [1, 5, 9, 13],
    [2, 6, 10, 14],
    [3, 7, 11, 15],
    [0, 5, 10, 15],
    [1, 6, 11, 12],
    [2, 7, 8, 13],
    [3, 4, 9, 14],
];
const KECCAK_RHO: [u32; LANES] =
    [0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43, 25, 39, 41, 45, 15, 21, 8, 18, 2, 61, 56, 14];

const HEADER: &str = "#include <metal_stdlib>
using namespace metal;
";

const BLAKE3_HEAD: &str = "
static inline uint rotr32(uint x, uint n) { return (x >> n) | (x << (32u - n)); }

#define G(a, b, c, d, x, y) \\
    a = a + b + (x); d = rotr32(d ^ a, 16u); \\
    c = c + d; b = rotr32(b ^ c, 12u); \\
    a = a + b + (y); d = rotr32(d ^ a, 8u); \\
    c = c + d; b = rotr32(b ^ c, 7u);

struct Blake3Pow {
    uint key[8];
    uint seed[8];
    uint start_lo;
    uint start_hi;
    uint mask0;
    uint mask1;
    uint count;
    uint thread_nonces;
    uint pad0;
    uint pad1;
};

kernel void blake3_pow(constant Blake3Pow &p [[buffer(0)]],
                       device atomic_uint *best [[buffer(1)]],
                       uint gid [[thread_position_in_grid]]) {
    uint base = gid * p.thread_nonces;
    if (atomic_load_explicit(best, memory_order_relaxed) < base) {
        return;
    }
    for (uint j = 0u; j < p.thread_nonces; j++) {
        uint offset = base + j;
        if (offset >= p.count) {
            return;
        }
        uint m8 = p.start_lo + offset;
        uint m9 = p.start_hi + (m8 < p.start_lo ? 1u : 0u);
";

const BLAKE3_TAIL: &str = "        if ((((s0 ^ s8) & p.mask0) | ((s1 ^ s9) & p.mask1)) == 0u) {
            atomic_fetch_min_explicit(best, offset, memory_order_relaxed);
            return;
        }
    }
}
";

const KECCAK_HEAD: &str = "
static inline ulong rotl64(ulong x, uint n) { return (x << n) | (x >> (64u - n)); }

struct KeccakPow {
    ulong key[4];
    ulong seed[4];
    ulong start;
    ulong mask;
    uint count;
    uint thread_nonces;
};

kernel void keccak_pow(constant KeccakPow &p [[buffer(0)]],
                       device atomic_uint *best [[buffer(1)]],
                       uint gid [[thread_position_in_grid]]) {
    uint base = gid * p.thread_nonces;
    if (atomic_load_explicit(best, memory_order_relaxed) < base) {
        return;
    }
    for (uint j = 0u; j < p.thread_nonces; j++) {
        uint offset = base + j;
        if (offset >= p.count) {
            return;
        }
";

const KECCAK_TAIL: &str = "            a0 ^= RC[r];
        }
        if ((a0 & p.mask) == 0ul) {
            atomic_fetch_min_explicit(best, offset, memory_order_relaxed);
            return;
        }
    }
}
";

fn blake3_message(word: usize) -> String {
    assert!(word < 16);
    match word {
        0..8 => format!("p.seed[{word}]"),
        8 => "m8".to_string(),
        9 => "m9".to_string(),
        _ => "0u".to_string(),
    }
}

fn blake3_pow() -> String {
    const { assert!(BLOCK_LEN == 64 && POW_INPUT_BYTES as usize <= BLOCK_LEN) };
    let mut text = format!("{HEADER}{BLAKE3_HEAD}");
    for word in 0..8 {
        writeln!(text, "        uint s{word} = p.key[{word}];").expect("a string grows");
    }
    for (word, constant) in IV.iter().take(4).enumerate() {
        writeln!(text, "        uint s{} = {constant:#010x}u;", word + 8).expect("a string grows");
    }
    let flags = KEYED_HASH | CHUNK_START | CHUNK_END | ROOT;
    writeln!(text, "        uint s12 = 0u;\n        uint s13 = 0u;").expect("a string grows");
    writeln!(text, "        uint s14 = {POW_INPUT_BYTES}u;\n        uint s15 = {flags}u;")
        .expect("a string grows");
    for schedule in &MSG_SCHEDULE {
        for (index, [a, b, c, d]) in BLAKE3_QUARTERS.iter().enumerate() {
            let (x, y) = (blake3_message(schedule[2 * index]), blake3_message(schedule[2 * index + 1]));
            writeln!(text, "        G(s{a}, s{b}, s{c}, s{d}, {x}, {y})").expect("a string grows");
        }
    }
    text.push_str(BLAKE3_TAIL);
    assert_eq!(text.matches("G(s").count(), MSG_SCHEDULE.len() * BLAKE3_QUARTERS.len());
    text
}

fn keccak_round(text: &mut String) {
    let indent = "            ";
    for x in 0..5 {
        let column = [x, x + 5, x + 10, x + 15, x + 20].map(|lane| format!("a{lane}")).join(" ^ ");
        writeln!(text, "{indent}ulong c{x} = {column};").expect("a string grows");
    }
    for x in 0..5 {
        writeln!(text, "{indent}ulong d{x} = c{} ^ rotl64(c{}, 1u);", (x + 4) % 5, (x + 1) % 5)
            .expect("a string grows");
    }
    for (source, rotation) in KECCAK_RHO.into_iter().enumerate() {
        let (x, y) = (source % 5, source / 5);
        let target = y + 5 * ((2 * x + 3 * y) % 5);
        let value = match rotation {
            0 => format!("a{source} ^ d{x}"),
            _ => format!("rotl64(a{source} ^ d{x}, {rotation}u)"),
        };
        writeln!(text, "{indent}ulong b{target} = {value};").expect("a string grows");
    }
    for lane in 0..LANES {
        let (x, row) = (lane % 5, 5 * (lane / 5));
        writeln!(text, "{indent}a{lane} = b{lane} ^ (~b{} & b{});", (x + 1) % 5 + row, (x + 2) % 5 + row)
            .expect("a string grows");
    }
    assert!(text.ends_with(";\n"));
}

fn keccak_pow() -> String {
    const { assert!(LANES == 25 && ROUNDS == 24) };
    let mut text = format!("{HEADER}\nconstant ulong RC[{ROUNDS}] = {{\n");
    for constant in ROUND_CONSTANTS {
        writeln!(text, "    {constant:#018x}ul,").expect("a string grows");
    }
    text.push_str("};\n");
    text.push_str(KECCAK_HEAD);
    for lane in 0..LANES {
        let value = match lane {
            0..4 => format!("p.key[{lane}]"),
            4..8 => format!("p.seed[{}]", lane - 4),
            8 => "p.start + (ulong)offset".to_string(),
            9 => "0x01ul".to_string(),
            16 => "0x8000000000000000ul".to_string(),
            _ => "0ul".to_string(),
        };
        writeln!(text, "        ulong a{lane} = {value};").expect("a string grows");
    }
    writeln!(text, "        for (uint r = 0u; r < {ROUNDS}u; r++) {{").expect("a string grows");
    keccak_round(&mut text);
    text.push_str(KECCAK_TAIL);
    assert_eq!(text.matches("rotl64(a").count(), LANES - 1);
    text
}

pub(super) fn function(kernel: PowKernel) -> &'static str {
    match kernel {
        PowKernel::Blake3 => "blake3_pow",
        PowKernel::Keccak256 => "keccak_pow",
    }
}

pub(super) fn source(kernel: PowKernel) -> String {
    let text = match kernel {
        PowKernel::Blake3 => blake3_pow(),
        PowKernel::Keccak256 => keccak_pow(),
    };
    assert!(text.starts_with(HEADER));
    assert!(text.contains(function(kernel)));
    text
}
