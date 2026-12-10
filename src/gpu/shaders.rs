use super::{Kernel, interleave_u64};
use crate::arch::blake3::portable::{
    BLOCK_LEN, CHUNK_END, CHUNK_START, IV, KEYED_HASH, MSG_SCHEDULE, PARENT, ROOT,
};
use crate::arch::keccak::portable::{LANES, ROUND_CONSTANTS, ROUNDS};
use std::fmt::Write;

const POW_INPUT_BYTES: u32 = 40;
pub const MERKLE_GROUP_THREADS: usize = 256;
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dialect {
    Metal,
    OpenCl,
}

impl Dialect {
    pub const ALL: [Dialect; 2] = [Dialect::Metal, Dialect::OpenCl];

    pub const fn name(self) -> &'static str {
        match self {
            Dialect::Metal => "metal",
            Dialect::OpenCl => "opencl",
        }
    }
}

pub const POISON: &str = "\nstatic inline void zo0k_injected(void) { zo0k_undeclared = 1; }\n";

const METAL_PRELUDE: &str = "#include <metal_stdlib>
using namespace metal;
#define params_mem constant
#define GROUP_MEMORY mem_flags::mem_threadgroup
#define ROW(T, r) ((device const T *)row_addrs[r])
";

const OPENCL_PRELUDE: &str = "#define thread
#define device __global
#define threadgroup __local
#define params_mem
#define memory_order_relaxed 0
#define atomic_load_explicit(object, order) (*(object))
#define atomic_fetch_min_explicit(object, value, order) atomic_min(object, value)
#define GROUP_MEMORY CLK_LOCAL_MEM_FENCE
#define threadgroup_barrier(flags) barrier(flags)
#define uint2(a, b) ((uint2)(a, b))
#define uint4(a) ((uint4)(a))
#define ROW(T, r) ((__global const T *)(rows + (ulong)(r) * (ulong)p.row_bytes))
";

pub const fn prelude(dialect: Dialect) -> &'static str {
    match dialect {
        Dialect::Metal => METAL_PRELUDE,
        Dialect::OpenCl => OPENCL_PRELUDE,
    }
}

fn pow_entry(dialect: Dialect, name: &str, params: &str) -> String {
    assert!(!name.is_empty() && !params.is_empty());
    let entry = match dialect {
        Dialect::Metal => format!(
            "
kernel void {name}(constant {params} &p [[buffer(0)]],
                device atomic_uint *best [[buffer(1)]],
                uint gid [[thread_position_in_grid]]) {{
"
        ),
        Dialect::OpenCl => format!(
            "
__kernel void {name}({params} p, __global volatile uint *best) {{
    uint gid = (uint)get_global_id(0);
"
        ),
    };
    assert!(entry.starts_with('\n') && entry.ends_with('\n'));
    entry
}

fn merkle_entry(dialect: Dialect, name: &str, params: &str, word: &str) -> String {
    assert!(!name.is_empty() && !params.is_empty() && !word.is_empty());
    let entry = match dialect {
        Dialect::Metal => format!(
            "
kernel void {name}(constant {params} &p [[buffer(0)]],
                constant ulong *row_addrs [[buffer(1)]],
                device {word} *out_digests [[buffer(2)]],
                uint gid [[thread_position_in_grid]],
                uint lid [[thread_position_in_threadgroup]],
                uint tgid [[threadgroup_position_in_grid]],
                uint tg_size [[threads_per_threadgroup]]) {{
"
        ),
        Dialect::OpenCl => format!(
            "
__kernel void {name}({params} p, __global const uchar *rows, __global {word} *out_digests) {{
    uint gid = (uint)get_global_id(0);
    uint lid = (uint)get_local_id(0);
    uint tgid = (uint)get_group_id(0);
    uint tg_size = (uint)get_local_size(0);
"
        ),
    };
    assert!(entry.starts_with('\n') && entry.ends_with('\n'));
    entry
}

const BLAKE3_G_MACROS: &str = "
#define G(a, b, c, d, x, y) \\
    a = a + b + (x); d = rotate(d ^ a, 16u); \\
    c = c + d; b = rotate(b ^ c, 20u); \\
    a = a + b + (y); d = rotate(d ^ a, 24u); \\
    c = c + d; b = rotate(b ^ c, 25u);

#define G_A(a, b, c, d, x, y) \\
    a = a + b + (x); d = rotate(d ^ a, 16u); \\
    c = c + d; b = rotate(b ^ c, 20u); \\
    a = a + b + (y);

#define G_C(a, b, c, d, x, y) \\
    a = a + b + (x); d = rotate(d ^ a, 16u); \\
    c = c + d; b = rotate(b ^ c, 20u); \\
    a = a + b + (y); d = rotate(d ^ a, 24u); \\
    c = c + d;
";

const BLAKE3_POW_PARAMS: &str = "
typedef struct {
    uint init[16];
    uint seed[8];
    uint start_lo;
    uint start_hi;
    uint mask0;
    uint mask1;
    uint count;
    uint thread_nonces;
    uint pad0;
    uint pad1;
} Blake3Pow;
";

const BLAKE3_POW_HEAD: &str = "    uint base = gid * p.thread_nonces;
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

const INTERLEAVE_HELPERS: &str = "
static inline uint compact_even16(uint x) {
    x &= 0x55555555u;
    x = (x | (x >> 1u)) & 0x33333333u;
    x = (x | (x >> 2u)) & 0x0f0f0f0fu;
    x = (x | (x >> 4u)) & 0x00ff00ffu;
    return (x | (x >> 8u)) & 0x0000ffffu;
}

static inline uint2 interleave64(ulong v) {
    uint lo = (uint)v;
    uint hi = (uint)(v >> 32u);
    return uint2(
        compact_even16(lo) | (compact_even16(hi) << 16u),
        compact_even16(lo >> 1u) | (compact_even16(hi >> 1u) << 16u)
    );
}
";

const DEINTERLEAVE_HELPERS: &str = "
static inline uint expand_even16(uint x) {
    x &= 0x0000ffffu;
    x = (x | (x << 8u)) & 0x00ff00ffu;
    x = (x | (x << 4u)) & 0x0f0f0f0fu;
    x = (x | (x << 2u)) & 0x33333333u;
    return (x | (x << 1u)) & 0x55555555u;
}

static inline ulong deinterleave64(uint2 v) {
    uint lo = expand_even16(v.x) | (expand_even16(v.y) << 1u);
    uint hi = expand_even16(v.x >> 16u) | (expand_even16(v.y >> 16u) << 1u);
    return (ulong)lo | ((ulong)hi << 32u);
}
";

const KECCAK_POW_PARAMS: &str = "
typedef struct {
    uint2 key[4];
    uint2 seed[4];
    uint2 mask;
    ulong start;
    uint count;
    uint thread_nonces;
} KeccakPow;
";

const KECCAK_POW_HEAD: &str = "    uint base = gid * p.thread_nonces;
    if (atomic_load_explicit(best, memory_order_relaxed) < base) {
        return;
    }
    for (uint j = 0u; j < p.thread_nonces; j++) {
        uint offset = base + j;
        if (offset >= p.count) {
            return;
        }
        if (j > 0u && atomic_load_explicit(best, memory_order_relaxed) < offset) {
            return;
        }
";

const BLAKE3_MERKLE_PARAMS: &str = "
typedef struct {
    uint leaf_key[8];
    uint node_key[8];
    ulong start_col;
    uint num_rows;
    uint elem_words;
    uint num_blocks;
    uint skip_levels;
    uint block_size;
    uint row_bytes;
} Blake3Merkle;
";

const BLAKE3_MERKLE_SINGLE_BODY: &str = "    threadgroup uint tg[MERKLE_TG][8];
    uint tg_blocks = tg_size >> p.skip_levels;
    uint tg_block_base = tgid * tg_blocks;
    uint tg_valid_blocks = tg_block_base < p.num_blocks ? min(tg_blocks, p.num_blocks - tg_block_base) : 0u;
    uint tg_valid_leaves = tg_valid_blocks << p.skip_levels;
    if (lid < tg_valid_leaves) {
        ulong pos = p.start_col + (ulong)gid;
        uint cv0 = p.leaf_key[0], cv1 = p.leaf_key[1], cv2 = p.leaf_key[2], cv3 = p.leaf_key[3];
        uint cv4 = p.leaf_key[4], cv5 = p.leaf_key[5], cv6 = p.leaf_key[6], cv7 = p.leaf_key[7];
        uint c0 = (uint)pos;
        uint c1 = (uint)(pos >> 32u);
        uint flags = B3_KEYED_HASH | B3_CHUNK_START;
        if (p.elem_words == 8u) {
            uint r = 0u;
            for (; r + 1u < p.num_rows; r += 2u) {
                device const uint4 *ra = ROW(uint4, r);
                device const uint4 *rb = ROW(uint4, r + 1u);
                uint4 v0 = ra[2u * gid];
                uint4 v1 = ra[2u * gid + 1u];
                uint4 v2 = rb[2u * gid];
                uint4 v3 = rb[2u * gid + 1u];
                blake3_compress_reg(&cv0, &cv1, &cv2, &cv3, &cv4, &cv5, &cv6, &cv7,
                    c0, c1, v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w, v2.x, v2.y, v2.z, v2.w, v3.x, v3.y,
                    64u, flags);
                flags = B3_KEYED_HASH;
                c0 = v3.z;
                c1 = v3.w;
            }
            if (r < p.num_rows) {
                device const uint4 *ra = ROW(uint4, r);
                uint4 v0 = ra[2u * gid];
                uint4 v1 = ra[2u * gid + 1u];
                blake3_compress_reg(&cv0, &cv1, &cv2, &cv3, &cv4, &cv5, &cv6, &cv7,
                    c0, c1, v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w, 0u, 0u, 0u, 0u, 0u, 0u,
                    40u, flags | B3_CHUNK_END | B3_ROOT);
            } else {
                blake3_compress_reg(&cv0, &cv1, &cv2, &cv3, &cv4, &cv5, &cv6, &cv7,
                    c0, c1, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
                    8u, flags | B3_CHUNK_END | B3_ROOT);
            }
        } else {
            uint r = 0u;
            for (; r + 3u < p.num_rows; r += 4u) {
                uint4 v0 = (ROW(uint4, r))[gid];
                uint4 v1 = (ROW(uint4, r + 1u))[gid];
                uint4 v2 = (ROW(uint4, r + 2u))[gid];
                uint4 v3 = (ROW(uint4, r + 3u))[gid];
                blake3_compress_reg(&cv0, &cv1, &cv2, &cv3, &cv4, &cv5, &cv6, &cv7,
                    c0, c1, v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w, v2.x, v2.y, v2.z, v2.w, v3.x, v3.y,
                    64u, flags);
                flags = B3_KEYED_HASH;
                c0 = v3.z;
                c1 = v3.w;
            }
            uint rem = p.num_rows - r;
            uint4 v0 = rem >= 1u ? (ROW(uint4, r))[gid] : uint4(0u);
            uint4 v1 = rem >= 2u ? (ROW(uint4, r + 1u))[gid] : uint4(0u);
            uint4 v2 = rem >= 3u ? (ROW(uint4, r + 2u))[gid] : uint4(0u);
            blake3_compress_reg(&cv0, &cv1, &cv2, &cv3, &cv4, &cv5, &cv6, &cv7,
                c0, c1, v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w, v2.x, v2.y, v2.z, v2.w, 0u, 0u,
                8u + rem * 16u, flags | B3_CHUNK_END | B3_ROOT);
        }
        if (p.skip_levels == 0u) {
            out_digests[gid * 8u + 0u] = cv0;
            out_digests[gid * 8u + 1u] = cv1;
            out_digests[gid * 8u + 2u] = cv2;
            out_digests[gid * 8u + 3u] = cv3;
            out_digests[gid * 8u + 4u] = cv4;
            out_digests[gid * 8u + 5u] = cv5;
            out_digests[gid * 8u + 6u] = cv6;
            out_digests[gid * 8u + 7u] = cv7;
        } else {
            tg[lid][0] = cv0; tg[lid][1] = cv1; tg[lid][2] = cv2; tg[lid][3] = cv3;
            tg[lid][4] = cv4; tg[lid][5] = cv5; tg[lid][6] = cv6; tg[lid][7] = cv7;
        }
    }
    if (p.skip_levels == 0u) {
        return;
    }
    threadgroup_barrier(GROUP_MEMORY);
    for (uint step = 0u; step < p.skip_levels; step++) {
        uint active = tg_valid_leaves >> (step + 1u);
        uint n0, n1, n2, n3, n4, n5, n6, n7;
        if (lid < active) {
            uint left_i = 2u * lid;
            uint right_i = left_i + 1u;
            n0 = p.node_key[0]; n1 = p.node_key[1]; n2 = p.node_key[2]; n3 = p.node_key[3];
            n4 = p.node_key[4]; n5 = p.node_key[5]; n6 = p.node_key[6]; n7 = p.node_key[7];
            blake3_compress_reg(&n0, &n1, &n2, &n3, &n4, &n5, &n6, &n7,
                tg[left_i][0], tg[left_i][1], tg[left_i][2], tg[left_i][3],
                tg[left_i][4], tg[left_i][5], tg[left_i][6], tg[left_i][7],
                tg[right_i][0], tg[right_i][1], tg[right_i][2], tg[right_i][3],
                tg[right_i][4], tg[right_i][5], tg[right_i][6], tg[right_i][7],
                64u, B3_KEYED_HASH | B3_CHUNK_START | B3_CHUNK_END | B3_ROOT);
        }
        threadgroup_barrier(GROUP_MEMORY);
        if (lid < active) {
            tg[lid][0] = n0; tg[lid][1] = n1; tg[lid][2] = n2; tg[lid][3] = n3;
            tg[lid][4] = n4; tg[lid][5] = n5; tg[lid][6] = n6; tg[lid][7] = n7;
        }
        threadgroup_barrier(GROUP_MEMORY);
    }
    if (lid < tg_valid_blocks) {
        uint out_base = (tg_block_base + lid) * 8u;
        for (uint i = 0u; i < 8u; i++) out_digests[out_base + i] = tg[lid][i];
    }
}
";

const BLAKE3_MERKLE_HELPERS: &str = "
static inline void blake3_push_full(
    params_mem uint leaf_key[8],
    thread uint chunk_cv[8],
    thread uint block[16],
    thread uint *blocks_in_chunk,
    thread uint *chunk_counter,
    thread uint cv_stack[6][8],
    thread uint *stack_len
) {
    uint flags = B3_KEYED_HASH | (*blocks_in_chunk == 0u ? B3_CHUNK_START : 0u)
        | (*blocks_in_chunk == 15u ? B3_CHUNK_END : 0u);
    uint out[8];
    blake3_compress(chunk_cv, block, *chunk_counter, 0u, 64u, flags, out);
    if (*blocks_in_chunk < 15u) {
        for (uint i = 0u; i < 8u; i++) chunk_cv[i] = out[i];
        (*blocks_in_chunk)++;
        return;
    }
    uint total = *chunk_counter + 1u;
    uint key_copy[8];
    for (uint i = 0u; i < 8u; i++) key_copy[i] = leaf_key[i];
    while ((total & 1u) == 0u) {
        (*stack_len)--;
        uint pblock[16];
        for (uint i = 0u; i < 8u; i++) {
            pblock[i] = cv_stack[*stack_len][i];
            pblock[i + 8u] = out[i];
        }
        blake3_compress(key_copy, pblock, 0u, 0u, 64u, B3_KEYED_HASH | B3_PARENT, out);
        total >>= 1u;
    }
    for (uint i = 0u; i < 8u; i++) {
        cv_stack[*stack_len][i] = out[i];
        chunk_cv[i] = leaf_key[i];
    }
    (*stack_len)++;
    *blocks_in_chunk = 0u;
    (*chunk_counter)++;
}

static inline void blake3_push_u4(
    params_mem uint leaf_key[8],
    thread uint chunk_cv[8],
    thread uint block[16],
    thread uint *bpos,
    thread uint *blocks_in_chunk,
    thread uint *chunk_counter,
    thread uint cv_stack[6][8],
    thread uint *stack_len,
    uint4 v
) {
    if (*bpos < 14u) {
        block[*bpos] = v.x;
        block[*bpos + 1u] = v.y;
        block[*bpos + 2u] = v.z;
        block[*bpos + 3u] = v.w;
        *bpos += 4u;
    } else {
        block[14] = v.x;
        block[15] = v.y;
        blake3_push_full(leaf_key, chunk_cv, block, blocks_in_chunk, chunk_counter, cv_stack, stack_len);
        block[0] = v.z;
        block[1] = v.w;
        *bpos = 2u;
    }
}
";

const BLAKE3_MERKLE_BODY: &str = "    threadgroup uint tg[MERKLE_TG][8];
    uint tg_blocks = tg_size >> p.skip_levels;
    uint tg_block_base = tgid * tg_blocks;
    uint tg_valid_blocks = tg_block_base < p.num_blocks ? min(tg_blocks, p.num_blocks - tg_block_base) : 0u;
    uint tg_valid_leaves = tg_valid_blocks << p.skip_levels;
    if (lid < tg_valid_leaves) {
        ulong pos = p.start_col + (ulong)gid;
        uint chunk_cv[8];
        for (uint i = 0u; i < 8u; i++) chunk_cv[i] = p.leaf_key[i];
        uint block[16];
        block[0] = (uint)pos;
        block[1] = (uint)(pos >> 32u);
        uint bpos = 2u;
        uint blocks_in_chunk = 0u;
        uint chunk_counter = 0u;
        uint cv_stack[6][8];
        uint stack_len = 0u;
        for (uint r = 0u; r < p.num_rows; r++) {
            device const uint4 *row = ROW(uint4, r);
            if (p.elem_words == 4u) {
                blake3_push_u4(p.leaf_key, chunk_cv, block, &bpos, &blocks_in_chunk, &chunk_counter, cv_stack, &stack_len, row[gid]);
            } else {
                blake3_push_u4(p.leaf_key, chunk_cv, block, &bpos, &blocks_in_chunk, &chunk_counter, cv_stack, &stack_len, row[2u * gid]);
                blake3_push_u4(p.leaf_key, chunk_cv, block, &bpos, &blocks_in_chunk, &chunk_counter, cv_stack, &stack_len, row[2u * gid + 1u]);
            }
        }
        for (uint i = bpos; i < 16u; i++) block[i] = 0u;
        uint final_flags = B3_KEYED_HASH | (blocks_in_chunk == 0u ? B3_CHUNK_START : 0u) | B3_CHUNK_END;
        uint leaf[8];
        if (chunk_counter == 0u) {
            blake3_compress(chunk_cv, block, 0u, 0u, bpos * 4u, final_flags | B3_ROOT, leaf);
        } else {
            blake3_compress(chunk_cv, block, chunk_counter, 0u, bpos * 4u, final_flags, leaf);
            uint key_copy[8];
            for (uint i = 0u; i < 8u; i++) key_copy[i] = p.leaf_key[i];
            while (stack_len > 1u) {
                stack_len--;
                uint pblock[16];
                for (uint i = 0u; i < 8u; i++) {
                    pblock[i] = cv_stack[stack_len][i];
                    pblock[i + 8u] = leaf[i];
                }
                blake3_compress(key_copy, pblock, 0u, 0u, 64u, B3_KEYED_HASH | B3_PARENT, leaf);
            }
            uint pblock[16];
            for (uint i = 0u; i < 8u; i++) {
                pblock[i] = cv_stack[0][i];
                pblock[i + 8u] = leaf[i];
            }
            blake3_compress(key_copy, pblock, 0u, 0u, 64u, B3_KEYED_HASH | B3_PARENT | B3_ROOT, leaf);
        }
        if (p.skip_levels == 0u) {
            for (uint i = 0u; i < 8u; i++) out_digests[gid * 8u + i] = leaf[i];
        } else {
            for (uint i = 0u; i < 8u; i++) tg[lid][i] = leaf[i];
        }
    }
    if (p.skip_levels == 0u) {
        return;
    }
    threadgroup_barrier(GROUP_MEMORY);
    uint node_key[8];
    for (uint i = 0u; i < 8u; i++) node_key[i] = p.node_key[i];
    for (uint step = 0u; step < p.skip_levels; step++) {
        uint active = tg_valid_leaves >> (step + 1u);
        uint parent[8];
        if (lid < active) {
            uint pblock[16];
            uint left_i = 2u * lid;
            uint right_i = left_i + 1u;
            for (uint i = 0u; i < 8u; i++) {
                pblock[i] = tg[left_i][i];
                pblock[i + 8u] = tg[right_i][i];
            }
            blake3_compress(node_key, pblock, 0u, 0u, 64u, B3_KEYED_HASH | B3_CHUNK_START | B3_CHUNK_END | B3_ROOT, parent);
        }
        threadgroup_barrier(GROUP_MEMORY);
        if (lid < active) {
            for (uint i = 0u; i < 8u; i++) tg[lid][i] = parent[i];
        }
        threadgroup_barrier(GROUP_MEMORY);
    }
    if (lid < tg_valid_blocks) {
        uint out_base = (tg_block_base + lid) * 8u;
        for (uint i = 0u; i < 8u; i++) out_digests[out_base + i] = tg[lid][i];
    }
}
";

const KECCAK_MERKLE_PARAMS: &str = "
typedef struct {
    uint2 leaf_key[4];
    uint2 node_key[4];
    ulong start_col;
    uint num_rows;
    uint elem_lanes;
    uint num_blocks;
    uint skip_levels;
    uint block_size;
    uint row_bytes;
} KeccakMerkle;
";

const KECCAK_MERKLE_HELPERS: &str = "
static inline void keccak_absorb(thread KeccakState *s, thread uint *lane, uint2 val) {
    keccak_xor_lane(s, *lane, val);
    (*lane)++;
    if (*lane == 17u) {
        keccak_f1600(s);
        *lane = 0u;
    }
}
";

const KECCAK_MERKLE_BODY: &str = "    threadgroup uint2 tg[MERKLE_TG][4];
    uint tg_blocks = tg_size >> p.skip_levels;
    uint tg_block_base = tgid * tg_blocks;
    uint tg_valid_blocks = tg_block_base < p.num_blocks ? min(tg_blocks, p.num_blocks - tg_block_base) : 0u;
    uint tg_valid_leaves = tg_valid_blocks << p.skip_levels;
    if (lid < tg_valid_leaves) {
        ulong pos = p.start_col + (ulong)gid;
        KeccakState s;
        keccak_zero(&s);
        s.a0 = p.leaf_key[0];
        s.a1 = p.leaf_key[1];
        s.a2 = p.leaf_key[2];
        s.a3 = p.leaf_key[3];
        s.a4 = interleave64(pos);
        uint pos_lane = 5u;
        for (uint r = 0u; r < p.num_rows; r++) {
            device const ulong2 *row = ROW(ulong2, r);
            if (p.elem_lanes == 2u) {
                ulong2 v = row[gid];
                keccak_absorb(&s, &pos_lane, interleave64(v.x));
                keccak_absorb(&s, &pos_lane, interleave64(v.y));
            } else {
                ulong2 v0 = row[2u * gid];
                ulong2 v1 = row[2u * gid + 1u];
                keccak_absorb(&s, &pos_lane, interleave64(v0.x));
                keccak_absorb(&s, &pos_lane, interleave64(v0.y));
                keccak_absorb(&s, &pos_lane, interleave64(v1.x));
                keccak_absorb(&s, &pos_lane, interleave64(v1.y));
            }
        }
        keccak_xor_lane(&s, pos_lane, uint2(1u, 0u));
        s.a16 ^= uint2(0u, 0x80000000u);
        keccak_f1600(&s);
        if (p.skip_levels == 0u) {
            out_digests[gid * 4u + 0u] = deinterleave64(s.a0);
            out_digests[gid * 4u + 1u] = deinterleave64(s.a1);
            out_digests[gid * 4u + 2u] = deinterleave64(s.a2);
            out_digests[gid * 4u + 3u] = deinterleave64(s.a3);
        } else {
            tg[lid][0] = s.a0;
            tg[lid][1] = s.a1;
            tg[lid][2] = s.a2;
            tg[lid][3] = s.a3;
        }
    }
    if (p.skip_levels == 0u) {
        return;
    }
    threadgroup_barrier(GROUP_MEMORY);
    for (uint step = 0u; step < p.skip_levels; step++) {
        uint active = tg_valid_leaves >> (step + 1u);
        uint2 d0, d1, d2, d3;
        if (lid < active) {
            uint left_i = 2u * lid;
            uint right_i = left_i + 1u;
            KeccakState s;
            keccak_zero(&s);
            s.a0 = p.node_key[0];
            s.a1 = p.node_key[1];
            s.a2 = p.node_key[2];
            s.a3 = p.node_key[3];
            s.a4 = tg[left_i][0];
            s.a5 = tg[left_i][1];
            s.a6 = tg[left_i][2];
            s.a7 = tg[left_i][3];
            s.a8 = tg[right_i][0];
            s.a9 = tg[right_i][1];
            s.a10 = tg[right_i][2];
            s.a11 = tg[right_i][3];
            s.a12 = uint2(1u, 0u);
            s.a16 = uint2(0u, 0x80000000u);
            keccak_f1600(&s);
            d0 = s.a0;
            d1 = s.a1;
            d2 = s.a2;
            d3 = s.a3;
        }
        threadgroup_barrier(GROUP_MEMORY);
        if (lid < active) {
            tg[lid][0] = d0;
            tg[lid][1] = d1;
            tg[lid][2] = d2;
            tg[lid][3] = d3;
        }
        threadgroup_barrier(GROUP_MEMORY);
    }
    if (lid < tg_valid_blocks) {
        uint out_base = (tg_block_base + lid) * 4u;
        out_digests[out_base + 0u] = deinterleave64(tg[lid][0]);
        out_digests[out_base + 1u] = deinterleave64(tg[lid][1]);
        out_digests[out_base + 2u] = deinterleave64(tg[lid][2]);
        out_digests[out_base + 3u] = deinterleave64(tg[lid][3]);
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

fn blake3_pow(dialect: Dialect) -> String {
    const { assert!(BLOCK_LEN == 64 && POW_INPUT_BYTES as usize <= BLOCK_LEN) };
    let entry = pow_entry(dialect, "blake3_pow", "Blake3Pow");
    let mut text =
        format!("{}{BLAKE3_G_MACROS}{BLAKE3_POW_PARAMS}{entry}{BLAKE3_POW_HEAD}", prelude(dialect));
    for word in 0..16 {
        writeln!(text, "        uint s{word} = p.init[{word}];").expect("a string grows");
    }
    writeln!(text, "        G(s0, s5, s10, s15, m8, m9)").expect("a string grows");
    for schedule in &MSG_SCHEDULE[1..6] {
        for (index, [a, b, c, d]) in BLAKE3_QUARTERS.iter().enumerate() {
            let (x, y) = (blake3_message(schedule[2 * index]), blake3_message(schedule[2 * index + 1]));
            writeln!(text, "        G(s{a}, s{b}, s{c}, s{d}, {x}, {y})").expect("a string grows");
        }
    }
    let last = &MSG_SCHEDULE[6];
    for (index, [a, b, c, d]) in BLAKE3_QUARTERS[..4].iter().enumerate() {
        let (x, y) = (blake3_message(last[2 * index]), blake3_message(last[2 * index + 1]));
        writeln!(text, "        G(s{a}, s{b}, s{c}, s{d}, {x}, {y})").expect("a string grows");
    }
    let (x4, y4) = (blake3_message(last[8]), blake3_message(last[9]));
    let (x5, y5) = (blake3_message(last[10]), blake3_message(last[11]));
    let (x6, y6) = (blake3_message(last[12]), blake3_message(last[13]));
    let (x7, y7) = (blake3_message(last[14]), blake3_message(last[15]));
    writeln!(text, "        G_A(s0, s5, s10, s15, {x4}, {y4})").expect("a string grows");
    writeln!(text, "        G_C(s2, s7, s8, s13, {x6}, {y6})").expect("a string grows");
    writeln!(text, "        if (((s0 ^ s8) & p.mask0) == 0u) {{").expect("a string grows");
    writeln!(text, "            if (p.mask1 == 0u) {{").expect("a string grows");
    writeln!(text, "                atomic_fetch_min_explicit(best, offset, memory_order_relaxed);")
        .expect("a string grows");
    writeln!(text, "                return;").expect("a string grows");
    writeln!(text, "            }}").expect("a string grows");
    writeln!(text, "            G_A(s1, s6, s11, s12, {x5}, {y5})").expect("a string grows");
    writeln!(text, "            G_C(s3, s4, s9, s14, {x7}, {y7})").expect("a string grows");
    writeln!(text, "            if (((s1 ^ s9) & p.mask1) == 0u) {{").expect("a string grows");
    writeln!(text, "                atomic_fetch_min_explicit(best, offset, memory_order_relaxed);")
        .expect("a string grows");
    writeln!(text, "                return;").expect("a string grows");
    writeln!(text, "            }}").expect("a string grows");
    writeln!(text, "        }}").expect("a string grows");
    writeln!(text, "    }}\n}}").expect("a string grows");
    assert_eq!(text.matches("G(s").count(), 1 + 5 * 8 + 4);
    text
}

fn blake3_merkle_single(dialect: Dialect) -> String {
    const { assert!(BLOCK_LEN == 64 && MERKLE_GROUP_THREADS == 256) };
    let mut text = format!("{}{BLAKE3_G_MACROS}", prelude(dialect));
    writeln!(text, "#define MERKLE_TG {MERKLE_GROUP_THREADS}u").expect("a string grows");
    writeln!(text, "constant uint B3_CHUNK_START = {CHUNK_START}u;").expect("a string grows");
    writeln!(text, "constant uint B3_CHUNK_END = {CHUNK_END}u;").expect("a string grows");
    writeln!(text, "constant uint B3_ROOT = {ROOT}u;").expect("a string grows");
    writeln!(text, "constant uint B3_KEYED_HASH = {KEYED_HASH}u;").expect("a string grows");
    writeln!(
        text,
        "static inline void blake3_compress_reg(\
         thread uint *h0, thread uint *h1, thread uint *h2, thread uint *h3, \
         thread uint *h4, thread uint *h5, thread uint *h6, thread uint *h7, \
         uint m0, uint m1, uint m2, uint m3, uint m4, uint m5, uint m6, uint m7, \
         uint m8, uint m9, uint m10, uint m11, uint m12, uint m13, uint m14, uint m15, \
         uint block_len, uint flags) {{"
    )
    .expect("a string grows");
    for i in 0..8 {
        writeln!(text, "    uint s{i} = *h{i};").expect("a string grows");
    }
    for (i, constant) in IV.iter().take(4).enumerate() {
        writeln!(text, "    uint s{} = {constant:#010x}u;", i + 8).expect("a string grows");
    }
    writeln!(text, "    uint s12 = 0u, s13 = 0u, s14 = block_len, s15 = flags;").expect("a string grows");
    for schedule in &MSG_SCHEDULE {
        for (index, [a, b, c, d]) in BLAKE3_QUARTERS.iter().enumerate() {
            let (x, y) = (schedule[2 * index], schedule[2 * index + 1]);
            writeln!(text, "    G(s{a}, s{b}, s{c}, s{d}, m{x}, m{y})").expect("a string grows");
        }
    }
    for i in 0..8 {
        writeln!(text, "    *h{i} = s{i} ^ s{};", i + 8).expect("a string grows");
    }
    writeln!(text, "}}").expect("a string grows");
    text.push_str(BLAKE3_MERKLE_PARAMS);
    text.push_str(&merkle_entry(dialect, "blake3_merkle_single", "Blake3Merkle", "uint"));
    text.push_str(BLAKE3_MERKLE_SINGLE_BODY);
    assert!(text.contains("blake3_merkle_single"));
    text
}

fn blake3_merkle(dialect: Dialect) -> String {
    const { assert!(BLOCK_LEN == 64 && MERKLE_GROUP_THREADS == 256) };
    let mut text = format!("{}{BLAKE3_G_MACROS}", prelude(dialect));
    writeln!(text, "#define MERKLE_TG {MERKLE_GROUP_THREADS}u").expect("a string grows");
    writeln!(text, "constant uint B3_CHUNK_START = {CHUNK_START}u;").expect("a string grows");
    writeln!(text, "constant uint B3_CHUNK_END = {CHUNK_END}u;").expect("a string grows");
    writeln!(text, "constant uint B3_PARENT = {PARENT}u;").expect("a string grows");
    writeln!(text, "constant uint B3_ROOT = {ROOT}u;").expect("a string grows");
    writeln!(text, "constant uint B3_KEYED_HASH = {KEYED_HASH}u;").expect("a string grows");
    writeln!(
        text,
        "static inline void blake3_compress(thread const uint cv[8], thread const uint m[16], \
         uint counter_lo, uint counter_hi, uint block_len, uint flags, thread uint out[8]) {{"
    )
    .expect("a string grows");
    for i in 0..8 {
        writeln!(text, "    uint s{i} = cv[{i}];").expect("a string grows");
    }
    for (i, constant) in IV.iter().take(4).enumerate() {
        writeln!(text, "    uint s{} = {constant:#010x}u;", i + 8).expect("a string grows");
    }
    writeln!(text, "    uint s12 = counter_lo, s13 = counter_hi, s14 = block_len, s15 = flags;")
        .expect("a string grows");
    for schedule in &MSG_SCHEDULE {
        for (index, [a, b, c, d]) in BLAKE3_QUARTERS.iter().enumerate() {
            let (x, y) = (schedule[2 * index], schedule[2 * index + 1]);
            writeln!(text, "    G(s{a}, s{b}, s{c}, s{d}, m[{x}], m[{y}])").expect("a string grows");
        }
    }
    for i in 0..8 {
        writeln!(text, "    out[{i}] = s{i} ^ s{};", i + 8).expect("a string grows");
    }
    writeln!(text, "}}").expect("a string grows");
    text.push_str(BLAKE3_MERKLE_PARAMS);
    text.push_str(BLAKE3_MERKLE_HELPERS);
    text.push_str(&merkle_entry(dialect, "blake3_merkle", "Blake3Merkle", "uint"));
    text.push_str(BLAKE3_MERKLE_BODY);
    assert!(text.contains("blake3_merkle"));
    text
}

fn keccak_pi_cycle() -> [(usize, u32); LANES - 1] {
    let mut cycle = [(0usize, 0u32); LANES - 1];
    let mut visited = [false; LANES];
    let mut source = 1usize;
    for slot in &mut cycle {
        assert!(!visited[source]);
        visited[source] = true;
        let (x, y) = (source % 5, source / 5);
        let target = y + 5 * ((2 * x + 3 * y) % 5);
        *slot = (target, KECCAK_RHO[source]);
        source = target;
    }
    assert!(source == 1 && visited[1..].iter().all(|&seen| seen));
    cycle
}

fn keccak_rot_expr(var: &str, rot: u32) -> String {
    assert!(rot < 64);
    if rot == 0 {
        return var.to_string();
    }
    let k = rot >> 1;
    if rot & 1 == 0 {
        format!("uint2(rotate({var}.x, {k}u), rotate({var}.y, {k}u))")
    } else {
        let kp = (k + 1) & 31;
        let x_part = if kp == 0 { format!("{var}.y") } else { format!("rotate({var}.y, {kp}u)") };
        let y_part = if k == 0 { format!("{var}.x") } else { format!("rotate({var}.x, {k}u)") };
        format!("uint2({x_part}, {y_part})")
    }
}

fn keccak_rc_table(text: &mut String) {
    writeln!(text, "\nconstant uint2 RC[{ROUNDS}] = {{").expect("a string grows");
    for constant in ROUND_CONSTANTS {
        let [even, odd] = interleave_u64(constant);
        writeln!(text, "    uint2({even:#010x}u, {odd:#010x}u),").expect("a string grows");
    }
    text.push_str("};\n");
    assert!(text.ends_with("};\n"));
}

fn keccak_round_inplace(text: &mut String, cycle: &[(usize, u32); LANES - 1], prefix: &str) {
    let indent = "            ";
    for x in 0..5 {
        let col = [x, x + 5, x + 10, x + 15, x + 20].map(|lane| format!("{prefix}a{lane}")).join(" ^ ");
        writeln!(text, "{indent}uint2 c{x} = {col};").expect("a string grows");
    }
    for x in 0..5 {
        let prev = (x + 4) % 5;
        let next = (x + 1) % 5;
        writeln!(text, "{indent}uint2 d{x} = c{prev} ^ uint2(rotate(c{next}.y, 1u), c{next}.x);")
            .expect("a string grows");
    }
    for lane in 0..LANES {
        writeln!(text, "{indent}{prefix}a{lane} ^= d{};", lane % 5).expect("a string grows");
    }
    writeln!(text, "{indent}uint2 cur = {prefix}a1, nxt, b0, b1, b2, b3, b4;").expect("a string grows");
    for (step, &(target, rot)) in cycle.iter().enumerate() {
        let rotated = keccak_rot_expr("cur", rot);
        if step + 1 < cycle.len() {
            writeln!(text, "{indent}nxt = {prefix}a{target}; {prefix}a{target} = {rotated}; cur = nxt;")
                .expect("a string grows");
        } else {
            writeln!(text, "{indent}{prefix}a{target} = {rotated};").expect("a string grows");
        }
    }
    for y in 0..5 {
        let r = 5 * y;
        writeln!(
            text,
            "{indent}b0 = {prefix}a{r}; b1 = {prefix}a{}; b2 = {prefix}a{}; b3 = {prefix}a{}; b4 = {prefix}a{};",
            r + 1,
            r + 2,
            r + 3,
            r + 4
        )
        .expect("a string grows");
        for x in 0..5 {
            writeln!(text, "{indent}{prefix}a{} = b{x} ^ (~b{} & b{});", r + x, (x + 1) % 5, (x + 2) % 5)
                .expect("a string grows");
        }
    }
    writeln!(text, "{indent}{prefix}a0 ^= RC[r];").expect("a string grows");
    assert!(text.ends_with("RC[r];\n"));
}

fn keccak_final_lane0(text: &mut String) {
    let indent = "        ";
    for x in 0..5 {
        let col = [x, x + 5, x + 10, x + 15, x + 20].map(|lane| format!("a{lane}")).join(" ^ ");
        writeln!(text, "{indent}uint2 c{x} = {col};").expect("a string grows");
    }
    for x in 0..3 {
        let prev = (x + 4) % 5;
        let next = (x + 1) % 5;
        writeln!(text, "{indent}uint2 d{x} = c{prev} ^ uint2(rotate(c{next}.y, 1u), c{next}.x);")
            .expect("a string grows");
    }
    writeln!(text, "{indent}uint2 f0 = a0 ^ d0;").expect("a string grows");
    writeln!(text, "{indent}uint2 t1 = a6 ^ d1; uint2 f1 = {};", keccak_rot_expr("t1", KECCAK_RHO[6]))
        .expect("a string grows");
    writeln!(text, "{indent}uint2 t2 = a12 ^ d2; uint2 f2 = {};", keccak_rot_expr("t2", KECCAK_RHO[12]))
        .expect("a string grows");
    writeln!(text, "{indent}a0 = f0 ^ (~f1 & f2) ^ RC[23];").expect("a string grows");
    assert!(text.ends_with("RC[23];\n"));
}

fn keccak_pow(dialect: Dialect) -> String {
    const { assert!(LANES == 25 && ROUNDS == 24) };
    let cycle = keccak_pi_cycle();
    let mut text = prelude(dialect).to_string();
    keccak_rc_table(&mut text);
    text.push_str(INTERLEAVE_HELPERS);
    text.push_str(KECCAK_POW_PARAMS);
    text.push_str(&pow_entry(dialect, "keccak_pow", "KeccakPow"));
    text.push_str(KECCAK_POW_HEAD);
    for lane in 0..LANES {
        let value = match lane {
            0..4 => format!("p.key[{lane}]"),
            4..8 => format!("p.seed[{}]", lane - 4),
            8 => "interleave64(p.start + (ulong)offset)".to_string(),
            9 => "uint2(1u, 0u)".to_string(),
            16 => "uint2(0u, 0x80000000u)".to_string(),
            _ => "uint2(0u, 0u)".to_string(),
        };
        writeln!(text, "        uint2 a{lane} = {value};").expect("a string grows");
    }
    writeln!(text, "        for (uint r = 0u; r < {}u; r++) {{", ROUNDS - 1).expect("a string grows");
    keccak_round_inplace(&mut text, &cycle, "");
    writeln!(text, "        }}").expect("a string grows");
    keccak_final_lane0(&mut text);
    writeln!(text, "        if ((((a0.x & p.mask.x) | (a0.y & p.mask.y)) == 0u)) {{")
        .expect("a string grows");
    writeln!(text, "            atomic_fetch_min_explicit(best, offset, memory_order_relaxed);")
        .expect("a string grows");
    writeln!(text, "            return;").expect("a string grows");
    writeln!(text, "        }}").expect("a string grows");
    writeln!(text, "    }}\n}}").expect("a string grows");
    assert!(text.contains("RC[23]"));
    text
}

fn keccak_merkle(dialect: Dialect) -> String {
    const { assert!(LANES == 25 && ROUNDS == 24 && MERKLE_GROUP_THREADS == 256) };
    let cycle = keccak_pi_cycle();
    let mut text = prelude(dialect).to_string();
    writeln!(text, "#define MERKLE_TG {MERKLE_GROUP_THREADS}u").expect("a string grows");
    keccak_rc_table(&mut text);
    text.push_str(INTERLEAVE_HELPERS);
    text.push_str(DEINTERLEAVE_HELPERS);
    writeln!(text, "typedef struct {{").expect("a string grows");
    for lane in 0..LANES {
        writeln!(text, "    uint2 a{lane};").expect("a string grows");
    }
    writeln!(text, "}} KeccakState;").expect("a string grows");
    writeln!(text, "static inline void keccak_zero(thread KeccakState *s) {{").expect("a string grows");
    for lane in 0..LANES {
        writeln!(text, "    s->a{lane} = uint2(0u, 0u);").expect("a string grows");
    }
    writeln!(text, "}}").expect("a string grows");
    writeln!(text, "static inline void keccak_xor_lane(thread KeccakState *s, uint lane, uint2 v) {{")
        .expect("a string grows");
    writeln!(text, "    switch (lane) {{").expect("a string grows");
    for lane in 0..17 {
        writeln!(text, "        case {lane}u: s->a{lane} ^= v; break;").expect("a string grows");
    }
    writeln!(text, "        default: break;\n    }}\n}}").expect("a string grows");
    writeln!(text, "static inline void keccak_f1600(thread KeccakState *s) {{").expect("a string grows");
    writeln!(text, "    for (uint r = 0u; r < {ROUNDS}u; r++) {{").expect("a string grows");
    keccak_round_inplace(&mut text, &cycle, "s->");
    writeln!(text, "    }}\n}}").expect("a string grows");
    text.push_str(KECCAK_MERKLE_PARAMS);
    text.push_str(KECCAK_MERKLE_HELPERS);
    text.push_str(&merkle_entry(dialect, "keccak_merkle", "KeccakMerkle", "ulong"));
    text.push_str(KECCAK_MERKLE_BODY);
    assert!(text.contains("keccak_merkle"));
    text
}

pub fn function(kernel: Kernel) -> &'static str {
    match kernel {
        Kernel::PowBlake3 => "blake3_pow",
        Kernel::PowKeccak256 => "keccak_pow",
        Kernel::MerkleBlake3Single => "blake3_merkle_single",
        Kernel::MerkleBlake3 => "blake3_merkle",
        Kernel::MerkleKeccak256 => "keccak_merkle",
    }
}

pub fn source(kernel: Kernel, dialect: Dialect) -> String {
    let text = match kernel {
        Kernel::PowBlake3 => blake3_pow(dialect),
        Kernel::PowKeccak256 => keccak_pow(dialect),
        Kernel::MerkleBlake3Single => blake3_merkle_single(dialect),
        Kernel::MerkleBlake3 => blake3_merkle(dialect),
        Kernel::MerkleKeccak256 => keccak_merkle(dialect),
    };
    assert!(text.starts_with(prelude(dialect)));
    assert!(text.contains(function(kernel)));
    text
}
