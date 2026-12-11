use super::ptx::{Body, Reg};
use crate::arch::blake3::portable::{
    BLOCK_LEN, CHUNK_END, CHUNK_LEN, CHUNK_START, IV, KEYED_HASH, MSG_SCHEDULE, ROOT,
};
use crate::hash::Domain;

const QUARTERS: [[usize; 4]; 8] = [
    [0, 4, 8, 12],
    [1, 5, 9, 13],
    [2, 6, 10, 14],
    [3, 7, 11, 15],
    [0, 5, 10, 15],
    [1, 6, 11, 12],
    [2, 7, 8, 13],
    [3, 4, 9, 14],
];
const ROTATIONS_LEFT: [u32; 4] = [16, 20, 24, 25];
const BLOCK_WORDS: usize = BLOCK_LEN / 4;
const CHUNK_WORDS: usize = CHUNK_LEN / 4;
const DIGEST_WORDS: usize = 8;
const POSITION_WORDS: u32 = 2;
const NODE_FLAGS: u32 = KEYED_HASH | CHUNK_START | CHUNK_END | ROOT;

struct State {
    s: [Reg; 16],
    m: [Reg; BLOCK_WORDS],
    cv: [Reg; DIGEST_WORDS],
}

impl State {
    fn new(b: &mut Body, key: [u32; DIGEST_WORDS]) -> Self {
        let narrow_before = b.registers().1;
        let state = Self {
            s: std::array::from_fn(|_| b.d()),
            m: std::array::from_fn(|_| b.d()),
            cv: std::array::from_fn(|_| b.d()),
        };
        for (cv, word) in state.cv.iter().zip(key) {
            b.line(format_args!("mov.u32 {cv}, {word:#010x}"));
        }
        assert!(state.s[0] != state.m[0] && state.m[0] != state.cv[0]);
        assert_eq!(b.registers().1, narrow_before + 16 + BLOCK_WORDS + DIGEST_WORDS);
        state
    }

    fn quarter(&self, b: &mut Body, [a, bb, c, d]: [usize; 4], x: usize, y: usize) {
        assert!(a < 16 && bb < 16 && c < 16 && d < 16 && x < BLOCK_WORDS && y < BLOCK_WORDS);
        assert!(a != bb && a != c && a != d && bb != c && bb != d && c != d);
        let (a, bb, c, d) = (&self.s[a], &self.s[bb], &self.s[c], &self.s[d]);
        for (half, message) in [x, y].into_iter().enumerate() {
            let m = &self.m[message];
            b.line(format_args!("add.u32 {a}, {a}, {bb}"));
            b.line(format_args!("add.u32 {a}, {a}, {m}"));
            b.line(format_args!("xor.b32 {d}, {d}, {a}"));
            b.line(format_args!("shf.l.wrap.b32 {d}, {d}, {d}, {}", ROTATIONS_LEFT[2 * half]));
            b.line(format_args!("add.u32 {c}, {c}, {d}"));
            b.line(format_args!("xor.b32 {bb}, {bb}, {c}"));
            b.line(format_args!("shf.l.wrap.b32 {bb}, {bb}, {bb}, {}", ROTATIONS_LEFT[2 * half + 1]));
        }
    }

    fn compress(&self, b: &mut Body, counter: &str, block_len: &str, flags: &str) {
        assert!(!counter.is_empty() && !block_len.is_empty() && !flags.is_empty());
        let registers_before = b.registers();
        for (s, cv) in self.s.iter().zip(&self.cv) {
            b.line(format_args!("mov.u32 {s}, {cv}"));
        }
        for (s, word) in self.s[8..12].iter().zip(IV) {
            b.line(format_args!("mov.u32 {s}, {word:#010x}"));
        }
        let tail = [counter, "0", block_len, flags];
        for (s, value) in self.s[12..].iter().zip(tail) {
            b.line(format_args!("mov.u32 {s}, {value}"));
        }
        for schedule in &MSG_SCHEDULE {
            for (index, quarter) in QUARTERS.iter().enumerate() {
                self.quarter(b, *quarter, schedule[2 * index], schedule[2 * index + 1]);
            }
        }
        for (index, cv) in self.cv.iter().enumerate() {
            b.line(format_args!("xor.b32 {cv}, {}, {}", self.s[index], self.s[index + 8]));
        }
        assert_eq!(b.registers(), registers_before);
    }

    fn store(&self, b: &mut Body, address: &str) {
        assert!(!address.is_empty());
        for (index, cv) in self.cv.iter().enumerate() {
            b.store32(address, 4 * index, cv);
        }
    }
}

struct Leaf {
    code: Reg,
    stride: Reg,
    position: Reg,
    rows: Reg,
    elem_shift: Reg,
    elem_mask: Reg,
    byte_shift: Reg,
}

fn leaf_block(b: &mut Body, state: &State, leaf: &Leaf, base: &str) {
    assert!(!base.is_empty());
    let before = b.op32("sub.u32", base, &POSITION_WORDS.to_string());
    for (word, m) in state.m.iter().enumerate() {
        let index = b.op32("add.u32", &before, &word.to_string());
        let row = b.op32("shr.u32", &index, &leaf.elem_shift);
        let inside = b.p();
        b.line(format_args!("setp.lt.u32 {inside}, {row}, {}", leaf.rows));
        let part = b.op32("and.b32", &index, &leaf.elem_mask);
        b.line(format_args!("selp.u32 {row}, {row}, 0, {inside}"));
        b.line(format_args!("selp.u32 {part}, {part}, 0, {inside}"));
        let row = b.widen(&row);
        let element = b.op64("mul.lo.u64", &row, &leaf.stride);
        let element = b.add(&element, &leaf.position);
        let offset = b.op64("shl.b64", &element, &leaf.byte_shift);
        let part = b.op64("mul.wide.u32", &part, "4");
        let offset = b.add(&offset, &part);
        let address = b.add(&leaf.code, &offset);
        b.load32(m, &address, 0);
        b.line(format_args!("selp.u32 {m}, {m}, 0, {inside}"));
    }
    let first = b.p();
    b.line(format_args!("setp.eq.u32 {first}, {base}, 0"));
    let low = b.narrow(&leaf.position);
    let high = b.shr(&leaf.position, 32);
    let high = b.narrow(&high);
    b.line(format_args!("selp.u32 {}, {low}, {}, {first}", state.m[0], state.m[0]));
    b.line(format_args!("selp.u32 {}, {high}, {}, {first}", state.m[1], state.m[1]));
    assert!(state.m.len() == BLOCK_WORDS && POSITION_WORDS == 2);
}

fn leaf_flags(b: &mut Body, block: &str, last: &str, chunks: &str) -> Reg {
    assert!(!block.is_empty() && !last.is_empty() && !chunks.is_empty());
    let preds_before = b.registers().2;
    let (starts, ends, single, roots) = (b.p(), b.p(), b.p(), b.p());
    let flags = b.d();
    b.line(format_args!("setp.eq.u32 {starts}, {block}, 0"));
    b.line(format_args!("selp.u32 {flags}, {}, {KEYED_HASH}, {starts}", KEYED_HASH | CHUNK_START));
    b.line(format_args!("setp.eq.u32 {ends}, {block}, {last}"));
    let ended = b.op32("or.b32", &flags, &CHUNK_END.to_string());
    b.line(format_args!("selp.u32 {flags}, {ended}, {flags}, {ends}"));
    b.line(format_args!("setp.eq.u32 {single}, {chunks}, 1"));
    b.line(format_args!("and.pred {roots}, {ends}, {single}"));
    let rooted = b.op32("or.b32", &flags, &ROOT.to_string());
    b.line(format_args!("selp.u32 {flags}, {rooted}, {flags}, {roots}"));
    assert!(flags.starts_with("%d") && b.registers().2 == preds_before + 4);
    flags
}

fn leaf_chunks() -> String {
    const { assert!(BLOCK_WORDS == 16 && CHUNK_WORDS == 256 && BLOCK_LEN == 64) };
    let mut b = Body::new();
    let (code, out) = (b.pointer("code"), b.pointer("out"));
    let (stride, len) = (b.param64("stride"), b.param64("len"));
    let (rows, elem_shift, chunks) = (b.param32("rows"), b.param32("elem_shift"), b.param32("chunks"));
    let (position, chunk) = b.thread();
    b.exit_if("ge.u64", &position, &len);
    let chunk_index = b.narrow(&chunk);
    let total = b.op32("shl.b32", &rows, &elem_shift);
    let total = b.op32("add.u32", &total, &POSITION_WORDS.to_string());
    let first = b.op32("shl.b32", &chunk_index, &CHUNK_WORDS.trailing_zeros().to_string());
    let rest = b.op32("sub.u32", &total, &first);
    let words = b.op32("min.u32", &rest, &CHUNK_WORDS.to_string());
    let blocks = b.op32("add.u32", &words, &(BLOCK_WORDS - 1).to_string());
    let blocks = b.op32("shr.u32", &blocks, &BLOCK_WORDS.trailing_zeros().to_string());
    let last = b.op32("sub.u32", &blocks, "1");
    let bytes = b.op32("shl.b32", &words, "2");
    let one = b.imm32(1);
    let elem_mask = b.op32("shl.b32", &one, &elem_shift);
    let elem_mask = b.op32("sub.u32", &elem_mask, "1");
    let byte_shift = b.op32("add.u32", &elem_shift, "2");
    let state = State::new(&mut b, Domain::MerkleLeaf.key_words());
    let leaf = Leaf { code, stride, position: position.clone(), rows, elem_shift, elem_mask, byte_shift };
    let block = b.imm32(0);
    b.label("block");
    let offset = b.op32("shl.b32", &block, &BLOCK_WORDS.trailing_zeros().to_string());
    let base = b.op32("add.u32", &first, &offset);
    leaf_block(&mut b, &state, &leaf, &base);
    let done = b.op32("shl.b32", &block, &BLOCK_LEN.trailing_zeros().to_string());
    let left = b.op32("sub.u32", &bytes, &done);
    let block_len = b.op32("min.u32", &left, &BLOCK_LEN.to_string());
    let flags = leaf_flags(&mut b, &block, &last, &chunks);
    assert!(!flags.is_empty() && !block_len.is_empty());
    state.compress(&mut b, &chunk_index, &block_len, &flags);
    b.line(format_args!("add.u32 {block}, {block}, 1"));
    b.branch_if("lt.u32", &block, &blocks, "block");
    let chunks = b.widen(&chunks);
    let slot = b.op64("mul.lo.u64", &position, &chunks);
    let slot = b.add(&slot, &chunk);
    let slot = b.shl(&slot, 5);
    let address = b.add(&out, &slot);
    state.store(&mut b, &address);
    let params = [
        ("u64", "code"),
        ("u64", "out"),
        ("u64", "stride"),
        ("u64", "len"),
        ("u32", "rows"),
        ("u32", "elem_shift"),
        ("u32", "chunks"),
    ];
    b.finish("leaf_chunks", &params)
}

fn leaf_parent() -> String {
    const { assert!(2 * DIGEST_WORDS == BLOCK_WORDS && BLOCK_LEN == 4 * BLOCK_WORDS) };
    let mut b = Body::new();
    let (values, out) = (b.pointer("values"), b.pointer("out"));
    let (stride, left, right) = (b.param64("stride"), b.param64("left"), b.param64("right"));
    let (out_stride, count, flags) = (b.param64("out_stride"), b.param64("count"), b.param32("flags"));
    let (index, _) = b.thread();
    b.exit_if("ge.u64", &index, &count);
    let base = b.op64("mul.lo.u64", &index, &stride);
    let base = b.add(&values, &base);
    let (left, right) = (b.add(&base, &left), b.add(&base, &right));
    let state = State::new(&mut b, Domain::MerkleLeaf.key_words());
    for (word, m) in state.m.iter().enumerate() {
        let (address, offset) =
            if word < DIGEST_WORDS { (&left, word) } else { (&right, word - DIGEST_WORDS) };
        b.load32(m, address, 4 * offset);
    }
    state.compress(&mut b, "0", &BLOCK_LEN.to_string(), &flags);
    let target = b.op64("mul.lo.u64", &index, &out_stride);
    let target = b.add(&out, &target);
    state.store(&mut b, &target);
    let wide = ["values", "out", "stride", "left", "right", "out_stride", "count"].map(|name| ("u64", name));
    let params: Vec<(&str, &str)> = wide.into_iter().chain([("u32", "flags")]).collect();
    assert!(params.len() == 8 && state.m.len() == 2 * state.cv.len());
    b.finish("leaf_parent", &params)
}

fn node() -> String {
    const { assert!(2 * DIGEST_WORDS == BLOCK_WORDS && BLOCK_LEN == 64) };
    let mut b = Body::new();
    let (src, dst) = (b.pointer("src"), b.pointer("dst"));
    let (count, pairs) = (b.param64("count"), b.param64("pairs"));
    let (index, _) = b.thread();
    b.exit_if("ge.u64", &index, &count);
    let offset = b.shl(&index, 6);
    let left = b.add(&src, &offset);
    let paired = b.p();
    b.line(format_args!("setp.lt.u64 {paired}, {index}, {pairs}"));
    let right = b.op64("add.u64", &left, &(4 * DIGEST_WORDS).to_string());
    b.line(format_args!("selp.u64 {right}, {right}, {left}, {paired}"));
    let state = State::new(&mut b, Domain::MerkleNode.key_words());
    for (word, m) in state.m.iter().enumerate() {
        if word < DIGEST_WORDS {
            b.load32(m, &left, 4 * word);
        } else {
            b.load32(m, &right, 4 * (word - DIGEST_WORDS));
            b.line(format_args!("selp.u32 {m}, {m}, 0, {paired}"));
        }
    }
    let block_len = b.d();
    b.line(format_args!("selp.u32 {block_len}, {BLOCK_LEN}, {}, {paired}", BLOCK_LEN / 2));
    state.compress(&mut b, "0", &block_len, &NODE_FLAGS.to_string());
    let target = b.shl(&index, 5);
    let target = b.add(&dst, &target);
    state.store(&mut b, &target);
    let text = b.finish("node", &[("u64", "src"), ("u64", "dst"), ("u64", "count"), ("u64", "pairs")]);
    assert!(text.starts_with(".visible .entry node("));
    text
}

pub(super) fn kernels() -> String {
    let mut text = leaf_chunks();
    text.push_str(&leaf_parent());
    text.push_str(&node());
    assert!(text.ends_with("}\n\n") && text.matches(".entry").count() == 3);
    text
}
