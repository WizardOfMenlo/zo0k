use super::plan::{POINT_TABLE_LEN, POINT_TABLES, RADIX_CLMAD_MAX, TWIDDLES};
use super::ptx::{Body, Reg};
use super::{Tier, mains, power};

const HOLES: [u32; 4] = [0x1111_1111, 0x2222_2222, 0x4444_4444, 0x8888_8888];
const FOLD: u64 = 0x87;
const POINT_ENTRY_BYTES: usize = 16;
const CLMUL32_REGISTERS: usize = 35;
const REDUCE_CLMAD_REGISTERS: usize = 5;
const REDUCE_SOFT_REGISTERS: usize = 32;

type Masked = [Reg; 4];

struct Half {
    low: Masked,
    high: Masked,
    mid: Masked,
}

enum Limb {
    Whole(Reg),
    Split(Box<Half>),
}

pub(super) struct Wide {
    low: Limb,
    high: Limb,
    mid: Limb,
}

pub(super) struct Arith {
    tier: Tier,
    zero: Reg,
    fold: Reg,
}

impl Arith {
    pub(super) fn new(b: &mut Body, tier: Tier) -> Self {
        let (zero, fold) = match tier {
            Tier::Clmad => (b.imm64(0), b.imm64(FOLD)),
            Tier::Soft => (Reg::new(), Reg::new()),
        };
        assert!((tier == Tier::Soft) == zero.is_empty() && zero.is_empty() == fold.is_empty());
        Self { tier, zero, fold }
    }

    fn masked(b: &mut Body, x: &str) -> Masked {
        HOLES.map(|mask| b.op32("and.b32", x, &format!("{mask:#x}")))
    }

    fn clmul32(b: &mut Body, x: &Masked, y: &Masked) -> Reg {
        let wide_before = b.registers().0;
        assert!(x.iter().chain(y).all(|part| part.starts_with("%d")));
        let mut sum = Reg::new();
        for (k, hole) in HOLES.iter().enumerate() {
            let mut bits = Reg::new();
            for (i, part) in x.iter().enumerate() {
                let product = b.op64("mul.wide.u32", part, &y[(k + 4 - i) % 4]);
                bits = if i == 0 { product } else { b.xor(&bits, &product) };
            }
            let mask = u64::from(*hole) * 0x1_0000_0001;
            let kept = b.op64("and.b64", &bits, &format!("{mask:#x}"));
            sum = if k == 0 { kept } else { b.op64("or.b64", &sum, &kept) };
        }
        assert!(sum.starts_with("%q") && b.registers().0 == wide_before + CLMUL32_REGISTERS);
        sum
    }

    fn half(b: &mut Body, x: &str) -> Half {
        let low = b.narrow(x);
        let shifted = b.shr(x, 32);
        let high = b.narrow(&shifted);
        let mid = b.op32("xor.b32", &low, &high);
        Half { low: Self::masked(b, &low), high: Self::masked(b, &high), mid: Self::masked(b, &mid) }
    }

    fn limb(&self, b: &mut Body, x: &str) -> Limb {
        match self.tier {
            Tier::Clmad => Limb::Whole(x.to_string()),
            Tier::Soft => Limb::Split(Box::new(Self::half(b, x))),
        }
    }

    pub(super) fn wide(&self, b: &mut Body, low: &str, high: &str) -> Wide {
        let mid = b.xor(low, high);
        Wide { low: self.limb(b, low), high: self.limb(b, high), mid: self.limb(b, &mid) }
    }

    fn clmad(b: &mut Body, part: &str, x: &str, y: &str, addend: &str) -> Reg {
        assert!(part == "lo" || part == "hi");
        let r = b.q();
        b.line(format_args!("clmad.{part}.u64 {r}, {x}, {y}, {addend}"));
        r
    }

    fn clmul64(&self, b: &mut Body, x: &Limb, y: &Limb) -> (Reg, Reg) {
        assert!(matches!(x, Limb::Whole(_)) == (self.tier == Tier::Clmad));
        let (low, high) = match (x, y) {
            (Limb::Whole(x), Limb::Whole(y)) => {
                (Self::clmad(b, "lo", x, y, &self.zero), Self::clmad(b, "hi", x, y, &self.zero))
            }
            (Limb::Split(x), Limb::Split(y)) => {
                let low = Self::clmul32(b, &x.low, &y.low);
                let high = Self::clmul32(b, &x.high, &y.high);
                let mid = Self::clmul32(b, &x.mid, &y.mid);
                let cross = b.xor(&mid, &low);
                let cross = b.xor(&cross, &high);
                let up = b.shl(&cross, 32);
                let down = b.shr(&cross, 32);
                (b.xor(&low, &up), b.xor(&high, &down))
            }
            _ => unreachable!("the limbs of one tier have one form"),
        };
        assert!(low.starts_with("%q") && high.starts_with("%q") && low != high);
        (low, high)
    }

    pub(super) fn fold_word(b: &mut Body, x: &str) -> Reg {
        let (one, two, seven) = (b.shl(x, 1), b.shl(x, 2), b.shl(x, 7));
        let sum = b.xor(x, &one);
        let sum = b.xor(&sum, &two);
        b.xor(&sum, &seven)
    }

    pub(super) fn carry_word(b: &mut Body, x: &str) -> Reg {
        let (one, two, seven) = (b.shr(x, 63), b.shr(x, 62), b.shr(x, 57));
        let sum = b.xor(&one, &two);
        b.xor(&sum, &seven)
    }

    fn reduce_clmad(&self, b: &mut Body, r: [Reg; 4]) -> (Reg, Reg) {
        assert!(self.tier == Tier::Clmad && !self.fold.is_empty() && !self.zero.is_empty());
        let low = Self::clmad(b, "lo", &r[2], &self.fold, &r[0]);
        let carry = Self::clmad(b, "hi", &r[2], &self.fold, &r[1]);
        let high = Self::clmad(b, "lo", &r[3], &self.fold, &carry);
        let top = Self::clmad(b, "hi", &r[3], &self.fold, &self.zero);
        let low = Self::clmad(b, "lo", &top, &self.fold, &low);
        assert!(low != high);
        (low, high)
    }

    pub(super) fn reduce(&self, b: &mut Body, r: [Reg; 4]) -> (Reg, Reg) {
        let wide_before = b.registers().0;
        assert!(r.iter().all(|word| word.starts_with("%q")));
        if self.tier == Tier::Clmad {
            let reduced = self.reduce_clmad(b, r);
            assert!(b.registers().0 == wide_before + REDUCE_CLMAD_REGISTERS);
            return reduced;
        }
        let low = Self::fold_word(b, &r[2]);
        let carry = Self::carry_word(b, &r[2]);
        let high = Self::fold_word(b, &r[3]);
        let high = b.xor(&high, &carry);
        let top = Self::carry_word(b, &r[3]);
        let top = Self::fold_word(b, &top);
        let low = b.xor(&low, &top);
        let reduced = (b.xor(&r[0], &low), b.xor(&r[1], &high));
        assert!(b.registers().0 == wide_before + REDUCE_SOFT_REGISTERS);
        reduced
    }

    pub(super) fn product(&self, b: &mut Body, v: &Wide, w: &Wide) -> [Reg; 4] {
        assert!(matches!(v.low, Limb::Whole(_)) == (self.tier == Tier::Clmad));
        assert!(matches!(w.low, Limb::Whole(_)) == (self.tier == Tier::Clmad));
        let (low0, low1) = self.clmul64(b, &v.low, &w.low);
        let (high0, high1) = self.clmul64(b, &v.high, &w.high);
        let (mid0, mid1) = self.clmul64(b, &v.mid, &w.mid);
        let cross0 = b.xor(&mid0, &low0);
        let cross0 = b.xor(&cross0, &high0);
        let cross1 = b.xor(&mid1, &low1);
        let cross1 = b.xor(&cross1, &high1);
        let r1 = b.xor(&low1, &cross0);
        let r2 = b.xor(&high0, &cross1);
        [low0, r1, r2, high1]
    }

    pub(super) fn mul(&self, b: &mut Body, v: &Wide, w: &Wide) -> (Reg, Reg) {
        let product = self.product(b, v, w);
        assert!(product.iter().all(|word| word.starts_with("%q")));
        self.reduce(b, product)
    }

    pub(super) fn mul_base(&self, b: &mut Body, element: &[Reg], w: &Wide) -> Vec<Reg> {
        assert!(element.len() == 2 || element.len() == 4);
        let mut product = Vec::with_capacity(element.len());
        for limbs in element.as_chunks::<2>().0 {
            let v = self.wide(b, &limbs[0], &limbs[1]);
            let (low, high) = self.mul(b, &v, w);
            product.extend([low, high]);
        }
        assert_eq!(product.len(), element.len());
        product
    }
}

fn point(b: &mut Body, tables: &str, index: &str) -> (Reg, Reg) {
    assert!(tables.starts_with("%q") && index.starts_with("%d"));
    let mut sum = (Reg::new(), Reg::new());
    for table in 0..POINT_TABLES {
        let shifted =
            if table == 0 { index.to_string() } else { b.op32("shr.u32", index, &(8 * table).to_string()) };
        let byte = b.op32("and.b32", &shifted, "255");
        let offset = b.op64("mul.wide.u32", &byte, &POINT_ENTRY_BYTES.to_string());
        let entry = b.add(tables, &offset);
        let base = table * POINT_TABLE_LEN * POINT_ENTRY_BYTES;
        let (low, high) = (b.load(&entry, base), b.load(&entry, base + 8));
        sum = if table == 0 { (low, high) } else { (b.xor(&sum.0, &low), b.xor(&sum.1, &high)) };
    }
    assert!(!sum.0.is_empty() && !sum.1.is_empty());
    sum
}

fn xor_words(b: &mut Body, x: &[Reg], y: &[Reg]) -> Vec<Reg> {
    assert_eq!(x.len(), y.len());
    x.iter().zip(y).map(|(x, y)| b.xor(x, y)).collect()
}

struct Pass {
    addresses: Vec<Reg>,
    block: Reg,
    tables: Reg,
}

fn fft_addresses(b: &mut Body, words: usize, radix: u32) -> Pass {
    assert!((1..=RADIX_CLMAD_MAX).contains(&radix) && (words == 2 || words == 4));
    let buf = b.pointer("buf");
    let tables = b.pointer("tables");
    let stride = b.param64("stride");
    let len = b.param64("len");
    let low = b.param32("low");
    let (index, row) = b.thread();
    let block = b.op64("shr.u64", &index, &low);
    let one = b.imm64(1);
    let span = b.op64("shl.b64", &one, &low);
    let mask = b.op64("sub.u64", &span, "1");
    let offset = b.op64("and.b64", &index, &mask);
    let top = b.op32("add.u32", &low, &radix.to_string());
    let start = b.op64("shl.b64", &block, &top);
    b.exit_if("ge.u64", &start, &len);
    let position = b.add(&start, &offset);
    let row_base = b.op64("mul.lo.u64", &row, &stride);
    let first = b.add(&row_base, &position);
    let unit = b.imm64(8 * words as u64);
    let step = b.op64("shl.b64", &unit, &low);
    let mut addresses = vec![b.element(&buf, &first, words)];
    for k in 1..1usize << radix {
        let next = b.add(&addresses[k - 1], &step);
        addresses.push(next);
    }
    assert_eq!(addresses.len(), 1 << radix);
    Pass { addresses, block: b.narrow(&block), tables }
}

fn fft_pass(tier: Tier, words: usize, radix: u32, small: &[u128; TWIDDLES]) -> String {
    assert!(radix <= tier.radix_max() && 1usize << (radix - 1) <= TWIDDLES);
    let mut b = Body::new();
    let arith = Arith::new(&mut b, tier);
    let pass = fft_addresses(&mut b, words, radix);
    let mut e: Vec<Vec<Reg>> = pass.addresses.iter().map(|address| b.load_words(address, words)).collect();
    for layer in 0..radix {
        let index = b.op32("shl.b32", &pass.block, &(layer + 1).to_string());
        let (low, high) = point(&mut b, &pass.tables, &index);
        let pairs = (1usize << radix) >> (layer + 1);
        for (group, constant) in small.iter().enumerate().take(1usize << layer) {
            let (c_low, c_high) = (*constant as u64, (*constant >> 64) as u64);
            let w = if group == 0 {
                arith.wide(&mut b, &low, &high)
            } else {
                let w_low = b.op64("xor.b64", &low, &format!("{c_low:#x}"));
                let w_high = b.op64("xor.b64", &high, &format!("{c_high:#x}"));
                arith.wide(&mut b, &w_low, &w_high)
            };
            for pair in 0..pairs {
                let u = group * 2 * pairs + pair;
                let v = u + pairs;
                let product = arith.mul_base(&mut b, &e[v], &w);
                e[u] = xor_words(&mut b, &e[u], &product);
                e[v] = xor_words(&mut b, &e[v], &e[u]);
            }
        }
    }
    assert!(e.len() == 1 << radix && e.iter().all(|element| element.len() == words));
    for (address, element) in pass.addresses.iter().zip(&e) {
        b.store_words(address, element);
    }
    let params = [("u64", "buf"), ("u64", "tables"), ("u64", "stride"), ("u64", "len"), ("u32", "low")];
    b.finish(&format!("fft_r{radix}"), &params)
}

fn expand(tier: Tier, words: usize) -> String {
    assert!(words == 2 || words == 4);
    let mut b = Body::new();
    let arith = Arith::new(&mut b, tier);
    let (buf, quo, tables) = (b.pointer("buf"), b.pointer("quo"), b.pointer("tables"));
    let (stride, quo_stride) = (b.param64("stride"), b.param64("quo_stride"));
    let (quotient, halves, half_log) = (b.param64("quotient"), b.param64("halves"), b.param32("half_log"));
    let (index, row) = b.thread();
    let before = b.op64("shr.u64", &index, &half_log);
    let coset = b.op64("add.u64", &before, "1");
    b.exit_if("ge.u64", &coset, &halves);
    let one = b.imm64(1);
    let half = b.op64("shl.b64", &one, &half_log);
    let mask = b.op64("sub.u64", &half, "1");
    let j = b.op64("and.b64", &index, &mask);
    let row_base = b.op64("mul.lo.u64", &row, &stride);
    let source = b.add(&row_base, &j);
    let shift = b.op64("shl.b64", &coset, &half_log);
    let target = b.add(&source, &shift);
    let (source, target) = (b.element(&buf, &source, words), b.element(&buf, &target, words));
    let low = b.load_words(&source, words);
    b.branch_if("ge.u64", &j, &quotient, "plain");
    let quo_base = b.op64("mul.lo.u64", &row, &quo_stride);
    let quo_index = b.add(&quo_base, &j);
    let quo_address = b.element(&quo, &quo_index, words);
    let high = b.load_words(&quo_address, words);
    let coset = b.narrow(&coset);
    let (w_low, w_high) = point(&mut b, &tables, &coset);
    let w = arith.wide(&mut b, &w_low, &w_high);
    let product = arith.mul_base(&mut b, &high, &w);
    let sum = xor_words(&mut b, &low, &product);
    assert!(sum.len() == words && high.len() == words);
    b.store_words(&target, &sum);
    b.jump("done");
    b.label("plain");
    b.store_words(&target, &low);
    let wide =
        ["buf", "quo", "tables", "stride", "quo_stride", "quotient", "halves"].map(|name| ("u64", name));
    let params: Vec<(&str, &str)> = wide.into_iter().chain([("u32", "half_log")]).collect();
    b.finish("expand", &params)
}

pub(super) fn module(tier: Tier, words: usize, small: &[u128; TWIDDLES]) -> String {
    assert!(words == 2 || words == 4);
    let mut text = tier.header().to_string();
    text.push_str(&expand(tier, words));
    for radix in 1..=tier.radix_max() {
        text.push_str(&fft_pass(tier, words, radix, small));
    }
    text.push_str(&power::kernel(tier, words, false));
    if words == 4 {
        text.push_str(&power::kernel(tier, words, true));
    }
    text.push_str(&mains::dots(tier, words));
    text.push_str(&mains::fold(tier, words));
    assert!(text.starts_with(".version") && text.ends_with("}\n\n"));
    text
}
