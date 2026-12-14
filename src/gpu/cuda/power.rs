use super::Tier;
use super::field::{Arith, Wide};
use super::plan::{POWER_BLOCK_LEN, POWER_BLOCK_LOG, POWER_WINDOW_LEN, POWER_WINDOW_LOG};
use super::ptx::{Body, Reg};

const BASE_WORDS: usize = 2;
const X121_SHIFT: u32 = 7;

struct Thread {
    index: Reg,
    target: Reg,
    count: Reg,
    stride_bytes: Reg,
    windows: Reg,
    entry: Reg,
    row: Reg,
    power: Vec<Reg>,
    sums: Vec<Vec<Reg>>,
}

pub(super) fn factor(b: &mut Body, arith: &Arith, words: &[Reg]) -> Vec<Wide> {
    assert!(words.len() == 2 || words.len() == 4);
    let mut wides = vec![arith.wide(b, &words[0], &words[1])];
    if words.len() == 4 {
        wides.push(arith.wide(b, &words[2], &words[3]));
        let (low, high) = (b.xor(&words[0], &words[2]), b.xor(&words[1], &words[3]));
        wides.push(arith.wide(b, &low, &high));
    }
    assert!(wides.len() == 1 || wides.len() == 3);
    wides
}

pub(super) fn times_x121(b: &mut Body, low: &str, high: &str) -> (Reg, Reg) {
    assert!(low.starts_with("%q") && high.starts_with("%q"));
    let kept = b.shr(low, X121_SHIFT);
    let carried = b.shl(high, 64 - X121_SHIFT);
    let quotient_low = b.op64("or.b64", &kept, &carried);
    let quotient_high = b.shr(high, X121_SHIFT);
    let top = b.shl(low, 64 - X121_SHIFT);
    let folded_low = Arith::fold_word(b, &quotient_low);
    let folded_high = Arith::fold_word(b, &quotient_high);
    let carry = Arith::carry_word(b, &quotient_low);
    let sum = b.xor(&top, &folded_high);
    let folded_high = b.xor(&sum, &carry);
    assert!(folded_low != folded_high);
    (folded_low, folded_high)
}

fn product_wide(b: &mut Body, arith: &Arith, element: &[Reg], factor: &[Wide]) -> Vec<Reg> {
    assert!(element.len() == 4 && factor.len() == 3);
    let low = arith.wide(b, &element[0], &element[1]);
    let high = arith.wide(b, &element[2], &element[3]);
    let (mid_low, mid_high) = (b.xor(&element[0], &element[2]), b.xor(&element[1], &element[3]));
    let mid = arith.wide(b, &mid_low, &mid_high);
    let lows = arith.mul(b, &low, &factor[0]);
    let highs = arith.mul(b, &high, &factor[1]);
    let cross = arith.mul(b, &mid, &factor[2]);
    let shifted = times_x121(b, &highs.0, &highs.1);
    let product = vec![
        b.xor(&lows.0, &shifted.0),
        b.xor(&lows.1, &shifted.1),
        b.xor(&lows.0, &cross.0),
        b.xor(&lows.1, &cross.1),
    ];
    assert_eq!(product.len(), element.len());
    product
}

fn advance(b: &mut Body, arith: &Arith, power: &[Reg], factor: &[Wide]) {
    assert!(factor.len() == 1 || (factor.len() == 3 && power.len() == 4));
    let product = if factor.len() == 1 {
        arith.mul_base(b, power, &factor[0])
    } else {
        product_wide(b, arith, power, factor)
    };
    assert_eq!(product.len(), power.len());
    for (into, from) in power.iter().zip(&product) {
        b.copy(into, from);
    }
}

fn thread(b: &mut Body, words: usize) -> Thread {
    assert!(words == 2 || words == 4);
    let (out, table) = (b.pointer("out"), b.pointer("table"));
    let (count, blocks, stride) = (b.param64("count"), b.param64("blocks"), b.param64("stride"));
    let (windows, fresh) = (b.param32("windows"), b.param32("fresh"));
    let (index, _) = b.thread();
    b.exit_if("ge.u64", &index, &blocks);
    let first = b.shl(&index, POWER_BLOCK_LOG);
    let target = b.element(&out, &first, words);
    let stride_bytes = b.shl(&stride, (8 * words).trailing_zeros());
    let row = b.imm64(0);
    let entry = b.q();
    b.copy(&entry, &table);
    let power: Vec<Reg> = (0..words).map(|_| b.imm64(0)).collect();
    let sums: Vec<Vec<Reg>> =
        (0..POWER_BLOCK_LEN).map(|_| (0..words).map(|_| b.imm64(0)).collect()).collect();
    b.branch_if("ne.u32", &fresh, "0", "rows");
    for (slot, sum) in sums.iter().enumerate() {
        for (word, into) in sum.iter().enumerate() {
            let kept = b.load(&target, 8 * (slot * words + word));
            b.copy(into, &kept);
        }
    }
    assert!(power.len() == words && sums.len() == POWER_BLOCK_LEN && entry != target);
    Thread { index, target, count, stride_bytes, windows, entry, row, power, sums }
}

fn start(b: &mut Body, arith: &Arith, t: &Thread, words: usize, factor_words: usize) {
    assert!(factor_words == BASE_WORDS || factor_words == words);
    assert!(t.power.len() == words && POWER_WINDOW_LEN == 1 << POWER_WINDOW_LOG);
    let elem_bytes = 8 * words;
    let window_bytes = POWER_WINDOW_LEN * elem_bytes;
    let digits = (POWER_WINDOW_LEN - 1).to_string();
    let digit = b.op64("and.b64", &t.index, &digits);
    let slot = b.op64("add.u64", &digit, "1");
    let at = b.element(&t.entry, &slot, words);
    let first = b.load_words(&at, words);
    for (into, from) in t.power.iter().zip(&first) {
        b.copy(into, from);
    }
    let window = b.imm32(1);
    let rest = b.shr(&t.index, POWER_WINDOW_LOG);
    let cursor = b.op64("add.u64", &t.entry, &(elem_bytes + window_bytes).to_string());
    b.label("windows");
    b.branch_if("ge.u32", &window, &t.windows, "walk");
    let digit = b.op64("and.b64", &rest, &digits);
    let at = b.element(&cursor, &digit, words);
    let step = b.load_words(&at, factor_words);
    let wides = factor(b, arith, &step);
    advance(b, arith, &t.power, &wides);
    b.update("shr.u64", &rest, &POWER_WINDOW_LOG.to_string());
    b.update("add.u64", &cursor, &window_bytes.to_string());
    b.update("add.u32", &window, "1");
    b.jump("windows");
    b.label("walk");
}

fn walk(b: &mut Body, arith: &Arith, t: &Thread, base: &[Reg]) {
    assert!(base.len() == BASE_WORDS || base.len() == t.power.len());
    assert!(t.sums.len() == POWER_BLOCK_LEN && t.sums.iter().all(|sum| sum.len() == t.power.len()));
    let wides = factor(b, arith, base);
    for (slot, sum) in t.sums.iter().enumerate() {
        if slot > 0 {
            advance(b, arith, &t.power, &wides);
        }
        for (into, word) in sum.iter().zip(&t.power) {
            b.update("xor.b64", into, word);
        }
    }
}

pub(super) fn kernel(tier: Tier, words: usize, base_only: bool) -> String {
    assert!((words == 2 || words == 4) && (words == 4 || !base_only));
    const { assert!(POWER_WINDOW_LEN == 1 << POWER_WINDOW_LOG && POWER_WINDOW_LOG < 64) };
    const { assert!(POWER_BLOCK_LEN == 1 << POWER_BLOCK_LOG && POWER_BLOCK_LEN <= 8) };
    let factor_words = if base_only { BASE_WORDS } else { words };
    let mut b = Body::new();
    let arith = Arith::new(&mut b, tier);
    let t = thread(&mut b, words);
    b.label("rows");
    let base = b.load_words(&t.entry, factor_words);
    start(&mut b, &arith, &t, words, factor_words);
    walk(&mut b, &arith, &t, &base);
    b.update("add.u64", &t.row, "1");
    b.update("add.u64", &t.entry, &t.stride_bytes);
    b.branch_if("lt.u64", &t.row, &t.count, "rows");
    for (slot, sum) in t.sums.iter().enumerate() {
        for (word, value) in sum.iter().enumerate() {
            b.store(&t.target, 8 * (slot * words + word), value);
        }
    }
    let wide = ["out", "table", "count", "blocks", "stride"].map(|name| ("u64", name));
    let narrow = ["windows", "fresh"].map(|name| ("u32", name));
    let params: Vec<(&str, &str)> = wide.into_iter().chain(narrow).collect();
    b.finish(if base_only { "power_base" } else { "power" }, &params)
}
