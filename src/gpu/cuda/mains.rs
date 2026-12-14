use super::field::Arith;
use super::power::{factor, times_x121};
use super::ptx::{Body, Reg};
use super::{DOTS_ENTRY, FOLD_ENTRY, Tier};

const SUM_WORDS: usize = 4;

fn sums(b: &mut Body, words: usize) -> Vec<Vec<Reg>> {
    assert!(words == 2 || words == 4);
    let count = if words == 2 { 1 } else { 3 };
    let sums: Vec<Vec<Reg>> = (0..count).map(|_| (0..SUM_WORDS).map(|_| b.imm64(0)).collect()).collect();
    assert!(sums.len() == count && sums.iter().all(|sum| sum.len() == SUM_WORDS));
    sums
}

fn absorb(b: &mut Body, arith: &Arith, sums: &[Vec<Reg>], left: &[Reg], right: &[Reg]) {
    assert!(left.len() == right.len() && (left.len() == 2 || left.len() == 4));
    let (left, right) = (factor(b, arith, left), factor(b, arith, right));
    assert!(left.len() == sums.len() && right.len() == sums.len());
    for ((sum, v), w) in sums.iter().zip(&left).zip(&right) {
        let product = arith.product(b, v, w);
        for (into, word) in sum.iter().zip(&product) {
            b.update("xor.b64", into, word);
        }
    }
}

fn close(b: &mut Body, arith: &Arith, sums: &[Vec<Reg>]) -> Vec<Reg> {
    assert!((sums.len() == 1 || sums.len() == 3) && sums.iter().all(|sum| sum.len() == SUM_WORDS));
    let reduced: Vec<(Reg, Reg)> = sums
        .iter()
        .map(|sum| arith.reduce(b, [sum[0].clone(), sum[1].clone(), sum[2].clone(), sum[3].clone()]))
        .collect();
    if reduced.len() == 1 {
        return vec![reduced[0].0.clone(), reduced[0].1.clone()];
    }
    let (lows, highs, cross) = (&reduced[0], &reduced[1], &reduced[2]);
    let shifted = times_x121(b, &highs.0, &highs.1);
    let element = vec![
        b.xor(&lows.0, &shifted.0),
        b.xor(&lows.1, &shifted.1),
        b.xor(&lows.0, &cross.0),
        b.xor(&lows.1, &cross.1),
    ];
    assert_eq!(element.len(), 4);
    element
}

fn summed(b: &mut Body, arith: &Arith, words: usize, at: (&str, &str), entry: &str, count: &str) -> Vec<Reg> {
    assert!((words == 2 || words == 4) && at.0.starts_with("%q") && entry.starts_with("%q"));
    let elem_bytes = (8 * words).to_string();
    let done = b.imm64(0);
    let sums = sums(b, words);
    b.label("terms");
    let (left, right) = (b.load_words(at.0, words), b.load_words(entry, words));
    absorb(b, arith, &sums, &left, &right);
    b.update("add.u64", at.0, at.1);
    b.update("add.u64", entry, &elem_bytes);
    b.update("add.u64", &done, "1");
    b.branch_if("lt.u64", &done, count, "terms");
    let total = close(b, arith, &sums);
    assert_eq!(total.len(), words);
    total
}

pub(super) fn dots(tier: Tier, words: usize) -> String {
    assert!(words == 2 || words == 4);
    let mut b = Body::new();
    let arith = Arith::new(&mut b, tier);
    let (out, main, table) = (b.pointer("out"), b.pointer("main"), b.pointer("table"));
    let (pieces, len) = (b.param64("pieces"), b.param64("len"));
    let (piece, mask) = (b.param64("piece"), b.param64("mask"));
    let (index, row) = b.thread();
    b.exit_if("ge.u64", &index, &pieces);
    let first = b.op64("mul.lo.u64", &index, &piece);
    let before = b.op64("mul.lo.u64", &row, &len);
    let position = b.add(&before, &first);
    let at = b.element(&main, &position, words);
    let start = b.op64("and.b64", &first, &mask);
    let entry = b.element(&table, &start, words);
    let step = (8 * words).to_string();
    let total = summed(&mut b, &arith, words, (&at, &step), &entry, &piece);
    let slot = b.op64("mul.lo.u64", &row, &pieces);
    let slot = b.add(&slot, &index);
    let target = b.element(&out, &slot, words);
    b.store_words(&target, &total);
    let params = ["out", "main", "table", "pieces", "len", "piece", "mask"].map(|name| ("u64", name));
    assert!(target != at && params.len() == 7);
    b.finish(DOTS_ENTRY, &params)
}

pub(super) fn fold(tier: Tier, words: usize) -> String {
    assert!(words == 2 || words == 4);
    let mut b = Body::new();
    let arith = Arith::new(&mut b, tier);
    let (out, main, table) = (b.pointer("out"), b.pointer("main"), b.pointer("table"));
    let (len, count) = (b.param64("len"), b.param64("count"));
    let (index, _) = b.thread();
    b.exit_if("ge.u64", &index, &len);
    let at = b.element(&main, &index, words);
    let entry = b.q();
    b.copy(&entry, &table);
    let stride_bytes = b.shl(&len, (8 * words).trailing_zeros());
    let total = summed(&mut b, &arith, words, (&at, &stride_bytes), &entry, &count);
    let target = b.element(&out, &index, words);
    b.store_words(&target, &total);
    let params = ["out", "main", "table", "len", "count"].map(|name| ("u64", name));
    assert!(target != at && params.len() == 5);
    b.finish(FOLD_ENTRY, &params)
}
