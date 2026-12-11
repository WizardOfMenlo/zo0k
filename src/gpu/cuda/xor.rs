use super::plan::{SMALL_LOG_MAX, SMALL_LOG_MIN, small_network};
use super::ptx::{Body, Reg};

fn xor_words(b: &mut Body, x: &[Reg], y: &[Reg]) -> Vec<Reg> {
    assert_eq!(x.len(), y.len());
    x.iter().zip(y).map(|(x, y)| b.xor(x, y)).collect()
}

fn wide_params<'a>(names: &[&'a str]) -> Vec<(&'static str, &'a str)> {
    assert!(!names.is_empty());
    names.iter().map(|&name| ("u64", name)).collect()
}

fn xor_range(words: usize) -> String {
    assert!(words == 2 || words == 4);
    let mut b = Body::new();
    let buf = b.pointer("buf");
    let (stride, src, dst, span) =
        (b.param64("stride"), b.param64("src"), b.param64("dst"), b.param64("span"));
    let (index, row) = b.thread();
    b.exit_if("ge.u64", &index, &span);
    let row_base = b.op64("mul.lo.u64", &row, &stride);
    let at = b.add(&row_base, &index);
    let (source, target) = (b.add(&at, &src), b.add(&at, &dst));
    let (source, target) = (b.element(&buf, &source, words), b.element(&buf, &target, words));
    let (read, kept) = (b.load_words(&source, words), b.load_words(&target, words));
    let sum = xor_words(&mut b, &kept, &read);
    assert!(sum.len() == words && read.len() == kept.len());
    b.store_words(&target, &sum);
    b.finish(&format!("xor_range_{words}"), &wide_params(&["buf", "stride", "src", "dst", "span"]))
}

fn quotient(words: usize) -> String {
    assert!(words == 2 || words == 4);
    let mut b = Body::new();
    let (buf, quo) = (b.pointer("buf"), b.pointer("quo"));
    let (stride, quo_stride) = (b.param64("stride"), b.param64("quo_stride"));
    let (half, quotient) = (b.param64("half"), b.param64("quotient"));
    let (index, row) = b.thread();
    b.exit_if("ge.u64", &index, &quo_stride);
    let quo_base = b.op64("mul.lo.u64", &row, &quo_stride);
    let quo_index = b.add(&quo_base, &index);
    let target = b.element(&quo, &quo_index, words);
    b.branch_if("ge.u64", &index, &quotient, "zero");
    let row_base = b.op64("mul.lo.u64", &row, &stride);
    let at = b.add(&row_base, &half);
    let at = b.add(&at, &index);
    let source = b.element(&buf, &at, words);
    let read = b.load_words(&source, words);
    assert_eq!(read.len(), words);
    b.store_words(&target, &read);
    b.jump("done");
    b.label("zero");
    let zero = b.imm64(0);
    b.store_words(&target, &vec![zero; words]);
    let names = ["buf", "quo", "stride", "quo_stride", "half", "quotient"];
    b.finish(&format!("quotient_{words}"), &wide_params(&names))
}

fn taylor(words: usize) -> String {
    assert!(words == 2 || words == 4);
    let mut b = Body::new();
    let buf = b.pointer("buf");
    let (stride, threads, shift) = (b.param64("stride"), b.param64("threads"), b.param64("shift"));
    let step_half_log = b.param32("step_half_log");
    let (index, row) = b.thread();
    b.exit_if("ge.u64", &index, &threads);
    let one = b.imm64(1);
    let step_half = b.op64("shl.b64", &one, &step_half_log);
    let mask = b.op64("sub.u64", &step_half, "1");
    let inner = b.op64("and.b64", &index, &mask);
    let active = b.op64("sub.u64", &step_half, &shift);
    b.exit_if("ge.u64", &inner, &active);
    let chunk = b.op64("shr.u64", &index, &step_half_log);
    let chunk_log = b.op32("add.u32", &step_half_log, "1");
    let base = b.op64("shl.b64", &chunk, &chunk_log);
    let twice = b.shl(&shift, 1);
    let reach = b.add(&twice, &inner);
    let row_base = b.op64("mul.lo.u64", &row, &stride);
    let base = b.add(&row_base, &base);
    let low = b.add(&base, &reach);
    let high = b.add(&low, &active);
    let (low_at, high_at) = (b.element(&buf, &low, words), b.element(&buf, &high, words));
    let (kept, read) = (b.load_words(&low_at, words), b.load_words(&high_at, words));
    let sum = xor_words(&mut b, &kept, &read);
    b.store_words(&low_at, &sum);
    b.exit_if("lt.u64", &reach, &step_half);
    let back = b.op64("sub.u64", &low, &active);
    let back_at = b.element(&buf, &back, words);
    let kept = b.load_words(&back_at, words);
    let sum = xor_words(&mut b, &kept, &sum);
    assert!(sum.len() == words && back_at != low_at);
    b.store_words(&back_at, &sum);
    let params: Vec<(&str, &str)> = wide_params(&["buf", "stride", "threads", "shift"])
        .into_iter()
        .chain([("u32", "step_half_log")])
        .collect();
    b.finish(&format!("taylor_{words}"), &params)
}

fn small(words: usize, log: u32) -> String {
    assert!((words == 2 || words == 4) && (SMALL_LOG_MIN..=SMALL_LOG_MAX).contains(&log));
    let mut b = Body::new();
    let buf = b.pointer("buf");
    let (stride, threads, stride_log) = (b.param64("stride"), b.param64("threads"), b.param32("stride_log"));
    let (index, row) = b.thread();
    b.exit_if("ge.u64", &index, &threads);
    let one = b.imm64(1);
    let span = b.op64("shl.b64", &one, &stride_log);
    let mask = b.op64("sub.u64", &span, "1");
    let inner = b.op64("and.b64", &index, &mask);
    let group = b.op64("shr.u64", &index, &stride_log);
    let group_log = b.op32("add.u32", &stride_log, &log.to_string());
    let base = b.op64("shl.b64", &group, &group_log);
    let row_base = b.op64("mul.lo.u64", &row, &stride);
    let first = b.add(&row_base, &base);
    let first = b.add(&first, &inner);
    let unit = b.imm64(8 * words as u64);
    let step = b.op64("shl.b64", &unit, &stride_log);
    let mut addresses = vec![b.element(&buf, &first, words)];
    for k in 1..1usize << log {
        let next = b.add(&addresses[k - 1], &step);
        addresses.push(next);
    }
    let mut e: Vec<Vec<Reg>> = addresses.iter().map(|address| b.load_words(address, words)).collect();
    let mut changed = vec![false; 1 << log];
    for (dst, src) in small_network(log) {
        e[dst] = xor_words(&mut b, &e[dst], &e[src]);
        changed[dst] = true;
    }
    assert!(e.len() == addresses.len() && changed.iter().any(|&changed| changed));
    for ((address, element), _) in addresses.iter().zip(&e).zip(&changed).filter(|(_, changed)| **changed) {
        b.store_words(address, element);
    }
    let params: Vec<(&str, &str)> =
        wide_params(&["buf", "stride", "threads"]).into_iter().chain([("u32", "stride_log")]).collect();
    b.finish(&format!("small{log}_{words}"), &params)
}

fn gather(words: usize) -> String {
    assert!(words == 2 || words == 4);
    let mut b = Body::new();
    let (code, out, list) = (b.pointer("code"), b.pointer("out"), b.pointer("list"));
    let (stride, rows, len) = (b.param64("stride"), b.param64("rows"), b.param64("len"));
    let (threads, skip) = (b.param64("threads"), b.param32("skip"));
    let (index, row) = b.thread();
    b.exit_if("ge.u64", &index, &threads);
    let slot = b.op64("shr.u64", &index, &skip);
    let slot = b.shl(&slot, 3);
    let slot = b.add(&list, &slot);
    let block = b.load(&slot, 0);
    let one = b.imm64(1);
    let span = b.op64("shl.b64", &one, &skip);
    let mask = b.op64("sub.u64", &span, "1");
    let inner = b.op64("and.b64", &index, &mask);
    let start = b.op64("shl.b64", &block, &skip);
    let position = b.add(&start, &inner);
    b.exit_if("ge.u64", &position, &len);
    let row_base = b.op64("mul.lo.u64", &row, &stride);
    let source = b.add(&row_base, &position);
    let column = b.op64("mul.lo.u64", &index, &rows);
    let target = b.add(&column, &row);
    let (source, target) = (b.element(&code, &source, words), b.element(&out, &target, words));
    assert!(source != target && !source.is_empty());
    let read = b.load_words(&source, words);
    b.store_words(&target, &read);
    let params: Vec<(&str, &str)> = wide_params(&["code", "out", "list", "stride", "rows", "len", "threads"])
        .into_iter()
        .chain([("u32", "skip")])
        .collect();
    b.finish(&format!("gather_{words}"), &params)
}

pub(super) fn kernels(words: usize) -> String {
    assert!(words == 2 || words == 4);
    let mut text = String::new();
    text.push_str(&xor_range(words));
    text.push_str(&quotient(words));
    text.push_str(&taylor(words));
    for log in SMALL_LOG_MIN..=SMALL_LOG_MAX {
        text.push_str(&small(words, log));
    }
    text.push_str(&gather(words));
    assert!(text.ends_with("}\n\n"));
    text
}
