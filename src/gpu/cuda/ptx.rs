use std::fmt::{Arguments, Write};

pub(super) type Reg = String;

pub(super) const HEADER_SOFT: &str = ".version 6.0\n.target sm_50\n.address_size 64\n\n";
pub(super) const HEADER_CLMAD: &str = ".version 9.3\n.target sm_80\n.address_size 64\n\n";

pub(super) struct Body {
    text: String,
    wide: usize,
    narrow: usize,
    preds: usize,
}

impl Body {
    pub(super) fn new() -> Self {
        Self { text: String::new(), wide: 0, narrow: 0, preds: 0 }
    }

    pub(super) fn registers(&self) -> (usize, usize, usize) {
        (self.wide, self.narrow, self.preds)
    }

    pub(super) fn line(&mut self, args: Arguments<'_>) {
        self.text.push('\t');
        self.text.write_fmt(args).expect("a string grows");
        self.text.push_str(";\n");
    }

    pub(super) fn q(&mut self) -> Reg {
        self.wide += 1;
        format!("%q{}", self.wide - 1)
    }

    pub(super) fn d(&mut self) -> Reg {
        self.narrow += 1;
        format!("%d{}", self.narrow - 1)
    }

    pub(super) fn p(&mut self) -> Reg {
        self.preds += 1;
        format!("%p{}", self.preds - 1)
    }

    pub(super) fn op64(&mut self, name: &str, a: &str, b: &str) -> Reg {
        let r = self.q();
        self.line(format_args!("{name} {r}, {a}, {b}"));
        r
    }

    pub(super) fn op32(&mut self, name: &str, a: &str, b: &str) -> Reg {
        let r = self.d();
        self.line(format_args!("{name} {r}, {a}, {b}"));
        r
    }

    pub(super) fn xor(&mut self, a: &str, b: &str) -> Reg {
        self.op64("xor.b64", a, b)
    }

    pub(super) fn add(&mut self, a: &str, b: &str) -> Reg {
        self.op64("add.u64", a, b)
    }

    pub(super) fn shl(&mut self, a: &str, bits: u32) -> Reg {
        assert!(bits < 64);
        self.op64("shl.b64", a, &bits.to_string())
    }

    pub(super) fn shr(&mut self, a: &str, bits: u32) -> Reg {
        assert!(bits < 64);
        self.op64("shr.u64", a, &bits.to_string())
    }

    pub(super) fn imm64(&mut self, value: u64) -> Reg {
        let r = self.q();
        self.line(format_args!("mov.u64 {r}, {value:#x}"));
        r
    }

    pub(super) fn imm32(&mut self, value: u32) -> Reg {
        let r = self.d();
        self.line(format_args!("mov.u32 {r}, {value:#x}"));
        r
    }

    pub(super) fn copy(&mut self, into: &str, from: &str) {
        assert!(into.starts_with("%q") && !from.is_empty());
        self.line(format_args!("mov.u64 {into}, {from}"));
    }

    pub(super) fn update(&mut self, name: &str, target: &str, operand: &str) {
        assert!(!name.is_empty() && target.starts_with('%') && !operand.is_empty());
        self.line(format_args!("{name} {target}, {target}, {operand}"));
    }

    pub(super) fn param64(&mut self, name: &str) -> Reg {
        let r = self.q();
        self.line(format_args!("ld.param.u64 {r}, [{name}]"));
        r
    }

    pub(super) fn param32(&mut self, name: &str) -> Reg {
        let r = self.d();
        self.line(format_args!("ld.param.u32 {r}, [{name}]"));
        r
    }

    pub(super) fn pointer(&mut self, name: &str) -> Reg {
        let raw = self.param64(name);
        let r = self.q();
        self.line(format_args!("cvta.to.global.u64 {r}, {raw}"));
        r
    }

    pub(super) fn special(&mut self, name: &str) -> Reg {
        let r = self.d();
        self.line(format_args!("mov.u32 {r}, {name}"));
        r
    }

    pub(super) fn widen(&mut self, a: &str) -> Reg {
        let r = self.q();
        self.line(format_args!("cvt.u64.u32 {r}, {a}"));
        r
    }

    pub(super) fn narrow(&mut self, a: &str) -> Reg {
        let r = self.d();
        self.line(format_args!("cvt.u32.u64 {r}, {a}"));
        r
    }

    pub(super) fn load(&mut self, address: &str, offset_bytes: usize) -> Reg {
        let r = self.q();
        self.line(format_args!("ld.global.u64 {r}, [{address}+{offset_bytes}]"));
        r
    }

    pub(super) fn store(&mut self, address: &str, offset_bytes: usize, value: &str) {
        self.line(format_args!("st.global.u64 [{address}+{offset_bytes}], {value}"));
    }

    pub(super) fn load32(&mut self, into: &str, address: &str, offset_bytes: usize) {
        self.line(format_args!("ld.global.u32 {into}, [{address}+{offset_bytes}]"));
    }

    pub(super) fn store32(&mut self, address: &str, offset_bytes: usize, value: &str) {
        self.line(format_args!("st.global.u32 [{address}+{offset_bytes}], {value}"));
    }

    pub(super) fn load_words(&mut self, address: &str, words: usize) -> Vec<Reg> {
        assert!(words == 2 || words == 4);
        (0..words).map(|word| self.load(address, 8 * word)).collect()
    }

    pub(super) fn store_words(&mut self, address: &str, values: &[Reg]) {
        assert!(values.len() == 2 || values.len() == 4);
        for (word, value) in values.iter().enumerate() {
            self.store(address, 8 * word, value);
        }
    }

    pub(super) fn branch_if(&mut self, compare: &str, a: &str, b: &str, label: &str) {
        let p = self.p();
        self.line(format_args!("setp.{compare} {p}, {a}, {b}"));
        self.line(format_args!("@{p} bra ${label}"));
    }

    pub(super) fn exit_if(&mut self, compare: &str, a: &str, b: &str) {
        self.branch_if(compare, a, b, "done");
    }

    pub(super) fn jump(&mut self, label: &str) {
        self.line(format_args!("bra ${label}"));
    }

    pub(super) fn label(&mut self, name: &str) {
        assert!(!name.is_empty() && name.bytes().all(|byte| byte.is_ascii_lowercase()));
        writeln!(self.text, "${name}:").expect("a string grows");
    }

    pub(super) fn thread(&mut self) -> (Reg, Reg) {
        let group = self.special("%ctaid.x");
        let width = self.special("%ntid.x");
        let local = self.special("%tid.x");
        let before = self.op64("mul.wide.u32", &group, &width);
        let local = self.widen(&local);
        let index = self.add(&before, &local);
        let row = self.special("%ctaid.y");
        let row = self.widen(&row);
        (index, row)
    }

    pub(super) fn element(&mut self, base: &str, index: &str, words: usize) -> Reg {
        assert!(words == 2 || words == 4);
        let offset = self.shl(index, (8 * words).trailing_zeros());
        self.add(base, &offset)
    }

    pub(super) fn finish(mut self, name: &str, params: &[(&str, &str)]) -> String {
        assert!(!name.is_empty() && !params.is_empty());
        self.label("done");
        self.line(format_args!("ret"));
        let mut out = format!(".visible .entry {name}(\n");
        for (index, (kind, param)) in params.iter().enumerate() {
            let comma = if index + 1 < params.len() { "," } else { "" };
            writeln!(out, "\t.param .{kind} {param}{comma}").expect("a string grows");
        }
        out.push_str(")\n{\n");
        writeln!(out, "\t.reg .pred %p<{}>;", self.preds.max(1)).expect("a string grows");
        writeln!(out, "\t.reg .b32 %d<{}>;", self.narrow.max(1)).expect("a string grows");
        writeln!(out, "\t.reg .b64 %q<{}>;", self.wide.max(1)).expect("a string grows");
        out.push_str(&self.text);
        out.push_str("}\n\n");
        assert!(out.ends_with("}\n\n") && out.contains("ret;"));
        out
    }
}
