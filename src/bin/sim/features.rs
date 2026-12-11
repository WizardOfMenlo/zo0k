use crate::report::ensure;
use std::fs;
use zo0k::arch::Isa;

const ARCH_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/src/arch");
const ARCH_DIRS_MAX: usize = 64;
const ARCH_FILES_MIN: usize = 16;
const ATTRIBUTE: &str = "target_feature(";
const ENABLE: &str = "target_feature(enable = \"";
const DETECTED: &str = "_feature_detected!(\"";
const COMPILED: &str = "cfg!(target_feature = \"";
const KERNELS: &str = "define_gf2_isa_kernels!(";
const BLAKE3_DISPATCH: &str = "blake3/x86_64.rs";
const BLAKE3_WIDE: &str = "blake3/wide.rs";
const WIDTHS: &str = "const fn widths(isa: Isa) -> &'static [Width] {";
const WIDTH_DISPATCH: &str = "macro_rules! dispatch_width {";
const WIDTH: &str = "Width::";
const BLAKE3_MOD: &str = "blake3/mod.rs";
const WIDTH_MODULES_DIR: &str = "blake3/x86_64/";
const WIDTH_MODULE_WAYS: &str = "::WAYS";
const WIDTH_MODULE_KERNEL: &str = "::$fn_name";
const KECCAK_DISPATCH: &str = "keccak/x86_64.rs";
const KECCAK_WIDE: &str = "keccak/wide.rs";
const KECCAK_INSTANCES: [(&str, &str); 2] = [("runs_eight_ways", "avx512"), ("runs_four_ways", "avx2")];
const AVAILABLE: &str = "fn is_available() -> bool {";
const STATEMENT_IF: &str = "\n    if ";
const STATEMENT_END: &str = "\n    }\n";
const STATEMENT_ELSE: &str = "\n    } else";
const TIER: &str = "Isa::";
const TIER_CONSTANT: &str = "Isa::HASH_LANES_MAX";
const WIDTHS_NAME: &str = "widths";
const WIDTHS_DEFINITION: &str = "const fn ";
const WIDTHS_PARAMETER: &str = "(isa: Isa)";
const WIDTHS_CALL: &str = "(isa)";
const HASH_WIDTH_DIRS: [&str; 2] = [WIDTH_MODULES_DIR, "keccak/x86_64/"];
const HASH_WIDTH_MODULES_MIN: usize = 5;
const GF2_DIR: &str = "gf2/";
const GF2_MOD: &str = "gf2/mod.rs";
const GF2_DISPATCH: &str = "macro_rules! dispatch_gf2 {";
const SCALAR_LANE: &str = "type ScalarLane = ";
const DECLARATION: &str = "mod ";
const PARENT: &str = "super::";
const PARENT_IMPORT: &str = "use super::";
const WIDE_HASH_FEATURE: &str = "avx512f";
const WIDE_HASH_LANES: usize = 16;
const NARROW_HASH_LANES: usize = 8;
const _: () = assert!(NARROW_HASH_LANES < WIDE_HASH_LANES && WIDE_HASH_LANES <= Isa::HASH_LANES_MAX);
const TIER_FEATURES: [(Isa, &[&str]); 9] = [
    (Isa::Portable, &[]),
    (Isa::Neon, &["neon"]),
    (Isa::NeonAes, &["neon", "aes"]),
    (Isa::NeonAesSha3, &["neon", "aes", "sha3"]),
    (Isa::SsePclmul, &["pclmulqdq", "sse4.1", "ssse3"]),
    (Isa::Avx2Pclmul, &["pclmulqdq", "sse4.1", "ssse3", "avx2"]),
    (Isa::Avx2Vpclmul, &["pclmulqdq", "sse4.1", "ssse3", "avx2", "vpclmulqdq"]),
    (
        Isa::Avx512Vpclmul,
        &[
            "pclmulqdq",
            "sse4.1",
            "ssse3",
            "avx2",
            "vpclmulqdq",
            "avx512f",
            "avx512vl",
            "avx512bw",
            "avx512dq",
        ],
    ),
    (Isa::WasmSimd128, &["simd128"]),
];

type Source = (String, String);
type Arm<'a> = (Vec<&'a str>, &'a str);

const LANE_IMPL: &str = "impl Lane128 for ";
const WIDE_LANE: &str = "type W = ";
const INTRINSIC: &str = "_mm";
const INTRINSIC_START: char = '_';
const IMPLIED_FEATURES: [(&str, &str); 6] = [
    ("sse", "sse4.1"),
    ("sse2", "sse4.1"),
    ("sse2", "pclmulqdq"),
    ("sse2", "avx2"),
    ("avx", "avx2"),
    ("avx", "avx512f"),
];
const INTRINSIC_FEATURES: [(&[&str], &[&str]); 10] = [
    (&["sse"], &["_mm_movemask_ps"]),
    (
        &["sse2"],
        &[
            "_mm_add_epi32",
            "_mm_and_si128",
            "_mm_castsi128_ps",
            "_mm_cmpeq_epi32",
            "_mm_loadu_si128",
            "_mm_or_si128",
            "_mm_set1_epi32",
            "_mm_set1_epi64x",
            "_mm_setr_epi32",
            "_mm_setr_epi8",
            "_mm_setzero_si128",
            "_mm_shuffle_epi32",
            "_mm_slli_epi32",
            "_mm_slli_epi64",
            "_mm_slli_si128",
            "_mm_srli_epi32",
            "_mm_srli_epi64",
            "_mm_srli_si128",
            "_mm_storeu_si128",
            "_mm_unpackhi_epi32",
            "_mm_unpackhi_epi64",
            "_mm_unpacklo_epi32",
            "_mm_unpacklo_epi64",
            "_mm_xor_si128",
        ],
    ),
    (&["ssse3"], &["_mm_shuffle_epi8"]),
    (&["pclmulqdq"], &["_mm_clmulepi64_si128"]),
    (
        &["avx"],
        &[
            "_mm256_castsi256_pd",
            "_mm256_castsi256_ps",
            "_mm256_castsi256_si128",
            "_mm256_loadu_si256",
            "_mm256_movemask_pd",
            "_mm256_movemask_ps",
            "_mm256_set1_epi32",
            "_mm256_set1_epi64x",
            "_mm256_setr_epi32",
            "_mm256_setr_epi64x",
            "_mm256_setzero_si256",
            "_mm256_storeu_si256",
        ],
    ),
    (
        &["avx2"],
        &[
            "_mm256_add_epi32",
            "_mm256_add_epi64",
            "_mm256_and_si256",
            "_mm256_andnot_si256",
            "_mm256_broadcastsi128_si256",
            "_mm256_cmpeq_epi32",
            "_mm256_cmpeq_epi64",
            "_mm256_or_si256",
            "_mm256_permute2x128_si256",
            "_mm256_shuffle_epi32",
            "_mm256_shuffle_epi8",
            "_mm256_slli_epi32",
            "_mm256_slli_epi64",
            "_mm256_slli_si256",
            "_mm256_srli_epi32",
            "_mm256_srli_epi64",
            "_mm256_srli_si256",
            "_mm256_unpackhi_epi32",
            "_mm256_unpackhi_epi64",
            "_mm256_unpacklo_epi32",
            "_mm256_unpacklo_epi64",
            "_mm256_xor_si256",
        ],
    ),
    (&["vpclmulqdq"], &["_mm256_clmulepi64_epi128"]),
    (
        &["avx512f"],
        &[
            "_mm512_add_epi32",
            "_mm512_add_epi64",
            "_mm512_broadcast_i32x4",
            "_mm512_castsi512_si128",
            "_mm512_castsi512_si256",
            "_mm512_extracti64x4_epi64",
            "_mm512_loadu_si512",
            "_mm512_permutex2var_epi64",
            "_mm512_rol_epi64",
            "_mm512_ror_epi32",
            "_mm512_set1_epi32",
            "_mm512_set1_epi64",
            "_mm512_setr_epi32",
            "_mm512_setr_epi64",
            "_mm512_setzero_si512",
            "_mm512_shuffle_epi32",
            "_mm512_shuffle_i32x4",
            "_mm512_shuffle_i64x2",
            "_mm512_slli_epi64",
            "_mm512_srli_epi64",
            "_mm512_storeu_si512",
            "_mm512_ternarylogic_epi64",
            "_mm512_testn_epi32_mask",
            "_mm512_testn_epi64_mask",
            "_mm512_unpackhi_epi32",
            "_mm512_unpackhi_epi64",
            "_mm512_unpacklo_epi32",
            "_mm512_unpacklo_epi64",
            "_mm512_xor_si512",
        ],
    ),
    (&["avx512bw"], &["_mm512_bslli_epi128", "_mm512_bsrli_epi128"]),
    (&["vpclmulqdq", "avx512f"], &["_mm512_clmulepi64_epi128"]),
];

fn detected(feature: &str) -> Option<bool> {
    #[cfg(target_arch = "x86_64")]
    {
        match feature {
            "pclmulqdq" => Some(std::arch::is_x86_feature_detected!("pclmulqdq")),
            "sse4.1" => Some(std::arch::is_x86_feature_detected!("sse4.1")),
            "ssse3" => Some(std::arch::is_x86_feature_detected!("ssse3")),
            "avx2" => Some(std::arch::is_x86_feature_detected!("avx2")),
            "vpclmulqdq" => Some(std::arch::is_x86_feature_detected!("vpclmulqdq")),
            "avx512f" => Some(std::arch::is_x86_feature_detected!("avx512f")),
            "avx512vl" => Some(std::arch::is_x86_feature_detected!("avx512vl")),
            "avx512bw" => Some(std::arch::is_x86_feature_detected!("avx512bw")),
            "avx512dq" => Some(std::arch::is_x86_feature_detected!("avx512dq")),
            _ => None,
        }
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        match feature {
            "neon" => Some(std::arch::is_aarch64_feature_detected!("neon")),
            "aes" => Some(std::arch::is_aarch64_feature_detected!("aes")),
            "sha3" => Some(std::arch::is_aarch64_feature_detected!("sha3")),
            _ => None,
        }
    }
    #[cfg(target_arch = "wasm32")]
    {
        match feature {
            "simd128" => Some(cfg!(target_feature = "simd128")),
            _ => None,
        }
    }
    #[cfg(not(any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_endian = "little"),
        target_arch = "wasm32"
    )))]
    {
        let _ = feature;
        None
    }
}

fn conjunction(isa: Isa, features: &[&str]) -> Result<String, String> {
    let test = match architecture(isa) {
        "x86_64" => "std::arch::is_x86_feature_detected!(",
        "aarch64" => "std::arch::is_aarch64_feature_detected!(",
        "wasm32" => "cfg!(target_feature=",
        _ if features.is_empty() => return Ok("true".to_string()),
        other => return Err(format!("{}: the sim knows no feature test for {other}", isa.name())),
    };
    let tests: Vec<String> = features.iter().map(|feature| format!("{test}\"{feature}\")")).collect();
    ensure(!tests.is_empty(), || format!("{} needs no feature of its architecture", isa.name()))?;
    Ok(tests.join("&&"))
}

fn architecture(isa: Isa) -> &'static str {
    let name = isa.name();
    let prefix = name.split('-').next().unwrap_or(name);
    assert!(!prefix.is_empty() && name.starts_with(prefix));
    prefix
}

fn is_word(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

fn between<'a>(source: &'a str, start: &str, end: &str) -> Option<&'a str> {
    assert!(!start.is_empty() && !end.is_empty());
    let (_, tail) = source.split_once(start)?;
    let (body, _) = tail.split_once(end)?;
    Some(body)
}

fn module_body<'a>(text: &'a str, module: &str) -> Option<&'a str> {
    assert!(!module.is_empty() && module.chars().all(is_word));
    let header = format!("mod {module} {{");
    let (at, _) = text.match_indices(&header).find(|&(at, _)| !text[..at].ends_with(is_word))?;
    let (body, _) = text[at + header.len()..].split_once("\n}\n")?;
    Some(body)
}

fn quoted<'a>(source: &'a str, marker: &str) -> Vec<&'a str> {
    assert!(marker.ends_with('"'));
    let mut found = Vec::new();
    for (at, _) in source.match_indices(marker) {
        let tail = &source[at + marker.len()..];
        if let Some(end) = tail.find('"') {
            found.push(&tail[..end]);
        }
    }
    assert!(found.len() <= source.matches(marker).count());
    found
}

fn enabled<'a>(name: &str, source: &'a str) -> Result<Vec<&'a str>, String> {
    let lists = quoted(source, ENABLE);
    ensure(lists.len() == source.matches(ATTRIBUTE).count(), || {
        format!("{name}: the scan cannot read a target_feature attribute")
    })?;
    let mut features: Vec<&str> = lists.iter().flat_map(|list| list.split(',')).map(str::trim).collect();
    features.sort_unstable();
    features.dedup();
    ensure(features.iter().all(|feature| !feature.is_empty()), || {
        format!("{name}: a target_feature attribute enables nothing")
    })?;
    Ok(features)
}

fn pattern_variants<'a>(head: &'a str, owner: &str) -> Vec<&'a str> {
    assert!(!owner.is_empty());
    let mut variants = Vec::new();
    let mut rest = head.trim_end();
    for _ in 0..Isa::ALL.len() {
        let (before, variant) = rest.split_at(rest.trim_end_matches(is_word).len());
        let path = before.strip_suffix("::").and_then(|path| path.strip_suffix(owner));
        let Some(path) = path.filter(|_| !variant.is_empty()) else { break };
        variants.push(variant);
        let Some(more) = path.trim_end().strip_suffix('|') else { break };
        rest = more.trim_end();
    }
    assert!(variants.len() <= Isa::ALL.len());
    variants
}

fn arms<'a>(region: &'a str, owner: &str) -> Vec<Arm<'a>> {
    let cuts: Vec<usize> = region.match_indices("=>").map(|(at, _)| at).collect();
    let mut found = Vec::with_capacity(cuts.len());
    for (index, &cut) in cuts.iter().enumerate() {
        let end = cuts.get(index + 1).copied().unwrap_or(region.len());
        let variants = pattern_variants(&region[..cut], owner);
        if !variants.is_empty() {
            found.push((variants, &region[cut + 2..end]));
        }
    }
    assert!(found.len() <= cuts.len());
    found
}

fn kernel_lanes(region: &str) -> Vec<&str> {
    let lanes: Vec<&str> = region
        .match_indices(KERNELS)
        .map(|(at, _)| region[at + KERNELS.len()..].trim_start())
        .map(|tail| &tail[..tail.len() - tail.trim_start_matches(is_word).len()])
        .collect();
    assert!(lanes.len() == region.matches(KERNELS).count());
    assert!(lanes.iter().all(|lane| lane.chars().all(is_word)));
    lanes
}

fn width_modules(isa: Isa, text: &str) -> Result<Vec<String>, String> {
    let name = isa.name();
    let table = between(text, WIDTHS, "\n}\n").ok_or("the scan lost the widths of the BLAKE3 kernels")?;
    let dispatch = between(text, WIDTH_DISPATCH, "\n}\n").ok_or("the scan lost dispatch_width!")?;
    let variant = format!("{isa:?}");
    let lists: Vec<&str> = arms(table, "Isa")
        .into_iter()
        .filter(|(variants, _)| variants.contains(&variant.as_str()))
        .map(|(_, body)| body)
        .collect();
    ensure(lists.len() == 1, || format!("{name}: {} arms give it BLAKE3 kernels", lists.len()))?;
    let widths = arms(dispatch, "Width");
    let mut modules = Vec::new();
    for (at, _) in lists[0].match_indices(WIDTH) {
        let tail = &lists[0][at + WIDTH.len()..];
        let width = &tail[..tail.len() - tail.trim_start_matches(is_word).len()];
        let bodies: Vec<&str> =
            widths.iter().filter(|(variants, _)| variants.contains(&width)).map(|(_, body)| *body).collect();
        ensure(bodies.len() == 1, || {
            format!("{name}: dispatch_width! has {} arms for {width}", bodies.len())
        })?;
        let (head, _) = bodies[0].split_once("::$fn_name").ok_or_else(|| {
            format!("{name}: the arm of dispatch_width! for {width} calls no kernel module")
        })?;
        modules.push(head[head.trim_end_matches(is_word).len()..].to_string());
    }
    assert!(modules.len() == lists[0].matches(WIDTH).count());
    ensure(modules.iter().all(|module| !module.is_empty()), || {
        format!("{name}: an arm of dispatch_width! names no kernel module")
    })?;
    Ok(modules)
}

fn predicate_holds(isa: Isa, text: &str, predicate: &str) -> Result<bool, String> {
    assert!(!predicate.is_empty() && predicate.chars().all(is_word));
    let name = isa.name();
    let header = format!("fn {predicate}(isa: Isa) -> bool {{");
    let region = between(text, &header, "\n}\n").ok_or_else(|| format!("the scan lost {predicate}"))?;
    let variant = format!("{isa:?}");
    let bodies: Vec<&str> = arms(region, "Isa")
        .into_iter()
        .filter(|(variants, _)| variants.contains(&variant.as_str()))
        .map(|(_, body)| body)
        .collect();
    ensure(bodies.len() == 1, || format!("{name}: {predicate} has {} arms for it", bodies.len()))?;
    let body = bodies[0].trim_start();
    let (value, rest) = body.split_at(body.len() - body.trim_start_matches(is_word).len());
    assert!(value.chars().all(is_word) && value.len() + rest.len() == body.len());
    match (value, rest.starts_with(',')) {
        ("true", true) => Ok(true),
        ("false", true) => Ok(false),
        _ => Err(format!("{name}: the scan cannot read its arm of {predicate}")),
    }
}

fn calls_are_guarded(text: &str, predicate: &str, module: &str) -> Result<(), String> {
    assert!(!predicate.is_empty() && predicate.chars().all(is_word));
    assert!(!module.is_empty() && module.chars().all(is_word));
    let guard = format!("{STATEMENT_IF}{predicate}(isa) {{\n");
    let mut calls = 0;
    for at in word_starts(text, module) {
        let (before, after) = (text[..at].trim_end(), &text[at + module.len()..]);
        let declared =
            after.starts_with(';') && before.strip_suffix("mod").is_some_and(|head| !head.ends_with(is_word));
        let ways = after.strip_prefix(WIDTH_MODULE_WAYS).is_some_and(|rest| !rest.starts_with(is_word));
        if declared || ways {
            continue;
        }
        let tail = after.strip_prefix("::").unwrap_or("");
        let item = &tail[..tail.len() - tail.trim_start_matches(is_word).len()];
        ensure(!item.is_empty() && tail[item.len()..].starts_with('('), || {
            format!(
                "line {} names {module} beside its declaration, {module}{WIDTH_MODULE_WAYS} and a call of a kernel",
                line_of(text, at)
            )
        })?;
        calls += 1;
        let guarded = text[..at].rfind(STATEMENT_IF).is_some_and(|from| {
            let block = &text[from..at];
            text[from..].starts_with(&guard)
                && !block.contains(STATEMENT_END)
                && !block.contains(STATEMENT_ELSE)
        });
        ensure(guarded, || format!("a call of {module}::{item} is not inside a block of {predicate}"))?;
    }
    assert!(calls <= text.matches(module).count());
    ensure(calls >= 1, || format!("no kernel of {module} is called"))
}

fn line_of(text: &str, at: usize) -> usize {
    assert!(at <= text.len() && text.is_char_boundary(at));
    let line = text[..at].matches('\n').count() + 1;
    assert!(line >= 1 && line <= text.len() + 1);
    line
}

fn named_outside(text: &str, token: &str, regions: &[&str]) -> usize {
    assert!(!token.is_empty());
    let bytes = text.as_bytes().as_ptr_range();
    assert!(regions.iter().all(|region| bytes.contains(&region.as_ptr()) && region.len() <= text.len()));
    let inside: usize = regions.iter().map(|region| region.matches(token).count()).sum();
    text.matches(token).count().saturating_sub(inside)
}

fn keccak_scans_read_examples() -> Result<(), String> {
    let predicate = "fn runs(isa: Isa) -> bool {\n    match isa {\n        Isa::Avx2Pclmul => true,\n        \
                     Isa::SsePclmul | Isa::Portable => false,\n        Isa::Neon => cfg!(x),\n    }\n}\n";
    ensure(
        predicate_holds(Isa::Avx2Pclmul, predicate, "runs") == Ok(true)
            && predicate_holds(Isa::SsePclmul, predicate, "runs") == Ok(false)
            && predicate_holds(Isa::Portable, predicate, "runs") == Ok(false)
            && predicate_holds(Isa::Neon, predicate, "runs").is_err()
            && predicate_holds(Isa::NeonAes, predicate, "runs").is_err()
            && predicate_holds(Isa::Avx2Pclmul, predicate, "walks").is_err(),
        || "the scan misreads a tier predicate".into(),
    )?;
    let inside = "\n    if runs(isa) {\n        let n = wide::WAYS;\n        if let Some(x) = wide::find(n) {\n            \
                  return x;\n        }\n    }\n";
    let after = format!("{inside}    wide::find(0)\n");
    let before = format!("\n    wide::find(0);{inside}");
    ensure(
        calls_are_guarded(inside, "runs", "wide").is_ok()
            && calls_are_guarded(&after, "runs", "wide").is_err()
            && calls_are_guarded(&before, "runs", "wide").is_err()
            && calls_are_guarded(inside, "walks", "wide").is_err()
            && calls_are_guarded(inside, "runs", "narrow").is_err()
            && calls_are_guarded(inside, "runs", "ide").is_err(),
        || "the scan misreads the guard of a kernel call".into(),
    )?;
    let other_branch = "\n    if runs(isa) {\n        wide::find(1);\n    } else if isa == Isa::Neon {\n        \
                        wide::find(0);\n    }\n";
    let declared = format!("mod wide;\nconst N: usize = wide::WAYS;{inside}");
    let hidden = ["use wide as other;\n", "use wide::*;\n", "const F: fn() = wide::find;\n"];
    ensure(
        calls_are_guarded(other_branch, "runs", "wide").is_err()
            && calls_are_guarded(&declared, "runs", "wide").is_ok()
            && hidden
                .iter()
                .all(|head| calls_are_guarded(&format!("{head}{inside}"), "runs", "wide").is_err()),
        || {
            "the scan misses a kernel call in another branch, or a kernel module that is renamed or imported"
                .into()
        },
    )?;
    let named = "fn runs(isa: Isa) -> bool {\n    matches!(isa, Isa::Neon)\n}\nfn f(isa: Isa) {\n    \
                 let isa = Isa::Neon;\n}\n";
    let body = between(named, "fn runs(isa: Isa) -> bool {", "\n}\n").ok_or("the scan lost its example")?;
    ensure(named_outside(named, TIER, &[body]) == 1 && named_outside(named, TIER, &[]) == 2, || {
        "the scan miscounts the tiers that a dispatch names outside its table".into()
    })
}

fn scans_read_examples() -> Result<(), String> {
    let example = "match self { Self::A => true, #[cfg(x)] Self::B | Self::C => { is_a_feature_detected!(\"q\") \
                   && other!(\"p\") } (Self::D, _) => false, _ => false }";
    let shape: Vec<(Vec<&str>, Vec<&str>)> = arms(example, "Self")
        .into_iter()
        .map(|(variants, body)| (variants, quoted(body, DETECTED)))
        .collect();
    ensure(shape == [(vec!["A"], vec![]), (vec!["C", "B"], vec!["q"])], || {
        format!("the scan misreads match arms: {shape:?}")
    })?;
    let attributes =
        "#[target_feature(enable = \"b,a\")] fn f() {} #[target_feature(enable = \"b\")] fn g() {}";
    ensure(enabled("example", attributes)? == ["a", "b"], || "the scan misreads enabled features".into())?;
    ensure(enabled("example", "#[target_feature(\n    enable = \"a\"\n)]").is_err(), || {
        "the scan accepts an attribute that it cannot read".into()
    })?;
    let wanted = "std::arch::is_x86_feature_detected!(\"a\")&&std::arch::is_x86_feature_detected!(\"b\")";
    ensure(conjunction(Isa::SsePclmul, &["a", "b"]).as_deref() == Ok(wanted), || {
        "the scan writes a wrong conjunction".into()
    })?;
    ensure(conjunction(Isa::Portable, &[]).as_deref() == Ok("true"), || {
        "the scan expects a test on the portable tier".into()
    })?;
    let compiled = "cfg!(target_feature = \"a\") && cfg!(target_feature = \"b\")";
    let wanted: String = compiled.chars().filter(|c| !c.is_whitespace()).collect();
    ensure(
        conjunction(Isa::WasmSimd128, &["a", "b"]) == Ok(wanted) && quoted(compiled, COMPILED) == ["a", "b"],
        || "the scan misreads a compile-time feature test".into(),
    )?;
    let kernels = "define_gf2_isa_kernels!(A, #[x]);\ndefine_gf2_isa_kernels!(\n    B,\n    #[y]\n);";
    ensure(kernel_lanes(kernels) == ["A", "B"], || "the scan misreads the lane of a kernel module".into())?;
    let table =
        " match isa { Isa::SsePclmul | Isa::Avx2Pclmul => &[Width::B, Width::A], Isa::Portable => &[] }";
    let dispatch = " ($w:expr, $fn_name:ident) => { match $w { Width::A => unsafe { a::$fn_name() }, \
                    Width::B => unsafe { b::$fn_name() } } };";
    let widths = format!("{WIDTHS}{table}\n}}\n{WIDTH_DISPATCH}{dispatch}\n}}\n");
    ensure(
        width_modules(Isa::Avx2Pclmul, &widths).as_deref() == Ok(&["b".to_string(), "a".to_string()][..])
            && width_modules(Isa::Portable, &widths).as_deref() == Ok(&[][..])
            && width_modules(Isa::Neon, &widths).is_err(),
        || "the scan misreads the widths of a tier".into(),
    )?;
    let modules = "submod b {\n    x\n}\npub(crate) mod b {\n    y\n}\n";
    ensure(module_body(modules, "b") == Some("\n    y") && module_body(modules, "a").is_none(), || {
        "the scan misreads a module".into()
    })
}

fn arch_sources() -> Result<Vec<Source>, String> {
    let mut sources = Vec::new();
    let mut pending = vec![String::new()];
    for _ in 0..ARCH_DIRS_MAX {
        let Some(relative) = pending.pop() else { break };
        let directory = format!("{ARCH_DIR}/{relative}");
        let entries = fs::read_dir(&directory).map_err(|e| format!("{directory}: {e}"))?;
        for entry in entries {
            let entry = entry.map_err(|e| format!("{directory}: {e}"))?;
            let name = format!("{relative}{}", entry.file_name().to_string_lossy());
            if entry.path().is_dir() {
                pending.push(format!("{name}/"));
            } else if name.ends_with(".rs") {
                let text = fs::read_to_string(entry.path()).map_err(|e| format!("{name}: {e}"))?;
                sources.push((name, text));
            }
        }
    }
    ensure(pending.is_empty(), || format!("more than {ARCH_DIRS_MAX} directories under {ARCH_DIR}"))?;
    ensure(sources.len() >= ARCH_FILES_MIN, || format!("the arch modules moved: {} found", sources.len()))?;
    sources.sort();
    Ok(sources)
}

fn source<'a>(sources: &'a [Source], name: &str) -> Result<&'a str, String> {
    let found = sources.iter().find(|(path, _)| path == name);
    found.map(|(_, text)| text.as_str()).ok_or_else(|| format!("the arch module {name} moved"))
}

fn table_is_nested() -> Result<(), String> {
    let tiers: Vec<Isa> = TIER_FEATURES.iter().map(|(isa, _)| *isa).collect();
    ensure(tiers == Isa::ALL, || format!("the feature table lists {tiers:?}, the tiers are {:?}", Isa::ALL))?;
    for pair in TIER_FEATURES.windows(2) {
        let ((weak, weak_features), (strong, strong_features)) = (pair[0], pair[1]);
        let nested = weak_features.iter().all(|feature| strong_features.contains(feature));
        ensure(nested || architecture(weak) != architecture(strong), || {
            format!("{} does not need every feature of {}", strong.name(), weak.name())
        })?;
    }
    ensure(TIER_FEATURES[0].1.is_empty(), || "the portable tier needs a feature".into())
}

fn detection_matches(isa: Isa, features: &[&str], sources: &[Source]) -> Result<(), String> {
    let name = isa.name();
    let native = architecture(isa) == std::env::consts::ARCH;
    let unknown: Vec<&str> = features.iter().copied().filter(|feature| detected(feature).is_none()).collect();
    ensure(unknown.is_empty() || !native, || format!("{name}: the sim cannot detect {unknown:?}"))?;
    let expected = features.iter().all(|feature| detected(feature) == Some(true));
    ensure(isa.is_supported() == expected, || {
        let found: Vec<&str> = features.iter().copied().filter(|f| detected(f) == Some(true)).collect();
        format!(
            "{name}: is_supported is {}, of its features {features:?} the machine has {found:?}",
            !expected
        )
    })?;
    let region = between(source(sources, "mod.rs")?, "fn is_supported(self) -> bool {", "\n    }\n")
        .ok_or("the scan lost Isa::is_supported")?;
    let variant = format!("{isa:?}");
    let bodies: Vec<&str> = arms(region, "Self")
        .into_iter()
        .filter(|(variants, _)| variants.contains(&variant.as_str()))
        .map(|(_, body)| body)
        .collect();
    ensure(bodies.len() == 1, || format!("{name}: is_supported has {} arms for it", bodies.len()))?;
    let wanted = conjunction(isa, features)?;
    let written: String = bodies[0].chars().filter(|c| !c.is_whitespace()).collect();
    let rest = written.strip_prefix('{').unwrap_or(&written).strip_prefix(wanted.as_str());
    ensure(rest.is_some_and(|rest| rest.starts_with([',', '}'])), || {
        let tested = [quoted(bodies[0], DETECTED), quoted(bodies[0], COMPILED)].concat();
        format!("{name}: is_supported tests {tested:?}, it is not the conjunction of {features:?}")
    })
}

fn gf2_module(isa: Isa, sources: &[Source]) -> Result<String, String> {
    let name = isa.name();
    let region = between(source(sources, "gf2/mod.rs")?, "macro_rules! dispatch_gf2 {", "\n}\n")
        .ok_or("the scan lost dispatch_gf2!")?;
    let variant = format!("{isa:?}");
    let mut modules = Vec::new();
    for (variants, body) in arms(region, "Isa") {
        if !variants.contains(&variant.as_str()) || body.trim_start().starts_with("unreachable!()") {
            continue;
        }
        let (head, _) = body
            .split_once("::$fn_name")
            .ok_or_else(|| format!("{name}: an arm of dispatch_gf2! calls no kernel module"))?;
        let start = head.trim_end_matches(|c: char| is_word(c) || c == ':').len();
        modules.push(head[start..].to_string());
    }
    ensure(modules.len() == 1 && !modules[0].is_empty(), || {
        format!("{name}: dispatch_gf2! runs it on {} kernel modules", modules.len())
    })?;
    Ok(modules.remove(0))
}

fn gf2_kernels(isa: Isa, sources: &[Source]) -> Result<(String, String, &str), String> {
    let name = isa.name();
    let module = gf2_module(isa, sources)?;
    let (file, inner) = match module.split_once("::") {
        Some((file, inner)) => (file, Some(inner)),
        None => (module.as_str(), None),
    };
    let file_name = format!("gf2/{file}.rs");
    let text = source(sources, &file_name)?;
    let region = match inner {
        Some(inner) => {
            module_body(text, inner).ok_or_else(|| format!("{name}: {file_name} has no module {inner}"))?
        }
        None => text,
    };
    assert!(!module.is_empty() && region.len() <= text.len());
    Ok((module, file_name, region))
}

fn lane_impl<'a>(lane: &str, sources: &'a [Source]) -> Result<(&'a str, &'a str), String> {
    assert!(!lane.is_empty() && lane.chars().all(is_word));
    let header = format!("{LANE_IMPL}{lane} {{");
    let mut found = Vec::new();
    for (name, text) in sources {
        if let Some((_, tail)) = text.split_once(&header) {
            let (body, _) =
                tail.split_once("\n}\n").ok_or_else(|| format!("{name}: the impl of {lane} has no end"))?;
            found.push((name.as_str(), body));
        }
    }
    ensure(found.len() == 1, || format!("{} implementations of Lane128 for {lane:?}", found.len()))?;
    Ok(found[0])
}

fn lane_has_carryless_mul(lane: &str, sources: &[Source]) -> Result<bool, String> {
    let (_, body) = lane_impl(lane, sources)?;
    match between(body, "const HAS_CLMUL: bool = ", ";") {
        Some("true") => Ok(true),
        Some("false") => Ok(false),
        other => Err(format!("{lane}: HAS_CLMUL reads {other:?}")),
    }
}

fn wide_lane<'a>(lane: &'a str, sources: &'a [Source]) -> Result<&'a str, String> {
    let (_, body) = lane_impl(lane, sources)?;
    let path = between(body, WIDE_LANE, ";").ok_or_else(|| format!("{lane}: the scan lost its wide lane"))?;
    let wide = path.rsplit("::").next().unwrap_or(path).trim();
    ensure(!wide.is_empty() && wide.chars().all(is_word), || {
        format!("{lane}: its wide lane reads {path:?}")
    })?;
    Ok(if wide == "Self" { lane } else { wide })
}

fn mentions(text: &str, module: &str) -> bool {
    assert!(!module.is_empty() && module.chars().all(is_word));
    let path = format!("{module}::");
    text.match_indices(&path).any(|(at, _)| !text[..at].ends_with(is_word))
}

fn lane_files<'a>(lane: &'a str, sources: &'a [Source]) -> Result<Vec<&'a str>, String> {
    let (file, body) = lane_impl(lane, sources)?;
    let wide = wide_lane(lane, sources)?;
    let (wide_file, _) = lane_impl(wide, sources)?;
    ensure(wide_lane(wide, sources)? == wide, || {
        format!("{lane}: its wide lane {wide} names a wide lane of its own")
    })?;
    let directory = file.strip_suffix(".rs").ok_or_else(|| format!("{file} is no Rust file"))?;
    let mut files = vec![file, wide_file];
    for (name, _) in sources {
        let module = name
            .strip_prefix(directory)
            .and_then(|rest| rest.strip_prefix('/'))
            .and_then(|rest| rest.strip_suffix(".rs"))
            .filter(|module| !module.is_empty() && module.chars().all(is_word));
        if module.is_some_and(|module| mentions(body, module)) {
            files.push(name.as_str());
        }
    }
    files.sort_unstable();
    files.dedup();
    assert!(files.contains(&file) && files.contains(&wide_file) && files.len() <= sources.len());
    Ok(files)
}

fn intrinsics(text: &str) -> Vec<&str> {
    let named = |word: &&str| {
        let mut letters = word.chars();
        letters.next() == Some(INTRINSIC_START)
            && letters.next().is_some_and(|letter| letter.is_ascii_lowercase())
    };
    let mut found: Vec<&str> = text.split(|c: char| !is_word(c)).filter(named).collect();
    found.sort_unstable();
    found.dedup();
    assert!(found.iter().all(|word| word.starts_with(INTRINSIC_START) && word.chars().all(is_word)));
    assert!(found.iter().all(|word| word.len() >= 2));
    found
}

fn enabled_intrinsics<'a>(
    file_name: &str,
    text: &'a str,
    enabled_here: &[&str],
) -> Result<Vec<&'a str>, String> {
    let found = intrinsics(text);
    for intrinsic in &found {
        let row = INTRINSIC_FEATURES.iter().find(|(_, names)| names.contains(intrinsic));
        let (needed, _) = row.ok_or_else(|| {
            format!("{file_name}: the sim has no feature row for the intrinsic {intrinsic}")
        })?;
        let missing: Vec<&str> =
            needed.iter().copied().filter(|feature| !is_enabled(feature, enabled_here)).collect();
        ensure(missing.is_empty(), || {
            format!("{file_name}, where {intrinsic} needs {missing:?}: its kernels enable {enabled_here:?}")
        })?;
    }
    assert!(found.is_sorted() && found.len() <= text.len());
    assert!(found.iter().all(|intrinsic| text.contains(intrinsic)));
    Ok(found)
}

fn is_enabled(feature: &str, enabled: &[&str]) -> bool {
    assert!(!feature.is_empty());
    enabled.contains(&feature)
        || IMPLIED_FEATURES.iter().any(|(weak, strong)| *weak == feature && enabled.contains(strong))
}

fn lane_intrinsics_are_enabled(isa: Isa, sources: &[Source]) -> Result<Vec<&str>, String> {
    let name = isa.name();
    let (module, file_name, region) = gf2_kernels(isa, sources)?;
    let enabled_here = enabled(&file_name, region)?;
    let lanes = kernel_lanes(region);
    ensure(lanes.len() == 1, || format!("{name}: {module} expands {} sets of gf2 kernels", lanes.len()))?;
    let mut used = Vec::new();
    for reached in lane_files(lanes[0], sources)? {
        let found = enabled_intrinsics(reached, source(sources, reached)?, &enabled_here).map_err(|e| {
            format!("{name}: its lane {} in the gf2 kernels of {module} reaches {e}", lanes[0])
        })?;
        used.extend(found);
    }
    ensure(!used.is_empty() || architecture(isa) != "x86_64", || {
        format!("{name}: the scan found no intrinsic that its lane {} reaches", lanes[0])
    })?;
    Ok(used)
}

fn intrinsic_table_is_sound() -> Result<(), String> {
    let mut names: Vec<&str> =
        INTRINSIC_FEATURES.iter().flat_map(|(_, names)| names.iter().copied()).collect();
    let count = names.len();
    names.sort_unstable();
    names.dedup();
    ensure(names.len() == count && names.iter().all(|name| name.starts_with(INTRINSIC)), || {
        "the intrinsic table lists an intrinsic twice, or a name that is no intrinsic".into()
    })?;
    let detected_by_a_tier = |feature: &str| TIER_FEATURES.iter().any(|(_, row)| row.contains(&feature));
    let unknown: Vec<&str> = INTRINSIC_FEATURES
        .iter()
        .flat_map(|(features, _)| features.iter().copied())
        .filter(|feature| {
            !detected_by_a_tier(feature) && IMPLIED_FEATURES.iter().all(|(weak, _)| weak != feature)
        })
        .collect();
    ensure(unknown.is_empty(), || format!("the intrinsic table needs {unknown:?}, which no tier detects"))?;
    ensure(IMPLIED_FEATURES.iter().all(|(weak, strong)| weak != strong && detected_by_a_tier(strong)), || {
        "an implied feature follows from a feature that no tier detects".into()
    })
}

fn lane_scans_read_examples() -> Result<(), String> {
    let lanes = "impl Lane128 for A {\n    const HAS_CLMUL: bool = true;\n    type W = b::B;\n    fn f() {\n    }\n}\n\
                 impl Lane128 for C {\n    type W = Self;\n    fn g() {\n        unsafe { c::h() }\n    }\n}\n";
    let wide =
        "impl Lane128 for B {\n    type W = Self;\n}\nfn f() { _mm512_x(_mm_y::<8>(__m128i, t_mm_z)) }\n";
    let sources = [
        ("a.rs".to_string(), lanes.to_string()),
        ("a/b.rs".to_string(), wide.to_string()),
        ("a/c.rs".to_string(), "fn h() {}\n".to_string()),
    ];
    ensure(
        wide_lane("A", &sources) == Ok("B")
            && wide_lane("B", &sources) == Ok("B")
            && wide_lane("D", &sources).is_err(),
        || "the scan misreads the wide lane of a lane".into(),
    )?;
    ensure(
        lane_files("A", &sources).as_deref() == Ok(&["a.rs", "a/b.rs"][..])
            && lane_files("C", &sources).as_deref() == Ok(&["a.rs", "a/c.rs"][..])
            && lane_files("B", &sources).as_deref() == Ok(&["a/b.rs"][..]),
        || "the scan misreads the files that a lane reaches".into(),
    )?;
    ensure(mentions("(bc::d", "bc") && !mentions("abc::d", "bc") && !mentions("bc:d", "bc"), || {
        "the scan misreads the modules that a lane names".into()
    })?;
    ensure(intrinsics(wide) == ["_mm512_x", "_mm_y"], || "the scan misreads intrinsics".into())?;
    let other_prefixes = "let (_, _a1, __m, b_c) = (_pdep_u64(a, b), _kand_mask16::<1>(c), _X, d_e_);";
    ensure(intrinsics(other_prefixes) == ["_a1", "_kand_mask16", "_pdep_u64"], || {
        "the scan misses an intrinsic that does not start with _mm".into()
    })?;
    ensure(
        enabled_intrinsics("a.rs", "_mm_xor_si128(a, b)", &["pclmulqdq"]).as_deref()
            == Ok(&["_mm_xor_si128"][..])
            && enabled_intrinsics("a.rs", "_mm_xor_si128(a, b)", &["ssse3"]).is_err()
            && enabled_intrinsics("a.rs", "_pdep_u64(a, b)", &["avx2"]).is_err(),
        || "the scan misreads the features that an intrinsic needs".into(),
    )?;
    let apart = [
        ("gf2/a.rs".to_string(), "mod b;\nmod c;\nimpl Lane128 for A {\n    type W = b::B;\n}\n".to_string()),
        ("gf2/a/b.rs".to_string(), "use super::N;\nimpl Lane128 for B {\n}\n".to_string()),
        ("gf2/a/c.rs".to_string(), "impl Lane128 for C {\n}\nfn bc() {}\n".to_string()),
    ];
    let with = |index: usize, tail: &str| {
        let mut changed = apart.clone();
        changed[index].1.push_str(tail);
        width_files_stay_apart(&changed)
    };
    ensure(
        width_files_stay_apart(&apart).is_ok()
            && with(1, "fn f() { super::c::g() }\n").is_err()
            && with(1, "fn f() { c::g() }\n").is_err()
            && with(2, "fn f() { <A as Lane128>::W::g() }\n").is_err()
            && with(2, "use super::sse;\n").is_err()
            && with(0, "fn f() { c::g() }\n").is_err()
            && with(0, "fn f() { bc::g() }\n").is_ok(),
        || "the scan misses a lane file that names another width".into(),
    )?;
    ensure(
        is_enabled("avx", &["avx2"])
            && is_enabled("sse2", &["pclmulqdq"])
            && !is_enabled("avx2", &["avx"])
            && !is_enabled("avx512f", &["avx2", "vpclmulqdq"]),
        || "the scan misreads implied features".into(),
    )?;
    intrinsic_table_is_sound()
}

fn lane_names(text: &str) -> Vec<&str> {
    let names: Vec<&str> = text
        .match_indices(LANE_IMPL)
        .map(|(at, _)| &text[at + LANE_IMPL.len()..])
        .map(|tail| &tail[..tail.len() - tail.trim_start_matches(is_word).len()])
        .filter(|name| !name.is_empty())
        .collect();
    assert!(names.len() <= text.matches(LANE_IMPL).count());
    assert!(names.iter().all(|name| name.chars().all(is_word)));
    names
}

fn stray_lane_modules(text: &str, module: &str) -> Vec<usize> {
    let bodies: Vec<std::ops::Range<usize>> = text
        .match_indices(LANE_IMPL)
        .map(|(start, _)| start..start + text[start..].find("\n}\n").unwrap_or(text.len() - start))
        .collect();
    let stray_lines: Vec<usize> = word_starts(text, module)
        .into_iter()
        .filter(|&at| !(text[at + module.len()..].starts_with(';') && text[..at].ends_with(DECLARATION)))
        .filter(|at| !bodies.iter().any(|body| body.contains(at)))
        .map(|at| line_of(text, at))
        .collect();
    assert!(stray_lines.len() <= text.matches(module).count());
    assert!(stray_lines.is_sorted());
    stray_lines
}

fn width_files_stay_apart(sources: &[Source]) -> Result<(), String> {
    for (name, text) in sources {
        let Some((family, module)) = name.strip_suffix(".rs").and_then(|path| path.rsplit_once('/')) else {
            continue;
        };
        if !family.contains('/') {
            continue;
        }
        assert!(!module.is_empty() && name.starts_with(family));
        let mut foreign: Vec<&str> = Vec::new();
        for (other, other_text) in
            sources.iter().filter(|(other, _)| other != name && other.starts_with(family))
        {
            let sibling = other.strip_prefix(family).and_then(|rest| rest.strip_prefix('/'));
            foreign.extend(
                sibling.and_then(|rest| rest.strip_suffix(".rs")).filter(|word| word.chars().all(is_word)),
            );
            foreign.extend(lane_names(other_text));
        }
        let named: Vec<&str> =
            foreign.into_iter().filter(|word| !word_starts(text, word).is_empty()).collect();
        ensure(named.is_empty(), || {
            format!(
                "{name} names {named:?} of another file of {family}: a file there holds the code of one width"
            )
        })?;
        if !name.starts_with(GF2_DIR) {
            continue;
        }
        let modules = text
            .match_indices(PARENT)
            .filter(|&(at, _)| !text[at + PARENT.len()..].starts_with(|c: char| c.is_ascii_uppercase()))
            .count();
        ensure(modules == 0, || {
            format!("{name} names {modules} modules of {family}.rs: it takes constants only")
        })?;
        let parent = format!("{family}.rs");
        let stray_lines = stray_lane_modules(source(sources, &parent)?, module);
        ensure(stray_lines.is_empty(), || {
            format!(
                "{parent} names its module {module} on lines {stray_lines:?} outside the lanes: no tier is checked for the features of that use"
            )
        })?;
    }
    Ok(())
}

fn gf2_kernel_modules_enable_the_features(sources: &[Source]) -> Result<(), String> {
    let mut regions: Vec<(String, String, usize)> = Vec::new();
    for (isa, _) in TIER_FEATURES {
        let (module, file_name, region) = gf2_kernels(isa, sources)?;
        if regions.iter().all(|(_, known, _)| *known != module) {
            regions.push((file_name, module, region.matches(ATTRIBUTE).count()));
        }
    }
    assert!(!regions.is_empty() && regions.len() <= TIER_FEATURES.len());
    for (name, text) in sources.iter().filter(|(name, _)| name.starts_with(GF2_DIR)) {
        let inside: usize =
            regions.iter().filter(|(file, _, _)| file == name).map(|&(_, _, count)| count).sum();
        let total = text.matches(ATTRIBUTE).count();
        ensure(total == inside, || {
            format!(
                "{name} holds {total} target_feature attributes, {inside} of them in the kernel modules of \
                 dispatch_gf2!: a lane and its helpers enable nothing, the tier of the kernel module is checked"
            )
        })?;
    }
    Ok(())
}

fn width_intrinsics_are_enabled(sources: &[Source]) -> Result<Vec<&str>, String> {
    let mut used = Vec::new();
    let mut modules = 0;
    for (name, text) in sources {
        if !HASH_WIDTH_DIRS.iter().any(|directory| name.starts_with(directory)) {
            continue;
        }
        let enabled_here = enabled(name, text)?;
        ensure(!enabled_here.is_empty(), || format!("{name} enables no target feature"))?;
        let found =
            enabled_intrinsics(name, text, &enabled_here).map_err(|e| format!("a width module is {e}"))?;
        ensure(!found.is_empty(), || format!("{name}: the scan found no intrinsic in a width module"))?;
        used.extend(found);
        modules += 1;
    }
    assert!(modules <= sources.len());
    ensure(modules >= HASH_WIDTH_MODULES_MIN, || {
        format!("the width modules of the hashes moved: {modules} found")
    })?;
    Ok(used)
}

fn kernels_use_enabled_intrinsics(sources: &[Source]) -> Result<(), String> {
    lane_scans_read_examples()?;
    width_files_stay_apart(sources)?;
    gf2_kernel_modules_enable_the_features(sources)?;
    let mut used = width_intrinsics_are_enabled(sources)?;
    for (isa, _) in TIER_FEATURES {
        used.extend(lane_intrinsics_are_enabled(isa, sources)?);
    }
    let unused: Vec<&str> = INTRINSIC_FEATURES
        .iter()
        .flat_map(|(_, names)| names.iter().copied())
        .filter(|name| !used.contains(name))
        .collect();
    ensure(unused.is_empty(), || {
        format!("the intrinsic table lists {unused:?}, which no gf2 lane and no width module of a hash uses")
    })
}

fn dispatch_matches(isa: Isa, features: &[&str], sources: &[Source]) -> Result<(), String> {
    let name = isa.name();
    let (module, file_name, region) = gf2_kernels(isa, sources)?;
    let extra: Vec<&str> =
        enabled(&file_name, region)?.into_iter().filter(|feature| !features.contains(feature)).collect();
    ensure(extra.is_empty(), || {
        format!(
            "{name} runs the gf2 kernels of {module}, which enable {extra:?}: the tier detects {features:?}"
        )
    })?;
    let lanes = kernel_lanes(region);
    ensure(lanes.len() == 1, || format!("{name}: {module} expands {} sets of gf2 kernels", lanes.len()))?;
    let carryless = lane_has_carryless_mul(lanes[0], sources)?;
    ensure(isa.has_carryless_mul() == carryless, || {
        format!(
            "{name}: has_carryless_mul is {}, its lane {} has HAS_CLMUL {carryless}",
            !carryless, lanes[0]
        )
    })
}

fn blake3_dispatch_matches(isa: Isa, features: &[&str], sources: &[Source]) -> Result<(), String> {
    let name = isa.name();
    for file_name in [BLAKE3_DISPATCH, BLAKE3_WIDE] {
        let enabled_here = enabled(file_name, source(sources, file_name)?)?;
        ensure(enabled_here.is_empty(), || {
            format!("{file_name} enables {enabled_here:?}: only a width module enables features")
        })?;
    }
    let directory = BLAKE3_DISPATCH.strip_suffix(".rs").ok_or("the BLAKE3 dispatch is not a Rust file")?;
    let modules = width_modules(isa, source(sources, BLAKE3_DISPATCH)?)?;
    assert!(modules.len() <= Isa::ALL.len());
    for module in &modules {
        let file_name = format!("{directory}/{module}.rs");
        let enabled_here = enabled(&file_name, source(sources, &file_name)?)?;
        ensure(!enabled_here.is_empty(), || format!("{file_name} enables no target feature"))?;
        let extra: Vec<&str> =
            enabled_here.into_iter().filter(|feature| !features.contains(feature)).collect();
        ensure(extra.is_empty(), || {
            format!(
                "{name} runs the BLAKE3 kernels of x86_64::{module}, which enable {extra:?}: \
                 the tier detects {features:?}"
            )
        })?;
    }
    Ok(())
}

fn instance_tests_its_features(
    isa: Isa,
    file_name: &str,
    enabled_here: &[&str],
    text: &str,
) -> Result<(), String> {
    let name = isa.name();
    assert!(!enabled_here.is_empty() && enabled_here.is_sorted());
    let body = between(text, AVAILABLE, "\n}\n").ok_or_else(|| format!("{file_name} lost is_available"))?;
    let tested = quoted(body, DETECTED);
    ensure(!tested.is_empty(), || format!("{name}: is_available of {file_name} tests no feature"))?;
    let written: String = body.chars().filter(|c| !c.is_whitespace()).collect();
    ensure(written == conjunction(isa, &tested)?, || {
        format!("{name}: is_available of {file_name} is not the conjunction of the tests of {tested:?}")
    })?;
    let mut sorted = tested.clone();
    sorted.sort_unstable();
    sorted.dedup();
    ensure(sorted == enabled_here, || {
        format!(
            "{name} runs the Keccak kernels of {file_name}: is_available tests {tested:?}, \
             the kernels enable {enabled_here:?}"
        )
    })
}

fn keccak_dispatch_matches(isa: Isa, features: &[&str], sources: &[Source]) -> Result<(), String> {
    let name = isa.name();
    for file_name in [KECCAK_DISPATCH, KECCAK_WIDE] {
        let enabled_here = enabled(file_name, source(sources, file_name)?)?;
        ensure(enabled_here.is_empty(), || {
            format!("{file_name} enables {enabled_here:?}: only a width module enables features")
        })?;
    }
    let directory = KECCAK_DISPATCH.strip_suffix(".rs").ok_or("the Keccak dispatch is not a Rust file")?;
    let dispatch = source(sources, KECCAK_DISPATCH)?;
    assert!(!directory.is_empty() && KECCAK_INSTANCES.len() <= Isa::ALL.len());
    let mut predicates = Vec::with_capacity(KECCAK_INSTANCES.len());
    for (predicate, _) in KECCAK_INSTANCES {
        let header = format!("fn {predicate}(isa: Isa) -> bool {{");
        predicates
            .push(between(dispatch, &header, "\n}\n").ok_or_else(|| format!("the scan lost {predicate}"))?);
    }
    let tiers = named_outside(dispatch, TIER, &predicates);
    ensure(tiers == 0, || {
        format!("{KECCAK_DISPATCH} names a tier outside its tier predicates: {tiers} uses of {TIER}")
    })?;
    for (predicate, module) in KECCAK_INSTANCES {
        calls_are_guarded(dispatch, predicate, module).map_err(|e| format!("{KECCAK_DISPATCH}: {e}"))?;
        if !predicate_holds(isa, dispatch, predicate)? {
            continue;
        }
        let file_name = format!("{directory}/{module}.rs");
        let text = source(sources, &file_name)?;
        let enabled_here = enabled(&file_name, text)?;
        ensure(!enabled_here.is_empty(), || format!("{file_name} enables no target feature"))?;
        let extra: Vec<&str> =
            enabled_here.iter().copied().filter(|feature| !features.contains(feature)).collect();
        ensure(extra.is_empty(), || {
            format!(
                "{name} runs the Keccak kernels of x86_64::{module}, which enable {extra:?}: \
                 the tier detects {features:?}"
            )
        })?;
        instance_tests_its_features(isa, &file_name, &enabled_here, text)?;
    }
    Ok(())
}

fn word_starts(text: &str, word: &str) -> Vec<usize> {
    assert!(!word.is_empty() && word.chars().all(is_word));
    let starts: Vec<usize> = text
        .match_indices(word)
        .map(|(at, _)| at)
        .filter(|&at| !text[..at].ends_with(is_word) && !text[at + word.len()..].starts_with(is_word))
        .collect();
    assert!(starts.len() <= text.matches(word).count());
    starts
}

fn stray_width_uses(text: &str, module: &str) -> Result<Vec<usize>, String> {
    let dispatch_start = text.find(WIDTH_DISPATCH).ok_or("the scan lost dispatch_width!")?;
    let dispatch_len =
        text[dispatch_start..].find("\n}\n").ok_or("the scan lost the end of dispatch_width!")?;
    let dispatch = dispatch_start..dispatch_start + dispatch_len;
    let mut stray_lines = Vec::new();
    for at in word_starts(text, module) {
        let (before, after) = (text[..at].trim_end(), &text[at + module.len()..]);
        let declared =
            after.starts_with(';') && before.strip_suffix("mod").is_some_and(|head| !head.ends_with(is_word));
        let ways = after.strip_prefix(WIDTH_MODULE_WAYS).is_some_and(|rest| !rest.starts_with(is_word));
        let dispatched = dispatch.contains(&at) && after.starts_with(WIDTH_MODULE_KERNEL);
        if !(declared || ways || dispatched) {
            stray_lines.push(text[..at].matches('\n').count() + 1);
        }
    }
    assert!(stray_lines.len() <= text.matches(module).count());
    assert!(stray_lines.is_sorted());
    Ok(stray_lines)
}

fn width_scan_reads_examples() -> Result<(), String> {
    let dispatch = " ($w:expr, $fn_name:ident) => { match $w { Width::A => unsafe { a::$fn_name() }, \
                    Width::B => unsafe { b::$fn_name() } } };";
    let kept =
        format!("mod a;\nmod b;\nconst N: usize = a::WAYS + b::WAYS;\n{WIDTH_DISPATCH}{dispatch}\n}}\n");
    let strays = |tail: &str, module: &str| stray_width_uses(&format!("{kept}{tail}"), module);
    ensure(strays("", "a") == Ok(vec![]) && strays("fn ab() {}\n", "b") == Ok(vec![]), || {
        "the scan rejects a width module that is only dispatched".into()
    })?;
    let direct = "fn f() { unsafe { a::hash_parents() } }\n";
    ensure(strays(direct, "a") == Ok(vec![6]) && strays(direct, "b") == Ok(vec![]), || {
        "the scan misses a kernel of a width module that is called beside dispatch_width!".into()
    })?;
    let hidden =
        ["use b as c;\n", "use b::*;\n", "fn f() { b::$fn_name() }\n", "const M: usize = b::WAYS_MAX;\n"];
    ensure(hidden.iter().all(|tail| strays(tail, "b") == Ok(vec![6])), || {
        "the scan misses a width module that is renamed, imported or named outside dispatch_width!".into()
    })?;
    ensure(stray_width_uses("mod a;\n", "a").is_err(), || {
        "the scan reads a file without dispatch_width!".into()
    })
}

fn stray_width_lists(text: &str) -> Vec<usize> {
    let mut stray_lines = Vec::new();
    for at in word_starts(text, WIDTHS_NAME) {
        let (before, after) = (&text[..at], &text[at + WIDTHS_NAME.len()..]);
        let defined = before.ends_with(WIDTHS_DEFINITION) && after.starts_with(WIDTHS_PARAMETER);
        if !(defined || after.starts_with(WIDTHS_CALL)) {
            stray_lines.push(line_of(text, at));
        }
    }
    assert!(stray_lines.len() <= text.matches(WIDTHS_NAME).count());
    assert!(stray_lines.is_sorted());
    stray_lines
}

fn tiers_take_their_own_widths(dispatch: &str) -> Result<(), String> {
    let example = "const fn widths(isa: Isa) -> u8 {\n    0\n}\nfn f(isa: Isa) {\n    widths(isa);\n    \
                   widths(Isa::A);\n    let all = widths;\n    my_widths(Isa::A);\n}\n";
    ensure(stray_width_lists(example) == [6, 7], || "the scan misreads a use of the table of widths".into())?;
    let table = between(dispatch, WIDTHS, "\n}\n").ok_or("the scan lost the widths of the BLAKE3 kernels")?;
    let kernels = between(dispatch, WIDTH_DISPATCH, "\n}\n").ok_or("the scan lost dispatch_width!")?;
    let stray_lines = stray_width_lists(dispatch);
    ensure(stray_lines.is_empty(), || {
        format!(
            "{BLAKE3_DISPATCH} names widths on lines {stray_lines:?} beside its definition and widths(isa): \
             a tier takes the widths of its own row"
        )
    })?;
    let widths = named_outside(dispatch, WIDTH, &[table, kernels]);
    ensure(widths == 0, || {
        format!(
            "{BLAKE3_DISPATCH} names a width {widths} times outside the table of widths and dispatch_width!"
        )
    })?;
    let tiers = named_outside(dispatch, TIER, &[table]);
    ensure(tiers == dispatch.matches(TIER_CONSTANT).count(), || {
        format!("{BLAKE3_DISPATCH} names a tier outside the table of widths: {tiers} uses of {TIER}")
    })
}

fn blake3_widths_stay_behind_dispatch(sources: &[Source]) -> Result<(), String> {
    width_scan_reads_examples()?;
    tiers_take_their_own_widths(source(sources, BLAKE3_DISPATCH)?)?;
    let modules: Vec<&str> = sources
        .iter()
        .filter_map(|(name, _)| name.strip_prefix(WIDTH_MODULES_DIR)?.strip_suffix(".rs"))
        .collect();
    ensure(!modules.is_empty(), || format!("the width modules of {WIDTH_MODULES_DIR} moved"))?;
    assert!(modules.iter().all(|module| !module.is_empty()));
    let dispatch = source(sources, BLAKE3_DISPATCH)?;
    for module in &modules {
        ensure(module.chars().all(is_word), || format!("{WIDTH_MODULES_DIR}{module}.rs is no width module"))?;
        let stray_lines = stray_width_uses(dispatch, module)?;
        ensure(stray_lines.is_empty(), || {
            format!(
                "{BLAKE3_DISPATCH} names the width module {module} beside dispatch_width! and {module}{WIDTH_MODULE_WAYS} \
                 on lines {stray_lines:?}: no tier is checked for the features of that use"
            )
        })?;
        for file_name in [BLAKE3_MOD, BLAKE3_WIDE] {
            let named = word_starts(source(sources, file_name)?, module).len();
            ensure(named == 0, || {
                format!(
                    "{file_name} names the width module {module}: only {BLAKE3_DISPATCH} dispatches to it"
                )
            })?;
        }
    }
    Ok(())
}

fn unquoted(text: &str, word: &str) -> Vec<usize> {
    let starts: Vec<usize> = word_starts(text, word)
        .into_iter()
        .filter(|&at| !(text[..at].ends_with('"') && text[at + word.len()..].starts_with('"')))
        .collect();
    assert!(starts.len() <= text.matches(word).count());
    assert!(starts.is_sorted());
    starts
}

fn stray_arch_uses(text: &str, arch: &str) -> Result<Vec<usize>, String> {
    let dispatch_start = text.find(GF2_DISPATCH).ok_or("the scan lost dispatch_gf2!")?;
    let dispatch_len =
        text[dispatch_start..].find("\n}\n").ok_or("the scan lost the end of dispatch_gf2!")?;
    let dispatch = dispatch_start..dispatch_start + dispatch_len;
    let mut stray_lines = Vec::new();
    for at in unquoted(text, arch) {
        let (before, after) = (&text[..at], &text[at + arch.len()..]);
        let declared =
            after.starts_with(';') && (before.ends_with(DECLARATION) || before.ends_with(PARENT_IMPORT));
        let scalar = before.ends_with(SCALAR_LANE) && after.starts_with("::");
        let kernel = after.strip_prefix("::").map(|rest| rest.trim_start_matches(is_word));
        let dispatched =
            dispatch.contains(&at) && kernel.is_some_and(|rest| rest.starts_with(WIDTH_MODULE_KERNEL));
        if !(declared || scalar || dispatched) {
            stray_lines.push(line_of(text, at));
        }
    }
    assert!(stray_lines.len() <= text.matches(arch).count());
    assert!(stray_lines.is_sorted());
    Ok(stray_lines)
}

fn gf2_scan_reads_examples() -> Result<(), String> {
    let kept = format!(
        "#[cfg(target_arch = \"a\")]\npub(crate) mod a;\ntype ScalarLane = a::Lane;\n{GF2_DISPATCH}\n    \
         Isa::A => unsafe {{ a::wide::$fn_name() }},\n}}\nmod f {{\n    use super::a;\n}}\n"
    );
    let strays = |tail: &str| stray_arch_uses(&format!("{kept}{tail}"), "a");
    ensure(strays("") == Ok(vec![]) && strays("fn ab() { ba::wide::f() }\n") == Ok(vec![]), || {
        "the scan rejects an architecture module that is only dispatched".into()
    })?;
    let hidden = [
        "fn f() { unsafe { a::wide::f() } }\n",
        "use super::a as b;\n",
        "use super::a::wide;\n",
        "use a::*;\n",
        "fn f() { a::$fn_name() }\n",
    ];
    ensure(hidden.iter().all(|tail| strays(tail) == Ok(vec![10])), || {
        "the scan misses a tier module of gf2 that is named beside dispatch_gf2!".into()
    })?;
    ensure(stray_arch_uses("mod a;\n", "a").is_err() && unquoted("\"a\" a \"a b\"", "a") == [4, 7], || {
        "the scan reads a file without dispatch_gf2!, or misreads a quoted name".into()
    })
}

fn gf2_tiers_stay_behind_dispatch(sources: &[Source]) -> Result<(), String> {
    gf2_scan_reads_examples()?;
    let dispatch = source(sources, GF2_MOD)?;
    let mut archs: Vec<&str> = TIER_FEATURES
        .iter()
        .filter(|(_, features)| !features.is_empty())
        .map(|(isa, _)| architecture(*isa))
        .collect();
    archs.dedup();
    assert!(!archs.is_empty() && archs.len() <= TIER_FEATURES.len());
    for arch in archs {
        let own = format!("{GF2_DIR}{arch}");
        source(sources, &format!("{own}.rs"))?;
        let stray_lines = stray_arch_uses(dispatch, arch)?;
        ensure(stray_lines.is_empty(), || {
            format!(
                "{GF2_MOD} names the module {arch} on lines {stray_lines:?} beside dispatch_gf2!, its declaration, \
                 its imports and the scalar lane: no tier is checked for the features of that use"
            )
        })?;
        let path = format!("gf2::{arch}");
        for (name, text) in sources.iter().filter(|(name, _)| name != GF2_MOD && !name.starts_with(&own)) {
            let named = if name.starts_with(GF2_DIR) {
                unquoted(text, arch).len()
            } else {
                text.matches(&path).count()
            };
            ensure(named == 0, || {
                format!(
                    "{name} names the gf2 module {arch}: only dispatch_gf2! of {GF2_MOD} reaches its kernels"
                )
            })?;
        }
    }
    Ok(())
}

fn hash_lanes_match(isa: Isa, features: &[&str]) -> Result<(), String> {
    let wanted = if features.contains(&WIDE_HASH_FEATURE) { WIDE_HASH_LANES } else { NARROW_HASH_LANES };
    assert!(wanted.is_power_of_two() && wanted <= Isa::HASH_LANES_MAX);
    let lanes = isa.hash_lanes();
    assert!(lanes.is_power_of_two() && lanes <= Isa::HASH_LANES_MAX);
    ensure(lanes == wanted, || {
        format!(
            "{} hashes {lanes} leaves at once, a tier that detects {features:?} hashes {wanted}",
            isa.name()
        )
    })
}

fn kernels_stay_inside_architectures(sources: &[Source]) -> Result<(), String> {
    for (name, text) in sources {
        let allowed: Vec<&str> = TIER_FEATURES
            .iter()
            .filter(|(isa, _)| name.split(['/', '.']).any(|part| part == architecture(*isa)))
            .flat_map(|(_, features)| features.iter().copied())
            .collect();
        let extra: Vec<&str> =
            enabled(name, text)?.into_iter().filter(|feature| !allowed.contains(feature)).collect();
        ensure(extra.is_empty(), || {
            format!("{name} enables {extra:?}, which no tier of its architecture detects")
        })?;
    }
    Ok(())
}

pub fn tier_features_are_detected() -> Result<(), String> {
    scans_read_examples()?;
    keccak_scans_read_examples()?;
    table_is_nested()?;
    let sources = arch_sources()?;
    gf2_tiers_stay_behind_dispatch(&sources)?;
    blake3_widths_stay_behind_dispatch(&sources)?;
    for (isa, features) in TIER_FEATURES {
        detection_matches(isa, features, &sources)?;
        dispatch_matches(isa, features, &sources)?;
        blake3_dispatch_matches(isa, features, &sources)?;
        keccak_dispatch_matches(isa, features, &sources)?;
        hash_lanes_match(isa, features)?;
    }
    kernels_use_enabled_intrinsics(&sources)?;
    kernels_stay_inside_architectures(&sources)
}
