use crate::report::ensure;
use std::fs;

const SOURCE_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/src");
const MODULES_MIN: usize = 20;
const TIER_DEFINITIONS: [&str; 5] = ["backend.rs", "blake3.rs", "hash.rs", "keccak.rs", "reed_solomon.rs"];
const DETECT_COUNTS: [(&str, usize); 3] = [("lib.rs", 1), ("polynomial.rs", 8), ("r1cs.rs", 1)];
const WRAPPER_MODULE: &str = "polynomial.rs";
const WASM_KERNELS: [(&str, bool); 3] =
    [("arch/gf2/wasm32.rs", true), ("arch/blake3/wasm32.rs", false), ("arch/keccak/wasm32.rs", false)];
const POINTER_TOKENS: [&str; 10] = [
    "*const",
    "*mut",
    ".add(",
    ".offset(",
    "read_unaligned",
    "write_unaligned",
    "v128_load",
    "v128_store",
    "get_unchecked",
    "from_raw_parts",
];
const UNSAFE: &str = "unsafe";
const DEFAULT_TIER_KERNELS: [&str; 20] = [
    "inner_product_slice",
    "round_coefficients_slice",
    "fold_slice",
    "eq_extend_uninit",
    "add_scaled_slice",
    "add_scaled_4_slice",
    "eval_horner_slice",
    "add_powers_slice",
    "xor_slice",
    "scale_slice",
    "scale_to_uninit",
    "encode",
    "encode_parts",
    "encode_batch",
    "evaluate_at",
    "add_transposed_queries",
    "hash_nodes",
    "hash_equal_len_batch",
    "hash_rows_range",
    "find_pow_nonce",
];

fn default_tier_calls(source: &str) -> Vec<String> {
    let mut found = Vec::new();
    for kernel in DEFAULT_TIER_KERNELS {
        let needle = format!("::{kernel}(");
        for (at, _) in source.match_indices(&needle) {
            let head = &source[..at];
            let start = head.rfind(|c: char| !(c.is_alphanumeric() || c == '_')).map_or(0, |index| index + 1);
            let owner = &head[start..];
            if head.ends_with('>') || owner.starts_with(|c: char| c.is_uppercase()) {
                found.push(format!("{owner}::{kernel}"));
            }
        }
    }
    assert!(found.iter().all(|call| call.contains("::")));
    found
}

fn module_names() -> Result<Vec<String>, String> {
    let entries = fs::read_dir(SOURCE_DIR).map_err(|e| format!("{SOURCE_DIR}: {e}"))?;
    let mut names: Vec<String> = entries
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .filter(|name| name.ends_with(".rs"))
        .collect();
    names.sort();
    let pinned = TIER_DEFINITIONS.iter().chain(DETECT_COUNTS.iter().map(|(name, _)| name));
    let missing: Vec<&str> =
        pinned.copied().filter(|name| !names.iter().any(|found| found == name)).collect();
    ensure(names.len() >= MODULES_MIN && missing.is_empty(), || {
        format!("the library modules moved: {} found, {missing:?} missing", names.len())
    })?;
    Ok(names)
}

pub fn default_tier_is_confined() -> Result<(), String> {
    let example =
        "fn f<F: Field>(a: &mut [F]) { F::fold_slice(a, a, x); kernels::fold_slice(isa, a, a, x); }";
    ensure(default_tier_calls(example) == ["F::fold_slice"], || "the scan misreads a call".into())?;
    ensure(default_tier_calls("<H as Hasher>::hash_nodes(a, b)").len() == 1, || {
        "the scan misses a qualified call".into()
    })?;
    for name in module_names()? {
        if TIER_DEFINITIONS.contains(&name.as_str()) {
            continue;
        }
        let source =
            fs::read_to_string(format!("{SOURCE_DIR}/{name}")).map_err(|e| format!("{name}: {e}"))?;
        let calls = default_tier_calls(&source);
        ensure(calls.is_empty(), || {
            format!("{name} runs kernels on the detected tier, not on its cpu: {calls:?}")
        })?;
        let allowed = DETECT_COUNTS.iter().find(|(pinned, _)| *pinned == name).map_or(0, |&(_, count)| count);
        let detects = source.matches("::detect()").count();
        ensure(detects == allowed, || format!("{name} detects the tier {detects} times, not {allowed}"))?;
        let wrappers = source.matches("polynomial::").count();
        ensure(name == WRAPPER_MODULE || wrappers == 0, || {
            format!("{name} calls {wrappers} detected-tier wrappers of the polynomial module")
        })?;
    }
    Ok(())
}

fn pointer_uses(source: &str, unsafe_allowed: bool) -> Vec<&'static str> {
    let mut found: Vec<&'static str> =
        POINTER_TOKENS.into_iter().filter(|token| source.contains(token)).collect();
    if !unsafe_allowed && source.contains(UNSAFE) {
        found.push(UNSAFE);
    }
    assert!(found.len() <= POINTER_TOKENS.len() + 1);
    assert!(unsafe_allowed || !source.contains(UNSAFE) || found.last() == Some(&UNSAFE));
    found
}

pub fn wasm_kernels_use_no_pointers() -> Result<(), String> {
    let load = "fn f(bytes: &[u8; 16]) -> v128 { unsafe { v128_load(bytes.as_ptr() as *const v128) } }";
    let safe = "fn f(a: v128, b: v128) -> v128 { i64x2_add(v128_xor(a, b), u64x2_splat(b.len() as u64)) }";
    ensure(
        pointer_uses(load, true) == ["*const", "v128_load"]
            && pointer_uses(load, false) == ["*const", "v128_load", UNSAFE]
            && pointer_uses(safe, false).is_empty(),
        || "the scan misreads a pointer".into(),
    )?;
    ensure(POINTER_TOKENS.iter().all(|token| pointer_uses(token, true) == [*token]), || {
        "the scan misses a pointer token".into()
    })?;
    for (name, unsafe_allowed) in WASM_KERNELS {
        let source =
            fs::read_to_string(format!("{SOURCE_DIR}/{name}")).map_err(|e| format!("{name}: {e}"))?;
        let found = pointer_uses(&source, unsafe_allowed);
        ensure(found.is_empty(), || {
            format!("{name} holds {found:?}: a wasm kernel reaches memory through slices and arrays only")
        })?;
    }
    Ok(())
}
