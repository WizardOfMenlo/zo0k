use crate::report::ensure;
use std::fs;

const SOURCE_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/src");
const MODULES_MIN: usize = 20;
const TIER_DEFINITIONS: [&str; 5] = ["backend.rs", "blake3.rs", "hash.rs", "keccak.rs", "reed_solomon.rs"];
const DETECT_COUNTS: [(&str, usize); 3] = [("lib.rs", 1), ("polynomial.rs", 8), ("r1cs.rs", 1)];
const WRAPPER_MODULE: &str = "polynomial.rs";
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
