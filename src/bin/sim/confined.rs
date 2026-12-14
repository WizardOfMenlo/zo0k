use crate::report::ensure;
use std::fs;

const SOURCE_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/src");
const SOURCE_DIRS_MAX: usize = 64;
const SKIPPED_DIRS: [&str; 2] = ["arch", "bin/sim"];
const MODULES_MIN: usize = 40;
const TIER_DEFINITIONS: [&str; 8] = [
    "backend.rs",
    "blake3.rs",
    "field/gf2_128.rs",
    "field/gf2_256.rs",
    "field/mod.rs",
    "hash.rs",
    "keccak.rs",
    "reed_solomon.rs",
];
const TIER_TOKENS: [&str; 4] = ["::detect()", "Isa::available", "Isa::ALL", "Cpu::all"];
const TIER_COUNTS: [(&str, [usize; 4]); 6] = [
    ("bin/zo0k/args.rs", [0, 0, 2, 0]),
    ("bin/zo0k/main.rs", [2, 1, 0, 0]),
    ("gpu/mod.rs", [1, 0, 0, 0]),
    ("lib.rs", [1, 0, 0, 0]),
    ("polynomial.rs", [8, 0, 0, 0]),
    ("r1cs.rs", [1, 0, 0, 0]),
];
const WRAPPER_MODULE: &str = "polynomial.rs";
const MARKS_CALL: &str = "main_marks(";
const MARKS_HOME: &str = "witness.rs";
const MARKS_ORDER: [&str; 3] = [
    "self.encode_with(stage, extra_row, OnDevice { gpu, kept_rows })",
    "queued.marks_with(|| sumcheck::main_marks(",
    "queued.finish()",
];
const WAIT_ORDERS: [(&str, &str, [&str; 2]); 6] = [
    ("gpu/cuda/runtime.rs", "fn release(", ["(api.synchronize)()", "(api.memory_free)(pointer)"]),
    ("gpu/cuda/runtime.rs", "fn unload(", ["(api.synchronize)()", "(api.module_unload)(loaded.module)"]),
    (
        "gpu/cuda/runtime.rs",
        "fn wait_queued(",
        ["(self.runtime.api.synchronize)()", "self.done(\"cuCtxSynchronize\", status)"],
    ),
    (
        "gpu/cuda/commit.rs",
        "fn finish(self, meter: &Meter)",
        ["session.wait_queued()?;", "if meter.corrupts() {"],
    ),
    ("gpu/cuda/commit.rs", "fn finish(self, meter: &Meter)", ["session.wait_queued()?;", "drop(quotient);"]),
    ("gpu/mod.rs", "pub struct QueuedRows {", ["queued: cuda::Queued,", "gap: Gap,"]),
];
const BODY_ENDS: [&str; 2] = ["\n    }\n", "\n}\n"];
const METAL_MODULE: &str = "gpu/metal.rs";
const METAL_LOCK: &str = "self.dispatch.lock()";
const METAL_HOLD: &str = ".hold()";
const METAL_HOLDERS: [&str; 3] = ["fn search(", "fn lease(&self)", "fn shelve("];
const METAL_POOL_TOKENS: [&str; 3] = ["parallel::", "stage_rows(", "stage_and_submit_chunk("];
const METAL_ORDERS: [(&str, [&str; 2]); 4] = [
    ("fn hold(&self)", ["let bar = parallel::bar();", METAL_LOCK]),
    ("struct Held<'a> {", ["workspace: MutexGuard<'a, Workspace>,", "_bar: parallel::Bar,"]),
    ("impl Drop for Lease<'_> {", ["drop(self.inflight.take());", "self.device.shelve("]),
    ("fn pipeline(", ["let _bar = parallel::bar();", "self.compile(kernel, \"\")"]),
];
const OPENCL_DIR: &str = "gpu/opencl/";
const OPENCL_MODULES_MIN: usize = 4;
const POOL_TOKEN: &str = "parallel::";
const ARCH_TOKENS: [&str; 7] =
    ["target_feature", "feature_detected", "core::arch", "std::arch", "x86_64::", "aarch64::", "wasm32::"];
const ARCH_COUNTS: [(&str, [usize; 7]); 1] = [("growth.rs", [0, 0, 1, 0, 0, 0, 1])];
const WASM_KERNELS: [(&str, bool); 3] =
    [("arch/gf2/wasm32.rs", true), ("arch/blake3/wasm32.rs", false), ("arch/keccak/wasm32.rs", false)];
const POINTER_TOKENS: [&str; 21] = [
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
    "ptr::",
    ".cast::<",
    ".cast()",
    ".read()",
    ".write(",
    "as_ptr",
    "as_mut_ptr",
    "_unchecked",
    "copy_nonoverlapping",
    "transmute",
    "load_extend",
];
const UNSAFE: &str = "unsafe";
const UNSAFE_FN: &str = "unsafe fn ";
const UNSAFE_BLOCK: &str = "unsafe outside the declaration of a function";
const LINT_MANIFEST: &str = "[package]\nname = \"c\"\nversion = \"0.1.0\"\nedition = \"2024\"\n";
const LINT_CASES: [LintCase; 18] = [
    (
        "listed",
        &[
            ("src/lib.rs", "#[cfg(debug_assertions)]\npub fn f() {}\n"),
            ("Cargo.toml", LINT_MANIFEST),
            ("Cargo.lock", "# generated\n"),
            ("AGENTS.md", "x\n"),
            (
                "wasm/run.mjs",
                "import { readFileSync } from 'node:fs';\nconst { WASI } = await import('node:wasi');\n",
            ),
        ],
        0,
    ),
    ("path-test", &[("src/lib.rs", "#[core::prelude::v1::test]\nfn f() {}\n")], 1),
    ("rooted-path-test", &[("src/lib.rs", "#[::core::prelude::v1::test]\nfn f() {}\n")], 1),
    ("reason", &[("src/lib.rs", "#[allow(dead_code, reason = \"free text\")]\nfn f() {}\n")], 1),
    ("quoted-table", &[("Cargo.toml", "[\"dependencies\"]\nrand = \"0.8\"\n")], 1),
    ("quoted-key", &[("Cargo.toml", "\"dependencies\" = { rand = \"0.8\" }\n")], 1),
    ("literal-table", &[("Cargo.toml", "['dev-dependencies']\nproptest = \"1\"\n")], 1),
    ("escaped-table", &[("Cargo.toml", "[\"dependenc\\u0069es\"]\n")], 1),
    ("dotted-key", &[("Cargo.toml", "target.x.dependencies.libc = \"0.2\"\n")], 1),
    ("config-comment", &[(".cargo/config", "# x\n")], 1),
    ("toolchain-comment", &[("rust-toolchain.toml", "# x\n")], 1),
    ("commonjs", &[("wasm/helper.cjs", "")], 1),
    ("python", &[("tools/gen.py", "")], 1),
    ("shell", &[("scripts/run.sh", "")], 1),
    ("hashbang", &[("wasm/run.mjs", "#! free text\n")], 1),
    ("require", &[("wasm/run.mjs", "import { createRequire } from 'node:module';\n")], 2),
    ("builtin", &[("wasm/run.mjs", "process.getBuiltinModule('node:module');\n")], 1),
    ("builtin-import", &[("wasm/run.mjs", "import { spawn } from 'node:child_process';\n")], 1),
];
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

type LintCase = (&'static str, &'static [(&'static str, &'static str)], usize);

fn is_word(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

fn default_tier_calls(source: &str) -> Vec<String> {
    let mut found = Vec::new();
    for kernel in DEFAULT_TIER_KERNELS {
        let needle = format!("::{kernel}");
        for (at, _) in source.match_indices(&needle) {
            if source[at + needle.len()..].starts_with(is_word) {
                continue;
            }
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
    let mut names = Vec::new();
    let mut pending = vec![String::new()];
    for _ in 0..SOURCE_DIRS_MAX {
        let Some(relative) = pending.pop() else { break };
        let directory = format!("{SOURCE_DIR}/{relative}");
        let entries = fs::read_dir(&directory).map_err(|e| format!("{directory}: {e}"))?;
        for entry in entries {
            let entry = entry.map_err(|e| format!("{directory}: {e}"))?;
            let name = format!("{relative}{}", entry.file_name().to_string_lossy());
            let is_dir = entry.path().is_dir();
            if is_dir && !SKIPPED_DIRS.contains(&name.as_str()) {
                pending.push(format!("{name}/"));
            } else if !is_dir && name.ends_with(".rs") {
                names.push(name);
            }
        }
    }
    ensure(pending.is_empty(), || format!("more than {SOURCE_DIRS_MAX} directories under {SOURCE_DIR}"))?;
    names.sort();
    let pinned = TIER_DEFINITIONS.iter().chain(TIER_COUNTS.iter().map(|(name, _)| name));
    let pinned = pinned.chain(ARCH_COUNTS.iter().map(|(name, _)| name));
    let missing: Vec<&str> =
        pinned.copied().filter(|name| !names.iter().any(|found| found == name)).collect();
    ensure(names.len() >= MODULES_MIN && missing.is_empty(), || {
        format!("the library modules moved: {} found, {missing:?} missing", names.len())
    })?;
    Ok(names)
}

fn body_of<'a>(source: &'a str, head: &str) -> Option<&'a str> {
    assert!(!head.is_empty());
    let start = source.find(head)?;
    if source[start + head.len()..].contains(head) {
        return None;
    }
    let rest = &source[start..];
    let end = BODY_ENDS.iter().filter_map(|token| rest.find(token)).min()?;
    assert!(end <= rest.len() && rest.starts_with(head));
    Some(&rest[..end])
}

fn stands_in_order(name: &str, source: &str, head: &str, [first, then]: [&str; 2]) -> Result<(), String> {
    assert!(!name.is_empty() && first != then);
    let body = body_of(source, head).ok_or_else(|| format!("{name} does not hold `{head}` once"))?;
    let places = [first, then].map(|token| (body.matches(token).count(), body.find(token)));
    let ordered = places.iter().all(|&(count, _)| count == 1) && places[0].1 < places[1].1;
    ensure(ordered, || {
        format!(
            "{name}: in `{head}` the token `{first}` does not stand once before `{then}`: they stand at {places:?}"
        )
    })
}

fn library_source(name: &str) -> Result<String, String> {
    assert!(name.ends_with(".rs"));
    ensure(module_names()?.iter().any(|found| found == name), || format!("{name} is not a library module"))?;
    fs::read_to_string(format!("{SOURCE_DIR}/{name}")).map_err(|e| format!("{name}: {e}"))
}

pub fn device_waits_before_it_frees() -> Result<(), String> {
    for (name, head, order) in WAIT_ORDERS {
        stands_in_order(name, &library_source(name)?, head, order)?;
    }
    assert!(WAIT_ORDERS.iter().all(|(_, head, order)| !head.is_empty() && order[0] != order[1]));
    assert!(BODY_ENDS.iter().all(|token| token.ends_with("}\n")));
    Ok(())
}

pub fn metal_lock_bars_the_pool() -> Result<(), String> {
    let name = METAL_MODULE;
    let source = library_source(name)?;
    for (head, order) in METAL_ORDERS {
        stands_in_order(name, &source, head, order)?;
    }
    let locks = source.matches(METAL_LOCK).count();
    ensure(locks == 1, || {
        format!("{name} takes the lock of the device in {locks} places: only `hold` takes it, under a bar")
    })?;
    let mut holds = 0;
    for head in METAL_HOLDERS {
        let body = body_of(&source, head).ok_or_else(|| format!("{name} does not hold `{head}` once"))?;
        let found = body.matches(METAL_HOLD).count();
        let pooled: Vec<&str> = METAL_POOL_TOKENS.into_iter().filter(|token| body.contains(token)).collect();
        ensure(found == 1 && pooled.is_empty(), || {
            format!(
                "{name}: `{head}` holds the lock of the device {found} times and names {pooled:?}: a holder takes it once and names neither the thread pool nor the staging"
            )
        })?;
        holds += found;
    }
    let all = source.matches(METAL_HOLD).count();
    ensure(holds == all, || {
        format!("{name} holds the lock of the device in {all} places, {holds} of them in {METAL_HOLDERS:?}")
    })?;
    assert!(METAL_ORDERS[0].1[1] == METAL_LOCK && holds == METAL_HOLDERS.len());
    Ok(())
}

pub fn marks_wait_for_the_copy() -> Result<(), String> {
    let mut calls = 0;
    for name in module_names()? {
        let source =
            fs::read_to_string(format!("{SOURCE_DIR}/{name}")).map_err(|e| format!("{name}: {e}"))?;
        let found = source.matches(MARKS_CALL).count();
        ensure(found == 0 || name == MARKS_HOME, || {
            format!(
                "{name} computes the marks of the main rows: only a device commit that keeps the rows does"
            )
        })?;
        calls += found;
        if name != MARKS_HOME {
            continue;
        }
        let places = MARKS_ORDER.map(|token| (source.matches(token).count(), source.find(token)));
        let once = places.iter().all(|&(count, _)| count == 1);
        ensure(once && places.is_sorted_by_key(|&(_, at)| at), || {
            format!(
                "{name} does not compute the marks once, between the two steps of the device commit: {MARKS_ORDER:?} stand at {places:?}"
            )
        })?;
    }
    assert!(MARKS_ORDER[1].ends_with(MARKS_CALL));
    ensure(calls == 1, || format!("the library computes the marks of the main rows in {calls} places"))
}

pub fn opencl_names_no_pool() -> Result<(), String> {
    let names: Vec<String> =
        module_names()?.into_iter().filter(|name| name.starts_with(OPENCL_DIR)).collect();
    ensure(names.len() >= OPENCL_MODULES_MIN, || {
        format!(
            "{} modules stand under {OPENCL_DIR}, at least {OPENCL_MODULES_MIN} are expected",
            names.len()
        )
    })?;
    for name in &names {
        let source =
            fs::read_to_string(format!("{SOURCE_DIR}/{name}")).map_err(|e| format!("{name}: {e}"))?;
        let found = source.matches(POOL_TOKEN).count();
        ensure(found == 0, || {
            format!(
                "{name} names the thread pool {found} times: the opencl backend holds its lock without a bar and stays out of the pool"
            )
        })?;
    }
    assert!(OPENCL_DIR.ends_with('/') && METAL_POOL_TOKENS.contains(&POOL_TOKEN));
    assert!(names.iter().all(|name| name.ends_with(".rs")));
    Ok(())
}

fn token_counts<const N: usize>(source: &str, tokens: [&str; N]) -> [usize; N] {
    assert!(tokens.iter().all(|token| !token.is_empty()));
    let counts = tokens.map(|token| source.matches(token).count());
    assert!(counts.iter().all(|&count| count <= source.len()));
    counts
}

fn pinned_counts<const N: usize>(name: &str, pins: &[(&str, [usize; N])]) -> [usize; N] {
    assert!(!name.is_empty() && pins.iter().filter(|(pinned, _)| *pinned == name).count() <= 1);
    pins.iter().find(|(pinned, _)| *pinned == name).map_or([0; N], |&(_, counts)| counts)
}

pub fn default_tier_is_confined() -> Result<(), String> {
    let example =
        "fn f<F: Field>(a: &mut [F]) { F::fold_slice(a, a, x); kernels::fold_slice(isa, a, a, x); }";
    ensure(default_tier_calls(example) == ["F::fold_slice"], || "the scan misreads a call".into())?;
    ensure(default_tier_calls("<H as Hasher>::hash_nodes(a, b)").len() == 1, || {
        "the scan misses a qualified call".into()
    })?;
    let values =
        "let f: fn(&mut [F], F) = F::scale_slice; let g = <F as Field>::xor_slice; F::encode_all(a);";
    ensure(default_tier_calls(values) == ["::xor_slice", "F::scale_slice"], || {
        "the scan misses a kernel that is taken as a function value".into()
    })?;
    let tiers =
        "let a = Isa::available().last(); for isa in Isa::ALL {} Cpu::all(); Cpu::detect(); Isa::detect()";
    ensure(token_counts(tiers, TIER_TOKENS) == [2, 1, 1, 1], || {
        "the scan miscounts the tiers a module names".into()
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
        let (found, allowed) = (token_counts(&source, TIER_TOKENS), pinned_counts(&name, &TIER_COUNTS));
        ensure(found == allowed, || {
            format!(
                "{name} names {TIER_TOKENS:?} {found:?} times, not {allowed:?}: its kernels run on its cpu"
            )
        })?;
        let wrappers = source.matches("polynomial::").count();
        ensure(name == WRAPPER_MODULE || wrappers == 0, || {
            format!("{name} calls {wrappers} detected-tier wrappers of the polynomial module")
        })?;
    }
    Ok(())
}

pub fn target_features_stay_in_arch() -> Result<(), String> {
    let example =
        "#[target_feature(enable = \"avx2\")] unsafe fn f() { core::arch::x86_64::_mm256_zeroall() }";
    ensure(token_counts(example, ARCH_TOKENS) == [1, 0, 1, 0, 1, 0, 0], || {
        "the scan misreads a target feature".into()
    })?;
    ensure(
        ARCH_TOKENS.iter().all(|token| token_counts(token, ARCH_TOKENS).iter().sum::<usize>() == 1),
        || "the scan misses a token of the architecture modules".into(),
    )?;
    let names = module_names()?;
    assert!(names.len() >= MODULES_MIN && names.is_sorted());
    for name in names {
        let source =
            fs::read_to_string(format!("{SOURCE_DIR}/{name}")).map_err(|e| format!("{name}: {e}"))?;
        let (found, allowed) = (token_counts(&source, ARCH_TOKENS), pinned_counts(&name, &ARCH_COUNTS));
        ensure(found == allowed, || {
            format!(
                "{name} names {ARCH_TOKENS:?} {found:?} times, not {allowed:?}: target features and the \
                 intrinsics of an architecture stay in src/arch, where the sim checks them against the tiers"
            )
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
    if unsafe_allowed && source.matches(UNSAFE).count() != source.matches(UNSAFE_FN).count() {
        found.push(UNSAFE_BLOCK);
    }
    assert!(found.len() <= POINTER_TOKENS.len() + 1);
    assert!(unsafe_allowed || !source.contains(UNSAFE) || found.last() == Some(&UNSAFE));
    found
}

pub fn wasm_kernels_use_no_pointers() -> Result<(), String> {
    let load = "fn f(bytes: &[u8; 16]) -> v128 { unsafe { v128_load(bytes.as_ptr() as *const v128) } }";
    let safe = "fn f(a: v128, b: v128) -> v128 { i64x2_add(v128_xor(a, b), u64x2_splat(b.len() as u64)) }";
    ensure(
        pointer_uses(load, true) == ["*const", "v128_load", "as_ptr", UNSAFE_BLOCK]
            && pointer_uses(load, false) == ["*const", "v128_load", "as_ptr", UNSAFE]
            && pointer_uses(safe, false).is_empty(),
        || "the scan misreads a pointer".into(),
    )?;
    let read = "unsafe fn f(a: u128) -> v128 { unsafe { std::ptr::from_ref(&a).cast::<v128>().read() } }";
    let declared = "unsafe fn f(a: v128) -> v128 { a }";
    ensure(
        pointer_uses(read, true) == ["ptr::", ".cast::<", ".read()", UNSAFE_BLOCK]
            && pointer_uses(declared, true).is_empty()
            && pointer_uses(declared, false) == [UNSAFE],
        || "the scan misses a pointer that is read without a load".into(),
    )?;
    ensure(POINTER_TOKENS.iter().all(|token| pointer_uses(token, true).contains(token)), || {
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
pub fn lint_rejects_spellings() -> Result<(), String> {
    let current = std::env::current_exe().map_err(|e| format!("no current executable: {e}"))?;
    let lint = current.with_file_name(format!("lint{}", std::env::consts::EXE_SUFFIX));
    ensure(lint.is_file(), || {
        format!("{} is missing: build it with cargo build --release --bins", lint.display())
    })?;
    assert!(LINT_CASES.iter().all(|(name, files, _)| !name.is_empty() && !files.is_empty()));
    assert!(LINT_CASES.iter().any(|&(_, _, findings)| findings == 0));
    let scratch = crate::cli::Scratch::new("lint");
    for (name, files, findings) in LINT_CASES {
        let root = scratch.0.join(name);
        for (file, text) in files {
            let path = root.join(file);
            let directory = path.parent().ok_or("a file without a directory")?;
            fs::create_dir_all(directory).map_err(|e| format!("{}: {e}", directory.display()))?;
            fs::write(&path, text).map_err(|e| format!("{}: {e}", path.display()))?;
        }
        let output = std::process::Command::new(&lint)
            .arg(&root)
            .output()
            .map_err(|e| format!("cannot run {}: {e}", lint.display()))?;
        let printed = String::from_utf8_lossy(&output.stdout);
        let code = output.status.code();
        ensure(code == Some(i32::from(findings > 0)) && printed.lines().count() == findings, || {
            let printed = printed.replace('\n', "; ");
            format!(
                "lint exits with {code:?} on the root {name} and prints {printed:?}, not {findings} findings"
            )
        })?;
    }
    Ok(())
}
