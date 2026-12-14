use crate::cli::{Scratch, document, paper_outputs_match};
use crate::report::{ensure, guarded};
use std::ffi::OsString;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Output, Stdio};
use std::time::{Duration, Instant};
use zo0k::arch::Isa;
use zo0k::parallel::THREADS_WASM_MAX;

const ROOT: &str = env!("CARGO_MANIFEST_DIR");
const RUNNER: &str = "wasm/run.mjs";
const REPRO: &str = "./check.sh wasm";
const NODE_VARIABLE: &str = "ZO0K_NODE";
const NODE_VERSION_MIN: (u32, u32) = (24, 4);
const GUEST_WORK: &str = "/work";
const OVERFLOW_DIRECTORY: &str = "wasm-overflow";
const OVERFLOW_FRESH_SEEDS: usize = 50;
const SIM_SECONDS_MAX: u64 = 3600;
const CLI_SECONDS_MAX: u64 = 300;
const ADDRESS_SPACE_SECONDS_MAX: u64 = 10;
const ADDRESS_SPACE_TEXT: &str = "the prover needs more memory than this target can address";
const POLL: Duration = Duration::from_millis(5);
const TIERS: &str = "isa wasm32-simd128 of 2 tiers";
const ISAS: [Isa; 2] = [Isa::Portable, Isa::WasmSimd128];
const SKIPS_ALLOWED: [&str; 1] = ["threads_panics_propagate"];
const BENCH_SMALL: [&str; 7] = ["bench", "--num-variables", "8", "--security", "30", "--repeats", "1"];
const STDERR_LINES_SHOWN: usize = 3;
const FLIPPED_BYTE: usize = 100;
const THREADS_ASKED: usize = 4;
const PROOF_SEED: &str = "0x5";
const PROOF_NUM_VARIABLES: &str = "12";
const FIELDS: [&str; 2] = ["gf2_128", "gf2_256"];
const HASHES: [&str; 2] = ["blake3", "keccak256"];
const GROWTH_RUNS: usize = 8;
const GROWTH_VERDICT: &str = "sim PASS: growth, ";
const EXIT_TRAP: i32 = 134;
const TRAP_MARKS: [&str; 2] = ["panicked", "run.mjs:"];
const TRAP_REPORT: &str = ": RuntimeError: ";
const INVALID_PROOF: &str = "error: invalid proof";
const TOO_SHORT: &str = "error: invalid proof: the proof is too short";
const UNKNOWN_KEY: &str = "error: unknown field `extra`";
const EMPTY_DOCUMENT: &str = "error: EOF while parsing";
const BOGUS_ISA: &str = "error: invalid value 'bogus'";
const LATER_STAGE_FILE: &str = "later-stage.json";
const LATER_STAGE_PARAMETERS: &str = "{\"num_variables\":12,\"stages\":[{\"folding\":2,\"domain_size\":4096,\"queries\":3},{\"folding\":10,\"domain_size\":131072,\"queries\":3}],\"security_bits\":1,\"pow_bits\":0,\"johnson_slack\":0.02}";
const WIDE_OPENING_FOLDING: u64 = 24;
const WIDE_OPENING_PATH_DIGESTS: u64 = 12;
const WIDE_OPENING_PROOF_BYTES: u64 = 536_873_056;
const WIDE_OPENING_ERROR: &str = "error: invalid proof: an opening does not match its commitment";
const NUM_VARIABLES_32_BIT_MAX: usize = 31;
const RANGE_COMMANDS: [&[&str]; 3] = [&["bench", "--repeats", "1"], &["analyze"], &["search"]];

#[derive(Clone, Copy)]
struct Target {
    triple: &'static str,
    threads_limit: usize,
    skips_required: &'static [&'static str],
}

const WASIP1: Target = Target {
    triple: "wasm32-wasip1",
    threads_limit: 1,
    skips_required: &[
        "isa_kernels_stay_in_bounds",
        "parallel_bar_pool",
        "protocol_concurrent_provers",
        "sim_isa_flag_children",
        "single_thread_scope",
    ],
};
const WASIP1_THREADS: Target = Target {
    triple: "wasm32-wasip1-threads",
    threads_limit: THREADS_WASM_MAX,
    skips_required: &[
        "isa_kernels_stay_in_bounds",
        "parallel_bar_panics",
        "sim_isa_flag_children",
        "single_thread_scope_panics",
    ],
};
const TARGETS: [Target; 2] = [WASIP1, WASIP1_THREADS];

type Check = (&'static str, fn(&Driver) -> Result<String, String>);
type ProofRun<'a> = (&'a Target, &'a [&'a str], &'a [&'a str], &'a str, usize);
type LintCase<'a> = (&'a str, &'a [(&'a str, &'a str)], i32);

const ARTIFACT_CHECK: Check = ("wasm_artifacts_are_fresh", artifacts_are_fresh);
const SIM_CHECKS: [Check; 3] = [
    ("wasm_sim_wasip1", sim_wasip1),
    ("wasm_sim_wasip1_threads", sim_wasip1_threads),
    ("wasm_sim_overflow_checks", sim_overflow_checks),
];
const CLI_CHECKS: [Check; 11] = [
    ("wasm_runner_reports_traps", runner_reports_traps),
    ("wasm_cli_round_trip", cli_round_trip),
    ("wasm_cli_wide_opening", cli_wide_opening),
    ("wasm_cli_proofs_match_native", cli_proofs_match_native),
    ("wasm_cli_threads", cli_threads),
    ("wasm_threads_follow_memory_growth", threads_follow_memory_growth),
    ("wasm_cli_isa_flag", cli_isa_flag),
    ("wasm_cli_address_space", cli_address_space),
    ("wasm_cli_num_variables_range", cli_num_variables_range),
    ("wasm_cli_paper_and_search", cli_paper_and_search),
    ("wasm_runner_is_linted", runner_is_linted),
];

struct Driver {
    node: Result<OsString, String>,
    node_version: String,
    root: PathBuf,
    binaries: PathBuf,
    artifacts: PathBuf,
    fresh: usize,
}

fn drain(mut pipe: impl Read) -> Result<Vec<u8>, String> {
    let mut bytes = Vec::new();
    pipe.read_to_end(&mut bytes).map_err(|e| format!("cannot read the output of a child: {e}"))?;
    Ok(bytes)
}

fn wait_bounded(child: &mut std::process::Child, seconds_max: u64) -> Result<Option<ExitStatus>, String> {
    let deadline = Instant::now() + Duration::from_secs(seconds_max);
    let polls_max = seconds_max * 1000 / POLL.as_millis() as u64;
    assert!(polls_max >= 1);
    for _ in 0..polls_max {
        let status = child.try_wait().map_err(|e| e.to_string())?;
        if status.is_some() || Instant::now() >= deadline {
            return Ok(status);
        }
        std::thread::sleep(POLL);
    }
    Ok(None)
}

fn run_bounded(mut command: Command, seconds_max: u64) -> Result<Output, String> {
    assert!((1..=SIM_SECONDS_MAX).contains(&seconds_max));
    let shown = format!("{command:?}");
    command.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = command.spawn().map_err(|e| format!("cannot run {shown}: {e}"))?;
    let (stdout, stderr) = (child.stdout.take(), child.stderr.take());
    let (stdout, stderr) = (stdout.expect("a piped stdout"), stderr.expect("a piped stderr"));
    std::thread::scope(|scope| {
        let (stdout, stderr) = (scope.spawn(|| drain(stdout)), scope.spawn(|| drain(stderr)));
        let mut waited = wait_bounded(&mut child, seconds_max);
        if !matches!(waited, Ok(Some(_))) {
            let reaped = child.kill().and_then(|()| child.wait()).map_err(|e| e.to_string());
            waited = waited.and_then(|status| reaped.map(|_| status));
        }
        let panicked = || Err("a reader of the child panicked".to_string());
        let stdout = stdout.join().unwrap_or_else(|_| panicked())?;
        let stderr = stderr.join().unwrap_or_else(|_| panicked())?;
        match waited {
            Ok(Some(status)) => Ok(Output { status, stdout, stderr }),
            Ok(None) => Err(format!("{shown} runs beyond {seconds_max} s")),
            Err(error) => Err(format!("cannot wait for {shown}: {error}")),
        }
    })
}

fn find_node() -> Result<(OsString, String), String> {
    let program = std::env::var_os(NODE_VARIABLE).unwrap_or_else(|| "node".into());
    let (major_min, minor_min) = NODE_VERSION_MIN;
    let hint = format!("put node {major_min}.{minor_min} or newer on PATH or name it in {NODE_VARIABLE}");
    let mut command = Command::new(&program);
    command.arg("--version");
    let output = run_bounded(command, CLI_SECONDS_MAX).map_err(|e| format!("{e}: {hint}"))?;
    let version = String::from_utf8_lossy(&output.stdout).trim().to_string();
    let mut numbers = version.trim_start_matches('v').split('.').map(|part| part.parse::<u32>().ok());
    let found = numbers.next().flatten().zip(numbers.next().flatten());
    let recent = output.status.success() && found.is_some_and(|found| found >= NODE_VERSION_MIN);
    ensure(recent, || format!("{} --version prints {version:?}: {hint}", program.to_string_lossy()))?;
    assert!(!version.is_empty());
    Ok((program, version))
}

fn exits(output: Output, code: i32, shown: &str) -> Result<Output, String> {
    assert!(!shown.is_empty());
    let stderr = String::from_utf8_lossy(&output.stderr).replace('\n', " ");
    ensure(output.status.code() == Some(code), || {
        format!("{shown} exits with {:?}, not with {code}: {stderr}", output.status.code())
    })?;
    Ok(output)
}

fn refuses(output: &Output, text: &str, shown: &str) -> Result<(), String> {
    assert!(!text.is_empty() && !shown.is_empty());
    assert!(TRAP_MARKS.iter().all(|mark| !text.contains(mark)));
    let stderr = String::from_utf8_lossy(&output.stderr);
    let trapped = TRAP_MARKS.iter().any(|mark| stderr.contains(mark));
    ensure(stderr.contains(text) && !trapped, || {
        let lines: Vec<&str> = stderr.lines().take(STDERR_LINES_SHOWN).collect();
        format!("{shown} must print {text:?} and must not trap: it prints {:?}", lines.join(" "))
    })
}

impl Driver {
    fn new(fresh: usize) -> Result<Self, String> {
        let root = fs::canonicalize(ROOT).map_err(|e| format!("{ROOT}: {e}"))?;
        let executable = std::env::current_exe().map_err(|e| format!("no current executable: {e}"))?;
        let binaries = executable.parent().ok_or("the executable has no directory")?.to_path_buf();
        let artifacts = binaries.parent().ok_or("the executable is not in a target directory")?.to_path_buf();
        let (node, node_version) = match find_node() {
            Ok((program, version)) => (Ok(program), version),
            Err(error) => (Err(error), "missing".to_string()),
        };
        assert!(root.is_absolute() && artifacts.is_absolute());
        assert!(node.is_ok() || node_version == "missing");
        Ok(Self { node, node_version, root, binaries, artifacts, fresh })
    }

    fn module(&self, target: &Target, name: &str) -> PathBuf {
        assert!(name == "sim" || name == "zo0k");
        self.artifacts.join(target.triple).join("release").join(format!("{name}.wasm"))
    }

    fn overflow_sim(&self) -> PathBuf {
        self.artifacts.join(OVERFLOW_DIRECTORY).join(WASIP1.triple).join("release").join("sim.wasm")
    }

    fn wasm(&self, module: &Path, preopens: &[(&Path, &str)], arguments: &[&str]) -> Result<Command, String> {
        let node = self.node.clone()?;
        let runner = self.root.join(RUNNER);
        ensure(runner.is_file(), || format!("{} is missing", runner.display()))?;
        ensure(module.is_file(), || format!("{} is missing: build it with {REPRO}", module.display()))?;
        let mut command = Command::new(node);
        command.arg(runner);
        for (host, guest) in preopens {
            let host = host.to_str().filter(|host| !host.contains("::"));
            let host = host.ok_or_else(|| format!("the runner cannot preopen a directory for {guest}"))?;
            command.arg("--dir").arg(format!("{host}::{guest}"));
        }
        command.arg(module).args(arguments);
        assert!(command.get_args().count() == 2 + 2 * preopens.len() + arguments.len());
        Ok(command)
    }

    fn cli(
        &self,
        target: &Target,
        scratch: &Scratch,
        arguments: &[&str],
        code: i32,
    ) -> Result<Output, String> {
        let preopens = [(scratch.0.as_path(), GUEST_WORK)];
        let command = self.wasm(&self.module(target, "zo0k"), &preopens, arguments)?;
        let shown = format!("{} zo0k.wasm {}", target.triple, arguments.join(" "));
        exits(run_bounded(command, CLI_SECONDS_MAX)?, code, &shown)
    }

    fn native(&self, binary: &str, arguments: &[&str], code: i32) -> Result<Output, String> {
        let path = self.binaries.join(format!("{binary}{}", std::env::consts::EXE_SUFFIX));
        ensure(path.is_file(), || {
            format!("{} is missing: build it with cargo build --release --bins", path.display())
        })?;
        let mut command = Command::new(path);
        command.args(arguments);
        exits(run_bounded(command, CLI_SECONDS_MAX)?, code, &format!("{binary} {}", arguments.join(" ")))
    }

    fn sim_passes(&self, module: &Path, target: &Target, fresh: usize) -> Result<String, String> {
        let count = fresh.to_string();
        let physical = self.root.to_str().ok_or("the root is not UTF-8")?;
        let mut preopens = vec![(Path::new(ROOT), ROOT)];
        if physical != ROOT {
            preopens.push((self.root.as_path(), physical));
        }
        let command = self.wasm(module, &preopens, &["--fresh", &count])?;
        let output = run_bounded(command, SIM_SECONDS_MAX)?;
        let printed = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        let failure = printed.lines().find(|line| line.starts_with("FAIL"));
        ensure(output.status.code() == Some(0) && failure.is_none(), || {
            let aborted: Vec<&str> = stderr.lines().take(STDERR_LINES_SHOWN).collect();
            let cause = failure.map_or_else(|| aborted.join(" "), str::to_string);
            format!("{} exits with {:?}: {cause}", module.display(), output.status.code())
        })?;
        let (one_offs, (corpus, recorded)) = (one_offs_expected(), corpus_expected()?);
        verdict_matches(&printed, one_offs, corpus, fresh)?;
        corpus_skips_match(&printed, corpus, recorded)?;
        let skipped = limits_match(&printed, target)?;
        Ok(format!(
            "one-offs {one_offs}, corpus {corpus} of {recorded}, fresh {fresh}, threads {}, skipped {skipped}",
            target.threads_limit
        ))
    }
}

fn one_offs_expected() -> usize {
    let checks = crate::one_off_checks();
    let count = checks.iter().filter(|(name, _)| !name.starts_with("cli_")).count();
    assert!(count >= 1 && count <= checks.len());
    count
}

fn corpus_counts(text: &str) -> (usize, usize) {
    let (mut replayed, mut recorded) = (0, 0);
    for line in text.lines().map(str::trim).filter(|line| !line.is_empty() && !line.starts_with('#')) {
        let tag = line.split_whitespace().nth(2).and_then(|token| token.strip_prefix("isa="));
        replayed += usize::from(tag.is_none_or(|name| ISAS.iter().any(|isa| isa.name() == name)));
        recorded += 1;
    }
    assert!(replayed <= recorded && recorded <= text.lines().count());
    (replayed, recorded)
}

fn corpus_expected() -> Result<(usize, usize), String> {
    let file = crate::SEEDS_FILE;
    let (replayed, recorded) = corpus_counts(&fs::read_to_string(file).map_err(|e| format!("{file}: {e}"))?);
    ensure(replayed >= 1, || format!("none of the {recorded} seeds of {file} runs on a wasm tier"))?;
    Ok((replayed, recorded))
}

fn verdict_matches(printed: &str, one_offs: usize, corpus: usize, fresh: usize) -> Result<(), String> {
    assert!(one_offs >= 1 && corpus >= 1);
    let verdict = printed.lines().last().unwrap_or("");
    let head = format!(
        "sim PASS: one-offs {one_offs}/{one_offs}, corpus {corpus}/{corpus}, fresh {fresh}/{fresh} (seeds "
    );
    let tail = format!(", {TIERS}, no gpu");
    ensure(verdict.starts_with(&head) && verdict.ends_with(&tail), || {
        format!("the verdict is {verdict:?}: it does not start with {head:?} and end with {tail:?}")
    })
}

fn corpus_skips_match(printed: &str, corpus: usize, recorded: usize) -> Result<(), String> {
    assert!(corpus <= recorded);
    let line = printed.lines().find(|line| line.starts_with("sim corpus:"));
    let expected = (recorded > corpus).then(|| {
        format!("sim corpus: skipped {} of {recorded} seeds, this machine lacks their isa", recorded - corpus)
    });
    ensure(line == expected.as_deref(), || {
        format!("the sim reports its corpus as {line:?}, and {corpus} of {recorded} seeds run on a wasm tier")
    })
}

fn limits_match(printed: &str, target: &Target) -> Result<usize, String> {
    let limits = printed.lines().find_map(|line| line.strip_prefix("sim limits: threads "));
    let limits = limits.ok_or("the sim prints no limits")?;
    let parts =
        limits.split_once("; skipped ").and_then(|(threads, rest)| Some((threads, rest.split_once(':')?)));
    let (threads, (count, names)) = parts.ok_or_else(|| format!("the limits are {limits:?}"))?;
    let names: Vec<&str> = names.split_whitespace().collect();
    ensure(threads == target.threads_limit.to_string() && count == names.len().to_string(), || {
        format!("{} starts {} threads, and its limits are {limits:?}", target.triple, target.threads_limit)
    })?;
    let missing: Vec<&str> =
        target.skips_required.iter().copied().filter(|name| !names.contains(name)).collect();
    let allowed = |name: &&str| target.skips_required.contains(name) || SKIPS_ALLOWED.contains(name);
    let stray: Vec<&str> = names.iter().copied().filter(|name| !allowed(name)).collect();
    assert!(missing.len() <= target.skips_required.len() && stray.len() <= names.len());
    ensure(missing.is_empty() && stray.is_empty(), || {
        format!("{} skips {names:?}: it must skip {missing:?} and may not skip {stray:?}", target.triple)
    })?;
    Ok(names.len())
}

fn dependencies(listing: &str) -> Vec<PathBuf> {
    let sources = listing.lines().next().and_then(|line| line.split_once(": ")).map_or("", |rule| rule.1);
    let paths: Vec<PathBuf> = sources
        .replace("\\ ", "\0")
        .split(' ')
        .filter(|path| !path.is_empty())
        .map(|path| PathBuf::from(path.replace('\0', " ")))
        .collect();
    assert!(paths.len() <= sources.len());
    paths
}

fn fresh_sources(artifact: &Path) -> Result<usize, String> {
    let modified = |path: &Path| {
        fs::metadata(path).and_then(|m| m.modified()).map_err(|e| format!("{}: {e}", path.display()))
    };
    let built = modified(artifact).map_err(|e| format!("{e}: build it with {REPRO}"))?;
    let listing = artifact.with_extension("d");
    let text = fs::read_to_string(&listing).map_err(|e| format!("{}: {e}", listing.display()))?;
    let sources = dependencies(&text);
    ensure(!sources.is_empty(), || format!("{} lists no source", listing.display()))?;
    for source in &sources {
        let fresh = modified(source).is_ok_and(|changed| changed <= built);
        ensure(fresh, || {
            format!("{} is older than {}: rebuild it with {REPRO}", artifact.display(), source.display())
        })?;
    }
    Ok(sources.len())
}

fn artifacts_are_fresh(driver: &Driver) -> Result<String, String> {
    let mut artifacts: Vec<PathBuf> =
        TARGETS.iter().flat_map(|target| ["sim", "zo0k"].map(|name| driver.module(target, name))).collect();
    artifacts.push(driver.overflow_sim());
    assert!(artifacts.len() == 2 * TARGETS.len() + 1);
    let mut sources = 0;
    for artifact in &artifacts {
        sources += fresh_sources(artifact)?;
    }
    Ok(format!("{} artifacts are as new as the {sources} sources they list", artifacts.len()))
}

fn sim_wasip1(driver: &Driver) -> Result<String, String> {
    driver.sim_passes(&driver.module(&WASIP1, "sim"), &WASIP1, driver.fresh)
}

fn sim_wasip1_threads(driver: &Driver) -> Result<String, String> {
    driver.sim_passes(&driver.module(&WASIP1_THREADS, "sim"), &WASIP1_THREADS, driver.fresh)
}

fn sim_overflow_checks(driver: &Driver) -> Result<String, String> {
    driver.sim_passes(&driver.overflow_sim(), &WASIP1, driver.fresh.min(OVERFLOW_FRESH_SEEDS))
}

fn scratch_directory(name: &str) -> Result<Scratch, String> {
    let scratch = Scratch::new(name);
    fs::create_dir(&scratch.0).map_err(|e| format!("{}: {e}", scratch.0.display()))?;
    assert!(scratch.0.is_dir());
    Ok(scratch)
}

fn round_trip(driver: &Driver, target: &Target, scratch: &Scratch) -> Result<(), String> {
    let (proved, given) = (format!("{}-proved", target.triple), format!("{}-given", target.triple));
    let (proved_guest, given_guest) = (format!("{GUEST_WORK}/{proved}"), format!("{GUEST_WORK}/{given}"));
    let (proved_host, given_host) = (scratch.0.join(&proved), scratch.0.join(&given));
    let host = |path: &Path| path.to_str().map(str::to_string).ok_or("non-UTF-8 path");
    driver.cli(target, scratch, &[&BENCH_SMALL[..], &["--out", &proved_guest]].concat(), 0)?;
    driver.native("zo0k", &["verify", &host(&proved_host)?], 0)?;
    driver.native("zo0k", &[&BENCH_SMALL[..], &["--out", &host(&given_host)?]].concat(), 0)?;
    let verify = ["verify", given_guest.as_str()];
    let verified = driver.cli(target, scratch, &verify, 0)?;
    let printed = String::from_utf8_lossy(&verified.stdout);
    ensure(printed.contains("soundness error of 2^-3"), || format!("zo0k.wasm verify prints {printed:?}"))?;
    let write =
        |file: &Path, bytes: &[u8]| fs::write(file, bytes).map_err(|e| format!("{}: {e}", file.display()));
    let proof_file = given_host.join("proof.bin");
    let proof = fs::read(&proof_file).map_err(|e| e.to_string())?;
    ensure(proof.len() > FLIPPED_BYTE, || "the saved proof is short".into())?;
    let mut flipped = proof.clone();
    flipped[FLIPPED_BYTE] ^= 1;
    let refused = |name: &str, text: &str| {
        let output = driver.cli(target, scratch, &verify, 1).map_err(|e| format!("{name}: {e}"))?;
        refuses(&output, text, &format!("{} zo0k.wasm verify of {name}", target.triple))
    };
    for (name, altered, text) in [
        ("a flipped byte", &flipped[..], INVALID_PROOF),
        ("a truncated proof", &proof[..proof.len() - 1], TOO_SHORT),
    ] {
        write(&proof_file, altered)?;
        refused(name, text)?;
    }
    write(&proof_file, &proof)?;
    let statement_file = given_host.join("statement.json");
    let statement = fs::read_to_string(&statement_file).map_err(|e| e.to_string())?;
    for (name, altered, text) in [
        ("a statement with an unknown key", statement.replacen('{', "{\"extra\": 1,", 1), UNKNOWN_KEY),
        ("an empty statement", String::new(), EMPTY_DOCUMENT),
    ] {
        write(&statement_file, altered.as_bytes())?;
        refused(name, text)?;
    }
    write(&statement_file, statement.as_bytes())?;
    driver.cli(target, scratch, &verify, 0)?;
    Ok(())
}

fn cli_round_trip(driver: &Driver) -> Result<String, String> {
    let scratch = scratch_directory("wasm-round-trip")?;
    for target in &TARGETS {
        round_trip(driver, target, &scratch)?;
    }
    Ok(format!("{} targets prove for the native verifier and verify native proofs", TARGETS.len()))
}

fn wide_opening_statement() -> String {
    let zero = "0".repeat(64);
    let point = vec![format!("\"{zero}\""); WIDE_OPENING_FOLDING as usize].join(",");
    let parameters = format!(
        "{{\"num_variables\":{WIDE_OPENING_FOLDING},\"stages\":[{{\"folding\":{WIDE_OPENING_FOLDING},\
         \"domain_size\":{},\"queries\":1}}],\"security_bits\":1,\"pow_bits\":0,\"johnson_slack\":0.02}}",
        1u64 << WIDE_OPENING_PATH_DIGESTS
    );
    let statement = format!(
        "{{\"field\":\"gf2_256\",\"hash\":\"blake3\",\"variant\":\"zero_knowledge\",\
         \"parameters\":{parameters},\"commitment\":\"{zero}\",\"point\":[{point}],\"value\":\"{zero}\"}}"
    );
    assert!(statement.matches(&zero).count() == WIDE_OPENING_FOLDING as usize + 2);
    assert!(statement.starts_with('{') && statement.ends_with('}'));
    statement
}

fn cli_wide_opening(driver: &Driver) -> Result<String, String> {
    const {
        let fields = (1 << WIDE_OPENING_FOLDING) + 2 * WIDE_OPENING_FOLDING + 7;
        assert!(WIDE_OPENING_PROOF_BYTES == 32 * (fields + WIDE_OPENING_PATH_DIGESTS));
        assert!(WIDE_OPENING_PROOF_BYTES > 1 << 29 && WIDE_OPENING_PROOF_BYTES < 1 << 30);
    };
    let scratch = scratch_directory("wasm-wide-opening")?;
    let directory = scratch.0.join("wide");
    let failed = |e: std::io::Error| format!("{}: {e}", directory.display());
    fs::create_dir(&directory).map_err(failed)?;
    fs::write(directory.join("statement.json"), wide_opening_statement()).map_err(failed)?;
    let proof = fs::File::create(directory.join("proof.bin")).map_err(failed)?;
    proof.set_len(WIDE_OPENING_PROOF_BYTES).map_err(failed)?;
    drop(proof);
    let native = driver.native("zo0k", &["verify", directory.to_str().ok_or("non-UTF-8 path")?], 1)?;
    refuses(&native, WIDE_OPENING_ERROR, "zo0k verify of a wide opening")?;
    let guest = format!("{GUEST_WORK}/wide");
    for target in &TARGETS {
        let output = driver.cli(target, &scratch, &["verify", &guest], 1)?;
        refuses(
            &output,
            WIDE_OPENING_ERROR,
            &format!("{} zo0k.wasm verify of a wide opening", target.triple),
        )?;
    }
    Ok(format!(
        "a column of 2^{WIDE_OPENING_FOLDING} elements of gf2_256 in {WIDE_OPENING_PROOF_BYTES} zero bytes \
         is rejected as an invalid proof by the native zo0k and by {} targets",
        TARGETS.len()
    ))
}

fn trap_is_reported(stderr: &str, site: &str, threads: bool) -> bool {
    assert!(site == "main" || site == "worker");
    assert!(threads || site == "main");
    let Some(reported) = stderr.lines().find_map(|line| line.strip_prefix("run.mjs: ")) else {
        return false;
    };
    if !threads {
        return reported.starts_with(&TRAP_REPORT[2..]);
    }
    let thread = reported.strip_prefix("thread ").and_then(|rest| rest.split_once(TRAP_REPORT));
    let id = thread.and_then(|(id, _)| id.parse::<u32>().ok());
    if site == "main" { id == Some(0) } else { id.is_some_and(|id| id >= 1) }
}

fn runner_reports_traps(driver: &Driver) -> Result<String, String> {
    let cases: [(&Target, &str); 3] =
        [(&WASIP1, "main"), (&WASIP1_THREADS, "main"), (&WASIP1_THREADS, "worker")];
    for (target, site) in cases {
        let command = driver.wasm(&driver.module(target, "sim"), &[], &["--trap", site])?;
        let shown = format!("{} sim.wasm --trap {site}", target.triple);
        let output = exits(run_bounded(command, CLI_SECONDS_MAX)?, EXIT_TRAP, &shown)?;
        let stderr = String::from_utf8_lossy(&output.stderr);
        let panicked = stderr.contains(crate::TRAP_MESSAGE);
        ensure(panicked && trap_is_reported(&stderr, site, target.threads_limit > 1), || {
            let lines: Vec<&str> = stderr.lines().take(STDERR_LINES_SHOWN).collect();
            format!(
                "{shown} exits with {EXIT_TRAP} and the runner does not report its trap: {:?}",
                lines.join(" ")
            )
        })?;
    }
    Ok(format!(
        "{} traps, one of them on a worker thread, exit with {EXIT_TRAP} and a RuntimeError line of the runner",
        cases.len()
    ))
}

fn proofs_match(driver: &Driver, scratch: &Scratch, name: &str, base: &[&str]) -> Result<usize, String> {
    let saved = |directory: &str| {
        let read = |file: &str| {
            fs::read(scratch.0.join(directory).join(file)).map_err(|e| format!("{directory}/{file}: {e}"))
        };
        Ok::<_, String>((read("proof.bin")?, read("statement.json")?))
    };
    let native_name = format!("native-{name}");
    let native_out = scratch.0.join(&native_name);
    let native_out = native_out.to_str().ok_or("non-UTF-8 path")?;
    driver.native("zo0k", &[base, &["--out", native_out]].concat(), 0)?;
    let native = saved(&native_name)?;
    ensure(native.0.len() > FLIPPED_BYTE && !native.1.is_empty(), || format!("{native_name} is short"))?;
    let threads = THREADS_ASKED.to_string();
    let [portable, simd128] = ISAS.map(|isa| isa.name());
    let runs: [ProofRun; 3] = [
        (&WASIP1, &[], &["--isa", portable], portable, 1),
        (&WASIP1, &[], &["--isa", simd128], simd128, 1),
        (&WASIP1_THREADS, &["--threads", &threads], &[], simd128, THREADS_ASKED),
    ];
    for (index, (target, global, options, isa, threads)) in runs.into_iter().enumerate() {
        let directory = format!("wasm-{index}-{name}");
        let out = format!("{GUEST_WORK}/{directory}");
        let arguments = [global, base, options, &["--out", &out]].concat();
        let report = document(&driver.cli(target, scratch, &arguments, 0)?)?;
        let shown = format!("{} zo0k.wasm {}", target.triple, arguments.join(" "));
        ensure(report.text(&["isa"])? == isa && report.number(&["threads"])? == threads as f64, || {
            format!("{shown} does not run on {isa} with {threads} threads")
        })?;
        ensure(saved(&directory)? == native, || {
            format!("{shown} saves another proof or statement than the native zo0k")
        })?;
    }
    Ok(runs.len())
}

fn cli_proofs_match_native(driver: &Driver) -> Result<String, String> {
    let scratch = scratch_directory("wasm-proofs")?;
    let mut compared = 0;
    let bench = ["bench", "--num-variables", PROOF_NUM_VARIABLES, "--repeats", "1", "--seed", PROOF_SEED];
    for field in FIELDS {
        for hash in HASHES {
            for variant in [None, Some("--no-zk")] {
                let name = format!("{field}-{hash}{}", variant.unwrap_or(""));
                let base: Vec<&str> =
                    ["--field", field, "--hash", hash].into_iter().chain(bench).chain(variant).collect();
                compared += proofs_match(driver, &scratch, &name, &base)?;
            }
        }
    }
    assert!(compared == 3 * 2 * FIELDS.len() * HASHES.len());
    Ok(format!("{compared} wasm proofs and statements equal the native ones"))
}

fn cli_threads(driver: &Driver) -> Result<String, String> {
    let scratch = scratch_directory("wasm-threads")?;
    let asked = THREADS_ASKED.to_string();
    let arguments = [&["--threads", asked.as_str()][..], &BENCH_SMALL[..]].concat();
    for target in &TARGETS {
        let output = driver.cli(target, &scratch, &arguments, 0)?;
        let stderr = String::from_utf8_lossy(&output.stderr);
        let granted = target.threads_limit.min(THREADS_ASKED);
        let notice = format!(
            "warning: --threads {asked} is above the {granted} threads this target can start: running with \
             {granted}"
        );
        let warned: Vec<&str> = stderr.lines().filter(|line| line.contains("warning")).collect();
        let expected = if granted < THREADS_ASKED { vec![notice.as_str()] } else { Vec::new() };
        let threads = document(&output)?.number(&["threads"])?;
        ensure(threads == granted as f64 && warned == expected, || {
            format!("{} --threads {asked} runs on {threads} threads and warns {warned:?}", target.triple)
        })?;
    }
    Ok(format!("--threads {asked} gives 1 thread with a notice and {THREADS_ASKED} threads without one"))
}

fn threads_follow_memory_growth(driver: &Driver) -> Result<String, String> {
    let module = driver.module(&WASIP1_THREADS, "sim");
    let mut summary = String::new();
    for run in 0..GROWTH_RUNS {
        let output = run_bounded(driver.wasm(&module, &[], &["--growth"])?, CLI_SECONDS_MAX)?;
        let printed = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        let verdict = printed.lines().last().unwrap_or("");
        ensure(output.status.code() == Some(0) && verdict.starts_with(GROWTH_VERDICT), || {
            let aborted: Vec<&str> = stderr.lines().take(STDERR_LINES_SHOWN).collect();
            format!(
                "run {run} of {} sim.wasm --growth exits with {:?}: {verdict} {}",
                WASIP1_THREADS.triple,
                output.status.code(),
                aborted.join(" ")
            )
        })?;
        summary = verdict[GROWTH_VERDICT.len()..].to_string();
    }
    assert!(!summary.is_empty());
    Ok(format!("{GROWTH_RUNS} runs of sim.wasm --growth pass, the last: {summary}"))
}

fn cli_isa_flag(driver: &Driver) -> Result<String, String> {
    let scratch = scratch_directory("wasm-isa")?;
    let names: Vec<&str> = ISAS.iter().map(|isa| isa.name()).collect();
    let available = format!("(available: {})", names.join(", "));
    for target in &TARGETS {
        let detected = document(&driver.cli(target, &scratch, &BENCH_SMALL, 0)?)?;
        ensure(detected.text(&["isa"])? == Isa::WasmSimd128.name(), || {
            format!("{} runs on {:?} by default", target.triple, detected.text(&["isa"]))
        })?;
        for isa in Isa::ALL {
            let arguments = [&BENCH_SMALL[..], &["--isa", isa.name()]].concat();
            let accepted = ISAS.contains(&isa);
            let output = driver.cli(target, &scratch, &arguments, if accepted { 0 } else { 1 })?;
            let shown = format!("{} zo0k.wasm --isa {isa}", target.triple);
            if accepted {
                let report = document(&output)?;
                let reported = report.text(&["isa"])?;
                ensure(reported == isa.name(), || format!("{shown} reports the tier {reported}"))?;
            } else {
                refuses(&output, &available, &shown)?;
            }
        }
        let bogus = driver.cli(target, &scratch, &[&BENCH_SMALL[..], &["--isa", "bogus"]].concat(), 2)?;
        refuses(&bogus, BOGUS_ISA, &format!("{} zo0k.wasm --isa bogus", target.triple))?;
    }
    Ok(format!("{} of {} tiers are accepted: {}", ISAS.len(), Isa::ALL.len(), names.join(", ")))
}

fn cli_address_space(driver: &Driver) -> Result<String, String> {
    let scratch = scratch_directory("wasm-address-space")?;
    let later_stage = format!("{GUEST_WORK}/{LATER_STAGE_FILE}");
    fs::write(scratch.0.join(LATER_STAGE_FILE), LATER_STAGE_PARAMETERS).map_err(|e| e.to_string())?;
    let cases: [&[&str]; 2] = [
        &["bench", "--num-variables", "24", "--repeats", "1"],
        &["bench", "--params", &later_stage, "--repeats", "1", "--seed", "1"],
    ];
    for target in &TARGETS {
        for arguments in cases {
            let module = driver.module(target, "zo0k");
            let command = driver.wasm(&module, &[(scratch.0.as_path(), GUEST_WORK)], arguments)?;
            let shown = format!("{} zo0k.wasm {}", target.triple, arguments.join(" "));
            let output = exits(run_bounded(command, ADDRESS_SPACE_SECONDS_MAX)?, 1, &shown)?;
            refuses(&output, ADDRESS_SPACE_TEXT, &shown)?;
        }
    }
    Ok(format!(
        "a table of 2^24 elements of gf2_256 and a second stage of 2^27 are refused within \
         {ADDRESS_SPACE_SECONDS_MAX} s"
    ))
}

fn cli_num_variables_range(driver: &Driver) -> Result<String, String> {
    let scratch = scratch_directory("wasm-range")?;
    let beyond = (NUM_VARIABLES_32_BIT_MAX + 1).to_string();
    let range = format!("expected an integer between 1 and {NUM_VARIABLES_32_BIT_MAX}");
    for target in &TARGETS {
        for command in RANGE_COMMANDS {
            let arguments = [command, &["--num-variables", &beyond]].concat();
            let shown = format!("{} zo0k.wasm {}", target.triple, arguments.join(" "));
            refuses(&driver.cli(target, &scratch, &arguments, 2)?, &range, &shown)?;
        }
    }
    assert!(RANGE_COMMANDS.len() * TARGETS.len() == 6 && beyond == "32");
    Ok(format!(
        "{} commands refuse --num-variables {beyond} with the range of a 32-bit target, 1 to {NUM_VARIABLES_32_BIT_MAX}",
        RANGE_COMMANDS.len()
    ))
}

fn cli_paper_and_search(driver: &Driver) -> Result<String, String> {
    let scratch = scratch_directory("wasm-paper")?;
    let recorded = Path::new(ROOT).join("paper");
    fs::create_dir(scratch.0.join("configurations")).map_err(|e| e.to_string())?;
    for file in ["tables.json", "frontiers.json"] {
        let copy = scratch.0.join("configurations").join(file);
        fs::copy(recorded.join(file), copy).map_err(|e| format!("paper/{file}: {e}"))?;
    }
    let configurations = format!("{GUEST_WORK}/configurations");
    for target in &TARGETS {
        let out = format!("{GUEST_WORK}/{}", target.triple);
        driver.cli(target, &scratch, &["paper", "--configurations", &configurations, "--out", &out], 0)?;
        paper_outputs_match(&scratch.0.join(target.triple), &recorded)
            .map_err(|e| format!("{} zo0k.wasm paper: {e}", target.triple))?;
        for stages in ["1", "2"] {
            let search = [
                "search",
                "--num-variables",
                "12",
                "--security",
                "40",
                "--pow-bits",
                "8",
                "--stages",
                stages,
            ];
            let native = driver.native("zo0k", &search, 0)?;
            let wasm = driver.cli(target, &scratch, &search, 0)?;
            ensure(!native.stdout.is_empty() && wasm.stdout == native.stdout, || {
                format!(
                    "{} zo0k.wasm {} prints other bytes than the native zo0k",
                    target.triple,
                    search.join(" ")
                )
            })?;
        }
    }
    Ok("the paper outputs and two searches equal the native ones".to_string())
}

fn runner_is_linted(driver: &Driver) -> Result<String, String> {
    let scratch = scratch_directory("wasm-lint")?;
    let runner = fs::read_to_string(driver.root.join(RUNNER)).map_err(|e| format!("{RUNNER}: {e}"))?;
    let line_comment = format!("{runner}// x\n");
    let block_comment = runner.replacen('\n', " /* x */\n", 1);
    let division = format!("{runner}const half = EXIT_TRAP / 2;\n");
    let import = format!("import x from \"left-pad\";\n{runner}");
    let computed = format!("{runner}await import(USAGE);\n");
    let quoted = format!("{runner}const quoted = ['//', \"/*\", `// ${{USAGE}} /* */`];\n");
    let [runner, quoted, line_comment, block_comment, division, import, computed] =
        [&runner, &quoted, &line_comment, &block_comment, &division, &import, &computed].map(String::as_str);
    let cases: [LintCase; 10] = [
        ("copy", &[(RUNNER, runner)], 0),
        ("quoted", &[(RUNNER, quoted)], 0),
        ("line-comment", &[(RUNNER, line_comment)], 1),
        ("block-comment", &[(RUNNER, block_comment)], 1),
        ("division", &[(RUNNER, division)], 1),
        ("import", &[(RUNNER, import)], 1),
        ("computed-import", &[(RUNNER, computed)], 1),
        ("manifest", &[(RUNNER, runner), ("package.json", "{}")], 1),
        ("second-script", &[(RUNNER, runner), ("wasm/other.mjs", runner)], 1),
        ("packages", &[(RUNNER, runner), ("node_modules/left-pad/index.js", "")], 1),
    ];
    for (name, files, code) in cases {
        let root = scratch.0.join(name);
        for (file, text) in files {
            let path = root.join(file);
            fs::create_dir_all(path.parent().ok_or("a file without a directory")?)
                .map_err(|e| e.to_string())?;
            fs::write(&path, text).map_err(|e| format!("{}: {e}", path.display()))?;
        }
        let output = driver.native("lint", &[root.to_str().ok_or("non-UTF-8 path")?], code)?;
        let findings = String::from_utf8_lossy(&output.stdout);
        ensure(findings.lines().count() == code as usize, || {
            format!("lint reports for the case {name}: {}", findings.replace('\n', "; "))
        })?;
    }
    Ok(format!("lint accepts {RUNNER} and rejects {} altered roots", cases.len() - 2))
}

fn timed(check: Check, driver: &Driver) -> (Result<String, String>, f64) {
    let start = Instant::now();
    let outcome = guarded(|| (check.1)(driver));
    (outcome, start.elapsed().as_secs_f64())
}

fn report(name: &str, (outcome, seconds): (Result<String, String>, f64)) -> usize {
    assert!(name.starts_with("wasm_") && seconds >= 0.0);
    match &outcome {
        Ok(summary) => println!("PASS {name}: {summary} ({seconds:.1} s)"),
        Err(detail) => println!("FAIL {name}: {detail} | repro: {REPRO}"),
    }
    usize::from(outcome.is_err())
}

pub fn run(fresh: usize) -> usize {
    assert!(fresh <= u32::MAX as usize);
    let start = Instant::now();
    let driver = match Driver::new(fresh) {
        Ok(driver) => driver,
        Err(error) => {
            println!("FAIL wasm: {error} | repro: {REPRO}");
            return 1;
        }
    };
    let driver = &driver;
    let mut failures = report(ARTIFACT_CHECK.0, timed(ARTIFACT_CHECK, driver));
    failures += std::thread::scope(|scope| {
        let sims = SIM_CHECKS.map(|check| scope.spawn(move || timed(check, driver)));
        let clis = CLI_CHECKS.map(|check| scope.spawn(move || timed(check, driver)));
        let mut failures = 0;
        for (check, handle) in CLI_CHECKS.into_iter().zip(clis) {
            let outcome = handle.join().unwrap_or_else(|_| (Err("the check panicked".to_string()), 0.0));
            failures += report(check.0, outcome);
        }
        for (check, sim) in SIM_CHECKS.into_iter().zip(sims) {
            let outcome = sim.join().unwrap_or_else(|_| (Err("the check panicked".to_string()), 0.0));
            failures += report(check.0, outcome);
        }
        failures
    });
    let count = 1 + SIM_CHECKS.len() + CLI_CHECKS.len();
    assert!(failures <= count);
    let verdict = if failures == 0 { "PASS" } else { "FAIL" };
    println!(
        "sim {verdict}: wasm checks {}/{count}, fresh {fresh}, {:.1} s, node {}",
        count - failures,
        start.elapsed().as_secs_f64(),
        driver.node_version
    );
    failures
}
