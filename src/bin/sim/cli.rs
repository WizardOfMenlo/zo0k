use crate::json::{Json, parse};
use crate::report::ensure;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::SystemTime;
use zo0k::arch::CacheProfile;
use zo0k::arch::Isa;
use zo0k::{Blake3, Field, Gf2_256, Parameters, Protocol, Rng, Variant};

const ROOT: &str = env!("CARGO_MANIFEST_DIR");
const GPU_MISSING: &str = "--gpu needs a GPU that zo0k supports, and this machine has none";

fn binary() -> Result<PathBuf, String> {
    let current = std::env::current_exe().map_err(|e| format!("no current executable: {e}"))?;
    let directory = current.parent().ok_or("the executable has no directory")?;
    let binary = directory.join(format!("zo0k{}", std::env::consts::EXE_SUFFIX));
    ensure(binary.is_file(), || {
        format!("{} is missing: build it with cargo build --release", binary.display())
    })?;
    Ok(binary)
}

fn newest_source(directory: &Path, depth: usize) -> SystemTime {
    let mut newest = SystemTime::UNIX_EPOCH;
    let Ok(entries) = fs::read_dir(directory) else {
        return newest;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let skipped = path.ends_with("sim");
        if path.is_dir() && depth > 0 && !skipped {
            newest = newest.max(newest_source(&path, depth - 1));
        } else if path.extension().is_some_and(|e| e == "rs") {
            newest = newest.max(entry.metadata().and_then(|m| m.modified()).unwrap_or(newest));
        }
    }
    newest
}

pub fn binary_is_fresh() -> Result<(), String> {
    let binary = binary()?;
    let built = fs::metadata(&binary).and_then(|m| m.modified()).map_err(|e| e.to_string())?;
    let newest = newest_source(&Path::new(ROOT).join("src"), 4);
    ensure(newest <= built, || {
        format!("{} is older than the sources: rebuild it with cargo build --release", binary.display())
    })
}

fn zo0k(arguments: &[&str]) -> Result<Output, String> {
    let binary = binary()?;
    let output = Command::new(&binary)
        .args(arguments)
        .output()
        .map_err(|e| format!("cannot run {}: {e}", binary.display()))?;
    Ok(output)
}

fn succeeds(arguments: &[&str]) -> Result<Output, String> {
    let output = zo0k(arguments)?;
    let stderr = String::from_utf8_lossy(&output.stderr).replace('\n', " ");
    ensure(output.status.success(), || format!("zo0k {} fails: {stderr}", arguments.join(" ")))?;
    Ok(output)
}

fn fails(arguments: &[&str]) -> Result<Output, String> {
    let output = zo0k(arguments)?;
    ensure(!output.status.success(), || format!("zo0k {} succeeds", arguments.join(" ")))?;
    Ok(output)
}

pub fn document(output: &Output) -> Result<Json, String> {
    let text = std::str::from_utf8(&output.stdout).map_err(|e| e.to_string())?;
    parse(text).map_err(|e| format!("the output is not JSON ({e}): {text}"))
}

pub struct Scratch(pub PathBuf);

impl Scratch {
    pub fn new(name: &str) -> Self {
        let directory = std::env::temp_dir().join(format!("zo0k-sim-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&directory);
        assert!(!directory.exists());
        Self(directory)
    }

    pub fn text(&self) -> &str {
        self.0.to_str().expect("a temporary path is UTF-8")
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

pub fn bench_and_verify() -> Result<(), String> {
    let scratch = Scratch::new("bench");
    let out = scratch.text();
    let bench =
        succeeds(&["bench", "--num-variables", "8", "--security", "30", "--repeats", "2", "--out", out])?;
    let report = document(&bench)?;
    ensure(report.number(&["soundness_bits"])? >= 30.0, || "bench reports fewer than 30 bits".into())?;
    ensure(report.number(&["argument_bytes"])? > 0.0, || "bench reports an empty argument".into())?;
    let verify = succeeds(&["verify", out])?;
    let printed = String::from_utf8_lossy(&verify.stdout);
    ensure(printed.contains("soundness error of 2^-3"), || format!("verify prints {printed:?}"))?;
    fails(&["bench", "--num-variables", "8", "--security", "30", "--out", out])?;
    let statement_file = scratch.0.join("statement.json");
    let statement = fs::read_to_string(&statement_file).map_err(|e| e.to_string())?;
    let commitment_at = statement.find("\"commitment\": \"").ok_or("no commitment in the statement")? + 15;
    let mut signed = statement.clone();
    signed.replace_range(commitment_at..commitment_at + 1, "+");
    let unknown_field = statement.replacen("\"gf2_256\"", "\"gf2_999\"", 1);
    for altered in [signed, statement.replacen('{', "{\"extra\": 1,", 1), unknown_field, String::new()] {
        fs::write(&statement_file, &altered).map_err(|e| e.to_string())?;
        fails(&["verify", out])?;
    }
    fs::write(&statement_file, &statement).map_err(|e| e.to_string())?;
    succeeds(&["verify", out])?;
    let proof_file = scratch.0.join("proof.bin");
    let proof = fs::read(&proof_file).map_err(|e| e.to_string())?;
    ensure(proof.len() > 100, || "the saved proof is short".into())?;
    let mut flipped = proof.clone();
    flipped[100] ^= 1;
    let truncated = proof[..proof.len() - 1].to_vec();
    for altered in [flipped, truncated] {
        fs::write(&proof_file, altered).map_err(|e| e.to_string())?;
        fails(&["verify", out])?;
    }
    Ok(())
}

const BENCH_SMALL: [&str; 5] = ["bench", "--num-variables", "8", "--security", "30"];
const BENCH_FIXTURE_SEED: [u8; 32] = [
    85, 228, 50, 142, 68, 98, 107, 21, 202, 255, 35, 3, 56, 126, 157, 131, 236, 177, 17, 12, 28, 43, 23, 181,
    178, 135, 143, 164, 242, 170, 236, 79,
];
const SEEDED_NOTICE: &str = "the proof is not zero-knowledge";
const COMMITMENT_BYTES: usize = 32;
const THREADS_NOTICE: &str = "warning: --threads";

fn rejects(arguments: &[&str]) -> Result<(), String> {
    let output = fails(arguments)?;
    let stderr = String::from_utf8_lossy(&output.stderr).replace('\n', " ");
    ensure(output.status.code() == Some(2) && stderr.starts_with("error: "), || {
        format!("zo0k {} does not end as a usage error: {:?} {stderr}", arguments.join(" "), output.status)
    })
}

struct Saved {
    report: Json,
    stderr: String,
    proof: Vec<u8>,
    statement: Vec<u8>,
    seed_file: Option<String>,
}

fn bench_saved(scratch: &Scratch, name: &str, options: &[&str]) -> Result<Saved, String> {
    let directory = scratch.0.join(name);
    let out = directory.to_str().ok_or("non-UTF-8 path")?;
    let output = succeeds(&[&BENCH_SMALL[..], options, &["--out", out]].concat())?;
    succeeds(&["verify", out])?;
    let read = |file: &str| fs::read(directory.join(file)).map_err(|e| format!("{name}/{file}: {e}"));
    let saved = Saved {
        report: document(&output)?,
        stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
        proof: read("proof.bin")?,
        statement: read("statement.json")?,
        seed_file: fs::read_to_string(directory.join("prover_seed.txt")).ok(),
    };
    ensure(saved.proof.len() > 100 && !saved.statement.is_empty(), || {
        format!("bench {} saves a short proof or statement", options.join(" "))
    })?;
    Ok(saved)
}

fn seeded_reference(seed: u64) -> Result<(String, Vec<u8>), String> {
    let variant = Variant::ZeroKnowledge;
    let parameters = Parameters::standard_for(8, 30, variant, Gf2_256::SIZE).map_err(|e| e.to_string())?;
    let protocol =
        Protocol::<Gf2_256, Blake3>::with_variant(parameters, variant).map_err(|e| e.to_string())?;
    let mut fixture = Rng::from_seed(BENCH_FIXTURE_SEED);
    let table: Vec<Gf2_256> = fixture.fields(1 << 8);
    let point: Vec<Gf2_256> = fixture.fields(8);
    let mut seed_bytes = [0; 32];
    seed_bytes[..8].copy_from_slice(&seed.to_le_bytes());
    let mut rng = Rng::from_seed(seed_bytes);
    let (commitment, witness) = protocol.commit(table, &mut rng).map_err(|e| e.to_string())?;
    let (_, proof) = protocol.prove(&commitment, witness, &point, &mut rng).map_err(|e| e.to_string())?;
    let commitment_hex: String = commitment.0.iter().map(|byte| format!("{byte:02x}")).collect();
    assert_eq!(commitment_hex.len(), 2 * COMMITMENT_BYTES);
    assert!(!proof.0.is_empty());
    Ok((commitment_hex, proof.0))
}

fn seeded_run_is_marked(saved: &Saved, seed: u64) -> Result<(), String> {
    let text = format!("{seed:#018x}");
    ensure(saved.report.text(&["prover_seed"])? == text, || {
        format!("bench --seed {text} reports another prover_seed")
    })?;
    ensure(saved.seed_file.as_deref() == Some(format!("{text}\n").as_str()), || {
        format!("bench --seed {text} --out writes prover_seed.txt as {:?}", saved.seed_file)
    })?;
    let notices = saved.stderr.lines().filter(|line| line.contains(SEEDED_NOTICE)).count();
    ensure(notices == 1, || format!("bench --seed {text} says {notices} times that {SEEDED_NOTICE}"))?;
    let (commitment, proof) = seeded_reference(seed)?;
    ensure(saved.proof == proof, || {
        format!("bench --seed {text} saves another proof than the library proves from that seed")
    })?;
    let statement = String::from_utf8_lossy(&saved.statement);
    ensure(statement.contains(&format!("\"commitment\": \"{commitment}\"")), || {
        format!("bench --seed {text} saves another commitment than the library commits to from that seed")
    })
}

pub fn seed_flag() -> Result<(), String> {
    let scratch = Scratch::new("seed");
    fs::create_dir(&scratch.0).map_err(|e| e.to_string())?;
    let first = bench_saved(&scratch, "first", &["--repeats", "2", "--seed", "0x1"])?;
    let again = bench_saved(&scratch, "again", &["--repeats", "2", "--seed", "0x1"])?;
    let decimal = bench_saved(&scratch, "decimal", &["--repeats", "1", "--seed", "1"])?;
    let other = bench_saved(&scratch, "other", &["--repeats", "2", "--seed", "0x2"])?;
    let fresh = bench_saved(&scratch, "fresh", &["--repeats", "2"])?;
    for (run, same) in [("a second run", &again), ("one repeat with the seed in decimal", &decimal)] {
        ensure(same.proof == first.proof && same.statement == first.statement, || {
            format!("{run} of bench --seed 0x1 saves another proof or statement")
        })?;
    }
    ensure(other.proof != first.proof, || "bench --seed 0x2 saves the proof of --seed 0x1".into())?;
    ensure(fresh.proof != first.proof, || "bench without --seed saves the proof of --seed 0x1".into())?;
    let fresh_again = bench_saved(&scratch, "fresh-again", &["--repeats", "2"])?;
    ensure(fresh_again.proof != fresh.proof && fresh_again.statement != fresh.statement, || {
        "two runs of bench without --seed save the same proof or statement".into()
    })?;
    seeded_run_is_marked(&first, 1)?;
    seeded_run_is_marked(&other, 2)?;
    seeded_without_out(&first, 1)?;
    seeded_without_out(&other, 2)?;
    let unmarked = fresh.report.path(&["prover_seed"]).is_none()
        && fresh.seed_file.is_none()
        && !fresh.stderr.contains(SEEDED_NOTICE);
    ensure(unmarked, || "bench without --seed reports a prover seed".into())?;
    let plain = succeeds(&[&BENCH_SMALL[..], &["--repeats", "1"]].concat())?;
    let unmarked = document(&plain)?.path(&["prover_seed"]).is_none()
        && !String::from_utf8_lossy(&plain.stderr).contains(SEEDED_NOTICE);
    ensure(unmarked, || "bench without --seed and without --out reports a prover seed".into())?;
    seed_values(&scratch)
}

fn seeded_without_out(saved: &Saved, seed: u64) -> Result<(), String> {
    let text = format!("{seed:#018x}");
    let output = succeeds(&[&BENCH_SMALL[..], &["--repeats", "2", "--seed", &text]].concat())?;
    let report = document(&output)?;
    let stderr = String::from_utf8_lossy(&output.stderr);
    let notices = stderr.lines().filter(|line| line.contains(SEEDED_NOTICE)).count();
    ensure(report.text(&["prover_seed"])? == text && notices == 1, || {
        format!(
            "bench --seed {text} without --out says {notices} times that {SEEDED_NOTICE} or reports another seed"
        )
    })?;
    let (printed, saved_bytes) = (report.number(&["argument_bytes"])?, saved.proof.len() + COMMITMENT_BYTES);
    ensure(printed == saved_bytes as f64, || {
        format!(
            "bench --seed {text} proves an argument of {printed} bytes without --out and of {saved_bytes} with it"
        )
    })
}

fn seed_values(scratch: &Scratch) -> Result<(), String> {
    let accepted = [
        ("zero", "0", 0),
        ("mixed", "0x0123456789ABCDEF", 0x0123_4567_89ab_cdef),
        ("padded", "0x0000000000000002", 2),
        ("hex-max", "0xffffffffffffffff", u64::MAX),
        ("decimal-max", "18446744073709551615", u64::MAX),
        ("decimal-padded", "00000000000000000001", 1),
    ];
    for (name, text, seed) in accepted {
        let saved = bench_saved(scratch, name, &["--repeats", "1", "--seed", text])?;
        seeded_run_is_marked(&saved, seed)?;
        seeded_without_out(&saved, seed)?;
    }
    let rejected = [
        "0x10000000000000000",
        "0x00000000000000001",
        "18446744073709551616",
        "000000000000000000001",
        "zz",
        "",
        "0x",
        "+1",
        "0x+1",
        "0X1",
        "0b1",
        "1e3",
        "1_000",
        " 1",
        "1 ",
        "\u{661}",
    ];
    for text in rejected {
        rejects(&[&BENCH_SMALL[..], &["--seed", text]].concat())?;
    }
    rejects(&[&BENCH_SMALL[..], &["--seed"]].concat())?;
    rejects(&[&BENCH_SMALL[..], &["--seed", "1", "--seed", "1"]].concat())?;
    rejects(&["--seed", "1", "bench", "--num-variables", "8"])?;
    rejects(&["analyze", "--num-variables", "8", "--seed", "1"])?;
    rejects(&["verify", scratch.0.join("zero").to_str().ok_or("non-UTF-8 path")?, "--seed", "1"])
}

pub fn profile_flag() -> Result<(), String> {
    let scratch = Scratch::new("profile");
    fs::create_dir(&scratch.0).map_err(|e| e.to_string())?;
    let seeded = ["--repeats", "1", "--seed", "0x3"];
    let detected = bench_saved(&scratch, "detected", &seeded)?;
    ensure(detected.report.text(&["profile"])? == CacheProfile::detect().name, || {
        "bench reports another default profile".into()
    })?;
    for profile in CacheProfile::PRESETS {
        let saved =
            bench_saved(&scratch, profile.name, &[&seeded[..], &["--profile", profile.name]].concat())?;
        ensure(saved.report.text(&["profile"])? == profile.name, || {
            format!("bench --profile {} reports another profile", profile.name)
        })?;
        ensure(saved.proof == detected.proof && saved.statement == detected.statement, || {
            format!("bench --profile {} saves another proof or statement", profile.name)
        })?;
        let name = format!("portable-{}", profile.name);
        let options = [&seeded[..], &["--isa", "portable", "--profile", profile.name]].concat();
        let portable = bench_saved(&scratch, &name, &options)?;
        let kept = portable.report.text(&["isa"])? == "portable"
            && portable.report.text(&["profile"])? == profile.name
            && portable.proof == detected.proof
            && portable.statement == detected.statement;
        ensure(kept, || format!("bench --isa portable --profile {} runs on another cpu", profile.name))?;
    }
    rejects(&[&BENCH_SMALL[..], &["--profile", "bogus"]].concat())?;
    rejects(&[&BENCH_SMALL[..], &["--profile", ""]].concat())?;
    rejects(&[&BENCH_SMALL[..], &["--profile"]].concat())?;
    rejects(&["--profile", "x86_64", "bench", "--num-variables", "8"])?;
    rejects(&["analyze", "--num-variables", "8", "--profile", "x86_64"])?;
    rejects(&["verify", scratch.0.join("detected").to_str().ok_or("non-UTF-8 path")?, "--profile", "x86_64"])
}

pub fn repeat_times() -> Result<(), String> {
    for repeats in 1..=3usize {
        let count = repeats.to_string();
        let report = document(&succeeds(&[&BENCH_SMALL[..], &["--repeats", &count]].concat())?)?;
        ensure(report.number(&["repeats"])? == repeats as f64, || {
            "bench reports another repeat count".into()
        })?;
        for phase in ["commit", "prove", "verify"] {
            let (each, median) = (format!("{phase}_seconds_each"), format!("{phase}_seconds"));
            ensure(report.len(&[&each])? == repeats, || format!("{each} has not {repeats} entries"))?;
            let mut times = Vec::with_capacity(repeats);
            for index in 0..repeats {
                times.push(report.number(&[&each, &index.to_string()])?);
            }
            ensure(times.iter().all(|&time| time > 0.0 && time < 60.0), || format!("{each} is {times:?}"))?;
            times.sort_by(f64::total_cmp);
            let expected = (times[(repeats - 1) / 2] + times[repeats / 2]) / 2.0;
            let reported = report.number(&[&median])?;
            ensure((reported - expected).abs() <= 1e-9 * expected, || {
                format!("{median} is {reported}, and the median of {each} is {expected}")
            })?;
        }
    }
    Ok(())
}

pub fn threads_warning() -> Result<(), String> {
    let warns = |threads: Option<usize>| {
        let count = threads.map(|threads| threads.to_string());
        let global: Vec<&str> = count.iter().flat_map(|count| ["--threads", count.as_str()]).collect();
        let output = succeeds(&[&global[..], &BENCH_SMALL[..], &["--repeats", "1"]].concat())?;
        Ok::<bool, String>(String::from_utf8_lossy(&output.stderr).contains(THREADS_NOTICE))
    };
    ensure(!warns(None)?, || "bench without --threads warns about its thread count".into())?;
    ensure(!warns(Some(1))?, || "bench on one thread warns about its thread count".into())?;
    let Ok(available) = std::thread::available_parallelism().map(|available| available.get()) else {
        return Ok(());
    };
    let threads_max = zo0k::parallel::THREADS_MAX;
    ensure(!warns(Some(available.min(threads_max)))?, || {
        format!("bench warns about --threads {available}, which this machine has")
    })?;
    if available < threads_max {
        ensure(warns(Some(available + 1))?, || {
            format!("bench does not warn about --threads {}, which this machine has not", available + 1)
        })?;
    }
    Ok(())
}

const GPU_START_SECONDS_MAX: f64 = 60.0;
const PARAMS_WITHOUT_POW: &str = "{\"num_variables\":8,\"stages\":[{\"folding\":4,\"domain_size\":2048,\"queries\":11},\
     {\"folding\":3,\"domain_size\":2048,\"queries\":10}],\"security_bits\":30,\"pow_bits\":0,\"johnson_slack\":0.02}";
const R1CS_PARAMS_WITHOUT_POW: &str = "{\"num_variables\":5,\"stages\":[{\"folding\":2,\"domain_size\":1024,\
     \"queries\":100}],\"security_bits\":24,\"pow_bits\":0,\"johnson_slack\":0.0002}";

fn gpu_commits(report: &Json, run: &str) -> Result<(f64, String), String> {
    let commits = report.number(&["gpu_commits"])?;
    let tier = report.text(&["gpu_commit_tier"])?.to_string();
    let known = ["none", "soft", "clmad"].contains(&tier.as_str());
    ensure(commits >= 0.0 && commits.fract() == 0.0 && known && (commits == 0.0 || tier != "none"), || {
        format!("{run} reports {commits} device commits on the multiply tier {tier:?}")
    })?;
    Ok((commits, tier))
}

fn gpu_commit_tier() -> Result<&'static str, String> {
    let tier = crate::gpu_commit::variants()?.first().map_or("none", |variant| variant.tier.name());
    assert!(!tier.is_empty());
    Ok(tier)
}

fn gpu_start(report: &Json, run: &str, on_gpu: bool) -> Result<(), String> {
    let detect_seconds = report.number(&["gpu_detect_seconds"])?;
    let warm_seconds = report.number(&["gpu_warm_seconds"])?;
    if !on_gpu {
        let (commits, tier) = gpu_commits(report, run)?;
        ensure(commits == 0.0 && tier == "none", || {
            format!("{run} without --gpu reports {commits} device commits on the multiply tier {tier:?}")
        })?;
        return ensure(detect_seconds == 0.0 && warm_seconds == 0.0, || {
            format!(
                "{run} without --gpu reports {detect_seconds} s to detect a gpu and {warm_seconds} s to warm it"
            )
        });
    }
    let detected = detect_seconds > 0.0 && detect_seconds < GPU_START_SECONDS_MAX;
    let warmed = (0.0..GPU_START_SECONDS_MAX).contains(&warm_seconds);
    ensure(detected && warmed, || {
        format!("{run} --gpu reports {detect_seconds} s to detect the gpu and {warm_seconds} s to warm it")
    })
}

fn gpu_dispatches_are_of_proofs(r1cs: &[&str]) -> Result<(), String> {
    let scratch = Scratch::new("gpu-start");
    fs::create_dir(&scratch.0).map_err(|e| e.to_string())?;
    let (params, r1cs_params) = (scratch.0.join("params.json"), scratch.0.join("r1cs-params.json"));
    fs::write(&params, PARAMS_WITHOUT_POW).map_err(|e| e.to_string())?;
    fs::write(&r1cs_params, R1CS_PARAMS_WITHOUT_POW).map_err(|e| e.to_string())?;
    let params = params.to_str().ok_or("non-UTF-8 params path")?;
    let r1cs_params = r1cs_params.to_str().ok_or("non-UTF-8 params path")?;
    let bench = ["bench", "--params", params, "--repeats", "2", "--gpu"];
    let r1cs_bench = [r1cs, &["--params", r1cs_params, "--repeats", "2", "--gpu"]].concat();
    for (run, arguments) in [("bench", &bench[..]), ("r1cs-bench", &r1cs_bench[..])] {
        let report = document(&succeeds(arguments)?)?;
        gpu_start(&report, run, true)?;
        let dispatches = report.number(&["gpu_dispatches"])?;
        ensure(dispatches == 0.0, || {
            format!("{run} --gpu reports {dispatches} gpu dispatches for proofs that have no work for a gpu")
        })?;
        let (commits, tier) = gpu_commits(&report, run)?;
        ensure(commits == 0.0 && tier == gpu_commit_tier()?, || {
            format!("{run} --gpu reports {commits} device commits of small proofs on the tier {tier:?}")
        })?;
    }
    let seeded = ["bench", "--paper", "sublinear-16", "--seed", "0x4", "--gpu", "--repeats"];
    let (first, second) = (
        document(&succeeds(&[&seeded[..], &["1"]].concat())?)?,
        document(&succeeds(&[&seeded[..], &["2"]].concat())?)?,
    );
    let (once, twice) = (first.number(&["gpu_dispatches"])?, second.number(&["gpu_dispatches"])?);
    ensure(once > 0.0 && twice == 2.0 * once, || {
        format!(
            "bench --gpu reports {once} gpu dispatches for one proof and {twice} for the same proof twice"
        )
    })?;
    let ((once, tier), (twice, _)) = (gpu_commits(&first, "bench")?, gpu_commits(&second, "bench")?);
    let offered = gpu_commit_tier()? != "none";
    ensure((once >= 1.0) == offered && twice == 2.0 * once && tier == gpu_commit_tier()?, || {
        format!(
            "bench --gpu reports {once} device commits for one proof and {twice} for two on the tier {tier:?}"
        )
    })
}

pub fn gpu_flag() -> Result<(), String> {
    let base = ["bench", "--paper", "sublinear-16", "--repeats", "1"];
    let plain = document(&succeeds(&base)?)?;
    ensure(plain.text(&["gpu"])? == "none", || "bench without --gpu names a gpu".into())?;
    ensure(plain.number(&["gpu_dispatches"])? == 0.0, || "bench without --gpu uses a gpu".into())?;
    gpu_start(&plain, "bench", false)?;
    fails(&["analyze", "--paper", "sublinear-16", "--gpu"])?;
    fails(&["--gpu", "bench", "--paper", "sublinear-16"])?;
    let data = Path::new(ROOT).join("examples/r1cs");
    let (instance, witness) = (data.join("instance.json"), data.join("witness.json"));
    let instance = instance.to_str().ok_or("non-UTF-8 instance path")?;
    let witness = witness.to_str().ok_or("non-UTF-8 witness path")?;
    let r1cs_base = ["r1cs-bench", "--instance", instance, "--witness", witness];
    let r1cs = [&r1cs_base[..], &["--security", "24", "--repeats", "1"]].concat();
    let plain = document(&succeeds(&r1cs)?)?;
    ensure(plain.text(&["gpu"])? == "none", || "r1cs-bench without --gpu names a gpu".into())?;
    ensure(plain.number(&["gpu_dispatches"])? == 0.0, || "r1cs-bench without --gpu uses a gpu".into())?;
    gpu_start(&plain, "r1cs-bench", false)?;
    let (bench_on_gpu, r1cs_on_gpu) = ([&base[..], &["--gpu"]].concat(), [&r1cs[..], &["--gpu"]].concat());
    let Some(gpu) = crate::gpu::device() else {
        fails(&bench_on_gpu)?;
        fails(&r1cs_on_gpu)?;
        return Ok(());
    };
    let report = document(&succeeds(&bench_on_gpu)?)?;
    ensure(report.text(&["gpu"])? == gpu.name(), || "bench --gpu names another gpu".into())?;
    ensure(report.number(&["gpu_dispatches"])? > 0.0, || "bench --gpu does not use the gpu".into())?;
    gpu_start(&report, "bench", true)?;
    let report = document(&succeeds(&r1cs_on_gpu)?)?;
    ensure(report.text(&["gpu"])? == gpu.name(), || "r1cs-bench --gpu names another gpu".into())?;
    gpu_start(&report, "r1cs-bench", true)?;
    gpu_dispatches_are_of_proofs(&r1cs_base)
}

pub fn gpu_hidden_device() -> Result<(), String> {
    if !cfg!(target_os = "linux") || crate::gpu::device().is_none() {
        return Ok(());
    }
    let arguments = ["bench", "--paper", "sublinear-16", "--repeats", "1", "--gpu"];
    let binary = binary()?;
    let output = Command::new(&binary)
        .args(arguments)
        .env("CUDA_VISIBLE_DEVICES", "")
        .output()
        .map_err(|e| format!("cannot run {}: {e}", binary.display()))?;
    let stderr = String::from_utf8_lossy(&output.stderr).replace('\n', " ");
    ensure(output.status.code() == Some(1), || {
        format!("zo0k {} with a hidden gpu ends with {}: {stderr}", arguments.join(" "), output.status)
    })?;
    ensure(stderr.contains(GPU_MISSING), || format!("zo0k --gpu with a hidden gpu prints {stderr:?}"))
}

pub fn isa_flag() -> Result<(), String> {
    let scratch = Scratch::new("isa");
    fs::create_dir(&scratch.0).map_err(|e| e.to_string())?;
    let detected_dir = scratch.0.join("detected");
    let portable_dir = scratch.0.join("portable");
    let detected_out = detected_dir.to_str().ok_or("non-UTF-8 path")?;
    let portable_out = portable_dir.to_str().ok_or("non-UTF-8 path")?;
    let detected = document(&succeeds(&[
        "bench",
        "--num-variables",
        "8",
        "--security",
        "30",
        "--repeats",
        "1",
        "--out",
        detected_out,
    ])?)?;
    ensure(detected.text(&["isa"])? == Isa::detect().name(), || "bench reports another default isa".into())?;
    succeeds(&["verify", detected_out, "--isa", "portable"])?;
    let portable = document(&succeeds(&[
        "bench",
        "--num-variables",
        "8",
        "--security",
        "30",
        "--repeats",
        "1",
        "--isa",
        "portable",
        "--out",
        portable_out,
    ])?)?;
    ensure(portable.text(&["isa"])? == "portable", || "bench --isa portable reports another isa".into())?;
    succeeds(&["verify", portable_out])?;
    fails(&["bench", "--num-variables", "8", "--isa", "bogus"])?;
    fails(&["analyze", "--num-variables", "8", "--isa", "portable"])?;
    fails(&["--isa", "portable", "bench", "--num-variables", "8"])?;
    for isa in Isa::ALL {
        if !isa.is_supported() {
            fails(&["bench", "--num-variables", "8", "--security", "30", "--isa", isa.name()])?;
        }
    }
    isa_flag_r1cs(&scratch)
}

fn isa_flag_r1cs(scratch: &Scratch) -> Result<(), String> {
    let proof_path = scratch.0.join("r1cs-portable.bin");
    let proof = proof_path.to_str().ok_or("non-UTF-8 proof path")?;
    let data = Path::new(ROOT).join("examples/r1cs");
    let instance = data.join("instance.json");
    let instance = instance.to_str().ok_or("non-UTF-8 instance path")?;
    let witness = data.join("witness.json");
    let witness = witness.to_str().ok_or("non-UTF-8 witness path")?;
    let bench = document(&succeeds(&[
        "r1cs-bench",
        "--instance",
        instance,
        "--witness",
        witness,
        "--security",
        "24",
        "--repeats",
        "1",
        "--isa",
        "portable",
        "--out",
        proof,
    ])?)?;
    ensure(bench.text(&["isa"])? == "portable", || "r1cs-bench --isa portable reports another isa".into())?;
    let verified = document(&succeeds(&[
        "r1cs-verify",
        "--instance",
        instance,
        "--proof",
        proof,
        "--security",
        "24",
        "--isa",
        "portable",
    ])?)?;
    ensure(verified.text(&["isa"])? == "portable", || "r1cs-verify --isa portable reports another isa".into())
}

pub fn serial_verifier() -> Result<(), String> {
    let scratch = Scratch::new("serial-verifier");
    let out = scratch.text();
    let base = ["--threads", "3", "bench", "--num-variables", "8", "--security", "30"];
    let report =
        document(&succeeds(&[&base[..], &["--repeats", "2", "--serial-verifier", "--out", out]].concat())?)?;
    ensure(report.number(&["threads"])? == 3.0, || "serial verifier changes the prover thread count".into())?;
    ensure(report.number(&["verifier_threads"])? == 1.0, || {
        "serial verifier ignores its thread limit".into()
    })?;
    let parallel_report = document(&succeeds(&[&base[..], &["--repeats", "1"]].concat())?)?;
    ensure(parallel_report.number(&["threads"])? == 3.0, || "bench changes its thread count".into())?;
    ensure(parallel_report.number(&["verifier_threads"])? == 3.0, || {
        "parallel bench reports wrong verifier_threads".into()
    })?;
    succeeds(&["--threads", "3", "verify", out, "--serial-verifier"])?;
    succeeds(&["--threads", "3", "verify", out])?;
    fails(&["--serial-verifier", "bench", "--num-variables", "8"])?;
    fails(&["analyze", "--num-variables", "8", "--serial-verifier"])?;
    fails(&["bench", "--num-variables", "8", "--serial-verifier=true"])?;
    fails(&["verify", out, "--serial-verifier", "--serial-verifier"])?;
    let path = scratch.0.join("proof.bin");
    let mut proof = fs::read(&path).map_err(|e| e.to_string())?;
    ensure(!proof.is_empty(), || "the saved proof is empty".into())?;
    proof.pop();
    fs::write(path, &proof).map_err(|e| e.to_string())?;
    fails(&["--threads", "3", "verify", out, "--serial-verifier"])?;
    serial_verifier_r1cs(&scratch)
}

fn serial_verifier_r1cs(scratch: &Scratch) -> Result<(), String> {
    let proof_path = scratch.0.join("r1cs.bin");
    let proof = proof_path.to_str().ok_or("non-UTF-8 proof path")?;
    let data = Path::new(ROOT).join("examples/r1cs");
    let instance = data.join("instance.json");
    let instance = instance.to_str().ok_or("non-UTF-8 instance path")?;
    let witness = data.join("witness.json");
    let witness = witness.to_str().ok_or("non-UTF-8 witness path")?;
    let bench_base = [
        "--threads",
        "3",
        "r1cs-bench",
        "--instance",
        instance,
        "--witness",
        witness,
        "--security",
        "24",
        "--repeats",
        "1",
    ];
    let serial_bench =
        document(&succeeds(&[&bench_base[..], &["--serial-verifier", "--out", proof]].concat())?)?;
    ensure(serial_bench.number(&["threads"])? == 3.0, || {
        "r1cs-bench --serial-verifier changes prover threads".into()
    })?;
    ensure(serial_bench.number(&["verifier_threads"])? == 1.0, || {
        "r1cs-bench --serial-verifier ignores verifier limit".into()
    })?;
    let parallel_bench = document(&succeeds(&bench_base)?)?;
    ensure(parallel_bench.number(&["verifier_threads"])? == 3.0, || {
        "r1cs-bench reports wrong parallel verifier_threads".into()
    })?;
    let verify_base =
        ["--threads", "3", "r1cs-verify", "--instance", instance, "--proof", proof, "--security", "24"];
    let serial_verify = document(&succeeds(&[&verify_base[..], &["--serial-verifier"]].concat())?)?;
    ensure(serial_verify.number(&["verifier_threads"])? == 1.0, || {
        "r1cs-verify --serial-verifier ignores verifier limit".into()
    })?;
    let parallel_verify = document(&succeeds(&verify_base)?)?;
    ensure(parallel_verify.number(&["verifier_threads"])? == 3.0, || {
        "r1cs-verify reports wrong parallel verifier_threads".into()
    })?;
    let mut bytes = fs::read(&proof_path).map_err(|e| e.to_string())?;
    ensure(!bytes.is_empty(), || "the saved R1CS proof is empty".into())?;
    bytes.pop();
    fs::write(&proof_path, &bytes).map_err(|e| e.to_string())?;
    fails(&[&verify_base[..], &["--serial-verifier"]].concat())?;
    Ok(())
}

pub fn bench_with_keccak() -> Result<(), String> {
    let scratch = Scratch::new("keccak");
    let out = scratch.text();
    let arguments = [
        "bench",
        "--num-variables",
        "6",
        "--security",
        "24",
        "--repeats",
        "1",
        "--field",
        "gf2_128",
        "--hash",
        "keccak256",
        "--out",
        out,
    ];
    let report = document(&succeeds(&arguments)?)?;
    ensure(report.number(&["soundness_bits"])? >= 24.0, || "bench over gf2_128 misses its target".into())?;
    let verify = succeeds(&["verify", out])?;
    let printed = String::from_utf8_lossy(&verify.stdout);
    ensure(printed.contains("keccak256") && printed.contains("gf2_128"), || {
        format!("verify prints {printed:?}")
    })?;
    fails(&["verify", &scratch.0.join("missing").to_string_lossy()])?;
    Ok(())
}

pub fn search_is_admissible() -> Result<(), String> {
    let scratch = Scratch::new("search");
    fs::create_dir_all(&scratch.0).map_err(|e| e.to_string())?;
    let file = scratch.0.join("parameters.json");
    let file_text = file.to_str().ok_or("path")?.to_string();
    for (stages, variant) in [("1", None), ("2", None), ("2", Some("--baseline"))] {
        let mut arguments = vec![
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
        arguments.extend(variant);
        let search = succeeds(&arguments)?;
        fs::write(&file, &search.stdout).map_err(|e| e.to_string())?;
        let mut arguments = vec!["analyze", "--params", &file_text];
        arguments.extend(variant);
        let analysis = document(&succeeds(&arguments)?)?;
        let count: usize = stages.parse().map_err(|_| "stage count")?;
        ensure(analysis.len(&["layout", "stages"])? == count, || {
            format!("the analysis has another stage count than {count}")
        })?;
        ensure(analysis.number(&["soundness", "total_bits"])? >= 40.0, || {
            "a searched schedule misses 40 bits".into()
        })?;
        ensure(analysis.number(&["costs", "iop_bytes"])? <= (5 * 32 * 4096) as f64, || {
            "a searched schedule exceeds its budget".into()
        })?;
        ensure(analysis.number(&["parameters", "num_variables"])? == 12.0, || {
            "parameters do not round trip".into()
        })?;
    }
    let text = fs::read_to_string(&file).map_err(|e| e.to_string())?;
    ensure(text.contains("\"pow_bits\""), || "searched parameters have no pow_bits".into())?;
    fs::write(&file, text.replacen("\"pow_bits\"", "\"pow\"", 1)).map_err(|e| e.to_string())?;
    fails(&["analyze", "--params", &file_text, "--baseline"])?;
    fs::write(&file, text.replacen('{', "{\"extra\": 1,", 1)).map_err(|e| e.to_string())?;
    fails(&["analyze", "--params", &file_text, "--baseline"])?;
    Ok(())
}

pub fn paper_rows() -> Result<(), String> {
    let analysis = document(&succeeds(&["analyze", "--paper", "polylog-26"])?)?;
    ensure(analysis.number(&["costs", "iop_bytes"])? == 10_737_129_704.0, || {
        "polylog-26 has another proof length".into()
    })?;
    fails(&["analyze", "--paper", "polylog-27"])?;
    fails(&["analyze"])?;
    fails(&["analyze", "--paper", "polylog-26", "--security", "80"])?;
    fails(&["analyze", "--num-variables", "34"])?;
    fails(&["analyze", "--num-variables", "10", "--security", "4294967295"])?;
    for num_variables in ["2", "8", "12"] {
        succeeds(&["analyze", "--num-variables", num_variables, "--baseline"])?;
    }
    let missed = fails(&["analyze", "--paper", "polylog-20", "--field", "gf2_128"])?;
    let stderr = String::from_utf8_lossy(&missed.stderr);
    ensure(stderr.contains("above the target 2^-100"), || format!("a missed target prints {stderr:?}"))?;
    let bits = document(&missed)?.number(&["soundness", "total_bits"])?;
    ensure((47.0..48.0).contains(&bits), || format!("polylog-20 over gf2_128 has {bits} bits"))?;
    fails(&["bench", "--paper", "polylog-20", "--field", "gf2_128"])?;
    Ok(())
}

pub fn small_field_search() -> Result<(), String> {
    let scratch = Scratch::new("search-gf2-128");
    fs::create_dir_all(&scratch.0).map_err(|e| e.to_string())?;
    let options = [
        "search",
        "--field",
        "gf2_128",
        "--num-variables",
        "12",
        "--stages",
        "2",
        "--pow-bits",
        "8",
        "--max-pow-bits",
    ];
    fails(&[&options[..], &["0"]].concat())?;
    let found = succeeds(&[&options[..], &["16"]].concat())?;
    let file = scratch.0.join("parameters.json");
    fs::write(&file, &found.stdout).map_err(|e| e.to_string())?;
    let parameters = document(&found)?;
    ensure(parameters.number(&["johnson_slack"])? > 0.0002, || "the search keeps the smallest slack".into())?;
    let bits = parameters.number(&["stages", "0", "sumcheck_pow_bits"])?;
    ensure((1.0..=16.0).contains(&bits), || format!("the first sumcheck grinds {bits} bits"))?;
    let file = file.to_str().ok_or("path")?;
    let analysis = document(&succeeds(&["analyze", "--params", file, "--field", "gf2_128"])?)?;
    ensure(analysis.number(&["soundness", "total_bits"])? >= 100.0, || "the search misses 100 bits".into())?;
    succeeds(&["bench", "--params", file, "--repeats", "1", "--field", "gf2_128"])?;
    succeeds(&["analyze", "--params", file])?;
    Ok(())
}

pub fn paper_reproduction() -> Result<(), String> {
    let root = Path::new(ROOT);
    let scratch = Scratch::new("paper");
    let configurations = root.join("paper");
    succeeds(&["paper", "--configurations", &configurations.to_string_lossy(), "--out", scratch.text()])?;
    paper_outputs_match(&scratch.0, &configurations)
}

pub fn paper_outputs_match(produced: &Path, recorded: &Path) -> Result<(), String> {
    let read = |directory: &Path, file: &str| {
        fs::read_to_string(directory.join(file)).map_err(|e| format!("{file}: {e}"))
    };
    let file = "scaling-tables.tex";
    ensure(read(produced, file)? == read(recorded, file)?, || format!("paper/{file} is out of date"))?;
    let file = "frontiers.csv";
    let (actual, expected) = (read(produced, file)?, read(recorded, file)?);
    ensure(actual.lines().count() == expected.lines().count(), || {
        "frontiers.csv has another line count".into()
    })?;
    ensure(actual.lines().next() == expected.lines().next(), || "frontiers.csv has another header".into())?;
    for (line, (actual, expected)) in actual.lines().zip(expected.lines()).enumerate().skip(1) {
        let (actual, expected): (Vec<&str>, Vec<&str>) =
            (actual.split(',').collect(), expected.split(',').collect());
        ensure(actual.len() == 5 && expected.len() == 5, || {
            format!("frontiers.csv line {line} has another shape")
        })?;
        ensure((&actual[..3], actual[4]) == (&expected[..3], expected[4]), || {
            format!("frontiers.csv line {line}: {actual:?}")
        })?;
        let size = |fields: &[&str]| fields[3].parse::<f64>().map_err(|e| e.to_string());
        let difference = (size(&actual)? - size(&expected)?).abs();
        ensure(difference < 0.002, || format!("frontiers.csv line {line}: {actual:?} and {expected:?}"))?;
    }
    Ok(())
}

pub fn sparse_r1cs() -> Result<(), String> {
    let scratch = Scratch::new("sparse-r1cs");
    fs::create_dir(&scratch.0).map_err(|error| error.to_string())?;
    let proof = scratch.0.join("r1cs.bin");
    let proof = proof.to_str().ok_or("non-UTF-8 proof path")?;
    let data = Path::new(ROOT).join("examples/r1cs");
    let instance = data.join("instance.json");
    let instance = instance.to_str().ok_or("non-UTF-8 instance path")?;
    let witness = data.join("witness.json");
    let witness = witness.to_str().ok_or("non-UTF-8 witness path")?;
    let bench = succeeds(&[
        "r1cs-bench",
        "--instance",
        instance,
        "--witness",
        witness,
        "--security",
        "24",
        "--repeats",
        "1",
        "--out",
        proof,
    ])?;
    let report = document(&bench)?;
    ensure(report.number(&["argument_bytes"])? > 32.0, || "R1CS argument is empty".into())?;
    ensure(report.number(&["composed_round_soundness_bits"])? >= 24.0, || {
        "the reported composition must satisfy the requested round-by-round bound".into()
    })?;
    ensure(report.number(&["public_matrix_evaluation_seconds"])? >= 0.0, || {
        "matrix evaluation is not measured separately".into()
    })?;
    succeeds(&["r1cs-verify", "--instance", instance, "--proof", proof, "--security", "24"])?;
    let wrong_witness = scratch.0.join("wrong-witness.json");
    fs::write(&wrong_witness, b"[1,0]").map_err(|error| error.to_string())?;
    let wrong_witness = wrong_witness.to_str().ok_or("non-UTF-8 witness path")?;
    fails(&["r1cs-bench", "--instance", instance, "--witness", wrong_witness, "--security", "24"])?;
    let wrong_instance = scratch.0.join("wrong-instance.json");
    let source = fs::read_to_string(instance).map_err(|error| error.to_string())?;
    fs::write(&wrong_instance, source.replace("\"public\": [1]", "\"public\": [0]"))
        .map_err(|error| error.to_string())?;
    let wrong_instance = wrong_instance.to_str().ok_or("non-UTF-8 instance path")?;
    fails(&["r1cs-verify", "--instance", wrong_instance, "--proof", proof, "--security", "24"])?;
    fails(&[
        "r1cs-bench",
        "--instance",
        instance,
        "--witness",
        witness,
        "--security",
        "24",
        "--repeats",
        "1",
        "--out",
        proof,
    ])?;
    sparse_r1cs_variants(&scratch, instance, witness)
}

fn sparse_r1cs_variants(scratch: &Scratch, instance: &str, witness: &str) -> Result<(), String> {
    let bad_field = scratch.0.join("bad-field.json");
    fs::write(&bad_field, b"[2, 1]").map_err(|error| error.to_string())?;
    let bad_field = bad_field.to_str().ok_or("non-UTF-8 witness path")?;
    fails(&["r1cs-bench", "--instance", instance, "--witness", bad_field, "--security", "24"])?;
    let proof_k = scratch.0.join("r1cs-keccak.bin");
    let proof_k = proof_k.to_str().ok_or("non-UTF-8 proof path")?;
    let hex_witness = scratch.0.join("hex-witness.json");
    fs::write(&hex_witness, b"[\"01000000000000000000000000000000\", \"01000000000000000000000000000000\"]")
        .map_err(|error| error.to_string())?;
    let hex_witness = hex_witness.to_str().ok_or("non-UTF-8 witness path")?;
    succeeds(&[
        "--field",
        "gf2_128",
        "--hash",
        "keccak256",
        "r1cs-bench",
        "--instance",
        instance,
        "--witness",
        hex_witness,
        "--security",
        "24",
        "--repeats",
        "1",
        "--out",
        proof_k,
    ])?;
    let verified = document(&succeeds(&[
        "--field",
        "gf2_128",
        "--hash",
        "keccak256",
        "r1cs-verify",
        "--instance",
        instance,
        "--proof",
        proof_k,
        "--security",
        "24",
    ])?)?;
    ensure(verified.number(&["composed_round_soundness_bits"])? >= 24.0, || {
        "r1cs-verify report misses composed bound".into()
    })?;
    fails(&["r1cs-verify", "--instance", instance, "--proof", proof_k, "--security", "24"])?;
    let params_file = scratch.0.join("r1cs-params.json");
    let params_text = params_file.to_str().ok_or("non-UTF-8 params path")?;
    fs::write(
        &params_file,
        b"{\"num_variables\":5,\"stages\":[{\"folding\":2,\"domain_size\":1024,\"queries\":100}],\
          \"security_bits\":24,\"pow_bits\":0,\"johnson_slack\":0.0002}",
    )
    .map_err(|error| error.to_string())?;
    let proof_p = scratch.0.join("r1cs-params.bin");
    let proof_p = proof_p.to_str().ok_or("non-UTF-8 proof path")?;
    succeeds(&[
        "r1cs-bench",
        "--instance",
        instance,
        "--witness",
        witness,
        "--params",
        params_text,
        "--repeats",
        "1",
        "--out",
        proof_p,
    ])?;
    succeeds(&["r1cs-verify", "--instance", instance, "--proof", proof_p, "--params", params_text])?;
    fails(&[
        "r1cs-verify",
        "--instance",
        instance,
        "--proof",
        proof_p,
        "--params",
        params_text,
        "--security",
        "24",
    ])?;
    Ok(())
}

fn no_zk_r1cs_keccak(scratch: &Scratch, instance: &str) -> Result<(), String> {
    let hex_witness = scratch.0.join("hex-witness-nozk.json");
    fs::write(&hex_witness, b"[\"01000000000000000000000000000000\", \"01000000000000000000000000000000\"]")
        .map_err(|error| error.to_string())?;
    let hex_witness = hex_witness.to_str().ok_or("non-UTF-8 witness path")?;
    let proof_k = scratch.0.join("r1cs-nozk-keccak.bin");
    let proof_k = proof_k.to_str().ok_or("non-UTF-8 proof path")?;
    let common = ["--field", "gf2_128", "--hash", "keccak256"];
    let bench = [
        &common[..],
        &[
            "r1cs-bench",
            "--instance",
            instance,
            "--witness",
            hex_witness,
            "--security",
            "24",
            "--repeats",
            "1",
            "--no-zk",
            "--out",
            proof_k,
        ],
    ]
    .concat();
    let verify = [
        &common[..],
        &["r1cs-verify", "--instance", instance, "--proof", proof_k, "--security", "24", "--no-zk"],
    ]
    .concat();
    succeeds(&bench)?;
    succeeds(&verify)?;
    Ok(())
}

fn no_zk_r1cs(scratch: &Scratch) -> Result<(), String> {
    let data = Path::new(ROOT).join("examples/r1cs");
    let instance = data.join("instance.json");
    let instance = instance.to_str().ok_or("non-UTF-8 instance path")?;
    let witness = data.join("witness.json");
    let witness = witness.to_str().ok_or("non-UTF-8 witness path")?;
    let zk_proof = scratch.0.join("r1cs-zk.bin");
    let zk_proof = zk_proof.to_str().ok_or("non-UTF-8 proof path")?;
    let base_proof = scratch.0.join("r1cs-no-zk.bin");
    let base_proof = base_proof.to_str().ok_or("non-UTF-8 proof path")?;
    let base =
        ["r1cs-bench", "--instance", instance, "--witness", witness, "--security", "24", "--repeats", "1"];
    let zk_report = document(&succeeds(&[&base[..], &["--out", zk_proof]].concat())?)?;
    let base_report = document(&succeeds(&[&base[..], &["--no-zk", "--out", base_proof]].concat())?)?;
    ensure(base_report.text(&["variant"])? == "baseline", || "r1cs-bench --no-zk wrong variant".into())?;
    ensure(
        base_report.number(&["committed_variables"])? < zk_report.number(&["committed_variables"])?,
        || "non-ZK R1CS did not shrink committed variables".into(),
    )?;
    ensure(base_report.number(&["argument_bytes"])? < zk_report.number(&["argument_bytes"])?, || {
        "non-ZK R1CS proof is not smaller than ZK".into()
    })?;
    let verify_base = ["r1cs-verify", "--instance", instance, "--proof", base_proof, "--security", "24"];
    let verified = document(&succeeds(&[&verify_base[..], &["--no-zk", "--serial-verifier"]].concat())?)?;
    ensure(verified.text(&["variant"])? == "baseline", || "r1cs-verify --no-zk wrong variant".into())?;
    fails(&verify_base)?;
    fails(&["r1cs-verify", "--instance", instance, "--proof", zk_proof, "--security", "24", "--no-zk"])?;
    no_zk_r1cs_keccak(scratch, instance)
}

fn no_zk_search_and_analyze(scratch: &Scratch) -> Result<(), String> {
    let paper_report =
        document(&succeeds(&["bench", "--paper", "sublinear-16", "--no-zk", "--repeats", "1"])?)?;
    ensure(paper_report.text(&["variant"])? == "baseline", || "paper no-zk variant".into())?;
    let a1 = succeeds(&["analyze", "--paper", "sublinear-16", "--baseline"])?;
    let a2 = succeeds(&["analyze", "--paper", "sublinear-16", "--no-zk"])?;
    ensure(a1.stdout == a2.stdout, || "analyze --no-zk differs from --baseline".into())?;
    fails(&["analyze", "--paper", "sublinear-16", "--baseline", "--no-zk"])?;
    fails(&["search", "--num-variables", "12", "--baseline", "--no-zk"])?;
    let searched = succeeds(&[
        "search",
        "--num-variables",
        "12",
        "--security",
        "40",
        "--pow-bits",
        "8",
        "--stages",
        "2",
        "--no-zk",
    ])?;
    let params_file = scratch.0.join("no-zk-params.json");
    fs::write(&params_file, &searched.stdout).map_err(|e| e.to_string())?;
    let params_text = params_file.to_str().ok_or("path")?;
    succeeds(&["bench", "--params", params_text, "--no-zk", "--repeats", "1"])?;
    Ok(())
}

pub fn no_zk() -> Result<(), String> {
    let scratch = Scratch::new("no-zk");
    let zk_out = scratch.0.join("zk");
    let base_out = scratch.0.join("baseline");
    fs::create_dir(&scratch.0).map_err(|e| e.to_string())?;
    let zk_text = zk_out.to_str().ok_or("path")?;
    let base_text = base_out.to_str().ok_or("path")?;
    let zk_report = document(&succeeds(&[
        "bench",
        "--num-variables",
        "8",
        "--security",
        "30",
        "--repeats",
        "1",
        "--out",
        zk_text,
    ])?)?;
    let base_report = document(&succeeds(&[
        "--threads",
        "3",
        "bench",
        "--num-variables",
        "8",
        "--security",
        "30",
        "--repeats",
        "2",
        "--no-zk",
        "--serial-verifier",
        "--out",
        base_text,
    ])?)?;
    ensure(zk_report.text(&["variant"])? == "zero_knowledge", || "zk bench variant".into())?;
    ensure(base_report.text(&["variant"])? == "baseline", || "no-zk bench variant".into())?;
    ensure(base_report.number(&["verifier_threads"])? == 1.0, || "no-zk serial verifier threads".into())?;
    ensure(base_report.number(&["soundness_bits"])? >= 30.0, || "no-zk soundness".into())?;
    ensure(base_report.number(&["argument_bytes"])? < zk_report.number(&["argument_bytes"])?, || {
        "no-zk argument is not smaller than zk".into()
    })?;
    let verify = succeeds(&["verify", base_text])?;
    let printed = String::from_utf8_lossy(&verify.stdout);
    ensure(printed.contains("non-ZK proof is valid") && printed.contains("soundness error of 2^-3"), || {
        format!("verify prints {printed:?}")
    })?;
    let statement_file = base_out.join("statement.json");
    let statement = fs::read_to_string(&statement_file).map_err(|e| e.to_string())?;
    fs::write(&statement_file, statement.replacen("\"baseline\"", "\"zero_knowledge\"", 1))
        .map_err(|e| e.to_string())?;
    fails(&["verify", base_text])?;
    fs::write(&statement_file, statement.replacen("\"baseline\"", "\"bogus\"", 1))
        .map_err(|e| e.to_string())?;
    fails(&["verify", base_text])?;
    fs::write(&statement_file, &statement).map_err(|e| e.to_string())?;
    succeeds(&["verify", base_text])?;
    no_zk_search_and_analyze(&scratch)?;
    no_zk_r1cs(&scratch)
}

const LINT_MANIFEST: &str = "[package]\nname = \"c\"\nversion = \"0.1.0\"\nedition = \"2024\"\n";
type LintCase = (&'static str, &'static [(&'static str, &'static str)], usize);
const LINT_CASES: [LintCase; 10] = [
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
    ("reason", &[("src/lib.rs", "#[allow(dead_code, reason = \"free text\")]\nfn f() {}\n")], 1),
    ("quoted-table", &[("Cargo.toml", "[\"dependencies\"]\nrand = \"0.8\"\n")], 1),
    ("dotted-key", &[("Cargo.toml", "target.x.dependencies.libc = \"0.2\"\n")], 1),
    ("config-comment", &[(".cargo/config", "# x\n")], 1),
    ("python", &[("tools/gen.py", "")], 1),
    ("hashbang", &[("wasm/run.mjs", "#! free text\n")], 1),
    ("require", &[("wasm/run.mjs", "import { createRequire } from 'node:module';\n")], 2),
    ("builtin-import", &[("wasm/run.mjs", "import { spawn } from 'node:child_process';\n")], 1),
];

pub fn lint_rejects_spellings() -> Result<(), String> {
    let current = std::env::current_exe().map_err(|e| format!("no current executable: {e}"))?;
    let lint = current.with_file_name(format!("lint{}", std::env::consts::EXE_SUFFIX));
    ensure(lint.is_file(), || {
        format!("{} is missing: build it with cargo build --release --bins", lint.display())
    })?;
    assert!(LINT_CASES.iter().all(|(name, files, _)| !name.is_empty() && !files.is_empty()));
    assert!(LINT_CASES.iter().any(|&(_, _, findings)| findings == 0));
    let scratch = Scratch::new("lint");
    for (name, files, findings) in LINT_CASES {
        let root = scratch.0.join(name);
        for (file, text) in files {
            let path = root.join(file);
            let directory = path.parent().ok_or("a file without a directory")?;
            fs::create_dir_all(directory).map_err(|e| format!("{}: {e}", directory.display()))?;
            fs::write(&path, text).map_err(|e| format!("{}: {e}", path.display()))?;
        }
        let output = Command::new(&lint)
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
