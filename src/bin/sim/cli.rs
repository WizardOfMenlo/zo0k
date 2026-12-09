use crate::json::{Json, parse};
use crate::report::ensure;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::SystemTime;
use zo0k::arch::Isa;

const ROOT: &str = env!("CARGO_MANIFEST_DIR");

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

fn document(output: &Output) -> Result<Json, String> {
    let text = std::str::from_utf8(&output.stdout).map_err(|e| e.to_string())?;
    parse(text).map_err(|e| format!("the output is not JSON ({e}): {text}"))
}

struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let directory = std::env::temp_dir().join(format!("zo0k-sim-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&directory);
        assert!(!directory.exists());
        Self(directory)
    }

    fn text(&self) -> &str {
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

pub fn gpu_flag() -> Result<(), String> {
    let base = ["bench", "--paper", "sublinear-16", "--repeats", "1"];
    let plain = document(&succeeds(&base)?)?;
    ensure(plain.text(&["gpu"])? == "none", || "bench without --gpu names a gpu".into())?;
    ensure(plain.number(&["gpu_dispatches"])? == 0.0, || "bench without --gpu uses a gpu".into())?;
    fails(&["analyze", "--paper", "sublinear-16", "--gpu"])?;
    fails(&["--gpu", "bench", "--paper", "sublinear-16"])?;
    let data = Path::new(ROOT).join("examples/r1cs");
    let (instance, witness) = (data.join("instance.json"), data.join("witness.json"));
    let instance = instance.to_str().ok_or("non-UTF-8 instance path")?;
    let witness = witness.to_str().ok_or("non-UTF-8 witness path")?;
    let r1cs =
        ["r1cs-bench", "--instance", instance, "--witness", witness, "--security", "24", "--repeats", "1"];
    ensure(document(&succeeds(&r1cs)?)?.text(&["gpu"])? == "none", || {
        "r1cs-bench without --gpu names a gpu".into()
    })?;
    let (bench_on_gpu, r1cs_on_gpu) = ([&base[..], &["--gpu"]].concat(), [&r1cs[..], &["--gpu"]].concat());
    let Some(gpu) = crate::gpu::device() else {
        fails(&bench_on_gpu)?;
        fails(&r1cs_on_gpu)?;
        return Ok(());
    };
    let report = document(&succeeds(&bench_on_gpu)?)?;
    ensure(report.text(&["gpu"])? == gpu.name(), || "bench --gpu names another gpu".into())?;
    ensure(report.number(&["gpu_dispatches"])? > 0.0, || "bench --gpu does not use the gpu".into())?;
    let report = document(&succeeds(&r1cs_on_gpu)?)?;
    ensure(report.text(&["gpu"])? == gpu.name(), || "r1cs-bench --gpu names another gpu".into())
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
    let read = |directory: &Path, file: &str| {
        fs::read_to_string(directory.join(file)).map_err(|e| format!("{file}: {e}"))
    };
    let file = "scaling-tables.tex";
    ensure(read(&scratch.0, file)? == read(&configurations, file)?, || {
        format!("paper/{file} is out of date")
    })?;
    let file = "frontiers.csv";
    let (actual, expected) = (read(&scratch.0, file)?, read(&configurations, file)?);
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
