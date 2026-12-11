use crate::{Result, args::Matches};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::time::Instant;
use zo0k::json::{self, FromJson, ToJson, Unknown, Value, object, required};
use zo0k::r1cs::{self, R1cs, SparseEntry, SparseMatrix};
use zo0k::{Hasher, Parameters, Proof, Protocol, Rng, RsField, Variant};

const INSTANCE_FIELDS: [&str; 6] = ["rows", "witness_len", "public", "A", "B", "C"];

fn field<F: RsField>(value: &Value) -> Result<F> {
    assert!(F::BYTES <= 32);
    if let Value::Unsigned(digit @ 0..=1) = value {
        return Ok(F::from_integer(*digit as usize));
    }
    let Value::String(text) = value else {
        return Err(format!("expected 0, 1, or {} hexadecimal digits", 2 * F::BYTES).into());
    };
    if text.len() != 2 * F::BYTES || !text.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!("expected 0, 1, or {} hexadecimal digits", 2 * F::BYTES).into());
    }
    let mut bytes = [0u8; 32];
    for i in 0..F::BYTES {
        bytes[i] = u8::from_str_radix(&text[2 * i..2 * i + 2], 16)?;
    }
    assert_eq!(text.len(), 2 * F::BYTES);
    Ok(F::from_bytes(&bytes[..F::BYTES]).ok_or("a field element is not encoded canonically")?)
}

fn elements<F: RsField>(value: &Value) -> Result<Vec<F>> {
    let values = value.as_array().ok_or("expected an array of field elements")?;
    values.iter().map(field).collect()
}

fn matrix<F: RsField>(value: &Value, rows: usize, columns: usize) -> Result<SparseMatrix<F>> {
    let entries = value.as_array().ok_or("expected an array of [row, column, value] entries")?;
    let mut parsed = Vec::with_capacity(entries.len());
    for entry in entries {
        match entry.as_array().map(Vec::as_slice) {
            Some([row, column, value]) => parsed.push(SparseEntry {
                row: usize::from_json(row)?,
                column: usize::from_json(column)?,
                value: field::<F>(value)?,
            }),
            _ => return Err("expected a sparse entry [row, column, value]".into()),
        }
    }
    assert_eq!(parsed.len(), entries.len());
    Ok(SparseMatrix::new(rows, columns, parsed)?)
}

fn instance<F: RsField>(path: &Path) -> Result<R1cs<F>> {
    let value = json::parse(&fs::read(path)?)?;
    let [rows, witness_len, public, a, b, c] =
        json::fields(&value, INSTANCE_FIELDS, Unknown::Deny, json::Shape::Object)?;
    let rows: usize = required(rows, "rows")?;
    let witness_len: usize = required(witness_len, "witness_len")?;
    let public = elements(public.ok_or("missing public input array")?)?;
    let columns = public.len().checked_add(witness_len).ok_or("R1CS column count overflow")?;
    let a = matrix(a.ok_or("missing matrix A")?, rows, columns)?;
    let b = matrix(b.ok_or("missing matrix B")?, rows, columns)?;
    let c = matrix(c.ok_or("missing matrix C")?, rows, columns)?;
    Ok(R1cs::new(public, witness_len, a, b, c)?)
}

fn hex<F: RsField>(value: F) -> String {
    assert!(F::BYTES <= 32);
    let mut bytes = [0u8; 32];
    value.write_bytes(&mut bytes[..F::BYTES]);
    let mut out = String::with_capacity(2 * F::BYTES);
    for &byte in &bytes[..F::BYTES] {
        use std::fmt::Write;
        write!(&mut out, "{byte:02x}").expect("writing to String cannot fail");
    }
    assert_eq!(out.len(), 2 * F::BYTES);
    out
}

fn protocol<F: RsField, H: Hasher>(r1cs: &R1cs<F>, matches: &Matches) -> Result<Protocol<F, H>> {
    let variant = if matches.flag("no-zk") { Variant::Baseline } else { Variant::ZeroKnowledge };
    let n = r1cs.num_variables_for(variant);
    let parameters: Parameters = match matches.path("params") {
        Some(path) => json::from_slice(&fs::read(path)?)?,
        None => {
            let target = matches.bits("security").ok_or("missing security target")?;
            let opening_target = target.checked_add(1).ok_or("R1CS security target overflows")?;
            let mut parameters = Parameters::standard_for(n, opening_target, variant, F::SIZE)?;
            parameters.security_bits = target;
            parameters
        }
    };
    if n != parameters.num_variables {
        return Err(format!("the R1CS commitment needs 2^{n} committed entries").into());
    }
    let cpu = crate::cpu(matches.isa("isa"))?;
    Ok(Protocol::with_variant(parameters, variant)?.with_cpu(cpu))
}

struct Verified<F> {
    alpha: Vec<F>,
    folding_challenges: usize,
    prepare_seconds: f64,
    public_input_evaluation_seconds: f64,
    witness_matrix_evaluation_seconds: f64,
    finish_seconds: f64,
}

fn verify_timed<F: RsField, H: Hasher>(
    system: &R1cs<F>,
    protocol: &Protocol<F, H>,
    proof: &Proof,
) -> Result<Verified<F>> {
    let start = Instant::now();
    let pending = r1cs::start_verify(system, protocol, proof)?;
    let prepare_seconds = start.elapsed().as_secs_f64();
    let alpha = pending.alpha().to_vec();
    let start = Instant::now();
    let public_inputs = system.evaluate_public_inputs(&alpha)?;
    let public_input_evaluation_seconds = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let query = r1cs::prepare_opening(pending, public_inputs)?;
    let opening_seconds = start.elapsed().as_secs_f64();
    let folding_challenges = query.folding_challenges().len();
    let start = Instant::now();
    let evaluated = system.evaluate_witness_matrices(&query)?;
    let witness_matrix_evaluation_seconds = start.elapsed().as_secs_f64();
    let start = Instant::now();
    r1cs::finish_verify(query, evaluated)?;
    let finish_seconds = opening_seconds + start.elapsed().as_secs_f64();
    Ok(Verified {
        alpha,
        folding_challenges,
        prepare_seconds,
        public_input_evaluation_seconds,
        witness_matrix_evaluation_seconds,
        finish_seconds,
    })
}

fn median(mut values: Vec<f64>) -> f64 {
    assert!(!values.is_empty());
    assert!(values.iter().all(|x| x.is_finite() && *x >= 0.0));
    values.sort_by(f64::total_cmp);
    (values[(values.len() - 1) / 2] + values[values.len() / 2]) / 2.0
}

struct BenchSamples {
    prover: Vec<f64>,
    verifier: Vec<f64>,
    matrix: Vec<f64>,
    public_input: Vec<f64>,
    witness_matrix: Vec<f64>,
    reduction: Vec<f64>,
    opening: Vec<f64>,
    sizes: Vec<f64>,
}

impl BenchSamples {
    fn with_capacity(repeats: usize) -> Self {
        Self {
            prover: Vec::with_capacity(repeats),
            verifier: Vec::with_capacity(repeats),
            matrix: Vec::with_capacity(repeats),
            public_input: Vec::with_capacity(repeats),
            witness_matrix: Vec::with_capacity(repeats),
            reduction: Vec::with_capacity(repeats),
            opening: Vec::with_capacity(repeats),
            sizes: Vec::with_capacity(repeats),
        }
    }

    fn push<F>(&mut self, prover_seconds: f64, verified: &Verified<F>, proof_len_bytes: usize) {
        assert!(prover_seconds.is_finite() && prover_seconds >= 0.0);
        assert!(verified.prepare_seconds.is_finite() && verified.finish_seconds.is_finite());
        self.prover.push(prover_seconds);
        self.verifier.push(verified.prepare_seconds + verified.finish_seconds);
        self.matrix
            .push(verified.public_input_evaluation_seconds + verified.witness_matrix_evaluation_seconds);
        self.public_input.push(verified.public_input_evaluation_seconds);
        self.witness_matrix.push(verified.witness_matrix_evaluation_seconds);
        self.reduction.push(verified.prepare_seconds);
        self.opening.push(verified.finish_seconds);
        self.sizes.push(proof_len_bytes as f64);
    }
}

pub fn bench<F: RsField, H: Hasher>(matches: &Matches) -> Result<()> {
    let out = matches.path("out");
    if let Some(path) = out.as_ref().filter(|path| path.exists()) {
        return Err(format!("{} exists already", path.display()).into());
    }
    let system = instance::<F>(&matches.path("instance").ok_or("missing instance")?)?;
    let mut gpu = crate::GpuStart::new::<H>(matches.flag("gpu"))?;
    let protocol = protocol::<F, H>(&system, matches)?;
    let cpu = *protocol.cpu();
    let protocol = crate::on_backend(protocol, cpu, gpu.device.as_ref());
    gpu.warm_commit::<F, H>(&cpu);
    protocol.check_address_space()?;
    let witness =
        elements::<F>(&json::parse(&fs::read(matches.path("witness").ok_or("missing witness")?)?)?)?;
    let repeats = matches.count("repeats").ok_or("missing repeats")?;
    let serial_verifier = matches.flag("serial-verifier");
    let soundness = r1cs::round_soundness(&system, &protocol)?;
    let mut rng = Rng::from_entropy();
    let mut samples = BenchSamples::with_capacity(repeats);
    let mut last = None;
    for i in 0..repeats {
        let start = Instant::now();
        let proof = r1cs::prove(&system, &protocol, &witness, &mut rng)?;
        let prover_seconds = start.elapsed().as_secs_f64();
        let verified = crate::with_verifier(serial_verifier, || verify_timed(&system, &protocol, &proof))?;
        samples.push(prover_seconds, &verified, proof.0.len());
        if i + 1 == repeats {
            last = Some((proof, verified.alpha, verified.folding_challenges));
        }
    }
    let (proof, alpha, folding_challenges) = last.ok_or("zero repetitions")?;
    if let Some(path) = out {
        OpenOptions::new().create_new(true).write(true).open(path)?.write_all(&proof.0)?;
    }
    let verifier_threads = crate::with_verifier(serial_verifier, zo0k::parallel::threads);
    assert!(!serial_verifier || verifier_threads == 1);
    assert!(zo0k::parallel::threads() >= verifier_threads);
    let report = object([
        ("field", F::NAME.to_json()),
        ("hash", H::NAME.to_json()),
        ("variant", protocol.variant().to_json()),
        ("threads", zo0k::parallel::threads().to_json()),
        ("verifier_threads", verifier_threads.to_json()),
        ("isa", protocol.cpu().isa().name().to_json()),
        ("gpu", gpu.name().to_json()),
        ("gpu_dispatches", gpu.proof_dispatches().to_json()),
        ("gpu_commits", gpu.commits().to_json()),
        ("gpu_commit_tier", gpu.commit_tier::<F>().to_json()),
        ("gpu_detect_seconds", gpu.detect_seconds.to_json()),
        ("gpu_warm_seconds", gpu.warm_seconds.to_json()),
        ("committed_variables", system.num_variables_for(protocol.variant()).to_json()),
        ("opening_round_soundness_bits", soundness.opening_bits.to_json()),
        ("r1cs_reduction_round_soundness_bits", soundness.reduction_bits.to_json()),
        ("composed_round_soundness_bits", soundness.total_bits.to_json()),
        ("repeats", repeats.to_json()),
        ("prover_seconds", median(samples.prover).to_json()),
        ("verifier_without_matrix_seconds", median(samples.verifier).to_json()),
        ("public_matrix_evaluation_seconds", median(samples.matrix).to_json()),
        ("public_input_evaluation_seconds", median(samples.public_input).to_json()),
        ("folded_witness_matrix_evaluation_seconds", median(samples.witness_matrix).to_json()),
        ("folding_challenges", folding_challenges.to_json()),
        ("verifier_reduction_seconds", median(samples.reduction).to_json()),
        ("verifier_opening_seconds", median(samples.opening).to_json()),
        ("argument_bytes", median(samples.sizes).to_json()),
        ("matrix_evaluation_point", alpha.into_iter().map(hex).collect::<Vec<_>>().to_json()),
    ]);
    println!("{}", report.to_string_pretty());
    Ok(())
}

pub fn verify<F: RsField, H: Hasher>(matches: &Matches) -> Result<()> {
    let serial_verifier = matches.flag("serial-verifier");
    assert!(!serial_verifier || zo0k::parallel::threads() == 1);
    let system = instance::<F>(&matches.path("instance").ok_or("missing instance")?)?;
    let protocol = protocol::<F, H>(&system, matches)?;
    let proof = Proof(fs::read(matches.path("proof").ok_or("missing proof")?)?);
    let soundness = r1cs::round_soundness(&system, &protocol)?;
    let verified = verify_timed(&system, &protocol, &proof)?;
    let verifier_threads = zo0k::parallel::threads();
    assert!(!serial_verifier || verifier_threads == 1);
    let report = object([
        ("verified", Value::Bool(true)),
        ("variant", protocol.variant().to_json()),
        ("verifier_threads", verifier_threads.to_json()),
        ("isa", protocol.cpu().isa().name().to_json()),
        ("opening_round_soundness_bits", soundness.opening_bits.to_json()),
        ("r1cs_reduction_round_soundness_bits", soundness.reduction_bits.to_json()),
        ("composed_round_soundness_bits", soundness.total_bits.to_json()),
        ("verifier_without_matrix_seconds", (verified.prepare_seconds + verified.finish_seconds).to_json()),
        (
            "public_matrix_evaluation_seconds",
            (verified.public_input_evaluation_seconds + verified.witness_matrix_evaluation_seconds).to_json(),
        ),
        ("public_input_evaluation_seconds", verified.public_input_evaluation_seconds.to_json()),
        ("folded_witness_matrix_evaluation_seconds", verified.witness_matrix_evaluation_seconds.to_json()),
        ("folding_challenges", verified.folding_challenges.to_json()),
        ("matrix_evaluation_point", verified.alpha.into_iter().map(hex).collect::<Vec<_>>().to_json()),
    ]);
    println!("{}", report.to_string_pretty());
    Ok(())
}
