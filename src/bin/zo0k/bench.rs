use crate::args::Matches;
use crate::{FieldChoice, HashChoice, Result, Source, with_types};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;
use zo0k::arch::CacheProfile;
use zo0k::arch::Isa;
use zo0k::json::{FromJson, Shape, ToJson, Unknown, Value, object};
use zo0k::tuning::Analysis;
use zo0k::{Commitment, Cpu, Hasher, Parameters, Proof, Protocol, Rng, RsField, Variant};

pub struct Bench {
    source: Source,
    repeats: usize,
    out: Option<PathBuf>,
    serial_verifier: bool,
    isa: Option<Isa>,
    gpu: bool,
    variant: Variant,
    seed: Option<u64>,
    profile: Option<CacheProfile>,
}

impl Bench {
    pub fn new(matches: &Matches) -> Self {
        let bench = Self {
            source: Source::new(matches),
            repeats: matches.count("repeats").expect("a default number of repeats"),
            out: matches.path("out"),
            serial_verifier: matches.flag("serial-verifier"),
            isa: matches.isa("isa"),
            gpu: matches.flag("gpu"),
            variant: if matches.flag("no-zk") { Variant::Baseline } else { Variant::ZeroKnowledge },
            seed: matches.seed("seed"),
            profile: matches.profile("profile"),
        };
        assert!(bench.out.as_ref().is_none_or(|out| !out.as_os_str().is_empty()));
        assert!(bench.profile.is_none_or(|profile| profile.is_valid()));
        bench
    }

    fn cpu(&self) -> Result<Cpu> {
        let cpu = crate::cpu(self.isa)?;
        let Some(profile) = self.profile else {
            return Ok(cpu);
        };
        let cpu = cpu.with_profile(profile)?;
        assert_eq!(cpu.profile(), profile);
        assert!(self.isa.is_none_or(|isa| cpu.isa() == isa));
        Ok(cpu)
    }

    fn prover_rng(&self) -> Rng {
        match self.seed {
            Some(seed) => Rng::from_seed(prover_seed_bytes(seed)),
            None => Rng::from_entropy(),
        }
    }
}

const SEEDED_NOTICE: &str = "warning: --seed fixes the prover's randomness: the proof is not zero-knowledge";

fn prover_seed_bytes(seed: u64) -> [u8; 32] {
    let mut bytes = [0; 32];
    bytes[..8].copy_from_slice(&seed.to_le_bytes());
    assert!(bytes[8..].iter().all(|&byte| byte == 0));
    assert!(bytes != FIXTURE_SEED);
    bytes
}

fn prover_seed_text(seed: u64) -> String {
    let text = format!("{seed:#018x}");
    assert_eq!(text.len(), 18);
    assert!(text.starts_with("0x"));
    text
}

const FIXTURE_SEED: [u8; 32] = [
    85, 228, 50, 142, 68, 98, 107, 21, 202, 255, 35, 3, 56, 126, 157, 131, 236, 177, 17, 12, 28, 43, 23, 181,
    178, 135, 143, 164, 242, 170, 236, 79,
];

struct Statement {
    field: String,
    hash: String,
    variant: Variant,
    parameters: Parameters,
    commitment: String,
    point: Vec<String>,
    value: String,
}

const STATEMENT_FIELDS: [&str; 7] =
    ["field", "hash", "variant", "parameters", "commitment", "point", "value"];

impl ToJson for Statement {
    fn to_json(&self) -> Value {
        object([
            ("field", self.field.to_json()),
            ("hash", self.hash.to_json()),
            ("variant", self.variant.to_json()),
            ("parameters", self.parameters.to_json()),
            ("commitment", self.commitment.to_json()),
            ("point", self.point.to_json()),
            ("value", self.value.to_json()),
        ])
    }
}

impl FromJson for Statement {
    fn from_json(value: &Value) -> zo0k::json::Result<Self> {
        use zo0k::json::required;
        let [field, hash, variant, parameters, commitment, point, value] =
            zo0k::json::fields(value, STATEMENT_FIELDS, Unknown::Deny, Shape::ObjectOrArray)?;
        Ok(Self {
            field: required(field, STATEMENT_FIELDS[0])?,
            hash: required(hash, STATEMENT_FIELDS[1])?,
            variant: match variant {
                Some(value) => Variant::from_json(value)?,
                None => Variant::ZeroKnowledge,
            },
            parameters: required(parameters, STATEMENT_FIELDS[3])?,
            commitment: required(commitment, STATEMENT_FIELDS[4])?,
            point: required(point, STATEMENT_FIELDS[5])?,
            value: required(value, STATEMENT_FIELDS[6])?,
        })
    }
}

fn to_hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn from_hex(text: &str, len: usize) -> Result<Vec<u8>> {
    if text.len() != 2 * len || !text.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(format!("expected {} hexadecimal digits", 2 * len).into());
    }
    let digits = text.as_bytes().chunks(2);
    Ok(digits.map(|pair| u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap()).collect())
}

fn field_to_hex<F: RsField>(element: F) -> String {
    let mut bytes = vec![0; F::BYTES];
    element.write_bytes(&mut bytes);
    to_hex(&bytes)
}

fn field_from_hex<F: RsField>(text: &str) -> Result<F> {
    Ok(F::from_bytes(&from_hex(text, F::BYTES)?).ok_or("a field element is not encoded canonically")?)
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    let middle = values.len() / 2;
    if values.len() % 2 == 1 { values[middle] } else { (values[middle - 1] + values[middle]) / 2.0 }
}

fn write_statement<F: RsField, H: Hasher>(
    directory: &Path,
    variant: Variant,
    parameters: &Parameters,
    commitment: &Commitment,
    point: &[F],
    value: F,
    proof: &Proof,
) -> Result<()> {
    assert_eq!(point.len(), parameters.num_variables);
    let statement = Statement {
        field: F::NAME.into(),
        hash: H::NAME.into(),
        variant,
        parameters: parameters.clone(),
        commitment: to_hex(&commitment.0),
        point: point.iter().map(|&coordinate| field_to_hex(coordinate)).collect(),
        value: field_to_hex(value),
    };
    fs::create_dir(directory).map_err(|error| format!("{}: {error}", directory.display()))?;
    fs::write(directory.join("statement.json"), statement.to_json().to_string_pretty())?;
    fs::write(directory.join("proof.bin"), &proof.0)?;
    Ok(())
}

#[derive(Default)]
struct Repeats {
    commit_seconds: Vec<f64>,
    prove_seconds: Vec<f64>,
    verify_seconds: Vec<f64>,
    argument_bytes: Vec<f64>,
}

fn copy_for_prover<F: RsField>(table: &[F]) -> Vec<F> {
    assert!(!table.is_empty());
    let mut copy: Vec<F> = zo0k::pages::vec_with_capacity(table.len());
    copy.extend_from_slice(table);
    assert_eq!(copy.len(), table.len());
    copy
}

pub fn bench<F: RsField, H: Hasher>(arguments: &Bench) -> Result<()> {
    let variant = arguments.variant;
    let parameters = arguments.source.parameters(variant, F::SIZE)?;
    let analysis = Analysis::new(&parameters, variant, F::SIZE)?;
    let cpu = arguments.cpu()?;
    let mut gpu = crate::GpuStart::new::<H>(arguments.gpu)?;
    let protocol = Protocol::<F, H>::with_variant(parameters.clone(), variant)?;
    let protocol = crate::on_backend(protocol, cpu, gpu.device.as_ref());
    gpu.warm_commit::<F, H>(protocol.cpu());
    protocol.check_address_space()?;
    if arguments.repeats == 0 {
        return Err("--repeats must be positive".into());
    }
    if let Some(directory) = arguments.out.as_ref().filter(|directory| directory.exists()) {
        return Err(format!("{} exists already", directory.display()).into());
    }
    if arguments.seed.is_some() {
        eprintln!("{SEEDED_NOTICE}");
    }

    let mut fixture = Rng::from_seed(FIXTURE_SEED);
    let table: Vec<F> = fixture.fields(1 << parameters.num_variables);
    let point: Vec<F> = fixture.fields(parameters.num_variables);
    assert_eq!(table.len(), 1 << parameters.num_variables);
    assert_eq!(point.len(), parameters.num_variables);

    let mut repeats = Repeats::default();
    let mut last = None;
    for _ in 0..arguments.repeats {
        let table = copy_for_prover(&table);
        let mut rng = arguments.prover_rng();
        let start = Instant::now();
        let (commitment, witness) = protocol.commit(table, &mut rng)?;
        repeats.commit_seconds.push(start.elapsed().as_secs_f64());
        let start = Instant::now();
        let (value, proof) = protocol.prove(&commitment, witness, &point, &mut rng)?;
        repeats.prove_seconds.push(start.elapsed().as_secs_f64());
        repeats.verify_seconds.push(crate::with_verifier(arguments.serial_verifier, || {
            let start = Instant::now();
            protocol.verify(&commitment, &point, value, &proof)?;
            Ok::<_, zo0k::Error>(start.elapsed().as_secs_f64())
        })?);
        repeats.argument_bytes.push((proof.0.len() + commitment.0.len()) as f64);
        last = Some((commitment, value, proof));
    }

    let (commitment, value, proof) = last.expect("at least one repeat");
    if let Some(directory) = &arguments.out {
        write_statement::<F, H>(directory, variant, &parameters, &commitment, &point, value, &proof)?;
        if let Some(seed) = arguments.seed {
            fs::write(directory.join("prover_seed.txt"), format!("{}\n", prover_seed_text(seed)))?;
        }
    }
    let report = report(arguments, &protocol, &gpu, &analysis, &repeats);
    println!("{}", report.sorted().to_string_pretty());
    Ok(())
}

fn report<F: RsField, H: Hasher>(
    arguments: &Bench,
    protocol: &Protocol<F, H>,
    gpu: &crate::GpuStart,
    analysis: &Analysis,
    repeats: &Repeats,
) -> Value {
    assert_eq!(repeats.commit_seconds.len(), arguments.repeats);
    assert_eq!(repeats.prove_seconds.len(), arguments.repeats);
    assert_eq!(repeats.verify_seconds.len(), arguments.repeats);
    assert_eq!(repeats.argument_bytes.len(), arguments.repeats);
    let verifier_threads = crate::with_verifier(arguments.serial_verifier, zo0k::parallel::threads);
    assert!(!arguments.serial_verifier || verifier_threads == 1);
    assert!(zo0k::parallel::threads() >= verifier_threads);
    let costs = &analysis.costs;
    let report = object([
        ("field", F::NAME.to_json()),
        ("hash", H::NAME.to_json()),
        ("variant", arguments.variant.to_json()),
        ("parameters", protocol.parameters().to_json()),
        ("threads", zo0k::parallel::threads().to_json()),
        ("verifier_threads", verifier_threads.to_json()),
        ("isa", protocol.cpu().isa().name().to_json()),
        ("profile", protocol.cpu().profile().name.to_json()),
        ("gpu", gpu.name().to_json()),
        ("gpu_dispatches", gpu.proof_dispatches().to_json()),
        ("gpu_commits", gpu.commits().to_json()),
        ("gpu_commit_tier", gpu.commit_tier::<F>().to_json()),
        ("gpu_detect_seconds", gpu.detect_seconds.to_json()),
        ("gpu_warm_seconds", gpu.warm_seconds.to_json()),
        ("repeats", arguments.repeats.to_json()),
        ("commit_seconds", median(repeats.commit_seconds.clone()).to_json()),
        ("prove_seconds", median(repeats.prove_seconds.clone()).to_json()),
        ("verify_seconds", median(repeats.verify_seconds.clone()).to_json()),
        ("commit_seconds_each", repeats.commit_seconds.to_json()),
        ("prove_seconds_each", repeats.prove_seconds.to_json()),
        ("verify_seconds_each", repeats.verify_seconds.to_json()),
        ("argument_bytes", median(repeats.argument_bytes.clone()).to_json()),
        ("expected_argument_bytes", costs.expected_argument_bytes.to_json()),
        ("iop_bytes", costs.iop_bytes.to_json()),
        ("soundness_bits", analysis.soundness.total_bits.to_json()),
    ]);
    match arguments.seed {
        Some(seed) => with_prover_seed(report, seed),
        None => report,
    }
}

fn with_prover_seed(report: Value, seed: u64) -> Value {
    let Value::Object(mut entries) = report else {
        unreachable!("a report is an object");
    };
    assert!(entries.iter().all(|(key, _)| key != "prover_seed"));
    entries.push(("prover_seed".to_string(), prover_seed_text(seed).to_json()));
    assert!(entries.len() > 1);
    Value::Object(entries)
}

pub fn verify(directory: &Path, cpu: Cpu) -> Result<()> {
    let read = |file: &str| {
        let path = directory.join(file);
        fs::read(&path).map_err(|error| format!("{}: {error}", path.display()))
    };
    let statement: Statement = zo0k::json::from_slice(&read("statement.json")?)?;
    let proof = Proof(read("proof.bin")?);
    let field = FieldChoice::from_name(&statement.field).ok_or("the statement has an unknown field")?;
    let hash = HashChoice::from_name(&statement.hash).ok_or("the statement has an unknown hash")?;
    with_types!(field, hash, verify_statement, &statement, &proof, cpu)
}

fn verify_statement<F: RsField, H: Hasher>(statement: &Statement, proof: &Proof, cpu: Cpu) -> Result<()> {
    let point =
        statement.point.iter().map(|coordinate| field_from_hex(coordinate)).collect::<Result<Vec<F>>>()?;
    let value: F = field_from_hex(&statement.value)?;
    let commitment = Commitment(from_hex(&statement.commitment, 32)?.try_into().unwrap());
    let protocol =
        Protocol::<F, H>::with_variant(statement.parameters.clone(), statement.variant)?.with_cpu(cpu);
    protocol.verify(&commitment, &point, value, proof)?;
    let soundness = Analysis::new(&statement.parameters, statement.variant, F::SIZE)?.soundness;
    let kind = match statement.variant {
        Variant::ZeroKnowledge => "proof",
        Variant::Baseline => "non-ZK proof",
    };
    println!(
        "The {kind} is valid. The parameters of the statement have a soundness error of 2^-{:.1} over {} with {}.",
        soundness.total_bits,
        F::NAME,
        H::NAME
    );
    Ok(())
}
