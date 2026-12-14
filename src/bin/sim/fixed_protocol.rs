use crate::algebra::naive_multilinear;
use crate::composed::compose;
use crate::fields::uniforms;
use crate::isa::{describe, every_cpu, every_tier, wide_cpus};
use crate::prng::Prng;
use crate::protocol::{Instance, prove, rejected, verify};
use crate::report::{ensure, skip};
use crate::threads::{THREAD_CHOICES, ThreadsGuard};
use zo0k::arch::Isa;
use zo0k::hash::Digest;
use zo0k::merkle;
use zo0k::oracle::{hash_leaf_slice, leaf_scratch_batch};
use zo0k::parameters::{Parameters, StageParameters, Variant};
use zo0k::r1cs::{self, R1cs, SparseMatrix};
use zo0k::tuning::{Analysis, optimize_queries};
use zo0k::{
    Blake3, Commitment, Cpu, Error, Field, Gf2_128, Gf2_256, Hasher, Keccak256, Proof, Protocol, Rng, RsField,
};

pub fn parameters<F: Field>(
    num_variables: usize,
    schedule: &[(usize, usize)],
    pow_bits: u32,
    variant: Variant,
) -> Result<Parameters, String> {
    let mut parameters = Parameters {
        num_variables,
        stages: schedule
            .iter()
            .map(|&(folding, domain_size)| StageParameters::new(folding, domain_size, 0))
            .collect(),
        security_bits: 24,
        pow_bits,
        base_case_pow_bits: 0,
        johnson_slack: 0.02,
    };
    optimize_queries(&mut parameters, variant, F::SIZE).map_err(|e| e.to_string())?;
    Ok(parameters)
}

fn ground<F: Field>(variant: Variant) -> Result<Parameters, String> {
    let mut parameters = parameters::<F>(9, &[(2, 1100), (3, 300)], 3, variant)?;
    parameters.stages[0].sumcheck_pow_bits = 4;
    parameters.stages[0].ood_pow_bits = 2;
    parameters.stages[1].sumcheck_pow_bits = 1;
    parameters.base_case_pow_bits = 5;
    Ok(parameters)
}

fn schedules<F: Field>(variant: Variant) -> Result<Vec<Parameters>, String> {
    let (tight_single, tight_multi) = if variant.is_zero_knowledge() {
        ((5, vec![(5, 200)]), (8, vec![(1, 700), (7, 257)]))
    } else {
        ((5, vec![(4, 200)]), (8, vec![(1, 700), (6, 257)]))
    };
    Ok(vec![
        ground::<F>(variant)?,
        parameters::<F>(6, &[(3, 256)], 0, variant)?,
        parameters::<F>(tight_single.0, &tight_single.1, 4, variant)?,
        parameters::<F>(9, &[(2, 1100), (3, 300)], 3, variant)?,
        parameters::<F>(9, &[(4, 512), (2, 256)], 0, variant)?,
        parameters::<F>(11, &[(3, 1500), (2, 700), (1, 500), (3, 300)], 2, variant)?,
        parameters::<F>(tight_multi.0, &tight_multi.1, 0, variant)?,
    ])
}

fn instance<F: RsField, H: Hasher>(
    protocol: &Protocol<F, H>,
    prng: &mut Prng,
) -> Result<Instance<F>, String> {
    let n = protocol.parameters().num_variables;
    let table: Vec<F> = uniforms(prng, 1 << n);
    let point: Vec<F> = uniforms(prng, n);
    let expected = naive_multilinear(&table, &point);
    let instance = prove(protocol, table, &point, prng.seed_bytes()).map_err(|e| e.to_string())?;
    ensure(instance.value == expected, || "the value differs from the naive evaluation".into())?;
    Ok(instance)
}

fn honest_sizes<F: RsField, H: Hasher>(prng: &mut Prng, variant: Variant) -> Result<(), String> {
    for parameters in schedules::<F>(variant)? {
        let analysis = Analysis::new(&parameters, variant, F::SIZE).map_err(|e| e.to_string())?;
        let protocol =
            Protocol::<F, H>::with_variant(parameters.clone(), variant).map_err(|e| e.to_string())?;
        let repetitions = 30;
        let mut opening_bytes = 0.0;
        for _ in 0..repetitions {
            let instance = instance(&protocol, prng)?;
            verify(&protocol, &instance).map_err(|e| format!("{parameters:?}: {e}"))?;
            let costs = &analysis.costs;
            let fixed = costs.root_bytes + costs.message_bytes + costs.pow_nonce_bytes;
            opening_bytes += (instance.proof.0.len() as u64 + 32 - fixed) as f64 / repetitions as f64;
            let mut other = instance.clone();
            other.value += F::ONE;
            rejected(&protocol, &other).map_err(|e| format!("{parameters:?} another value: {e}"))?;
        }
        let relative = opening_bytes / analysis.costs.expected_opening_bytes - 1.0;
        ensure(relative.abs() < 0.04, || format!("{parameters:?}: openings are off by {relative}"))?;
    }
    Ok(())
}

fn special_tables<F: RsField, H: Hasher>(prng: &mut Prng, variant: Variant) -> Result<(), String> {
    let n = 9;
    let protocol =
        Protocol::<F, H>::with_variant(parameters::<F>(n, &[(2, 1100), (3, 300)], 0, variant)?, variant)
            .map_err(|e| e.to_string())?;
    let cases: Vec<(Vec<F>, Vec<F>)> = vec![
        (vec![F::ZERO; 1 << n], uniforms(prng, n)),
        (vec![F::ONE; 1 << n], uniforms(prng, n)),
        (uniforms(prng, 1 << n), vec![F::ZERO; n]),
        (uniforms(prng, 1 << n), vec![F::ONE; n]),
    ];
    for (table, point) in cases {
        let expected = naive_multilinear(&table, &point);
        let instance = prove(&protocol, table, &point, prng.seed_bytes()).map_err(|e| e.to_string())?;
        ensure(instance.value == expected, || "a special value differs".into())?;
        verify(&protocol, &instance).map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn every_byte<F: RsField, H: Hasher>(prng: &mut Prng, variant: Variant) -> Result<(), String> {
    let schedules = [
        parameters::<F>(6, &[(3, 256)], 3, variant)?,
        parameters::<F>(9, &[(2, 1100), (3, 300)], 3, variant)?,
        ground::<F>(variant)?,
    ];
    for parameters in schedules {
        let protocol = Protocol::<F, H>::with_variant(parameters, variant).map_err(|e| e.to_string())?;
        let instance = instance(&protocol, prng)?;
        let len = instance.proof.0.len();
        let step = if len < 20_000 { 1 } else { 13 };
        let mut altered = instance.clone();
        for position in (0..len).step_by(step) {
            altered.proof.0[position] ^= 1 << (position % 8);
            ensure(verify(&protocol, &altered).is_err(), || {
                format!("byte {position} of {len} is not bound")
            })?;
            altered.proof.0[position] ^= 1 << (position % 8);
        }
        for proof in [
            Proof(instance.proof.0[..len - 1].to_vec()),
            Proof([&instance.proof.0[..], &[0]].concat()),
            Proof(Vec::new()),
        ] {
            let other = Instance { proof, ..instance.clone() };
            ensure(verify(&protocol, &other).is_err(), || {
                format!("a proof of {} bytes for {len}", other.proof.0.len())
            })?;
        }
    }
    Ok(())
}

fn statement_bound<F: RsField, H: Hasher>(prng: &mut Prng, variant: Variant) -> Result<(), String> {
    let parameters = parameters::<F>(9, &[(2, 1100), (3, 300)], 3, variant)?;
    let protocol = Protocol::<F, H>::with_variant(parameters.clone(), variant).map_err(|e| e.to_string())?;
    let instance = instance(&protocol, prng)?;
    verify(&protocol, &instance).map_err(|e| e.to_string())?;
    let mut other = instance.clone();
    other.point[4] += F::ONE;
    ensure(verify(&protocol, &other).is_err(), || "another point".into())?;
    let mut other = instance.clone();
    other.commitment.0[7] ^= 1;
    ensure(verify(&protocol, &other).is_err(), || "another commitment".into())?;
    let edits: [fn(&mut Parameters); 8] = [
        |p| p.security_bits -= 1,
        |p| p.johnson_slack = 0.019,
        |p| p.pow_bits += 1,
        |p| p.base_case_pow_bits += 1,
        |p| p.stages[0].sumcheck_pow_bits += 1,
        |p| p.stages[0].ood_pow_bits += 1,
        |p| p.stages[0].queries += 1,
        |p| p.stages[1].domain_size += 1,
    ];
    for (index, edit) in edits.iter().enumerate() {
        let mut changed = parameters.clone();
        edit(&mut changed);
        let changed =
            Protocol::<F, H>::with_variant(changed, variant).map_err(|e| format!("edit {index}: {e}"))?;
        rejected(&changed, &instance).map_err(|e| format!("parameter edit {index}: {e}"))?;
    }
    let other_variant = if variant.is_zero_knowledge() { Variant::Baseline } else { Variant::ZeroKnowledge };
    if let Ok(other_protocol) = Protocol::<F, H>::with_variant(parameters, other_variant) {
        rejected(&other_protocol, &instance).map_err(|e| format!("under {other_variant:?}: {e}"))?;
    }
    ensure(
        instance.proof
            != prove(&protocol, vec![F::ZERO; 1 << 9], &instance.point, prng.seed_bytes())
                .map_err(|e| e.to_string())?
                .proof,
        || "proofs repeat".into(),
    )
}

fn invalid_inputs<F: RsField, H: Hasher>(prng: &mut Prng, variant: Variant) -> Result<(), String> {
    let other_folding = parameters::<F>(6, &[(2, 256)], 0, variant)?;
    let parameters = parameters::<F>(6, &[(3, 256)], 0, variant)?;
    let protocol = Protocol::<F, H>::with_variant(parameters.clone(), variant).map_err(|e| e.to_string())?;
    let mut rng = zo0k::Rng::from_seed(prng.seed_bytes());
    ensure(matches!(protocol.commit(uniforms(prng, 63), &mut rng), Err(Error::InvalidInput(_))), || {
        "a short table".into()
    })?;
    let table: Vec<F> = uniforms(prng, 64);
    let (commitment, witness) = protocol.commit(table.clone(), &mut rng).map_err(|e| e.to_string())?;
    let short: Vec<F> = uniforms(prng, 5);
    ensure(
        matches!(protocol.prove(&commitment, witness, &short, &mut rng), Err(Error::InvalidInput(_))),
        || "a short point".into(),
    )?;
    ensure(protocol.verify(&commitment, &short, F::ZERO, &Proof(Vec::new())).is_err(), || {
        "verifying a short point".into()
    })?;
    let point: Vec<F> = uniforms(prng, 6);
    let mut longer = parameters.clone();
    longer.stages[0].domain_size = 300;
    for other in [other_folding, parameters.clone(), longer] {
        let other = Protocol::<F, H>::with_variant(other, variant).map_err(|e| e.to_string())?;
        let mut other_table = table.clone();
        other_table[0] += F::ONE;
        let (_, foreign) = other.commit(other_table, &mut rng).map_err(|e| e.to_string())?;
        let proved = protocol.prove(&commitment, foreign, &point, &mut rng);
        ensure(matches!(proved, Err(Error::InvalidInput(_))), || "a foreign witness".into())?;
    }
    let edits: [fn(&mut Parameters); 9] = [
        |p| p.stages.clear(),
        |p| p.stages[0].folding = usize::MAX,
        |p| p.stages.push(StageParameters::new(usize::MAX, 256, 20)),
        |p| p.num_variables = usize::MAX,
        |p| p.security_bits = 3_000_000_000,
        |p| p.security_bits = 1 << 31,
        |p| p.stages[0].domain_size = if usize::BITS > 32 { usize::MAX } else { 0 },
        |p| p.johnson_slack = f64::NAN,
        |p| p.stages[0].queries -= 1,
    ];
    for (index, edit) in edits.iter().enumerate() {
        let mut changed = parameters.clone();
        edit(&mut changed);
        ensure(
            matches!(Protocol::<F, H>::with_variant(changed, variant), Err(Error::InvalidParameters(_))),
            || format!("adversarial edit {index}"),
        )?;
    }
    Ok(())
}

fn false_claims<F: RsField, H: Hasher>(prng: &mut Prng, variant: Variant) -> Result<(), String> {
    for (num_variables, schedule) in [(6, vec![(3, 256)]), (9, vec![(2, 1100), (3, 300)])] {
        let protocol =
            Protocol::<F, H>::with_variant(parameters::<F>(num_variables, &schedule, 0, variant)?, variant)
                .map_err(|e| e.to_string())?;
        let point: Vec<F> = uniforms(prng, num_variables);
        for error in [F::ZERO, F::ONE] {
            let seed = prng.seed_bytes();
            let switch_seeds: Vec<[u8; 32]> = (1..schedule.len()).map(|_| prng.seed_bytes()).collect();
            let table = uniforms(prng, 1 << num_variables);
            let composed = compose::<F, H>(
                &Cpu::detect(),
                protocol.parameters(),
                protocol.layout(),
                table,
                &point,
                error,
                (&seed, &switch_seeds),
            );
            let result = protocol.verify(&composed.commitment, &point, composed.value, &composed.proof);
            ensure(result.is_ok() == (error == F::ZERO), || {
                format!("a claim off by {error:?} gives {result:?}")
            })?;
            ensure(matches!(result, Ok(()) | Err(Error::InvalidProof(_))), || {
                "a false claim gives another error".into()
            })?;
        }
    }
    Ok(())
}

fn per_types<F: RsField, H: Hasher>(prng: &mut Prng, variant: Variant) -> Result<(), String> {
    let tag = format!("{}/{}/{variant:?}", F::NAME, H::NAME);
    honest_sizes::<F, H>(prng, variant).map_err(|e| format!("{tag} honest sizes: {e}"))?;
    special_tables::<F, H>(prng, variant).map_err(|e| format!("{tag} special tables: {e}"))?;
    every_byte::<F, H>(prng, variant).map_err(|e| format!("{tag} every byte: {e}"))?;
    statement_bound::<F, H>(prng, variant).map_err(|e| format!("{tag} statement: {e}"))?;
    invalid_inputs::<F, H>(prng, variant).map_err(|e| format!("{tag} invalid inputs: {e}"))?;
    false_claims::<F, H>(prng, variant).map_err(|e| format!("{tag} false claims: {e}"))
}

pub fn schedules_gf2_256_blake3() -> Result<(), String> {
    per_types::<Gf2_256, Blake3>(&mut Prng::new(0x5eed_0101), Variant::ZeroKnowledge)
}

pub fn schedules_gf2_128_blake3() -> Result<(), String> {
    per_types::<Gf2_128, Blake3>(&mut Prng::new(0x5eed_0102), Variant::ZeroKnowledge)
}

pub fn schedules_gf2_256_keccak256() -> Result<(), String> {
    per_types::<Gf2_256, Keccak256>(&mut Prng::new(0x5eed_0103), Variant::ZeroKnowledge)
}

pub fn schedules_gf2_128_keccak256() -> Result<(), String> {
    per_types::<Gf2_128, Keccak256>(&mut Prng::new(0x5eed_0104), Variant::ZeroKnowledge)
}

pub fn baseline_schedules_and_threads() -> Result<(), String> {
    per_types::<Gf2_256, Blake3>(&mut Prng::new(0x5eed_0201), Variant::Baseline)?;
    per_types::<Gf2_128, Blake3>(&mut Prng::new(0x5eed_0202), Variant::Baseline)?;
    per_types::<Gf2_256, Keccak256>(&mut Prng::new(0x5eed_0203), Variant::Baseline)?;
    per_types::<Gf2_128, Keccak256>(&mut Prng::new(0x5eed_0204), Variant::Baseline)?;
    let expected = reference_proof(Variant::Baseline)?;
    for threads in THREAD_CHOICES {
        let _guard = ThreadsGuard::set(threads);
        ensure(reference_proof(Variant::Baseline)? == expected, || {
            format!("baseline {threads} threads give another proof")
        })?;
    }
    let std_128 =
        Parameters::standard_for(13, 100, Variant::Baseline, Gf2_128::SIZE).map_err(|e| e.to_string())?;
    ensure(std_128.base_case_pow_bits == 0, || "baseline standard gf2_128 sets base_case_pow_bits".into())?;
    let protocol =
        Protocol::<Gf2_128, Blake3>::with_variant(std_128, Variant::Baseline).map_err(|e| e.to_string())?;
    let mut prng = Prng::new(0x5eed_0205);
    let inst = instance(&protocol, &mut prng)?;
    verify(&protocol, &inst).map_err(|e| e.to_string())?;
    serial_wide_opening(Variant::Baseline)
}

pub fn fields_and_hashes_bind() -> Result<(), String> {
    let mut prng = Prng::new(0x5eed_0105);
    let parameters = parameters::<Gf2_256>(6, &[(3, 256)], 0, Variant::ZeroKnowledge)?;
    let blake = Protocol::<Gf2_256, Blake3>::new(parameters.clone()).map_err(|e| e.to_string())?;
    let keccak = Protocol::<Gf2_256, Keccak256>::new(parameters.clone()).map_err(|e| e.to_string())?;
    let baseline = Protocol::<Gf2_256, Blake3>::with_variant(parameters, Variant::Baseline)
        .map_err(|e| e.to_string())?;
    let blake_instance = instance(&blake, &mut prng)?;
    verify(&blake, &blake_instance).map_err(|e| e.to_string())?;
    rejected(&keccak, &blake_instance).map_err(|e| format!("under keccak256: {e}"))?;
    rejected(&baseline, &blake_instance).map_err(|e| format!("under baseline: {e}"))?;
    let baseline_instance = instance(&baseline, &mut prng)?;
    verify(&baseline, &baseline_instance).map_err(|e| e.to_string())?;
    rejected(&blake, &baseline_instance).map_err(|e| format!("baseline under zk: {e}"))?;
    let standard = Parameters::standard(12, 100, Gf2_256::SIZE).map_err(|e| e.to_string())?;
    ensure(Protocol::<Gf2_256, Blake3>::new(standard.clone()).is_ok(), || {
        "standard parameters over gf2_256".into()
    })?;
    let small = Protocol::<Gf2_128, Blake3>::new(standard);
    ensure(matches!(small, Err(Error::InvalidParameters(_))), || {
        "gf2_256 parameters suffice over gf2_128".into()
    })?;
    let parameters = Parameters::standard(13, 100, Gf2_128::SIZE).map_err(|e| e.to_string())?;
    ensure(parameters.stages.iter().all(|stage| stage.sumcheck_pow_bits > 0), || {
        "no sumcheck grinding".into()
    })?;
    ensure(parameters.stages[0].ood_pow_bits > 0 && parameters.base_case_pow_bits > 0, || {
        "no grinding".into()
    })?;
    let analysis =
        Analysis::new(&parameters, Variant::ZeroKnowledge, Gf2_128::SIZE).map_err(|e| e.to_string())?;
    ensure(analysis.soundness.total_bits >= 100.0, || "standard gf2_128 misses 100 bits".into())?;
    let protocol = Protocol::<Gf2_128, Blake3>::new(parameters.clone()).map_err(|e| e.to_string())?;
    let instance = instance(&protocol, &mut prng)?;
    verify(&protocol, &instance).map_err(|e| e.to_string())?;
    let mut other = instance.clone();
    other.value += Gf2_128::ONE;
    rejected(&protocol, &other).map_err(|e| format!("another value: {e}"))?;
    let mut weaker = parameters;
    weaker.stages[0].sumcheck_pow_bits = 0;
    ensure(matches!(Protocol::<Gf2_128, Blake3>::new(weaker), Err(Error::InvalidParameters(_))), || {
        "grinding is not needed".into()
    })
}

const TRANSPOSED_THREADS: usize = 2;
const TRANSPOSED_QUERIES_MIN: usize = 16;

fn large<F: Field>(variant: Variant) -> Result<Parameters, String> {
    let mut parameters = parameters::<F>(15, &[(1, 40000), (3, 6000), (3, 1500)], 2, variant)?;
    parameters.stages[0].sumcheck_pow_bits = 3;
    parameters.stages[0].ood_pow_bits = 4;
    parameters.stages[1].sumcheck_pow_bits = 2;
    parameters.stages[1].ood_pow_bits = 1;
    parameters.base_case_pow_bits = 3;
    Ok(parameters)
}

fn agree_on_cpus<F: RsField, H: Hasher>(
    parameters: Parameters,
    variant: Variant,
    cpus: &[Cpu],
    seed: u64,
) -> Result<(), String> {
    let tag = format!("{}/{}/{variant:?}", F::NAME, H::NAME);
    let mut prng = Prng::new(seed);
    let n = parameters.num_variables;
    let (table, point): (Vec<F>, Vec<F>) = (uniforms(&mut prng, 1 << n), uniforms(&mut prng, n));
    let new =
        || Protocol::<F, H>::with_variant(parameters.clone(), variant).map_err(|e| format!("{tag}: {e}"));
    let detected = new()?;
    let expected = prove(&detected, table.clone(), &point, [9; 32]).map_err(|e| format!("{tag}: {e}"))?;
    verify(&detected, &expected).map_err(|e| format!("{tag}: {e}"))?;
    let mut tampered = expected.clone();
    let middle = tampered.proof.0.len() / 2;
    tampered.proof.0[middle] ^= 1;
    assert!(!cpus.is_empty() && tampered.proof != expected.proof);
    for cpu in cpus {
        let on = describe(cpu);
        let protocol = new()?.with_cpu(*cpu);
        ensure(protocol.cpu() == cpu, || format!("{tag}: the protocol does not keep the cpu {on}"))?;
        let instance = prove(&protocol, table.clone(), &point, [9; 32]).map_err(|e| format!("{tag}: {e}"))?;
        ensure(instance.commitment == expected.commitment, || format!("{tag}: another commitment on {on}"))?;
        ensure(instance.value == expected.value, || format!("{tag}: another value on {on}"))?;
        ensure(instance.proof == expected.proof, || format!("{tag}: another proof on {on}"))?;
        verify(&protocol, &expected).map_err(|e| format!("{tag}: {on} rejects an honest proof: {e}"))?;
        rejected(&protocol, &tampered).map_err(|e| format!("{tag}: {on} on a tampered proof: {e}"))?;
    }
    Ok(())
}

pub fn cpus_agree() -> Result<(), String> {
    let every = every_cpu();
    for variant in [Variant::ZeroKnowledge, Variant::Baseline] {
        agree_on_cpus::<Gf2_256, Blake3>(ground::<Gf2_256>(variant)?, variant, &every, 0x5eed_0301)?;
        agree_on_cpus::<Gf2_128, Blake3>(ground::<Gf2_128>(variant)?, variant, &every, 0x5eed_0302)?;
        agree_on_cpus::<Gf2_256, Keccak256>(ground::<Gf2_256>(variant)?, variant, &every, 0x5eed_0303)?;
        agree_on_cpus::<Gf2_128, Keccak256>(ground::<Gf2_128>(variant)?, variant, &every, 0x5eed_0304)?;
    }
    let wide = wide_cpus();
    let (hiding, plain) = (Variant::ZeroKnowledge, Variant::Baseline);
    agree_on_cpus::<Gf2_128, Blake3>(large::<Gf2_128>(hiding)?, hiding, &wide, 0x5eed_0305)?;
    agree_on_cpus::<Gf2_256, Keccak256>(large::<Gf2_256>(plain)?, plain, &wide, 0x5eed_0306)?;
    let _guard = ThreadsGuard::set(TRANSPOSED_THREADS);
    let transposed = parameters::<Gf2_128>(17, &[(1, 140000), (3, 20000), (3, 2500)], 0, hiding)?;
    assert!(transposed.stages[0].queries >= TRANSPOSED_QUERIES_MIN);
    let tiers = every_tier();
    let ends = [tiers[0], tiers[tiers.len() - 1]];
    assert!(ends[0].isa() == zo0k::arch::Isa::Portable && ends[1].isa() == Cpu::detect().isa());
    agree_on_cpus::<Gf2_128, Blake3>(transposed, hiding, &ends, 0x5eed_0307)
}

type Fingerprint = (String, usize, String, String);

const RECORDED_LEN_BYTES_MIN: usize = 128 << 10;
const RECORDED_WIDE_QUERIES_MIN: usize = 20;

const RECORDED_PROOFS: [(&str, usize, &str, &str); 12] = [
    (
        "gf2_256/blake3/ZeroKnowledge/9",
        12520,
        "e443f8b7c72dc862c894e492b30ab49125a440d3adaa0f7b3598ec97d9df687b",
        "33ffcc277a13bb1cd8d2d431c5afb4a20de6aaa9423662e506319ae7afd1e92b",
    ),
    (
        "gf2_128/blake3/ZeroKnowledge/9",
        8392,
        "65644e44355980659c7d9ba07d8e01c3919fe1e9b44aa8a9dbf4570a8f7722a2",
        "c67143d515e12129ebf9588deaebc1c3f3b80c734f0cb462d80d90a0d60370ed",
    ),
    (
        "gf2_256/keccak256/ZeroKnowledge/9",
        12776,
        "62a7449c2af8303161993fa6ba020fa0e64e36682f7625b8d6c187119468f9e9",
        "7c412bd1699d4e07f6e54a920339e50d38a52f0e3463e830bfe07dbb7f31a7ef",
    ),
    (
        "gf2_128/keccak256/ZeroKnowledge/9",
        8488,
        "a112eaf53cd70ace6a6b33d2e9bf2e3366f5c5c731182e9f4a35186e4c3a5210",
        "55e125cbf40f67c5c28baadfcfc3937be0b94057d8196e4bb9c885334c30aa6e",
    ),
    (
        "gf2_256/blake3/Baseline/9",
        9952,
        "f242dc40d57c676fb908ceb3223fe7e163948b45488312f03af7f4be3da1c218",
        "f6e401b770de9b55e17c1155166354c07560bec7861d9fc440c235f805e861d8",
    ),
    (
        "gf2_128/blake3/Baseline/9",
        7184,
        "c33257680496e8da0c68a85827994025508144d0dcb7e726080ee6e35b4f6406",
        "c0308ce32ac50ba4d43a1540addf119679b51629cacdc73ff18daa74e5ea7c15",
    ),
    (
        "gf2_256/keccak256/Baseline/9",
        9696,
        "a5ee1fbe4d1672120eecf014bef826ae15196694ae1d826a6444b5c11216f122",
        "7fb015741647be111e8238728c79f70a8c24ec89a0a89040698d8dfb5305a107",
    ),
    (
        "gf2_128/keccak256/Baseline/9",
        6928,
        "46c01648eefeb8de2b378c219a3deebbf5996a824433280b5502d9dec8cb282e",
        "889910191bca7f044f035a6d4f976f5d715687fe9cbce725225946e61c6e8899",
    ),
    (
        "gf2_128/blake3/ZeroKnowledge/15",
        35232,
        "aa1ec6f4ac1bfaa24cd402431bcd7bd33b3275ed7beafadcbfd2a7ff6685c19f",
        "5e3125b8ef3260b912a9e8e86e1a63a68d58c7034312ba222f449271113de864",
    ),
    (
        "gf2_256/keccak256/Baseline/15",
        46664,
        "2be74d209a9d48578eb93c70f229852d9e945856efa1a255502b2ac55c14efd4",
        "89b184db463392c87c0ef5f47648e855d828228180f08b58a76499069c6dbb6a",
    ),
    (
        "gf2_256/blake3/ZeroKnowledge/12",
        160096,
        "ea34c6a62f79f7eadeb3f21fd9dfd0cfeb6a719dd1edee339f9506ba1135fba3",
        "21f480f0f64689adf64eb7bd40a6f8fc0e9c0bfb37a707dfbe02c6794a6ea7e1",
    ),
    (
        "gf2_128/blake3/ZeroKnowledge/17",
        66128,
        "7479ca10dcf0fa5a690a709114cde1cccfd83c29afcc18eda35acc8002d32a6b",
        "73cc5532f2d71d88d046d63e9fae27c7720c1b7d35fdb0a4b8035d85d29b970e",
    ),
];

fn hex(bytes: &[u8]) -> String {
    let text: String = bytes.iter().map(|byte| format!("{byte:02x}")).collect();
    assert_eq!(text.len(), 2 * bytes.len());
    text
}

fn fingerprint<F: RsField, H: Hasher>(
    parameters: Parameters,
    variant: Variant,
    seed: u64,
) -> Result<Fingerprint, String> {
    let n = parameters.num_variables;
    let tag = format!("{}/{}/{variant:?}/{n}", F::NAME, H::NAME);
    let mut prng = Prng::new(seed);
    let (table, point): (Vec<F>, Vec<F>) = (uniforms(&mut prng, 1 << n), uniforms(&mut prng, n));
    let protocol = Protocol::<F, H>::with_variant(parameters, variant).map_err(|e| format!("{tag}: {e}"))?;
    let instance = prove(&protocol, table, &point, [9; 32]).map_err(|e| format!("{tag}: {e}"))?;
    verify(&protocol, &instance).map_err(|e| format!("{tag}: {e}"))?;
    let (commitment, proof) = (&instance.commitment.0[..], &instance.proof.0[..]);
    assert!(!commitment.is_empty() && !proof.is_empty());
    Ok((tag, proof.len(), hex(&zo0k::blake3::hash(commitment)), hex(&zo0k::blake3::hash(proof))))
}

fn fingerprints() -> Result<Vec<Fingerprint>, String> {
    let (hiding, plain) = (Variant::ZeroKnowledge, Variant::Baseline);
    let mut proofs = Vec::with_capacity(RECORDED_PROOFS.len());
    for variant in [hiding, plain] {
        proofs.push(fingerprint::<Gf2_256, Blake3>(ground::<Gf2_256>(variant)?, variant, 0x5eed_0301)?);
        proofs.push(fingerprint::<Gf2_128, Blake3>(ground::<Gf2_128>(variant)?, variant, 0x5eed_0302)?);
        proofs.push(fingerprint::<Gf2_256, Keccak256>(ground::<Gf2_256>(variant)?, variant, 0x5eed_0303)?);
        proofs.push(fingerprint::<Gf2_128, Keccak256>(ground::<Gf2_128>(variant)?, variant, 0x5eed_0304)?);
    }
    proofs.push(fingerprint::<Gf2_128, Blake3>(large::<Gf2_128>(hiding)?, hiding, 0x5eed_0305)?);
    proofs.push(fingerprint::<Gf2_256, Keccak256>(large::<Gf2_256>(plain)?, plain, 0x5eed_0306)?);
    let mut wide = parameters::<Gf2_256>(12, &[(8, 512)], 0, hiding)?;
    wide.stages[0].queries = wide.stages[0].queries.max(RECORDED_WIDE_QUERIES_MIN);
    proofs.push(fingerprint::<Gf2_256, Blake3>(wide, hiding, 0x5eed_0308)?);
    let _guard = ThreadsGuard::set(TRANSPOSED_THREADS);
    let transposed = parameters::<Gf2_128>(17, &[(1, 140000), (3, 20000), (3, 2500)], 0, hiding)?;
    assert!(transposed.stages[0].queries >= TRANSPOSED_QUERIES_MIN);
    proofs.push(fingerprint::<Gf2_128, Blake3>(transposed, hiding, 0x5eed_0307)?);
    assert!(proofs.len() >= 10 && proofs.iter().all(|proof| proof.1 > 32));
    Ok(proofs)
}

pub fn recorded_proofs() -> Result<(), String> {
    let proofs = fingerprints()?;
    ensure(proofs.iter().any(|proof| proof.1 > RECORDED_LEN_BYTES_MIN), || {
        format!("no recorded proof is longer than {RECORDED_LEN_BYTES_MIN} bytes")
    })?;
    let mut differing = Vec::new();
    for (proof, recorded) in proofs.iter().zip(RECORDED_PROOFS) {
        let (tag, len, commitment, digest) = proof;
        if tag != recorded.0 || commitment != recorded.2 {
            differing.push(format!("{tag} from the commitment on"));
        } else if (*len, digest.as_str()) != (recorded.1, recorded.3) {
            differing.push(format!("{tag} in the proof"));
        }
    }
    ensure(proofs.len() == RECORDED_PROOFS.len() && differing.is_empty(), || {
        format!(
            "{} proofs are recorded, {} are made, these differ: {differing:?}; all of them are now {proofs:?}",
            RECORDED_PROOFS.len(),
            proofs.len()
        )
    })
}

pub fn reference_proof(variant: Variant) -> Result<Vec<u8>, String> {
    let parameters = parameters::<Gf2_256>(9, &[(2, 1100), (3, 300)], 6, variant)?;
    let protocol =
        Protocol::<Gf2_256, Blake3>::with_variant(parameters, variant).map_err(|e| e.to_string())?;
    let mut prng = Prng::new(0x5eed_0106);
    let table: Vec<Gf2_256> = uniforms(&mut prng, 1 << 9);
    let point: Vec<Gf2_256> = uniforms(&mut prng, 9);
    let instance = prove(&protocol, table, &point, [7; 32]).map_err(|e| e.to_string())?;
    let bytes = [&instance.commitment.0[..], &instance.proof.0].concat();
    ensure(bytes.len() > 32, || "the reference proof is empty".into())?;
    Ok(bytes)
}

pub fn threads_agree() -> Result<(), String> {
    let expected = reference_proof(Variant::ZeroKnowledge)?;
    for threads in THREAD_CHOICES {
        let _guard = ThreadsGuard::set(threads);
        ensure(reference_proof(Variant::ZeroKnowledge)? == expected, || {
            format!("{threads} threads give another proof")
        })?;
        if zo0k::parallel::threads_limit() == 1 {
            skip("protocol_concurrent_provers");
            continue;
        }
        let concurrent: Vec<Result<Vec<u8>, String>> = std::thread::scope(|scope| {
            let handles: Vec<_> =
                (0..3).map(|_| scope.spawn(|| reference_proof(Variant::ZeroKnowledge))).collect();
            let joined = handles.into_iter().map(|handle| handle.join());
            joined.map(|result| result.unwrap_or_else(|_| Err("a prover thread panics".into()))).collect()
        });
        for proof in concurrent {
            ensure(proof? == expected, || {
                format!("concurrent provers with {threads} threads give other proofs")
            })?;
        }
    }
    serial_wide_opening(Variant::ZeroKnowledge)
}

fn serial_wide_opening(variant: Variant) -> Result<(), String> {
    let _guard = ThreadsGuard::set(3);
    let mut parameters = parameters::<Gf2_256>(12, &[(8, 512)], 0, variant)?;
    parameters.stages[0].queries = parameters.stages[0].queries.max(20);
    assert!(parameters.stages[0].queries * (1usize << parameters.stages[0].folding) >= 4096);
    let protocol =
        Protocol::<Gf2_256, Blake3>::with_variant(parameters, variant).map_err(|e| e.to_string())?;
    let mut prng = Prng::new(0x5eed_0107);
    let instance = instance(&protocol, &mut prng)?;
    verify(&protocol, &instance).map_err(|e| e.to_string())?;
    zo0k::parallel::with_single_thread(|| verify(&protocol, &instance))
        .map_err(|e| format!("serial wide opening failed: {e}"))?;
    let mut tampered = instance.clone();
    tampered.proof.0[0] ^= 1;
    zo0k::parallel::with_single_thread(|| rejected(&protocol, &tampered))
        .map_err(|e| format!("serial wide opening accepted tampered proof: {e}"))?;
    ensure(zo0k::parallel::threads() == crate::threads::granted(3), || {
        "serial wide opening changed threads".into()
    })
}

const WIDE_NUM_VARIABLES: usize = 31;
const WIDE_FOLDINGS: std::ops::RangeInclusive<usize> = 26..=31;
const WIDE_DOMAIN_SIZES: [usize; 2] = [1 << 12, 1 << 13];
const WIDE_QUERIES: usize = 200;
const WIDE_PROOF_LENS_BYTES: [usize; 3] = [0, 1 << 13, 1 << 16];
const WIDE_GROUND_POW_BITS: u32 = 40;
const WIDE_SETS: [usize; 2] = [22, 10];
const WIDE_R1CS_SETS_NARROW: [usize; 2] = [2, 0];
const TOO_SHORT: Error = Error::InvalidProof("the proof is too short");

type WideProtocol<F> = Protocol<F, Blake3>;

fn wide_protocol<F: RsField>(
    num_variables: usize,
    folding: usize,
    domain_size: usize,
    sumcheck_pow_bits: u32,
    variant: Variant,
) -> Result<Option<WideProtocol<F>>, String> {
    assert!(folding <= num_variables && num_variables <= WIDE_NUM_VARIABLES);
    assert!(WIDE_QUERIES < domain_size);
    let mut stage = StageParameters::new(folding, domain_size, WIDE_QUERIES);
    stage.sumcheck_pow_bits = sumcheck_pow_bits;
    let parameters = Parameters {
        num_variables,
        stages: vec![stage],
        security_bits: 1,
        pow_bits: 0,
        base_case_pow_bits: 0,
        johnson_slack: 0.02,
    };
    match Protocol::with_variant(parameters.clone(), variant) {
        Ok(protocol) => Ok(Some(protocol)),
        Err(Error::InvalidParameters(_)) if variant == Variant::Baseline && folding == num_variables => {
            Ok(None)
        }
        Err(other) => Err(format!("{} {variant:?}: {parameters:?} are rejected: {other}", F::NAME)),
    }
}

fn wide_protocols<F: RsField>(variant: Variant) -> Result<Vec<[WideProtocol<F>; 2]>, String> {
    let mut protocols = Vec::with_capacity(WIDE_SETS[0]);
    for folding in WIDE_FOLDINGS {
        let widths = [Some(WIDE_NUM_VARIABLES), (folding < WIDE_NUM_VARIABLES).then_some(folding)];
        for num_variables in widths.into_iter().flatten() {
            for domain_size in WIDE_DOMAIN_SIZES {
                let plain = wide_protocol::<F>(num_variables, folding, domain_size, 0, variant)?;
                let ground =
                    wide_protocol::<F>(num_variables, folding, domain_size, WIDE_GROUND_POW_BITS, variant)?;
                ensure(plain.is_some() == ground.is_some(), || "grinding changes the layout".into())?;
                protocols.extend(plain.zip(ground).map(|(plain, ground)| [plain, ground]));
            }
        }
    }
    let expected = WIDE_SETS[usize::from(variant == Variant::Baseline)];
    ensure(protocols.len() == expected, || {
        format!(
            "{} {variant:?}: {} wide parameter sets are accepted, not {expected}",
            F::NAME,
            protocols.len()
        )
    })?;
    Ok(protocols)
}

fn wide_instance<F: RsField>(num_variables: usize, variant: Variant) -> Result<Option<R1cs<F>>, String> {
    assert!((2..=WIDE_NUM_VARIABLES).contains(&num_variables));
    let witness_len = match variant {
        Variant::ZeroKnowledge => 1usize << (num_variables - 1),
        Variant::Baseline => 1usize << num_variables,
    };
    let empty = || SparseMatrix::<F>::new(0, witness_len, Vec::new()).map_err(|e| e.to_string());
    match R1cs::new(Vec::new(), witness_len, empty()?, empty()?, empty()?) {
        Ok(instance) => {
            ensure(instance.num_variables_for(variant) == num_variables, || {
                format!("an R1CS witness of {witness_len} entries is not committed in 2^{num_variables}")
            })?;
            Ok(Some(instance))
        }
        Err(Error::InvalidInput(_)) if usize::BITS == 32 => Ok(None),
        Err(other) => Err(format!("an R1CS instance of {witness_len} witness entries: {other}")),
    }
}

fn short_proofs_are_too_short<F: RsField>(
    protocol: &WideProtocol<F>,
    instance: Option<&R1cs<F>>,
) -> Result<(), String> {
    let parameters = protocol.parameters();
    let point = vec![F::ZERO; parameters.num_variables];
    assert_eq!(parameters.stages.len(), 1);
    for len_bytes in WIDE_PROOF_LENS_BYTES {
        let proof = Proof(vec![0; len_bytes]);
        let (path, outcome) = match instance {
            Some(instance) => ("R1CS", r1cs::verify(instance, protocol, &proof)),
            None => ("opening", protocol.verify(&Commitment([0; 32]), &point, F::ZERO, &proof)),
        };
        ensure(outcome == Err(TOO_SHORT), || {
            format!(
                "{} {:?} {path}: {len_bytes} zero bytes for {parameters:?} give {outcome:?}",
                F::NAME,
                protocol.variant()
            )
        })?;
    }
    Ok(())
}

fn wide_short_proofs<F: RsField>() -> Result<usize, String> {
    let mut r1cs_sets = 0;
    for variant in [Variant::ZeroKnowledge, Variant::Baseline] {
        let protocols = wide_protocols::<F>(variant)?;
        for [plain, ground] in &protocols {
            short_proofs_are_too_short(plain, None)?;
            short_proofs_are_too_short(ground, None)?;
        }
        for [plain, ground] in &protocols {
            let num_variables = plain.parameters().num_variables;
            let Some(instance) = wide_instance::<F>(num_variables, variant)? else {
                continue;
            };
            short_proofs_are_too_short(ground, Some(&instance))?;
            short_proofs_are_too_short(plain, Some(&instance))?;
            r1cs_sets += 1;
        }
    }
    assert!(r1cs_sets <= WIDE_SETS[0] + WIDE_SETS[1]);
    Ok(r1cs_sets)
}

pub fn wide_parameters_reject_short_proofs() -> Result<(), String> {
    const { assert!(WIDE_PROOF_LENS_BYTES[2] < 16 << *WIDE_FOLDINGS.start()) };
    let sets = [wide_short_proofs::<Gf2_128>()?, wide_short_proofs::<Gf2_256>()?];
    let all = WIDE_SETS[0] + WIDE_SETS[1];
    let expected = if usize::BITS == 32 { WIDE_R1CS_SETS_NARROW } else { [all, all] };
    ensure(sets == expected, || {
        format!("the R1CS path ran on {sets:?} wide parameter sets, not {expected:?}")
    })
}

const ADDRESS_SPACE_NUM_VARIABLES: std::ops::RangeInclusive<usize> = 22..=25;
const ADDRESS_SPACE_ERROR: &str = "the prover needs more memory than this target can address";

fn commits_check_address_space<F: RsField>(beyond_from: usize) -> Result<(), String> {
    assert!(ADDRESS_SPACE_NUM_VARIABLES.contains(&beyond_from));
    for num_variables in ADDRESS_SPACE_NUM_VARIABLES {
        let parameters = Parameters::standard(num_variables, 100, F::SIZE).map_err(|e| e.to_string())?;
        let protocol = WideProtocol::<F>::new(parameters).map_err(|e| e.to_string())?;
        let fits = usize::BITS > 32 || num_variables < beyond_from;
        let expected = if fits {
            Error::InvalidInput("the table must have 2^num_variables entries")
        } else {
            Error::InvalidParameters(ADDRESS_SPACE_ERROR.into())
        };
        let checked = protocol.check_address_space();
        let committed = protocol.commit(Vec::new(), &mut Rng::from_seed([7; 32])).map(|_| ());
        let prover = format!("{} with 2^{num_variables} entries", F::NAME);
        ensure(checked.is_ok() == fits && (fits || checked == Err(expected.clone())), || {
            format!("{prover}: the address space check gives {checked:?}")
        })?;
        ensure(committed == Err(expected), || format!("{prover}: an empty table gives {committed:?}"))?;
    }
    Ok(())
}

fn later_stage_checks_address_space<F: RsField>(fits_narrow: bool) -> Result<(), String> {
    let parameters = crate::fixed::later_stage_parameters();
    assert!(parameters.stages.len() == 2);
    let protocol = WideProtocol::<F>::new(parameters).map_err(|e| e.to_string())?;
    assert!(protocol.variant() == Variant::ZeroKnowledge);
    let fits = usize::BITS > 32 || fits_narrow;
    let expected = if fits {
        Error::InvalidInput("the table must have 2^num_variables entries")
    } else {
        Error::InvalidParameters(ADDRESS_SPACE_ERROR.into())
    };
    let checked = protocol.check_address_space();
    let committed = protocol.commit(Vec::new(), &mut Rng::from_seed([7; 32])).map(|_| ());
    let prover = format!("{} with a second stage of 2^27 symbols", F::NAME);
    ensure(checked.is_ok() == fits && (fits || checked == Err(expected.clone())), || {
        format!("{prover}: the address space check gives {checked:?}")
    })?;
    ensure(committed == Err(expected), || format!("{prover}: an empty table gives {committed:?}"))
}

pub fn commit_checks_address_space() -> Result<(), String> {
    commits_check_address_space::<Gf2_128>(25)?;
    commits_check_address_space::<Gf2_256>(24)?;
    later_stage_checks_address_space::<Gf2_128>(true)?;
    later_stage_checks_address_space::<Gf2_256>(false)
}

const NARROW_POINTER_BITS: u32 = 16;
const LEAF_COLUMN_BYTES: [usize; 5] = [32, 1 << 12, 1 << 13, 1 << 14, 1 << 15];
const LEAF_COUNTS: [usize; 3] = [1, 3, 9];
const LEAF_SWEEP_LANES: [usize; 5] = [1, 2, 4, 8, 16];
const LEAF_SWEEP_LEAVES: [usize; 5] = [1, 3, 8, 16, 1000];
const LEAF_SWEEP_OFFSETS: [i64; 7] = [-41, -40, -1, 0, 1, 40, 41];
const LEAF_SCRATCH_BATCHES: [(u32, usize, usize, u64, usize); 32] = [
    (32, 8, 8, 1032, 8),
    (32, 8, 3, 1032, 3),
    (32, 16, 16, (1 << 27) - 1, 16),
    (32, 16, 16, 1 << 27, 15),
    (32, 8, 8, (1 << 28) - 1, 8),
    (32, 8, 8, 1 << 28, 7),
    (32, 8, 8, (1 << 29) - 1, 4),
    (32, 8, 8, 1 << 29, 3),
    (32, 8, 8, (1 << 29) + 40, 3),
    (32, 8, 1, (1 << 29) + 40, 1),
    (32, 16, 2, (1 << 29) + 40, 2),
    (32, 8, 8, (1 << 30) - 1, 2),
    (32, 8, 8, 1 << 30, 1),
    (32, 8, 8, (1 << 30) + 40, 1),
    (32, 8, 8, (1 << 31) - 1, 1),
    (32, 8, 8, 1 << 31, 0),
    (32, 8, 8, (1 << 32) + 320, 0),
    (64, 8, 8, (1 << 29) + 40, 8),
    (64, 8, 8, (1 << 32) + 320, 8),
    (64, 8, 8, (1 << 60) - 1, 8),
    (64, 8, 8, 1 << 60, 7),
    (64, 8, 8, (1 << 61) - 1, 4),
    (64, 8, 8, 1 << 61, 3),
    (64, 8, 8, (1 << 62) - 1, 2),
    (64, 8, 8, 1 << 62, 1),
    (64, 8, 8, (1 << 63) - 1, 1),
    (64, 8, 8, 1 << 63, 0),
    (64, 16, 16, u64::MAX, 0),
    (16, 8, 8, 4095, 8),
    (16, 8, 8, 4096, 7),
    (16, 8, 8, 32767, 1),
    (16, 8, 8, 32768, 0),
];

fn leaf_scratch_bounds(pointer_bits: u32) -> Result<usize, String> {
    assert!((NARROW_POINTER_BITS..=64).contains(&pointer_bits));
    let scratch_bytes_max = (1u128 << (pointer_bits - 1)) - 1;
    let mut reduced = 0;
    for shift in 1..=5 {
        for offset in LEAF_SWEEP_OFFSETS {
            let around = (1u128 << (pointer_bits - shift)) as i128 + i128::from(offset);
            let Ok(leaf_len_bytes) = u64::try_from(around) else {
                continue;
            };
            for lanes in LEAF_SWEEP_LANES {
                for leaves in LEAF_SWEEP_LEAVES {
                    let batch = leaf_scratch_batch(lanes, leaves, leaf_len_bytes, pointer_bits);
                    let wanted = lanes.min(leaves);
                    let fits = batch as u128 * u128::from(leaf_len_bytes) <= scratch_bytes_max;
                    let next_fits = (batch as u128 + 1) * u128::from(leaf_len_bytes) <= scratch_bytes_max;
                    ensure(batch <= wanted && fits && (batch == wanted || !next_fits), || {
                        format!(
                            "{lanes} lanes hash {leaves} leaves of {leaf_len_bytes} bytes in batches of \
                             {batch} under pointers of {pointer_bits} bits"
                        )
                    })?;
                    reduced += usize::from(batch < wanted);
                }
            }
        }
    }
    Ok(reduced)
}

fn leaf_paths_agree<F: RsField, H: Hasher>(prng: &mut Prng) -> Result<[usize; 3], String> {
    let mut paths = [0; 3];
    for column_bytes in LEAF_COLUMN_BYTES {
        for (rest_len, count) in [0, 1].into_iter().flat_map(|rest| LEAF_COUNTS.map(|count| (rest, count))) {
            let width = column_bytes / F::BYTES;
            let positions: Vec<usize> = (0..count).map(|index| 3 * index + 1).collect();
            let columns: Vec<Vec<F>> = (0..count).map(|_| uniforms(prng, width)).collect();
            let rests: Vec<Vec<F>> = (0..count).map(|_| uniforms(prng, rest_len)).collect();
            let streamed = |index: usize| {
                let leaf = columns[index].iter().chain(&rests[index]).copied();
                (positions[index], merkle::leaf_digest::<H, F>(positions[index], leaf))
            };
            let expected: Vec<(usize, Digest)> = (0..count).map(streamed).collect();
            let leaf_len_bytes = 8 + ((width + rest_len) * F::BYTES) as u64;
            for &isa in Isa::available() {
                let wanted = isa.hash_lanes().min(count);
                let batch = leaf_scratch_batch(isa.hash_lanes(), count, leaf_len_bytes, NARROW_POINTER_BITS);
                paths[usize::from(batch > 0) + usize::from(batch == wanted)] += 1;
                for pointer_bits in [NARROW_POINTER_BITS, usize::BITS] {
                    let leaves =
                        hash_leaf_slice::<H, F>(isa, &positions, &columns, &rests, width, pointer_bits);
                    ensure(leaves == expected, || {
                        format!(
                            "{} {} {isa}: {count} leaves of {leaf_len_bytes} bytes hash to other digests \
                             under pointers of {pointer_bits} bits than one at a time",
                            F::NAME,
                            H::NAME
                        )
                    })?;
                }
            }
        }
    }
    assert!(paths.iter().sum::<usize>() >= LEAF_COLUMN_BYTES.len() * LEAF_COUNTS.len() * 2);
    Ok(paths)
}

pub fn leaf_scratch_fits() -> Result<(), String> {
    for (pointer_bits, lanes, leaves, leaf_len_bytes, expected) in LEAF_SCRATCH_BATCHES {
        let batch = leaf_scratch_batch(lanes, leaves, leaf_len_bytes, pointer_bits);
        ensure(batch == expected, || {
            format!(
                "{lanes} lanes hash {leaves} leaves of {leaf_len_bytes} bytes in batches of {batch} under \
                 pointers of {pointer_bits} bits, not of {expected}"
            )
        })?;
    }
    for pointer_bits in [NARROW_POINTER_BITS, 32, 64] {
        let reduced = leaf_scratch_bounds(pointer_bits)?;
        ensure(reduced > 0, || format!("no batch is reduced under pointers of {pointer_bits} bits"))?;
    }
    let mut prng = Prng::new(0x5eed_0108);
    let paths = [
        leaf_paths_agree::<Gf2_128, Blake3>(&mut prng)?,
        leaf_paths_agree::<Gf2_256, Blake3>(&mut prng)?,
        leaf_paths_agree::<Gf2_128, Keccak256>(&mut prng)?,
        leaf_paths_agree::<Gf2_256, Keccak256>(&mut prng)?,
    ];
    ensure(paths.iter().all(|counts| counts.iter().all(|&count| count > 0)), || {
        format!("the leaves were streamed, hashed in reduced batches and in whole batches {paths:?} times")
    })
}

fn check_protocol_verify_serial<F: RsField, H: Hasher>(
    prng: &mut Prng,
    num_variables: usize,
    schedule: &[(usize, usize)],
    variant: Variant,
) -> Result<(), String> {
    let params = parameters::<F>(num_variables, schedule, 0, variant)?;
    let protocol = Protocol::<F, H>::with_variant(params, variant).map_err(|e| e.to_string())?;
    let inst = instance::<F, H>(&protocol, prng)?;
    let before = zo0k::parallel::dispatches();
    verify(&protocol, &inst).map_err(|e| e.to_string())?;
    let after = zo0k::parallel::dispatches();
    ensure(after == before, || {
        format!("{} {} {variant:?} verify dispatched {} parallel jobs", F::NAME, H::NAME, after - before)
    })
}

fn check_r1cs_verify_serial<F: RsField, H: Hasher>(prng: &mut Prng, variant: Variant) -> Result<(), String> {
    let rows = 1usize << 13;
    let public_len = 2;
    let witness_len = rows - public_len;
    let public_input = vec![F::ONE, F::from_integer(1)];
    let witness: Vec<F> = uniforms(prng, witness_len);
    let mut a_entries = Vec::with_capacity(rows);
    let mut b_entries = Vec::with_capacity(rows);
    let mut c_entries = Vec::with_capacity(rows);
    for r in 0..rows {
        let col = public_len + (r % witness_len);
        let a_val = F::ONE;
        let b_val = F::from_integer(1);
        a_entries.push(r1cs::SparseEntry { row: r, column: col, value: a_val });
        b_entries.push(r1cs::SparseEntry { row: r, column: 0, value: b_val });
        c_entries.push(r1cs::SparseEntry { row: r, column: col, value: a_val });
    }
    let a = SparseMatrix::new(rows, public_len + witness_len, a_entries).map_err(|e| e.to_string())?;
    let b = SparseMatrix::new(rows, public_len + witness_len, b_entries).map_err(|e| e.to_string())?;
    let c = SparseMatrix::new(rows, public_len + witness_len, c_entries).map_err(|e| e.to_string())?;
    let r1cs_inst = R1cs::new(public_input, witness_len, a, b, c).map_err(|e| e.to_string())?;
    let num_vars = r1cs_inst.num_variables_for(variant);
    let params = parameters::<F>(num_vars, &[(5, 1 << 12), (4, 1 << 10)], 0, variant)?;
    let protocol = Protocol::<F, H>::with_variant(params, variant).map_err(|e| e.to_string())?;
    let mut rng = Rng::from_seed(prng.seed_bytes());
    let proof = r1cs::prove(&r1cs_inst, &protocol, &witness, &mut rng).map_err(|e| e.to_string())?;
    let before = zo0k::parallel::dispatches();
    r1cs::verify(&r1cs_inst, &protocol, &proof).map_err(|e| e.to_string())?;
    let after = zo0k::parallel::dispatches();
    ensure(after == before, || {
        format!("r1cs {} {} {variant:?} verify dispatched {} parallel jobs", F::NAME, H::NAME, after - before)
    })
}

pub fn verifier_is_single_threaded() -> Result<(), String> {
    let _guard = ThreadsGuard::set(4);
    let mut prng = Prng::new(0x5eed_0109);
    let prove_before = zo0k::parallel::dispatches();
    check_protocol_verify_serial::<Gf2_256, Blake3>(
        &mut prng,
        14,
        &[(5, 1 << 12), (4, 1 << 10)],
        Variant::ZeroKnowledge,
    )?;
    check_protocol_verify_serial::<Gf2_256, Blake3>(&mut prng, 14, &[(6, 1 << 12)], Variant::Baseline)?;
    check_protocol_verify_serial::<Gf2_128, Keccak256>(
        &mut prng,
        13,
        &[(4, 1 << 11), (4, 1 << 9)],
        Variant::ZeroKnowledge,
    )?;
    check_r1cs_verify_serial::<Gf2_256, Blake3>(&mut prng, Variant::ZeroKnowledge)?;
    check_r1cs_verify_serial::<Gf2_256, Blake3>(&mut prng, Variant::Baseline)?;
    let prove_after = zo0k::parallel::dispatches();
    if zo0k::parallel::threads() > 1 {
        ensure(prove_after > prove_before, || {
            "parallel dispatch counter did not advance during multi-threaded proving".into()
        })?;
    }
    Ok(())
}
