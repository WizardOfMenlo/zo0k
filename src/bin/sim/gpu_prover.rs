use crate::fields::uniforms;
use crate::fixed_protocol::parameters;
use crate::gpu_commit::{Variant as Device, commit_bytes_min, equipped, proven, variants};
use crate::gpu_mains::main_terms_min;
use crate::gpu_power::{cpu_sums, power_terms_min, random_rows};
use crate::prng::Prng;
use crate::protocol::{generate_for, random_input};
use crate::r1cs_protocol::{generate_r1cs_parameters, sample_r1cs, sparse_instance};
use crate::report::{Ctx, Failure, ensure, guarded, run_self, run_self_within};
use std::marker::PhantomData;
use std::process::ExitCode;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;
use zo0k::gpu::cuda::Tier;
use zo0k::gpu::cuda::plan::{self, Layout};
use zo0k::gpu::{Fault, MERKLE_ROWS_MAX, limits};
use zo0k::parameters::{Parameters, Stage, StageParameters, Variant};
use zo0k::r1cs::{self, R1cs, SparseEntry, SparseMatrix};
use zo0k::{
    Blake3, Commitment, Cpu, Error, Field, Gf2_128, Gf2_256, Gpu, Hasher, Keccak256, Protocol, Rng, RsField,
    Witness, parallel,
};

const SWEEP_NUM_VARIABLES: usize = 11;
const SWEEP_SCHEDULE: [(usize, usize); 4] = [(3, 1500), (2, 700), (1, 500), (3, 300)];
const SWEEP_SAMPLES: usize = 6;
const SWEEP_STAGES: u64 = SWEEP_SCHEDULE.len() as u64;
const SINGLE_NUM_VARIABLES: usize = 6;
const SINGLE_SCHEDULE: [(usize, usize); 1] = [(3, 256)];
const LARGE_NUM_VARIABLES: usize = 16;
const LARGE_SCHEDULE: [(usize, usize); 3] = [(4, 270_000), (4, 17_000), (4, 2048)];
const LARGE_COMMITS: u64 = 2;
const KEPT_NUM_VARIABLES: usize = 20;
const KEPT_SCHEDULE: [(usize, usize); 4] = [(4, 270_000), (4, 17_000), (4, 2048), (4, 512)];
const LINEAR_QUERIES: usize = 100;
const LINEAR_DOMAIN_SIZE: usize = 1024;
const FIXED_POW_BITS: u32 = 2;
const SEAM_BYTES: [usize; 4] = [usize::MAX, 8 << 20, 1 << 20, 2 << 20];
const WRONG_CODEWORD: &str =
    "the gpu failed after it committed to a codeword that the cpu does not reproduce";
const REJECTED: &str = "the gpu committed to a codeword that the verifier rejects";
const LOST_CHILD: &str = "--gpu-lost-prover";
const LOST_DONE: &str = "gpu-lost-prover: done after ";
const WARM_CHILD: &str = "--gpu-refused-warm";
const WARM_DONE: &str = "gpu-refused-warm: done after ";
const WARM_ROUNDS_MAX: u64 = 256;
const WARM_ROUNDS_MIN: u64 = 12;
const SHARED_CHILD: &str = "--gpu-shared";
const SHARED_DONE: &str = "gpu-shared: done after ";
const SHARED_STEP: &str = "gpu-shared: step ";
const SHARED_SECONDS_MAX: u64 = 240;
const SHARED_NUM_VARIABLES: usize = 22;
const SHARED_SCHEDULE: [(usize, usize); 4] = [(4, 1_080_000), (4, 66_000), (4, 4200), (4, 512)];
const SHARED_COMMITTERS: u64 = 1;
const SHARED_COMMITS: u64 = 32;
const SHARED_PROVERS: u64 = 1;
const SHARED_PROOFS: u64 = 8;
const SHARED_STEPS: u64 = SHARED_COMMITTERS * SHARED_COMMITS + SHARED_PROVERS * SHARED_PROOFS;
const SHARED_HELPERS: u64 = 5;
const SHARED_ROUNDS_MAX: u64 = 1 << 12;
const SHARED_PAUSE_MICROS_MAX: usize = 20_000;
const SHARED_POWER_ROWS: usize = 9;
const SHARED_POWER_LOG: u32 = 14;
const SHARED_CROSSINGS_MIN: u64 = 8;
const GATHER_REQUESTS: u64 = 3;
const POWER_REQUESTS: u64 = 3;
const KEEP_REQUESTS: u64 = 2;
const MAIN_LAUNCHES: u64 = 2;
const PLAIN_WITNESS_LEN: usize = 15;
const CORRUPT_SEEDS: usize = 16;

enum Statement<F> {
    Evaluation { table: Vec<F>, point: Vec<F> },
    Linear { instance: Box<R1cs<F>>, witness: Vec<F> },
}

struct Case<F, H> {
    tag: String,
    parameters: Parameters,
    variant: Variant,
    cpu: Cpu,
    statement: Statement<F>,
    seed: [u8; 32],
    hash: PhantomData<H>,
}

type StageWork = (u64, u64, u64, u64);

#[derive(Default)]
struct Work {
    commits: u64,
    dispatches: u64,
    first_commit: u64,
    first_encode: u64,
    requests: u64,
    first_requests: u64,
    powers: u64,
    power_launches: u64,
    first_power: u64,
    last_power: u64,
    mains: u64,
    keep_request: u64,
}

fn skip_levels(len: usize, leaf_len_bytes: usize) -> usize {
    assert!(len >= 1 && leaf_len_bytes >= 8);
    if len < 1 << 15 {
        0
    } else if len >= 1 << 18 && leaf_len_bytes <= 1024 {
        5
    } else {
        3
    }
}

fn pow_bits_max(parameters: &Parameters) -> u32 {
    let stages = parameters.stages.iter().map(|stage| stage.sumcheck_pow_bits.max(stage.ood_pow_bits));
    let bits = stages.chain([parameters.pow_bits, parameters.base_case_pow_bits]).max().unwrap_or(0);
    assert!(bits >= parameters.pow_bits && bits >= parameters.base_case_pow_bits);
    bits
}

impl<F: RsField, H: Hasher> Case<F, H> {
    fn protocol(&self, gpu: Option<&Gpu>) -> zo0k::Result<Protocol<F, H>> {
        let protocol =
            Protocol::<F, H>::with_variant(self.parameters.clone(), self.variant)?.with_cpu(self.cpu);
        assert!(protocol.gpu().is_none() && *protocol.cpu() == self.cpu);
        Ok(match gpu {
            Some(gpu) => protocol.with_gpu(gpu.clone()),
            None => protocol,
        })
    }

    fn prove(&self, gpu: Option<&Gpu>) -> zo0k::Result<Vec<u8>> {
        let protocol = self.protocol(gpu)?;
        let mut rng = Rng::from_seed(self.seed);
        match &self.statement {
            Statement::Evaluation { table, point } => {
                let (commitment, witness) = protocol.commit(table.clone(), &mut rng)?;
                let (value, proof) = protocol.prove(&commitment, witness, point, &mut rng)?;
                protocol.verify(&commitment, point, value, &proof)?;
                Ok([&commitment.0[..], &proof.0].concat())
            }
            Statement::Linear { instance, witness } => {
                let proof = r1cs::prove(instance, &protocol, witness, &mut rng)?;
                r1cs::verify(instance, &protocol, &proof)?;
                Ok(proof.0)
            }
        }
    }

    fn commit(&self, gpu: Option<&Gpu>) -> zo0k::Result<(Commitment, Witness<F>)> {
        let Statement::Evaluation { table, .. } = &self.statement else {
            return Err(Error::InvalidInput("only an evaluation statement commits to a table"));
        };
        let protocol = self.protocol(gpu)?;
        assert!(table.len() == 1 << self.parameters.num_variables);
        protocol.commit(table.clone(), &mut Rng::from_seed(self.seed))
    }

    fn keeps_main(&self, gpu: &Gpu, stage: &Stage) -> bool {
        let follows = matches!(self.statement, Statement::Evaluation { .. });
        let terms_min = gpu.main_terms_min::<F>(self.cpu.isa(), parallel::threads());
        assert!(stage.rows() >= 1 && stage.main_len >= 1);
        let offered = terms_min.is_some_and(|terms| stage.rows() * stage.main_len >= terms);
        follows && offered && stage.main_len.is_power_of_two()
    }

    fn stage_work(&self, gpu: &Gpu, tier: Tier, stage: &Stage, is_last: bool) -> Option<StageWork> {
        let bytes_min = gpu.commit_bytes_min::<H, F>(self.cpu.isa(), parallel::threads())?;
        let rows = stage.rows() + usize::from(is_last && stage.is_zero_knowledge());
        let large = rows * stage.domain_size * F::BYTES >= bytes_min && rows <= MERKLE_ROWS_MAX;
        let layout = Layout::new(rows, stage.dimension(), stage.domain_size).filter(|_| large)?;
        let steps = plan::encode_steps(&layout, tier.radix_max()).len();
        let chunks = plan::leaf_chunks(rows, F::BYTES);
        let roots = chunks + skip_levels(stage.domain_size, 8 + rows * F::BYTES);
        let asked = 5 + u64::from(layout.quotient_block > 0) + u64::from(chunks > 1);
        assert!(steps >= 1 && roots >= 1 && asked >= 5);
        Some(((steps + roots) as u64, asked, 2 + u64::from(layout.quotient_block > 0), steps as u64))
    }

    fn power_launches(&self, gpu: &Gpu, source: &Stage, next: &Stage) -> Result<u64, String> {
        let Some(terms_min) = gpu.power_terms_min::<F>(self.cpu.isa(), parallel::threads()) else {
            return Ok(0);
        };
        let len = next.rows() * next.main_len;
        let (fewest, most) = (2 * len, (1 + source.queries) * len);
        assert!(len >= 2 && fewest <= most);
        ensure((fewest >= terms_min || most < terms_min) && source.queries < plan::POWER_ROWS_MAX, || {
            format!(
                "{}: {} queries and {len} coefficients do not say on which side of the power rows limit {terms_min} the stage is",
                self.tag, source.queries
            )
        })?;
        Ok(if most < terms_min { 0 } else { (F::BYTES / 16) as u64 })
    }

    fn work(&self, gpu: &Gpu, tier: Tier) -> Result<Work, String> {
        let protocol = self.protocol(None).map_err(|e| format!("{}: {e}", self.tag))?;
        let stages = &protocol.layout().stages;
        let mut work = Work::default();
        let on_device: Vec<Option<StageWork>> = stages
            .iter()
            .enumerate()
            .map(|(index, stage)| self.stage_work(gpu, tier, stage, index + 1 == stages.len()))
            .collect();
        for (index, stage) in stages.iter().enumerate() {
            if let Some((commit, asked, before_keep, encode)) = on_device[index] {
                let kept = u64::from(index == 0 && self.keeps_main(gpu, stage));
                work.commits += 1;
                work.dispatches += commit + kept * MAIN_LAUNCHES;
                work.requests += asked + GATHER_REQUESTS + kept * KEEP_REQUESTS;
                if index == 0 {
                    (work.first_commit, work.first_requests) = (commit, asked + kept * KEEP_REQUESTS);
                    (work.mains, work.keep_request, work.first_encode) = (kept, before_keep, encode);
                }
            }
            if index > 0 {
                work.dispatches += u64::from(on_device[index - 1].is_some());
                let launches = self.power_launches(gpu, &stages[index - 1], stage)?;
                if launches > 0 {
                    work.first_power = if work.powers == 0 { work.dispatches } else { work.first_power };
                    (work.last_power, work.power_launches) = (work.dispatches, launches);
                    work.powers += 1;
                    work.dispatches += launches;
                    work.requests += POWER_REQUESTS;
                }
            }
        }
        work.dispatches += u64::from(on_device.last().is_some_and(Option::is_some));
        assert!(work.commits <= stages.len() as u64 && work.dispatches >= 3 * work.commits);
        assert!(work.requests >= 8 * work.commits && work.first_requests <= work.requests);
        assert!(work.powers < stages.len() as u64 && work.first_power <= work.last_power);
        assert!(work.first_encode <= work.first_commit && work.mains <= 1);
        Ok(work)
    }

    fn commits(&self, device: &Device, expected: &[u8]) -> Result<Work, String> {
        let tag = format!("{}, {}", device.label, self.tag);
        let gpu = &device.gpu;
        let work = self.work(gpu, device.tier)?;
        let bits_min = gpu.pow_bits_min::<H>(self.cpu.isa(), parallel::threads());
        let silent = bits_min.is_none_or(|bits| pow_bits_max(&self.parameters) < bits);
        let before = (gpu.commits(), gpu.dispatches(), gpu.memory_requests(), gpu.marks());
        let found = self.prove(Some(gpu)).map_err(|e| format!("{tag}: the gpu gives {e}"))?;
        let (commits, dispatches) = (gpu.commits() - before.0, gpu.dispatches() - before.1);
        let (requests, marks) = (gpu.memory_requests() - before.2, gpu.marks() - before.3);
        ensure(found == expected, || {
            format!("{tag}: a prover that commits on the device gives another proof")
        })?;
        ensure(marks == work.mains && gpu.queued_commits() == 0, || {
            format!(
                "{tag}: the marks of {marks} witnesses are computed, the device keeps the rows of {}, and {} commits are between their steps",
                work.mains,
                gpu.queued_commits()
            )
        })?;
        let counted = dispatches == work.dispatches || (!silent && dispatches > work.dispatches);
        let asked = requests == work.requests;
        ensure(commits == work.commits && counted && asked && !gpu.is_retired(), || {
            format!(
                "{tag}: {commits} device commits in {dispatches} dispatches and {requests} memory requests, and {} in {} and {} are expected",
                work.commits, work.dispatches, work.requests
            )
        })?;
        Ok(work)
    }

    fn agrees(&self, device: &Device) -> Result<(Vec<u8>, Work), String> {
        let tag = format!("{}, {}", device.label, self.tag);
        let expected = self.prove(None).map_err(|e| format!("{tag}: the cpu gives {e}"))?;
        let work = self.commits(device, &expected)?;
        assert!(!expected.is_empty() && work.first_commit <= work.dispatches);
        Ok((expected, work))
    }
}

fn tiers() -> Result<Vec<(&'static str, Option<Tier>)>, String> {
    let known = variants()?;
    let tiers: Vec<(&'static str, Option<Tier>)> = known
        .iter()
        .enumerate()
        .map(|(index, variant)| (variant.label, (index > 0).then_some(variant.tier)))
        .collect();
    assert!(tiers.len() == known.len() && tiers.first().is_none_or(|(_, tier)| tier.is_none()));
    Ok(tiers)
}

fn forced(label: &'static str, tier: Option<Tier>) -> Result<Device, String> {
    let device = proven(label, equipped(label, tier)?, tier)?;
    device.gpu.lower_commit_bytes_min(0);
    device.gpu.lower_power_terms_min(0);
    device.gpu.lower_main_terms_min(0);
    let minimums = [commit_bytes_min::<Gf2_128>(&device.gpu), commit_bytes_min::<Gf2_256>(&device.gpu)];
    ensure(minimums == [Some(0); 2] && device.gpu.commits() == 0, || {
        format!("{label}: a gpu whose device commit limit is lowered to 0 has the minimums {minimums:?}")
    })?;
    let terms = [power_terms_min::<Gf2_128>(&device.gpu), power_terms_min::<Gf2_256>(&device.gpu)];
    ensure(terms == [Some(0); 2], || {
        format!("{label}: a gpu whose power rows limit is lowered to 0 has the minimums {terms:?}")
    })?;
    let mains = [main_terms_min::<Gf2_128>(&device.gpu), main_terms_min::<Gf2_256>(&device.gpu)];
    ensure(mains == [Some(0); 2], || {
        format!("{label}: a gpu whose kept rows limit is lowered to 0 has the minimums {mains:?}")
    })?;
    Ok(device)
}

static FORCED: OnceLock<Result<Vec<Device>, String>> = OnceLock::new();

fn forced_devices() -> Result<&'static [Device], String> {
    let built =
        FORCED.get_or_init(|| tiers()?.into_iter().map(|(label, tier)| forced(label, tier)).collect());
    match built {
        Ok(devices) => Ok(devices),
        Err(reason) => Err(reason.clone()),
    }
}

fn fixed_evaluation<F: RsField, H: Hasher>(
    num_variables: usize,
    schedule: &[(usize, usize)],
    variant: Variant,
) -> Result<Case<F, H>, String> {
    let parameters = parameters::<F>(num_variables, schedule, FIXED_POW_BITS, variant)?;
    let mut prng = Prng::new(0x5eed_6760 + num_variables as u64);
    let (table, point): (Vec<F>, Vec<F>) =
        (uniforms(&mut prng, 1 << num_variables), uniforms(&mut prng, num_variables));
    assert!(table.len() == 1 << point.len() && parameters.stages.len() == schedule.len());
    Ok(Case {
        tag: format!("{variant:?} evaluation of {num_variables} variables over {}/{}", F::NAME, H::NAME),
        parameters,
        variant,
        cpu: Cpu::detect(),
        statement: Statement::Evaluation { table, point },
        seed: prng.seed_bytes(),
        hash: PhantomData,
    })
}

fn padded_instance<F: RsField>(witness_len: usize) -> zo0k::Result<R1cs<F>> {
    let entry = |row, column| SparseEntry { row, column, value: F::ONE };
    let cols = 1 + witness_len;
    assert!(witness_len >= 2 && cols.is_power_of_two());
    R1cs::new(
        vec![F::ONE],
        witness_len,
        SparseMatrix::new(3, cols, vec![entry(0, 1), entry(1, 2), entry(2, 1), entry(2, 2)])?,
        SparseMatrix::new(3, cols, vec![entry(0, 2), entry(1, 0), entry(2, 0)])?,
        SparseMatrix::new(3, cols, vec![entry(0, 0), entry(1, 1)])?,
    )
}

fn fixed_linear<F: RsField>(variant: Variant) -> Result<Case<F, Blake3>, String> {
    let (instance, witness) = if variant.is_zero_knowledge() {
        (sparse_instance::<F>(false), vec![F::ONE, F::ONE])
    } else {
        let free: Vec<F> = uniforms(&mut Prng::new(0x5eed_6763), PLAIN_WITNESS_LEN - 2);
        (padded_instance::<F>(PLAIN_WITNESS_LEN), [vec![F::ONE, F::ONE], free].concat())
    };
    let instance = instance.map_err(|e| e.to_string())?;
    let num_variables = instance.num_variables_for(variant);
    ensure(num_variables >= 4, || format!("the sparse r1cs instance commits to {num_variables} variables"))?;
    let stages = [2, 1].map(|folding| StageParameters::new(folding, LINEAR_DOMAIN_SIZE, LINEAR_QUERIES));
    let parameters = Parameters {
        num_variables,
        stages: stages.to_vec(),
        security_bits: 24,
        pow_bits: FIXED_POW_BITS,
        base_case_pow_bits: FIXED_POW_BITS,
        johnson_slack: 0.0002,
    };
    assert!(parameters.stages.len() == 2 && pow_bits_max(&parameters) == FIXED_POW_BITS);
    Ok(Case {
        tag: format!("{variant:?} r1cs of {num_variables} variables over {}", F::NAME),
        parameters,
        variant,
        cpu: Cpu::detect(),
        statement: Statement::Linear { instance: Box::new(instance), witness },
        seed: [0x61; 32],
        hash: PhantomData,
    })
}

fn large<F: RsField, H: Hasher>(device: &Device) -> Result<(), String> {
    let case = fixed_evaluation::<F, H>(LARGE_NUM_VARIABLES, &LARGE_SCHEDULE, Variant::ZeroKnowledge)?;
    let offered = H::NAME == Blake3::NAME;
    let minimum = device.gpu.commit_bytes_min::<H, F>(case.cpu.isa(), parallel::threads());
    let floored = minimum.is_none_or(|bytes| bytes >= limits::COMMIT_BYTES_FLOOR);
    ensure(minimum.is_some() == offered && floored, || {
        format!("{}, {}: the device commit limit is {minimum:?}", device.label, case.tag)
    })?;
    let (_, work) = case.agrees(device)?;
    let commits = if offered { LARGE_COMMITS } else { 0 };
    ensure(work.commits == commits, || {
        format!("{}, {}: {} stages are above the limit {minimum:?}", device.label, case.tag, work.commits)
    })
}

pub fn commits_above_the_limit() -> Result<(), String> {
    const { assert!(LARGE_COMMITS >= 2 && (LARGE_COMMITS as usize) < LARGE_SCHEDULE.len()) };
    for device in variants()? {
        large::<Gf2_256, Blake3>(device)?;
        large::<Gf2_128, Blake3>(device)?;
        large::<Gf2_256, Keccak256>(device)?;
    }
    Ok(())
}

fn kept<F: RsField>(device: &Device) -> Result<(), String> {
    let case = fixed_evaluation::<F, Blake3>(KEPT_NUM_VARIABLES, &KEPT_SCHEDULE, Variant::ZeroKnowledge)?;
    let minimum = main_terms_min::<F>(&device.gpu);
    let reached =
        minimum.is_some_and(|terms| (limits::MAIN_TERMS_FLOOR..=1 << KEPT_NUM_VARIABLES).contains(&terms));
    ensure(reached, || format!("{}, {}: the kept rows limit is {minimum:?}", device.label, case.tag))?;
    let (_, work) = case.agrees(device)?;
    ensure(work.mains == 1 && work.commits >= 1, || {
        format!(
            "{}, {}: the device keeps the rows of {} witnesses in {} device commits, and the limit is {minimum:?}",
            device.label, case.tag, work.mains, work.commits
        )
    })
}

pub fn keeps_above_the_limit() -> Result<(), String> {
    const { assert!(KEPT_NUM_VARIABLES >= 16 && KEPT_SCHEDULE.len() == 4) };
    for device in variants()? {
        kept::<Gf2_256>(device)?;
        kept::<Gf2_128>(device)?;
    }
    Ok(())
}

fn seam_holds<F: Field>(gpu: &Gpu, real: Option<usize>, lowest: usize) -> Result<(), String> {
    let found = commit_bytes_min::<F>(gpu);
    let expected = real.map(|bytes| bytes.min(lowest));
    assert!(expected.is_none_or(|bytes| bytes <= lowest));
    ensure(found == expected, || {
        format!(
            "{}: the device commit limit is {found:?} once it is lowered to {lowest}, and it was {real:?}",
            F::NAME
        )
    })
}

pub fn seam_only_lowers() -> Result<(), String> {
    let Some(gpu) = Gpu::detect() else {
        return Ok(());
    };
    let real = [commit_bytes_min::<Gf2_128>(&gpu), commit_bytes_min::<Gf2_256>(&gpu)];
    let cpu = Cpu::detect();
    let keccak = gpu.commit_bytes_min::<Keccak256, Gf2_256>(cpu.isa(), parallel::threads());
    ensure(keccak.is_none(), || format!("the device commit limit of keccak256 is {keccak:?}"))?;
    let mut lowest = usize::MAX;
    for bytes in SEAM_BYTES.into_iter().chain([0, 1 << 20]) {
        gpu.lower_commit_bytes_min(bytes);
        lowest = lowest.min(bytes);
        seam_holds::<Gf2_128>(&gpu, real[0], lowest)?;
        seam_holds::<Gf2_256>(&gpu, real[1], lowest)?;
    }
    let keccak = gpu.commit_bytes_min::<Keccak256, Gf2_256>(cpu.isa(), parallel::threads());
    let other =
        Gpu::detect().map(|other| [commit_bytes_min::<Gf2_128>(&other), commit_bytes_min::<Gf2_256>(&other)]);
    ensure(keccak.is_none() && other == Some(real) && gpu.dispatches() == 0, || {
        format!("a lowered limit reaches keccak256 ({keccak:?}) or another gpu ({other:?}, not {real:?})")
    })
}

fn fails_at<F: RsField, H: Hasher>(
    case: &Case<F, H>,
    (label, tier): (&'static str, Option<Tier>),
    expected: &[u8],
    (after, work): (u64, &Work),
) -> Result<(), String> {
    let total = work.dispatches;
    let tag = format!("{label}, {}: a dispatch failure after {after} of {total}", case.tag);
    let device = forced(label, tier)?;
    let before = (device.gpu.dispatches(), device.gpu.marks());
    device.gpu.inject(Fault::Fail { from_dispatch: before.0 + after });
    let found = case.prove(Some(&device.gpu)).map_err(|e| format!("{tag}: the prover gives {e}"))?;
    ensure(found == expected, || format!("{tag}: the proof differs from the cpu's"))?;
    let dispatches = device.gpu.dispatches() - before.0;
    let retired = device.gpu.is_retired();
    ensure(dispatches == after.min(total) && retired == (after < total), || {
        format!("{tag}: {dispatches} dispatches, retired {retired}")
    })?;
    let marks = device.gpu.marks() - before.1;
    let wanted = if after >= work.first_encode { work.mains } else { 0 };
    ensure(marks == wanted && device.gpu.queued_commits() == 0, || {
        format!(
            "{tag}: the marks of {marks} witnesses are computed and {wanted} are expected: step one of the first commit takes {} dispatches",
            work.first_encode
        )
    })
}

fn sweep<F: RsField, H: Hasher>(
    case: &Case<F, H>,
    chosen: (&'static str, Option<Tier>),
    samples: Option<&mut Prng>,
) -> Result<(), String> {
    let (expected, work) = case.agrees(&forced(chosen.0, chosen.1)?)?;
    let total = work.dispatches;
    ensure(work.commits >= 1 && total >= 4, || {
        format!("{}, {}: {} device commits in {total} dispatches", chosen.0, case.tag, work.commits)
    })?;
    let picks: Vec<u64> = match samples {
        None => (0..=total).collect(),
        Some(prng) => {
            let inner = (0..SWEEP_SAMPLES).map(|_| prng.range(1, total as usize - 1) as u64);
            [0, work.first_commit, total - 1, total].into_iter().chain(inner).collect()
        }
    };
    assert!(picks.len() <= total as usize + 1 || picks.len() <= SWEEP_SAMPLES + 4);
    for after in picks {
        fails_at(case, chosen, &expected, (after, &work))?;
    }
    Ok(())
}

pub fn dispatch_failures_fall_back() -> Result<(), String> {
    let mut prng = Prng::new(0x5eed_6761);
    let zero_knowledge = Variant::ZeroKnowledge;
    for (index, chosen) in tiers()?.into_iter().enumerate() {
        let every = index == 0;
        let case = fixed_evaluation::<Gf2_256, Blake3>(SWEEP_NUM_VARIABLES, &SWEEP_SCHEDULE, zero_knowledge)?;
        let shared = &forced_devices()?[index];
        let work = case.work(&shared.gpu, shared.tier)?;
        ensure(work.commits == SWEEP_STAGES, || {
            format!("{}: {} of {SWEEP_STAGES} stages commit on the device", case.tag, work.commits)
        })?;
        sweep(&case, chosen, if every { None } else { Some(&mut prng) })?;
        let case = fixed_evaluation::<Gf2_128, Blake3>(SWEEP_NUM_VARIABLES, &SWEEP_SCHEDULE, zero_knowledge)?;
        sweep(&case, chosen, Some(&mut prng))?;
        let case =
            fixed_evaluation::<Gf2_128, Blake3>(SWEEP_NUM_VARIABLES, &SWEEP_SCHEDULE, Variant::Baseline)?;
        sweep(&case, chosen, Some(&mut prng))?;
        let case =
            fixed_evaluation::<Gf2_256, Blake3>(SINGLE_NUM_VARIABLES, &SINGLE_SCHEDULE, zero_knowledge)?;
        sweep(&case, chosen, Some(&mut prng))?;
        sweep(
            &fixed_linear::<Gf2_256>(Variant::ZeroKnowledge)?,
            chosen,
            if every { None } else { Some(&mut prng) },
        )?;
        sweep(&fixed_linear::<Gf2_128>(Variant::ZeroKnowledge)?, chosen, Some(&mut prng))?;
    }
    Ok(())
}

fn lies_at<F: RsField, H: Hasher>(
    case: &Case<F, H>,
    (label, tier): (&'static str, Option<Tier>),
    last_only: bool,
) -> Result<(), String> {
    let tag = format!("{label}, {}: a gather that lies, the last one only: {last_only}", case.tag);
    let (expected, work) = case.agrees(&forced(label, tier)?)?;
    let device = forced(label, tier)?;
    let before = device.gpu.dispatches();
    let from = if last_only { work.dispatches - 1 } else { 0 };
    device.gpu.inject(Fault::LieBlocks { from_dispatch: before + from });
    let found = case.prove(Some(&device.gpu)).map_err(|e| format!("{tag}: the prover gives {e}"))?;
    ensure(found == expected, || format!("{tag}: the proof differs from the cpu's"))?;
    let dispatches = device.gpu.dispatches() - before;
    let stopped = if last_only { dispatches == work.dispatches } else { dispatches < work.dispatches };
    ensure(stopped && dispatches > work.first_commit && device.gpu.is_retired(), || {
        format!("{tag}: {dispatches} of {} dispatches, retired {}", work.dispatches, device.gpu.is_retired())
    })
}

pub fn lying_gather_is_caught() -> Result<(), String> {
    let zero_knowledge = Variant::ZeroKnowledge;
    for chosen in tiers()? {
        for last_only in [false, true] {
            let case =
                fixed_evaluation::<Gf2_256, Blake3>(SWEEP_NUM_VARIABLES, &SWEEP_SCHEDULE, zero_knowledge)?;
            lies_at(&case, chosen, last_only)?;
            let case =
                fixed_evaluation::<Gf2_128, Blake3>(SWEEP_NUM_VARIABLES, &SWEEP_SCHEDULE, Variant::Baseline)?;
            lies_at(&case, chosen, last_only)?;
            lies_at(&fixed_linear::<Gf2_128>(Variant::ZeroKnowledge)?, chosen, last_only)?;
        }
        let case =
            fixed_evaluation::<Gf2_128, Blake3>(SINGLE_NUM_VARIABLES, &SINGLE_SCHEDULE, zero_knowledge)?;
        lies_at(&case, chosen, true)?;
    }
    Ok(())
}

fn powers_lie_at<F: RsField, H: Hasher>(
    case: &Case<F, H>,
    (label, tier): (&'static str, Option<Tier>),
    last_only: bool,
) -> Result<(), String> {
    let tag = format!("{label}, {}: power rows that lie, the last ones only: {last_only}", case.tag);
    let (expected, work) = case.agrees(&forced(label, tier)?)?;
    ensure(work.powers >= 1 && work.power_launches == (F::BYTES / 16) as u64, || {
        format!("{tag}: {} power rows on the device in {} launches", work.powers, work.power_launches)
    })?;
    let device = forced(label, tier)?;
    let before = device.gpu.dispatches();
    let from = if last_only { work.last_power } else { 0 };
    device.gpu.inject(Fault::LiePowers { from_dispatch: before + from });
    let found = case.prove(Some(&device.gpu)).map_err(|e| format!("{tag}: the prover gives {e}"))?;
    ensure(found == expected, || format!("{tag}: the proof differs from the cpu's"))?;
    let dispatches = device.gpu.dispatches() - before;
    let caught_after = work.power_launches + if last_only { work.last_power } else { work.first_power };
    ensure(dispatches == caught_after && device.gpu.is_retired(), || {
        format!(
            "{tag}: {dispatches} dispatches, and the lie is told after {caught_after}, retired {}",
            device.gpu.is_retired()
        )
    })
}

pub fn lying_powers_are_caught() -> Result<(), String> {
    let (zero_knowledge, baseline) = (Variant::ZeroKnowledge, Variant::Baseline);
    for chosen in tiers()? {
        for last_only in [false, true] {
            let case =
                fixed_evaluation::<Gf2_256, Blake3>(SWEEP_NUM_VARIABLES, &SWEEP_SCHEDULE, zero_knowledge)?;
            powers_lie_at(&case, chosen, last_only)?;
            let case = fixed_evaluation::<Gf2_128, Blake3>(SWEEP_NUM_VARIABLES, &SWEEP_SCHEDULE, baseline)?;
            powers_lie_at(&case, chosen, last_only)?;
            let case =
                fixed_evaluation::<Gf2_256, Keccak256>(SWEEP_NUM_VARIABLES, &SWEEP_SCHEDULE, zero_knowledge)?;
            powers_lie_at(&case, chosen, last_only)?;
            powers_lie_at(&fixed_linear::<Gf2_128>(zero_knowledge)?, chosen, last_only)?;
            powers_lie_at(&fixed_linear::<Gf2_256>(baseline)?, chosen, last_only)?;
        }
    }
    Ok(())
}

fn pass_lies_at<F: RsField, H: Hasher>(
    case: &Case<F, H>,
    (label, tier): (&'static str, Option<Tier>),
    fault: fn(u64) -> Fault,
) -> Result<(), String> {
    let tag = format!("{label}, {}: a device whose passes over the kept rows lie ({:?})", case.tag, fault(0));
    let (expected, work) = case.agrees(&forced(label, tier)?)?;
    ensure(work.mains == 1 && work.first_commit >= 2, || {
        format!("{tag}: the device keeps the rows of {} witnesses", work.mains)
    })?;
    let device = forced(label, tier)?;
    let before = device.gpu.dispatches();
    device.gpu.inject(fault(before));
    let found = case.prove(Some(&device.gpu)).map_err(|e| format!("{tag}: the prover gives {e}"))?;
    ensure(found == expected, || format!("{tag}: the proof differs from the cpu's"))?;
    let dispatches = device.gpu.dispatches() - before;
    let caught_after = work.first_commit + MAIN_LAUNCHES;
    ensure(dispatches == caught_after && device.gpu.is_retired() && device.gpu.commits() == 1, || {
        format!(
            "{tag}: {dispatches} dispatches, and the lie is told by {caught_after}, retired {}, {} device commits",
            device.gpu.is_retired(),
            device.gpu.commits()
        )
    })
}

fn wrong_upload_at<F: RsField, H: Hasher>(
    case: &Case<F, H>,
    (label, tier): (&'static str, Option<Tier>),
) -> Result<(), String> {
    let tag = format!("{label}, {}: an upload that the device corrupts", case.tag);
    let work = case.work(&forced(label, tier)?.gpu, Tier::Soft)?;
    let device = forced(label, tier)?;
    device.gpu.inject(Fault::CorruptUpload);
    let outcome = case.prove(Some(&device.gpu));
    let (commits, retired) = (device.gpu.commits(), device.gpu.is_retired());
    let wanted = if work.mains == 1 { WRONG_CODEWORD } else { REJECTED };
    let named = matches!(&outcome, Err(Error::Device(reason)) if reason.starts_with(wanted));
    ensure(named && retired && commits >= 1, || {
        format!(
            "{tag}: the prover gives {:?} after {commits} device commits, retired {retired}",
            outcome.map(|proof| proof.len())
        )
    })
}

pub fn lying_passes_are_caught() -> Result<(), String> {
    let (zero_knowledge, baseline) = (Variant::ZeroKnowledge, Variant::Baseline);
    let faults: [fn(u64) -> Fault; 3] = [
        |from_dispatch| Fault::LieDots { from_dispatch },
        |from_dispatch| Fault::LieFold { from_dispatch },
        |_| Fault::CorruptKept,
    ];
    for chosen in tiers()? {
        let four = fixed_evaluation::<Gf2_256, Blake3>(SWEEP_NUM_VARIABLES, &SWEEP_SCHEDULE, zero_knowledge)?;
        let plain = fixed_evaluation::<Gf2_128, Blake3>(SWEEP_NUM_VARIABLES, &SWEEP_SCHEDULE, baseline)?;
        let single =
            fixed_evaluation::<Gf2_128, Blake3>(SINGLE_NUM_VARIABLES, &SINGLE_SCHEDULE, zero_knowledge)?;
        for fault in faults {
            pass_lies_at(&four, chosen, fault)?;
            pass_lies_at(&plain, chosen, fault)?;
            pass_lies_at(&single, chosen, fault)?;
        }
        wrong_upload_at(&four, chosen)?;
        wrong_upload_at(&plain, chosen)?;
        wrong_upload_at(&single, chosen)?;
        wrong_upload_at(&fixed_linear::<Gf2_256>(zero_knowledge)?, chosen)?;
        wrong_upload_at(&fixed_linear::<Gf2_128>(baseline)?, chosen)?;
    }
    Ok(())
}

fn lone_lie_at<F: RsField, H: Hasher>(
    case: &Case<F, H>,
    (label, tier): (&'static str, Option<Tier>),
    dots_lie: bool,
) -> Result<(), String> {
    let lone =
        if dots_lie { "the dots lie and the fold fails" } else { "the fold lies and the dots are declined" };
    let tag =
        format!("{label}, {}: one pass of the device lies and the cpu does the other ({lone})", case.tag);
    let (expected, work) = case.agrees(&forced(label, tier)?)?;
    ensure(work.mains == 1 && work.first_commit >= 2, || {
        format!("{tag}: the device keeps the rows of {} witnesses", work.mains)
    })?;
    let device = forced(label, tier)?;
    let before = device.gpu.dispatches();
    if dots_lie {
        device.gpu.inject(Fault::LieDots { from_dispatch: before });
        device.gpu.inject(Fault::Fail { from_dispatch: before + work.first_commit + 1 });
    } else {
        device.gpu.inject(Fault::DeclineDots);
        device.gpu.inject(Fault::LieFold { from_dispatch: before });
    }
    let found = case.prove(Some(&device.gpu)).map_err(|e| format!("{tag}: the prover gives {e}"))?;
    ensure(found == expected, || format!("{tag}: the proof differs from the cpu's"))?;
    let dispatches = device.gpu.dispatches() - before;
    let caught_after = work.first_commit + 1;
    ensure(dispatches == caught_after && device.gpu.is_retired() && device.gpu.commits() == 1, || {
        format!(
            "{tag}: {dispatches} dispatches, and the lie is told by {caught_after}, retired {}, {} device commits",
            device.gpu.is_retired(),
            device.gpu.commits()
        )
    })
}

pub fn lone_lying_pass_is_caught() -> Result<(), String> {
    let (zero_knowledge, baseline) = (Variant::ZeroKnowledge, Variant::Baseline);
    for chosen in tiers()? {
        let four = fixed_evaluation::<Gf2_256, Blake3>(SWEEP_NUM_VARIABLES, &SWEEP_SCHEDULE, zero_knowledge)?;
        let plain = fixed_evaluation::<Gf2_128, Blake3>(SWEEP_NUM_VARIABLES, &SWEEP_SCHEDULE, baseline)?;
        let single =
            fixed_evaluation::<Gf2_128, Blake3>(SINGLE_NUM_VARIABLES, &SINGLE_SCHEDULE, zero_knowledge)?;
        for dots_lie in [true, false] {
            lone_lie_at(&four, chosen, dots_lie)?;
            lone_lie_at(&plain, chosen, dots_lie)?;
            lone_lie_at(&single, chosen, dots_lie)?;
        }
    }
    Ok(())
}

fn refused_copy_at<F: RsField, H: Hasher>(
    case: &Case<F, H>,
    (label, tier): (&'static str, Option<Tier>),
) -> Result<(), String> {
    let tag = format!("{label}, {}: no device memory for the copy of the rows", case.tag);
    let device = forced(label, tier)?;
    let (expected, work) = case.agrees(&device)?;
    ensure(work.mains == 1 && work.keep_request >= 2, || {
        format!("{tag}: the device keeps the rows of {} witnesses", work.mains)
    })?;
    let gpu = &device.gpu;
    let before = (gpu.commits(), gpu.dispatches(), gpu.memory_requests(), gpu.marks());
    gpu.inject(Fault::RefuseOnce { at_request: before.2 + work.keep_request });
    let outcome = case.prove(Some(gpu));
    gpu.inject(Fault::RefuseOnce { at_request: u64::MAX });
    let found = outcome.map_err(|e| format!("{tag}: the prover gives {e}"))?;
    let (commits, dispatches) = (gpu.commits() - before.0, gpu.dispatches() - before.1);
    let (requests, marks) = (gpu.memory_requests() - before.2, gpu.marks() - before.3);
    ensure(found == expected && !gpu.is_retired() && marks == 0, || {
        format!(
            "{tag}: the cpu's proof: {}, retired {}, the marks of {marks} witnesses are computed",
            found == expected,
            gpu.is_retired()
        )
    })?;
    let unkept = (work.commits, work.dispatches - MAIN_LAUNCHES, work.requests - 1);
    ensure((commits, dispatches, requests) == unkept, || {
        format!(
            "{tag}: {commits} device commits in {dispatches} dispatches and {requests} memory requests, and {unkept:?} are expected"
        )
    })?;
    case.commits(&device, &expected).map(|_| ())
}

pub fn refused_copy_falls_back() -> Result<(), String> {
    let (zero_knowledge, baseline) = (Variant::ZeroKnowledge, Variant::Baseline);
    for chosen in tiers()? {
        let case = fixed_evaluation::<Gf2_256, Blake3>(SWEEP_NUM_VARIABLES, &SWEEP_SCHEDULE, zero_knowledge)?;
        refused_copy_at(&case, chosen)?;
        let case = fixed_evaluation::<Gf2_128, Blake3>(SWEEP_NUM_VARIABLES, &SWEEP_SCHEDULE, baseline)?;
        refused_copy_at(&case, chosen)?;
        let case =
            fixed_evaluation::<Gf2_128, Blake3>(SINGLE_NUM_VARIABLES, &SINGLE_SCHEDULE, zero_knowledge)?;
        refused_copy_at(&case, chosen)?;
    }
    Ok(())
}

fn wrong_codeword_at<F: RsField, H: Hasher>(
    case: &Case<F, H>,
    (label, tier): (&'static str, Option<Tier>),
    expected: &[u8],
    (after, first): (u64, u64),
) -> Result<(), String> {
    let tag = format!("{label}, {}: a wrong codeword and no device memory after {after} requests", case.tag);
    let device = forced(label, tier)?;
    device.gpu.inject(Fault::Corrupt);
    let before = device.gpu.memory_requests();
    device.gpu.inject(Fault::Refuse { from_request: before + after });
    let outcome = case.prove(Some(&device.gpu));
    let (commits, retired) = (device.gpu.commits(), device.gpu.is_retired());
    if after < first {
        let untouched = matches!(&outcome, Ok(found) if found == expected) && commits == 0 && !retired;
        return ensure(untouched, || {
            format!(
                "{tag}: a device that committed to nothing gives {:?} after {commits} commits, retired {retired}",
                outcome.map(|proof| proof.len())
            )
        });
    }
    let named = matches!(&outcome, Err(Error::Device(reason)) if reason.starts_with(WRONG_CODEWORD));
    ensure(named && commits >= 1 && retired, || {
        format!(
            "{tag}: the prover gives {:?} after {commits} commits, retired {retired}",
            outcome.map(|proof| proof.len())
        )
    })
}

fn wrong_codeword<F: RsField, H: Hasher>(
    case: &Case<F, H>,
    chosen: (&'static str, Option<Tier>),
) -> Result<(), String> {
    let (expected, work) = case.agrees(&forced(chosen.0, chosen.1)?)?;
    let (first, total) = (work.first_requests, work.requests);
    ensure(first >= 5 && first + GATHER_REQUESTS <= total, || {
        format!("{}, {}: the first commit takes {first} of {total} memory requests", chosen.0, case.tag)
    })?;
    for after in [0, first - 1, first, first + 1, (first + total) / 2, total - 1] {
        wrong_codeword_at(case, chosen, &expected, (after, first))?;
    }
    Ok(())
}

pub fn wrong_codeword_is_an_error() -> Result<(), String> {
    let zero_knowledge = Variant::ZeroKnowledge;
    for chosen in tiers()? {
        let case = fixed_evaluation::<Gf2_256, Blake3>(SWEEP_NUM_VARIABLES, &SWEEP_SCHEDULE, zero_knowledge)?;
        wrong_codeword(&case, chosen)?;
        let case =
            fixed_evaluation::<Gf2_128, Blake3>(SINGLE_NUM_VARIABLES, &SINGLE_SCHEDULE, zero_knowledge)?;
        wrong_codeword(&case, chosen)?;
        let case =
            fixed_evaluation::<Gf2_128, Blake3>(SWEEP_NUM_VARIABLES, &SWEEP_SCHEDULE, Variant::Baseline)?;
        wrong_codeword(&case, chosen)?;
        wrong_codeword(&fixed_linear::<Gf2_256>(zero_knowledge)?, chosen)?;
    }
    Ok(())
}

fn corrupted<F: RsField, H: Hasher>(
    case: &Case<F, H>,
    (label, tier): (&'static str, Option<Tier>),
    fault: Fault,
) -> Result<bool, String> {
    let whole_row = fault == Fault::CorruptRow;
    assert!(whole_row || fault == Fault::Corrupt);
    let tag = format!("{label}, {}: a wrong codeword, in a whole row: {whole_row}", case.tag);
    let expected = case.prove(None).map_err(|e| format!("{tag}: the cpu gives {e}"))?;
    let device = forced(label, tier)?;
    device.gpu.inject(fault);
    let outcome = case.prove(Some(&device.gpu));
    let (commits, retired) = (device.gpu.commits(), device.gpu.is_retired());
    match outcome {
        Ok(found) => {
            let same = found == expected;
            ensure(!whole_row && commits >= 1 && !retired && !same, || {
                format!(
                    "{tag}: a proof leaves the prover after {commits} device commits, retired {retired}, the cpu's bytes: {same}"
                )
            })?;
            Ok(true)
        }
        Err(Error::Device(reason)) => {
            ensure(reason.starts_with(REJECTED) && commits >= 1 && retired, || {
                format!(
                    "{tag}: the prover gives {reason:?} after {commits} device commits, retired {retired}"
                )
            })?;
            Ok(false)
        }
        Err(error) => Err(format!("{tag}: the prover gives {error}")),
    }
}

fn corrupted_cases(chosen: (&'static str, Option<Tier>), fault: Fault) -> Result<Vec<bool>, String> {
    let (zero_knowledge, baseline) = (Variant::ZeroKnowledge, Variant::Baseline);
    let four = fixed_evaluation::<Gf2_256, Blake3>(SWEEP_NUM_VARIABLES, &SWEEP_SCHEDULE, zero_knowledge)?;
    let plain = fixed_evaluation::<Gf2_128, Blake3>(SWEEP_NUM_VARIABLES, &SWEEP_SCHEDULE, baseline)?;
    let single = fixed_evaluation::<Gf2_128, Blake3>(SINGLE_NUM_VARIABLES, &SINGLE_SCHEDULE, zero_knowledge)?;
    let large = fixed_evaluation::<Gf2_128, Blake3>(LARGE_NUM_VARIABLES, &LARGE_SCHEDULE, zero_knowledge)?;
    let released = vec![
        corrupted(&four, chosen, fault)?,
        corrupted(&plain, chosen, fault)?,
        corrupted(&single, chosen, fault)?,
        corrupted(&large, chosen, fault)?,
        corrupted(&fixed_linear::<Gf2_256>(zero_knowledge)?, chosen, fault)?,
        corrupted(&fixed_linear::<Gf2_128>(baseline)?, chosen, fault)?,
    ];
    assert!(released.len() == 6 && (fault == Fault::Corrupt || fault == Fault::CorruptRow));
    Ok(released)
}

fn corrupted_seeds(chosen: (&'static str, Option<Tier>)) -> Result<Vec<bool>, String> {
    let mut released = Vec::with_capacity(CORRUPT_SEEDS);
    for salt in 0..CORRUPT_SEEDS as u8 {
        let case = fixed_evaluation::<Gf2_128, Blake3>(
            SINGLE_NUM_VARIABLES,
            &SINGLE_SCHEDULE,
            Variant::ZeroKnowledge,
        )?;
        let case = Case { seed: [0xc0 + salt; 32], ..case };
        released.push(corrupted(&case, chosen, Fault::Corrupt)?);
    }
    assert!(released.len() == CORRUPT_SEEDS && CORRUPT_SEEDS <= 0x3f);
    Ok(released)
}

pub fn wrong_codeword_is_not_released() -> Result<(), String> {
    for chosen in tiers()? {
        let one = [corrupted_cases(chosen, Fault::Corrupt)?, corrupted_seeds(chosen)?].concat();
        let row = corrupted_cases(chosen, Fault::CorruptRow)?;
        let released = one.iter().filter(|&&is_released| is_released).count();
        let refused = one.len() - released;
        assert!(released <= one.len() && one.len() == row.len() + CORRUPT_SEEDS);
        ensure(released >= 1 && refused >= 1 && row.iter().all(|&is_released| !is_released), || {
            format!(
                "{}: with one wrong element the prover releases {one:?}, and with a wrong row {row:?}",
                chosen.0
            )
        })?;
    }
    Ok(())
}

fn refused_at<F: RsField, H: Hasher>(
    case: &Case<F, H>,
    device: &Device,
    expected: &[u8],
    (after, first): (u64, u64),
) -> Result<(), String> {
    let tag = format!("{}, {}: no device memory after {after} requests", device.label, case.tag);
    let gpu = &device.gpu;
    let before = (gpu.memory_requests(), gpu.commits());
    gpu.inject(Fault::Refuse { from_request: before.0 + after });
    let outcome = case.prove(Some(gpu));
    gpu.inject(Fault::Refuse { from_request: u64::MAX });
    let found = outcome.map_err(|e| format!("{tag}: the prover gives {e}"))?;
    let (commits, retired) = (gpu.commits() - before.1, gpu.is_retired());
    ensure(found == expected && !retired && (after >= first || commits == 0), || {
        format!("{tag}: the cpu's proof: {}, retired {retired}, {commits} device commits", found == expected)
    })?;
    let work = case.commits(device, expected)?;
    ensure(work.commits >= 1 && !gpu.is_retired(), || {
        format!("{tag}: the next proof commits on the device {} times", work.commits)
    })
}

fn refusals<F: RsField, H: Hasher>(
    case: &Case<F, H>,
    chosen: (&'static str, Option<Tier>),
    samples: Option<&mut Prng>,
) -> Result<(), String> {
    let device = forced(chosen.0, chosen.1)?;
    let (expected, work) = case.agrees(&device)?;
    let (first, total) = (work.first_requests, work.requests);
    ensure(work.commits >= 1 && first >= 5 && first + GATHER_REQUESTS <= total, || {
        format!("{}, {}: the first commit takes {first} of {total} memory requests", chosen.0, case.tag)
    })?;
    let picks: Vec<u64> = match samples {
        None => (0..=total).collect(),
        Some(prng) => {
            let inner = (0..SWEEP_SAMPLES).map(|_| prng.range(1, total as usize - 1) as u64);
            [0, first - 1, first, total - 1, total].into_iter().chain(inner).collect()
        }
    };
    assert!(picks.len() <= total as usize + 1 || picks.len() <= SWEEP_SAMPLES + 5);
    for after in picks {
        refused_at(case, &device, &expected, (after, first))?;
    }
    Ok(())
}

pub fn memory_refusals_fall_back() -> Result<(), String> {
    let mut prng = Prng::new(0x5eed_6762);
    let (zero_knowledge, baseline) = (Variant::ZeroKnowledge, Variant::Baseline);
    for chosen in tiers()? {
        let case = fixed_evaluation::<Gf2_256, Blake3>(SWEEP_NUM_VARIABLES, &SWEEP_SCHEDULE, zero_knowledge)?;
        refusals(&case, chosen, None)?;
        refusals(&fixed_linear::<Gf2_256>(zero_knowledge)?, chosen, None)?;
        let case = fixed_evaluation::<Gf2_128, Blake3>(SWEEP_NUM_VARIABLES, &SWEEP_SCHEDULE, baseline)?;
        refusals(&case, chosen, Some(&mut prng))?;
        let case =
            fixed_evaluation::<Gf2_128, Blake3>(SINGLE_NUM_VARIABLES, &SINGLE_SCHEDULE, zero_knowledge)?;
        refusals(&case, chosen, Some(&mut prng))?;
        refusals(&fixed_linear::<Gf2_128>(baseline)?, chosen, Some(&mut prng))?;
    }
    Ok(())
}

fn warm_allowance(round: u64) -> u64 {
    let allowed = match round {
        0 => 0,
        1..=2 => 1,
        3..=8 => 2,
        later => later - 6,
    };
    assert!(allowed <= round && (round < 9 || allowed >= 3));
    allowed
}

fn warm_ups_refused(
    case: &Case<Gf2_256, Blake3>,
    (label, tier): (&'static str, Option<Tier>),
) -> Result<u64, String> {
    let tag = format!("{label}, {}: no device memory during the warm-up", case.tag);
    let expected = case.prove(None).map_err(|e| format!("{tag}: the cpu gives {e}"))?;
    let gpu = equipped(label, tier)?;
    gpu.lower_commit_bytes_min(0);
    let mut rounds = 0;
    for round in 0..WARM_ROUNDS_MAX {
        if gpu.commit_tier::<Gf2_256>().is_some() {
            break;
        }
        let allowed = warm_allowance(round);
        gpu.inject(Fault::Refuse { from_request: gpu.memory_requests() + allowed });
        let found =
            case.prove(Some(&gpu)).map_err(|e| format!("{tag}: in round {round} the prover gives {e}"))?;
        let minimum = commit_bytes_min::<Gf2_256>(&gpu);
        let idle = gpu.commits() == 0 || gpu.commit_tier::<Gf2_256>().is_some();
        ensure(found == expected && !gpu.is_retired() && minimum == Some(0) && idle, || {
            format!(
                "{tag}: in round {round}, with {allowed} requests allowed: the cpu's proof: {}, retired {}, the limit {minimum:?}, {} device commits",
                found == expected,
                gpu.is_retired(),
                gpu.commits()
            )
        })?;
        rounds = round + 1;
    }
    gpu.inject(Fault::Refuse { from_request: u64::MAX });
    ensure(gpu.commit_tier::<Gf2_256>().is_some(), || {
        format!("{tag}: the warm-up does not end in {WARM_ROUNDS_MAX} rounds")
    })?;
    let device = proven(label, gpu, tier)?;
    case.commits(&device, &expected)?;
    assert!((1..=WARM_ROUNDS_MAX).contains(&rounds));
    Ok(rounds)
}

pub fn refused_warm_child() -> ExitCode {
    assert!(WARM_DONE.ends_with(' ') && WARM_CHILD.starts_with("--"));
    let rounds = guarded(|| warm_ups_refused(&lost_case()?, ("a fresh process", None)));
    match rounds {
        Ok(rounds) => {
            println!("{WARM_DONE}{rounds}");
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("gpu-refused-warm: {error}");
            ExitCode::FAILURE
        }
    }
}

pub fn refused_warm_up_tries_again() -> Result<(), String> {
    let chosen = tiers()?;
    if chosen.is_empty() {
        return Ok(());
    }
    let case = lost_case()?;
    for chosen in chosen {
        let rounds = warm_ups_refused(&case, chosen)?;
        ensure(rounds >= WARM_ROUNDS_MIN, || {
            format!("{}: the warm-up ends after {rounds} rounds of refusals", chosen.0)
        })?;
    }
    let output = run_self(&[WARM_CHILD])?;
    let printed = String::from_utf8_lossy(&output.stdout).trim().to_string();
    let complaint = String::from_utf8_lossy(&output.stderr).trim().replace('\n', " ");
    let rounds = printed.strip_prefix(WARM_DONE).and_then(|count| count.parse::<u64>().ok());
    ensure(output.status.success() && rounds.is_some_and(|rounds| rounds >= WARM_ROUNDS_MIN), || {
        format!(
            "a prover whose first warm-up of the process is refused ends with {} after printing {printed:?}: {complaint}",
            output.status
        )
    })
}

fn lost_case() -> Result<Case<Gf2_256, Blake3>, String> {
    fixed_evaluation::<Gf2_256, Blake3>(SWEEP_NUM_VARIABLES, &SWEEP_SCHEDULE, Variant::ZeroKnowledge)
}

fn lost_stage(after: u64) -> Result<(), String> {
    let label = "a prover that loses its device";
    let case = lost_case()?;
    let (lost, other) = (forced(label, None)?, forced(label, None)?);
    let (expected, work) = case.agrees(&forced(label, None)?)?;
    ensure(after < work.dispatches, || format!("{label}: no dispatch {after} of {}", work.dispatches))?;
    let before = (lost.gpu.dispatches(), other.gpu.dispatches());
    lost.gpu.inject(Fault::Lose { from_dispatch: before.0 + after });
    let found = case.prove(Some(&lost.gpu)).map_err(|e| format!("{label}: the prover gives {e}"))?;
    let dispatches = lost.gpu.dispatches() - before.0;
    ensure(found == expected && dispatches == after && lost.gpu.is_retired(), || {
        format!(
            "{label}: {dispatches} dispatches for a loss after {after}, retired {}, the cpu's proof: {}",
            lost.gpu.is_retired(),
            found == expected
        )
    })?;
    let found = case.prove(Some(&other.gpu)).map_err(|e| format!("{label}: the next prover gives {e}"))?;
    let (commits, dispatches) = (other.gpu.commits(), other.gpu.dispatches() - before.1);
    ensure(found == expected && commits == 0 && dispatches == 0, || {
        format!("{label}: a gpu next to the lost one commits {commits} times in {dispatches} dispatches")
    })
}

pub fn lost_child(after: u64) -> ExitCode {
    assert!(LOST_DONE.ends_with(' ') && LOST_CHILD.starts_with("--"));
    match guarded(|| lost_stage(after)) {
        Ok(()) => {
            println!("{LOST_DONE}{after}");
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("gpu-lost-prover: {error}");
            ExitCode::FAILURE
        }
    }
}

pub fn device_loss_is_survived() -> Result<(), String> {
    let label = "the tier the driver takes";
    if tiers()?.is_empty() {
        return Ok(());
    }
    let (_, work) = lost_case()?.agrees(&forced(label, None)?)?;
    let (first, total) = (work.first_commit, work.dispatches);
    ensure(first >= 2 && first + 1 < total, || {
        format!("the first commit takes {first} of {total} dispatches")
    })?;
    let power = work.first_power;
    ensure(work.powers >= 1 && power > first && power + work.power_launches < total, || {
        format!("the first power rows take the dispatches from {power} of {total}")
    })?;
    let queued = work.first_encode;
    ensure(queued >= 1 && queued < first, || {
        format!("step one of the first commit takes {queued} of its {first} dispatches")
    })?;
    let mut losses = vec![0, queued, first - 1, first, first + 1, power, power + work.power_launches - 1];
    losses.push(total - 1);
    losses.dedup();
    for after in losses {
        let output = run_self(&[LOST_CHILD, &after.to_string()])?;
        let printed = String::from_utf8_lossy(&output.stdout).trim().to_string();
        let complaint = String::from_utf8_lossy(&output.stderr).trim().replace('\n', " ");
        ensure(output.status.success() && printed == format!("{LOST_DONE}{after}"), || {
            format!(
                "a prover that loses its gpu after {after} dispatches ends with {} after printing {printed:?}: {complaint}",
                output.status
            )
        })?;
    }
    let device = forced(label, None)?;
    ensure(!device.gpu.is_retired(), || {
        "the loss of the gpu in another process retires the gpu of this one".into()
    })
}

struct Side {
    small: Case<Gf2_256, Blake3>,
    root: Commitment,
    pairs: Vec<(Gf2_128, Gf2_128)>,
    sums: Vec<Gf2_128>,
}

impl Side {
    fn new() -> Result<Self, String> {
        let small = lost_case()?;
        let (root, _) = small.commit(None).map_err(|e| format!("{}: the cpu gives {e}", small.tag))?;
        let mut prng = Prng::new(0x5ba2_ed00);
        let rows = random_rows::<Gf2_128>(&mut prng, SHARED_POWER_ROWS);
        let sums = cpu_sums(&Cpu::portable(), &rows, 1 << SHARED_POWER_LOG);
        let pairs: Vec<(Gf2_128, Gf2_128)> = rows.iter().map(|row| (row.scale, row.base)).collect();
        assert!(pairs.len() == SHARED_POWER_ROWS && sums.len() == 1 << SHARED_POWER_LOG);
        Ok(Self { small, root, pairs, sums })
    }

    fn powers(&self, gpu: &Gpu) -> Result<(), String> {
        let found =
            gpu.power_rows(&self.pairs, self.sums.len()).map_err(|e| format!("the power rows give {e}"))?;
        ensure(found == self.sums, || "the power rows of a shared device differ from the cpu's".into())
    }

    fn commits(&self, gpu: &Gpu) -> Result<Witness<Gf2_256>, String> {
        let (root, witness) =
            self.small.commit(Some(gpu)).map_err(|e| format!("the second protocol gives {e}"))?;
        ensure(root == self.root, || "the commitment of a shared device differs from the cpu's".into())?;
        Ok(witness)
    }
}

fn shared_committer(
    big: &Case<Gf2_128, Blake3>,
    gpu: &Gpu,
    root: Commitment,
    steps: &AtomicU64,
) -> Result<(), String> {
    assert!(!gpu.is_retired() && SHARED_COMMITS >= 1);
    for round in 0..SHARED_COMMITS {
        let (found, witness) =
            big.commit(Some(gpu)).map_err(|e| format!("commit {round} of a committer gives {e}"))?;
        ensure(found == root, || format!("commit {round} of a committer differs from the cpu's"))?;
        drop(witness);
        println!("{SHARED_STEP}{}", steps.fetch_add(1, Ordering::Relaxed) + 1);
    }
    Ok(())
}

fn shared_prover(
    case: &Case<Gf2_128, Blake3>,
    gpu: &Gpu,
    expected: &[u8],
    steps: &AtomicU64,
) -> Result<(), String> {
    assert!(!expected.is_empty() && !gpu.is_retired());
    for round in 0..SHARED_PROOFS {
        let found = case.prove(Some(gpu)).map_err(|e| format!("proof {round} of a prover gives {e}"))?;
        ensure(found == expected, || format!("proof {round} of a prover differs from the cpu's"))?;
        println!("{SHARED_STEP}{}", steps.fetch_add(1, Ordering::Relaxed) + 1);
    }
    Ok(())
}

fn shared_helper(side: &Side, gpu: &Gpu, index: u64, done: &AtomicBool) -> Result<u64, String> {
    let mut prng = Prng::new(0x5ba2_ed01 + index);
    let mut pause = || std::thread::sleep(Duration::from_micros(prng.below(SHARED_PAUSE_MICROS_MAX) as u64));
    let mut joins = 0;
    for round in 0..SHARED_ROUNDS_MAX {
        if done.load(Ordering::Relaxed) {
            break;
        }
        let tag = |piece: &str, error: String| format!("helper {index}, round {round}, {piece}: {error}");
        pause();
        let (first, second) = parallel::join(|| side.powers(gpu), || side.powers(gpu));
        first.and(second).map_err(|e| tag("two power rows", e))?;
        pause();
        let (committed, powers) = parallel::join(|| side.commits(gpu), || side.powers(gpu));
        let witness =
            committed.and_then(|witness| powers.map(|()| witness)).map_err(|e| tag("a commit", e))?;
        pause();
        let ((), powers) = parallel::join(|| drop(witness), || side.powers(gpu));
        powers.map_err(|e| tag("a drop", e))?;
        joins += 3;
    }
    assert!(joins <= 3 * SHARED_ROUNDS_MAX);
    Ok(joins)
}

type Threads<T> = Vec<std::thread::Result<Result<T, String>>>;

fn shared_threads(
    gpu: &Gpu,
    (big, root): (&Case<Gf2_128, Blake3>, Commitment),
    (case, expected): (&Case<Gf2_128, Blake3>, &[u8]),
    side: &Side,
) -> (Threads<()>, Threads<u64>) {
    let (done, steps) = (AtomicBool::new(false), AtomicU64::new(0));
    assert!(!gpu.is_retired() && !expected.is_empty());
    std::thread::scope(|scope| {
        let commit = || guarded(|| shared_committer(big, gpu, root, &steps));
        let prove = || guarded(|| shared_prover(case, gpu, expected, &steps));
        let help = |index| guarded(|| shared_helper(side, gpu, index, &done));
        let mut workers: Vec<_> = (0..SHARED_COMMITTERS).map(|_| scope.spawn(commit)).collect();
        workers.extend((0..SHARED_PROVERS).map(|_| scope.spawn(prove)));
        let helpers: Vec<_> = (0..SHARED_HELPERS).map(|index| scope.spawn(move || help(index))).collect();
        let worked: Threads<()> = workers.into_iter().map(|thread| thread.join()).collect();
        done.store(true, Ordering::Relaxed);
        (worked, helpers.into_iter().map(|thread| thread.join()).collect())
    })
}

fn shared_rounds() -> Result<(u64, u64, u64), String> {
    let label = "threads that share one device";
    let device = forced(label, None)?;
    let gpu = &device.gpu;
    let variant = Variant::ZeroKnowledge;
    let big = fixed_evaluation::<Gf2_128, Blake3>(SHARED_NUM_VARIABLES, &SHARED_SCHEDULE, variant)?;
    let (root, _) = big.commit(None).map_err(|e| format!("{label}: the cpu gives {e}"))?;
    let case = fixed_evaluation::<Gf2_128, Blake3>(KEPT_NUM_VARIABLES, &KEPT_SCHEDULE, variant)?;
    let (expected, work) = case.agrees(&device)?;
    ensure(work.mains == 1 && work.commits >= 2 && work.powers >= 1, || {
        format!("{label}: one prover keeps {} copies in {} device commits", work.mains, work.commits)
    })?;
    let side = Side::new()?;
    drop(side.commits(gpu)?);
    side.powers(gpu)?;
    let before = (gpu.commits(), gpu.crossings());
    let (worked, helped) = shared_threads(gpu, (&big, root), (&case, &expected), &side);
    let mut joins = 0;
    for outcome in worked {
        outcome.map_err(|_| format!("{label}: a thread that commits or proves is lost"))??;
    }
    for outcome in helped {
        joins += outcome.map_err(|_| format!("{label}: a helper thread is lost"))??;
    }
    let (commits, crossings) = (gpu.commits() - before.0, gpu.crossings() - before.1);
    let wanted =
        SHARED_COMMITTERS * SHARED_COMMITS + SHARED_PROVERS * SHARED_PROOFS * work.commits + joins / 3;
    ensure(commits == wanted && !gpu.is_retired(), || {
        format!(
            "{label}: {SHARED_STEPS} commits and proofs and {joins} joins give {commits} device commits, {wanted} are expected, retired {}",
            gpu.is_retired()
        )
    })?;
    ensure(crossings >= SHARED_CROSSINGS_MIN && gpu.queued_commits() == 0, || {
        format!(
            "{label}: other threads take {crossings} sessions while a commit is between its steps, at least {SHARED_CROSSINGS_MIN} are expected, and {} commits are left between their steps",
            gpu.queued_commits()
        )
    })?;
    Ok((SHARED_STEPS, joins, crossings))
}

pub fn shared_child() -> ExitCode {
    assert!(SHARED_DONE.ends_with(' ') && SHARED_CHILD.starts_with("--"));
    match guarded(shared_rounds) {
        Ok((proofs, joins, crossings)) => {
            println!(
                "{SHARED_DONE}{proofs} commits and proofs, {joins} joins and {crossings} sessions between the steps of a commit"
            );
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("gpu-shared: {error}");
            ExitCode::FAILURE
        }
    }
}

pub fn threads_share_the_device() -> Result<(), String> {
    const { assert!(SHARED_COMMITTERS >= 1 && SHARED_HELPERS >= 3 && SHARED_SECONDS_MAX >= 60) };
    if tiers()?.is_empty() {
        return Ok(());
    }
    let (output, in_time) = run_self_within(&[SHARED_CHILD], SHARED_SECONDS_MAX)?;
    let printed = String::from_utf8_lossy(&output.stdout);
    let complaint = String::from_utf8_lossy(&output.stderr).trim().replace('\n', " ");
    let steps = printed.lines().filter(|line| line.starts_with(SHARED_STEP)).count() as u64;
    ensure(in_time, || {
        format!(
            "threads that share one device make no progress: {steps} of {SHARED_STEPS} commits and proofs after {SHARED_SECONDS_MAX} s, and the child is stopped: {complaint}"
        )
    })?;
    let done = printed.lines().last().is_some_and(|line| line.starts_with(SHARED_DONE));
    ensure(output.status.success() && done && steps == SHARED_STEPS, || {
        format!(
            "threads that share one device end with {} after {steps} of {SHARED_STEPS} commits and proofs: {complaint}",
            output.status
        )
    })
}

fn random_case<F: RsField>(
    cpu: &Cpu,
    prng: &mut Prng,
    variant: Variant,
    linear: bool,
) -> Result<Case<F, Blake3>, String> {
    let (parameters, statement) = if linear {
        let sampled = sample_r1cs::<F>(prng)?;
        let num_variables = sampled.instance.num_variables_for(variant);
        let parameters = generate_r1cs_parameters::<F>(prng, num_variables, variant)?;
        (parameters, Statement::Linear { instance: Box::new(sampled.instance), witness: sampled.witness })
    } else {
        let parameters = generate_for(prng, F::SIZE, variant)?;
        let input = random_input::<F>(prng, parameters.num_variables);
        (parameters, Statement::Evaluation { table: input.table, point: input.point })
    };
    let kind = if linear { "r1cs" } else { "evaluation" };
    assert!(parameters.num_variables >= 1 && !parameters.stages.is_empty());
    Ok(Case {
        tag: format!("{variant:?} {kind} over {} with {parameters:?}", F::NAME),
        parameters,
        variant,
        cpu: *cpu,
        statement,
        seed: prng.seed_bytes(),
        hash: PhantomData,
    })
}

fn random_proof<F: RsField>(
    cpu: &Cpu,
    prng: &mut Prng,
    variant: Variant,
    linear: bool,
) -> Result<(), String> {
    let case = random_case::<F>(cpu, prng, variant, linear)?;
    let pick = prng.next_u64();
    let devices = forced_devices()?;
    if devices.is_empty() {
        return Ok(());
    }
    let device = &devices[(pick % devices.len() as u64) as usize];
    assert!(commit_bytes_min::<F>(&device.gpu) == Some(0) || device.gpu.is_retired());
    case.agrees(device).map(|_| ())
}

pub fn scenario(ctx: &mut Ctx) -> Result<(), Failure> {
    let cpu = ctx.cpu;
    let variant = if ctx.prng.chance(50) { Variant::ZeroKnowledge } else { Variant::Baseline };
    let (linear, narrow) = (ctx.prng.chance(50), ctx.prng.chance(50));
    match (linear, narrow) {
        (false, false) => ctx.check("gpu_prover_evaluation_gf2_256", |prng| {
            random_proof::<Gf2_256>(&cpu, prng, variant, false)
        }),
        (false, true) => ctx.check("gpu_prover_evaluation_gf2_128", |prng| {
            random_proof::<Gf2_128>(&cpu, prng, variant, false)
        }),
        (true, false) => {
            ctx.check("gpu_prover_r1cs_gf2_256", |prng| random_proof::<Gf2_256>(&cpu, prng, variant, true))
        }
        (true, true) => {
            ctx.check("gpu_prover_r1cs_gf2_128", |prng| random_proof::<Gf2_128>(&cpu, prng, variant, true))
        }
    }
}
