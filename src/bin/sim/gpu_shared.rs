use crate::fields::uniforms;
use crate::fixed_protocol::parameters;
use crate::gpu::{cpu_merkle_blocks, device, merkle_bytes_min, pow_bits_min, reference};
use crate::prng::Prng;
use crate::protocol::{Instance, prove};
use crate::report::{ensure, guarded, run_self_within};
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;
use zo0k::gpu::{STAGING_BYTES_MIN, merkle_chunk_blocks, pow_dispatch_nonces};
use zo0k::hash::Digest;
use zo0k::parallel;
use zo0k::parameters::Variant;
use zo0k::{Blake3, Cpu, Field, Gf2_128, Gf2_256, Gpu, Hasher, Keccak256, Protocol, RsField};

pub const CHILD: &str = "--gpu-merkle-shared";
const STEP: &str = "gpu-merkle-shared: step ";
const DONE: &str = "gpu-merkle-shared: done after ";
const SECONDS_MAX: u64 = 120;
const HASHERS: usize = 3;
const HASHES: u64 = 72;
const PROVERS: u64 = 2;
const PROOFS: u64 = 16;
const HELPERS: usize = 8;
const HELPER_ROUNDS_MAX: usize = 1 << 16;
const PAUSE_MICROS_MAX: usize = 200;
const STEPS: u64 = HASHERS as u64 * HASHES + PROVERS * PROOFS;
const LEAF_SHAPES: [(usize, usize, usize, usize); 4] =
    [(16, 2, 0, 4500), (40, 3, 5, 1643), (3, 0, 1, 70_000), (64, 1, 0, 2600)];
const LEAF_CHUNKS: [u64; 4] = [3, 5, 2, 3];
const SEARCH_BITS: u32 = 20;
const SEARCH_NONCES: u64 = 1 << 21;
const SEARCH_DISPATCHES: u64 = 2;
const PROOF_NUM_VARIABLES: usize = 14;
const PROOF_FOLDING: usize = 3;
const PROOF_SEED: [u8; 32] = [29; 32];
const PROOF_CHUNKS_MIN: u64 = 2;

struct Leaves {
    rows: Vec<Vec<Gf2_256>>,
    start: usize,
    skip_levels: usize,
    roots: [Vec<Digest>; 2],
    chunks: u64,
}

impl Leaves {
    fn new(prng: &mut Prng, (num_rows, skip_levels, start, blocks): (usize, usize, usize, usize)) -> Self {
        let len = start + (blocks << skip_levels) + 1;
        let rows: Vec<Vec<Gf2_256>> = (0..num_rows).map(|_| uniforms(prng, len)).collect();
        let cpu = Cpu::detect();
        let roots = [
            cpu_merkle_blocks::<Blake3, Gf2_256>(&cpu, &rows, start, skip_levels, blocks),
            cpu_merkle_blocks::<Keccak256, Gf2_256>(&cpu, &rows, start, skip_levels, blocks),
        ];
        let chunk_blocks = merkle_chunk_blocks(blocks, num_rows, Gf2_256::BYTES, skip_levels);
        let chunk_bytes = (chunk_blocks * num_rows * Gf2_256::BYTES) << skip_levels;
        let chunks = blocks.div_ceil(chunk_blocks) as u64;
        assert!(roots[0].len() == blocks && roots[1].len() == blocks && roots[0] != roots[1]);
        assert!(chunks >= 2 && chunk_bytes > STAGING_BYTES_MIN / 2);
        Self { rows, start, skip_levels, roots, chunks }
    }

    fn agrees<H: Hasher>(&self, gpu: &Gpu, roots: &[Digest]) -> Result<(), String> {
        let tag = format!("{} roots of {} rows", H::NAME, self.rows.len());
        let mut found = vec![[0u8; 32]; roots.len()];
        gpu.hash_merkle_blocks::<H, Gf2_256>(&self.rows, self.start, self.skip_levels, &mut found)
            .map_err(|e| format!("the {tag} give {e}"))?;
        let differs = found.iter().zip(roots).position(|(found, wanted)| found != wanted);
        ensure(differs.is_none(), || {
            format!("block {differs:?} of the {} {tag} differs from the cpu's", roots.len())
        })
    }

    fn blake3(&self, gpu: &Gpu) -> Result<(), String> {
        self.agrees::<Blake3>(gpu, &self.roots[0])
    }

    fn keccak(&self, gpu: &Gpu) -> Result<(), String> {
        self.agrees::<Keccak256>(gpu, &self.roots[1])
    }
}

struct Search {
    seed: Digest,
    start: u64,
    nonces: [Option<u64>; 2],
}

impl Search {
    fn new(prng: &mut Prng) -> Self {
        const { assert!(SEARCH_DISPATCHES == 2 && SEARCH_NONCES >= 1 << 16) };
        assert!(pow_dispatch_nonces(SEARCH_BITS) >= SEARCH_NONCES);
        let seed = prng.seed_bytes();
        let start = prng.next_u64() >> 1;
        let nonces = [
            reference::<Blake3>(&seed, SEARCH_BITS, start, SEARCH_NONCES),
            reference::<Keccak256>(&seed, SEARCH_BITS, start, SEARCH_NONCES),
        ];
        assert!(nonces.iter().flatten().all(|&nonce| nonce >= start && nonce - start < SEARCH_NONCES));
        Self { seed, start, nonces }
    }

    fn agrees(&self, gpu: &Gpu) -> Result<(), String> {
        let found = [
            gpu.find_pow_nonce::<Blake3>(&self.seed, SEARCH_BITS, self.start, SEARCH_NONCES),
            gpu.find_pow_nonce::<Keccak256>(&self.seed, SEARCH_BITS, self.start, SEARCH_NONCES),
        ];
        let names = [Blake3::NAME, Keccak256::NAME];
        for ((found, wanted), name) in found.into_iter().zip(self.nonces).zip(names) {
            let found = found.map_err(|e| format!("the {name} search gives {e}"))?;
            ensure(found == wanted, || format!("the {name} search finds {found:?}, the cpu {wanted:?}"))?;
        }
        Ok(())
    }
}

struct Proving<F: RsField, H: Hasher> {
    on_gpu: Protocol<F, H>,
    table: Vec<F>,
    point: Vec<F>,
    expected: Instance<F>,
    dispatches: u64,
}

impl<F: RsField, H: Hasher> Proving<F, H> {
    fn shaped(gpu: &Gpu, seed: u64, bytes_min: usize, pow_bits: u32) -> Result<Self, String> {
        let tag = format!("{}/{}", F::NAME, H::NAME);
        assert!(bytes_min >= 8 * F::BYTES && pow_bits <= 64);
        let mut prng = Prng::new(seed);
        let domain_size = (bytes_min / (8 * F::BYTES)).next_power_of_two() + 37;
        let variant = Variant::ZeroKnowledge;
        let mut shape = parameters::<F>(PROOF_NUM_VARIABLES, &[(PROOF_FOLDING, domain_size)], 0, variant)?;
        shape.stages[0].sumcheck_pow_bits = pow_bits;
        let table: Vec<F> = uniforms(&mut prng, 1 << PROOF_NUM_VARIABLES);
        let point: Vec<F> = uniforms(&mut prng, PROOF_NUM_VARIABLES);
        let new =
            || Protocol::<F, H>::with_variant(shape.clone(), variant).map_err(|e| format!("{tag}: {e}"));
        let (on_cpu, on_gpu) = (new()?, new()?.with_gpu(gpu.clone()));
        let expected = prove(&on_cpu, table.clone(), &point, PROOF_SEED)
            .map_err(|e| format!("{tag}: the cpu gives {e}"))?;
        let mut proving = Self { on_gpu, table, point, expected, dispatches: 0 };
        proving.agrees()?;
        let before = gpu.dispatches();
        proving.agrees()?;
        proving.dispatches = gpu.dispatches() - before;
        Ok(proving)
    }

    fn new(gpu: &Gpu, seed: u64) -> Result<Self, String> {
        let tag = format!("{}/{}", F::NAME, H::NAME);
        let (Some(bytes_min), Some(bits_min)) = (merkle_bytes_min::<H>(gpu), pow_bits_min::<H>(gpu)) else {
            return Err(format!("{tag}: the gpu has no limits for this hash"));
        };
        let on_cpu = Self::shaped(gpu, seed, bytes_min, bits_min - 1)?.dispatches;
        let proving = Self::shaped(gpu, seed, bytes_min, bits_min)?;
        ensure(on_cpu >= PROOF_CHUNKS_MIN && proving.dispatches > on_cpu, || {
            format!(
                "{tag}: one proof takes {} gpu dispatches, and {on_cpu} with its proof of work on the cpu",
                proving.dispatches
            )
        })?;
        Ok(proving)
    }

    fn agrees(&self) -> Result<(), String> {
        let tag = format!("{}/{}", F::NAME, H::NAME);
        let found = prove(&self.on_gpu, self.table.clone(), &self.point, PROOF_SEED)
            .map_err(|e| format!("{tag}: the gpu gives {e}"))?;
        ensure(found.commitment == self.expected.commitment && found.proof == self.expected.proof, || {
            format!("{tag}: a proof of a shared gpu differs from the cpu's")
        })
    }
}

struct Work {
    leaves: Vec<Leaves>,
    search: Search,
    wide: Proving<Gf2_256, Blake3>,
    narrow: Proving<Gf2_128, Keccak256>,
}

fn hasher(leaves: &Leaves, gpu: &Gpu, steps: &AtomicU64) -> Result<u64, String> {
    assert!(!gpu.is_retired() && leaves.chunks >= 2);
    for round in 0..HASHES {
        let outcome = if round % 2 == 0 { leaves.blake3(gpu) } else { leaves.keccak(gpu) };
        outcome.map_err(|e| format!("call {round} of a thread that hashes: {e}"))?;
        println!("{STEP}{}", steps.fetch_add(1, Ordering::Relaxed) + 1);
    }
    Ok(HASHES * leaves.chunks)
}

fn prover<F: RsField, H: Hasher>(proving: &Proving<F, H>, steps: &AtomicU64) -> Result<u64, String> {
    assert!(proving.dispatches > PROOF_CHUNKS_MIN && !proving.table.is_empty());
    for round in 0..PROOFS {
        proving.agrees().map_err(|e| format!("proof {round} of a prover: {e}"))?;
        println!("{STEP}{}", steps.fetch_add(1, Ordering::Relaxed) + 1);
    }
    Ok(PROOFS * proving.dispatches)
}

fn helper(work: &Work, gpu: &Gpu, index: usize, done: &AtomicBool) -> Result<u64, String> {
    let mut prng = Prng::new(0x5eed_6750 + index as u64);
    let mut pause = || std::thread::sleep(Duration::from_micros(prng.below(PAUSE_MICROS_MAX) as u64));
    let (search, shapes) = (&work.search, work.leaves.len());
    let mut dispatches = 0;
    for round in 0..HELPER_ROUNDS_MAX {
        if done.load(Ordering::Relaxed) {
            break;
        }
        let (first, second) =
            (&work.leaves[(index + round) % shapes], &work.leaves[(index + round + 1) % shapes]);
        let tag = |piece: &str, error: String| format!("helper {index}, round {round}, {piece}: {error}");
        pause();
        let (hashed, searched) = parallel::join(|| first.blake3(gpu), || search.agrees(gpu));
        hashed.and(searched).map_err(|e| tag("roots beside a search", e))?;
        pause();
        let (searched, hashed) = parallel::join(|| search.agrees(gpu), || second.keccak(gpu));
        searched.and(hashed).map_err(|e| tag("a search beside roots", e))?;
        pause();
        let (one, other) = parallel::join(|| first.keccak(gpu), || second.blake3(gpu));
        one.and(other).map_err(|e| tag("two sets of roots", e))?;
        dispatches += 2 * (first.chunks + second.chunks + SEARCH_DISPATCHES);
    }
    assert!(dispatches % 2 == 0);
    Ok(dispatches)
}

type Threads = Vec<std::thread::Result<Result<u64, String>>>;

fn threads(work: &Work, gpu: &Gpu) -> (Threads, Threads) {
    let (done, steps) = (AtomicBool::new(false), AtomicU64::new(0));
    assert!(!gpu.is_retired() && work.leaves.len() >= HASHERS);
    std::thread::scope(|scope| {
        let (done, steps) = (&done, &steps);
        let hash = |leaves| scope.spawn(move || guarded(|| hasher(leaves, gpu, steps)));
        let mut workers: Vec<_> = work.leaves.iter().take(HASHERS).map(hash).collect();
        workers.push(scope.spawn(move || guarded(|| prover(&work.wide, steps))));
        workers.push(scope.spawn(move || guarded(|| prover(&work.narrow, steps))));
        let help = |index| scope.spawn(move || guarded(|| helper(work, gpu, index, done)));
        let helpers: Vec<_> = (0..HELPERS).map(help).collect();
        let worked: Threads = workers.into_iter().map(|thread| thread.join()).collect();
        done.store(true, Ordering::Relaxed);
        (worked, helpers.into_iter().map(|thread| thread.join()).collect())
    })
}

fn buffers_are_kept(work: &Work, gpu: &Gpu, label: &str) -> Result<(), String> {
    assert!(!work.leaves.is_empty() && !label.is_empty());
    for leaves in &work.leaves {
        leaves.blake3(gpu)?;
    }
    let before = gpu.merkle_buffers();
    for leaves in &work.leaves {
        leaves.keccak(gpu)?;
        leaves.blake3(gpu)?;
    }
    let made = gpu.merkle_buffers() - before;
    ensure(before > 0 && made == 0, || {
        format!("{label}: after {before} buffers a second pass over the same shapes makes {made} more")
    })
}

fn rounds() -> Result<(u64, u64), String> {
    let label = "threads that share one gpu";
    let Some(gpu) = device().filter(|gpu| gpu.supports_merkle()) else {
        return Err(format!("{label}: this machine has no gpu that hashes merkle blocks"));
    };
    let mut prng = Prng::new(0x5eed_6740);
    let leaves: Vec<Leaves> = LEAF_SHAPES.into_iter().map(|shape| Leaves::new(&mut prng, shape)).collect();
    let chunks: Vec<u64> = leaves.iter().map(|leaves| leaves.chunks).collect();
    ensure(chunks == LEAF_CHUNKS, || {
        format!("{label}: the shapes take {chunks:?} chunks, not {LEAF_CHUNKS:?}")
    })?;
    let search = Search::new(&mut prng);
    search.agrees(gpu)?;
    let (wide, narrow) = (Proving::new(gpu, 0x5eed_6741)?, Proving::new(gpu, 0x5eed_6742)?);
    let work = Work { leaves, search, wide, narrow };
    buffers_are_kept(&work, gpu, label)?;
    let before = gpu.dispatches();
    let (worked, helped) = threads(&work, gpu);
    let (mut wanted, mut joined) = (0, 0);
    for outcome in worked {
        wanted += outcome.map_err(|_| format!("{label}: a thread that hashes or proves is lost"))??;
    }
    for outcome in helped {
        joined += outcome.map_err(|_| format!("{label}: a helper thread is lost"))??;
    }
    let dispatches = gpu.dispatches() - before;
    ensure(dispatches == wanted + joined && !gpu.is_retired(), || {
        format!(
            "{label}: {dispatches} gpu dispatches, {wanted} are expected of the {STEPS} calls and proofs and {joined} of the joins, retired {}",
            gpu.is_retired()
        )
    })?;
    buffers_are_kept(&work, gpu, label)?;
    Ok((dispatches, joined))
}

pub fn child() -> ExitCode {
    assert!(DONE.ends_with(' ') && CHILD.starts_with("--"));
    match guarded(rounds) {
        Ok((dispatches, joined)) => {
            println!(
                "{DONE}{STEPS} calls and proofs and {dispatches} gpu dispatches, {joined} of them in joins"
            );
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("gpu-merkle-shared: {error}");
            ExitCode::FAILURE
        }
    }
}

pub fn threads_share_the_device() -> Result<(), String> {
    const { assert!(HASHERS >= 2 && HELPERS >= 2 && PROVERS == 2 && SECONDS_MAX >= 60) };
    if !device().is_some_and(|gpu| gpu.supports_merkle()) {
        return Ok(());
    }
    let (output, in_time) = run_self_within(&[CHILD], SECONDS_MAX)?;
    let printed = String::from_utf8_lossy(&output.stdout);
    let complaint = String::from_utf8_lossy(&output.stderr).trim().replace('\n', " ");
    let steps = printed.lines().filter(|line| line.starts_with(STEP)).count() as u64;
    ensure(in_time, || {
        format!(
            "threads that share one gpu make no progress: {steps} of {STEPS} calls and proofs after {SECONDS_MAX} s, and the child is stopped: {complaint}"
        )
    })?;
    let done = printed.lines().last().is_some_and(|line| line.starts_with(DONE));
    ensure(output.status.success() && done && steps == STEPS, || {
        format!(
            "threads that share one gpu end with {} after {steps} of {STEPS} calls and proofs: {complaint}",
            output.status
        )
    })
}
