use crate::fields::uniforms;
use crate::fixed_protocol::parameters;
use crate::prng::Prng;
use crate::protocol::{prove, verify};
use crate::r1cs_protocol::{CustomHasher, sparse_instance};
use crate::report::{Ctx, Failure, ensure};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use zo0k::arch::{Isa, kernels};
use zo0k::gpu::limits::{self, Class};
use zo0k::gpu::{
    MERKLE_ROWS_MAX, MERKLE_SKIP_MAX, POW_DISPATCH_NONCES_MAX, POW_DISPATCH_NONCES_MIN,
    POW_THREAD_NONCES_FROM, SELF_TEST_BITS, SELF_TEST_SCAN_MAX, SELF_TEST_SEED, SELF_TEST_WINDOWS,
    STAGING_BYTES_MIN, merkle_chunk_blocks, pow_dispatch_nonces, self_test_answer,
};
use zo0k::hash::Digest;
use zo0k::parallel::{self, THREADS_MAX};
use zo0k::parameters::{Parameters, StageParameters, Variant};
use zo0k::r1cs;
use zo0k::transcript::{NONCE_BYTES, ProverTranscript};
use zo0k::{Blake3, Cpu, Error, Field, Gf2_128, Gf2_256, Gpu, Hasher, Keccak256, Protocol, Rng, RsField};

const LOW_WORD_NONCES: u64 = 1 << 32;
const REFERENCE_CHUNK_NONCES: u64 = 1 << 14;
const RAGGED_NONCES: u64 = (1 << 20) + 3;
const GROUP_NONCES: u64 = 4096;
const GRID: [(u32, u64, usize); 9] = [
    (1, 70_001, 2),
    (2, 70_001, 2),
    (5, 70_001, 2),
    (9, 70_001, 2),
    (13, 70_001, 2),
    (17, (1 << 21) + 3, 2),
    (18, (1 << 21) + 3, 2),
    (21, (1 << 23) + 5, 1),
    (22, (1 << 24) + 1, 1),
];

const BLAKE3_DEEP_SEED_START: u8 = 0;
const BLAKE3_DEEP_NONCES: [(u64, u32); 9] = [
    (11_317_511_570, 32),
    (2_013_919_052, 33),
    (19_103_460_436, 34),
    (76_193_538_900, 35),
    (39_068_498_945, 36),
    (27_268_157_309, 37),
    (256_578_012_562, 38),
    (157_920_963_411, 42),
    (365_160_218_914, 45),
];
const KECCAK256_DEEP_SEED_START: u8 = 32;
const KECCAK256_DEEP_NONCES: [(u64, u32); 4] =
    [(2_449_924_364, 32), (10_442_014_789, 33), (25_657_441_963, 34), (96_534_870_338, 37)];
const DEEP_RANGE_BEFORE: u64 = 5;
const DEEP_RANGE_NONCES: u64 = 8;
const POW_PROBE_BITS: u32 = 20;
const MERKLE_PROBE_BYTES: usize = 8 << 20;
const LIMIT_THREADS: [usize; 7] = [1, 4, 8, 13, 32, 64, THREADS_MAX];
const CHUNKS_MIN: usize = 4;
const CHUNK_SHAPES: [(usize, usize, usize); 2] = [(40, 3, 0), (16, 5, 3)];
const CHUNK_ANSWERS: [(usize, usize); 2] = [(1643, 410), (1027, 256)];
const SELF_TEST_ANSWERS: [[u64; 2]; limits::HASHES] = [[76, 4_294_967_330], [486, 4_294_967_975]];
const SELF_TEST_LOW_WORD_START: u64 = LOW_WORD_NONCES - (1 << 19);
const SELF_TEST_LOW_WORD_ANSWERS: [u64; limits::HASHES] = [4_294_443_125, 4_294_443_025];
const LIMITS_RECORDED: [(Class, limits::Limits); 2] = [
    (
        Class::Unified,
        limits::Limits {
            pow_bits_min: [Some(22); 2],
            merkle_bytes_min: [Some(8 << 20); 2],
            commit_bytes_min: [None; 2],
            power_terms_min: None,
            main_terms_min: None,
        },
    ),
    (
        Class::Discrete,
        limits::Limits {
            pow_bits_min: [Some(16); 2],
            merkle_bytes_min: [None; 2],
            commit_bytes_min: [Some(4 << 20), None],
            power_terms_min: Some(1 << 23),
            main_terms_min: Some(1 << 20),
        },
    ),
];
const BACKEND_CLASSES: [(&str, Class); 2] = [("metal", Class::Unified), ("opencl", Class::Discrete)];

static DEVICE: OnceLock<Option<Gpu>> = OnceLock::new();

pub fn device() -> Option<&'static Gpu> {
    DEVICE.get_or_init(Gpu::detect).as_ref()
}

pub fn describe() -> String {
    device().map_or_else(
        || "no gpu".to_string(),
        |gpu| format!("gpu {} [{}], {}", gpu.name(), gpu.backend(), crate::gpu_commit::describe()),
    )
}

pub fn pow_bits_min<H: Hasher>(gpu: &Gpu) -> Option<u32> {
    gpu.pow_bits_min::<H>(Cpu::detect().isa(), parallel::threads())
}

pub fn merkle_bytes_min<H: Hasher>(gpu: &Gpu) -> Option<usize> {
    gpu.merkle_bytes_min::<H>(Cpu::detect().isa(), parallel::threads())
}

fn probe_bits(gpu: &Gpu) -> u32 {
    let known = [pow_bits_min::<Blake3>(gpu), pow_bits_min::<Keccak256>(gpu)];
    let bits = known.into_iter().flatten().max().unwrap_or(POW_PROBE_BITS);
    assert!((limits::POW_BITS_FLOOR..=64).contains(&bits));
    bits
}

pub fn reference<H: Hasher>(seed: &Digest, bits: u32, start: u64, count: u64) -> Option<u64> {
    assert!(count == 0 || start <= u64::MAX - (count - 1));
    let isa = Cpu::detect().isa();
    let chunks = count.div_ceil(REFERENCE_CHUNK_NONCES);
    let workers = std::thread::available_parallelism().map_or(1, |cores| cores.get()).min(chunks as usize);
    let (next, best) = (AtomicU64::new(0), AtomicU64::new(u64::MAX));
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                for _ in 0..chunks {
                    let offset = next.fetch_add(1, Ordering::Relaxed).saturating_mul(REFERENCE_CHUNK_NONCES);
                    if offset >= count || offset >= best.load(Ordering::Relaxed) {
                        break;
                    }
                    let len = (count - offset).min(REFERENCE_CHUNK_NONCES) as usize;
                    if let Some(nonce) = kernels::find_pow_nonce::<H>(isa, seed, bits, start + offset, len) {
                        best.fetch_min(nonce - start, Ordering::Relaxed);
                        break;
                    }
                }
            });
        }
    });
    let offset = best.into_inner();
    (offset < count).then(|| {
        assert!(H::pow_bits(seed, start + offset) >= bits);
        start + offset
    })
}

fn search<H: Hasher>(
    gpu: &Gpu,
    seed: &Digest,
    bits: u32,
    start: u64,
    count: u64,
) -> Result<Option<u64>, String> {
    gpu.find_pow_nonce::<H>(seed, bits, start, count)
        .map_err(|e| format!("{} at {bits} bits from {start:#x} over {count}: {e}", H::NAME))
}

fn agrees<H: Hasher>(
    gpu: &Gpu,
    seed: &Digest,
    bits: u32,
    start: u64,
    count: u64,
) -> Result<Option<u64>, String> {
    let expected = reference::<H>(seed, bits, start, count);
    let found = search::<H>(gpu, seed, bits, start, count)?;
    ensure(found == expected, || {
        let range = format!("{} at {bits} bits from {start:#x} over {count}", H::NAME);
        format!("{range}: the gpu finds {found:?}, the cpu {expected:?}")
    })?;
    Ok(expected)
}

fn range_ends_agree<H: Hasher>(
    gpu: &Gpu,
    seed: &Digest,
    bits: u32,
    start: u64,
    nonce: u64,
) -> Result<(), String> {
    assert!(nonce >= start);
    let offset = nonce - start;
    let last = search::<H>(gpu, seed, bits, start, offset + 1)?;
    ensure(last == Some(nonce), || {
        format!("{} at {bits} bits: the gpu finds {last:?} in a range that ends on {nonce}", H::NAME)
    })?;
    let short = search::<H>(gpu, seed, bits, start, offset)?;
    ensure(short.is_none(), || {
        format!("{} at {bits} bits: the gpu finds {short:?} in a range that ends before {nonce}", H::NAME)
    })
}

fn group_ends_agree<H: Hasher>(
    gpu: &Gpu,
    seed: &Digest,
    bits: u32,
    start: u64,
    nonce: u64,
) -> Result<bool, String> {
    assert!(nonce >= start);
    let count = (nonce - start) / GROUP_NONCES * GROUP_NONCES + 1;
    if count < POW_THREAD_NONCES_FROM || count > pow_dispatch_nonces(bits) {
        return Ok(false);
    }
    let from = nonce - (count - 1);
    assert!(from >= start && count % GROUP_NONCES == 1);
    let last = search::<H>(gpu, seed, bits, from, count)?;
    ensure(last == Some(nonce), || {
        format!("{} at {bits} bits: the gpu finds {last:?} one nonce after a thread group", H::NAME)
    })?;
    let short = search::<H>(gpu, seed, bits, from, count - 1)?;
    ensure(short.is_none(), || {
        format!("{} at {bits} bits: the gpu finds {short:?} in whole thread groups before {nonce}", H::NAME)
    })?;
    Ok(true)
}

fn starts(count: u64) -> [u64; 4] {
    assert!((1..LOW_WORD_NONCES).contains(&count));
    let starts = [0, LOW_WORD_NONCES - 2, (1 << 40) + 17, u64::MAX - (count - 1)];
    assert!(starts.iter().all(|&start| start <= u64::MAX - (count - 1)));
    starts
}

fn grid<H: Hasher>(gpu: &Gpu, seed: u64) -> Result<(), String> {
    let mut prng = Prng::new(seed);
    let (mut later_dispatches, mut ragged_threads, mut whole_groups) = (0, 0, 0);
    for (bits, count, seeds) in GRID {
        for _ in 0..seeds {
            let seed = prng.seed_bytes();
            for start in starts(count) {
                let Some(nonce) = agrees::<H>(gpu, &seed, bits, start, count)? else {
                    continue;
                };
                range_ends_agree::<H>(gpu, &seed, bits, start, nonce)?;
                whole_groups += usize::from(group_ends_agree::<H>(gpu, &seed, bits, start, nonce)?);
                let offset = nonce - start;
                later_dispatches += usize::from(offset >= pow_dispatch_nonces(bits));
                let wide = offset >= POW_THREAD_NONCES_FROM && offset < pow_dispatch_nonces(bits);
                ragged_threads += usize::from(wide && offset % 4 != 0);
            }
        }
    }
    ensure(later_dispatches > 0, || format!("{}: no search reaches a second dispatch", H::NAME))?;
    ensure(whole_groups > 0, || format!("{}: no range ends one nonce after a thread group", H::NAME))?;
    ensure(ragged_threads > 0, || format!("{}: no range ends inside a gpu thread", H::NAME))
}

fn small_ranges<H: Hasher>(gpu: &Gpu, seed: u64) -> Result<(), String> {
    let mut prng = Prng::new(seed);
    let (mut found, mut missing) = (0, 0);
    for count in [1u64, 2, 3, 5, 1023, 1025, 65_535, 65_537] {
        for bits in 1..=8u32 {
            let seed = prng.seed_bytes();
            let start = prng.next_u64().min(u64::MAX - (count - 1));
            match agrees::<H>(gpu, &seed, bits, start, count)? {
                Some(_) => found += 1,
                None => missing += 1,
            }
        }
    }
    let seed = prng.seed_bytes();
    ensure(agrees::<H>(gpu, &seed, 64, 7, RAGGED_NONCES)?.is_none(), || {
        format!("{}: a hash of 64 zero bits", H::NAME)
    })?;
    ensure(search::<H>(gpu, &seed, 0, 99, 5)? == Some(99), || format!("{}: no work is not free", H::NAME))?;
    ensure(search::<H>(gpu, &seed, 9, 99, 0)?.is_none(), || format!("{}: an empty range", H::NAME))?;
    ensure(found > 0 && missing > 0, || {
        format!("{}: {found} ranges with a nonce, {missing} without", H::NAME)
    })
}

fn deep_nonces<H: Hasher>(gpu: &Gpu, seed_start: u8, nonces: &[(u64, u32)]) -> Result<(), String> {
    assert!(!nonces.is_empty() && nonces.iter().all(|&(_, bits)| (32..64).contains(&bits)));
    let seed: Digest = std::array::from_fn(|index| seed_start + index as u8);
    for &(nonce, bits) in nonces {
        ensure(H::pow_bits(&seed, nonce) == bits, || {
            format!("{}: the nonce {nonce} does not have {bits} zero bits", H::NAME)
        })?;
        for (wanted, expected) in [(bits, Some(nonce)), (32, Some(nonce)), (bits + 1, None), (64, None)] {
            let found = search::<H>(gpu, &seed, wanted, nonce, 1)?;
            ensure(found == expected, || {
                format!(
                    "{} at {wanted} bits: the gpu finds {found:?} at a nonce of {bits} zero bits",
                    H::NAME
                )
            })?;
        }
        let around = search::<H>(gpu, &seed, bits, nonce - DEEP_RANGE_BEFORE, DEEP_RANGE_NONCES)?;
        ensure(around == Some(nonce), || {
            format!("{} at {bits} bits: the gpu finds {around:?} around the nonce {nonce}", H::NAME)
        })?;
    }
    Ok(())
}

fn windows() -> Result<(), String> {
    let mut previous = POW_DISPATCH_NONCES_MIN;
    for bits in 1..=64 {
        let nonces = pow_dispatch_nonces(bits);
        let bounded = (POW_DISPATCH_NONCES_MIN..=POW_DISPATCH_NONCES_MAX).contains(&nonces);
        ensure(bounded && nonces.is_power_of_two() && nonces >= previous, || {
            format!("a dispatch of {nonces} nonces at {bits} bits")
        })?;
        previous = nonces;
    }
    ensure(POW_THREAD_NONCES_FROM <= POW_DISPATCH_NONCES_MAX, || "no dispatch has wide threads".into())
}

fn invalid_inputs(gpu: &Gpu) -> Result<(), String> {
    let seed = [0x42u8; 32];
    let bad = [
        gpu.find_pow_nonce::<Blake3>(&seed, 65, 0, 1),
        gpu.find_pow_nonce::<Keccak256>(&seed, u32::MAX, 0, 1),
        gpu.find_pow_nonce::<Blake3>(&seed, 8, u64::MAX, 2),
        gpu.find_pow_nonce::<Keccak256>(&seed, 8, u64::MAX - 4, 6),
    ];
    for (index, outcome) in bad.into_iter().enumerate() {
        ensure(matches!(outcome, Err(Error::InvalidInput(_))), || {
            format!("invalid gpu search {index} gives {outcome:?}")
        })?;
    }
    let edge = agrees::<Blake3>(gpu, &seed, 1, u64::MAX, 1)?;
    let _ = edge;
    Ok(())
}

fn concurrent_searches(gpu: &Gpu) -> Result<(), String> {
    let mut prng = Prng::new(0x5eed_6709);
    let cases: Vec<(Digest, u32, u64, u64)> = (0..4)
        .map(|i| {
            let seed = prng.seed_bytes();
            let bits = 5 + i as u32;
            let count = 2048 + 33 * i as u64;
            let start = prng.next_u64().min(u64::MAX - (count - 1));
            (seed, bits, start, count)
        })
        .collect();
    let before = gpu.dispatches();
    let results: Vec<Result<(), String>> = std::thread::scope(|scope| {
        let handles: Vec<_> = cases
            .iter()
            .map(|&(seed, bits, start, count)| {
                let shared = gpu.clone();
                scope.spawn(move || {
                    agrees::<Blake3>(&shared, &seed, bits, start, count)?;
                    agrees::<Keccak256>(&shared, &seed, bits, start, count)?;
                    Ok(())
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap_or_else(|_| Err("a concurrent gpu thread panics".into())))
            .collect()
    });
    for result in results {
        result?;
    }
    let dispatches = gpu.dispatches() - before;
    ensure(dispatches >= 8, || format!("concurrent gpu searches recorded only {dispatches} dispatches"))
}

pub fn searches() -> Result<(), String> {
    windows()?;
    let Some(gpu) = device() else {
        return Ok(());
    };
    invalid_inputs(gpu)?;
    concurrent_searches(gpu)?;
    grid::<Blake3>(gpu, 0x5eed_6701)?;
    grid::<Keccak256>(gpu, 0x5eed_6702)?;
    small_ranges::<Blake3>(gpu, 0x5eed_6703)?;
    small_ranges::<Keccak256>(gpu, 0x5eed_6704)?;
    deep_nonces::<Blake3>(gpu, BLAKE3_DEEP_SEED_START, &BLAKE3_DEEP_NONCES)?;
    deep_nonces::<Keccak256>(gpu, KECCAK256_DEEP_SEED_START, &KECCAK256_DEEP_NONCES)
}

pub fn work<H: Hasher>(statement: &[u8], gpu: Option<&Gpu>, bits: u32) -> Vec<u8> {
    let mut transcript = ProverTranscript::<H>::new(statement).with_gpu(gpu.cloned());
    transcript.send_bytes(statement);
    transcript.prove_work(&Cpu::detect(), bits);
    let proof = transcript.finish();
    assert!(proof.len() == statement.len() + if bits > 0 { NONCE_BYTES } else { 0 });
    proof
}

fn work_agrees<H: Hasher>(gpu: &Gpu, accelerated: bool) -> Result<(), String> {
    ensure(Gpu::has_pow_kernel::<H>() == accelerated, || format!("{}: a gpu kernel", H::NAME))?;
    let bits_min = pow_bits_min::<H>(gpu);
    ensure(accelerated || bits_min.is_none(), || format!("{}: a gpu minimum without a kernel", H::NAME))?;
    let all_bits = match bits_min {
        Some(min) => vec![min, min + 1, min, min - 1, 3, 0],
        None => vec![probe_bits(gpu), 3, 0],
    };
    for (index, &bits) in all_bits.iter().enumerate() {
        let statement = [b"zo0k/sim/gpu/".as_slice(), &[index as u8]].concat();
        let expected = work::<H>(&statement, None, bits);
        let before = gpu.dispatches();
        let proof = work::<H>(&statement, Some(gpu), bits);
        let dispatches = gpu.dispatches() - before;
        ensure(proof == expected, || format!("{}: the gpu gives another nonce at {bits} bits", H::NAME))?;
        let wanted = bits_min.is_some_and(|min| bits >= min);
        ensure((dispatches > 0) == wanted, || {
            format!("{}: {dispatches} gpu dispatches at {bits} bits", H::NAME)
        })?;
    }
    Ok(())
}

pub fn transcripts() -> Result<(), String> {
    let Some(gpu) = device() else {
        return Ok(());
    };
    work_agrees::<Blake3>(gpu, true)?;
    work_agrees::<Keccak256>(gpu, true)?;
    work_agrees::<CustomHasher>(gpu, false)?;
    let unsupported = gpu.find_pow_nonce::<CustomHasher>(&[0; 32], probe_bits(gpu), 0, 1);
    ensure(matches!(unsupported, Err(Error::InvalidInput(_))), || {
        format!("a hash without a gpu kernel gives {unsupported:?}")
    })
}

fn proofs_agree<F: RsField, H: Hasher>(gpu: &Gpu, variant: Variant, seed: u64) -> Result<(), String> {
    let tag = format!("{}/{}/{variant:?}", F::NAME, H::NAME);
    let mut prng = Prng::new(seed);
    let bits_min = pow_bits_min::<H>(gpu);
    let cases = match bits_min {
        Some(min) => vec![min, min - 1],
        None => vec![probe_bits(gpu)],
    };
    for bits in cases {
        let mut parameters = parameters::<F>(9, &[(2, 1100), (3, 300)], bits, variant)?;
        parameters.stages[0].sumcheck_pow_bits = bits;
        let (table, point): (Vec<F>, Vec<F>) = (uniforms(&mut prng, 1 << 9), uniforms(&mut prng, 9));
        let new =
            || Protocol::<F, H>::with_variant(parameters.clone(), variant).map_err(|e| format!("{tag}: {e}"));
        let (on_cpu, on_gpu) = (new()?, new()?.with_gpu(gpu.clone()));
        ensure(on_cpu.gpu().is_none() && on_gpu.gpu().is_some(), || format!("{tag}: the protocol's gpu"))?;
        let expected = prove(&on_cpu, table.clone(), &point, [11; 32]).map_err(|e| format!("{tag}: {e}"))?;
        let before = gpu.dispatches();
        let instance = prove(&on_gpu, table, &point, [11; 32]).map_err(|e| format!("{tag}: {e}"))?;
        let dispatches = gpu.dispatches() - before;
        ensure(instance.commitment == expected.commitment && instance.proof == expected.proof, || {
            format!("{tag}: the gpu gives another proof at {bits} bits")
        })?;
        ensure((dispatches > 0) == bits_min.is_some_and(|min| bits >= min), || {
            format!("{tag}: {dispatches} gpu dispatches at {bits} bits")
        })?;
        verify(&on_cpu, &instance).map_err(|e| format!("{tag}: {e}"))?;
        verify(&on_gpu, &expected).map_err(|e| format!("{tag}: {e}"))?;
    }
    Ok(())
}

fn r1cs_proofs_agree<H: Hasher>(gpu: &Gpu, variant: Variant) -> Result<(), String> {
    let tag = format!("r1cs/{}/{variant:?}", H::NAME);
    let system = sparse_instance::<Gf2_128>(false).map_err(|e| format!("{tag}: {e}"))?;
    let num_variables = system.num_variables_for(variant);
    let folding = if variant.is_zero_knowledge() { 2 } else { num_variables - 1 };
    let bits_min = pow_bits_min::<H>(gpu);
    let bits = bits_min.unwrap_or_else(|| probe_bits(gpu));
    let mut stage = StageParameters::new(folding, 2048, 100);
    stage.sumcheck_pow_bits = bits;
    let parameters = Parameters {
        num_variables,
        stages: vec![stage],
        security_bits: 24,
        pow_bits: 0,
        base_case_pow_bits: bits,
        johnson_slack: 0.0002,
    };
    let new = || {
        Protocol::<Gf2_128, H>::with_variant(parameters.clone(), variant).map_err(|e| format!("{tag}: {e}"))
    };
    let (on_cpu, on_gpu) = (new()?, new()?.with_gpu(gpu.clone()));
    let witness = [Gf2_128::ONE, Gf2_128::ONE];
    let run = |protocol: &Protocol<Gf2_128, H>| {
        r1cs::prove(&system, protocol, &witness, &mut Rng::from_seed([13; 32]))
            .map_err(|e| format!("{tag}: {e}"))
    };
    let expected = run(&on_cpu)?;
    let before = gpu.dispatches();
    let proof = run(&on_gpu)?;
    let dispatches = gpu.dispatches() - before;
    ensure(proof == expected, || format!("{tag}: the gpu gives another proof"))?;
    ensure((dispatches > 0) == bits_min.is_some(), || {
        format!("{tag}: {dispatches} gpu dispatches at {bits} bits with a minimum of {bits_min:?}")
    })?;
    r1cs::verify(&system, &on_cpu, &proof).map_err(|e| format!("{tag}: {e}"))
}

pub fn protocols() -> Result<(), String> {
    let Some(gpu) = device() else {
        return Ok(());
    };
    let (hiding, plain) = (Variant::ZeroKnowledge, Variant::Baseline);
    proofs_agree::<Gf2_256, Blake3>(gpu, hiding, 0x5eed_6711)?;
    proofs_agree::<Gf2_128, Keccak256>(gpu, hiding, 0x5eed_6712)?;
    proofs_agree::<Gf2_128, Blake3>(gpu, plain, 0x5eed_6713)?;
    proofs_agree::<Gf2_256, Keccak256>(gpu, plain, 0x5eed_6714)?;
    r1cs_proofs_agree::<Blake3>(gpu, hiding)?;
    r1cs_proofs_agree::<Keccak256>(gpu, plain)
}

fn random_search<H: Hasher>(cpu: &Cpu, prng: &mut Prng) -> Result<(), String> {
    let Some(gpu) = device() else {
        return Ok(());
    };
    let seed = prng.seed_bytes();
    let bits = prng.range(1, 14) as u32;
    let count = match prng.below(10) {
        0 => prng.pick(&[65_535u64, 65_536, 65_537]),
        1..=3 => prng.range(1, 64) as u64,
        _ => prng.range(65, 6000) as u64,
    };
    let start = match prng.below(4) {
        0 => 0,
        1 => LOW_WORD_NONCES - prng.range(0, 8) as u64,
        2 => u64::MAX - (count - 1),
        _ => prng.next_u64().min(u64::MAX - (count - 1)),
    };
    let expected = kernels::find_pow_nonce::<H>(cpu.isa(), &seed, bits, start, count as usize);
    let found = search::<H>(gpu, &seed, bits, start, count)?;
    ensure(found == expected, || {
        let range = format!("{} at {bits} bits from {start:#x} over {count}", H::NAME);
        format!("{range}: the gpu finds {found:?}, the cpu {expected:?}")
    })
}

pub fn cpu_merkle_blocks<H: Hasher, F: Field>(
    cpu: &Cpu,
    rows: &[Vec<F>],
    start: usize,
    skip_levels: usize,
    blocks: usize,
) -> Vec<Digest> {
    let block_size = 1usize << skip_levels;
    let count = blocks * block_size;
    let mut cur = vec![[0u8; 32]; count];
    let mut scratch = Vec::new();
    kernels::hash_rows::<H, F>(cpu.isa(), cpu.profile(), rows, start, &mut scratch, &mut cur);
    for _ in 0..skip_levels {
        let next_len = cur.len() / 2;
        let mut next = vec![[0u8; 32]; next_len];
        kernels::hash_nodes::<H>(cpu.isa(), &cur, &mut next);
        cur = next;
    }
    assert_eq!(cur.len(), blocks);
    cur
}

fn merkle_cases_agree<H: Hasher, F: Field>(gpu: &Gpu, prng: &mut Prng) -> Result<(), String> {
    let cpu = Cpu::detect();
    let cases = [
        (1usize, 32usize, 0usize, 0usize),
        (4, 96, 16, 3),
        (5, 352, 7, 5),
        (3, 300, 3, 2),
        (8, 160, 0, 5),
        (16, 128, 32, 2),
        (32, 64, 0, 5),
        (33, 300, 8, 3),
        (64, 40, 4, 1),
        (96, 32, 0, 5),
        (130, 84, 4, 1),
        (257, 146, 2, 2),
        (449, 18, 1, 0),
        (MERKLE_ROWS_MAX, 768, 0, 4),
    ];
    for (num_rows, len, start, skip_levels) in cases {
        let rows: Vec<Vec<F>> = (0..num_rows).map(|_| uniforms(prng, len)).collect();
        let blocks = (len - start) >> skip_levels;
        let expected = cpu_merkle_blocks::<H, F>(&cpu, &rows, start, skip_levels, blocks);
        let mut got = vec![[0u8; 32]; blocks];
        let before = gpu.dispatches();
        gpu.hash_merkle_blocks::<H, F>(&rows, start, skip_levels, &mut got)
            .map_err(|e| format!("{}/{}: {e}", H::NAME, F::NAME))?;
        ensure(got == expected, || {
            format!(
                "{}/{}: merkle mismatch for {num_rows} rows, len {len}, start {start}, skip {skip_levels}",
                H::NAME,
                F::NAME
            )
        })?;
        ensure(gpu.dispatches() > before, || format!("{}/{}: merkle did not dispatch", H::NAME, F::NAME))?;
    }
    Ok(())
}

fn chunk_count(blocks: usize, num_rows: usize, elem_bytes: usize, skip_levels: usize) -> usize {
    assert!(blocks >= 1 && skip_levels <= MERKLE_SKIP_MAX);
    let chunk_blocks = merkle_chunk_blocks(blocks, num_rows, elem_bytes, skip_levels);
    let chunks = blocks.div_ceil(chunk_blocks);
    assert!(chunks >= 1 && chunks <= blocks);
    chunks
}

fn commit_chunks_min<F: Field>(num_rows: usize, len: usize) -> usize {
    assert!(num_rows >= 1 && len >> MERKLE_SKIP_MAX >= 1);
    let counts = (0..=MERKLE_SKIP_MAX).map(|skip| chunk_count(len >> skip, num_rows, F::BYTES, skip));
    let chunks_min = counts.min().expect("at least one skip level");
    assert!(chunks_min >= 1);
    chunks_min
}

fn merkle_large_commit_agrees<H: Hasher, F: RsField>(gpu: &Gpu, seed: u64) -> Result<(), String> {
    let tag = format!("merkle-commit/{}/{}", F::NAME, H::NAME);
    let mut prng = Prng::new(seed);
    let bytes_min = merkle_bytes_min::<H>(gpu);
    let commit_bytes = bytes_min.unwrap_or(MERKLE_PROBE_BYTES);
    let domain_size = (commit_bytes / (8 * F::BYTES)).next_power_of_two() + 37;
    let params = parameters::<F>(14, &[(3, domain_size)], 0, Variant::ZeroKnowledge)?;
    let (table, point): (Vec<F>, Vec<F>) = (uniforms(&mut prng, 1 << 14), uniforms(&mut prng, 14));
    let on_cpu = Protocol::<F, H>::new(params.clone()).map_err(|e| format!("{tag}: {e}"))?;
    let on_gpu = Protocol::<F, H>::new(params).map_err(|e| format!("{tag}: {e}"))?.with_gpu(gpu.clone());
    let stage = &on_gpu.layout().stages[0];
    let chunks_min = commit_chunks_min::<F>(stage.rows() + 1, stage.domain_size);
    let expected = prove(&on_cpu, table.clone(), &point, [23; 32]).map_err(|e| format!("{tag}: {e}"))?;
    let before = gpu.dispatches();
    let instance = prove(&on_gpu, table, &point, [23; 32]).map_err(|e| format!("{tag}: {e}"))?;
    let dispatches = gpu.dispatches() - before;
    ensure(instance.commitment == expected.commitment && instance.proof == expected.proof, || {
        format!("{tag}: gpu commit gives another commitment or proof")
    })?;
    let chunked = gpu.class() != Class::Unified || chunks_min >= 2;
    let wanted = match bytes_min {
        Some(_) => chunked && dispatches >= chunks_min as u64,
        None => dispatches == 0,
    };
    ensure(wanted, || {
        let class = gpu.class();
        format!(
            "{tag}: {dispatches} dispatches on a {class:?} gpu for {chunks_min} chunks from {bytes_min:?}"
        )
    })?;
    verify(&on_cpu, &instance).map_err(|e| format!("{tag}: {e}"))
}

fn merkle_chunks_agree<H: Hasher>(
    gpu: &Gpu,
    rows: &[Vec<Gf2_256>],
    skip_levels: usize,
    start: usize,
    blocks: usize,
) -> Result<(), String> {
    let tag = format!("merkle-chunks/{}/{} rows", H::NAME, rows.len());
    let chunk_blocks = merkle_chunk_blocks(blocks, rows.len(), Gf2_256::BYTES, skip_levels);
    let wanted = chunk_count(blocks, rows.len(), Gf2_256::BYTES, skip_levels);
    ensure(wanted > CHUNKS_MIN && !blocks.is_multiple_of(chunk_blocks), || {
        format!(
            "{tag}: {blocks} blocks in chunks of {chunk_blocks} are not {CHUNKS_MIN} chunks and a ragged one"
        )
    })?;
    let expected = cpu_merkle_blocks::<H, Gf2_256>(&Cpu::detect(), rows, start, skip_levels, blocks);
    let mut got = vec![[0u8; 32]; blocks];
    let before = gpu.dispatches();
    gpu.hash_merkle_blocks::<H, Gf2_256>(rows, start, skip_levels, &mut got)
        .map_err(|e| format!("{tag}: {e}"))?;
    let dispatches = gpu.dispatches() - before;
    let differs = got.iter().zip(&expected).position(|(found, wanted)| found != wanted);
    ensure(differs.is_none(), || {
        format!("{tag}: block {differs:?} of {blocks} differs from the cpu, in chunks of {chunk_blocks}")
    })?;
    ensure(dispatches == wanted as u64, || format!("{tag}: {dispatches} gpu dispatches for {wanted} chunks"))
}

fn chunk_shape_blocks(num_rows: usize, skip_levels: usize) -> usize {
    assert!((1..=MERKLE_ROWS_MAX).contains(&num_rows) && skip_levels <= MERKLE_SKIP_MAX);
    let block_bytes = (num_rows * Gf2_256::BYTES) << skip_levels;
    let blocks = (CHUNKS_MIN * STAGING_BYTES_MIN).div_ceil(block_bytes).next_multiple_of(CHUNKS_MIN) + 3;
    assert!(blocks > CHUNKS_MIN && blocks % CHUNKS_MIN == 3);
    blocks
}

fn chunk_answers_hold() -> Result<(), String> {
    for ((num_rows, skip_levels, _), (blocks_wanted, chunk_wanted)) in
        CHUNK_SHAPES.into_iter().zip(CHUNK_ANSWERS)
    {
        let blocks = chunk_shape_blocks(num_rows, skip_levels);
        let chunk_blocks = merkle_chunk_blocks(blocks, num_rows, Gf2_256::BYTES, skip_levels);
        ensure(blocks == blocks_wanted && chunk_blocks == chunk_wanted, || {
            format!(
                "{num_rows} rows, skip {skip_levels}: {blocks} blocks in chunks of {chunk_blocks}, not {blocks_wanted} in chunks of {chunk_wanted}"
            )
        })?;
    }
    Ok(())
}

pub fn merkle_chunks() -> Result<(), String> {
    chunk_answers_hold()?;
    let Some(gpu) = device() else {
        return Ok(());
    };
    if !gpu.supports_merkle() {
        return Ok(());
    }
    let mut prng = Prng::new(0x5eed_6730);
    for (num_rows, skip_levels, start) in CHUNK_SHAPES {
        let blocks = chunk_shape_blocks(num_rows, skip_levels);
        let len = start + (blocks << skip_levels) + 1;
        let rows: Vec<Vec<Gf2_256>> = (0..num_rows).map(|_| uniforms(&mut prng, len)).collect();
        merkle_chunks_agree::<Blake3>(gpu, &rows, skip_levels, start, blocks)?;
        merkle_chunks_agree::<Keccak256>(gpu, &rows, skip_levels, start, blocks)?;
    }
    Ok(())
}

fn limit_floors_hold(found: limits::Limits, tag: &str) -> Result<(), String> {
    for hash in [limits::BLAKE3, limits::KECCAK256] {
        let bits = found.pow_bits_min[hash];
        ensure(bits.is_none_or(|bits| (limits::POW_BITS_FLOOR..=64).contains(&bits)), || {
            format!("{tag}: a proof-of-work minimum of {bits:?} bits for hash {hash}")
        })?;
        let bytes = found.merkle_bytes_min[hash];
        ensure(bytes.is_none_or(|bytes| bytes >= limits::MERKLE_BYTES_FLOOR), || {
            format!("{tag}: a merkle minimum of {bytes:?} bytes for hash {hash}")
        })?;
        let bytes = found.commit_bytes_min[hash];
        ensure(bytes.is_none_or(|bytes| bytes >= limits::COMMIT_BYTES_FLOOR), || {
            format!("{tag}: a device commit minimum of {bytes:?} bytes for hash {hash}")
        })?;
    }
    Ok(())
}

fn limits_are_present(class: Class, found: limits::Limits, tag: &str) -> Result<(), String> {
    let bits = found.pow_bits_min;
    ensure(bits.iter().all(Option::is_some), || format!("{tag}: proof-of-work minimums of {bits:?}"))?;
    let bytes = found.merkle_bytes_min;
    ensure(class != Class::Unified || bytes.iter().all(Option::is_some), || {
        format!("{tag}: merkle minimums of {bytes:?}")
    })?;
    let commit = found.commit_bytes_min;
    let wanted = [class == Class::Discrete, false];
    ensure(commit.map(|entry| entry.is_some()) == wanted, || {
        format!("{tag}: device commit minimums of {commit:?}")
    })?;
    let terms = found.power_terms_min;
    let floored = terms.is_none_or(|terms| terms >= limits::POWER_TERMS_FLOOR);
    ensure(terms.is_some() == (class == Class::Discrete) && floored, || {
        format!("{tag}: a power rows minimum of {terms:?} terms")
    })?;
    let mains = found.main_terms_min;
    let floored = mains.is_none_or(|terms| terms >= limits::MAIN_TERMS_FLOOR);
    ensure(mains.is_some() == (class == Class::Discrete) && floored, || {
        format!("{tag}: a kept rows minimum of {mains:?} terms")
    })
}

fn limit_accessors_agree(gpu: &Gpu, isa: Isa, threads: usize, tag: &str) -> Result<(), String> {
    let table = limits::of(gpu.class(), isa, threads);
    let live = !gpu.is_retired();
    let bits = [gpu.pow_bits_min::<Blake3>(isa, threads), gpu.pow_bits_min::<Keccak256>(isa, threads)];
    let bits_wanted = table.pow_bits_min.map(|entry| entry.filter(|_| live));
    ensure(bits == bits_wanted.map(|entry| entry.map(|bits| bits.max(limits::POW_BITS_FLOOR))), || {
        format!("{tag}: the gpu reports proof-of-work minimums {bits:?} for {bits_wanted:?}")
    })?;
    let bytes =
        [gpu.merkle_bytes_min::<Blake3>(isa, threads), gpu.merkle_bytes_min::<Keccak256>(isa, threads)];
    let bytes_wanted = table.merkle_bytes_min.map(|entry| entry.filter(|_| live && gpu.supports_merkle()));
    ensure(
        bytes == bytes_wanted.map(|entry| entry.map(|bytes| bytes.max(limits::MERKLE_BYTES_FLOOR))),
        || format!("{tag}: the gpu reports merkle minimums {bytes:?} for {bytes_wanted:?}"),
    )?;
    let floors = bits.into_iter().flatten().all(|bits| bits >= limits::POW_BITS_FLOOR)
        && bytes.into_iter().flatten().all(|bytes| bytes >= limits::MERKLE_BYTES_FLOOR);
    ensure(floors, || format!("{tag}: the gpu reports {bits:?} bits and {bytes:?} bytes below the floors"))?;
    let custom_bits = gpu.pow_bits_min::<CustomHasher>(isa, threads);
    let custom_bytes = gpu.merkle_bytes_min::<CustomHasher>(isa, threads);
    ensure(custom_bits.is_none() && custom_bytes.is_none(), || {
        format!("{tag}: a hash without a kernel has minimums {custom_bits:?} and {custom_bytes:?}")
    })?;
    let commit = [
        gpu.commit_bytes_min::<Blake3, Gf2_128>(isa, threads),
        gpu.commit_bytes_min::<Blake3, Gf2_256>(isa, threads),
    ];
    let commit_wanted = table.commit_bytes_min[limits::BLAKE3]
        .filter(|_| live)
        .map(|bytes| bytes.max(limits::COMMIT_BYTES_FLOOR));
    ensure(commit == [commit_wanted; 2], || {
        format!("{tag}: the gpu reports device commit minimums {commit:?} for {commit_wanted:?}")
    })?;
    let other = [
        gpu.commit_bytes_min::<Keccak256, Gf2_256>(isa, threads),
        gpu.commit_bytes_min::<CustomHasher, Gf2_256>(isa, threads),
    ];
    ensure(other == [None; 2] && table.commit_bytes_min[limits::KECCAK256].is_none(), || {
        format!("{tag}: a hash without a device commit has minimums {other:?}")
    })?;
    let terms = [gpu.power_terms_min::<Gf2_128>(isa, threads), gpu.power_terms_min::<Gf2_256>(isa, threads)];
    let terms_wanted = table
        .power_terms_min
        .filter(|_| live && commit_wanted.is_some())
        .map(|terms| terms.max(limits::POWER_TERMS_FLOOR));
    ensure(terms == [terms_wanted; 2], || {
        format!("{tag}: the gpu reports power rows minimums {terms:?} for {terms_wanted:?}")
    })?;
    let mains = [gpu.main_terms_min::<Gf2_128>(isa, threads), gpu.main_terms_min::<Gf2_256>(isa, threads)];
    let mains_wanted = table
        .main_terms_min
        .filter(|_| live && commit_wanted.is_some())
        .map(|terms| terms.max(limits::MAIN_TERMS_FLOOR));
    ensure(mains == [mains_wanted; 2], || {
        format!("{tag}: the gpu reports kept rows minimums {mains:?} for {mains_wanted:?}")
    })
}

fn limits_recorded(class: Class) -> Result<limits::Limits, String> {
    assert!(Class::ALL.contains(&class));
    let rows: Vec<limits::Limits> =
        LIMITS_RECORDED.iter().filter(|(recorded, _)| *recorded == class).map(|&(_, row)| row).collect();
    assert!(rows.len() <= LIMITS_RECORDED.len());
    match rows[..] {
        [row] => Ok(row),
        _ => Err(format!("{} recorded rows of limits for a {class:?} gpu", rows.len())),
    }
}

fn limits_are_recorded(class: Class, found: limits::Limits, tag: &str) -> Result<(), String> {
    let recorded = limits_recorded(class)?;
    ensure(found == recorded, || {
        format!("{tag}: the limits are {found:?}, and the recorded ones {recorded:?}")
    })
}

fn device_limits_are_recorded(gpu: &Gpu) -> Result<(), String> {
    let (name, backend, class) = (gpu.name(), gpu.backend(), gpu.class());
    let classes: Vec<Class> =
        BACKEND_CLASSES.iter().filter(|(known, _)| *known == backend).map(|&(_, class)| class).collect();
    ensure(classes == [class], || {
        format!("{name}: a {class:?} gpu on the {backend} backend, whose recorded classes are {classes:?}")
    })?;
    let recorded = limits_recorded(class)?;
    let bits = [pow_bits_min::<Blake3>(gpu), pow_bits_min::<Keccak256>(gpu)];
    let bytes = [merkle_bytes_min::<Blake3>(gpu), merkle_bytes_min::<Keccak256>(gpu)];
    let bytes_wanted = recorded.merkle_bytes_min.map(|entry| entry.filter(|_| gpu.supports_merkle()));
    ensure(!gpu.is_retired() && bits == recorded.pow_bits_min && bytes == bytes_wanted, || {
        format!(
            "{name} [{backend}]: minimums of {bits:?} bits and {bytes:?} bytes, retired {}, and the recorded ones are {:?} and {bytes_wanted:?}",
            gpu.is_retired(),
            recorded.pow_bits_min
        )
    })
}

pub fn limits_are_sane() -> Result<(), String> {
    ensure((1..=64).contains(&limits::POW_BITS_FLOOR) && limits::MERKLE_BYTES_FLOOR > 0, || {
        format!("floors of {} bits and {} bytes", limits::POW_BITS_FLOOR, limits::MERKLE_BYTES_FLOOR)
    })?;
    for isa in Isa::ALL {
        for threads in LIMIT_THREADS {
            for class in Class::ALL {
                let tag = format!("{class:?} gpu, {}, {threads} threads", isa.name());
                limit_floors_hold(limits::of(class, isa, threads), &tag)?;
                limits_are_present(class, limits::of(class, isa, threads), &tag)?;
                limits_are_recorded(class, limits::of(class, isa, threads), &tag)?;
            }
            if let Some(gpu) = device() {
                let tag = format!("{}, {}, {threads} threads", gpu.name(), isa.name());
                limit_accessors_agree(gpu, isa, threads, &tag)?;
            }
        }
    }
    match device() {
        Some(gpu) => device_limits_are_recorded(gpu),
        None => Ok(()),
    }
}

fn self_test_answers_hold<H: Hasher>(hash: usize) -> Result<(), String> {
    assert!(hash < limits::HASHES && SELF_TEST_SCAN_MAX >= 1);
    let (seed, bits, scan) = (&SELF_TEST_SEED, SELF_TEST_BITS, SELF_TEST_SCAN_MAX as usize);
    for (index, (start, span, answer_from)) in SELF_TEST_WINDOWS.into_iter().enumerate() {
        let recorded = SELF_TEST_ANSWERS[hash][index];
        let portable = kernels::find_pow_nonce::<H>(Isa::Portable, seed, bits, start, scan);
        let demanded = self_test_answer::<H>(start, answer_from);
        ensure(portable == Some(recorded) && demanded == Some(recorded), || {
            format!(
                "{}: the self-test demands {demanded:?} in its window from {start:#x}, the portable tier finds {portable:?}, and the recorded answer is {recorded}",
                H::NAME
            )
        })?;
        ensure(recorded >= answer_from && recorded >= start && recorded - start < span, || {
            format!("{}: the recorded answer {recorded} is not one of the window from {start:#x}", H::NAME)
        })?;
        if let Some(gpu) = device() {
            let found = search::<H>(gpu, seed, bits, start, span)?;
            ensure(found == Some(recorded), || {
                format!("{}: the gpu finds {found:?} in the self-test window from {start:#x}", H::NAME)
            })?;
        }
    }
    let below = SELF_TEST_LOW_WORD_ANSWERS[hash];
    let portable = kernels::find_pow_nonce::<H>(Isa::Portable, seed, bits, SELF_TEST_LOW_WORD_START, scan);
    let refused = self_test_answer::<H>(SELF_TEST_LOW_WORD_START, LOW_WORD_NONCES);
    let taken = self_test_answer::<H>(SELF_TEST_LOW_WORD_START, 0);
    ensure(portable == Some(below) && below < LOW_WORD_NONCES && taken == Some(below), || {
        format!("{}: {portable:?} and {taken:?} below the high word, recorded {below}", H::NAME)
    })?;
    ensure(refused.is_none(), || {
        format!("{}: the self-test takes the answer {refused:?}, whose high word is zero", H::NAME)
    })
}

pub fn self_test_windows() -> Result<(), String> {
    const {
        let [(_, _, low_from), (start, span, answer_from)] = SELF_TEST_WINDOWS;
        assert!(low_from == 0 && answer_from == LOW_WORD_NONCES);
        assert!(start < LOW_WORD_NONCES && start + span > LOW_WORD_NONCES);
    };
    self_test_answers_hold::<Blake3>(limits::BLAKE3)?;
    self_test_answers_hold::<Keccak256>(limits::KECCAK256)
}

pub fn merkle() -> Result<(), String> {
    let Some(gpu) = device() else {
        return Ok(());
    };
    if !gpu.supports_merkle() {
        return Ok(());
    }
    let mut prng = Prng::new(0x5eed_6720);
    let empty: Vec<Vec<Gf2_256>> = Vec::new();
    let sample = vec![uniforms::<Gf2_256>(&mut prng, 32)];
    let mut one = [[0u8; 32]; 1];
    let bad = [
        gpu.hash_merkle_blocks::<CustomHasher, Gf2_256>(&sample, 0, 0, &mut one),
        gpu.hash_merkle_blocks::<Blake3, Gf2_256>(&empty, 0, 0, &mut one),
        gpu.hash_merkle_blocks::<Blake3, Gf2_256>(&sample, 0, MERKLE_SKIP_MAX + 1, &mut one),
        gpu.hash_merkle_blocks::<Keccak256, Gf2_256>(&sample, 32, 0, &mut one),
    ];
    for (index, outcome) in bad.into_iter().enumerate() {
        ensure(matches!(outcome, Err(Error::InvalidInput(_))), || {
            format!("invalid gpu merkle call {index} gives {outcome:?}")
        })?;
    }
    merkle_cases_agree::<Blake3, Gf2_128>(gpu, &mut prng)?;
    merkle_cases_agree::<Blake3, Gf2_256>(gpu, &mut prng)?;
    merkle_cases_agree::<Keccak256, Gf2_128>(gpu, &mut prng)?;
    merkle_cases_agree::<Keccak256, Gf2_256>(gpu, &mut prng)?;
    merkle_large_commit_agrees::<Blake3, Gf2_256>(gpu, 0x5eed_6721)?;
    merkle_large_commit_agrees::<Keccak256, Gf2_128>(gpu, 0x5eed_6722)
}

fn random_merkle<H: Hasher, F: Field>(cpu: &Cpu, prng: &mut Prng) -> Result<(), String> {
    let Some(gpu) = device() else {
        return Ok(());
    };
    if !gpu.supports_merkle() {
        return Ok(());
    }
    let num_rows = prng.pick(&[1usize, 2, 4, 8, 16, 33]);
    let skip_levels = prng.below(MERKLE_SKIP_MAX + 1);
    let block_size = 1usize << skip_levels;
    let blocks = prng.range(1, 9);
    let start = prng.below(16);
    let len = start + blocks * block_size + prng.below(8);
    let rows: Vec<Vec<F>> = (0..num_rows).map(|_| uniforms(prng, len)).collect();
    let expected = cpu_merkle_blocks::<H, F>(cpu, &rows, start, skip_levels, blocks);
    let mut got = vec![[0u8; 32]; blocks];
    gpu.hash_merkle_blocks::<H, F>(&rows, start, skip_levels, &mut got)
        .map_err(|e| format!("{}/{}: {e}", H::NAME, F::NAME))?;
    ensure(got == expected, || {
        format!("{}/{}: random gpu merkle mismatch ({num_rows} rows, skip {skip_levels})", H::NAME, F::NAME)
    })
}

pub fn scenario(ctx: &mut Ctx) -> Result<(), Failure> {
    let cpu = ctx.cpu;
    if ctx.prng.chance(50) {
        ctx.check("gpu_proof_of_work_blake3", |prng| random_search::<Blake3>(&cpu, prng))?;
    } else {
        ctx.check("gpu_proof_of_work_keccak256", |prng| random_search::<Keccak256>(&cpu, prng))?;
    }
    match ctx.prng.below(4) {
        0 => ctx.check("gpu_merkle_blake3_gf2_128", |prng| random_merkle::<Blake3, Gf2_128>(&cpu, prng)),
        1 => ctx.check("gpu_merkle_blake3_gf2_256", |prng| random_merkle::<Blake3, Gf2_256>(&cpu, prng)),
        2 => {
            ctx.check("gpu_merkle_keccak256_gf2_128", |prng| random_merkle::<Keccak256, Gf2_128>(&cpu, prng))
        }
        _ => {
            ctx.check("gpu_merkle_keccak256_gf2_256", |prng| random_merkle::<Keccak256, Gf2_256>(&cpu, prng))
        }
    }
}
