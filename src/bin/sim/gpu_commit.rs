use crate::fields::uniforms;
use crate::gpu::device;
use crate::gpu_commit_model as model;
use crate::prng::Prng;
use crate::report::{Ctx, Failure, ensure};
use std::process::Command;
use std::sync::OnceLock;
use zo0k::arch::kernels;
use zo0k::gpu::cuda::plan::{self, Layout};
use zo0k::gpu::cuda::{self, Module, Tier};
use zo0k::gpu::{DeviceRows, Fault, MERKLE_ROWS_MAX, MERKLE_SKIP_MAX};
use zo0k::hash::Digest;
use zo0k::merkle::{self, MerkleTree};
use zo0k::parallel;
use zo0k::{Blake3, Cpu, Error, Field, Gf2_128, Gf2_256, Gpu, Keccak256, RsField};

const PTXAS_VARIABLE: &str = "ZO0K_PTXAS";
const SKIPS: [usize; 3] = [0, 3, 5];
const PARTS: usize = 3;
pub const FAIL_CAUSE: &str = "an injected fault fails the gpu dispatch";
pub const LOST_CAUSE: &str = "the device is lost";
const POISON_NAME: &str = "zo0k_undeclared";
const ENCODE_SHAPES: [(usize, usize, usize); 16] = [
    (1, 2, 2),
    (2, 2, 3),
    (3, 3, 3),
    (40, 4, 4),
    (2, 5, 40),
    (7, 16, 16),
    (2, 17, 100),
    (1, 31, 32),
    (5, 100, 257),
    (3, 255, 2040),
    (16, 1024, 4097),
    (1, 4095, 4096),
    (3, (1 << 16) + 83, (3 << 16) + 777),
    (2, 1 << 17, (5 << 17) - 3),
    (1, (1 << 18) - 1, (1 << 18) + 1),
    (2, 1 << 16, 1 << 16),
];
const MERKLE_SHAPES: [(usize, usize, usize); 9] = [
    (1, 2, 2),
    (16, 100, 1001),
    (31, 33, 97),
    (32, 64, 257),
    (33, 70, 300),
    (64, 9, 33),
    (140, 35, 71),
    (257, 20, 146),
    (MERKLE_ROWS_MAX, 300, 771),
];
pub const FAULT_SHAPE: (usize, usize, usize) = (3, 228, 434);
const FAR_SHAPE: (usize, usize, usize) = (17, 3 << 20, 1 << 23);
const FAR_SKIP_LEVELS: usize = 5;
const FAR_HOST_BYTES: u64 = 4 << 30;
const FAR_DEVICE_BYTES: u64 = 8 << 30;
const FAR_BLOCKS: usize = 4;

pub struct Variant {
    pub label: &'static str,
    pub gpu: Gpu,
    pub tier: Tier,
}

static VARIANTS: OnceLock<Result<Vec<Variant>, String>> = OnceLock::new();
static IMAGES: OnceLock<Result<[Vec<u8>; cuda::FIELDS], String>> = OnceLock::new();

pub fn commit_bytes_min<F: Field>(gpu: &Gpu) -> Option<usize> {
    gpu.commit_bytes_min::<Blake3, F>(Cpu::detect().isa(), parallel::threads())
}

pub fn offered() -> bool {
    device().is_some_and(|gpu| commit_bytes_min::<Gf2_256>(gpu).is_some())
}

fn assemble(ptxas: &str, gpu: &Gpu, module: Module) -> Result<Vec<u8>, String> {
    let (major, minor) = gpu.commit_capability().ok_or("the gpu reports no compute capability")?;
    let process = if cfg!(target_family = "wasm") { 0 } else { std::process::id() };
    let stem = format!("zo0k-sim-{process}-{}", module.name());
    let directory = std::env::temp_dir();
    let (input, output) = (directory.join(format!("{stem}.ptx")), directory.join(format!("{stem}.cubin")));
    std::fs::write(&input, cuda::source(module)).map_err(|e| format!("{}: {e}", input.display()))?;
    let ran = Command::new(ptxas)
        .arg(format!("-arch=sm_{major}{minor}"))
        .arg("-o")
        .arg(&output)
        .arg(&input)
        .output();
    let image = std::fs::read(&output);
    let _ = (std::fs::remove_file(&input), std::fs::remove_file(&output));
    let ran = ran.map_err(|e| format!("cannot run {ptxas}: {e}"))?;
    ensure(ran.status.success(), || {
        format!(
            "{ptxas} assembles no {} module: {}",
            module.name(),
            String::from_utf8_lossy(&ran.stderr).trim()
        )
    })?;
    let image = image.map_err(|e| format!("{ptxas} writes no {} image: {e}", module.name()))?;
    assert!(!module.name().is_empty());
    ensure(!image.is_empty(), || format!("{ptxas} writes an empty {} image", module.name()))?;
    Ok(image)
}

pub fn proven(label: &'static str, gpu: Gpu, wanted: Option<Tier>) -> Result<Variant, String> {
    gpu.warm_commit::<Gf2_128>().map_err(|e| format!("{label}: warming gf2_128: {e}"))?;
    gpu.warm_commit::<Gf2_256>().map_err(|e| format!("{label}: warming gf2_256: {e}"))?;
    let tiers = (gpu.commit_tier::<Gf2_128>(), gpu.commit_tier::<Gf2_256>());
    let (Some(tier), Some(other)) = tiers else {
        return Err(format!("{label}: a warmed gpu has the tiers {tiers:?}"));
    };
    ensure(tier == other && wanted.is_none_or(|wanted| wanted == tier), || {
        format!("{label}: the gpu proves the tiers {tiers:?}, and {wanted:?} is wanted")
    })?;
    ensure(gpu.dispatches() > 0 && !gpu.is_retired(), || {
        format!("{label}: the self-test dispatches nothing")
    })?;
    Ok(Variant { label, gpu, tier })
}

pub fn fresh(label: &str) -> Result<Gpu, String> {
    Gpu::detect().ok_or_else(|| format!("{label}: the gpu is not detected again"))
}

pub fn equipped(label: &'static str, tier: Option<Tier>) -> Result<Gpu, String> {
    let gpu = fresh(label)?;
    match tier {
        None => {}
        Some(Tier::Soft) => gpu.commit_soft_only(),
        Some(Tier::Clmad) => {
            let images = IMAGES.get_or_init(|| {
                let ptxas = std::env::var(PTXAS_VARIABLE).map_err(|_| format!("no {PTXAS_VARIABLE}"))?;
                let image = |words: usize| assemble(&ptxas, &gpu, Module::Field { tier: Tier::Clmad, words });
                Ok([image(2)?, image(4)?])
            });
            let [narrow, wide] = images.as_ref().map_err(|reason| format!("{label}: {reason}"))?;
            gpu.load_commit_image::<Gf2_128>(narrow).map_err(|e| format!("{label}: {e}"))?;
            gpu.load_commit_image::<Gf2_256>(wide).map_err(|e| format!("{label}: {e}"))?;
        }
    }
    Ok(gpu)
}

fn build_variants() -> Result<Vec<Variant>, String> {
    if !offered() {
        return Ok(Vec::new());
    }
    let default = proven("the tier the driver takes", equipped("the tier the driver takes", None)?, None)?;
    let jit_takes_clmad = default.tier == Tier::Clmad;
    let mut variants = vec![default];
    if jit_takes_clmad {
        let label = "the forced soft tier";
        variants.push(proven(label, equipped(label, Some(Tier::Soft))?, Some(Tier::Soft))?);
    } else if std::env::var_os(PTXAS_VARIABLE).is_some() {
        let label = "the clmad tier through ptxas";
        variants.push(proven(label, equipped(label, Some(Tier::Clmad))?, Some(Tier::Clmad))?);
    }
    assert!(!variants.is_empty() && variants.len() <= cuda::TIERS);
    Ok(variants)
}

pub fn variants() -> Result<&'static [Variant], String> {
    match VARIANTS.get_or_init(build_variants) {
        Ok(variants) => Ok(variants),
        Err(reason) => Err(reason.clone()),
    }
}

pub fn describe() -> String {
    let Ok(variants) = variants() else {
        return "device commit fails".to_string();
    };
    if variants.is_empty() {
        return "no device commit".to_string();
    }
    let tiers: Vec<&str> = variants.iter().map(|variant| variant.tier.name()).collect();
    assert!(!tiers.is_empty());
    format!("device commit on the tiers {}", tiers.join(" and "))
}

pub fn fill<F: Field>(prng: &mut Prng, count: usize) -> Vec<F> {
    let mut bytes = [0u8; 32];
    let elements: Vec<F> = (0..count)
        .map(|_| {
            for word in bytes.as_chunks_mut::<8>().0 {
                *word = prng.next_u64().to_le_bytes();
            }
            F::from_bytes(&bytes[..F::BYTES]).expect("every string of the field length encodes an element")
        })
        .collect();
    assert_eq!(elements.len(), count);
    elements
}

fn split<'a, F: Field>(prng: &mut Prng, message: &'a [Vec<F>]) -> Vec<[&'a [F]; PARTS]> {
    assert!(!message.is_empty());
    let count = message[0].len();
    let (first, second) = (prng.below(count + 1), prng.below(count + 1));
    let (low, high) = (first.min(second), first.max(second));
    let parts: Vec<[&[F]; PARTS]> =
        message.iter().map(|row| [&row[..low], &row[low..high], &row[high..]]).collect();
    assert_eq!(parts.len(), message.len());
    parts
}

fn cpu_roots<F: Field>(cpu: &Cpu, code: &[Vec<F>], skip_levels: usize) -> Vec<Digest> {
    assert!(!code.is_empty() && skip_levels <= MERKLE_SKIP_MAX);
    let mut level = vec![[0u8; 32]; code[0].len()];
    let mut scratch = Vec::new();
    kernels::hash_rows::<Blake3, F>(cpu.isa(), cpu.profile(), code, 0, &mut scratch, &mut level);
    for _ in 0..skip_levels {
        let mut parents = vec![[0u8; 32]; level.len().div_ceil(2)];
        kernels::hash_nodes::<Blake3>(cpu.isa(), &level, &mut parents);
        level = parents;
    }
    assert_eq!(level.len(), code[0].len().div_ceil(1 << skip_levels));
    level
}

pub fn encoded<F: RsField>(
    variant: &Variant,
    cpu: &Cpu,
    prng: &mut Prng,
    (rows, count, len): (usize, usize, usize),
) -> Result<(DeviceRows, Vec<Vec<F>>), String> {
    let tag = format!("{}, {}: {rows} rows of {count} to {len}", variant.label, F::NAME);
    let message: Vec<Vec<F>> = (0..rows).map(|_| fill(prng, count)).collect();
    let parts = split(prng, &message);
    let expected = kernels::encode_batch(cpu.isa(), cpu.profile(), &parts, len);
    let layout = Layout::new(rows, count, len).ok_or_else(|| format!("{tag}: no layout"))?;
    let steps = plan::encode_steps(&layout, variant.tier.radix_max()).len() as u64;
    let before = variant.gpu.dispatches();
    let held = variant.gpu.encode_rows(&parts, len).map_err(|e| format!("{tag}: {e}"))?;
    let dispatches = variant.gpu.dispatches() - before;
    ensure(dispatches == steps && steps > 0, || format!("{tag}: {dispatches} dispatches for {steps} steps"))?;
    ensure(held.shape() == (rows, len), || {
        format!("{tag}: the device rows have the shape {:?}", held.shape())
    })?;
    let found = held.download::<F>().map_err(|e| format!("{tag}: {e}"))?;
    let differs = found.iter().zip(&expected).position(|(found, expected)| found != expected);
    ensure(found.len() == rows && differs.is_none(), || {
        let row = differs.unwrap_or(0);
        let at = found[row].iter().zip(&expected[row]).position(|(found, expected)| found != expected);
        format!("{tag}: the device codeword differs from the cpu in row {row} at {at:?}")
    })?;
    Ok((held, expected))
}

pub fn roots_agree<F: Field>(
    variant: &Variant,
    cpu: &Cpu,
    held: &DeviceRows,
    expected: &[Vec<F>],
    skip_levels: usize,
) -> Result<(), String> {
    let (rows, len) = held.shape();
    let tag = format!("{}, {}: {rows} rows of {len}, skip {skip_levels}", variant.label, F::NAME);
    let before = variant.gpu.dispatches();
    let found = held.block_roots::<Blake3>(skip_levels).map_err(|e| format!("{tag}: {e}"))?;
    let wanted = cpu_roots(cpu, expected, skip_levels);
    let differs = found.iter().zip(&wanted).position(|(found, wanted)| found != wanted);
    ensure(found.len() == wanted.len() && differs.is_none(), || {
        format!("{tag}: {} block roots for {}, and block {differs:?} differs", found.len(), wanted.len())
    })?;
    let chunks = plan::leaf_chunks(rows, F::BYTES);
    let launches = (1 + chunks.saturating_sub(1) + skip_levels) as u64;
    let dispatches = variant.gpu.dispatches() - before;
    ensure(dispatches == launches, || format!("{tag}: {dispatches} dispatches for {launches} launches"))?;
    if found.len() < 2 {
        return Ok(());
    }
    let leaves = cpu_roots(cpu, expected, 0);
    let (whole, pruned) = (MerkleTree::new::<Blake3>(cpu, leaves), MerkleTree::new::<Blake3>(cpu, found));
    ensure(whole.root() == pruned.root(), || format!("{tag}: the block roots lead to another merkle root"))
}

pub fn blocks_agree<F: Field>(
    variant: &Variant,
    held: &DeviceRows,
    expected: &[Vec<F>],
    (blocks, skip_levels): (&[usize], usize),
) -> Result<(), String> {
    let (rows, len) = held.shape();
    let tag = format!("{}, {}: {rows} rows of {len}, skip {skip_levels}", variant.label, F::NAME);
    let before = variant.gpu.dispatches();
    let found = held.read_blocks::<F>(blocks, skip_levels).map_err(|e| format!("{tag}: {e}"))?;
    ensure(found.len() == blocks.len(), || format!("{tag}: {} blocks for {}", found.len(), blocks.len()))?;
    for (&block, column_major) in blocks.iter().zip(&found) {
        let start = block << skip_levels;
        let end = ((block + 1) << skip_levels).min(len);
        let wanted: Vec<F> =
            (start..end).flat_map(|position| expected.iter().map(move |row| row[position])).collect();
        ensure(*column_major == wanted, || {
            format!("{tag}: block {block} holds {} elements that differ from the cpu", column_major.len())
        })?;
    }
    let dispatches = variant.gpu.dispatches() - before;
    ensure(dispatches == u64::from(!blocks.is_empty()), || {
        format!("{tag}: {dispatches} dispatches for a gather")
    })
}

fn block_lists(prng: &mut Prng, len: usize, skip_levels: usize) -> Vec<Vec<usize>> {
    let blocks = len.div_ceil(1 << skip_levels);
    let lists = vec![
        (0..blocks).collect(),
        vec![blocks - 1],
        prng.subset(blocks, 24),
        vec![blocks - 1, 0, blocks / 2, 0],
        Vec::new(),
    ];
    assert!(lists.iter().flatten().all(|&block| block < blocks));
    lists
}

fn shape_agrees<F: RsField>(
    variant: &Variant,
    cpu: &Cpu,
    prng: &mut Prng,
    shape: (usize, usize, usize),
    with_tree: bool,
) -> Result<(), String> {
    let (held, expected) = encoded::<F>(variant, cpu, prng, shape)?;
    if !with_tree {
        return Ok(());
    }
    for skip_levels in SKIPS {
        roots_agree(variant, cpu, &held, &expected, skip_levels)?;
        for blocks in block_lists(prng, shape.2, skip_levels) {
            blocks_agree(variant, &held, &expected, (&blocks, skip_levels))?;
        }
    }
    Ok(())
}

pub fn encode_matches_cpu() -> Result<(), String> {
    let cpu = Cpu::detect();
    let mut prng = Prng::new(0x5eed_6751);
    for variant in variants()? {
        for shape in ENCODE_SHAPES {
            shape_agrees::<Gf2_128>(variant, &cpu, &mut prng, shape, false)?;
            shape_agrees::<Gf2_256>(variant, &cpu, &mut prng, shape, false)?;
        }
    }
    Ok(())
}

fn invalid_calls(variant: &Variant) -> Result<(), String> {
    let mut prng = Prng::new(0x5eed_6753);
    let (held, _) = encoded::<Gf2_256>(variant, &Cpu::detect(), &mut prng, (2, 40, 100))?;
    let refused = [
        held.block_roots::<Keccak256>(0).err(),
        held.block_roots::<Blake3>(MERKLE_SKIP_MAX + 1).err(),
        held.read_blocks::<Gf2_128>(&[0], 0).err(),
        held.read_blocks::<Gf2_256>(&[100], 0).err(),
        held.read_blocks::<Gf2_256>(&[4], 5).err(),
        held.read_blocks::<Gf2_256>(&[0], MERKLE_SKIP_MAX + 1).err(),
        held.download::<Gf2_128>().err(),
    ];
    for (index, outcome) in refused.into_iter().enumerate() {
        ensure(matches!(outcome, Some(Error::InvalidInput(_))), || {
            format!("{}: the invalid call {index} on device rows gives {outcome:?}", variant.label)
        })?;
    }
    let row = uniforms::<Gf2_256>(&mut prng, 8);
    let (short, empty): (&[Gf2_256], &[Gf2_256]) = (&row[..1], &[]);
    let wide = vec![[&row[..]]; MERKLE_ROWS_MAX + 1];
    let shapes = [
        variant.gpu.encode_rows::<Gf2_256, 1>(&[], 16).err(),
        variant.gpu.encode_rows(&[[short]], 16).err(),
        variant.gpu.encode_rows(&[[empty]], 16).err(),
        variant.gpu.encode_rows(&[[&row[..]]], 7).err(),
        variant.gpu.encode_rows(&[[&row[..]], [&row[..7]]], 16).err(),
        variant.gpu.encode_rows(&[[&row[..]]], usize::MAX).err(),
        variant.gpu.encode_rows::<Gf2_256, 0>(&[[]], 16).err(),
        variant.gpu.encode_rows(&wide, 16).and_then(|held| held.block_roots::<Blake3>(0)).err(),
    ];
    for (index, outcome) in shapes.into_iter().enumerate() {
        ensure(matches!(outcome, Some(Error::InvalidInput(_))), || {
            format!("{}: the invalid encode {index} gives {outcome:?}", variant.label)
        })?;
    }
    ensure(!variant.gpu.is_retired(), || format!("{}: invalid calls retire the gpu", variant.label))
}

pub fn merkle_matches_cpu() -> Result<(), String> {
    let cpu = Cpu::detect();
    let mut prng = Prng::new(0x5eed_6752);
    for variant in variants()? {
        for shape in MERKLE_SHAPES {
            shape_agrees::<Gf2_128>(variant, &cpu, &mut prng, shape, true)?;
            shape_agrees::<Gf2_256>(variant, &cpu, &mut prng, shape, true)?;
        }
        invalid_calls(variant)?;
    }
    Ok(())
}

pub fn commit_refused(gpu: &Gpu, tag: &str) -> Result<(), String> {
    let row = [Gf2_256::ONE; 8];
    let minimums = [commit_bytes_min::<Gf2_128>(gpu), commit_bytes_min::<Gf2_256>(gpu)];
    let before = gpu.dispatches();
    let outcomes = [
        gpu.encode_rows(&[[&row[..]]], 16).err(),
        gpu.warm_commit::<Gf2_128>().err(),
        gpu.warm_commit::<Gf2_256>().err(),
    ];
    ensure(outcomes.iter().all(|outcome| matches!(outcome, Some(Error::Device(_)))), || {
        format!("{tag}: the device commit gives {outcomes:?}")
    })?;
    ensure(gpu.dispatches() == before, || format!("{tag}: a refused device commit dispatches"))?;
    ensure(minimums == [None; 2], || format!("{tag}: the device commit minimums are {minimums:?}"))
}

fn sequence(gpu: &Gpu, cpu: &Cpu, seed: u64) -> (Vec<Result<(), Error>>, bool) {
    let (rows, count, len) = FAULT_SHAPE;
    let mut prng = Prng::new(seed);
    let message: Vec<Vec<Gf2_256>> = (0..rows).map(|_| fill(&mut prng, count)).collect();
    let parts = split(&mut prng, &message);
    let expected = kernels::encode_batch(cpu.isa(), cpu.profile(), &parts, len);
    let held = match gpu.encode_rows(&parts, len) {
        Ok(held) => held,
        Err(error) => return (vec![Err(error)], true),
    };
    let roots = held.block_roots::<Blake3>(3);
    let blocks = held.read_blocks::<Gf2_256>(&[0, 54], 3);
    let code = held.download::<Gf2_256>();
    let agrees = roots.as_ref().is_ok_and(|roots| *roots == cpu_roots(cpu, &expected, 3))
        && code.as_ref().is_ok_and(|code| *code == expected);
    assert!(expected.len() == rows && expected[0].len() == len);
    (vec![Ok(()), roots.map(|_| ()), blocks.map(|_| ()), code.map(|_| ())], agrees)
}

fn fail_at(label: &'static str, tier: Option<Tier>, after: u64) -> Result<bool, String> {
    let tag = format!("{label}: a dispatch failure after {after}");
    let cpu = Cpu::detect();
    let variant = proven(label, equipped(label, tier)?, tier)?;
    let before = variant.gpu.dispatches();
    variant.gpu.inject(Fault::Fail { from_dispatch: before + after });
    let (outcomes, _) = sequence(&variant.gpu, &cpu, 0x5eed_6754);
    let dispatches = variant.gpu.dispatches() - before;
    let failed = outcomes.iter().position(|outcome| outcome.is_err());
    let Some(failed) = failed else {
        ensure(dispatches <= after && !variant.gpu.is_retired(), || {
            format!("{tag}: no call fails after {dispatches} dispatches")
        })?;
        return Ok(false);
    };
    let named = matches!(&outcomes[failed], Err(Error::Device(reason)) if reason == FAIL_CAUSE);
    ensure(named, || format!("{tag}: call {failed} gives {:?}", outcomes[failed]))?;
    let later = outcomes[failed..].iter().all(|outcome| matches!(outcome, Err(Error::Device(_))));
    ensure(later && dispatches == after && variant.gpu.is_retired(), || {
        format!(
            "{tag}: {dispatches} dispatches, retired {}, and the calls give {outcomes:?}",
            variant.gpu.is_retired()
        )
    })?;
    commit_refused(&variant.gpu, &tag)?;
    Ok(true)
}

fn fails_at_every_dispatch(label: &'static str, tier: Option<Tier>) -> Result<(), String> {
    let cpu = Cpu::detect();
    let healthy = proven(label, equipped(label, tier)?, tier)?;
    let before = healthy.gpu.dispatches();
    let (outcomes, agrees) = sequence(&healthy.gpu, &cpu, 0x5eed_6754);
    let total = healthy.gpu.dispatches() - before;
    ensure(agrees && outcomes.len() == 4 && outcomes.iter().all(Result::is_ok), || {
        format!("{label}: a healthy gpu gives {outcomes:?}, and the cpu agrees: {agrees}")
    })?;
    ensure(total >= 20, || format!("{label}: {total} dispatches in an encode, its roots and a gather"))?;
    for after in 0..total {
        let failed = fail_at(label, tier, after)?;
        ensure(failed, || format!("{label}: a failure after {after} of {total} dispatches fails no call"))?;
    }
    let failed = fail_at(label, tier, total)?;
    ensure(!failed, || format!("{label}: a failure after all {total} dispatches fails a call"))
}

fn poisoned_build_fails(label: &'static str, tier: Option<Tier>) -> Result<(), String> {
    let cpu = Cpu::detect();
    let named = |outcome: &Option<Error>| matches!(outcome, Some(Error::Device(reason)) if reason.contains(cuda::POISON_REPORT) && reason.contains(POISON_NAME));
    let poisoned = equipped(label, tier)?;
    poisoned.inject(Fault::Build);
    let row = [Gf2_128::ONE; 8];
    let outcomes =
        [poisoned.warm_commit::<Gf2_128>().err(), poisoned.encode_rows(&[[&row[..]]], 16).map(|_| ()).err()];
    ensure(outcomes.iter().all(named), || format!("{label}: a poisoned build gives {outcomes:?}"))?;
    ensure(poisoned.dispatches() == 0 && !poisoned.is_retired(), || {
        format!("{label}: a poisoned build dispatches {} times", poisoned.dispatches())
    })?;
    let healthy = proven(label, equipped(label, tier)?, tier)?;
    let mut prng = Prng::new(0x5eed_6755);
    let (held, _) = encoded::<Gf2_128>(&healthy, &cpu, &mut prng, (2, 40, 100))?;
    let before = healthy.gpu.dispatches();
    healthy.gpu.inject(Fault::Build);
    let outcomes = [
        held.block_roots::<Blake3>(3).err(),
        held.read_blocks::<Gf2_128>(&[1], 3).map(|_| ()).err(),
        healthy.gpu.encode_rows(&[[&row[..]]], 16).map(|_| ()).err(),
    ];
    ensure(outcomes.iter().all(named), || {
        format!("{label}: a built module that no longer builds gives {outcomes:?}")
    })?;
    ensure(healthy.gpu.dispatches() == before && !healthy.gpu.is_retired(), || {
        format!("{label}: a poisoned build dispatches or retires the gpu")
    })
}

fn corruption_is_caught(label: &'static str, tier: Option<Tier>) -> Result<(), String> {
    let cpu = Cpu::detect();
    let corrupted = equipped(label, tier)?;
    corrupted.inject(Fault::Corrupt);
    for round in 0..2 {
        let warm = [corrupted.warm_commit::<Gf2_128>(), corrupted.warm_commit::<Gf2_256>()];
        let named = warm
            .iter()
            .all(|warm| matches!(warm, Err(Error::Device(reason)) if reason.contains(cuda::SELF_TEST_FAILS)));
        ensure(named, || {
            format!("{label}: warm {round} of a gpu that corrupts its codeword gives {warm:?}")
        })?;
    }
    let minimum = commit_bytes_min::<Gf2_256>(&corrupted);
    ensure(
        minimum.is_none() && corrupted.commit_tier::<Gf2_256>().is_none() && !corrupted.is_retired(),
        || format!("{label}: a gpu that fails its self-test has the minimum {minimum:?}"),
    )?;
    commit_refused(&corrupted, label)?;
    let healthy = proven(label, equipped(label, tier)?, tier)?;
    healthy.gpu.inject(Fault::Corrupt);
    let mut prng = Prng::new(0x5eed_6756);
    let message: Vec<Vec<Gf2_256>> = vec![fill(&mut prng, 40), fill(&mut prng, 40)];
    let parts = split(&mut prng, &message);
    let expected = kernels::encode_batch(cpu.isa(), cpu.profile(), &parts, 100);
    let found = healthy.gpu.encode_rows(&parts, 100).and_then(|held| held.download::<Gf2_256>());
    let found = found.map_err(|e| format!("{label}: {e}"))?;
    let differing =
        found.iter().flatten().zip(expected.iter().flatten()).filter(|(found, expected)| found != expected);
    ensure(differing.count() == 1 && found[0][0] != expected[0][0], || {
        format!("{label}: a corrupted codeword does not differ from the cpu in its first element alone")
    })?;
    let whole = proven(label, equipped(label, tier)?, tier)?;
    whole.gpu.inject(Fault::CorruptRow);
    let found = whole.gpu.encode_rows(&parts, 100).and_then(|held| held.download::<Gf2_256>());
    let found = found.map_err(|e| format!("{label}: {e}"))?;
    assert!(found.len() == expected.len() && expected.len() == 2);
    let first_differs = found[0].iter().zip(&expected[0]).all(|(found, expected)| found != expected);
    ensure(first_differs && found[1] == expected[1] && !whole.gpu.is_retired(), || {
        format!(
            "{label}: a codeword with a corrupted row does not differ from the cpu in all of its first row alone"
        )
    })
}

fn host_bytes_free() -> Option<u64> {
    let number = |path: &str| std::fs::read_to_string(path).ok()?.trim().parse::<u64>().ok();
    let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = meminfo.lines().find(|line| line.starts_with("MemAvailable:"))?;
    let available = line.split_whitespace().nth(1)?.parse::<u64>().ok()?.checked_mul(1024)?;
    let old = (
        number("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
        number("/sys/fs/cgroup/memory/memory.usage_in_bytes"),
    );
    let new = (number("/sys/fs/cgroup/memory.max"), number("/sys/fs/cgroup/memory.current"));
    let mut free = available;
    for (limit, used) in [old, new] {
        if let (Some(limit), Some(used)) = (limit, used) {
            free = free.min(limit.saturating_sub(used));
        }
    }
    assert!(free <= available);
    Some(free)
}

fn far_row(row: usize) -> usize {
    let base = (row.count_ones() & 1) as usize;
    assert!(base < 2 && (row != 0 || base == 0));
    base
}

fn far_roomy(variant: &Variant) -> bool {
    variant.gpu.commit_memory_free().is_some_and(|bytes| bytes as u64 >= FAR_DEVICE_BYTES)
}

fn far_roots(cpu: &Cpu, encoded: &[Vec<Gf2_256>]) -> Vec<Digest> {
    let (rows, _, len) = FAR_SHAPE;
    assert!(encoded.len() == 2 && encoded.iter().all(|row| row.len() == len));
    let mut level = parallel::map_range(len, 1 << 10, |position| {
        merkle::leaf_digest::<Blake3, Gf2_256>(position, (0..rows).map(|row| encoded[far_row(row)][position]))
    });
    for _ in 0..FAR_SKIP_LEVELS {
        let mut parents = vec![[0u8; 32]; level.len().div_ceil(2)];
        kernels::hash_nodes::<Blake3>(cpu.isa(), &level, &mut parents);
        level = parents;
    }
    assert_eq!(level.len(), len.div_ceil(1 << FAR_SKIP_LEVELS));
    level
}

fn far_offsets(
    variant: &Variant,
    bases: &[Vec<Gf2_256>; 2],
    encoded: &[Vec<Gf2_256>],
    roots: &[Digest],
) -> Result<(), String> {
    let (rows, count, len) = FAR_SHAPE;
    let tag = format!("{}: {rows} rows of {count} to {len}, more than 4 GiB on the device", variant.label);
    if !far_roomy(variant) {
        return Ok(());
    }
    let parts: Vec<[&[Gf2_256]; 1]> = (0..rows).map(|row| [&bases[far_row(row)][..]]).collect();
    let held = variant.gpu.encode_rows(&parts, len).map_err(|e| format!("{tag}: {e}"))?;
    let found = held.block_roots::<Blake3>(FAR_SKIP_LEVELS).map_err(|e| format!("{tag}: {e}"))?;
    let differs = found.iter().zip(roots).position(|(found, wanted)| found != wanted);
    ensure(found.len() == roots.len() && differs.is_none(), || {
        format!("{tag}: {} block roots for {}, and block {differs:?} differs", found.len(), roots.len())
    })?;
    let last = roots.len() - 1;
    let blocks: [usize; FAR_BLOCKS] = [last, 0, last / 2, last - 1];
    assert!(encoded.len() == 2 && last >= 2);
    let read = held.read_blocks::<Gf2_256>(&blocks, FAR_SKIP_LEVELS).map_err(|e| format!("{tag}: {e}"))?;
    ensure(read.len() == blocks.len(), || format!("{tag}: {} blocks for {}", read.len(), blocks.len()))?;
    for (&block, column_major) in blocks.iter().zip(&read) {
        let positions = (block << FAR_SKIP_LEVELS)..((block + 1) << FAR_SKIP_LEVELS).min(len);
        let wanted: Vec<Gf2_256> = positions
            .flat_map(|position| (0..rows).map(move |row| encoded[far_row(row)][position]))
            .collect();
        ensure(*column_major == wanted, || {
            format!("{tag}: the gathered block {block} differs from the cpu")
        })?;
    }
    Ok(())
}

pub fn far_offsets_match_cpu() -> Result<(), String> {
    let (_, count, len) = FAR_SHAPE;
    const { assert!((FAR_SHAPE.0 as u64) * (FAR_SHAPE.2 as u64) * 32 > 1 << 32) };
    const { assert!((FAR_SHAPE.0 as u64 - 1) * (FAR_SHAPE.2 as u64) * 32 <= 1 << 32) };
    let known = variants()?;
    if !known.iter().any(far_roomy) || host_bytes_free().is_none_or(|bytes| bytes < FAR_HOST_BYTES) {
        return Ok(());
    }
    let cpu = Cpu::detect();
    let mut prng = Prng::new(0x5eed_6764);
    let bases: [Vec<Gf2_256>; 2] = [fill(&mut prng, count), fill(&mut prng, count)];
    let encoded = kernels::encode_batch(cpu.isa(), cpu.profile(), &[[&bases[0][..]], [&bases[1][..]]], len);
    let roots = far_roots(&cpu, &encoded);
    assert!(encoded.len() == 2 && encoded[0] != encoded[1]);
    for variant in known {
        far_offsets(variant, &bases, &encoded, &roots)?;
    }
    Ok(())
}

pub fn device_choice_names_its_reason() -> Result<(), String> {
    let names = ["NVIDIA GeForce RTX 4090", "NVIDIA RTX A6000", "NVIDIA GeForce RTX 4090"].map(String::from);
    let one = cuda::pick_device(&names, "NVIDIA RTX A6000");
    ensure(one == Ok(1), || format!("the one device of its name is chosen as {one:?}"))?;
    let absent = cuda::pick_device(&names, "Tesla T4");
    let named = matches!(&absent, Err(reason)
        if reason.starts_with("no cuda device is named \"Tesla T4\"") && reason.contains("NVIDIA RTX A6000"));
    ensure(named, || format!("a name that no cuda device has gives {absent:?}"))?;
    let twice = cuda::pick_device(&names, "NVIDIA GeForce RTX 4090");
    let named = matches!(&twice, Err(reason)
        if reason.starts_with("2 cuda devices are named \"NVIDIA GeForce RTX 4090\""));
    ensure(named, || format!("a name that two cuda devices have gives {twice:?}"))?;
    let (none, unnamed) = (cuda::pick_device(&[], "NVIDIA RTX A6000"), cuda::pick_device(&names, ""));
    assert!(names.len() == 3 && names[0] == names[2]);
    ensure(none.is_err() && unnamed.is_err() && none != absent, || {
        format!("a machine without a cuda device gives {none:?}, and an empty name {unnamed:?}")
    })
}

pub fn faults_are_refused() -> Result<(), String> {
    let tiers: Vec<(&'static str, Option<Tier>)> =
        variants()?.iter().map(|variant| (variant.label, Some(variant.tier))).collect();
    for (index, (label, tier)) in tiers.into_iter().enumerate() {
        let tier = tier.filter(|_| index > 0);
        fails_at_every_dispatch(label, tier)?;
        poisoned_build_fails(label, tier)?;
        corruption_is_caught(label, tier)?;
    }
    Ok(())
}

pub fn lost_device_stage() -> Result<(), String> {
    let label = "a lost cuda device";
    if !offered() {
        return Ok(());
    }
    let cpu = Cpu::detect();
    let (lost, other) = (proven(label, fresh(label)?, None)?, proven(label, fresh(label)?, None)?);
    let before = lost.gpu.dispatches();
    lost.gpu.inject(Fault::Lose { from_dispatch: before + 1 });
    let (outcomes, _) = sequence(&lost.gpu, &cpu, 0x5eed_6757);
    let named = matches!(&outcomes[..], [Err(Error::Device(reason))] if reason.contains(LOST_CAUSE));
    let dispatches = lost.gpu.dispatches() - before;
    ensure(named && dispatches == 1 && lost.gpu.is_retired(), || {
        format!(
            "{label}: {dispatches} dispatches, retired {}, and the encode gives {outcomes:?}",
            lost.gpu.is_retired()
        )
    })?;
    commit_refused(&lost.gpu, label)?;
    ensure(!other.gpu.is_retired(), || format!("{label}: the loss retires another gpu"))?;
    commit_refused(&other.gpu, "a gpu next to a lost cuda device")?;
    let next = fresh(label)?;
    commit_refused(&next, "a gpu detected after the loss of the cuda device")
}

fn random_shape(prng: &mut Prng) -> (usize, usize, usize) {
    let rows = prng.range(1, 40);
    let half = 1usize << prng.range(1, 11);
    let (count, len) = match prng.below(8) {
        0 => (half, prng.range(half + 1, 8 * half)),
        1 => (half + 1, prng.range(half + 1, 8 * half + 8)),
        2 => (2 * half - 1, prng.range(2 * half - 1, 16 * half)),
        3 => (2 * half, 2 * half),
        4 => (prng.range(2, 3000), 0),
        _ => (prng.range(2, 300), 0),
    };
    let longer = prng.range(count + 1, 8 * count);
    let len = if len == 0 { prng.pick(&[count, count + 1, longer]) } else { len };
    assert!(rows >= 1 && count >= 2 && len >= count && len <= 8 * count + 8);
    (rows, count, len)
}

fn random_commit<F: RsField>(cpu: &Cpu, prng: &mut Prng) -> Result<(), String> {
    let shape = random_shape(prng);
    let skip_levels = prng.pick(&SKIPS);
    let seed = prng.next_u64();
    let variants = variants()?;
    if variants.is_empty() {
        return Ok(());
    }
    let mut prng = Prng::new(seed);
    let variant = &variants[prng.below(variants.len())];
    let (held, expected) = encoded::<F>(variant, cpu, &mut prng, shape)?;
    roots_agree(variant, cpu, &held, &expected, skip_levels)?;
    let blocks = prng.subset(shape.2.div_ceil(1 << skip_levels), 12);
    blocks_agree(variant, &held, &expected, (&blocks, skip_levels))
}

fn random_schedule(cpu: &Cpu, prng: &mut Prng) -> Result<(), String> {
    let rows = prng.range(1, 2);
    let count = prng.range(2, 200);
    let longer = prng.range(count + 1, 4 * count);
    let len = prng.pick(&[count, count + 1, longer]);
    if prng.chance(50) {
        model::shape_agrees::<Gf2_128>(prng, cpu.profile(), (rows, count, len))
    } else {
        model::shape_agrees::<Gf2_256>(prng, cpu.profile(), (rows, count, len))
    }
}

pub fn scenario(ctx: &mut Ctx) -> Result<(), Failure> {
    let cpu = ctx.cpu;
    ctx.check("gpu_commit_schedule", |prng| random_schedule(&cpu, prng))?;
    if ctx.prng.chance(50) {
        ctx.check("gpu_commit_gf2_128", |prng| random_commit::<Gf2_128>(&cpu, prng))
    } else {
        ctx.check("gpu_commit_gf2_256", |prng| random_commit::<Gf2_256>(&cpu, prng))
    }
}
