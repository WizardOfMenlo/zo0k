use crate::fields::uniforms;
use crate::gpu_commit::{
    FAIL_CAUSE, FAULT_SHAPE, LOST_CAUSE, Variant, blocks_agree, commit_refused, encoded, fresh, offered,
    proven, roots_agree, variants,
};
use crate::gpu_mains::{armed, cpu_fold, cpu_partials, tile, weights};
use crate::gpu_power::{cpu_sums, random_rows};
use crate::prng::Prng;
use crate::report::{ensure, guarded, run_self};
use std::process::ExitCode;
use zo0k::arch::kernels;
use zo0k::gpu::cuda::Tier;
use zo0k::gpu::cuda::plan::{self, Layout, Mains};
use zo0k::gpu::{DeviceRows, Fault, QueuedRows};
use zo0k::{Blake3, Cpu, Error, Gf2_128, Gf2_256, Gpu, RsField};

const PARTS: usize = 3;
const AFTER_LEN: usize = 1;
const STEP_SHAPE: (usize, u32, usize) = (5, 10, 2);
const DROP_SHAPE: (usize, u32, usize) = (6, 17, 1 << 16);
const DROP_BYTES_MIN: usize = 4 << 20;
const SKIP_LEVELS: usize = 3;
const KEEP_REQUESTS: u64 = 2;
const POWER_ROWS: usize = 9;
const POWER_LOG: u32 = 10;
const OTHER_SESSIONS: u64 = 7;
const OTHER_BLOCKS: [usize; 2] = [0, 54];
const LOST_CHILD: &str = "--gpu-lost-queued";
const LOST_DONE: &str = "gpu-lost-queued: done after ";

struct Kept<F> {
    message: Vec<Vec<F>>,
    rows: usize,
    len: usize,
    before_len: usize,
    code_len: usize,
}

impl<F: RsField> Kept<F> {
    fn new(prng: &mut Prng, (rows, log, before_len): (usize, u32, usize)) -> Self {
        let len = 1usize << log;
        let count = before_len + len + AFTER_LEN;
        let message: Vec<Vec<F>> = (0..rows + 1).map(|_| uniforms(prng, count)).collect();
        assert!(rows >= 1 && message.len() == rows + 1);
        Self { message, rows, len, before_len, code_len: 4 * count - 1 }
    }

    fn parts(&self) -> Vec<[&[F]; PARTS]> {
        let (start, end) = (self.before_len, self.before_len + self.len);
        let parts: Vec<[&[F]; PARTS]> =
            self.message.iter().map(|row| [&row[..start], &row[start..end], &row[end..]]).collect();
        assert!(parts.len() == self.rows + 1 && parts[0][1].len() == self.len);
        parts
    }

    fn main(&self) -> Vec<F> {
        let (start, end) = (self.before_len, self.before_len + self.len);
        let main: Vec<F> =
            self.message[..self.rows].iter().flat_map(|row| row[start..end].iter().copied()).collect();
        assert_eq!(main.len(), self.rows * self.len);
        main
    }

    fn layout(&self) -> Result<Layout, String> {
        let count = self.before_len + self.len + AFTER_LEN;
        assert!(count == self.message[0].len() && self.code_len >= count);
        Layout::new(self.rows + 1, count, self.code_len).ok_or_else(|| "the kept rows have no layout".into())
    }

    fn work(&self, tier: Tier) -> Result<(u64, u64), String> {
        let layout = self.layout()?;
        let steps = plan::encode_steps(&layout, tier.radix_max()).len() as u64;
        let asked = 2 + u64::from(layout.quotient_block > 0) + KEEP_REQUESTS;
        assert!(steps >= 1 && asked >= 4);
        Ok((steps, asked))
    }

    fn device_bytes(&self) -> Result<[usize; 3], String> {
        let layout = self.layout()?;
        let mains = Mains::new(self.rows, self.len).ok_or("the kept rows have no plan")?;
        let bytes = [layout.rows * layout.region, layout.rows * layout.quotient_block, mains.elements()]
            .map(|elements| elements * F::BYTES);
        assert!(bytes[0] >= bytes[1] && bytes[0] >= self.rows * self.len * F::BYTES);
        Ok(bytes)
    }

    fn queue(&self, gpu: &Gpu, keeping: bool) -> zo0k::Result<QueuedRows> {
        assert!(self.rows >= 1 && self.len.is_power_of_two());
        gpu.queue_rows(&self.parts(), self.code_len, keeping.then_some((1, self.rows)))
    }
}

fn counts(gpu: &Gpu) -> [u64; 4] {
    [gpu.dispatches(), gpu.memory_requests(), gpu.crossings(), gpu.marks()]
}

fn since(gpu: &Gpu, before: [u64; 4]) -> [u64; 4] {
    let now = counts(gpu);
    assert!(now.iter().zip(&before).all(|(now, before)| now >= before));
    [now[0] - before[0], now[1] - before[1], now[2] - before[2], now[3] - before[3]]
}

fn others_use_the_device<F: RsField>(variant: &Variant, cpu: &Cpu, prng: &mut Prng) -> Result<(), String> {
    let tag = format!("{}, {}: beside a commit that is between its steps", variant.label, F::NAME);
    let rows = random_rows::<F>(prng, POWER_ROWS);
    let sums = cpu_sums(&Cpu::portable(), &rows, 1 << POWER_LOG);
    let pairs: Vec<(F, F)> = rows.iter().map(|row| (row.scale, row.base)).collect();
    let found =
        variant.gpu.power_rows(&pairs, sums.len()).map_err(|e| format!("{tag}: the power rows give {e}"))?;
    ensure(found == sums, || format!("{tag}: the power rows differ from the cpu's"))?;
    let (held, expected) = encoded::<F>(variant, cpu, prng, FAULT_SHAPE)?;
    roots_agree(variant, cpu, &held, &expected, SKIP_LEVELS)?;
    blocks_agree(variant, &held, &expected, (&OTHER_BLOCKS, SKIP_LEVELS))?;
    drop(held);
    assert!(pairs.len() == POWER_ROWS && expected.len() == FAULT_SHAPE.0);
    ensure(variant.gpu.commit_memory_free().is_some(), || format!("{tag}: the device reports no free memory"))
}

fn kept_agrees<F: RsField>(
    variant: &Variant,
    prng: &mut Prng,
    kept: &Kept<F>,
    held: &DeviceRows,
) -> Result<(), String> {
    let tag = format!("{}, {}: the rows of a commit in two steps", variant.label, F::NAME);
    let cpu = Cpu::detect();
    let expected = kernels::encode_batch(cpu.isa(), cpu.profile(), &kept.parts(), kept.code_len);
    let found = held.download::<F>().map_err(|e| format!("{tag}: {e}"))?;
    ensure(found == expected, || format!("{tag}: the device codeword differs from the cpu"))?;
    roots_agree(variant, &cpu, held, &expected, SKIP_LEVELS)?;
    let last = kept.code_len.div_ceil(1 << SKIP_LEVELS) - 1;
    blocks_agree(variant, held, &expected, (&[last, 0], SKIP_LEVELS))?;
    if held.kept_main().is_none() {
        return Ok(());
    }
    let (main, weights) = (kept.main(), weights::<F>(prng, kept.rows));
    let folded = held.fold_rows(&weights).map_err(|e| format!("{tag}: {e}"))?;
    ensure(folded == cpu_fold(&main, &weights, kept.len), || {
        format!("{tag}: the folded rows of the copy differ from the cpu")
    })?;
    let lo = tile::<F>(prng, kept.len.trailing_zeros());
    let mains = Mains::new(kept.rows, kept.len).ok_or_else(|| format!("{tag}: no plan"))?;
    let piece = mains.piece(lo.len()).ok_or_else(|| format!("{tag}: no piece"))?;
    let dots = held.row_dots(&lo).map_err(|e| format!("{tag}: {e}"))?;
    ensure(dots == cpu_partials(&main, &lo, kept.len, piece), || {
        format!("{tag}: the dots of the copy differ from the cpu")
    })
}

fn steps_agree<F: RsField>(variant: &Variant, prng: &mut Prng) -> Result<(), String> {
    let (cpu, gpu) = (Cpu::detect(), &variant.gpu);
    let tag = format!("{}, {}: a commit in two steps", variant.label, F::NAME);
    let kept = Kept::<F>::new(prng, STEP_SHAPE);
    let (steps, asked) = kept.work(variant.tier)?;
    let before = counts(gpu);
    let queued = kept.queue(gpu, true).map_err(|e| format!("{tag}: step one gives {e}"))?;
    let first = since(gpu, before);
    let shaped = queued.shape() == (kept.rows + 1, kept.code_len);
    ensure(first == [steps, asked, 0, 0] && gpu.queued_commits() == 1 && shaped, || {
        format!(
            "{tag}: step one takes {first:?} dispatches, memory requests, sessions of others and marks, and {steps} and {asked} are expected; {} commits are between their steps",
            gpu.queued_commits()
        )
    })?;
    ensure(queued.kept_main() == Some((kept.rows, kept.len)), || {
        format!("{tag}: step one keeps the rows {:?}", queued.kept_main())
    })?;
    others_use_the_device::<F>(variant, &cpu, prng)?;
    let ran = queued.marks_with(|| kept.rows);
    let beside = since(gpu, before);
    ensure(
        ran == Some(kept.rows) && beside[2..] == [OTHER_SESSIONS, 1] && gpu.queued_commits() == 1,
        || {
            format!(
                "{tag}: between the steps the marks give {ran:?}, and {} sessions of others and {} marks are counted",
                beside[2], beside[3]
            )
        },
    )?;
    let middle = counts(gpu);
    let held = queued.finish().map_err(|e| format!("{tag}: step two gives {e}"))?;
    ensure(counts(gpu) == middle && gpu.queued_commits() == 0 && !gpu.is_retired(), || {
        format!(
            "{tag}: step two moves the dispatches, memory requests, sessions of others and marks from {middle:?} to {:?}",
            counts(gpu)
        )
    })?;
    kept_agrees(variant, prng, &kept, &held)
}

fn bare_steps_agree<F: RsField>(variant: &Variant, prng: &mut Prng) -> Result<(), String> {
    let gpu = &variant.gpu;
    let tag = format!("{}, {}: a commit in two steps that keeps no rows", variant.label, F::NAME);
    let kept = Kept::<F>::new(prng, STEP_SHAPE);
    let before = counts(gpu);
    let queued = kept.queue(gpu, false).map_err(|e| format!("{tag}: step one gives {e}"))?;
    let mut ran = false;
    let marks = queued.marks_with(|| ran = true);
    let beside = since(gpu, before);
    ensure(marks.is_none() && !ran && beside[2..] == [0, 0] && queued.kept_main().is_none(), || {
        format!("{tag}: the marks run: {ran}, and {} marks are counted", beside[3])
    })?;
    let held = queued.finish().map_err(|e| format!("{tag}: step two gives {e}"))?;
    assert!(held.shape() == (kept.rows + 1, kept.code_len));
    kept_agrees(variant, prng, &kept, &held)
}

fn refusal_waits_for_the_roots<F: RsField>(variant: &Variant, prng: &mut Prng) -> Result<(), String> {
    let gpu = &variant.gpu;
    let tag = format!("{}, {}: no device memory between the steps of a commit", variant.label, F::NAME);
    let kept = Kept::<F>::new(prng, STEP_SHAPE);
    let queued = kept.queue(gpu, true).map_err(|e| format!("{tag}: step one gives {e}"))?;
    let before = gpu.memory_requests();
    gpu.inject(Fault::Refuse { from_request: before });
    let held = queued.finish();
    let asked = gpu.memory_requests() - before;
    let roots =
        held.as_ref().ok().map(|held| held.block_roots::<Blake3>(SKIP_LEVELS).map(|roots| roots.len()));
    gpu.inject(Fault::Refuse { from_request: u64::MAX });
    let held = held.map_err(|e| format!("{tag}: step two gives {e}"))?;
    ensure(asked == 0 && matches!(roots, Some(Err(Error::Device(_)))) && !gpu.is_retired(), || {
        format!(
            "{tag}: step two asks for memory {asked} times, the block roots give {roots:?}, retired {}",
            gpu.is_retired()
        )
    })?;
    kept_agrees(variant, prng, &kept, &held)
}

pub fn two_steps_match_cpu() -> Result<(), String> {
    let mut prng = Prng::new(0x5eed_6790);
    for variant in variants()? {
        steps_agree::<Gf2_128>(variant, &mut prng)?;
        steps_agree::<Gf2_256>(variant, &mut prng)?;
        bare_steps_agree::<Gf2_128>(variant, &mut prng)?;
        bare_steps_agree::<Gf2_256>(variant, &mut prng)?;
        refusal_waits_for_the_roots::<Gf2_128>(variant, &mut prng)?;
        refusal_waits_for_the_roots::<Gf2_256>(variant, &mut prng)?;
    }
    Ok(())
}

fn drop_frees<F: RsField>(variant: &Variant, prng: &mut Prng, keeping: bool) -> Result<(), String> {
    let (cpu, gpu) = (Cpu::detect(), &variant.gpu);
    let tag =
        format!("{}, {}: a commit dropped between its steps, kept rows: {keeping}", variant.label, F::NAME);
    let kept = Kept::<F>::new(prng, DROP_SHAPE);
    let [code, quotient, copy] = kept.device_bytes()?;
    ensure(quotient >= DROP_BYTES_MIN && copy >= DROP_BYTES_MIN, || {
        format!("{tag}: the device holds {code}, {quotient} and {copy} bytes")
    })?;
    let bytes = code + quotient + if keeping { copy } else { 0 };
    let free = || gpu.commit_memory_free().ok_or_else(|| format!("{tag}: the device reports no free memory"));
    let before = free()?;
    let queued = kept.queue(gpu, keeping).map_err(|e| format!("{tag}: step one gives {e}"))?;
    let (between, pending) = (free()?, gpu.queued_commits());
    drop(queued);
    let after = free()?;
    let returned = between + bytes <= before && after == before;
    ensure(returned && pending == 1 && gpu.queued_commits() == 0 && !gpu.is_retired(), || {
        format!(
            "{tag}: {before} bytes are free before step one, {between} after it and {after} once the commit is dropped; it holds {bytes} bytes, and {pending} and {} commits are between their steps",
            gpu.queued_commits()
        )
    })?;
    let (held, expected) = encoded::<F>(variant, &cpu, prng, FAULT_SHAPE)?;
    roots_agree(variant, &cpu, &held, &expected, SKIP_LEVELS)
}

fn last_handle_drops<F: RsField>(
    label: &'static str,
    tier: Option<Tier>,
    prng: &mut Prng,
) -> Result<(), String> {
    let cpu = Cpu::detect();
    let tag = format!("{label}, {}: a commit dropped between its steps after every other handle", F::NAME);
    let (owner, other) = (armed(label, tier)?, armed(label, tier)?);
    let kept = Kept::<F>::new(prng, DROP_SHAPE);
    let free = other.gpu.commit_memory_free();
    let queued = kept.queue(&owner.gpu, true).map_err(|e| format!("{tag}: step one gives {e}"))?;
    drop(owner);
    let pending = other.gpu.commit_memory_free();
    drop(queued);
    let after = other.gpu.commit_memory_free();
    ensure(free.is_some() && pending.is_some() && pending < free && after == free, || {
        format!(
            "{tag}: {free:?} bytes of the device are free before the commit, {pending:?} while it is pending and {after:?} once it is dropped"
        )
    })?;
    let (held, expected) = encoded::<F>(&other, &cpu, prng, FAULT_SHAPE)?;
    roots_agree(&other, &cpu, &held, &expected, SKIP_LEVELS)
}

pub fn dropped_step_frees_the_device() -> Result<(), String> {
    let mut prng = Prng::new(0x5eed_6791);
    for variant in variants()? {
        drop_frees::<Gf2_256>(variant, &mut prng, true)?;
        drop_frees::<Gf2_128>(variant, &mut prng, true)?;
        drop_frees::<Gf2_128>(variant, &mut prng, false)?;
    }
    let tiers: Vec<(&'static str, Option<Tier>)> =
        variants()?.iter().map(|variant| (variant.label, Some(variant.tier))).collect();
    for (index, (label, tier)) in tiers.into_iter().enumerate() {
        last_handle_drops::<Gf2_256>(label, tier.filter(|_| index > 0), &mut prng)?;
    }
    Ok(())
}

fn launch_fails_between<F: RsField>(
    label: &'static str,
    tier: Option<Tier>,
    prng: &mut Prng,
) -> Result<(), String> {
    let cpu = Cpu::detect();
    let tag = format!("{label}, {}: a launch of another user fails between the steps of a commit", F::NAME);
    let (failing, other) = (armed(label, tier)?, armed(label, tier)?);
    let kept = Kept::<F>::new(prng, DROP_SHAPE);
    let free = other.gpu.commit_memory_free();
    let queued = kept.queue(&failing.gpu, true).map_err(|e| format!("{tag}: step one gives {e}"))?;
    let before = failing.gpu.dispatches();
    failing.gpu.inject(Fault::Fail { from_dispatch: before });
    let powers = failing.gpu.power_rows(&[(F::ONE, F::ONE)], 1 << POWER_LOG).map(|sums| sums.len());
    let named = matches!(&powers, Err(Error::Device(reason)) if reason == FAIL_CAUSE);
    let second = queued.finish().map(|held| held.shape());
    let refused = matches!(&second, Err(Error::Device(_))) && failing.gpu.is_retired();
    ensure(
        named && refused && failing.gpu.dispatches() == before && failing.gpu.queued_commits() == 0,
        || {
            format!(
                "{tag}: the launch gives {powers:?} and step two {second:?}, retired {}, {} dispatches",
                failing.gpu.is_retired(),
                failing.gpu.dispatches() - before
            )
        },
    )?;
    let after = other.gpu.commit_memory_free();
    ensure(free.is_some() && after == free, || {
        format!("{tag}: {free:?} bytes of the device are free before the commit and {after:?} after it")
    })?;
    commit_refused(&failing.gpu, &tag)?;
    let (held, expected) = encoded::<F>(&other, &cpu, prng, FAULT_SHAPE)?;
    roots_agree(&other, &cpu, &held, &expected, SKIP_LEVELS)
}

fn lost_between_stage() -> Result<u64, String> {
    let label = "a device that is lost between the steps of a commit";
    if !offered() {
        return Err("this process offers no device commit".into());
    }
    let (lost, other) = (proven(label, fresh(label)?, None)?, proven(label, fresh(label)?, None)?);
    let kept = Kept::<Gf2_256>::new(&mut Prng::new(0x5eed_6793), STEP_SHAPE);
    let (steps, _) = kept.work(lost.tier)?;
    let before = lost.gpu.dispatches();
    let queued = kept.queue(&lost.gpu, true).map_err(|e| format!("{label}: step one gives {e}"))?;
    let launched = lost.gpu.dispatches();
    lost.gpu.inject(Fault::Lose { from_dispatch: launched });
    let second = queued.finish().map(|held| held.shape());
    let named = matches!(&second, Err(Error::Device(reason)) if reason.contains(LOST_CAUSE));
    let counted = launched - before == steps && lost.gpu.dispatches() == launched;
    ensure(named && counted && lost.gpu.is_retired() && lost.gpu.queued_commits() == 0, || {
        format!(
            "{label}: step two gives {second:?} after {} of {steps} launches, retired {}",
            lost.gpu.dispatches() - before,
            lost.gpu.is_retired()
        )
    })?;
    commit_refused(&lost.gpu, label)?;
    ensure(!other.gpu.is_retired(), || format!("{label}: the loss retires another gpu"))?;
    commit_refused(&other.gpu, "a gpu next to a device that is lost between the steps of a commit")?;
    Ok(steps)
}

pub fn lost_between_child() -> ExitCode {
    assert!(LOST_DONE.ends_with(' ') && LOST_CHILD.starts_with("--"));
    match guarded(lost_between_stage) {
        Ok(steps) => {
            println!("{LOST_DONE}{steps}");
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("gpu-lost-queued: {error}");
            ExitCode::FAILURE
        }
    }
}

pub fn failures_between_steps_fall_back() -> Result<(), String> {
    let tiers: Vec<(&'static str, Option<Tier>)> =
        variants()?.iter().map(|variant| (variant.label, Some(variant.tier))).collect();
    if tiers.is_empty() {
        return Ok(());
    }
    let mut prng = Prng::new(0x5eed_6792);
    for (index, (label, tier)) in tiers.into_iter().enumerate() {
        let tier = tier.filter(|_| index > 0);
        launch_fails_between::<Gf2_256>(label, tier, &mut prng)?;
        launch_fails_between::<Gf2_128>(label, tier, &mut prng)?;
    }
    let output = run_self(&[LOST_CHILD])?;
    let printed = String::from_utf8_lossy(&output.stdout).trim().to_string();
    let complaint = String::from_utf8_lossy(&output.stderr).trim().replace('\n', " ");
    let launches = printed.strip_prefix(LOST_DONE).and_then(|count| count.parse::<u64>().ok());
    ensure(output.status.success() && launches.is_some_and(|launches| launches >= 1), || {
        format!(
            "a process that loses its gpu between the steps of a commit ends with {} after printing {printed:?}: {complaint}",
            output.status
        )
    })
}
