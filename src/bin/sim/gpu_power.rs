use crate::fields::{from_limbs, limbs, uniform};
use crate::gpu_commit::{Variant, equipped, proven, variants};
use crate::prng::Prng;
use crate::report::{Ctx, Failure, ensure};
use zo0k::claim::{self, MainCoefficients, PowerRow};
use zo0k::gpu::cuda::plan::{self, Powers};
use zo0k::gpu::cuda::{self, Tier};
use zo0k::gpu::{Fault, limits};
use zo0k::{Cpu, Error, Field, Gf2_128, Gf2_256, Gpu, parallel};

const CHECK_LOGS: [u32; 6] = [0, 1, 2, 5, 9, 14];
const CHECK_ROWS: usize = 7;
const CHECK_SAMPLES: usize = 4;
const MODEL_SHAPES: [(usize, u32); 9] =
    [(1, 0), (1, 1), (3, 4), (5, 5), (2, 6), (81, 9), (9, 13), (4, 14), (3, 15)];
const MODEL_FAR_LOG: u32 = 22;
const DEVICE_SHAPES: [(usize, u32); 14] = [
    (1, 0),
    (1, 1),
    (2, 1),
    (81, 3),
    (3, 5),
    (81, 6),
    (1, 13),
    (81, 13),
    (5, 14),
    (300, 10),
    (81, 16),
    (1, 20),
    (81, 20),
    (2, 22),
];
const DEVICE_LOG_MAX_WIDE: u32 = 20;
const SEAM_TERMS: [usize; 5] = [usize::MAX, 1 << 24, 1 << 10, 1 << 12, 0];
const FAIL_CAUSE: &str = "an injected fault fails the gpu dispatch";
const POWER_REQUESTS: u64 = 3;
const RANDOM_LOG_BOUND: usize = 16;

fn base_field<F: Field>(prng: &mut Prng) -> F {
    let (low, _) = limbs(uniform::<F>(prng));
    from_limbs::<F>(low, 0)
}

pub fn random_rows<F: Field>(prng: &mut Prng, count: usize) -> Vec<PowerRow<F>> {
    let rows: Vec<PowerRow<F>> = (0..count)
        .map(|index| {
            let scale = if prng.chance(8) { F::ZERO } else { uniform(prng) };
            let base = match prng.below(10) {
                0 => F::ZERO,
                1 => F::ONE,
                2 => uniform(prng),
                _ if index == 0 => uniform(prng),
                _ => base_field(prng),
            };
            PowerRow { scale, base }
        })
        .collect();
    assert_eq!(rows.len(), count);
    rows
}

fn fixed_rows<F: Field>(prng: &mut Prng, count: usize) -> Vec<PowerRow<F>> {
    let mut rows = random_rows::<F>(prng, count);
    let specials = [(F::ONE, F::ZERO), (F::ONE, F::ONE), (F::ZERO, uniform(prng)), (uniform(prng), F::ZERO)];
    if count >= 2 * specials.len() {
        for (row, (scale, base)) in rows[1..].iter_mut().zip(specials) {
            *row = PowerRow { scale, base };
        }
        rows[count - 1] = rows[count - 2];
    }
    assert_eq!(rows.len(), count);
    rows
}

pub fn cpu_sums<F: Field>(cpu: &Cpu, rows: &[PowerRow<F>], len: usize) -> Vec<F> {
    assert!(len >= 1);
    let mut sums = vec![F::ZERO; len];
    sums.add_power_rows(cpu, rows);
    assert_eq!(sums.len(), len);
    sums
}

fn pairs<F: Field>(rows: &[PowerRow<F>]) -> Vec<(F, F)> {
    rows.iter().map(|row| (row.scale, row.base)).collect()
}

fn check_holds<F: Field>(cpu: &Cpu, prng: &mut Prng, rows: &[PowerRow<F>], log: u32) -> Result<(), String> {
    let len = 1usize << log;
    let tag = format!("{}: the host check of {} power rows of {len}", F::NAME, rows.len());
    let mut sums = cpu_sums(cpu, rows, len);
    let point = claim::power_rows_point(rows, len);
    ensure(point != F::ZERO && point != F::ONE && point == claim::power_rows_point(rows, len), || {
        format!("{tag}: the point is {point:?}")
    })?;
    ensure(claim::power_rows_agree(cpu, rows, &sums), || format!("{tag} rejects the sums of the cpu"))?;
    let samples = (0..CHECK_SAMPLES).map(|_| prng.below(len));
    let positions: Vec<usize> = [0, len - 1, len / 2].into_iter().chain(samples).collect();
    for position in positions {
        let kept = sums[position];
        for wrong in [kept + F::ONE, kept + uniform::<F>(prng) + F::ONE, uniform(prng)] {
            sums[position] = wrong;
            ensure(wrong == kept || !claim::power_rows_agree(cpu, rows, &sums), || {
                format!("{tag} accepts a wrong element at {position}")
            })?;
        }
        sums[position] = kept;
    }
    let mut other = rows.to_vec();
    other[0].scale += F::ONE;
    ensure(claim::power_rows_point(&other, len) != point, || {
        format!("{tag}: other rows give the same point")
    })?;
    ensure(!claim::power_rows_agree(cpu, &other, &sums), || format!("{tag} accepts the sums of other rows"))
}

pub fn host_check_catches_a_wrong_element() -> Result<(), String> {
    let cpu = Cpu::detect();
    let mut prng = Prng::new(0x5eed_6770);
    for log in CHECK_LOGS {
        for count in [1, CHECK_ROWS, 81] {
            let rows = fixed_rows::<Gf2_128>(&mut prng, count);
            check_holds(&cpu, &mut prng, &rows, log)?;
            let rows = fixed_rows::<Gf2_256>(&mut prng, count);
            check_holds(&cpu, &mut prng, &rows, log)?;
        }
    }
    Ok(())
}

fn model_sums<F: Field>(rows: &[PowerRow<F>], len: usize) -> Result<Vec<F>, String> {
    let tag = format!("{}: {} power rows of {len}", F::NAME, rows.len());
    let plan = Powers::new(rows.len(), len).ok_or_else(|| format!("{tag}: no plan"))?;
    let (sorted, wide) = cuda::power_groups(&pairs(rows));
    let table = plan::power_table(&plan, &sorted);
    let (stride, block_len) = (plan.stride(), plan::POWER_BLOCK_LEN);
    let padded_len = plan.padded_len();
    ensure(table.len() == rows.len() * stride && plan.blocks() * block_len == padded_len, || {
        format!("{tag}: a table of {} elements for the plan {plan:?}", table.len())
    })?;
    ensure(F::BYTES == 32 || wide == rows.len(), || format!("{tag}: {wide} rows take the general kernel"))?;
    let launched = cuda::power_entries(F::BYTES / 8, wide, rows.len() - wide);
    ensure(launched.iter().map(|&(_, _, count)| count).sum::<usize>() == rows.len(), || {
        format!("{tag}: the launches {launched:?} do not cover the rows")
    })?;
    ensure(padded_len >= len && padded_len - len < block_len, || {
        format!("{tag}: the device holds {padded_len} elements")
    })?;
    let mut sums = vec![F::ZERO; padded_len];
    for (index, entry) in table.chunks(stride).enumerate() {
        let narrow_holds = entry
            .iter()
            .enumerate()
            .all(|(slot, element)| (1..=plan::POWER_WINDOW_LEN).contains(&slot) || limbs(*element).1 == 0);
        ensure(index < wide || narrow_holds, || {
            format!("{tag}: row {index} of the base-field kernel holds an element outside the base field")
        })?;
        for (block, out) in sums.chunks_mut(block_len).enumerate() {
            plan::power_block(&plan, entry, block, out);
        }
    }
    sums.truncate(len);
    Ok(sums)
}

fn model_agrees<F: Field>(cpu: &Cpu, prng: &mut Prng, count: usize, log: u32) -> Result<(), String> {
    let rows = fixed_rows::<F>(prng, count);
    let len = 1usize << log;
    let found = model_sums(&rows, len)?;
    let expected = cpu_sums(cpu, &rows, len);
    let differs = found.iter().zip(&expected).position(|(found, expected)| found != expected);
    ensure(differs.is_none(), || {
        format!("{}: the table of {count} power rows of {len} differs from the cpu at {differs:?}", F::NAME)
    })
}

pub fn table_matches_cpu() -> Result<(), String> {
    let cpu = Cpu::detect();
    let mut prng = Prng::new(0x5eed_6771);
    for (count, log) in MODEL_SHAPES {
        model_agrees::<Gf2_128>(&cpu, &mut prng, count, log)?;
        model_agrees::<Gf2_256>(&cpu, &mut prng, count, log)?;
    }
    model_agrees::<Gf2_128>(&cpu, &mut prng, 1, MODEL_FAR_LOG)?;
    let far = Powers::new(1, 1 << MODEL_FAR_LOG).map(|plan| plan.windows);
    ensure(far == Some(3), || format!("a plan of 2^{MODEL_FAR_LOG} elements has {far:?} windows"))?;
    let refused = [
        Powers::new(0, 16),
        Powers::new(plan::POWER_ROWS_MAX + 1, 16),
        Powers::new(1, 0),
        Powers::new(1, 12),
        Powers::new(1, 2 * plan::POWER_LEN_MAX),
    ];
    ensure(refused == [None; 5] && Powers::new(plan::POWER_ROWS_MAX, plan::POWER_LEN_MAX).is_some(), || {
        format!("the invalid shapes of power rows have the plans {refused:?}")
    })
}

fn device_agrees<F: Field>(variant: &Variant, rows: &[PowerRow<F>], expected: &[F]) -> Result<(), String> {
    let len = expected.len();
    let tag = format!("{}, {}: {} power rows of {len}", variant.label, F::NAME, rows.len());
    let (_, wide) = cuda::power_groups(&pairs(rows));
    let launches = cuda::power_entries(F::BYTES / 8, wide, rows.len() - wide).len() as u64;
    let before = (variant.gpu.dispatches(), variant.gpu.memory_requests());
    let found = variant.gpu.power_rows(&pairs(rows), len).map_err(|e| format!("{tag}: {e}"))?;
    let (dispatches, requests) =
        (variant.gpu.dispatches() - before.0, variant.gpu.memory_requests() - before.1);
    let differs = found.iter().zip(expected).position(|(found, expected)| found != expected);
    ensure(found.len() == len && differs.is_none(), || {
        format!("{tag}: the device differs from the cpu at {differs:?}")
    })?;
    ensure(dispatches == launches && requests == POWER_REQUESTS && !variant.gpu.is_retired(), || {
        format!("{tag}: {dispatches} dispatches for {launches} launches and {requests} memory requests")
    })?;
    ensure(claim::power_rows_agree(&Cpu::detect(), rows, &found), || {
        format!("{tag}: the host check rejects the sums of the device")
    })
}

fn shape_agrees<F: Field>(prng: &mut Prng, count: usize, log: u32) -> Result<(), String> {
    let known = variants()?;
    if known.is_empty() || (F::BYTES == 32 && log > DEVICE_LOG_MAX_WIDE) {
        return Ok(());
    }
    let len = 1usize << log;
    let mixed = fixed_rows::<F>(prng, count);
    let narrow: Vec<PowerRow<F>> = mixed
        .iter()
        .map(|row| PowerRow { scale: row.scale, base: from_limbs(limbs(row.base).0, 0) })
        .collect();
    let wide: Vec<PowerRow<F>> =
        mixed.iter().map(|row| PowerRow { scale: row.scale, base: row.base + uniform::<F>(prng) }).collect();
    let cpu = Cpu::portable();
    for rows in [mixed, narrow, wide] {
        let expected = cpu_sums(&cpu, &rows, len);
        for variant in known {
            device_agrees(variant, &rows, &expected)?;
        }
        if count * len > 1 << 22 {
            break;
        }
    }
    Ok(())
}

fn invalid_calls(variant: &Variant) -> Result<(), String> {
    let row = [(Gf2_256::ONE, Gf2_256::ONE)];
    let many = vec![row[0]; plan::POWER_ROWS_MAX + 1];
    let before = variant.gpu.dispatches();
    let refused = [
        variant.gpu.power_rows::<Gf2_256>(&[], 16).err(),
        variant.gpu.power_rows(&row, 0).err(),
        variant.gpu.power_rows(&row, 12).err(),
        variant.gpu.power_rows(&many, 16).err(),
        variant.gpu.power_rows(&row, 2 * plan::POWER_LEN_MAX).err(),
    ];
    for (index, outcome) in refused.into_iter().enumerate() {
        ensure(matches!(outcome, Some(Error::InvalidInput(_))), || {
            format!("{}: the invalid power rows {index} give {outcome:?}", variant.label)
        })?;
    }
    ensure(variant.gpu.dispatches() == before && !variant.gpu.is_retired(), || {
        format!("{}: invalid power rows dispatch or retire the gpu", variant.label)
    })
}

pub fn device_matches_cpu() -> Result<(), String> {
    let mut prng = Prng::new(0x5eed_6772);
    for (count, log) in DEVICE_SHAPES {
        shape_agrees::<Gf2_128>(&mut prng, count, log)?;
        shape_agrees::<Gf2_256>(&mut prng, count, log)?;
    }
    for variant in variants()? {
        invalid_calls(variant)?;
    }
    Ok(())
}

fn faults_at<F: Field>(label: &'static str, tier: Option<Tier>) -> Result<(), String> {
    let cpu = Cpu::detect();
    let mut prng = Prng::new(0x5eed_6773);
    let rows = fixed_rows::<F>(&mut prng, 9);
    let len = 1usize << 11;
    let expected = cpu_sums(&cpu, &rows, len);
    let tag = format!("{label}, {}", F::NAME);
    let launches = if F::BYTES == 32 { 2 } else { 1 };
    let liar = proven(label, equipped(label, tier)?, tier)?;
    liar.gpu.inject(Fault::LiePowers { from_dispatch: liar.gpu.dispatches() });
    let found = liar.gpu.power_rows(&pairs(&rows), len).map_err(|e| format!("{tag}: {e}"))?;
    let wrong = found.iter().zip(&expected).filter(|(found, expected)| found != expected).count();
    ensure(wrong == 1 && found[0] != expected[0] && !claim::power_rows_agree(&cpu, &rows, &found), || {
        format!("{tag}: power rows that lie differ from the cpu in {wrong} elements, or pass the host check")
    })?;
    for after in 0..launches {
        let failing = proven(label, equipped(label, tier)?, tier)?;
        let before = failing.gpu.dispatches();
        failing.gpu.inject(Fault::Fail { from_dispatch: before + after });
        let outcome = failing.gpu.power_rows(&pairs(&rows), len);
        let named = matches!(&outcome, Err(Error::Device(reason)) if reason.contains(FAIL_CAUSE));
        let dispatches = failing.gpu.dispatches() - before;
        ensure(named && dispatches == after && failing.gpu.is_retired(), || {
            format!("{tag}: a failure of launch {after} gives {:?} after {dispatches}", outcome.err())
        })?;
        let retired = failing.gpu.power_rows(&pairs(&rows), len);
        let minimum = failing.gpu.power_terms_min::<F>(cpu.isa(), parallel::threads());
        ensure(matches!(retired, Err(Error::Device(_))) && minimum.is_none(), || {
            format!("{tag}: a retired gpu has the power rows limit {minimum:?}")
        })?;
    }
    let starved = proven(label, equipped(label, tier)?, tier)?;
    for after in 0..POWER_REQUESTS {
        let before = starved.gpu.dispatches();
        starved.gpu.inject(Fault::Refuse { from_request: starved.gpu.memory_requests() + after });
        let outcome = starved.gpu.power_rows(&pairs(&rows), len);
        starved.gpu.inject(Fault::Refuse { from_request: u64::MAX });
        ensure(
            matches!(outcome, Err(Error::Device(_)))
                && starved.gpu.dispatches() == before
                && !starved.gpu.is_retired(),
            || format!("{tag}: no device memory after {after} requests gives {:?}", outcome.err()),
        )?;
    }
    let found = starved.gpu.power_rows(&pairs(&rows), len).map_err(|e| format!("{tag}: {e}"))?;
    ensure(found == expected, || format!("{tag}: the power rows after a refusal differ from the cpu"))
}

pub fn faults_are_refused() -> Result<(), String> {
    let tiers: Vec<(&'static str, Option<Tier>)> =
        variants()?.iter().map(|variant| (variant.label, Some(variant.tier))).collect();
    for (index, (label, tier)) in tiers.into_iter().enumerate() {
        let tier = tier.filter(|_| index > 0);
        faults_at::<Gf2_128>(label, tier)?;
        faults_at::<Gf2_256>(label, tier)?;
    }
    Ok(())
}

pub fn power_terms_min<F: Field>(gpu: &Gpu) -> Option<usize> {
    gpu.power_terms_min::<F>(Cpu::detect().isa(), parallel::threads())
}

pub fn limit_seam_only_lowers() -> Result<(), String> {
    let Some(gpu) = Gpu::detect() else {
        return Ok(());
    };
    let real = [power_terms_min::<Gf2_128>(&gpu), power_terms_min::<Gf2_256>(&gpu)];
    let floored = real.iter().flatten().all(|&terms| terms >= limits::POWER_TERMS_FLOOR);
    ensure(real[0] == real[1] && floored, || format!("the power rows limits are {real:?}"))?;
    let mut lowest = usize::MAX;
    for terms in SEAM_TERMS.into_iter().chain([1 << 20]) {
        gpu.lower_power_terms_min(terms);
        lowest = lowest.min(terms);
        let found = [power_terms_min::<Gf2_128>(&gpu), power_terms_min::<Gf2_256>(&gpu)];
        ensure(found == real.map(|entry| entry.map(|terms| terms.min(lowest))), || {
            format!("the power rows limits are {found:?} once lowered to {lowest}, and were {real:?}")
        })?;
    }
    let other =
        Gpu::detect().map(|other| [power_terms_min::<Gf2_128>(&other), power_terms_min::<Gf2_256>(&other)]);
    ensure(other == Some(real) && gpu.dispatches() == 0, || {
        format!("a lowered power rows limit reaches another gpu ({other:?}, not {real:?})")
    })
}

fn random_device<F: Field>(cpu: &Cpu, prng: &mut Prng) -> Result<(), String> {
    let (count, log) = (prng.range(1, 100), prng.below(RANDOM_LOG_BOUND) as u32);
    let rows = random_rows::<F>(prng, count);
    let pick = prng.next_u64();
    let known = variants()?;
    if known.is_empty() {
        return Ok(());
    }
    let variant = &known[(pick % known.len() as u64) as usize];
    let expected = cpu_sums(cpu, &rows, 1 << log);
    device_agrees(variant, &rows, &expected)
}

fn random_model<F: Field>(cpu: &Cpu, prng: &mut Prng) -> Result<(), String> {
    let (count, log) = (prng.range(1, 40), prng.below(RANDOM_LOG_BOUND) as u32);
    let rows = random_rows::<F>(prng, count);
    let found = model_sums(&rows, 1 << log)?;
    let differs =
        found.iter().zip(&cpu_sums(cpu, &rows, 1 << log)).position(|(found, wanted)| found != wanted);
    ensure(differs.is_none(), || {
        format!("{}: the table of {count} power rows of 2^{log} differs from the cpu at {differs:?}", F::NAME)
    })?;
    check_holds(cpu, prng, &rows, log)
}

pub fn scenario(ctx: &mut Ctx) -> Result<(), Failure> {
    let cpu = ctx.cpu;
    if ctx.prng.chance(50) {
        ctx.check("gpu_power_table_gf2_128", |prng| random_model::<Gf2_128>(&cpu, prng))?;
        ctx.check("gpu_power_rows_gf2_128", |prng| random_device::<Gf2_128>(&cpu, prng))
    } else {
        ctx.check("gpu_power_table_gf2_256", |prng| random_model::<Gf2_256>(&cpu, prng))?;
        ctx.check("gpu_power_rows_gf2_256", |prng| random_device::<Gf2_256>(&cpu, prng))
    }
}
