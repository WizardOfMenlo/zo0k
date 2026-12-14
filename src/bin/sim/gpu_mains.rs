use crate::fields::{nonzero, uniforms};
use crate::gpu_commit::{Variant, equipped, proven, variants};
use crate::prng::Prng;
use crate::report::{Ctx, Failure, ensure};
use zo0k::arch::{Isa, kernels};
use zo0k::gpu::cuda::Tier;
use zo0k::gpu::cuda::plan::{self, Layout, Mains};
use zo0k::gpu::{DeviceRows, Fault, limits};
use zo0k::{Cpu, Error, Field, Gf2_128, Gf2_256, Gpu, RsField, claim, parallel, sumcheck};

const CHECK_SHAPES: [(usize, u32); 8] = [(1, 0), (3, 0), (1, 1), (2, 5), (16, 9), (33, 4), (5, 12), (16, 12)];
const CHECK_SAMPLES: usize = 3;
const MODEL_SHAPES: [(usize, u32); 9] =
    [(1, 0), (4, 0), (1, 1), (3, 3), (2, 6), (7, 7), (16, 8), (300, 4), (5, 11)];
const DEVICE_SHAPES: [(usize, u32, bool); 12] = [
    (1, 0, false),
    (3, 0, false),
    (1, 1, true),
    (2, 4, true),
    (300, 4, false),
    (1000, 1, true),
    (7, 6, false),
    (5, 7, true),
    (7, 10, false),
    (1, 13, true),
    (16, 16, false),
    (3, 18, true),
];
const DEVICE_LOG_MAX_WIDE: u32 = 16;
const DEVICE_LO_BITS: [u32; 8] = [0, 1, 3, 6, 7, 8, 9, 11];
const DEVICE_LO_BITS_FEW: [u32; 3] = [0, 8, 9];
const DEVICE_TERMS_FEW: usize = 1 << 17;
const CODE_ELEMENTS_CHECKED: usize = 1 << 18;
const PARTS: usize = 3;
const BEFORE_LEN: usize = 2;
const AFTER_LEN: usize = 1;
const FAULT_SHAPE: (usize, u32) = (5, 8);
const SEAM_TERMS: [usize; 5] = [usize::MAX, 1 << 24, 1 << 10, 1 << 12, 0];
const FAIL_CAUSE: &str = "an injected fault fails the gpu dispatch";
const KEEP_REQUESTS: u64 = 2;
const SCRATCH_REQUESTS: u64 = 2;
const REFUSALS: [(u64, bool); 4] = [(0, false), (1, false), (0, true), (1, true)];
const RANDOM_LOG_BOUND: usize = 13;
const RANDOM_ROWS_MAX: usize = 40;

pub fn weights<F: Field>(prng: &mut Prng, count: usize) -> Vec<F> {
    let mut weights: Vec<F> = uniforms(prng, count);
    if count >= 4 {
        (weights[0], weights[1]) = (F::ZERO, F::ONE);
    }
    weights[count - 1] = nonzero(prng);
    assert!(weights.len() == count && weights[count - 1] != F::ZERO);
    weights
}

pub fn cpu_fold<F: Field>(main: &[F], weights: &[F], len: usize) -> Vec<F> {
    assert!(len >= 1 && main.len() == weights.len() * len);
    let mut folded = vec![F::ZERO; len];
    for (row, &weight) in main.chunks_exact(len).zip(weights) {
        kernels::add_scaled_slice(Isa::Portable, &mut folded, row, weight);
    }
    folded
}

fn cpu_dots<F: Field>(main: &[F], eq: &[F]) -> Vec<F> {
    assert!(!eq.is_empty() && main.len().is_multiple_of(eq.len()));
    main.chunks_exact(eq.len()).map(|row| kernels::inner_product(Isa::Portable, eq, row)).collect()
}

pub fn cpu_partials<F: Field>(main: &[F], lo: &[F], len: usize, piece: usize) -> Vec<F> {
    assert!(piece >= 1 && lo.len().is_multiple_of(piece) && len.is_multiple_of(lo.len()));
    let mut partials = Vec::with_capacity(main.len() / piece);
    for row in main.chunks_exact(len) {
        for (index, values) in row.chunks_exact(piece).enumerate() {
            let start = (index * piece) & (lo.len() - 1);
            partials.push(kernels::inner_product(Isa::Portable, &lo[start..start + piece], values));
        }
    }
    assert_eq!(partials.len(), main.len() / piece);
    partials
}

fn mark_holds<F: Field>(cpu: &Cpu, main: &[F], rows: usize, tag: &str) -> Result<(Vec<F>, Vec<F>), String> {
    let len = main.len() / rows;
    let mark = claim::main_mark_point::<F>(rows, len);
    let plain = mark.iter().all(|&coordinate| coordinate != F::ZERO && coordinate != F::ONE);
    ensure(mark.len() == len.trailing_zeros() as usize && plain, || {
        format!("{tag}: the mark point {mark:?}")
    })?;
    let again = claim::main_mark_point::<F>(rows, len);
    let other = claim::main_mark_point::<F>(rows + 1, len);
    ensure(mark == again && (len == 1 || mark != other), || {
        format!("{tag}: the mark point is not a function of the shape alone")
    })?;
    let marks = sumcheck::main_marks(cpu, main, rows);
    ensure(marks == cpu_dots(main, &Cpu::portable().eq_table(&mark)), || {
        format!("{tag}: the marks are not the rows at the mark point")
    })?;
    Ok((mark, marks))
}

fn checks_hold<F: Field>(cpu: &Cpu, prng: &mut Prng, rows: usize, log: u32) -> Result<(), String> {
    let len = 1usize << log;
    let tag = format!("{}: the host checks of {rows} kept rows of {len}", F::NAME);
    let main: Vec<F> = uniforms(prng, rows * len);
    let weights = weights::<F>(prng, rows);
    let (mark, marks) = mark_holds(cpu, &main, rows, &tag)?;
    let suffix: Vec<F> = uniforms(prng, log as usize);
    let dots = cpu_dots(&main, &Cpu::portable().eq_table(&suffix));
    let folded = cpu_fold(&main, &weights, len);
    let marked = claim::folded_main_agrees(cpu, &mark, &folded, &weights, &marks);
    let tied = claim::folded_main_agrees(cpu, &suffix, &folded, &weights, &dots);
    ensure(marked && tied, || format!("{tag} reject the values of the cpu: {marked}, {tied}"))?;
    let mut wrong = folded.clone();
    let samples: Vec<usize> = (0..CHECK_SAMPLES).map(|_| prng.below(len)).collect();
    for position in [0, len - 1, len / 2].into_iter().chain(samples) {
        wrong[position] += nonzero(prng);
        ensure(!claim::folded_main_agrees(cpu, &mark, &wrong, &weights, &marks), || {
            format!("{tag} accept a wrong element of the folded rows at {position}")
        })?;
        wrong[position] = folded[position];
    }
    for row in [rows - 1, prng.below(rows)] {
        let mut lied = dots.clone();
        lied[row] += F::ONE;
        ensure(
            weights[row] == F::ZERO || !claim::folded_main_agrees(cpu, &suffix, &folded, &weights, &lied),
            || format!("{tag} accept a wrong dot of row {row}"),
        )?;
    }
    let mut other = main.clone();
    let at = (rows - 1) * len + prng.below(len);
    other[at] += nonzero(prng);
    let refolded = cpu_fold(&other, &weights, len);
    ensure(!claim::folded_main_agrees(cpu, &mark, &refolded, &weights, &marks), || {
        format!("{tag} accept the fold of rows that differ from the marked ones at {at}")
    })
}

pub fn host_checks_catch_a_wrong_value() -> Result<(), String> {
    let cpu = Cpu::detect();
    let mut prng = Prng::new(0x5eed_6780);
    for (rows, log) in CHECK_SHAPES {
        checks_hold::<Gf2_128>(&cpu, &mut prng, rows, log)?;
        checks_hold::<Gf2_256>(&cpu, &mut prng, rows, log)?;
    }
    Ok(())
}

fn model_agrees<F: Field>(prng: &mut Prng, rows: usize, log: u32, lo_bits: u32) -> Result<(), String> {
    let len = 1usize << log;
    let tag = format!("{}: {rows} kept rows of {len} with a tile of 2^{lo_bits}", F::NAME);
    let mains = Mains::new(rows, len).ok_or_else(|| format!("{tag}: no plan"))?;
    let main: Vec<F> = uniforms(prng, rows * len);
    let point: Vec<F> = uniforms(prng, log as usize);
    let portable = Cpu::portable();
    let (hi_point, lo_point) = point.split_at((log - lo_bits) as usize);
    let (hi, lo) = (portable.eq_table(hi_point), portable.eq_table(lo_point));
    let piece = mains.piece(lo.len()).ok_or_else(|| format!("{tag}: no piece"))?;
    let mut partials = Vec::with_capacity(rows * (len / piece));
    for row in main.chunks_exact(len) {
        for index in 0..len / piece {
            partials.push(plan::dot_piece(&lo, row, piece, index));
        }
    }
    ensure(Some(partials.len()) == mains.partials(lo.len()) && piece <= plan::DOT_PIECE_LEN, || {
        format!("{tag}: {} partial dots of pieces of {piece}", partials.len())
    })?;
    ensure(partials == cpu_partials(&main, &lo, len, piece), || {
        format!("{tag}: the pieces of the model differ from the cpu")
    })?;
    let found = plan::finish_dots(&mains, &partials, &hi);
    ensure(found == cpu_dots(&main, &portable.eq_table(&point)), || {
        format!("{tag}: the row dots of the model differ from the cpu")
    })?;
    let weights = weights::<F>(prng, rows);
    let folded: Vec<F> = (0..len).map(|column| plan::fold_column(&mains, &weights, &main, column)).collect();
    ensure(folded == cpu_fold(&main, &weights, len), || {
        format!("{tag}: the folded rows of the model differ from the cpu")
    })
}

fn plans_hold() -> Result<(), String> {
    let refused = [
        Mains::new(0, 16),
        Mains::new(plan::ROWS_MAX + 1, 16),
        Mains::new(1, 0),
        Mains::new(1, 12),
        Mains::new(1, 2 * plan::MAIN_LEN_MAX),
    ];
    ensure(refused == [None; 5] && Mains::new(1, 1).is_some(), || {
        format!("the invalid shapes of kept rows have the plans {refused:?}")
    })?;
    for (rows, log) in MODEL_SHAPES {
        let len = 1usize << log;
        let mains = Mains::new(rows, len).ok_or("a model shape has no plan")?;
        let piece = plan::DOT_PIECE_LEN.min(len);
        let offsets = [mains.folded_offset(), mains.partials_offset(), mains.elements()];
        let wanted = [rows * len, rows * len + len, rows * len + len + rows * (len / piece)];
        ensure(offsets == wanted && mains.partials_kept() >= rows, || {
            format!("{rows} kept rows of {len} lie at {offsets:?}, not at {wanted:?}")
        })?;
        let pieces = [mains.piece(1), mains.piece(len), mains.piece(3), mains.piece(2 * len)];
        ensure(pieces == [Some(1), Some(piece), None, None], || {
            format!("{rows} kept rows of {len} take the pieces {pieces:?}")
        })?;
        ensure(mains.partials(len) == Some(mains.partials_kept()), || {
            format!("{rows} kept rows of {len} keep {} partial dots", mains.partials_kept())
        })?;
    }
    Ok(())
}

pub fn models_match_cpu() -> Result<(), String> {
    let mut prng = Prng::new(0x5eed_6781);
    plans_hold()?;
    for (rows, log) in MODEL_SHAPES {
        for lo_bits in 0..=log {
            model_agrees::<Gf2_128>(&mut prng, rows, log, lo_bits)?;
            model_agrees::<Gf2_256>(&mut prng, rows, log, lo_bits)?;
        }
    }
    Ok(())
}

struct Kept<F> {
    held: DeviceRows,
    main: Vec<F>,
    rows: usize,
    len: usize,
    code: Option<Vec<Vec<F>>>,
}

fn keep<F: RsField>(
    variant: &Variant,
    prng: &mut Prng,
    (rows, log, plain): (usize, u32, bool),
) -> Result<(Kept<F>, usize), String> {
    let len = 1usize << log;
    let tag = format!("{}, {}: keeping {rows} rows of {len}, plain: {plain}", variant.label, F::NAME);
    let (before, after, extra) = if plain { (0, 0, 0) } else { (BEFORE_LEN, AFTER_LEN, 1) };
    let count = before + len + after;
    let code_len = 4 * count - 1;
    let message: Vec<Vec<F>> = (0..rows + extra).map(|_| uniforms(prng, count)).collect();
    let parts: Vec<[&[F]; PARTS]> = message
        .iter()
        .map(|row| [&row[..before], &row[before..before + len], &row[before + len..]])
        .collect();
    let layout = Layout::new(rows + extra, count, code_len).ok_or_else(|| format!("{tag}: no layout"))?;
    let steps = plan::encode_steps(&layout, variant.tier.radix_max()).len() as u64;
    let asked = 2 + u64::from(layout.quotient_block > 0);
    let gpu = &variant.gpu;
    let counted = (gpu.dispatches(), gpu.memory_requests());
    let held =
        gpu.encode_rows_keeping(&parts, code_len, Some((1, rows))).map_err(|e| format!("{tag}: {e}"))?;
    let (dispatches, requests) = (gpu.dispatches() - counted.0, gpu.memory_requests() - counted.1);
    let is_kept = held.kept_main() == Some((rows, len));
    ensure(dispatches == steps && (held.kept_main().is_none() || is_kept), || {
        format!(
            "{tag}: {dispatches} dispatches for {steps} steps, and the device keeps {:?}",
            held.kept_main()
        )
    })?;
    ensure((asked..=asked + KEEP_REQUESTS).contains(&requests), || {
        format!("{tag}: {requests} memory requests, kept: {is_kept}")
    })?;
    let cpu = Cpu::detect();
    let checked = (rows + extra) * code_len <= CODE_ELEMENTS_CHECKED;
    let code = checked.then(|| kernels::encode_batch(cpu.isa(), cpu.profile(), &parts, code_len));
    let main: Vec<F> =
        message[..rows].iter().flat_map(|row| row[before..before + len].iter().copied()).collect();
    assert!(main.len() == rows * len && asked >= 2);
    Ok((Kept { held, main, rows, len, code }, (requests - asked) as usize))
}

fn code_agrees<F: RsField>(kept: &Kept<F>, tag: &str) -> Result<bool, String> {
    let Some(expected) = &kept.code else {
        return Ok(true);
    };
    let found = kept.held.download::<F>().map_err(|e| format!("{tag}: {e}"))?;
    assert!(!expected.is_empty());
    Ok(found == *expected)
}

fn dots_agree<F: RsField>(variant: &Variant, kept: &Kept<F>, lo: &[F]) -> Result<(), String> {
    let tag = format!(
        "{}, {}: {} rows of {} against a tile of {}",
        variant.label,
        F::NAME,
        kept.rows,
        kept.len,
        lo.len()
    );
    let mains = Mains::new(kept.rows, kept.len).ok_or_else(|| format!("{tag}: no plan"))?;
    let piece = mains.piece(lo.len()).ok_or_else(|| format!("{tag}: no piece"))?;
    let expected = cpu_partials(&kept.main, lo, kept.len, piece);
    let scratch = expected.len() > mains.partials_kept();
    let gpu = &variant.gpu;
    let counted = (gpu.dispatches(), gpu.memory_requests());
    let found = kept.held.row_dots(lo).map_err(|e| format!("{tag}: {e}"))?;
    let (dispatches, requests) = (gpu.dispatches() - counted.0, gpu.memory_requests() - counted.1);
    let differs = found.iter().zip(&expected).position(|(found, expected)| found != expected);
    ensure(found.len() == expected.len() && differs.is_none(), || {
        format!("{tag}: the partial dots of the device differ from the cpu at {differs:?}")
    })?;
    let asked = if scratch { SCRATCH_REQUESTS } else { 0 };
    ensure(dispatches == 1 && requests == asked && !gpu.is_retired(), || {
        format!("{tag}: {dispatches} dispatches and {requests} memory requests, {asked} are expected")
    })
}

fn fold_agrees<F: RsField>(variant: &Variant, kept: &Kept<F>, weights: &[F]) -> Result<(), String> {
    let tag = format!("{}, {}: the fold of {} rows of {}", variant.label, F::NAME, kept.rows, kept.len);
    let expected = cpu_fold(&kept.main, weights, kept.len);
    let gpu = &variant.gpu;
    let counted = (gpu.dispatches(), gpu.memory_requests());
    let found = kept.held.fold_rows(weights).map_err(|e| format!("{tag}: {e}"))?;
    let (dispatches, requests) = (gpu.dispatches() - counted.0, gpu.memory_requests() - counted.1);
    let differs = found.iter().zip(&expected).position(|(found, expected)| found != expected);
    ensure(found.len() == kept.len && differs.is_none(), || {
        format!("{tag}: the folded rows of the device differ from the cpu at {differs:?}")
    })?;
    ensure(dispatches == 1 && requests == 0 && !gpu.is_retired(), || {
        format!("{tag}: {dispatches} dispatches and {requests} memory requests")
    })
}

pub fn tile<F: Field>(prng: &mut Prng, lo_bits: u32) -> Vec<F> {
    let mut lo: Vec<F> = uniforms(prng, 1 << lo_bits);
    if lo.len() >= 8 {
        (lo[1], lo[2], lo[5]) = (F::ZERO, F::ONE, F::ZERO);
    }
    assert!(lo.len().is_power_of_two());
    lo
}

fn shape_agrees<F: RsField>(prng: &mut Prng, shape: (usize, u32, bool)) -> Result<(), String> {
    let (rows, log, _) = shape;
    if F::BYTES == 32 && log > DEVICE_LOG_MAX_WIDE {
        return Ok(());
    }
    for variant in variants()? {
        let tag = format!("{}, {}: {rows} kept rows of 2^{log}", variant.label, F::NAME);
        let (kept, asked) = keep::<F>(variant, prng, shape)?;
        ensure(asked == KEEP_REQUESTS as usize && kept.held.kept_main().is_some(), || {
            format!("{tag}: the copy takes {asked} memory requests")
        })?;
        let few = rows << log >= DEVICE_TERMS_FEW;
        let tiles = if few { &DEVICE_LO_BITS_FEW[..] } else { &DEVICE_LO_BITS[..] };
        for &lo_bits in tiles.iter().chain([log].iter()).filter(|&&lo_bits| lo_bits <= log) {
            dots_agree(variant, &kept, &tile::<F>(prng, lo_bits))?;
        }
        fold_agrees(variant, &kept, &weights::<F>(prng, rows))?;
        fold_agrees(variant, &kept, &vec![F::ONE; rows])?;
        dots_agree(variant, &kept, &tile::<F>(prng, log.min(3)))?;
        ensure(code_agrees(&kept, &tag)?, || {
            format!("{tag}: the codeword beside the copy differs from the cpu")
        })?;
    }
    Ok(())
}

fn refuses<T>(outcome: zo0k::Result<T>) -> bool {
    matches!(outcome, Err(Error::InvalidInput(_)))
}

fn invalid_calls(variant: &Variant) -> Result<(), String> {
    let gpu = &variant.gpu;
    let mut prng = Prng::new(0x5eed_6783);
    let rows: Vec<Vec<Gf2_256>> = (0..3).map(|_| uniforms(&mut prng, 16)).collect();
    let even: Vec<[&[Gf2_256]; 2]> = rows.iter().map(|row| [&row[..4], &row[4..12]]).collect();
    let odd: Vec<[&[Gf2_256]; 2]> = rows.iter().map(|row| [&row[..4], &row[4..16]]).collect();
    let uneven = [[&rows[0][..4], &rows[0][4..12]], [&rows[1][..8], &rows[1][8..12]]];
    let before = gpu.dispatches();
    let keeps: [Option<(usize, usize)>; 3] = [Some((2, 1)), Some((1, 0)), Some((1, 4))];
    for keep in keeps {
        let refused = refuses(gpu.encode_rows_keeping(&even, 64, keep));
        ensure(refused, || {
            format!("{}: the device keeps the rows {keep:?} of 3 rows of 4 and 8", variant.label)
        })?;
    }
    let refused = [
        refuses(gpu.encode_rows_keeping(&odd, 64, Some((1, 3)))),
        refuses(gpu.encode_rows_keeping(&uneven, 64, Some((1, 2)))),
    ];
    ensure(refused == [true; 2] && gpu.dispatches() == before, || {
        format!("{}: rows of 12 or of two lengths are kept: {refused:?}", variant.label)
    })?;
    let bare = gpu.encode_rows(&even, 64).map_err(|e| format!("{}: {e}", variant.label))?;
    let held = gpu.encode_rows_keeping(&even, 64, Some((1, 2))).map_err(|e| e.to_string())?;
    let before = gpu.dispatches();
    let (lo, weights) = (&rows[2][..8], &rows[2][8..10]);
    let narrow = [Gf2_128::ONE; 2];
    let refused = [
        bare.kept_main().is_none() && refuses(bare.row_dots(lo)) && refuses(bare.fold_rows(weights)),
        refuses(held.row_dots(&lo[..3])) && refuses(held.row_dots(&rows[2][..16])),
        refuses(held.row_dots::<Gf2_256>(&[])) && refuses(held.fold_rows(&rows[2][..3])),
        refuses(held.row_dots(&narrow)) && refuses(held.fold_rows(&narrow)),
    ];
    ensure(refused == [true; 4] && gpu.dispatches() == before && !gpu.is_retired(), || {
        format!(
            "{}: invalid calls on kept rows give {refused:?}, or dispatch, or retire the gpu",
            variant.label
        )
    })
}

pub fn passes_match_cpu() -> Result<(), String> {
    let mut prng = Prng::new(0x5eed_6782);
    for shape in DEVICE_SHAPES {
        shape_agrees::<Gf2_128>(&mut prng, shape)?;
        shape_agrees::<Gf2_256>(&mut prng, shape)?;
    }
    for variant in variants()? {
        invalid_calls(variant)?;
    }
    Ok(())
}

pub fn armed(label: &'static str, tier: Option<Tier>) -> Result<Variant, String> {
    proven(label, equipped(label, tier)?, tier)
}

fn lies_show<F: RsField>(label: &'static str, tier: Option<Tier>, prng: &mut Prng) -> Result<(), String> {
    let (rows, log) = FAULT_SHAPE;
    let tag = format!("{label}, {}", F::NAME);
    let liar = armed(label, tier)?;
    let (kept, _) = keep::<F>(&liar, prng, (rows, log, false))?;
    let (lo, weights) = (tile::<F>(prng, log), weights::<F>(prng, rows));
    let piece = plan::DOT_PIECE_LEN.min(lo.len());
    let partials = cpu_partials(&kept.main, &lo, kept.len, piece);
    liar.gpu.inject(Fault::LieDots { from_dispatch: liar.gpu.dispatches() });
    let found = kept.held.row_dots(&lo).map_err(|e| format!("{tag}: {e}"))?;
    let wrong = found.iter().zip(&partials).filter(|(found, expected)| found != expected).count();
    ensure(wrong == 1 && found[0] != partials[0], || {
        format!("{tag}: dots that lie differ from the cpu in {wrong} partial dots")
    })?;
    liar.gpu.inject(Fault::LieDots { from_dispatch: u64::MAX });
    dots_agree(&liar, &kept, &lo)?;
    let folded = cpu_fold(&kept.main, &weights, kept.len);
    liar.gpu.inject(Fault::LieFold { from_dispatch: liar.gpu.dispatches() });
    let found = kept.held.fold_rows(&weights).map_err(|e| format!("{tag}: {e}"))?;
    let wrong = found.iter().zip(&folded).filter(|(found, expected)| found != expected).count();
    ensure(wrong == 1 && found[0] != folded[0] && !liar.gpu.is_retired(), || {
        format!("{tag}: a fold that lies differs from the cpu in {wrong} elements")
    })
}

fn launches_fail<F: RsField>(label: &'static str, tier: Option<Tier>, prng: &mut Prng) -> Result<(), String> {
    let (rows, log) = FAULT_SHAPE;
    let tag = format!("{label}, {}", F::NAME);
    for fold_first in [false, true] {
        let failing = armed(label, tier)?;
        let (kept, _) = keep::<F>(&failing, prng, (rows, log, true))?;
        let (lo, weights) = (tile::<F>(prng, log), weights::<F>(prng, rows));
        let before = failing.gpu.dispatches();
        failing.gpu.inject(Fault::Fail { from_dispatch: before });
        let outcomes = if fold_first {
            [kept.held.fold_rows(&weights).err(), kept.held.row_dots(&lo).err()]
        } else {
            [kept.held.row_dots(&lo).err(), kept.held.fold_rows(&weights).err()]
        };
        let named = matches!(&outcomes[0], Some(Error::Device(reason)) if reason.contains(FAIL_CAUSE));
        let retired = matches!(&outcomes[1], Some(Error::Device(_))) && failing.gpu.is_retired();
        let limit = failing.gpu.main_terms_min::<F>(Cpu::detect().isa(), parallel::threads());
        ensure(named && retired && failing.gpu.dispatches() == before && limit.is_none(), || {
            format!(
                "{tag}: failed launches, the fold first: {fold_first}, give {outcomes:?} and the limit {limit:?}"
            )
        })?;
    }
    Ok(())
}

fn refuse(gpu: &Gpu, at_request: u64, once: bool) {
    let before = gpu.memory_requests();
    assert!(at_request >= before);
    gpu.inject(if once {
        Fault::RefuseOnce { at_request }
    } else {
        Fault::Refuse { from_request: at_request }
    });
    assert_eq!(gpu.memory_requests(), before);
}

fn admit(gpu: &Gpu) {
    let before = gpu.memory_requests();
    gpu.inject(Fault::Refuse { from_request: u64::MAX });
    gpu.inject(Fault::RefuseOnce { at_request: u64::MAX });
    assert!(gpu.memory_requests() == before && before < u64::MAX);
}

fn memory_refused<F: RsField>(
    label: &'static str,
    tier: Option<Tier>,
    prng: &mut Prng,
) -> Result<(), String> {
    const { assert!(KEEP_REQUESTS == 2 && SCRATCH_REQUESTS == 2) };
    let (rows, log) = FAULT_SHAPE;
    let tag = format!("{label}, {}", F::NAME);
    let starved = armed(label, tier)?;
    let gpu = &starved.gpu;
    let layout = Layout::new(rows, 1 << log, (4 << log) - 1).ok_or("the fault shape has no layout")?;
    let asked = 2 + u64::from(layout.quotient_block > 0);
    for (after, once) in REFUSALS {
        refuse(gpu, gpu.memory_requests() + asked + after, once);
        let (bare, kept_requests) = keep::<F>(&starved, prng, (rows, log, true))?;
        admit(gpu);
        let unkept = bare.held.kept_main().is_none() && refuses(bare.held.row_dots(&tile::<F>(prng, log)));
        ensure(unkept && kept_requests == after as usize + 1 && !gpu.is_retired(), || {
            format!(
                "{tag}: a copy refused after {after} requests, once: {once}, is kept, or takes {kept_requests} requests"
            )
        })?;
        ensure(code_agrees(&bare, &tag)?, || {
            format!("{tag}: the codeword without its copy differs from the cpu")
        })?;
    }
    let (kept, _) = keep::<F>(&starved, prng, (rows, log, true))?;
    let lo = tile::<F>(prng, 0);
    for (after, once) in REFUSALS {
        let before = gpu.dispatches();
        refuse(gpu, gpu.memory_requests() + after, once);
        let outcome = kept.held.row_dots(&lo);
        admit(gpu);
        ensure(
            matches!(outcome, Err(Error::Device(_))) && gpu.dispatches() == before && !gpu.is_retired(),
            || {
                format!(
                    "{tag}: no memory for the partial dots after {after} requests, once: {once}, gives {:?}",
                    outcome.err()
                )
            },
        )?;
    }
    dots_agree(&starved, &kept, &lo)?;
    fold_agrees(&starved, &kept, &weights::<F>(prng, rows))
}

fn dots_declined<F: RsField>(label: &'static str, tier: Option<Tier>, prng: &mut Prng) -> Result<(), String> {
    let (rows, log) = FAULT_SHAPE;
    let tag = format!("{label}, {}", F::NAME);
    let shy = armed(label, tier)?;
    let (kept, _) = keep::<F>(&shy, prng, (rows, log, true))?;
    let (lo, weights) = (tile::<F>(prng, log), weights::<F>(prng, rows));
    dots_agree(&shy, &kept, &lo)?;
    let before = (shy.gpu.dispatches(), shy.gpu.memory_requests());
    shy.gpu.inject(Fault::DeclineDots);
    let outcome = kept.held.row_dots(&lo);
    let quiet = (shy.gpu.dispatches(), shy.gpu.memory_requests()) == before && !shy.gpu.is_retired();
    ensure(matches!(outcome, Err(Error::Device(_))) && quiet, || {
        format!("{tag}: declined dots give {:?}, or dispatch, or retire the gpu", outcome.err())
    })?;
    fold_agrees(&shy, &kept, &weights)
}

fn copies_corrupt<F: RsField>(
    label: &'static str,
    tier: Option<Tier>,
    prng: &mut Prng,
) -> Result<(), String> {
    let (rows, log) = FAULT_SHAPE;
    let tag = format!("{label}, {}", F::NAME);
    for fault in [Fault::CorruptKept, Fault::CorruptUpload] {
        let wrong = armed(label, tier)?;
        wrong.gpu.inject(fault);
        let (kept, _) = keep::<F>(&wrong, prng, (rows, log, false))?;
        let (lo, mut weights) = (tile::<F>(prng, log), weights::<F>(prng, rows));
        weights[0] = nonzero(prng);
        let piece = plan::DOT_PIECE_LEN.min(lo.len());
        let partials = cpu_partials(&kept.main, &lo, kept.len, piece);
        let found = kept.held.row_dots(&lo).map_err(|e| format!("{tag}: {e}"))?;
        let dots_differ = found.iter().zip(&partials).filter(|(found, expected)| found != expected).count();
        let folded = kept.held.fold_rows(&weights).map_err(|e| format!("{tag}: {e}"))?;
        let expected = cpu_fold(&kept.main, &weights, kept.len);
        let fold_differs = folded.iter().zip(&expected).filter(|(found, expected)| found != expected).count();
        let code_is_right = code_agrees(&kept, &tag)?;
        let seen = (dots_differ <= 1 && fold_differs == 1 && folded[0] != expected[0], code_is_right);
        ensure(kept.code.is_some() && seen == (true, fault == Fault::CorruptKept), || {
            format!(
                "{tag}: with {fault:?} {dots_differ} partial dots and {fold_differs} folded elements differ, the codeword is the cpu's: {code_is_right}"
            )
        })?;
    }
    Ok(())
}

pub fn faults_are_refused() -> Result<(), String> {
    let tiers: Vec<(&'static str, Option<Tier>)> =
        variants()?.iter().map(|variant| (variant.label, Some(variant.tier))).collect();
    let mut prng = Prng::new(0x5eed_6784);
    for (index, (label, tier)) in tiers.into_iter().enumerate() {
        let tier = tier.filter(|_| index > 0);
        lies_show::<Gf2_128>(label, tier, &mut prng)?;
        lies_show::<Gf2_256>(label, tier, &mut prng)?;
        launches_fail::<Gf2_128>(label, tier, &mut prng)?;
        launches_fail::<Gf2_256>(label, tier, &mut prng)?;
        memory_refused::<Gf2_128>(label, tier, &mut prng)?;
        memory_refused::<Gf2_256>(label, tier, &mut prng)?;
        copies_corrupt::<Gf2_128>(label, tier, &mut prng)?;
        copies_corrupt::<Gf2_256>(label, tier, &mut prng)?;
        dots_declined::<Gf2_128>(label, tier, &mut prng)?;
        dots_declined::<Gf2_256>(label, tier, &mut prng)?;
    }
    Ok(())
}

pub fn main_terms_min<F: Field>(gpu: &Gpu) -> Option<usize> {
    gpu.main_terms_min::<F>(Cpu::detect().isa(), parallel::threads())
}

pub fn limit_seam_only_lowers() -> Result<(), String> {
    let Some(gpu) = Gpu::detect() else {
        return Ok(());
    };
    let real = [main_terms_min::<Gf2_128>(&gpu), main_terms_min::<Gf2_256>(&gpu)];
    let floored = real.iter().flatten().all(|&terms| terms >= limits::MAIN_TERMS_FLOOR);
    ensure(real[0] == real[1] && floored, || format!("the kept rows limits are {real:?}"))?;
    let mut lowest = usize::MAX;
    for terms in SEAM_TERMS.into_iter().chain([1 << 20]) {
        gpu.lower_main_terms_min(terms);
        lowest = lowest.min(terms);
        let found = [main_terms_min::<Gf2_128>(&gpu), main_terms_min::<Gf2_256>(&gpu)];
        ensure(found == real.map(|entry| entry.map(|terms| terms.min(lowest))), || {
            format!("the kept rows limits are {found:?} once lowered to {lowest}, and were {real:?}")
        })?;
    }
    let other =
        Gpu::detect().map(|other| [main_terms_min::<Gf2_128>(&other), main_terms_min::<Gf2_256>(&other)]);
    ensure(other == Some(real) && gpu.dispatches() == 0, || {
        format!("a lowered kept rows limit reaches another gpu ({other:?}, not {real:?})")
    })
}

fn random_model<F: Field>(cpu: &Cpu, prng: &mut Prng) -> Result<(), String> {
    let (rows, log) = (prng.range(1, RANDOM_ROWS_MAX), prng.below(RANDOM_LOG_BOUND) as u32);
    let lo_bits = prng.below(log as usize + 1) as u32;
    model_agrees::<F>(prng, rows, log, lo_bits)?;
    checks_hold::<F>(cpu, prng, rows, log.min(10))
}

fn random_device<F: RsField>(prng: &mut Prng) -> Result<(), String> {
    let (rows, log) = (prng.range(1, RANDOM_ROWS_MAX), prng.below(RANDOM_LOG_BOUND) as u32);
    let (plain, lo_bits) = (prng.chance(50) && log >= 1, prng.below(log as usize + 1) as u32);
    let (lo, weights) = (tile::<F>(prng, lo_bits), weights::<F>(prng, rows));
    let (pick, seed) = (prng.next_u64(), prng.next_u64());
    let known = variants()?;
    if known.is_empty() {
        return Ok(());
    }
    let variant = &known[(pick % known.len() as u64) as usize];
    let (kept, asked) = keep::<F>(variant, &mut Prng::new(seed), (rows, log, plain))?;
    ensure(asked == KEEP_REQUESTS as usize, || {
        format!("{}: the copy takes {asked} memory requests", F::NAME)
    })?;
    dots_agree(variant, &kept, &lo)?;
    fold_agrees(variant, &kept, &weights)
}

pub fn scenario(ctx: &mut Ctx) -> Result<(), Failure> {
    let cpu = ctx.cpu;
    if ctx.prng.chance(50) {
        ctx.check("gpu_main_model_gf2_128", |prng| random_model::<Gf2_128>(&cpu, prng))?;
        ctx.check("gpu_main_passes_gf2_128", random_device::<Gf2_128>)
    } else {
        ctx.check("gpu_main_model_gf2_256", |prng| random_model::<Gf2_256>(&cpu, prng))?;
        ctx.check("gpu_main_passes_gf2_256", random_device::<Gf2_256>)
    }
}
