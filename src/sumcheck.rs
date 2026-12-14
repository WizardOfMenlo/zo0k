use crate::arch::{Isa, kernels};
use crate::backend::Cpu;
use crate::claim::{
    self, Claim, EqFactor, EqFoldedClaim, FoldedClaim, ProverClaim, ProverFoldedClaim, VerifierClaim,
    VerifierFoldedClaim,
};
use crate::error::{Error, Result};
use crate::field::Field;
use crate::hash::Hasher;
use crate::mask;
use crate::parallel;
use crate::parameters::Variant;
use crate::transcript::{Challenges, ProverTranscript, VerifierTranscript};
use crate::witness::{Message, Row};
use std::mem::MaybeUninit;

const PARALLEL_THRESHOLD: usize = 1 << 12;
const PIECE_MIN: usize = 1 << 11;

fn evaluate_round<F: Field>(target: F, constant: F, quadratic: F, challenge: F) -> F {
    let linear = target - F::from_integer(2) * constant - quadratic;
    constant + (linear + quadratic * challenge) * challenge
}

pub fn main_marks<F: Field>(cpu: &Cpu, main: &[F], rows: usize) -> Vec<F> {
    assert!(rows >= 1 && main.len().is_multiple_of(rows));
    let rho = EqFactor::new(cpu, &claim::main_mark_point::<F>(rows, main.len() / rows));
    let marks = row_inner_products_factored(cpu, main, &rho, rows);
    assert_eq!(marks.len(), rows);
    marks
}

pub(crate) fn row_inner_products_factored<F: Field>(
    cpu: &Cpu,
    table: &[F],
    eq: &EqFactor<F>,
    rows: usize,
) -> Vec<F> {
    let isa = cpu.isa();
    let tile_len = eq.lo.len();
    let tiles_per_row = eq.hi.len();
    let width = tile_len * tiles_per_row;
    assert_eq!(table.len(), rows * width);
    assert!(rows >= 1 && width >= 1);
    let total_tiles = rows * tiles_per_row;
    if table.len() < PARALLEL_THRESHOLD || total_tiles < 2 {
        let mut dots = vec![F::ZERO; rows];
        for (r, dot) in dots.iter_mut().enumerate() {
            let row = &table[r * width..(r + 1) * width];
            let mut sum = F::ZERO;
            for (t, &w) in eq.hi.iter().enumerate() {
                sum += w * kernels::inner_product(isa, &eq.lo, &row[t * tile_len..(t + 1) * tile_len]);
            }
            *dot = sum;
        }
        return dots;
    }
    let tiles_min = PIECE_MIN.div_ceil(tile_len).max(1);
    let partials = parallel::fold_pieces(
        total_tiles,
        tiles_min,
        || vec![F::ZERO; rows],
        |dots, range| {
            for g in range {
                let r = g / tiles_per_row;
                let t = g % tiles_per_row;
                let off = g * tile_len;
                dots[r] += eq.hi[t] * kernels::inner_product(isa, &eq.lo, &table[off..off + tile_len]);
            }
        },
    );
    let mut dots = vec![F::ZERO; rows];
    for partial in partials {
        for (d, p) in dots.iter_mut().zip(partial) {
            *d += p;
        }
    }
    dots
}

fn fold_rows_tile_uninit<F: Field>(
    isa: Isa,
    table: &[F],
    weights: &[F],
    offset: usize,
    out_tile: &mut [MaybeUninit<F>],
) {
    let rows = weights.len();
    let len = out_tile.len();
    assert!(rows >= 1 && table.len().is_multiple_of(rows));
    let width = table.len() / rows;
    assert!(offset + len <= width);
    let stop = offset + len;
    let row_tile = |row: usize| &table[row * width + offset..row * width + stop];
    let start_row = if rows >= 4 && rows.is_multiple_of(4) {
        for slot in out_tile.iter_mut() {
            slot.write(F::ZERO);
        }
        0
    } else {
        kernels::scale_to_uninit(isa, out_tile, row_tile(0), weights[0]);
        1
    };
    let out: &mut [F] = unsafe { std::slice::from_raw_parts_mut(out_tile.as_mut_ptr().cast(), len) };
    let groups = (rows - start_row) / 4;
    for group in 0..groups {
        let r = start_row + group * 4;
        kernels::add_scaled_4_slice(
            isa,
            out,
            [row_tile(r), row_tile(r + 1), row_tile(r + 2), row_tile(r + 3)],
            [weights[r], weights[r + 1], weights[r + 2], weights[r + 3]],
        );
    }
    for (row, &weight) in weights.iter().enumerate().skip(start_row + groups * 4) {
        kernels::add_scaled_slice(isa, out, row_tile(row), weight);
    }
}

fn fold_rows_parallel<F: Field>(cpu: &Cpu, table: &[F], weights: &[F]) -> Vec<F> {
    assert!(!weights.is_empty());
    assert!(table.len().is_multiple_of(weights.len()));
    let width = table.len() / weights.len();
    if width == 0 {
        return Vec::new();
    }
    let isa = cpu.isa();
    let tile_len = cpu.profile().claim_tile_len::<F>();
    let mut folded: Vec<F> = Vec::with_capacity(width);
    let spare = &mut folded.spare_capacity_mut()[..width];
    let process = |piece_start: usize, piece: &mut [MaybeUninit<F>]| {
        for (index, tile) in piece.chunks_mut(tile_len).enumerate() {
            fold_rows_tile_uninit(isa, table, weights, piece_start + index * tile_len, tile);
        }
    };
    if table.len() < PARALLEL_THRESHOLD || width < PIECE_MIN {
        process(0, spare);
    } else {
        parallel::for_each_piece_mut(spare, PIECE_MIN, process);
    }
    unsafe { folded.set_len(width) };
    assert_eq!(folded.len(), width);
    folded
}

fn fused_fold_and_round<F: Field>(cpu: &Cpu, a: &mut Vec<F>, b: &mut Vec<F>, challenge: F) -> (F, F) {
    assert_eq!(a.len(), b.len());
    assert!(a.len().is_multiple_of(4));
    if a.is_empty() {
        return (F::ZERO, F::ZERO);
    }
    let isa = cpu.isa();
    let half = a.len() / 2;
    let quarter = half / 2;
    let tile = cpu.profile().sumcheck_fused_tile_len::<F>();
    let (a_dst, a_src) = a.split_at_mut(half);
    let (b_dst, b_src) = b.split_at_mut(half);
    let (a0, a1) = a_dst.split_at_mut(quarter);
    let (b0, b1) = b_dst.split_at_mut(quarter);
    let (a2, a3) = a_src.split_at(quarter);
    let (b2, b3) = b_src.split_at(quarter);
    let kernel =
        |acc: &mut (F, F), start: usize, s_a0: &mut [F], s_a1: &mut [F], s_b0: &mut [F], s_b1: &mut [F]| {
            let len = s_a0.len();
            let mut offset = 0;
            while offset < len {
                let stop = (offset + tile).min(len);
                let src = start + offset..start + stop;
                kernels::fold_slice(isa, &mut s_a0[offset..stop], &a2[src.clone()], challenge);
                kernels::fold_slice(isa, &mut s_a1[offset..stop], &a3[src.clone()], challenge);
                kernels::fold_slice(isa, &mut s_b0[offset..stop], &b2[src.clone()], challenge);
                kernels::fold_slice(isa, &mut s_b1[offset..stop], &b3[src], challenge);
                let (tc, tq) = kernels::round_coefficients(
                    isa,
                    &s_a0[offset..stop],
                    &s_a1[offset..stop],
                    &s_b0[offset..stop],
                    &s_b1[offset..stop],
                );
                acc.0 += tc;
                acc.1 += tq;
                offset = stop;
            }
        };
    let result = if quarter < PARALLEL_THRESHOLD {
        let mut acc = (F::ZERO, F::ZERO);
        kernel(&mut acc, 0, a0, a1, b0, b1);
        acc
    } else {
        parallel::fold_four_mut(a0, a1, b0, b1, PIECE_MIN, || (F::ZERO, F::ZERO), kernel)
            .into_iter()
            .fold((F::ZERO, F::ZERO), |x, y| (x.0 + y.0, x.1 + y.1))
    };
    a.truncate(half);
    b.truncate(half);
    result
}

fn fold_pair<F: Field>(
    cpu: &Cpu,
    form: &mut Vec<F>,
    values: &mut Vec<F>,
    challenge: F,
    scale_form: Option<F>,
) {
    assert_eq!(form.len(), values.len());
    assert!(form.len().is_multiple_of(2));
    if form.is_empty() {
        return;
    }
    let isa = cpu.isa();
    let half = form.len() / 2;
    let tile = cpu.profile().sumcheck_fused_tile_len::<F>();
    let (f_lo, f_hi) = form.split_at_mut(half);
    let (v_lo, v_hi) = values.split_at_mut(half);
    let f_hi = &*f_hi;
    let v_hi = &*v_hi;
    let kernel = |start: usize, fl: &mut [F], vl: &mut [F]| {
        let len = fl.len();
        let mut offset = 0;
        while offset < len {
            let stop = (offset + tile).min(len);
            let src = start + offset..start + stop;
            kernels::fold_slice(isa, &mut fl[offset..stop], &f_hi[src.clone()], challenge);
            if let Some(batching) = scale_form {
                kernels::scale_slice(isa, &mut fl[offset..stop], batching);
            }
            kernels::fold_slice(isa, &mut vl[offset..stop], &v_hi[src], challenge);
            offset = stop;
        }
    };
    if half < PARALLEL_THRESHOLD {
        kernel(0, f_lo, v_lo);
    } else {
        parallel::for_each_pair_indexed_mut(f_lo, v_lo, PIECE_MIN, kernel);
    }
    form.truncate(half);
    values.truncate(half);
}

fn start_mask<F: Field, H: Hasher>(
    transcript: &mut ProverTranscript<H>,
    mask: Option<&mask::Mask<F>>,
    target: F,
) -> (Option<mask::MaskSumcheck<F>>, F, F) {
    match mask {
        Some(mask) => {
            let sumcheck = mask.sumcheck();
            let mask_sum = sumcheck.sum();
            transcript.send_field(mask_sum);
            let batching = transcript.challenge_field();
            (Some(sumcheck), batching, mask_sum + target * batching)
        }
        None => (None, F::ONE, target),
    }
}

fn combine_round<F: Field>(
    mask_sumcheck: Option<&mask::MaskSumcheck<F>>,
    constant: F,
    quadratic: F,
    batching: F,
) -> (F, F) {
    match mask_sumcheck {
        Some(sumcheck) => {
            let (mask_constant, mask_quadratic) = sumcheck.round_coefficients();
            (mask_constant + constant * batching, mask_quadratic + quadratic * batching)
        }
        None => (constant, quadratic),
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn prove_evaluation<F: Field, H: Hasher>(
    cpu: &Cpu,
    transcript: &mut ProverTranscript<H>,
    mut eq_prefix: Vec<F>,
    eq_suffix: EqFactor<F>,
    mut row_dots: Vec<F>,
    target_value: F,
    message: &Message<F>,
    folding: usize,
    pow_bits: u32,
    fold: impl FnOnce(&[F]) -> Option<Vec<F>>,
) -> (EqFoldedClaim<F>, Row<F>, Vec<F>) {
    let Message { main, aux, mask, seeds } = message;
    assert!(folding >= 1 && aux.is_empty());
    assert_eq!(eq_prefix.len(), 1usize << folding);
    assert_eq!(row_dots.len(), eq_prefix.len());
    assert_eq!(main.len(), eq_prefix.len() * eq_suffix.len());
    assert!(mask.as_ref().is_none_or(|mask| mask.folding() == folding));

    let (mut mask_sumcheck, batching, mut target) = start_mask(transcript, mask.as_ref(), target_value);
    let mut challenges = Vec::with_capacity(folding);
    for _ in 0..folding {
        let (main_constant, main_quadratic) = cpu.round_coefficients(&eq_prefix, &row_dots);
        let (constant, quadratic) =
            combine_round(mask_sumcheck.as_ref(), main_constant, main_quadratic, batching);
        transcript.send_fields(&[constant, quadratic]);

        transcript.prove_work(cpu, pow_bits);
        let challenge = transcript.challenge_field();
        target = evaluate_round(target, constant, quadratic, challenge);
        if let Some(sumcheck) = mask_sumcheck.as_mut() {
            sumcheck.bind(challenge);
        }
        cpu.fold(&mut eq_prefix, challenge);
        cpu.fold(&mut row_dots, challenge);
        challenges.push(challenge);
    }

    assert_eq!(eq_prefix.len(), 1);
    let weights = cpu.eq_table(&challenges);
    let folded_main = fold(&weights).unwrap_or_else(|| fold_rows_parallel(cpu, main, &weights));
    assert_eq!(folded_main.len() * weights.len(), main.len());
    let folded_claim = EqFoldedClaim {
        eq: eq_suffix,
        scale: eq_prefix[0] * batching,
        mask: mask.as_ref().map(|_| mask::linear_form(&challenges)),
        target,
    };
    let folded_row = Row {
        main: folded_main,
        aux: Vec::new(),
        mask: mask.as_ref().map(|mask| mask.fold(&challenges)),
        seed: cpu.fold_rows(seeds, &weights),
    };
    (folded_claim, folded_row, challenges)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn prove_inner<F: Field, H: Hasher>(
    cpu: &Cpu,
    transcript: &mut ProverTranscript<H>,
    claim: ProverClaim<F>,
    message: Message<F>,
    folding: usize,
    pow_bits: u32,
    precomputed_main_r0: Option<(F, F)>,
    scale_final_main: bool,
) -> (ProverFoldedClaim<F>, F, Row<F>, Vec<F>) {
    let Claim { main: mut main_form, aux: mut aux_form, target } = claim;
    let Message { mut main, mut aux, mask, seeds } = message;
    assert!(folding >= 1);
    assert_eq!(main_form.len(), main.len());
    assert!(mask.as_ref().is_none_or(|mask| mask.folding() == folding));

    let (mut mask_sumcheck, batching, mut target) = start_mask(transcript, mask.as_ref(), target);
    let mut challenges = Vec::with_capacity(folding);
    let (mut main_constant, mut main_quadratic) =
        precomputed_main_r0.unwrap_or_else(|| cpu.round_coefficients(&main_form, &main));
    let (mut aux_constant, mut aux_quadratic) = cpu.round_coefficients(&aux_form, &aux);
    for round in 0..folding {
        let (constant, quadratic) = combine_round(
            mask_sumcheck.as_ref(),
            main_constant + aux_constant,
            main_quadratic + aux_quadratic,
            batching,
        );
        transcript.send_fields(&[constant, quadratic]);

        transcript.prove_work(cpu, pow_bits);
        let challenge = transcript.challenge_field();
        target = evaluate_round(target, constant, quadratic, challenge);
        if let Some(sumcheck) = mask_sumcheck.as_mut() {
            sumcheck.bind(challenge);
        }
        if round + 1 < folding {
            (main_constant, main_quadratic) = fused_fold_and_round(cpu, &mut main_form, &mut main, challenge);
            (aux_constant, aux_quadratic) = fused_fold_and_round(cpu, &mut aux_form, &mut aux, challenge);
        } else {
            let main_scale = (scale_final_main && batching != F::ONE).then_some(batching);
            let aux_scale = (batching != F::ONE).then_some(batching);
            fold_pair(cpu, &mut main_form, &mut main, challenge, main_scale);
            fold_pair(cpu, &mut aux_form, &mut aux, challenge, aux_scale);
        }
        challenges.push(challenge);
    }

    let folded_claim = FoldedClaim {
        main: main_form,
        aux: aux_form,
        mask: mask.as_ref().map(|_| mask::linear_form(&challenges)),
        target,
    };
    let folded_row = Row {
        main,
        aux,
        mask: mask.as_ref().map(|mask| mask.fold(&challenges)),
        seed: cpu.fold_rows(&seeds, &cpu.eq_table(&challenges)),
    };
    let deferred_scale = if scale_final_main { F::ONE } else { batching };
    (folded_claim, deferred_scale, folded_row, challenges)
}

pub fn prove<F: Field, H: Hasher>(
    cpu: &Cpu,
    transcript: &mut ProverTranscript<H>,
    claim: ProverClaim<F>,
    message: Message<F>,
    folding: usize,
    pow_bits: u32,
) -> (ProverFoldedClaim<F>, Row<F>, Vec<F>) {
    let (folded_claim, _, folded_row, challenges) =
        prove_inner(cpu, transcript, claim, message, folding, pow_bits, None, true);
    (folded_claim, folded_row, challenges)
}

fn read_field_pair<F: Field, H: Hasher>(transcript: &mut VerifierTranscript<H>) -> Result<(F, F)> {
    assert!(F::BYTES <= 32);
    let bytes = transcript.read_bytes(2 * F::BYTES)?;
    let error = Error::InvalidProof("a field element is not encoded canonically");
    let first = F::from_bytes(&bytes[..F::BYTES]).ok_or(error.clone())?;
    let second = F::from_bytes(&bytes[F::BYTES..]).ok_or(error)?;
    assert_eq!(bytes.len(), 2 * F::BYTES);
    Ok((first, second))
}

pub fn verify<F: Field, H: Hasher>(
    cpu: &Cpu,
    transcript: &mut VerifierTranscript<H>,
    claim: VerifierClaim<F>,
    folding: usize,
    pow_bits: u32,
    variant: Variant,
) -> Result<(VerifierFoldedClaim<F>, Vec<F>)> {
    let (folded, challenges, _) = verify_with_batching(cpu, transcript, claim, folding, pow_bits, variant)?;
    Ok((folded, challenges))
}

pub(crate) fn verify_with_batching<F: Field, H: Hasher>(
    cpu: &Cpu,
    transcript: &mut VerifierTranscript<H>,
    claim: VerifierClaim<F>,
    folding: usize,
    pow_bits: u32,
    variant: Variant,
) -> Result<(VerifierFoldedClaim<F>, Vec<F>, F)> {
    assert!(folding >= 1);
    let Claim { mut main, aux, target } = claim;
    let zero_knowledge = variant.is_zero_knowledge();
    let (batching, mut target) = if zero_knowledge {
        let mask_sum: F = transcript.read_field()?;
        let batching = transcript.challenge_field();
        (batching, mask_sum + target * batching)
    } else {
        (F::ONE, target)
    };
    let mut challenges = Vec::with_capacity(folding);
    for _ in 0..folding {
        let (constant, quadratic) = read_field_pair::<F, H>(transcript)?;
        transcript.check_work(pow_bits)?;
        let challenge = transcript.challenge_field();
        target = evaluate_round(target, constant, quadratic, challenge);
        challenges.push(challenge);
    }
    main.fix_and_scale(&challenges, batching);
    let aux = if aux.is_empty() {
        Vec::new()
    } else {
        let mut weights = cpu.eq_table_serial(&challenges);
        if zero_knowledge {
            for weight in &mut weights {
                *weight *= batching;
            }
        }
        cpu.fold_rows_serial(&aux, &weights)
    };
    assert_eq!(challenges.len(), folding);
    let mask = zero_knowledge.then(|| mask::linear_form(&challenges));
    Ok((FoldedClaim { main, aux, mask, target }, challenges, batching))
}
