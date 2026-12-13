use crate::arch::kernels;
use crate::backend::Cpu;
use crate::claim::{FoldedClaim, ProverFoldedClaim, VerifierFoldedClaim};
use crate::error::{Error, Result};
use crate::hash::{Digest, Hasher};
use crate::oracle::{Opening, Oracle, distinct_positions};
use crate::parameters::{Parameters, Stage};
use crate::reed_solomon::RsField;
use crate::transcript::{Challenges, ProverTranscript, VerifierTranscript};
use crate::witness::{Committed, Row};

fn send_masked_row<F: RsField, H: Hasher>(
    cpu: &Cpu,
    transcript: &mut ProverTranscript<H>,
    parameters: &Parameters,
    stage: &Stage,
    mask_eval: F,
    row: &Row<F>,
    mask: &Row<F>,
) -> Vec<usize> {
    assert!(stage.is_zero_knowledge());
    assert_eq!(row.main.len(), stage.main_len);
    assert_eq!(mask.main.len(), stage.main_len);
    transcript.send_field(mask_eval);
    transcript.prove_work(cpu, parameters.base_case_pow_bits);
    let combination = transcript.challenge_field();
    transcript.send_fields(&mask.add_scaled(cpu, row, combination).to_fields());

    transcript.prove_work(cpu, parameters.pow_bits);
    transcript.challenge_positions(stage.domain_size, stage.queries)
}

fn send_baseline_row<F: RsField, H: Hasher>(
    cpu: &Cpu,
    transcript: &mut ProverTranscript<H>,
    parameters: &Parameters,
    stage: &Stage,
    row: &Row<F>,
) -> Vec<usize> {
    assert!(!stage.is_zero_knowledge());
    assert_eq!(row.main.len(), stage.main_len);
    assert!(row.aux.is_empty() && row.mask.is_none() && row.seed.is_empty());
    transcript.send_fields(&row.to_fields());

    transcript.prove_work(cpu, parameters.pow_bits);
    transcript.challenge_positions(stage.domain_size, stage.queries)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn prove_with_mask_eval<F: RsField, H: Hasher>(
    cpu: &Cpu,
    transcript: &mut ProverTranscript<H>,
    parameters: &Parameters,
    stage: &Stage,
    mask_eval: F,
    row: &Row<F>,
    mask: &Row<F>,
    committed: &Committed<'_, F>,
) -> Result<()> {
    assert!(committed.base_case_mask.is_some() && committed.oracle.shape().1 == stage.domain_size);
    let positions = send_masked_row(cpu, transcript, parameters, stage, mask_eval, row, mask);
    let opening = committed.open(cpu, transcript, &positions, stage.rows())?;
    assert!(opening.entries().0.len() <= positions.len());
    Ok(())
}

pub(crate) fn prove_baseline<F: RsField, H: Hasher>(
    cpu: &Cpu,
    transcript: &mut ProverTranscript<H>,
    parameters: &Parameters,
    stage: &Stage,
    row: &Row<F>,
    committed: &Committed<'_, F>,
) -> Result<()> {
    assert!(committed.base_case_mask.is_none() && committed.oracle.shape().1 == stage.domain_size);
    let positions = send_baseline_row(cpu, transcript, parameters, stage, row);
    let opening = committed.open(cpu, transcript, &positions, stage.rows())?;
    assert!(opening.entries().0.len() <= positions.len());
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn prove<F: RsField, H: Hasher>(
    cpu: &Cpu,
    transcript: &mut ProverTranscript<H>,
    parameters: &Parameters,
    stage: &Stage,
    claim: &ProverFoldedClaim<F>,
    row: &Row<F>,
    mask: Option<&Row<F>>,
    oracle: &Oracle<F>,
) {
    assert_eq!(mask.is_some(), stage.is_zero_knowledge());
    let positions = match mask {
        Some(mask) => {
            let mask_eval = claim.evaluate(cpu, mask);
            send_masked_row(cpu, transcript, parameters, stage, mask_eval, row, mask)
        }
        None => send_baseline_row(cpu, transcript, parameters, stage, row),
    };
    assert_eq!(positions.len(), stage.queries);
    oracle.open(cpu, transcript, &positions, stage.rows());
}

pub fn verify<F: RsField, H: Hasher>(
    cpu: &Cpu,
    transcript: &mut VerifierTranscript<H>,
    parameters: &Parameters,
    stage: &Stage,
    claim: VerifierFoldedClaim<F>,
    root: &Digest,
    fold_challenges: &[F],
) -> Result<()> {
    verify_inner(cpu, transcript, parameters, stage, claim, root, fold_challenges, false)?;
    Ok(())
}

pub(crate) fn verify_deferred<F: RsField, H: Hasher>(
    cpu: &Cpu,
    transcript: &mut VerifierTranscript<H>,
    parameters: &Parameters,
    stage: &Stage,
    claim: VerifierFoldedClaim<F>,
    root: &Digest,
    fold_challenges: &[F],
) -> Result<(Vec<F>, F)> {
    verify_inner(cpu, transcript, parameters, stage, claim, root, fold_challenges, true)
}

fn parse_fields_slice<F: RsField>(bytes: &[u8], out: &mut Vec<F>) -> Result<()> {
    assert!(bytes.len().is_multiple_of(F::BYTES));
    let before = out.len();
    for chunk in bytes.chunks_exact(F::BYTES) {
        out.push(
            F::from_bytes(chunk).ok_or(Error::InvalidProof("a field element is not encoded canonically"))?,
        );
    }
    assert_eq!(out.len(), before + bytes.len() / F::BYTES);
    Ok(())
}

fn read_disclosed_polynomial<F: RsField, H: Hasher>(
    transcript: &mut VerifierTranscript<H>,
    stage: &Stage,
) -> Result<Vec<F>> {
    let dim = stage.dimension();
    assert_eq!(dim, stage.seed_len + stage.mask_len + stage.main_len + stage.aux_len);
    let len_bytes = dim.checked_mul(F::BYTES).ok_or(Error::InvalidProof("the proof is too short"))?;
    let raw = transcript.read_bytes(len_bytes)?;
    let main_end = stage.main_len * F::BYTES;
    let aux_end = main_end + stage.aux_len * F::BYTES;
    let mask_end = aux_end + stage.mask_len * F::BYTES;
    let mut polynomial = Vec::with_capacity(dim);
    parse_fields_slice(&raw[mask_end..], &mut polynomial)?;
    parse_fields_slice(&raw[aux_end..mask_end], &mut polynomial)?;
    parse_fields_slice(&raw[..main_end], &mut polynomial)?;
    parse_fields_slice(&raw[main_end..aux_end], &mut polynomial)?;
    assert_eq!(polynomial.len(), dim);
    Ok(polynomial)
}

#[allow(clippy::too_many_arguments)]
fn verify_baseline<F: RsField, H: Hasher>(
    cpu: &Cpu,
    transcript: &mut VerifierTranscript<H>,
    parameters: &Parameters,
    stage: &Stage,
    claim: VerifierFoldedClaim<F>,
    root: &Digest,
    fold_challenges: &[F],
    defer_initial_form: bool,
) -> Result<(Vec<F>, F)> {
    assert!(!stage.is_zero_knowledge());
    assert!(claim.aux.is_empty() && claim.mask.is_none());
    let polynomial = read_disclosed_polynomial(transcript, stage)?;
    let main_at = stage.seed_len + stage.mask_len;
    let disclosed_main = &polynomial[main_at..main_at + stage.main_len];
    let evaluated = claim.main.evaluate_rs(cpu, disclosed_main);
    if !defer_initial_form && evaluated != claim.target {
        return Err(Error::InvalidProof("the disclosed row does not satisfy the claim"));
    }
    transcript.check_work(parameters.pow_bits)?;
    let positions = transcript.challenge_positions(stage.domain_size, stage.queries);
    let unique = distinct_positions(&positions);
    let weights = cpu.eq_table_serial(fold_challenges);
    let folded = Opening::verify_folded(
        cpu,
        transcript,
        root,
        stage.domain_size,
        &unique,
        stage.rows(),
        &weights,
        None,
    )?;
    let mut evals = vec![F::ZERO; unique.len()];
    kernels::evaluate_at_batch(cpu.isa(), cpu.profile(), &polynomial, &unique, &mut evals);
    if evals != folded {
        return Err(Error::InvalidProof("an opened symbol does not match the disclosed row"));
    }
    assert_eq!(disclosed_main.len(), stage.main_len);
    let out_main = if defer_initial_form { disclosed_main.to_vec() } else { Vec::new() };
    let required = if defer_initial_form { claim.target - evaluated } else { F::ZERO };
    Ok((out_main, required))
}

#[allow(clippy::too_many_arguments)]
fn verify_inner<F: RsField, H: Hasher>(
    cpu: &Cpu,
    transcript: &mut VerifierTranscript<H>,
    parameters: &Parameters,
    stage: &Stage,
    claim: VerifierFoldedClaim<F>,
    root: &Digest,
    fold_challenges: &[F],
    defer_initial_form: bool,
) -> Result<(Vec<F>, F)> {
    assert_eq!(fold_challenges.len(), stage.folding);
    if !stage.is_zero_knowledge() {
        return verify_baseline(
            cpu,
            transcript,
            parameters,
            stage,
            claim,
            root,
            fold_challenges,
            defer_initial_form,
        );
    }
    let mask_target: F = transcript.read_field()?;
    transcript.check_work(parameters.base_case_pow_bits)?;
    let combination = transcript.challenge_field();
    let polynomial = read_disclosed_polynomial(transcript, stage)?;

    let mask_at = stage.seed_len;
    let main_at = mask_at + stage.mask_len;
    let aux_at = main_at + stage.main_len;
    let disclosed_mask = &polynomial[mask_at..main_at];
    let disclosed_main = &polynomial[main_at..aux_at];
    let disclosed_aux = &polynomial[aux_at..];

    let FoldedClaim { main, aux, mask, target } = claim;
    let mask_form = mask.as_ref().expect("zero-knowledge claim carries a mask form");
    let evaluated = main.evaluate_rs(cpu, disclosed_main)
        + kernels::inner_product(cpu.isa(), &aux, disclosed_aux)
        + kernels::inner_product(cpu.isa(), mask_form, disclosed_mask);
    let expected = mask_target + target * combination;
    if !defer_initial_form && evaluated != expected {
        return Err(Error::InvalidProof("the disclosed row does not satisfy the claim"));
    }

    transcript.check_work(parameters.pow_bits)?;
    let positions = transcript.challenge_positions(stage.domain_size, stage.queries);
    let unique = distinct_positions(&positions);
    let weights = cpu.eq_table_serial(fold_challenges);
    let mut evals = vec![F::ZERO; unique.len()];
    kernels::evaluate_at_batch(cpu.isa(), cpu.profile(), &polynomial, &unique, &mut evals);
    Opening::verify_folded(
        cpu,
        transcript,
        root,
        stage.domain_size,
        &unique,
        stage.rows(),
        &weights,
        Some((&evals, combination)),
    )?;
    assert_eq!(disclosed_main.len(), stage.main_len);
    let out_main = if defer_initial_form { disclosed_main.to_vec() } else { Vec::new() };
    let required = if defer_initial_form { expected - evaluated } else { F::ZERO };
    Ok((out_main, required))
}
