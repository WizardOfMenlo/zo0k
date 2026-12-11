use crate::arch::kernels;
use crate::backend::Cpu;
use crate::claim::{FoldedClaim, ProverFoldedClaim, VerifierFoldedClaim};
use crate::error::{Error, Result};
use crate::hash::{Digest, Hasher};
use crate::oracle::{Opening, Oracle};
use crate::parallel;
use crate::parameters::{Parameters, Stage};
use crate::reed_solomon::RsField;
use crate::transcript::{Challenges, ProverTranscript, VerifierTranscript};
use crate::witness::{Committed, Row};

const PARALLEL_VERIFY_OPS: usize = 1 << 12;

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

fn verify_baseline_openings<F: RsField>(
    cpu: &Cpu,
    opening: &Opening<F>,
    polynomial: &[F],
    weights: &[F],
) -> Result<()> {
    let isa = cpu.isa();
    let (positions, columns) = opening.entries();
    assert_eq!(positions.len(), columns.len());
    assert!(!polynomial.is_empty());
    let mismatch = |index: usize| {
        let folded = kernels::inner_product(isa, &columns[index], weights);
        kernels::evaluate_at(isa, polynomial, positions[index]) != folded
    };
    let ops = positions.len().saturating_mul(polynomial.len().saturating_add(weights.len()));
    let failed = if ops < PARALLEL_VERIFY_OPS || positions.len() < 2 {
        (0..positions.len()).any(mismatch)
    } else {
        parallel::find_first(0..positions.len(), 1, mismatch).is_some()
    };
    if failed {
        return Err(Error::InvalidProof("an opened symbol does not match the disclosed row"));
    }
    Ok(())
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
    let disclosed = Row::from_fields(stage, &transcript.read_fields(stage.dimension())?);
    let evaluated = claim.main.evaluate_rs(cpu, &disclosed.main);
    if !defer_initial_form && evaluated != claim.target {
        return Err(Error::InvalidProof("the disclosed row does not satisfy the claim"));
    }
    transcript.check_work(parameters.pow_bits)?;
    let positions = transcript.challenge_positions(stage.domain_size, stage.queries);
    let opening =
        Opening::read(cpu, transcript, root, stage.domain_size, &positions, stage.rows(), |_, _| Vec::new())?;
    let weights = cpu.eq_table(fold_challenges);
    verify_baseline_openings(cpu, &opening, &disclosed.polynomial(), &weights)?;
    assert_eq!(disclosed.main.len(), stage.main_len);
    let required = if defer_initial_form { claim.target - evaluated } else { F::ZERO };
    Ok((disclosed.main, required))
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
    let disclosed = Row::from_fields(stage, &transcript.read_fields(stage.dimension())?);

    let FoldedClaim { main, aux, mask, target } = claim;
    let mask_form = mask.as_ref().expect("zero-knowledge claim carries a mask form");
    let disclosed_mask = disclosed.mask.as_ref().expect("zero-knowledge row carries a mask");
    let evaluated = main.evaluate_rs(cpu, &disclosed.main)
        + cpu.inner_product(&aux, &disclosed.aux)
        + cpu.inner_product(mask_form, disclosed_mask);
    let expected = mask_target + target * combination;
    if !defer_initial_form && evaluated != expected {
        return Err(Error::InvalidProof("the disclosed row does not satisfy the claim"));
    }

    transcript.check_work(parameters.pow_bits)?;
    let positions = transcript.challenge_positions(stage.domain_size, stage.queries);
    let polynomial = disclosed.polynomial();
    let weights = cpu.eq_table(fold_challenges);
    let isa = cpu.isa();
    let mask_symbol = |position: usize, column: &[F]| {
        let folded = kernels::inner_product(isa, column, &weights);
        vec![kernels::evaluate_at(isa, &polynomial, position) - folded * combination]
    };
    Opening::read(cpu, transcript, root, stage.domain_size, &positions, stage.rows(), mask_symbol)?;
    assert_eq!(disclosed.main.len(), stage.main_len);
    let required = if defer_initial_form { expected - evaluated } else { F::ZERO };
    Ok((disclosed.main, required))
}
