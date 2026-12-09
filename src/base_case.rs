use crate::claim::{FoldedClaim, ProverFoldedClaim, VerifierFoldedClaim};
use crate::error::{Error, Result};
use crate::hash::{Digest, Hasher};
use crate::oracle::{Opening, Oracle};
use crate::parallel;
use crate::parameters::{Parameters, Stage};
use crate::polynomial::{eq_table, inner_product};
use crate::reed_solomon::RsField;
use crate::transcript::{Challenges, ProverTranscript, VerifierTranscript};
use crate::witness::Row;

const PARALLEL_VERIFY_OPS: usize = 1 << 12;

pub(crate) fn prove_with_mask_eval<F: RsField, H: Hasher>(
    transcript: &mut ProverTranscript<H>,
    parameters: &Parameters,
    stage: &Stage,
    mask_eval: F,
    row: &Row<F>,
    mask: &Row<F>,
    oracle: &Oracle<F>,
) {
    assert!(stage.is_zero_knowledge());
    assert_eq!(row.main.len(), stage.main_len);
    assert_eq!(mask.main.len(), stage.main_len);
    transcript.send_field(mask_eval);
    transcript.prove_work(parameters.base_case_pow_bits);
    let combination = transcript.challenge_field();
    transcript.send_fields(&mask.add_scaled(row, combination).to_fields());

    transcript.prove_work(parameters.pow_bits);
    let positions = transcript.challenge_positions(stage.domain_size, stage.queries);
    oracle.open(transcript, &positions, stage.rows());
}

pub(crate) fn prove_baseline<F: RsField, H: Hasher>(
    transcript: &mut ProverTranscript<H>,
    parameters: &Parameters,
    stage: &Stage,
    row: &Row<F>,
    oracle: &Oracle<F>,
) {
    assert!(!stage.is_zero_knowledge());
    assert_eq!(row.main.len(), stage.main_len);
    assert!(row.aux.is_empty() && row.mask.is_none() && row.seed.is_empty());
    transcript.send_fields(&row.to_fields());

    transcript.prove_work(parameters.pow_bits);
    let positions = transcript.challenge_positions(stage.domain_size, stage.queries);
    oracle.open(transcript, &positions, stage.rows());
}

pub fn prove<F: RsField, H: Hasher>(
    transcript: &mut ProverTranscript<H>,
    parameters: &Parameters,
    stage: &Stage,
    claim: &ProverFoldedClaim<F>,
    row: &Row<F>,
    mask: Option<&Row<F>>,
    oracle: &Oracle<F>,
) {
    assert_eq!(mask.is_some(), stage.is_zero_knowledge());
    match mask {
        Some(mask) => {
            prove_with_mask_eval(transcript, parameters, stage, claim.evaluate(mask), row, mask, oracle)
        }
        None => prove_baseline(transcript, parameters, stage, row, oracle),
    }
}

pub fn verify<F: RsField, H: Hasher>(
    transcript: &mut VerifierTranscript<H>,
    parameters: &Parameters,
    stage: &Stage,
    claim: VerifierFoldedClaim<F>,
    root: &Digest,
    fold_challenges: &[F],
) -> Result<()> {
    verify_inner(transcript, parameters, stage, claim, root, fold_challenges, false)?;
    Ok(())
}

pub(crate) fn verify_deferred<F: RsField, H: Hasher>(
    transcript: &mut VerifierTranscript<H>,
    parameters: &Parameters,
    stage: &Stage,
    claim: VerifierFoldedClaim<F>,
    root: &Digest,
    fold_challenges: &[F],
) -> Result<(Vec<F>, F)> {
    verify_inner(transcript, parameters, stage, claim, root, fold_challenges, true)
}

fn verify_baseline_openings<F: RsField>(opening: &Opening<F>, polynomial: &[F], weights: &[F]) -> Result<()> {
    let (positions, columns) = opening.entries();
    assert_eq!(positions.len(), columns.len());
    assert!(!polynomial.is_empty());
    let mismatch = |index: usize| {
        let folded = F::inner_product_slice(&columns[index], weights);
        F::evaluate_at(polynomial, positions[index]) != folded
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

fn verify_baseline<F: RsField, H: Hasher>(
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
    let evaluated = claim.main.evaluate_rs(&disclosed.main);
    if !defer_initial_form && evaluated != claim.target {
        return Err(Error::InvalidProof("the disclosed row does not satisfy the claim"));
    }
    transcript.check_work(parameters.pow_bits)?;
    let positions = transcript.challenge_positions(stage.domain_size, stage.queries);
    let opening =
        Opening::read(transcript, root, stage.domain_size, &positions, stage.rows(), |_, _| Vec::new())?;
    let weights = eq_table(fold_challenges);
    verify_baseline_openings(&opening, &disclosed.polynomial(), &weights)?;
    assert_eq!(disclosed.main.len(), stage.main_len);
    let required = if defer_initial_form { claim.target - evaluated } else { F::ZERO };
    Ok((disclosed.main, required))
}

fn verify_inner<F: RsField, H: Hasher>(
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
    let evaluated = main.evaluate_rs(&disclosed.main)
        + inner_product(&aux, &disclosed.aux)
        + inner_product(mask_form, disclosed_mask);
    let expected = mask_target + target * combination;
    if !defer_initial_form && evaluated != expected {
        return Err(Error::InvalidProof("the disclosed row does not satisfy the claim"));
    }

    transcript.check_work(parameters.pow_bits)?;
    let positions = transcript.challenge_positions(stage.domain_size, stage.queries);
    let polynomial = disclosed.polynomial();
    let weights = eq_table(fold_challenges);
    let mask_symbol = |position: usize, column: &[F]| {
        let folded = F::inner_product_slice(column, &weights);
        vec![F::evaluate_at(&polynomial, position) - folded * combination]
    };
    Opening::read(transcript, root, stage.domain_size, &positions, stage.rows(), mask_symbol)?;
    assert_eq!(disclosed.main.len(), stage.main_len);
    let required = if defer_initial_form { expected - evaluated } else { F::ZERO };
    Ok((disclosed.main, required))
}
