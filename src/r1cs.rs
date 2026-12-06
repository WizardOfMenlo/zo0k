use std::sync::Arc;

use crate::hash::Domain;
use crate::polynomial::{eq_table, fold};
use crate::transcript::{Challenges, ProverTranscript, VerifierTranscript};
use crate::{Blake3, Commitment, Digest, Error, Field, Hasher, Proof, Protocol, Result, Rng, RsField};

const DEGREE: usize = 6;
const OUTER_POWERS: usize = DEGREE - 1;
const MATRIX_COUNT: usize = 3;
const PROTOCOL_LABEL: &[u8] = b"zo0k/r1cs/degree-6/v2";

type Round<F> = [F; DEGREE];
type OuterMask<F> = [F; OUTER_POWERS];

#[derive(Clone, Copy, Debug)]
pub struct SparseEntry<F> {
    pub row: usize,
    pub column: usize,
    pub value: F,
}

pub struct SparseMatrix<F> {
    rows: usize,
    columns: usize,
    entries: Vec<SparseEntry<F>>,
}

impl<F: Field> SparseMatrix<F> {
    pub fn new(rows: usize, columns: usize, mut entries: Vec<SparseEntry<F>>) -> Result<Self> {
        if entries.iter().any(|entry| entry.row >= rows || entry.column >= columns) {
            return Err(Error::InvalidInput("sparse matrix entry out of bounds"));
        }
        entries.sort_unstable_by_key(|entry| (entry.row, entry.column));
        let mut distinct = 0;
        for i in 0..entries.len() {
            let entry = entries[i];
            if distinct > 0 {
                let previous = &mut entries[distinct - 1];
                if (previous.row, previous.column) == (entry.row, entry.column) {
                    previous.value += entry.value;
                    continue;
                }
            }
            entries[distinct] = entry;
            distinct += 1;
        }
        assert!(distinct <= entries.len());
        entries.truncate(distinct);
        entries.retain(|entry| entry.value != F::ZERO);
        debug_assert!(
            entries.windows(2).all(|pair| { (pair[0].row, pair[0].column) < (pair[1].row, pair[1].column) })
        );
        Ok(Self { rows, columns, entries })
    }
}

pub struct R1cs<F> {
    public_input: Vec<F>,
    witness_len: usize,
    matrices: [SparseMatrix<F>; MATRIX_COUNT],
    half_len: usize,
    rounds: usize,
    commitment_len: usize,
    digest: Digest,
}

impl<F: Field> R1cs<F> {
    pub fn new(
        public_input: Vec<F>,
        witness_len: usize,
        a: SparseMatrix<F>,
        b: SparseMatrix<F>,
        c: SparseMatrix<F>,
    ) -> Result<Self> {
        let columns = public_input
            .len()
            .checked_add(witness_len)
            .ok_or(Error::InvalidInput("R1CS column count overflows"))?;
        let rows = a.rows;
        let matrices = [a, b, c];
        if matrices.iter().any(|matrix| matrix.rows != rows || matrix.columns != columns) {
            return Err(Error::InvalidInput(
                "R1CS matrices must have the same dimensions and match the input",
            ));
        }
        let size_error = Error::InvalidInput("R1CS dimensions overflow");
        let half_len = rows
            .div_ceil(2)
            .max(columns - witness_len)
            .max(witness_len)
            .max(1)
            .checked_next_power_of_two()
            .ok_or_else(|| size_error.clone())?;
        let rounds = half_len.ilog2() as usize + 1;
        let mask_len = MATRIX_COUNT + (rounds + 1) * OUTER_POWERS;
        let commitment_len =
            half_len.checked_add(mask_len).and_then(usize::checked_next_power_of_two).ok_or(size_error)?;
        if commitment_len > (isize::MAX as usize) / std::mem::size_of::<F>() {
            return Err(Error::InvalidInput("R1CS dimensions exceed the field table limit"));
        }
        let digest = instance_digest(&public_input, witness_len, &matrices);
        assert_eq!(1 << rounds, half_len * 2);
        assert!(commitment_len >= half_len + mask_len);
        Ok(Self { public_input, witness_len, matrices, half_len, rounds, commitment_len, digest })
    }

    pub fn num_variables(&self) -> usize {
        self.commitment_len.ilog2() as usize
    }

    fn evaluate_matrices(&self, alpha: &[F]) -> Result<ProverMatrixEvaluations<'_, F>> {
        if alpha.len() != self.rounds {
            return Err(Error::InvalidInput("public matrix evaluation point has the wrong dimension"));
        }
        let weights = eq_table(alpha);
        let mut witness_coefficients = std::array::from_fn(|_| vec![F::ZERO; self.witness_len]);
        let mut public_products = [F::ZERO; MATRIX_COUNT];
        assert_eq!(weights.len(), 2 * self.half_len);
        for (index, matrix) in self.matrices.iter().enumerate() {
            for entry in &matrix.entries {
                let weighted_entry = weights[entry.row] * entry.value;
                if entry.column < self.public_input.len() {
                    public_products[index] += weighted_entry * self.public_input[entry.column];
                } else {
                    witness_coefficients[index][entry.column - self.public_input.len()] += weighted_entry;
                }
            }
        }
        assert!(witness_coefficients.iter().all(|coefficients| coefficients.len() <= self.half_len));
        Ok(ProverMatrixEvaluations {
            instance: self,
            alpha: alpha.to_vec(),
            witness_coefficients,
            public_products,
        })
    }

    pub fn evaluate_public_inputs(&self, alpha: &[F]) -> Result<PublicInputEvaluations<'_, F>> {
        if alpha.len() != self.rounds {
            return Err(Error::InvalidInput("public input evaluation point has the wrong dimension"));
        }
        let mut products = [F::ZERO; MATRIX_COUNT];
        for (product, matrix) in products.iter_mut().zip(&self.matrices) {
            for entry in &matrix.entries {
                if let Some(&input) = self.public_input.get(entry.column) {
                    *product += eq_at_index(alpha, entry.row) * entry.value * input;
                }
            }
        }
        assert_eq!(alpha.len(), self.rounds);
        assert!(self.public_input.len() <= self.half_len);
        Ok(PublicInputEvaluations { instance: self, alpha: alpha.to_vec(), products })
    }

    pub fn evaluate_witness_matrices(
        &self,
        query: &PendingMatrixCheck<'_, F>,
    ) -> Result<WitnessMatrixEvaluation<F>> {
        if !std::ptr::eq(self, query.instance) {
            return Err(Error::InvalidInput(
                "the deferred matrix query belongs to a different R1CS instance",
            ));
        }
        assert_eq!(query.reduced.alpha.len(), self.rounds);
        assert!(self.witness_len <= self.half_len);
        let mut value = F::ZERO;
        for (matrix, &batching) in self.matrices.iter().zip(&query.reduced.batching) {
            for entry in &matrix.entries {
                if let Some(column) = entry.column.checked_sub(self.public_input.len()) {
                    let row_weight = eq_at_index(&query.reduced.alpha, entry.row);
                    let column_weight =
                        folded_index(&query.folding_challenges, &query.disclosed_main, column);
                    value += batching * row_weight * entry.value * column_weight;
                }
            }
        }
        Ok(WitnessMatrixEvaluation { identity: Arc::clone(&query.identity), value })
    }

    fn products(&self, witness: &[F]) -> Result<[Vec<F>; MATRIX_COUNT]> {
        if witness.len() != self.witness_len {
            return Err(Error::InvalidInput("the R1CS witness has the wrong length"));
        }
        let mut products = std::array::from_fn(|_| vec![F::ZERO; 2 * self.half_len]);
        for (matrix, product) in self.matrices.iter().zip(&mut products) {
            for entry in &matrix.entries {
                let value = if entry.column < self.public_input.len() {
                    self.public_input[entry.column]
                } else {
                    witness[entry.column - self.public_input.len()]
                };
                product[entry.row] += entry.value * value;
            }
        }
        let [a, b, c] = &products;
        assert_eq!(a.len(), 1 << self.rounds);
        assert_eq!(a.len(), b.len());
        if a.iter().zip(b).zip(c).any(|((&a, &b), &c)| a * b != c) {
            return Err(Error::InvalidInput("the witness does not satisfy the R1CS instance"));
        }
        Ok(products)
    }
}

fn instance_digest<F: Field>(
    public_input: &[F],
    witness_len: usize,
    matrices: &[SparseMatrix<F>; MATRIX_COUNT],
) -> Digest {
    assert!(F::BYTES <= 32);
    let mut hash = Blake3::new(Domain::Transcript);
    hash.update(PROTOCOL_LABEL);
    hash.update(F::NAME.as_bytes());
    hash.update(&public_input.len().to_le_bytes());
    hash.update(&witness_len.to_le_bytes());
    let mut encoding = [0; 32];
    let mut hash_field = |hash: &mut Blake3, value: F| {
        value.write_bytes(&mut encoding[..F::BYTES]);
        hash.update(&encoding[..F::BYTES]);
    };
    for &value in public_input {
        hash_field(&mut hash, value);
    }
    for matrix in matrices {
        assert_eq!(matrix.columns, public_input.len() + witness_len);
        hash.update(&matrix.rows.to_le_bytes());
        hash.update(&matrix.entries.len().to_le_bytes());
        for entry in &matrix.entries {
            hash.update(&entry.row.to_le_bytes());
            hash.update(&entry.column.to_le_bytes());
            hash_field(&mut hash, entry.value);
        }
    }
    hash.finalize()
}

struct ProverMatrixEvaluations<'a, F> {
    instance: &'a R1cs<F>,
    alpha: Vec<F>,
    witness_coefficients: [Vec<F>; MATRIX_COUNT],
    public_products: [F; MATRIX_COUNT],
}

pub struct PublicInputEvaluations<'a, F> {
    instance: &'a R1cs<F>,
    alpha: Vec<F>,
    products: [F; MATRIX_COUNT],
}

#[must_use = "the folded matrix evaluation and final equality are still pending"]
pub struct PendingMatrixCheck<'a, F> {
    instance: &'a R1cs<F>,
    reduced: ReducedClaim<F>,
    folding_challenges: Vec<F>,
    disclosed_main: Vec<F>,
    scale: F,
    required: F,
    identity: Arc<()>,
}

pub struct WitnessMatrixEvaluation<F> {
    identity: Arc<()>,
    value: F,
}

#[must_use = "the zo0k opening and public matrix evaluations are still pending"]
pub struct PendingVerification<'a, F, H> {
    instance: &'a R1cs<F>,
    protocol: &'a Protocol<F, H>,
    transcript: VerifierTranscript<'a, H>,
    commitment: Commitment,
    reduced: ReducedClaim<F>,
}

impl<F> PendingMatrixCheck<'_, F> {
    pub fn alpha(&self) -> &[F] {
        &self.reduced.alpha
    }

    pub fn batching_coefficients(&self) -> &[F] {
        &self.reduced.batching[..MATRIX_COUNT]
    }

    pub fn folding_challenges(&self) -> &[F] {
        &self.folding_challenges
    }

    pub fn disclosed_main(&self) -> &[F] {
        &self.disclosed_main
    }
}

impl<F, H> PendingVerification<'_, F, H> {
    pub fn alpha(&self) -> &[F] {
        &self.reduced.alpha
    }
}

struct ReducedClaim<F> {
    alpha: Vec<F>,
    batching: [F; MATRIX_COUNT + 1],
    values: [F; MATRIX_COUNT],
    mask_value: F,
}

impl<F: Field> ReducedClaim<F> {
    fn new(
        transcript: &mut impl Challenges,
        alpha: Vec<F>,
        beta: &[F],
        eta: F,
        values: [F; MATRIX_COUNT],
        target: F,
    ) -> Self {
        assert!(!alpha.is_empty());
        assert_eq!(alpha.len(), beta.len());
        let gamma: F = transcript.challenge_field();
        let gamma_sq = gamma * gamma;
        let batching = [F::ONE, gamma, gamma_sq, gamma_sq * gamma];
        let [a, b, c] = values;
        let equality =
            alpha.iter().zip(beta).fold(F::ONE, |acc, (&x, &y)| acc * ((F::ONE - x) * (F::ONE - y) + x * y));
        let mask_value = target - eta * (a * b - c) * equality;
        Self { alpha, batching, values, mask_value }
    }

    fn linear_claim(&self, evaluations: ProverMatrixEvaluations<'_, F>) -> (Vec<F>, F) {
        let instance = evaluations.instance;
        assert_eq!(self.alpha, evaluations.alpha);
        assert_eq!(self.alpha.len(), instance.rounds);
        let mut coefficients = vec![F::ZERO; instance.commitment_len];
        for (&weight, witness_coefficients) in self.batching.iter().zip(&evaluations.witness_coefficients) {
            for (dest, &value) in coefficients.iter_mut().zip(witness_coefficients) {
                *dest += weight * value;
            }
        }
        self.with_mask_coefficients(instance.half_len, |index, value| coefficients[index] = value);
        (coefficients, self.target(&evaluations.public_products))
    }

    fn target(&self, public_products: &[F; MATRIX_COUNT]) -> F {
        self.values
            .iter()
            .zip(public_products)
            .zip(&self.batching)
            .fold(self.batching[MATRIX_COUNT] * self.mask_value, |target, ((&value, &public), &weight)| {
                target + weight * (value - public)
            })
    }

    fn with_mask_coefficients(&self, offset: usize, mut visit: impl FnMut(usize, F)) {
        assert!(offset.is_power_of_two());
        assert!(!self.alpha.is_empty());
        let last = self.alpha[self.alpha.len() - 1];
        let inner_factor = last * last - last;
        for (index, &weight) in self.batching[..MATRIX_COUNT].iter().enumerate() {
            visit(offset + index, weight * inner_factor);
        }
        let powers = power_sums(&self.alpha);
        let mut suffix_product = self.batching[MATRIX_COUNT];
        for index in (0..=self.alpha.len()).rev() {
            let start = offset + MATRIX_COUNT + index * OUTER_POWERS;
            for (degree, &power) in powers.iter().enumerate() {
                visit(start + degree, suffix_product * power);
            }
            if index > 0 {
                suffix_product *= self.alpha[index - 1];
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct RoundSoundness {
    pub opening_bits: f64,
    pub reduction_bits: f64,
    pub total_bits: f64,
}

pub fn round_soundness<F: RsField, H: Hasher>(
    instance: &R1cs<F>,
    protocol: &Protocol<F, H>,
) -> Result<RoundSoundness> {
    check_dimensions(instance, protocol)?;
    let opening = crate::soundness::Soundness::new(protocol.layout(), protocol.parameters(), F::BITS)?;
    let field_size = 2f64.powi(F::BITS as i32);
    let list_size = opening.codes[0].list_size;
    let rounds = instance.rounds;
    assert!(rounds > 0);
    assert!(F::BITS >= 128);
    let zerocheck = (rounds + 1) as f64 / field_size;
    let sumcheck =
        ((rounds - 1) * (DEGREE - 1)) as f64 / field_size + (DEGREE - 1) as f64 / (field_size - 2.0);
    let batching = MATRIX_COUNT as f64 / field_size;
    let reduction_error = list_size * (zerocheck + sumcheck + batching) * (1.0 + 1e-12);
    let total_error = (2f64.powf(-opening.total_bits) + reduction_error) * (1.0 + 1e-12);
    Ok(RoundSoundness {
        opening_bits: opening.total_bits,
        reduction_bits: -reduction_error.log2(),
        total_bits: -total_error.log2(),
    })
}

fn check_dimensions<F: RsField, H: Hasher>(instance: &R1cs<F>, protocol: &Protocol<F, H>) -> Result<()> {
    if protocol.parameters().num_variables != instance.num_variables() {
        return Err(Error::InvalidInput("the zo0k parameters do not match the padded R1CS commitment"));
    }
    Ok(())
}

fn statement<F: RsField, H: Hasher>(instance: &R1cs<F>, protocol: &Protocol<F, H>) -> Result<Vec<u8>> {
    let bits = round_soundness(instance, protocol)?.total_bits;
    let target = protocol.parameters().security_bits;
    if !bits.is_finite() || bits < f64::from(target) {
        return Err(Error::InvalidParameters(format!(
            "the R1CS round-by-round error is 2^-{bits:.2}, above the target 2^-{target}"
        )));
    }
    assert!(!H::NAME.is_empty());
    assert!(!F::NAME.is_empty());
    let labels = [PROTOCOL_LABEL, F::NAME.as_bytes(), b"/", H::NAME.as_bytes(), b"/"].concat();
    Ok([labels.as_slice(), &instance.digest, &protocol.parameters().to_bytes()].concat())
}

fn powers<F: Field>(value: F) -> OuterMask<F> {
    let square = value * value;
    [F::ONE, value, square, square * value, square * square]
}

fn power_sums<F: Field>(point: &[F]) -> OuterMask<F> {
    let mut sums = [F::ZERO; OUTER_POWERS];
    sums[0] = F::ONE;
    for &value in point {
        for (sum, power) in sums[1..].iter_mut().zip(powers(value).into_iter().skip(1)) {
            *sum += power;
        }
    }
    sums
}

fn mask_round<F: Field>(masks: &[OuterMask<F>], prefix: &[F]) -> Round<F> {
    let index = prefix.len();
    assert!(masks.len() >= index + 2);
    let suffix_len = masks.len() - index - 2;
    let prefix_sums = power_sums(prefix);
    let mut result = [F::ZERO; DEGREE];
    let mut prefix_product = F::ONE;
    assert_eq!(prefix_sums[0], F::ONE);
    for (start, mask) in masks.iter().enumerate().rev() {
        let free = start.saturating_sub(index + 1);
        let forced = suffix_len - free;
        let shift = usize::from(start <= index);
        if start < index {
            prefix_product *= prefix[start];
        }
        let count = F::from_integer(1 << free);
        let weight_sum =
            if free == 0 { F::ZERO } else { F::from_integer(free) * F::from_integer(1 << (free - 1)) };
        result[shift] += prefix_product * mask[0] * count;
        for exponent in 1..OUTER_POWERS {
            let constant = count * (prefix_sums[exponent] + F::from_integer(forced)) + weight_sum;
            let scale = prefix_product * mask[exponent];
            result[shift] += scale * constant;
            result[shift + exponent] += scale * count;
        }
    }
    result
}

fn round_evaluate<F: Field>(polynomial: &Round<F>, point: F) -> F {
    polynomial.iter().rev().fold(F::ZERO, |value, &coefficient| value * point + coefficient)
}

fn round_boolean_sum<F: Field>(polynomial: &Round<F>) -> F {
    polynomial[0] + polynomial.iter().copied().fold(F::ZERO, |sum, coefficient| sum + coefficient)
}

fn round_challenge<F: Field>(transcript: &mut impl Challenges, last: bool) -> Result<F> {
    if !last {
        return Ok(transcript.challenge_field());
    }
    let mut stream = transcript.challenge_stream();
    for _ in 0..128 {
        let value = F::sample(|bytes| stream.fill(bytes));
        if value != F::ZERO && value != F::ONE {
            return Ok(value);
        }
    }
    Err(Error::InvalidProof("could not sample a non-Boolean R1CS challenge"))
}

fn linear<F: Field>(table: &[F], index: usize, half: usize) -> [F; 2] {
    [table[index], table[index + half] - table[index]]
}

fn folding_round<F: Field>(
    products: &[Vec<F>; MATRIX_COUNT],
    equality: &[F],
    inner_masks: &[F; MATRIX_COUNT],
) -> Round<F> {
    let half = equality.len() / 2;
    assert!(half > 0 && half.is_power_of_two());
    assert!(products.iter().all(|product| product.len() == equality.len()));
    let mut round = [F::ZERO; DEGREE];
    for index in 0..half {
        let [a, b, c] = std::array::from_fn(|matrix| {
            let [constant, slope] = linear(&products[matrix], index, half);
            let mask = if half == 1 { inner_masks[matrix] } else { F::ZERO };
            [constant, slope - mask, mask]
        });
        let mut residual = [a[0] * b[0] - c[0], a[0] * b[1] + a[1] * b[0] - c[1], F::ZERO, F::ZERO, F::ZERO];
        if half == 1 {
            residual[2] = a[0] * b[2] + a[1] * b[1] + a[2] * b[0] - c[2];
            residual[3] = a[1] * b[2] + a[2] * b[1];
            residual[4] = a[2] * b[2];
        } else {
            residual[2] = a[1] * b[1];
        }
        let [constant, slope] = linear(equality, index, half);
        for (degree, &coefficient) in residual[..if half == 1 { 5 } else { 3 }].iter().enumerate() {
            round[degree] += coefficient * constant;
            round[degree + 1] += coefficient * slope;
        }
    }
    round
}

fn prove_reduction<F: Field, H: Hasher>(
    transcript: &mut ProverTranscript<H>,
    mut products: [Vec<F>; MATRIX_COUNT],
    inner_masks: [F; MATRIX_COUNT],
    outer_masks: &[OuterMask<F>],
) -> Result<ReducedClaim<F>> {
    let rounds = outer_masks.len() - 1;
    let mut polynomial = mask_round(outer_masks, &[]);
    transcript.send_field(round_boolean_sum(&polynomial));
    let eta: F = transcript.challenge_field();
    let beta: Vec<F> = transcript.challenge_fields(rounds);
    let mut equality = eq_table(&beta);
    let mut alpha = Vec::with_capacity(rounds);
    let mut target = F::ZERO;
    for index in 0..rounds {
        if index != 0 {
            polynomial = mask_round(outer_masks, &alpha);
        }
        for (coefficient, from_constraints) in
            polynomial.iter_mut().zip(folding_round(&products, &equality, &inner_masks))
        {
            *coefficient += eta * from_constraints;
        }
        transcript.send_fields(&polynomial);
        let point = round_challenge(transcript, index + 1 == rounds)?;
        alpha.push(point);
        target = round_evaluate(&polynomial, point);
        for product in &mut products {
            fold(product, point);
        }
        fold(&mut equality, point);
    }
    assert_eq!(equality.len(), 1);
    assert!(products.iter().all(|product| product.len() == 1));
    let last = alpha[rounds - 1];
    let values = std::array::from_fn(|index| products[index][0] + inner_masks[index] * (last * last - last));
    transcript.send_fields(&values);
    Ok(ReducedClaim::new(transcript, alpha, &beta, eta, values, target))
}

pub fn prove<F: RsField, H: Hasher>(
    instance: &R1cs<F>,
    protocol: &Protocol<F, H>,
    witness: &[F],
    rng: &mut Rng,
) -> Result<Proof> {
    let statement = statement(instance, protocol)?;
    let products = instance.products(witness)?;
    let inner_masks: [F; MATRIX_COUNT] = std::array::from_fn(|_| rng.field());
    let outer_masks: Vec<OuterMask<F>> =
        (0..=instance.rounds).map(|_| std::array::from_fn(|_| rng.field())).collect();
    let mut table = vec![F::ZERO; instance.commitment_len];
    let offset = instance.half_len;
    assert!(witness.len() <= offset);
    assert_eq!(outer_masks.len(), instance.rounds + 1);
    table[..witness.len()].copy_from_slice(witness);
    table[offset..offset + MATRIX_COUNT].copy_from_slice(&inner_masks);
    for (index, mask) in outer_masks.iter().enumerate() {
        let start = offset + MATRIX_COUNT + index * OUTER_POWERS;
        table[start..start + OUTER_POWERS].copy_from_slice(mask);
    }
    let (commitment, committed_witness) = protocol.commit(table, rng)?;
    let mut transcript = ProverTranscript::new(&statement);
    transcript.send_digest(&commitment.0);
    let reduced = prove_reduction(&mut transcript, products, inner_masks, &outer_masks)?;
    let evaluations = instance.evaluate_matrices(&reduced.alpha)?;
    let (coefficients, target) = reduced.linear_claim(evaluations);
    protocol.prove_linear_in_transcript(transcript, committed_witness, coefficients, target, rng)
}

pub fn start_verify<'a, F: RsField, H: Hasher>(
    instance: &'a R1cs<F>,
    protocol: &'a Protocol<F, H>,
    proof: &'a Proof,
) -> Result<PendingVerification<'a, F, H>> {
    let mut transcript = VerifierTranscript::new(&statement(instance, protocol)?, &proof.0);
    let commitment = Commitment(transcript.read_digest()?);
    let mut target = transcript.read_field()?;
    let eta = transcript.challenge_field();
    let beta = transcript.challenge_fields(instance.rounds);
    let mut alpha = Vec::with_capacity(instance.rounds);
    for index in 0..instance.rounds {
        let polynomial = transcript
            .read_fields(DEGREE)?
            .try_into()
            .map_err(|_| Error::InvalidProof("the R1CS sumcheck polynomial has the wrong length"))?;
        if round_boolean_sum(&polynomial) != target {
            return Err(Error::InvalidProof("the R1CS sumcheck round does not match the claimed sum"));
        }
        let point = round_challenge(&mut transcript, index + 1 == instance.rounds)?;
        alpha.push(point);
        target = round_evaluate(&polynomial, point);
    }
    assert_eq!(alpha.len(), beta.len());
    assert_eq!(alpha.len(), instance.rounds);
    let values = transcript
        .read_fields(MATRIX_COUNT)?
        .try_into()
        .map_err(|_| Error::InvalidProof("the R1CS evaluation vector has the wrong length"))?;
    let reduced = ReducedClaim::new(&mut transcript, alpha, &beta, eta, values, target);
    Ok(PendingVerification { instance, protocol, transcript, commitment, reduced })
}

pub fn prepare_opening<'a, F: RsField, H: Hasher>(
    pending: PendingVerification<'a, F, H>,
    evaluations: PublicInputEvaluations<'_, F>,
) -> Result<PendingMatrixCheck<'a, F>> {
    if !std::ptr::eq(pending.instance, evaluations.instance) || pending.alpha() != evaluations.alpha {
        return Err(Error::InvalidInput("the public input evaluations do not match the pending R1CS query"));
    }
    let target = pending.reduced.target(&evaluations.products);
    let deferred =
        pending.protocol.verify_deferred_in_transcript(pending.transcript, &pending.commitment, target)?;
    assert!(deferred.disclosed_main.len().is_power_of_two());
    assert_eq!(
        deferred.folding_challenges.len() + deferred.disclosed_main.len().ilog2() as usize,
        pending.instance.num_variables()
    );
    let mut mask_value = F::ZERO;
    pending.reduced.with_mask_coefficients(pending.instance.half_len, |index, coefficient| {
        mask_value +=
            coefficient * folded_index(&deferred.folding_challenges, &deferred.disclosed_main, index);
    });
    Ok(PendingMatrixCheck {
        instance: pending.instance,
        reduced: pending.reduced,
        folding_challenges: deferred.folding_challenges,
        disclosed_main: deferred.disclosed_main,
        scale: deferred.scale,
        required: deferred.required - deferred.scale * mask_value,
        identity: Arc::new(()),
    })
}

pub fn finish_verify<F: Field>(
    pending: PendingMatrixCheck<'_, F>,
    evaluation: WitnessMatrixEvaluation<F>,
) -> Result<()> {
    if !Arc::ptr_eq(&pending.identity, &evaluation.identity) {
        return Err(Error::InvalidInput(
            "the witness matrix evaluation belongs to a different deferred query",
        ));
    }
    if pending.scale * evaluation.value != pending.required {
        return Err(Error::InvalidProof(
            "the deferred witness matrix evaluation does not match the zo0k opening",
        ));
    }
    Ok(())
}

pub fn verify<F: RsField, H: Hasher>(
    instance: &R1cs<F>,
    protocol: &Protocol<F, H>,
    proof: &Proof,
) -> Result<()> {
    let pending = start_verify(instance, protocol, proof)?;
    let public = instance.evaluate_public_inputs(pending.alpha())?;
    let query = prepare_opening(pending, public)?;
    let folded = instance.evaluate_witness_matrices(&query)?;
    finish_verify(query, folded)
}

fn eq_at_index<F: Field>(point: &[F], index: usize) -> F {
    assert!(point.len() < usize::BITS as usize);
    assert!(index < 1usize << point.len());
    point.iter().rev().enumerate().fold(F::ONE, |product, (bit, &value)| {
        let factor = if index >> bit & 1 == 0 { F::ONE - value } else { value };
        product * factor
    })
}

fn folded_index<F: Field>(folding_challenges: &[F], disclosed_main: &[F], index: usize) -> F {
    assert!(disclosed_main.len().is_power_of_two());
    assert!(index / disclosed_main.len() < 1usize << folding_challenges.len());
    let prefix = index / disclosed_main.len();
    let suffix = index % disclosed_main.len();
    eq_at_index(folding_challenges, prefix) * disclosed_main[suffix]
}
