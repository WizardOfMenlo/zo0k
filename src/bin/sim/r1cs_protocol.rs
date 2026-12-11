use crate::algebra::rank;
use crate::fields::{nonzero, uniform, uniforms};
use crate::prng::Prng;
use crate::report::{Ctx, Failure, ensure, guarded};
use crate::threads::{THREAD_CHOICES, ThreadsGuard};
use zo0k::claim::ProverClaim;
use zo0k::code_switch::CodeSwitch;
use zo0k::field::BinaryField;
use zo0k::hash::{Digest, Domain};
use zo0k::oracle::Oracle;
use zo0k::parameters::{MAX_NUM_VARIABLES, Parameters, Stage, StageParameters, Variant};
use zo0k::polynomial::{eq_table, fold};
use zo0k::r1cs::{self, R1cs, SparseEntry, SparseMatrix};
use zo0k::transcript::{Challenges, ProverTranscript};
use zo0k::tuning::optimize_queries;
use zo0k::witness::{Message, Row};
use zo0k::{
    Blake3, Cpu, Error, Field, Gf2_128, Gf2_256, Hasher, Keccak256, Proof, Protocol, Rng, RsField, base_case,
    sumcheck,
};

const DEGREE: usize = 6;
const BASELINE_DEGREE: usize = 4;
const OUTER_POWERS: usize = DEGREE - 1;
const MATRIX_COUNT: usize = 3;
const PROTOCOL_LABEL: &[u8] = b"zo0k/r1cs/degree-6/v2";
const BASELINE_PROTOCOL_LABEL: &[u8] = b"zo0k/r1cs/baseline/degree-4/v1";

pub struct SampledR1cs<F> {
    rows: usize,
    public: Vec<F>,
    pub witness: Vec<F>,
    a: Vec<SparseEntry<F>>,
    b: Vec<SparseEntry<F>>,
    c: Vec<SparseEntry<F>>,
    pub instance: R1cs<F>,
    equivalent: R1cs<F>,
}

fn eval_dense_products<F: Field>(
    rows: usize,
    public: &[F],
    witness: &[F],
    matrices: [&[SparseEntry<F>]; MATRIX_COUNT],
) -> [Vec<F>; MATRIX_COUNT] {
    let mut out = std::array::from_fn(|_| vec![F::ZERO; rows]);
    for (entries, product) in matrices.iter().zip(&mut out) {
        for entry in *entries {
            let value = if entry.column < public.len() {
                public[entry.column]
            } else {
                witness[entry.column - public.len()]
            };
            product[entry.row] += entry.value * value;
        }
    }
    out
}

fn random_entries<F: Field>(
    prng: &mut Prng,
    rows: usize,
    columns: usize,
    count: usize,
) -> Vec<SparseEntry<F>> {
    if rows == 0 || columns == 0 {
        return Vec::new();
    }
    let mut entries = Vec::with_capacity(count);
    for _ in 0..count {
        let value = match prng.below(5) {
            0 => F::ZERO,
            1 | 2 => F::ONE,
            _ => uniform(prng),
        };
        entries.push(SparseEntry { row: prng.below(rows), column: prng.below(columns), value });
    }
    assert_eq!(entries.len(), count);
    entries
}

fn scramble_entries<F: Field>(
    prng: &mut Prng,
    rows: usize,
    columns: usize,
    entries: &[SparseEntry<F>],
) -> Vec<SparseEntry<F>> {
    let mut out = entries.to_vec();
    out.reverse();
    if rows > 0 && columns > 0 {
        let row = prng.below(rows);
        let column = prng.below(columns);
        let cancel: F = nonzero(prng);
        out.push(SparseEntry { row, column, value: cancel });
        out.push(SparseEntry { row, column, value: -cancel });
        out.push(SparseEntry { row: prng.below(rows), column: prng.below(columns), value: F::ZERO });
    }
    if let Some(first) = out.first().copied() {
        let split: F = uniform(prng);
        out[0].value = split;
        out.push(SparseEntry { row: first.row, column: first.column, value: first.value - split });
    }
    out
}

pub fn sample_r1cs<F: Field>(prng: &mut Prng) -> Result<SampledR1cs<F>, String> {
    let rows = match prng.below(10) {
        0 => 0,
        1 => 1,
        2 => 2,
        3 => prng.range(3, 8),
        _ => prng.range(3, 20),
    };
    let public_len = if prng.chance(15) { 0 } else { prng.range(1, 5) };
    let witness_len = if prng.chance(15) { 0 } else { prng.range(1, 14) };
    let columns = public_len + witness_len;
    let public: Vec<F> = uniforms(prng, public_len);
    let witness: Vec<F> = uniforms(prng, witness_len);
    let nz_max = (rows * 3).min(64);
    let count_a = prng.range(0, nz_max);
    let a = random_entries(prng, rows, columns, count_a);
    let count_b = prng.range(0, nz_max);
    let b = random_entries(prng, rows, columns, count_b);
    let count_c = prng.range(0, nz_max);
    let mut c = random_entries(prng, rows, columns, count_c);
    let [pa, pb, pc] = eval_dense_products(rows, &public, &witness, [&a, &b, &c]);
    let nonzero_col = (0..columns).find(|&col| {
        let v = if col < public_len { public[col] } else { witness[col - public_len] };
        v != F::ZERO
    });
    if let Some(col) = nonzero_col {
        let z_col = if col < public_len { public[col] } else { witness[col - public_len] };
        let inv = z_col.inverse();
        for row in 0..rows {
            let residual = pa[row] * pb[row] - pc[row];
            if residual != F::ZERO {
                c.push(SparseEntry { row, column: col, value: residual * inv });
            }
        }
    } else {
        c.clear();
    }
    let build = |ea: Vec<_>, eb: Vec<_>, ec: Vec<_>| -> Result<R1cs<F>, String> {
        let ma = SparseMatrix::new(rows, columns, ea).map_err(|e| e.to_string())?;
        let mb = SparseMatrix::new(rows, columns, eb).map_err(|e| e.to_string())?;
        let mc = SparseMatrix::new(rows, columns, ec).map_err(|e| e.to_string())?;
        R1cs::new(public.clone(), witness_len, ma, mb, mc).map_err(|e| e.to_string())
    };
    let instance = build(a.clone(), b.clone(), c.clone())?;
    let equivalent = build(
        scramble_entries(prng, rows, columns, &a),
        scramble_entries(prng, rows, columns, &b),
        scramble_entries(prng, rows, columns, &c),
    )?;
    Ok(SampledR1cs { rows, public, witness, a, b, c, instance, equivalent })
}

pub fn generate_r1cs_parameters<F: RsField>(
    prng: &mut Prng,
    num_variables: usize,
    variant: Variant,
) -> Result<Parameters, String> {
    let min_vars = if variant.is_zero_knowledge() { 4 } else { 2 };
    assert!(num_variables >= min_vars);
    let max_folded = if variant.is_zero_knowledge() { num_variables } else { num_variables - 1 };
    let count = prng.range(1, max_folded.min(3));
    let full_fold = prng.chance(25);
    let mut foldings = vec![1usize; count];
    let budget = if full_fold { max_folded - count } else { prng.range(0, max_folded - count) };
    for _ in 0..budget {
        let idx = prng.below(count);
        if foldings[idx] < 5 {
            foldings[idx] += 1;
        }
    }
    let security_bits = prng.range(12, 32) as u32;
    let pow_bits = prng.pick(&[0, 0, 1, 2]);
    let mut remaining = num_variables;
    let mut stages = Vec::with_capacity(count);
    for &folding in &foldings {
        remaining -= folding;
        let rate = prng.pick(&[3usize, 4, 8]);
        let domain_size = rate * ((1 << remaining) + 2 * security_bits as usize + 64) + prng.range(0, 32);
        stages.push(StageParameters::new(folding, domain_size, 0));
    }
    let mut parameters = Parameters {
        num_variables,
        stages,
        security_bits: security_bits + 2,
        pow_bits,
        base_case_pow_bits: 0,
        johnson_slack: prng.pick(&[0.0002, 0.005, 0.02, 0.05]),
    };
    optimize_queries(&mut parameters, variant, F::SIZE).map_err(|e| e.to_string())?;
    parameters.security_bits = security_bits;
    if prng.chance(40) {
        for (index, stage) in parameters.stages.iter_mut().enumerate() {
            stage.sumcheck_pow_bits = prng.pick(&[0, 1, 2]);
            if index + 1 < count {
                stage.ood_pow_bits = prng.pick(&[0, 1, 2]);
            }
        }
        parameters.base_case_pow_bits = prng.pick(&[0, 1, 2]);
    }
    Ok(parameters)
}

fn verify_split<F: RsField, H: Hasher>(
    instance: &R1cs<F>,
    protocol: &Protocol<F, H>,
    proof: &Proof,
) -> zo0k::Result<()> {
    let pending = r1cs::start_verify(instance, protocol, proof)?;
    let public = instance.evaluate_public_inputs(pending.alpha())?;
    let query = r1cs::prepare_opening(pending, public)?;
    let folded = instance.evaluate_witness_matrices(&query)?;
    r1cs::finish_verify(query, folded)
}

fn r1cs_rejected<F: RsField, H: Hasher>(
    instance: &R1cs<F>,
    protocol: &Protocol<F, H>,
    proof: &Proof,
) -> Result<(), String> {
    match r1cs::verify(instance, protocol, proof) {
        Err(Error::InvalidProof(_)) => {}
        Ok(()) => return Err("accepted invalid proof".into()),
        Err(other) => return Err(format!("rejected with {other} instead of InvalidProof")),
    }
    match verify_split(instance, protocol, proof) {
        Err(Error::InvalidProof(_)) => Ok(()),
        Ok(()) => Err("split verifier accepted invalid proof".into()),
        Err(other) => Err(format!("split verifier rejected with {other} instead of InvalidProof")),
    }
}

fn eval_outer_mask_point<F: Field>(masks: &[[F; OUTER_POWERS]], point: &[F]) -> F {
    let rounds = point.len();
    assert_eq!(masks.len(), rounds + 1);
    let mut sums = [F::ZERO; OUTER_POWERS];
    sums[0] = F::ONE;
    for &x in point {
        let mut p = x;
        for sum in &mut sums[1..] {
            *sum += p;
            p *= x;
        }
    }
    let mut suffix = F::ONE;
    let mut total = F::ZERO;
    for s in (0..=rounds).rev() {
        let mut inner = F::ZERO;
        for d in 0..OUTER_POWERS {
            inner += masks[s][d] * sums[d];
        }
        total += suffix * inner;
        if s > 0 {
            suffix *= point[s - 1];
        }
    }
    total
}

fn eval_outer_mask_round_univariate<F: Field>(masks: &[[F; OUTER_POWERS]], prefix: &[F], point_t: F) -> F {
    let rounds = masks.len() - 1;
    let round = prefix.len();
    assert!(round < rounds);
    let suffix_len = rounds - 1 - round;
    let mut point = vec![F::ZERO; rounds];
    point[..round].copy_from_slice(prefix);
    point[round] = point_t;
    let mut sum = F::ZERO;
    for bits in 0..(1usize << suffix_len) {
        for bit in 0..suffix_len {
            point[round + 1 + bit] = if (bits >> (suffix_len - 1 - bit)) & 1 == 1 { F::ONE } else { F::ZERO };
        }
        sum += eval_outer_mask_point(masks, &point);
    }
    sum
}

fn interpolate_degree_5<F: Field>(xs: &[F; DEGREE], ys: &[F; DEGREE]) -> [F; DEGREE] {
    let mut coeffs = [F::ZERO; DEGREE];
    for i in 0..DEGREE {
        let mut basis = [F::ZERO; DEGREE];
        basis[0] = F::ONE;
        let mut denom = F::ONE;
        for j in 0..DEGREE {
            if i == j {
                continue;
            }
            denom *= xs[i] - xs[j];
            for k in (1..DEGREE).rev() {
                basis[k] = basis[k - 1] - xs[j] * basis[k];
            }
            basis[0] = -xs[j] * basis[0];
        }
        let scale = ys[i] * denom.inverse();
        for k in 0..DEGREE {
            coeffs[k] += scale * basis[k];
        }
    }
    coeffs
}

fn distinct_points<F: Field>() -> [F; DEGREE] {
    let mut xs = [F::ZERO; DEGREE];
    xs[1] = F::ONE;
    for (k, slot) in xs.iter_mut().enumerate().skip(2) {
        *slot = F::sample(|bytes| {
            bytes.fill(0);
            bytes[0] = k as u8;
        });
    }
    assert!(xs.iter().enumerate().all(|(i, x)| xs[..i].iter().all(|y| y != x)));
    xs
}

fn outer_mask_view_functional<F: Field>(
    rounds: usize,
    alpha: &[F],
    xs: &[F; DEGREE],
    mask_index: usize,
    power_index: usize,
) -> Vec<F> {
    assert_eq!(alpha.len(), rounds);
    let mut masks = vec![[F::ZERO; OUTER_POWERS]; rounds + 1];
    masks[mask_index][power_index] = F::ONE;
    let mut view = Vec::with_capacity(1 + DEGREE * rounds + 1);
    let g0_0 = eval_outer_mask_round_univariate(&masks, &[], F::ZERO);
    let g0_1 = eval_outer_mask_round_univariate(&masks, &[], F::ONE);
    view.push(g0_0 + g0_1);
    for round in 0..rounds {
        let ys = std::array::from_fn(|k| eval_outer_mask_round_univariate(&masks, &alpha[..round], xs[k]));
        let poly = interpolate_degree_5(xs, &ys);
        view.extend_from_slice(&poly);
    }
    view.push(eval_outer_mask_point(&masks, alpha));
    assert_eq!(view.len(), 1 + DEGREE * rounds + 1);
    view
}

fn check_zk_rank<F: Field>(rounds: usize, alpha: &[F]) -> Result<(), String> {
    assert_eq!(alpha.len(), rounds);
    let xs = distinct_points::<F>();
    let vars = (rounds + 1) * OUTER_POWERS;
    let rows_count = 1 + DEGREE * rounds + 1;
    let mut matrix = vec![vec![F::ZERO; vars]; rows_count];
    for mask_index in 0..=rounds {
        for power_index in 0..OUTER_POWERS {
            let col = mask_index * OUTER_POWERS + power_index;
            let column = outer_mask_view_functional(rounds, alpha, &xs, mask_index, power_index);
            for (row, &value) in column.iter().enumerate() {
                matrix[row][col] = value;
            }
        }
    }
    let found = rank(matrix);
    let expected = OUTER_POWERS * rounds + 1;
    ensure(found == expected, || {
        format!("{}: R1CS outer mask rank for {rounds} rounds is {found}, expected {expected}", F::NAME)
    })
}

fn check_zero_matrix_transcript_matches_bruteforce<F: RsField + BinaryField>(
    prng: &mut Prng,
) -> Result<(), String> {
    let rows = 4;
    let empty = || SparseMatrix::<F>::new(rows, 2, Vec::new()).map_err(|e| e.to_string());
    let instance = R1cs::new(vec![F::ONE], 1, empty()?, empty()?, empty()?).map_err(|e| e.to_string())?;
    let params = Parameters {
        num_variables: instance.num_variables(),
        stages: vec![StageParameters::new(2, 1024, 100)],
        security_bits: 24,
        pow_bits: 0,
        base_case_pow_bits: 0,
        johnson_slack: 0.0002,
    };
    let protocol = Protocol::<F, Blake3>::new(params).map_err(|e| e.to_string())?;
    let seed = prng.seed_bytes();
    let proof = r1cs::prove(&instance, &protocol, &[F::ZERO], &mut Rng::from_seed(seed))
        .map_err(|e| e.to_string())?;
    let mut replay = Rng::from_seed(seed);
    let inner: [F; MATRIX_COUNT] = std::array::from_fn(|_| replay.field());
    let outer: Vec<[F; OUTER_POWERS]> =
        (0..=instance.rounds()).map(|_| std::array::from_fn(|_| replay.field())).collect();
    let pending = r1cs::start_verify(&instance, &protocol, &proof).map_err(|e| e.to_string())?;
    let alpha = pending.alpha();
    let digest = instance.digest::<Blake3>();
    let labels = [PROTOCOL_LABEL, b"/", F::NAME.as_bytes(), b"/", Blake3::NAME.as_bytes(), b"/"].concat();
    let stmt = [labels.as_slice(), &digest, &protocol.parameters().to_bytes()].concat();
    let mut verifier = zo0k::transcript::VerifierTranscript::<Blake3>::new(&stmt, &proof.0);
    let _root = verifier.read_digest().map_err(|e| e.to_string())?;
    let claimed_sum: F = verifier.read_field().map_err(|e| e.to_string())?;
    let expected_sum = eval_outer_mask_round_univariate(&outer, &[], F::ZERO)
        + eval_outer_mask_round_univariate(&outer, &[], F::ONE);
    ensure(claimed_sum == expected_sum, || "R1CS initial mask sum differs from brute-force R(x)".into())?;
    let eta: F = verifier.challenge_field();
    let beta: Vec<F> = verifier.challenge_fields(instance.rounds());
    for round in 0..instance.rounds() {
        let poly = verifier.read_fields::<F>(DEGREE).map_err(|e| e.to_string())?;
        let test_x: F = uniform(prng);
        let from_proof = poly.iter().rev().fold(F::ZERO, |acc, &c| acc * test_x + c);
        let mut from_bruteforce = eval_outer_mask_round_univariate(&outer, &alpha[..round], test_x);
        if round + 1 == instance.rounds() {
            let factor = test_x * test_x - test_x;
            let residual = inner[0] * inner[1] * factor * factor - inner[2] * factor;
            let eq = alpha[..round]
                .iter()
                .zip(&beta)
                .fold(F::ONE, |acc, (&x, &y)| acc * ((F::ONE - x) * (F::ONE - y) + x * y))
                * ((F::ONE - test_x) * (F::ONE - beta[round]) + test_x * beta[round]);
            from_bruteforce += eta * residual * eq;
        }
        ensure(from_proof == from_bruteforce, || {
            format!("round {round} mask polynomial differs from brute-force R(x)")
        })?;
        let _ = if round + 1 == instance.rounds() {
            sample_non_boolean::<F>(&mut verifier)
        } else {
            verifier.challenge_field()
        };
    }
    Ok(())
}

pub fn zero_knowledge_masks() -> Result<(), String> {
    let mut prng = Prng::new(0x5eed_9101);
    for rounds in 1..=4 {
        for (a128, a256) in [
            (uniforms::<Gf2_128>(&mut prng, rounds), uniforms::<Gf2_256>(&mut prng, rounds)),
            (
                (0..rounds)
                    .map(|i| if i + 1 < rounds { Gf2_128::ZERO } else { uniform(&mut prng) })
                    .collect(),
                (0..rounds)
                    .map(|i| if i + 1 < rounds { Gf2_256::ZERO } else { uniform(&mut prng) })
                    .collect(),
            ),
            (
                (0..rounds).map(|i| if i + 1 < rounds { Gf2_128::ONE } else { uniform(&mut prng) }).collect(),
                (0..rounds).map(|i| if i + 1 < rounds { Gf2_256::ONE } else { uniform(&mut prng) }).collect(),
            ),
        ] {
            check_zk_rank::<Gf2_128>(rounds, &a128)?;
            check_zk_rank::<Gf2_256>(rounds, &a256)?;
        }
    }
    check_zero_matrix_transcript_matches_bruteforce::<Gf2_128>(&mut prng)?;
    check_zero_matrix_transcript_matches_bruteforce::<Gf2_256>(&mut prng)
}

#[derive(Clone, Copy)]
enum CheatMode<F> {
    Honest,
    UnsatisfyingWitness { flip_row: usize },
    ForgedSumcheck { delta: F },
    WrongValue { delta: F },
    ConsistentWrongValue { delta: F },
    WrongCommittedTable { index: usize, delta: F },
}

fn commit_stage<F: RsField, H: Hasher>(
    cpu: &Cpu,
    stage: &Stage,
    message: Message<F>,
    is_last: bool,
    rng: &mut Rng,
) -> (Message<F>, Oracle<F>, Option<Row<F>>) {
    let has_mask = is_last && stage.is_zero_knowledge();
    let mask = has_mask.then(|| Row::sample(stage, rng));
    let rows = message.encode(cpu, stage, mask.as_ref());
    assert_eq!(rows.len(), stage.rows() + usize::from(has_mask));
    let oracle = Oracle::commit::<H>(cpu, rows);
    (message, oracle, mask)
}

fn interpolate_degree_3<F: Field>(
    xs: &[F; BASELINE_DEGREE],
    ys: &[F; BASELINE_DEGREE],
) -> [F; BASELINE_DEGREE] {
    let mut coeffs = [F::ZERO; BASELINE_DEGREE];
    for i in 0..BASELINE_DEGREE {
        let mut basis = [F::ZERO; BASELINE_DEGREE];
        basis[0] = F::ONE;
        let mut denom = F::ONE;
        for j in 0..BASELINE_DEGREE {
            if i == j {
                continue;
            }
            denom *= xs[i] - xs[j];
            for k in (1..BASELINE_DEGREE).rev() {
                basis[k] = basis[k - 1] - xs[j] * basis[k];
            }
            basis[0] = -xs[j] * basis[0];
        }
        let scale = ys[i] * denom.inverse();
        for k in 0..BASELINE_DEGREE {
            coeffs[k] += scale * basis[k];
        }
    }
    coeffs
}

fn sample_non_boolean<F: Field>(transcript: &mut impl Challenges) -> F {
    let mut stream = transcript.challenge_stream();
    for _ in 0..128 {
        let value = F::sample(|bytes| stream.fill(bytes));
        if value != F::ZERO && value != F::ONE {
            return value;
        }
    }
    panic!("sampled 128 Boolean challenges")
}

struct IndependentReduction<F> {
    alpha: Vec<F>,
    batching: [F; MATRIX_COUNT + 1],
    values: [F; MATRIX_COUNT],
    mask_val: F,
}

fn run_independent_reduction<F: Field, H: Hasher>(
    transcript: &mut ProverTranscript<H>,
    mut products: [Vec<F>; MATRIX_COUNT],
    inner_masks: [F; MATRIX_COUNT],
    outer_masks: &[[F; OUTER_POWERS]],
    mode: CheatMode<F>,
) -> IndependentReduction<F> {
    let rounds = outer_masks.len() - 1;
    let xs = distinct_points::<F>();
    let g0_sum = eval_outer_mask_round_univariate(outer_masks, &[], F::ZERO)
        + eval_outer_mask_round_univariate(outer_masks, &[], F::ONE);
    transcript.send_field(g0_sum);
    let eta: F = transcript.challenge_field();
    let beta: Vec<F> = transcript.challenge_fields(rounds);
    let mut equality = eq_table(&beta);
    let mut alpha = Vec::with_capacity(rounds);
    let mut target = g0_sum;
    for round in 0..rounds {
        let half = equality.len() / 2;
        let ys = std::array::from_fn(|k| {
            let t = xs[k];
            let mut acc = F::ZERO;
            for idx in 0..half {
                let eval_lin = |v: &[F]| v[idx] + (v[idx + half] - v[idx]) * t;
                let extra = if half == 1 { t * t - t } else { F::ZERO };
                let a_val = eval_lin(&products[0]) + inner_masks[0] * extra;
                let b_val = eval_lin(&products[1]) + inner_masks[1] * extra;
                let c_val = eval_lin(&products[2]) + inner_masks[2] * extra;
                acc += (a_val * b_val - c_val) * eval_lin(&equality);
            }
            eval_outer_mask_round_univariate(outer_masks, &alpha, t) + eta * acc
        });
        let mut poly = interpolate_degree_5(&xs, &ys);
        if matches!(mode, CheatMode::UnsatisfyingWitness { .. }) {
            let actual_sum = poly[0] + poly.iter().copied().sum::<F>();
            poly[1] += target - actual_sum;
        }
        transcript.send_fields(&poly);
        let point =
            if round + 1 == rounds { sample_non_boolean(transcript) } else { transcript.challenge_field() };
        alpha.push(point);
        target = poly.iter().rev().fold(F::ZERO, |v, &c| v * point + c);
        for p in &mut products {
            fold(p, point);
        }
        fold(&mut equality, point);
    }
    let last = alpha[rounds - 1];
    let mut values = std::array::from_fn(|k| products[k][0] + inner_masks[k] * (last * last - last));
    if let CheatMode::WrongValue { delta } = mode {
        values[0] += delta;
    }
    transcript.send_fields(&values);
    let gamma: F = transcript.challenge_field();
    let batching = [F::ONE, gamma, gamma * gamma, gamma * gamma * gamma];
    let eq_ab =
        alpha.iter().zip(&beta).fold(F::ONE, |acc, (&x, &y)| acc * ((F::ONE - x) * (F::ONE - y) + x * y));
    let mask_val = target - eta * (values[0] * values[1] - values[2]) * eq_ab;
    IndependentReduction { alpha, batching, values, mask_val }
}

fn independent_linear_claim<F: Field>(
    sampled: &SampledR1cs<F>,
    red: &IndependentReduction<F>,
    half_len: usize,
    commitment_len: usize,
) -> ProverClaim<F> {
    let rounds = red.alpha.len();
    let last = red.alpha[rounds - 1];
    let weights = eq_table(&red.alpha);
    let mut coeffs = vec![F::ZERO; commitment_len];
    let mut pub_prods = [F::ZERO; MATRIX_COUNT];
    for (k, entries) in [&sampled.a, &sampled.b, &sampled.c].iter().enumerate() {
        for entry in *entries {
            let w = weights[entry.row] * entry.value;
            if entry.column < sampled.public.len() {
                pub_prods[k] += w * sampled.public[entry.column];
            } else {
                coeffs[entry.column - sampled.public.len()] += red.batching[k] * w;
            }
        }
    }
    for k in 0..MATRIX_COUNT {
        coeffs[half_len + k] = red.batching[k] * (last * last - last);
    }
    let mut psums = [F::ZERO; OUTER_POWERS];
    psums[0] = F::ONE;
    for &x in &red.alpha {
        let mut p = x;
        for s in &mut psums[1..] {
            *s += p;
            p *= x;
        }
    }
    let mut suffix = red.batching[MATRIX_COUNT];
    for s in (0..=rounds).rev() {
        let start = half_len + MATRIX_COUNT + s * OUTER_POWERS;
        for d in 0..OUTER_POWERS {
            coeffs[start + d] = suffix * psums[d];
        }
        if s > 0 {
            suffix *= red.alpha[s - 1];
        }
    }
    let mut target = red.batching[MATRIX_COUNT] * red.mask_val;
    for k in 0..MATRIX_COUNT {
        target += red.batching[k] * (red.values[k] - pub_prods[k]);
    }
    ProverClaim { main: coeffs, aux: Vec::new(), target }
}

fn run_independent_baseline_reduction<F: Field, H: Hasher>(
    transcript: &mut ProverTranscript<H>,
    mut products: [Vec<F>; MATRIX_COUNT],
    rounds: usize,
    mode: CheatMode<F>,
) -> IndependentReduction<F> {
    let all_xs = distinct_points::<F>();
    let xs: [F; BASELINE_DEGREE] = [all_xs[0], all_xs[1], all_xs[2], all_xs[3]];
    let beta: Vec<F> = transcript.challenge_fields(rounds);
    let mut equality = eq_table(&beta);
    let mut alpha = Vec::with_capacity(rounds);
    let mut target = F::ZERO;
    for _ in 0..rounds {
        let half = equality.len() / 2;
        let ys = std::array::from_fn(|k| {
            let t = xs[k];
            let mut acc = F::ZERO;
            for idx in 0..half {
                let eval_lin = |v: &[F]| v[idx] + (v[idx + half] - v[idx]) * t;
                acc += (eval_lin(&products[0]) * eval_lin(&products[1]) - eval_lin(&products[2]))
                    * eval_lin(&equality);
            }
            acc
        });
        let mut poly = interpolate_degree_3(&xs, &ys);
        if matches!(mode, CheatMode::UnsatisfyingWitness { .. }) {
            let actual_sum = poly[0] + poly.iter().copied().sum::<F>();
            poly[1] += target - actual_sum;
        }
        if let CheatMode::ForgedSumcheck { delta } = mode
            && alpha.len() + 1 == rounds
        {
            poly[1] -= delta;
            poly[2] += delta;
        }
        transcript.send_fields(&poly);
        let point: F = transcript.challenge_field();
        alpha.push(point);
        target = poly.iter().rev().fold(F::ZERO, |v, &c| v * point + c);
        for p in &mut products {
            fold(p, point);
        }
        fold(&mut equality, point);
    }
    let mut values = std::array::from_fn(|k| products[k][0]);
    match mode {
        CheatMode::WrongValue { delta } => values[0] += delta,
        CheatMode::ConsistentWrongValue { delta } => {
            values[0] += delta;
            values[2] += delta * values[1];
        }
        _ => {}
    }
    transcript.send_fields(&values);
    let gamma: F = transcript.challenge_field();
    let batching = [F::ONE, gamma, gamma * gamma, F::ZERO];
    IndependentReduction { alpha, batching, values, mask_val: F::ZERO }
}

fn independent_baseline_linear_claim<F: Field>(
    sampled: &SampledR1cs<F>,
    red: &IndependentReduction<F>,
    commitment_len: usize,
) -> ProverClaim<F> {
    let weights = eq_table(&red.alpha);
    let mut coeffs = vec![F::ZERO; commitment_len];
    let mut pub_prods = [F::ZERO; MATRIX_COUNT];
    for (k, entries) in [&sampled.a, &sampled.b, &sampled.c].iter().enumerate() {
        for entry in *entries {
            let w = weights[entry.row] * entry.value;
            if entry.column < sampled.public.len() {
                pub_prods[k] += w * sampled.public[entry.column];
            } else {
                coeffs[entry.column - sampled.public.len()] += red.batching[k] * w;
            }
        }
    }
    let mut target = F::ZERO;
    for k in 0..MATRIX_COUNT {
        target += red.batching[k] * (red.values[k] - pub_prods[k]);
    }
    ProverClaim { main: coeffs, aux: Vec::new(), target }
}

fn independent_open_stages<F: RsField, H: Hasher>(
    protocol: &Protocol<F, H>,
    transcript: &mut ProverTranscript<H>,
    mut claim: ProverClaim<F>,
    mut message: Message<F>,
    mut oracle: Oracle<F>,
    mut base_mask: Option<Row<F>>,
) {
    let (layout, parameters) = (protocol.layout(), protocol.parameters());
    let stages = &layout.stages;
    let cpu = &Cpu::detect();
    assert_eq!(stages.len(), parameters.stages.len());
    for (index, stage) in stages.iter().enumerate() {
        let StageParameters { sumcheck_pow_bits, ood_pow_bits, .. } = parameters.stages[index];
        let (folded, row, challenges) =
            sumcheck::prove(cpu, transcript, claim, message, stage.folding, sumcheck_pow_bits);
        let Some(next) = stages.get(index + 1) else {
            base_case::prove(cpu, transcript, parameters, stage, &folded, &row, base_mask.as_ref(), &oracle);
            break;
        };
        let next_is_last = index + 2 == stages.len();
        let switch = CodeSwitch {
            cpu,
            source: stage,
            next,
            next_is_last,
            ood_pow_bits,
            query_pow_bits: parameters.pow_bits,
        };
        let mask_slice: &[F] = row.mask.as_ref().map_or(&[], <[F; 2]>::as_slice);
        let carried = [&row.aux[..], mask_slice, &row.seed].concat();
        let main = row.main.clone();
        let switch_seed = [index as u8 + 1; 32];
        let (next_claim, _) =
            switch.prove(transcript, folded, row, &oracle, &challenges, &mut Rng::from_seed(switch_seed));
        let mut replay = Rng::from_seed(switch_seed);
        let pad: Vec<F> = replay.fields(stage.pad_len);
        let next_msg = Message::new(next, main, [&carried[..], &pad].concat(), &mut replay);
        (message, oracle, base_mask) = commit_stage::<F, H>(cpu, next, next_msg, next_is_last, &mut replay);
        claim = next_claim;
    }
}

fn independent_baseline_r1cs_prove<F: RsField, H: Hasher>(
    sampled: &SampledR1cs<F>,
    protocol: &Protocol<F, H>,
    seed: [u8; 32],
    mode: CheatMode<F>,
) -> Proof {
    let rounds = sampled.instance.rounds();
    let half_len = 1usize << (rounds - 1);
    let commitment_len = 1usize << sampled.instance.num_variables_for(Variant::Baseline);
    let mut products = eval_dense_products(
        2 * half_len,
        &sampled.public,
        &sampled.witness,
        [&sampled.a, &sampled.b, &sampled.c],
    );
    if let CheatMode::UnsatisfyingWitness { flip_row } = mode {
        products[2][flip_row] += F::ONE;
    }
    let mut table = vec![F::ZERO; commitment_len];
    table[..sampled.witness.len()].copy_from_slice(&sampled.witness);
    if let CheatMode::WrongCommittedTable { index, delta } = mode {
        table[index] += delta;
    }
    let mut rng = Rng::from_seed(seed);
    let stages = &protocol.layout().stages;
    let (message, oracle, base_mask) = commit_stage::<F, H>(
        &Cpu::detect(),
        &stages[0],
        Message::new(&stages[0], table, Vec::new(), &mut rng),
        stages.len() == 1,
        &mut rng,
    );
    let digest = sampled.instance.digest::<H>();
    let labels = [BASELINE_PROTOCOL_LABEL, b"/", F::NAME.as_bytes(), b"/", H::NAME.as_bytes(), b"/"].concat();
    let stmt = [labels.as_slice(), &digest, &protocol.parameters().to_bytes()].concat();
    let mut transcript = ProverTranscript::<H>::new(&stmt);
    transcript.send_digest(&oracle.root());
    let red = run_independent_baseline_reduction(&mut transcript, products, rounds, mode);
    let claim = independent_baseline_linear_claim(sampled, &red, commitment_len);
    independent_open_stages(protocol, &mut transcript, claim, message, oracle, base_mask);
    Proof(transcript.finish())
}

fn independent_r1cs_prove<F: RsField, H: Hasher>(
    sampled: &SampledR1cs<F>,
    protocol: &Protocol<F, H>,
    seed: [u8; 32],
    mode: CheatMode<F>,
) -> Proof {
    let rounds = sampled.instance.rounds();
    let half_len = 1usize << (rounds - 1);
    let commitment_len = 1usize << sampled.instance.num_variables();
    let mut products = eval_dense_products(
        2 * half_len,
        &sampled.public,
        &sampled.witness,
        [&sampled.a, &sampled.b, &sampled.c],
    );
    if let CheatMode::UnsatisfyingWitness { flip_row } = mode {
        products[2][flip_row] += F::ONE;
    }
    let mut rng = Rng::from_seed(seed);
    let inner_masks: [F; MATRIX_COUNT] = std::array::from_fn(|_| rng.field());
    let outer_masks: Vec<[F; OUTER_POWERS]> =
        (0..=rounds).map(|_| std::array::from_fn(|_| rng.field())).collect();
    let mut table = vec![F::ZERO; commitment_len];
    table[..sampled.witness.len()].copy_from_slice(&sampled.witness);
    table[half_len..half_len + MATRIX_COUNT].copy_from_slice(&inner_masks);
    for (idx, mask) in outer_masks.iter().enumerate() {
        let start = half_len + MATRIX_COUNT + idx * OUTER_POWERS;
        table[start..start + OUTER_POWERS].copy_from_slice(mask);
    }
    if let CheatMode::WrongCommittedTable { index, delta } = mode {
        table[index] += delta;
    }
    let stages = &protocol.layout().stages;
    let (message, oracle, base_mask) = commit_stage::<F, H>(
        &Cpu::detect(),
        &stages[0],
        Message::new(&stages[0], table, Vec::new(), &mut rng),
        stages.len() == 1,
        &mut rng,
    );
    let digest = sampled.instance.digest::<H>();
    let labels = [PROTOCOL_LABEL, b"/", F::NAME.as_bytes(), b"/", H::NAME.as_bytes(), b"/"].concat();
    let stmt = [labels.as_slice(), &digest, &protocol.parameters().to_bytes()].concat();
    let mut transcript = ProverTranscript::<H>::new(&stmt);
    transcript.send_digest(&oracle.root());
    let red = run_independent_reduction(&mut transcript, products, inner_masks, &outer_masks, mode);
    let claim = independent_linear_claim(sampled, &red, half_len, commitment_len);
    independent_open_stages(protocol, &mut transcript, claim, message, oracle, base_mask);
    Proof(transcript.finish())
}

fn active_witness_column<F: Field>(sampled: &SampledR1cs<F>) -> Option<usize> {
    let public_len = sampled.public.len();
    for entries in [&sampled.a, &sampled.b, &sampled.c] {
        let mut sums: std::collections::BTreeMap<(usize, usize), F> = std::collections::BTreeMap::new();
        for entry in entries {
            if entry.column >= public_len {
                *sums.entry((entry.row, entry.column - public_len)).or_insert(F::ZERO) += entry.value;
            }
        }
        if let Some((&(_, column), _)) = sums.iter().find(|&(_, &value)| value != F::ZERO) {
            return Some(column);
        }
    }
    None
}

fn check_independent_and_cheating<F: RsField, H: Hasher>(
    prng: &mut Prng,
    sampled: &SampledR1cs<F>,
    protocol: &Protocol<F, H>,
    seed: [u8; 32],
    library_proof: &Proof,
) -> Result<(), String> {
    let independent = |seed: [u8; 32], mode: CheatMode<F>| {
        if protocol.variant().is_zero_knowledge() {
            independent_r1cs_prove(sampled, protocol, seed, mode)
        } else {
            independent_baseline_r1cs_prove(sampled, protocol, seed, mode)
        }
    };
    let honest = independent(seed, CheatMode::Honest);
    r1cs::verify(&sampled.instance, protocol, &honest)
        .map_err(|e| format!("independent honest R1CS prover rejected: {e}"))?;
    verify_split(&sampled.instance, protocol, &honest)
        .map_err(|e| format!("split verifier rejected independent honest proof: {e}"))?;
    if protocol.layout().stages.len() == 1 {
        ensure(honest == *library_proof, || {
            "library R1CS prover differs from independent prover on single-stage".into()
        })?;
    }
    let bad_witness = independent(prng.seed_bytes(), CheatMode::UnsatisfyingWitness { flip_row: 0 });
    r1cs_rejected(&sampled.instance, protocol, &bad_witness)
        .map_err(|e| format!("unsatisfying witness cheat: {e}"))?;
    let wrong_val = independent(prng.seed_bytes(), CheatMode::WrongValue { delta: nonzero(prng) });
    r1cs_rejected(&sampled.instance, protocol, &wrong_val).map_err(|e| format!("wrong value cheat: {e}"))?;
    if !protocol.variant().is_zero_knowledge() {
        let forged = independent(prng.seed_bytes(), CheatMode::ForgedSumcheck { delta: nonzero(prng) });
        r1cs_rejected(&sampled.instance, protocol, &forged)
            .map_err(|e| format!("forged sumcheck cheat: {e}"))?;
        let consistent =
            independent(prng.seed_bytes(), CheatMode::ConsistentWrongValue { delta: nonzero(prng) });
        r1cs_rejected(&sampled.instance, protocol, &consistent)
            .map_err(|e| format!("consistent wrong value cheat: {e}"))?;
    }
    let tamper_index = if protocol.variant().is_zero_knowledge() {
        Some(1usize << (sampled.instance.rounds() - 1))
    } else {
        active_witness_column(sampled)
    };
    if let Some(index) = tamper_index {
        let wrong_table =
            independent(prng.seed_bytes(), CheatMode::WrongCommittedTable { index, delta: nonzero(prng) });
        r1cs_rejected(&sampled.instance, protocol, &wrong_table)
            .map_err(|e| format!("wrong committed table cheat: {e}"))?;
    }
    Ok(())
}

fn check_tampering_and_binding<F: RsField, H: Hasher>(
    prng: &mut Prng,
    sampled: &SampledR1cs<F>,
    protocol: &Protocol<F, H>,
    proof: &Proof,
) -> Result<(), String> {
    let variant = protocol.variant();
    let len = proof.0.len();
    let degree = if variant.is_zero_knowledge() { DEGREE } else { BASELINE_DEGREE };
    let sum_field = usize::from(variant.is_zero_knowledge());
    let prefix_len =
        (32 + (sum_field + degree * sampled.instance.rounds() + MATRIX_COUNT) * F::BYTES).min(len);
    let mut altered = proof.clone();
    for pos in [0, 16, 32, prefix_len.saturating_sub(1), len - 1] {
        altered.0[pos] ^= 1 << (pos % 8);
        r1cs_rejected(&sampled.instance, protocol, &altered)
            .map_err(|e| format!("byte {pos} of {len} flipped: {e}"))?;
        altered.0[pos] ^= 1 << (pos % 8);
    }
    for _ in 0..8 {
        let byte = prng.below(len);
        let bit = prng.below(8);
        altered.0[byte] ^= 1 << bit;
        r1cs_rejected(&sampled.instance, protocol, &altered)
            .map_err(|e| format!("random bit ({byte},{bit}) flipped: {e}"))?;
        altered.0[byte] ^= 1 << bit;
    }
    for bad in [
        Proof(Vec::new()),
        Proof(proof.0[..len - 1].to_vec()),
        Proof(proof.0[..prefix_len / 2].to_vec()),
        Proof([&proof.0[..], &[0]].concat()),
    ] {
        r1cs_rejected(&sampled.instance, protocol, &bad).map_err(|e| format!("resized proof: {e}"))?;
    }
    if !sampled.public.is_empty() {
        let mut pub2 = sampled.public.clone();
        pub2[0] += F::ONE;
        let columns = sampled.public.len() + sampled.witness.len();
        let other = R1cs::new(
            pub2,
            sampled.witness.len(),
            SparseMatrix::new(sampled.rows, columns, sampled.a.clone()).map_err(|e| e.to_string())?,
            SparseMatrix::new(sampled.rows, columns, sampled.b.clone()).map_err(|e| e.to_string())?,
            SparseMatrix::new(sampled.rows, columns, sampled.c.clone()).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        r1cs_rejected(&other, protocol, proof).map_err(|e| format!("modified public input: {e}"))?;
    }
    let mut changed = protocol.parameters().clone();
    changed.pow_bits += 1;
    if let Ok(other) = Protocol::<F, H>::with_variant(changed, variant) {
        r1cs_rejected(&sampled.instance, &other, proof).map_err(|e| format!("changed pow_bits: {e}"))?;
    }
    if H::NAME == Blake3::NAME {
        if let Ok(other) = Protocol::<F, Keccak256>::with_variant(protocol.parameters().clone(), variant) {
            r1cs_rejected(&sampled.instance, &other, proof).map_err(|e| format!("other hash: {e}"))?;
        }
    } else if let Ok(other) = Protocol::<F, Blake3>::with_variant(protocol.parameters().clone(), variant) {
        r1cs_rejected(&sampled.instance, &other, proof).map_err(|e| format!("other hash: {e}"))?;
    }
    Ok(())
}

fn check_deferred_guards<F: RsField, H: Hasher>(
    sampled: &SampledR1cs<F>,
    protocol: &Protocol<F, H>,
    proof: &Proof,
) -> Result<(), String> {
    let pending = r1cs::start_verify(&sampled.instance, protocol, proof).map_err(|e| e.to_string())?;
    let mut bad_alpha = pending.alpha().to_vec();
    bad_alpha[0] += F::ONE;
    let bad_pub = sampled.instance.evaluate_public_inputs(&bad_alpha).map_err(|e| e.to_string())?;
    ensure(matches!(r1cs::prepare_opening(pending, bad_pub), Err(Error::InvalidInput(_))), || {
        "accepted public evals for another alpha".into()
    })?;
    let pending = r1cs::start_verify(&sampled.instance, protocol, proof).map_err(|e| e.to_string())?;
    let foreign_pub =
        sampled.equivalent.evaluate_public_inputs(pending.alpha()).map_err(|e| e.to_string())?;
    ensure(matches!(r1cs::prepare_opening(pending, foreign_pub), Err(Error::InvalidInput(_))), || {
        "accepted public evals from another instance".into()
    })?;
    let p1 = r1cs::start_verify(&sampled.instance, protocol, proof).map_err(|e| e.to_string())?;
    let pub1 = sampled.instance.evaluate_public_inputs(p1.alpha()).map_err(|e| e.to_string())?;
    let q1 = r1cs::prepare_opening(p1, pub1).map_err(|e| e.to_string())?;
    ensure(matches!(sampled.equivalent.evaluate_witness_matrices(&q1), Err(Error::InvalidInput(_))), || {
        "evaluated witness matrices on foreign instance".into()
    })?;
    let eval1 = sampled.instance.evaluate_witness_matrices(&q1).map_err(|e| e.to_string())?;
    let p2 = r1cs::start_verify(&sampled.instance, protocol, proof).map_err(|e| e.to_string())?;
    let pub2 = sampled.instance.evaluate_public_inputs(p2.alpha()).map_err(|e| e.to_string())?;
    let q2 = r1cs::prepare_opening(p2, pub2).map_err(|e| e.to_string())?;
    ensure(matches!(r1cs::finish_verify(q2, eval1), Err(Error::InvalidInput(_))), || {
        "accepted witness evaluation from another query".into()
    })?;
    let eval1_again = sampled.instance.evaluate_witness_matrices(&q1).map_err(|e| e.to_string())?;
    r1cs::finish_verify(q1, eval1_again).map_err(|e| e.to_string())
}

fn run_seed<F: RsField + BinaryField, H: Hasher>(ctx: &mut Ctx, variant: Variant) -> Result<(), Failure> {
    let sampled = ctx.check("r1cs_sample_instance", sample_r1cs::<F>)?;
    let n = sampled.instance.num_variables_for(variant);
    let params =
        ctx.check("r1cs_generate_parameters", |prng| generate_r1cs_parameters::<F>(prng, n, variant))?;
    let cpu = ctx.cpu;
    let protocol = ctx.check("r1cs_protocol_new", |_| {
        let protocol = Protocol::<F, H>::with_variant(params.clone(), variant).map_err(|e| e.to_string())?;
        Ok(protocol.with_cpu(cpu))
    })?;
    let seed = ctx.prng.seed_bytes();
    let proof = ctx.check("r1cs_completeness", |_| {
        let proof = r1cs::prove(&sampled.instance, &protocol, &sampled.witness, &mut Rng::from_seed(seed))
            .map_err(|e| format!("prove failed: {e}"))?;
        r1cs::verify(&sampled.instance, &protocol, &proof).map_err(|e| format!("verify failed: {e}"))?;
        verify_split(&sampled.instance, &protocol, &proof)
            .map_err(|e| format!("split verify failed: {e}"))?;
        let bounds = r1cs::round_soundness(&sampled.instance, &protocol).map_err(|e| e.to_string())?;
        ensure(
            bounds.total_bits >= f64::from(params.security_bits)
                && bounds.total_bits < bounds.opening_bits
                && bounds.total_bits < bounds.reduction_bits,
            || format!("unexpected R1CS round soundness {bounds:?}"),
        )?;
        Ok(proof)
    })?;
    ctx.check("r1cs_canonical_and_reproducible", |_| {
        ensure(sampled.instance.digest::<H>() == sampled.equivalent.digest::<H>(), || {
            "equivalent sparse R1CS instances have different digests".into()
        })?;
        let proof_eq =
            r1cs::prove(&sampled.equivalent, &protocol, &sampled.witness, &mut Rng::from_seed(seed))
                .map_err(|e| e.to_string())?;
        ensure(proof == proof_eq, || "equivalent sparse R1CS instances give different proofs".into())?;
        let mut other_seed = seed;
        other_seed[0] ^= 1;
        let other =
            r1cs::prove(&sampled.instance, &protocol, &sampled.witness, &mut Rng::from_seed(other_seed))
                .map_err(|e| e.to_string())?;
        if variant.is_zero_knowledge() {
            ensure(other != proof, || "different seeds give identical R1CS proofs".into())?;
        } else {
            ensure(other == proof, || "baseline R1CS proof depends on rng".into())?;
        }
        r1cs::verify(&sampled.instance, &protocol, &other).map_err(|e| e.to_string())
    })?;
    ctx.check("r1cs_independent_and_cheating_prover", |prng| {
        check_independent_and_cheating(prng, &sampled, &protocol, seed, &proof)
    })?;
    ctx.check("r1cs_statement_and_tampering", |prng| {
        check_tampering_and_binding(prng, &sampled, &protocol, &proof)
    })?;
    ctx.check("r1cs_deferred_api_guards", |_| check_deferred_guards(&sampled, &protocol, &proof))?;
    Ok(())
}

pub fn scenario(ctx: &mut Ctx) -> Result<(), Failure> {
    let variant = if ctx.prng.chance(50) { Variant::ZeroKnowledge } else { Variant::Baseline };
    match ctx.prng.below(4) {
        0 => run_seed::<Gf2_256, Blake3>(ctx, variant),
        1 => run_seed::<Gf2_128, Blake3>(ctx, variant),
        2 => run_seed::<Gf2_256, Keccak256>(ctx, variant),
        _ => run_seed::<Gf2_128, Keccak256>(ctx, variant),
    }
}

#[derive(Clone)]
pub struct CustomHasher(Keccak256);

impl Hasher for CustomHasher {
    const NAME: &'static str = "custom-keccak256";

    fn new(domain: Domain) -> Self {
        Self(Keccak256::new(domain))
    }

    fn update(&mut self, bytes: &[u8]) {
        self.0.update(bytes);
    }

    fn finalize(self) -> Digest {
        self.0.finalize()
    }
}

fn check_large_instance_and_threads(variant: Variant) -> Result<(), String> {
    let mut prng = Prng::new(0x5eed_9102);
    let rows = 4100;
    let public_len = 3;
    let witness_len = 4100;
    let columns = public_len + witness_len;
    let public: Vec<Gf2_128> = vec![Gf2_128::ONE, uniform(&mut prng), uniform(&mut prng)];
    let witness: Vec<Gf2_128> = uniforms(&mut prng, witness_len);
    let mut a = Vec::with_capacity(3 * rows);
    let mut b = Vec::with_capacity(3 * rows);
    let mut c = Vec::with_capacity(2 * rows);
    for r in 0..rows {
        let va: Gf2_128 = if r % 3 == 0 { Gf2_128::ONE } else { nonzero(&mut prng) };
        let vb: Gf2_128 = if r % 2 == 0 { Gf2_128::ONE } else { nonzero(&mut prng) };
        a.push(SparseEntry { row: r, column: r % public_len, value: Gf2_128::ONE });
        a.push(SparseEntry { row: r, column: public_len + r, value: va });
        a.push(SparseEntry { row: r, column: public_len + (r + 1) % witness_len, value: Gf2_128::ONE });
        b.push(SparseEntry { row: r, column: 0, value: vb });
        b.push(SparseEntry { row: r, column: public_len + (r + 2) % witness_len, value: Gf2_128::ONE });
        let av = public[r % public_len] + va * witness[r] + witness[(r + 1) % witness_len];
        let bv = vb * public[0] + witness[(r + 2) % witness_len];
        c.push(SparseEntry { row: r, column: 0, value: av * bv });
    }
    let instance = R1cs::new(
        public,
        witness_len,
        SparseMatrix::new(rows, columns, a).map_err(|e| e.to_string())?,
        SparseMatrix::new(rows, columns, b).map_err(|e| e.to_string())?,
        SparseMatrix::new(rows, columns, c).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    assert!(instance.rounds() >= 13);
    let params = Parameters::standard_for(instance.num_variables_for(variant), 26, variant, Gf2_128::SIZE)
        .map_err(|e| e.to_string())?;
    let protocol = Protocol::<Gf2_128, Blake3>::with_variant(params, variant).map_err(|e| e.to_string())?;
    let seed = [42u8; 32];
    let proof =
        r1cs::prove(&instance, &protocol, &witness, &mut Rng::from_seed(seed)).map_err(|e| e.to_string())?;
    r1cs::verify(&instance, &protocol, &proof).map_err(|e| e.to_string())?;
    verify_split(&instance, &protocol, &proof).map_err(|e| e.to_string())?;
    for threads in THREAD_CHOICES {
        let _guard = ThreadsGuard::set(threads);
        let again = r1cs::prove(&instance, &protocol, &witness, &mut Rng::from_seed(seed))
            .map_err(|e| e.to_string())?;
        ensure(again == proof, || format!("R1CS proof differs with {threads} threads"))?;
        r1cs::verify(&instance, &protocol, &proof)
            .map_err(|e| format!("verify with {threads} threads: {e}"))?;
        zo0k::parallel::with_single_thread(|| {
            r1cs::verify(&instance, &protocol, &proof)?;
            verify_split(&instance, &protocol, &proof)
        })
        .map_err(|e| format!("serial verify under {threads} threads: {e}"))?;
        ensure(threads == 0 || zo0k::parallel::threads() == crate::threads::granted(threads), || {
            format!("serial R1CS verify changed threads from {threads}")
        })?;
    }
    Ok(())
}

fn check_empty_and_full_fold_shapes() -> Result<(), String> {
    for (rows, public, witness) in [
        (0, Vec::new(), Vec::new()),
        (1, vec![Gf2_256::ONE], Vec::new()),
        (1, Vec::new(), vec![Gf2_256::ONE]),
    ] {
        let cols = public.len() + witness.len();
        let empty = || SparseMatrix::new(rows, cols, Vec::new()).map_err(|e| e.to_string());
        let instance =
            R1cs::new(public, witness.len(), empty()?, empty()?, empty()?).map_err(|e| e.to_string())?;
        let n = instance.num_variables();
        for stages in [
            vec![StageParameters::new(n, 2048, 80)],
            vec![StageParameters::new(2, 1024, 80), StageParameters::new(n - 2, 2048, 80)],
        ] {
            let params = Parameters {
                num_variables: n,
                stages,
                security_bits: 24,
                pow_bits: 0,
                base_case_pow_bits: 0,
                johnson_slack: 0.0002,
            };
            let protocol = Protocol::<Gf2_256, Blake3>::new(params).map_err(|e| e.to_string())?;
            let proof = r1cs::prove(&instance, &protocol, &witness, &mut Rng::from_seed([9; 32]))
                .map_err(|e| e.to_string())?;
            r1cs::verify(&instance, &protocol, &proof).map_err(|e| e.to_string())?;
            verify_split(&instance, &protocol, &proof).map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

fn check_invalid_r1cs_inputs() -> Result<(), String> {
    ensure(
        matches!(
            SparseMatrix::new(0, 1, vec![SparseEntry { row: 0, column: 0, value: Gf2_128::ONE }]),
            Err(Error::InvalidInput(_))
        ),
        || "accepted entry in 0-row matrix".into(),
    )?;
    ensure(
        matches!(
            SparseMatrix::new(2, 2, vec![SparseEntry { row: 1, column: 2, value: Gf2_128::ONE }]),
            Err(Error::InvalidInput(_))
        ),
        || "accepted out-of-bounds column".into(),
    )?;
    let m1 = SparseMatrix::<Gf2_128>::new(2, 2, Vec::new()).map_err(|e| e.to_string())?;
    let m2 = SparseMatrix::<Gf2_128>::new(3, 2, Vec::new()).map_err(|e| e.to_string())?;
    let m3 = SparseMatrix::<Gf2_128>::new(2, 2, Vec::new()).map_err(|e| e.to_string())?;
    ensure(matches!(R1cs::new(vec![Gf2_128::ONE], 1, m1, m2, m3), Err(Error::InvalidInput(_))), || {
        "accepted mismatched matrix rows".into()
    })?;
    for huge_rows in [1usize.checked_shl(MAX_NUM_VARIABLES as u32 + 1).unwrap_or(usize::MAX), usize::MAX] {
        let outcome = guarded(|| {
            let a = SparseMatrix::<Gf2_128>::new(huge_rows, 0, Vec::new()).map_err(|e| e.to_string())?;
            let b = SparseMatrix::<Gf2_128>::new(huge_rows, 0, Vec::new()).map_err(|e| e.to_string())?;
            let c = SparseMatrix::<Gf2_128>::new(huge_rows, 0, Vec::new()).map_err(|e| e.to_string())?;
            Ok(R1cs::new(Vec::new(), 0, a, b, c))
        })?;
        ensure(matches!(outcome, Err(Error::InvalidInput(_))), || format!("accepted huge rows {huge_rows}"))?;
    }
    Ok(())
}

fn check_custom_hash_and_soundness_gate() -> Result<(), String> {
    let small = sparse_instance::<Gf2_128>(false).map_err(|e| e.to_string())?;
    let custom = Protocol::<Gf2_128, CustomHasher>::new(Parameters {
        num_variables: small.num_variables(),
        stages: vec![StageParameters::new(2, 1024, 100)],
        security_bits: 24,
        pow_bits: 0,
        base_case_pow_bits: 0,
        johnson_slack: 0.0002,
    })
    .map_err(|e| e.to_string())?;
    let custom_proof =
        r1cs::prove(&small, &custom, &[Gf2_128::ONE, Gf2_128::ONE], &mut Rng::from_seed([5; 32]))
            .map_err(|e| e.to_string())?;
    r1cs::verify(&small, &custom, &custom_proof).map_err(|e| e.to_string())?;
    ensure(small.digest::<Blake3>() != small.digest::<Keccak256>(), || {
        "Blake3 and Keccak256 instance digests collide".into()
    })?;
    ensure(small.digest::<CustomHasher>() != small.digest::<Keccak256>(), || {
        "custom hasher digest collides with Keccak256".into()
    })?;
    let mut tight = Parameters {
        num_variables: small.num_variables(),
        stages: vec![StageParameters::new(2, 2048, 200)],
        security_bits: 117,
        pow_bits: 0,
        base_case_pow_bits: 40,
        johnson_slack: 0.002,
    };
    tight.stages[0].sumcheck_pow_bits = 40;
    let tight_protocol = Protocol::<Gf2_128, Blake3>::new(tight).map_err(|e| e.to_string())?;
    let bounds = r1cs::round_soundness(&small, &tight_protocol).map_err(|e| e.to_string())?;
    ensure(bounds.opening_bits >= 117.0 && bounds.total_bits < 117.0, || {
        format!("boundary test did not straddle 117 bits: {bounds:?}")
    })?;
    ensure(
        matches!(
            r1cs::start_verify(&small, &tight_protocol, &custom_proof),
            Err(Error::InvalidParameters(_))
        ),
        || "start_verify accepted parameters failing composed R1CS soundness".into(),
    )?;
    ensure(
        matches!(
            r1cs::prove(
                &small,
                &tight_protocol,
                &[Gf2_128::ZERO, Gf2_128::ZERO],
                &mut Rng::from_seed([1; 32])
            ),
            Err(Error::InvalidParameters(_))
        ),
        || "prove accepted parameters failing composed R1CS soundness".into(),
    )
}

pub fn edge_cases_and_invalid_inputs() -> Result<(), String> {
    check_empty_and_full_fold_shapes()?;
    check_invalid_r1cs_inputs()?;
    check_custom_hash_and_soundness_gate()?;
    check_large_instance_and_threads(Variant::ZeroKnowledge)
}

pub fn baseline_sparse_r1cs() -> Result<(), String> {
    for (rows, public, witness) in [
        (0, Vec::new(), Vec::new()),
        (1, vec![Gf2_256::ONE], Vec::new()),
        (1, Vec::new(), vec![Gf2_256::ONE]),
    ] {
        let cols = public.len() + witness.len();
        let empty = || SparseMatrix::new(rows, cols, Vec::new()).map_err(|e| e.to_string());
        let instance =
            R1cs::new(public, witness.len(), empty()?, empty()?, empty()?).map_err(|e| e.to_string())?;
        let n = instance.num_variables_for(Variant::Baseline);
        let params = Parameters {
            num_variables: n,
            stages: vec![StageParameters::new(n - 1, 2048, 80)],
            security_bits: 24,
            pow_bits: 0,
            base_case_pow_bits: 0,
            johnson_slack: 0.0002,
        };
        let protocol = Protocol::<Gf2_256, Blake3>::with_variant(params, Variant::Baseline)
            .map_err(|e| e.to_string())?;
        let proof = r1cs::prove(&instance, &protocol, &witness, &mut Rng::from_seed([9; 32]))
            .map_err(|e| e.to_string())?;
        r1cs::verify(&instance, &protocol, &proof).map_err(|e| e.to_string())?;
        verify_split(&instance, &protocol, &proof).map_err(|e| e.to_string())?;
    }
    let system = sparse_instance::<Gf2_256>(false).map_err(|e| e.to_string())?;
    let zk_vars = system.num_variables_for(Variant::ZeroKnowledge);
    let base_vars = system.num_variables_for(Variant::Baseline);
    ensure(base_vars < zk_vars, || format!("baseline vars {base_vars} not less than zk {zk_vars}"))?;
    let zk_params = Parameters::standard(zk_vars, 25, Gf2_256::SIZE).map_err(|e| e.to_string())?;
    let base_params = Parameters::standard_for(base_vars, 25, Variant::Baseline, Gf2_256::SIZE)
        .map_err(|e| e.to_string())?;
    let zk_proto = Protocol::<Gf2_256, Blake3>::new(zk_params).map_err(|e| e.to_string())?;
    let base_proto = Protocol::<Gf2_256, Blake3>::with_variant(base_params, Variant::Baseline)
        .map_err(|e| e.to_string())?;
    let witness = [Gf2_256::ONE, Gf2_256::ONE];
    let zk_proof =
        r1cs::prove(&system, &zk_proto, &witness, &mut Rng::from_seed([1; 32])).map_err(|e| e.to_string())?;
    let base_proof = r1cs::prove(&system, &base_proto, &witness, &mut Rng::from_seed([1; 32]))
        .map_err(|e| e.to_string())?;
    let base_proof_2 = r1cs::prove(&system, &base_proto, &witness, &mut Rng::from_seed([2; 32]))
        .map_err(|e| e.to_string())?;
    ensure(base_proof == base_proof_2, || "baseline R1CS proof is not deterministic".into())?;
    ensure(base_proof.0.len() < zk_proof.0.len(), || "baseline R1CS proof is not smaller than zk".into())?;
    r1cs_rejected(&system, &base_proto, &zk_proof).map_err(|e| format!("zk proof under baseline: {e}"))?;
    r1cs_rejected(&system, &zk_proto, &base_proof).map_err(|e| format!("baseline proof under zk: {e}"))?;
    check_large_instance_and_threads(Variant::Baseline)
}

pub fn multi_stage_sparse_r1cs() -> Result<(), String> {
    let run = || -> zo0k::Result<()> {
        let one = Gf2_256::ONE;
        let entry = |row, column| SparseEntry { row, column, value: one };
        let a = SparseMatrix::new(3, 3, vec![entry(0, 1), entry(1, 2), entry(2, 1), entry(2, 2)])?;
        let b = SparseMatrix::new(3, 3, vec![entry(0, 2), entry(1, 0), entry(2, 0)])?;
        let c = SparseMatrix::new(3, 3, vec![entry(0, 0), entry(1, 1)])?;
        let instance = R1cs::new(vec![one], 2, a, b, c)?;
        let n = instance.num_variables();
        assert!(n >= 3);
        let mut s0 = StageParameters::new(2, 1024, 100);
        s0.sumcheck_pow_bits = 2;
        s0.ood_pow_bits = 2;
        let mut s1 = StageParameters::new(1, 1024, 100);
        s1.sumcheck_pow_bits = 1;
        let params = Parameters {
            num_variables: n,
            stages: vec![s0, s1],
            security_bits: 24,
            pow_bits: 2,
            base_case_pow_bits: 2,
            johnson_slack: 0.0002,
        };
        let protocol = Protocol::<Gf2_256, Blake3>::new(params)?;
        let mut rng = Rng::from_seed([87; 32]);
        let proof = r1cs::prove(&instance, &protocol, &[one, one], &mut rng)?;
        let pending = r1cs::start_verify(&instance, &protocol, &proof)?;
        assert!(pending.alpha().len() >= 2);
        let mut wrong_point = pending.alpha().to_vec();
        wrong_point[0] += one;
        let wrong = instance.evaluate_public_inputs(&wrong_point)?;
        if r1cs::prepare_opening(pending, wrong).is_ok() {
            return Err(Error::InvalidInput("accepted matrix evaluations for a different point"));
        }
        let pending = r1cs::start_verify(&instance, &protocol, &proof)?;
        let right = instance.evaluate_public_inputs(pending.alpha())?;
        let check = r1cs::prepare_opening(pending, right)?;
        assert_eq!(check.folding_challenges().len(), 3);
        let evaluated = instance.evaluate_witness_matrices(&check)?;
        let duplicate = r1cs::start_verify(&instance, &protocol, &proof)?;
        let right = instance.evaluate_public_inputs(duplicate.alpha())?;
        let duplicate = r1cs::prepare_opening(duplicate, right)?;
        if r1cs::finish_verify(duplicate, evaluated).is_ok() {
            return Err(Error::InvalidInput("accepted a scalar attached to another matrix request"));
        }
        let evaluated = instance.evaluate_witness_matrices(&check)?;
        r1cs::finish_verify(check, evaluated)
    };
    run().map_err(|error| error.to_string())
}

pub fn sparse_instance<F: RsField>(alternate: bool) -> zo0k::Result<R1cs<F>> {
    let entry = |row, column| SparseEntry { row, column, value: F::ONE };
    let mut a = vec![entry(0, 1), entry(1, 2), entry(2, 1), entry(2, 2)];
    if alternate {
        a.reverse();
        a.extend([entry(0, 0), entry(0, 0)]);
    }
    R1cs::new(
        vec![F::ONE],
        2,
        SparseMatrix::new(3, 3, a)?,
        SparseMatrix::new(3, 3, vec![entry(0, 2), entry(1, 0), entry(2, 0)])?,
        SparseMatrix::new(3, 3, vec![entry(0, 0), entry(1, 1)])?,
    )
}

pub fn canonical_sparse_r1cs() -> Result<(), String> {
    let run = || -> zo0k::Result<()> {
        let system = sparse_instance::<Gf2_128>(false)?;
        let equivalent = sparse_instance::<Gf2_128>(true)?;
        let params = Parameters {
            num_variables: system.num_variables(),
            stages: vec![StageParameters::new(2, 1024, 100)],
            security_bits: 24,
            pow_bits: 0,
            base_case_pow_bits: 0,
            johnson_slack: 0.0002,
        };
        let protocol = Protocol::<Gf2_128, Keccak256>::new(params)?;
        let one = Gf2_128::ONE;
        let proof = r1cs::prove(&system, &protocol, &[one, one], &mut Rng::from_seed([12; 32]))?;
        let proof_equivalent =
            r1cs::prove(&equivalent, &protocol, &[one, one], &mut Rng::from_seed([12; 32]))?;
        if proof != proof_equivalent {
            return Err(Error::InvalidInput("equivalent sparse matrices give different proofs"));
        }
        verify_split(&equivalent, &protocol, &proof)?;
        r1cs::verify(&equivalent, &protocol, &proof)?;
        let bounds = r1cs::round_soundness(&equivalent, &protocol)?;
        if !(bounds.total_bits >= 24.0 && bounds.total_bits < bounds.opening_bits) {
            return Err(Error::InvalidInput("the composed R1CS bound omits reduction error"));
        }
        let mut trailing = proof.clone();
        trailing.0.push(0);
        for bad in [Proof(Vec::new()), Proof(proof.0[..proof.0.len() - 1].to_vec()), trailing] {
            if verify_split(&equivalent, &protocol, &bad).is_ok() {
                return Err(Error::InvalidInput("accepted a malformed R1CS proof"));
            }
        }
        Ok(())
    };
    run().map_err(|error| error.to_string())
}
