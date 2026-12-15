use std::any::TypeId;
use std::sync::Arc;

use crate::arch::{Isa, kernels};
use crate::hash::Domain;
use crate::pages;
use crate::parallel;
use crate::parameters::MAX_NUM_VARIABLES;
use crate::transcript::{Challenges, ProverTranscript, VerifierTranscript};
use crate::{
    Blake3, Commitment, Cpu, Digest, Error, Field, Finished, Hasher, Keccak256, Proof, Protocol, Result, Rng,
    RsField, Variant,
};

const DEGREE: usize = 6;
const BASELINE_DEGREE: usize = 4;
const OUTER_POWERS: usize = DEGREE - 1;
const MATRIX_COUNT: usize = 3;
const PROTOCOL_LABEL: &[u8] = b"zo0k/r1cs/degree-6/v2";
const BASELINE_PROTOCOL_LABEL: &[u8] = b"zo0k/r1cs/baseline/degree-4/v1";
const DIRECT_EQ_BITS_MAX: usize = 10;
const ROW_DOT_BATCH: usize = 64;
const COL_WEIGHTS_PRECOMPUTE_MAX: usize = 1 << 20;
const PARALLEL_ZERO_PIECE_MIN: usize = 1 << 12;
const PARALLEL_ROUND_THRESHOLD: usize = 1 << 12;
const PARALLEL_ROUND_PIECE_MIN: usize = 1 << 10;
const PARALLEL_ENTRIES_THRESHOLD: usize = 1 << 12;
const PARALLEL_FOLD_MAX: usize = 1 << 15;

type Round<F> = [F; DEGREE];
type BaselineRound<F> = [F; BASELINE_DEGREE];
type OuterMask<F> = [F; OUTER_POWERS];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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
        let original_len = entries.len();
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
        assert!(distinct <= original_len);
        entries.truncate(distinct);
        entries.retain(|entry| entry.value != F::ZERO);
        assert!(entries.len() <= distinct);
        assert!(entries.windows(2).all(|pair| (pair[0].row, pair[0].column) < (pair[1].row, pair[1].column)));
        Ok(Self { rows, columns, entries })
    }
}

#[inline(always)]
fn scale_by_entry<F: Field>(entry_value: F, value: F) -> F {
    if entry_value == F::ONE { value } else { entry_value * value }
}

fn default_cpu() -> Cpu {
    Cpu::detect()
}

enum EqEvaluator<'a, F> {
    Direct(&'a [F]),
    Table(Vec<F>),
    Split { hi: Vec<F>, lo: Vec<F>, lo_bits: usize, lo_mask: usize },
}

impl<'a, F: Field> EqEvaluator<'a, F> {
    fn new(cpu: &Cpu, point: &'a [F], queries: usize) -> Self {
        let bits = point.len();
        assert!(bits < usize::BITS as usize);
        if bits <= DIRECT_EQ_BITS_MAX {
            let table_len = 1usize << bits;
            if queries.saturating_mul(bits) > 2 * table_len {
                let table = cpu.eq_table_serial(point);
                assert_eq!(table.len(), table_len);
                return Self::Table(table);
            }
            return Self::Direct(point);
        }
        let lo_bits = bits / 2;
        let hi_bits = bits - lo_bits;
        let setup_cost = (1usize << lo_bits) + (1usize << hi_bits);
        if queries.saturating_mul(bits - 1) > 2 * setup_cost {
            let (hi_point, lo_point) = point.split_at(hi_bits);
            let hi = cpu.eq_table_serial(hi_point);
            let lo = cpu.eq_table_serial(lo_point);
            assert_eq!(hi.len(), 1usize << hi_bits);
            assert_eq!(lo.len(), 1usize << lo_bits);
            return Self::Split { hi, lo, lo_bits, lo_mask: (1usize << lo_bits) - 1 };
        }
        Self::Direct(point)
    }

    #[inline(always)]
    fn eval(&self, index: usize) -> F {
        match self {
            Self::Direct(point) => eq_at_index(point, index),
            Self::Table(table) => table[index],
            Self::Split { hi, lo, lo_bits, lo_mask } => hi[index >> lo_bits] * lo[index & lo_mask],
        }
    }
}

struct RowEqAcc<'a, F> {
    isa: Isa,
    row_eq: &'a EqEvaluator<'a, F>,
    w_buf: [F; ROW_DOT_BATCH],
    v_buf: [F; ROW_DOT_BATCH],
    buf_len: usize,
    current_hi: usize,
    block_acc: F,
    total: F,
}

impl<'a, F: Field> RowEqAcc<'a, F> {
    fn new(isa: Isa, row_eq: &'a EqEvaluator<'a, F>) -> Self {
        Self {
            isa,
            row_eq,
            w_buf: [F::ZERO; ROW_DOT_BATCH],
            v_buf: [F::ZERO; ROW_DOT_BATCH],
            buf_len: 0,
            current_hi: usize::MAX,
            block_acc: F::ZERO,
            total: F::ZERO,
        }
    }

    #[inline(always)]
    fn flush_buf(&mut self) -> F {
        if self.buf_len == 0 {
            return F::ZERO;
        }
        let len = self.buf_len;
        self.buf_len = 0;
        kernels::inner_product(self.isa, &self.w_buf[..len], &self.v_buf[..len])
    }

    #[inline(always)]
    fn push_row(&mut self, row: usize, row_acc: F) {
        if row_acc == F::ZERO {
            return;
        }
        match self.row_eq {
            EqEvaluator::Split { hi, lo, lo_bits, lo_mask } => {
                let hi_idx = row >> lo_bits;
                if hi_idx != self.current_hi {
                    let dot = self.flush_buf();
                    self.block_acc += dot;
                    if self.current_hi != usize::MAX && self.block_acc != F::ZERO {
                        self.total += hi[self.current_hi] * self.block_acc;
                    }
                    self.current_hi = hi_idx;
                    self.block_acc = F::ZERO;
                }
                self.w_buf[self.buf_len] = lo[row & lo_mask];
                self.v_buf[self.buf_len] = row_acc;
                self.buf_len += 1;
                if self.buf_len == ROW_DOT_BATCH {
                    let dot = self.flush_buf();
                    self.block_acc += dot;
                }
            }
            _ => {
                self.w_buf[self.buf_len] = self.row_eq.eval(row);
                self.v_buf[self.buf_len] = row_acc;
                self.buf_len += 1;
                if self.buf_len == ROW_DOT_BATCH {
                    let dot = self.flush_buf();
                    self.total += dot;
                }
            }
        }
    }

    fn finish(mut self) -> F {
        assert!(self.buf_len <= ROW_DOT_BATCH);
        match self.row_eq {
            EqEvaluator::Split { hi, .. } => {
                let dot = self.flush_buf();
                self.block_acc += dot;
                if self.current_hi != usize::MAX && self.block_acc != F::ZERO {
                    self.total += hi[self.current_hi] * self.block_acc;
                }
            }
            _ => {
                let dot = self.flush_buf();
                self.total += dot;
            }
        }
        assert_eq!(self.buf_len, 0);
        self.total
    }
}

fn build_column_weights<F: Field>(
    isa: Isa,
    witness_len: usize,
    fold_eq: &EqEvaluator<'_, F>,
    disclosed: &[F],
) -> Vec<F> {
    assert!(disclosed.len().is_power_of_two() && witness_len > 0);
    let suffix_len = disclosed.len();
    let num_prefixes = witness_len.div_ceil(suffix_len);
    let mut weights: Vec<F> = Vec::with_capacity(witness_len);
    let spare = &mut weights.spare_capacity_mut()[..witness_len];
    for prefix in 0..num_prefixes {
        let start = prefix * suffix_len;
        let take = (witness_len - start).min(suffix_len);
        let factor = fold_eq.eval(prefix);
        kernels::scale_to_uninit(isa, &mut spare[start..start + take], &disclosed[..take], factor);
    }
    unsafe { weights.set_len(witness_len) };
    assert_eq!(weights.len(), witness_len);
    weights
}

fn split_matrix_entries<F: Field>(
    matrix: SparseMatrix<F>,
    public_len: usize,
) -> (Vec<SparseEntry<F>>, Vec<SparseEntry<F>>) {
    let total = matrix.entries.len();
    let mut public_entries = Vec::new();
    let mut witness_entries = Vec::new();
    for entry in matrix.entries {
        if entry.column < public_len {
            public_entries.push(entry);
        } else {
            witness_entries.push(SparseEntry {
                row: entry.row,
                column: entry.column - public_len,
                value: entry.value,
            });
        }
    }
    assert_eq!(public_entries.len() + witness_entries.len(), total);
    assert!(witness_entries.iter().all(|entry| entry.column < matrix.columns - public_len));
    (public_entries, witness_entries)
}

fn precompute_digests<F: Field>(
    rows: usize,
    public_input: &[F],
    witness_len: usize,
    public_entries: &[Vec<SparseEntry<F>>; MATRIX_COUNT],
    witness_entries: &[Vec<SparseEntry<F>>; MATRIX_COUNT],
) -> (Digest, Digest) {
    let total_entries: usize = public_entries.iter().chain(witness_entries).map(Vec::len).sum();
    assert!(F::BYTES <= 32);
    assert!(total_entries <= usize::MAX / 2);
    let b3 = || {
        compute_instance_digest::<F, Blake3>(rows, public_input, witness_len, public_entries, witness_entries)
    };
    let k256 = || {
        compute_instance_digest::<F, Keccak256>(
            rows,
            public_input,
            witness_len,
            public_entries,
            witness_entries,
        )
    };
    if total_entries >= PARALLEL_ENTRIES_THRESHOLD { parallel::join(b3, k256) } else { (b3(), k256()) }
}

pub struct R1cs<F> {
    rows: usize,
    public_input: Vec<F>,
    witness_len: usize,
    public_entries: [Vec<SparseEntry<F>>; MATRIX_COUNT],
    witness_entries: [Vec<SparseEntry<F>>; MATRIX_COUNT],
    half_len: usize,
    rounds: usize,
    commitment_len: usize,
    baseline_commitment_len: usize,
    blake3_digest: Digest,
    keccak256_digest: Digest,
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
            .max(public_input.len())
            .max(witness_len)
            .max(1)
            .checked_next_power_of_two()
            .ok_or_else(|| size_error.clone())?;
        let rounds = half_len.ilog2() as usize + 1;
        let mask_len = MATRIX_COUNT + (rounds + 1) * OUTER_POWERS;
        let commitment_len = half_len
            .checked_add(mask_len)
            .and_then(usize::checked_next_power_of_two)
            .ok_or_else(|| size_error.clone())?;
        let baseline_commitment_len = witness_len.max(4).checked_next_power_of_two().ok_or(size_error)?;
        if commitment_len.ilog2() as usize > MAX_NUM_VARIABLES {
            return Err(Error::InvalidInput("R1CS dimensions exceed the maximum committed variables"));
        }
        if commitment_len > (isize::MAX as usize) / std::mem::size_of::<F>() {
            return Err(Error::InvalidInput("R1CS dimensions exceed the field table limit"));
        }
        let [a, b, c] = matrices;
        let (pa, wa) = split_matrix_entries(a, public_input.len());
        let (pb, wb) = split_matrix_entries(b, public_input.len());
        let (pc, wc) = split_matrix_entries(c, public_input.len());
        let public_entries = [pa, pb, pc];
        let witness_entries = [wa, wb, wc];
        let (blake3_digest, keccak256_digest) =
            precompute_digests(rows, &public_input, witness_len, &public_entries, &witness_entries);
        assert_eq!(1usize << rounds, half_len * 2);
        assert!(commitment_len >= half_len + mask_len);
        assert!(baseline_commitment_len >= 4 && baseline_commitment_len <= commitment_len);
        Ok(Self {
            rows,
            public_input,
            witness_len,
            public_entries,
            witness_entries,
            half_len,
            rounds,
            commitment_len,
            baseline_commitment_len,
            blake3_digest,
            keccak256_digest,
        })
    }

    pub fn num_variables(&self) -> usize {
        self.commitment_len.ilog2() as usize
    }

    pub fn num_variables_for(&self, variant: Variant) -> usize {
        let len = self.commitment_len_for(variant);
        assert!(len.is_power_of_two() && len >= 4);
        len.ilog2() as usize
    }

    fn commitment_len_for(&self, variant: Variant) -> usize {
        match variant {
            Variant::ZeroKnowledge => self.commitment_len,
            Variant::Baseline => self.baseline_commitment_len,
        }
    }

    pub fn rounds(&self) -> usize {
        self.rounds
    }

    pub fn digest<H: Hasher>(&self) -> Digest {
        if TypeId::of::<H>() == TypeId::of::<Blake3>() {
            return self.blake3_digest;
        }
        if TypeId::of::<H>() == TypeId::of::<Keccak256>() {
            return self.keccak256_digest;
        }
        compute_instance_digest::<F, H>(
            self.rows,
            &self.public_input,
            self.witness_len,
            &self.public_entries,
            &self.witness_entries,
        )
    }

    pub fn evaluate_public_inputs(&self, alpha: &[F]) -> Result<PublicInputEvaluations<'_, F>> {
        if alpha.len() != self.rounds {
            return Err(Error::InvalidInput("public input evaluation point has the wrong dimension"));
        }
        let cpu = default_cpu();
        let total_entries: usize = self.public_entries.iter().map(Vec::len).sum();
        let row_eq = EqEvaluator::new(&cpu, alpha, total_entries);
        let products = std::array::from_fn(|index| {
            eval_public_entries(cpu.isa(), &self.public_entries[index], &self.public_input, &row_eq)
        });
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
        let cpu = default_cpu();
        let isa = cpu.isa();
        let total_entries: usize = self.witness_entries.iter().map(Vec::len).sum();
        let row_eq = EqEvaluator::new(&cpu, &query.reduced.alpha, total_entries);
        let fold_eq = EqEvaluator::new(&cpu, &query.folding_challenges, total_entries);
        let disclosed = &query.disclosed_main;
        assert!(disclosed.len().is_power_of_two());
        let suffix_bits = disclosed.len().ilog2() as usize;
        let suffix_mask = disclosed.len() - 1;
        let col_weights = (self.witness_len > 0
            && self.witness_len <= COL_WEIGHTS_PRECOMPUTE_MAX
            && total_entries.saturating_mul(2) >= self.witness_len)
            .then(|| build_column_weights(isa, self.witness_len, &fold_eq, disclosed));
        let mut value = F::ZERO;
        for (entries, &batching) in self.witness_entries.iter().zip(&query.reduced.batching) {
            if batching == F::ZERO || entries.is_empty() {
                continue;
            }
            let sum = match col_weights.as_deref() {
                Some(weights) => eval_witness_slice(isa, entries, &row_eq, |col| weights[col]),
                None => eval_witness_slice(isa, entries, &row_eq, |col| {
                    fold_eq.eval(col >> suffix_bits) * disclosed[col & suffix_mask]
                }),
            };
            value += batching * sum;
        }
        Ok(WitnessMatrixEvaluation { identity: Arc::clone(&query.identity), value })
    }

    fn build_linear_claim(&self, cpu: &Cpu, reduced: &ReducedClaim<F>, variant: Variant) -> (Vec<F>, F) {
        assert_eq!(reduced.alpha.len(), self.rounds);
        assert_eq!(reduced.mask_value.is_some(), variant.is_zero_knowledge());
        let commitment_len = self.commitment_len_for(variant);
        assert!(self.witness_len <= commitment_len);
        let weights = cpu.eq_table(&reduced.alpha);
        assert_eq!(weights.len(), 2 * self.half_len);
        let compute_public = || {
            std::array::from_fn(|index| {
                eval_public_entries_table(&self.public_entries[index], &self.public_input, &weights)
            })
        };
        let compute_coeffs = || {
            let mut coefficients =
                self.accumulate_all_witness(cpu.isa(), &weights, &reduced.batching, commitment_len);
            if variant.is_zero_knowledge() {
                reduced.with_mask_coefficients(self.half_len, |index, value| coefficients[index] = value);
            }
            coefficients
        };
        let public_total: usize = self.public_entries.iter().map(Vec::len).sum();
        let (public_products, coefficients) = if public_total >= PARALLEL_ENTRIES_THRESHOLD {
            parallel::join(compute_public, compute_coeffs)
        } else {
            (compute_public(), compute_coeffs())
        };
        (coefficients, reduced.target(&public_products))
    }

    fn accumulate_all_witness(
        &self,
        isa: Isa,
        weights: &[F],
        batching: &[F; MATRIX_COUNT + 1],
        commitment_len: usize,
    ) -> Vec<F> {
        assert!(self.witness_len <= commitment_len);
        let active: Vec<usize> = (0..MATRIX_COUNT)
            .filter(|&idx| batching[idx] != F::ZERO && !self.witness_entries[idx].is_empty())
            .collect();
        let total_entries: usize = active.iter().map(|&idx| self.witness_entries[idx].len()).sum();
        if active.len() <= 1 || total_entries < PARALLEL_ENTRIES_THRESHOLD || parallel::threads() <= 1 {
            let mut coefficients = zeroed_vec(commitment_len);
            for idx in active {
                accumulate_witness_coefficients(
                    &self.witness_entries[idx],
                    weights,
                    batching[idx],
                    &mut coefficients,
                );
            }
            return coefficients;
        }
        let partials: Vec<Vec<F>> = parallel::map_range(active.len(), 1, |pos| {
            let idx = active[pos];
            let mut local = zeroed_vec(if pos == 0 { commitment_len } else { self.witness_len });
            accumulate_witness_coefficients(&self.witness_entries[idx], weights, batching[idx], &mut local);
            local
        });
        let mut iter = partials.into_iter();
        let mut coefficients = iter.next().expect("at least one active matrix");
        for partial in iter {
            xor_slice_parallel(isa, &mut coefficients[..self.witness_len], &partial);
        }
        assert_eq!(coefficients.len(), commitment_len);
        coefficients
    }

    fn products(&self, witness: &[F]) -> Result<[Vec<F>; MATRIX_COUNT]> {
        if witness.len() != self.witness_len {
            return Err(Error::InvalidInput("the R1CS witness has the wrong length"));
        }
        let table_len = 2 * self.half_len;
        let total_entries: usize =
            self.public_entries.iter().chain(&self.witness_entries).map(Vec::len).sum();
        let product_of = |index: usize| {
            matrix_vector_product(
                table_len,
                &self.public_entries[index],
                &self.witness_entries[index],
                &self.public_input,
                witness,
            )
        };
        let products = if total_entries >= PARALLEL_ENTRIES_THRESHOLD {
            let ((a, b), c) =
                parallel::join(|| parallel::join(|| product_of(0), || product_of(1)), || product_of(2));
            [a, b, c]
        } else {
            [product_of(0), product_of(1), product_of(2)]
        };
        let [a, b, c] = &products;
        assert_eq!(a.len(), 1usize << self.rounds);
        assert_eq!(a.len(), b.len());
        let unsatisfied = if self.rows >= PARALLEL_ROUND_THRESHOLD {
            parallel::find_first(0..self.rows, PARALLEL_ROUND_PIECE_MIN, |row| a[row] * b[row] != c[row])
                .is_some()
        } else {
            (0..self.rows).any(|row| a[row] * b[row] != c[row])
        };
        if unsatisfied {
            return Err(Error::InvalidInput("the witness does not satisfy the R1CS instance"));
        }
        Ok(products)
    }
}

fn zeroed_vec<F: Field>(len: usize) -> Vec<F> {
    if len < 4 * PARALLEL_ZERO_PIECE_MIN || parallel::threads() <= 1 {
        return vec![F::ZERO; len];
    }
    let mut out: Vec<F> = pages::vec_with_capacity(len);
    let spare = &mut out.spare_capacity_mut()[..len];
    parallel::for_each_piece_mut(spare, PARALLEL_ZERO_PIECE_MIN, |_, piece| {
        for slot in piece {
            slot.write(F::ZERO);
        }
    });
    unsafe { out.set_len(len) };
    assert_eq!(out.len(), len);
    out
}

fn xor_slice_parallel<F: Field>(isa: Isa, dst: &mut [F], src: &[F]) {
    assert_eq!(dst.len(), src.len());
    if dst.len() < 4 * PARALLEL_ZERO_PIECE_MIN || parallel::threads() <= 1 {
        kernels::xor_slice(isa, dst, src);
        return;
    }
    parallel::for_each_piece_mut(dst, PARALLEL_ZERO_PIECE_MIN, |start, piece| {
        kernels::xor_slice(isa, piece, &src[start..start + piece.len()]);
    });
}

fn eval_public_entries<F: Field>(
    isa: Isa,
    entries: &[SparseEntry<F>],
    public_input: &[F],
    row_eq: &EqEvaluator<'_, F>,
) -> F {
    if entries.is_empty() {
        return F::ZERO;
    }
    let mut acc = RowEqAcc::new(isa, row_eq);
    let mut current_row = entries[0].row;
    let mut row_acc = F::ZERO;
    for entry in entries {
        if entry.row != current_row {
            acc.push_row(current_row, row_acc);
            current_row = entry.row;
            row_acc = F::ZERO;
        }
        let input = public_input[entry.column];
        row_acc += if input == F::ONE { entry.value } else { scale_by_entry(entry.value, input) };
    }
    acc.push_row(current_row, row_acc);
    assert!(current_row < usize::MAX);
    acc.finish()
}

fn eval_public_entries_table<F: Field>(entries: &[SparseEntry<F>], public_input: &[F], weights: &[F]) -> F {
    let mut total = F::ZERO;
    let mut current_row = usize::MAX;
    let mut row_acc = F::ZERO;
    for entry in entries {
        if entry.row != current_row {
            if current_row != usize::MAX {
                total += weights[current_row] * row_acc;
            }
            current_row = entry.row;
            row_acc = F::ZERO;
        }
        let input = public_input[entry.column];
        row_acc += if input == F::ONE { entry.value } else { scale_by_entry(entry.value, input) };
    }
    if current_row != usize::MAX {
        total += weights[current_row] * row_acc;
    }
    total
}

fn eval_witness_slice<F: Field>(
    isa: Isa,
    entries: &[SparseEntry<F>],
    row_eq: &EqEvaluator<'_, F>,
    col_weight: impl Fn(usize) -> F,
) -> F {
    assert!(!entries.is_empty());
    let mut acc = RowEqAcc::new(isa, row_eq);
    let mut current_row = entries[0].row;
    let mut row_acc = F::ZERO;
    for entry in entries {
        if entry.row != current_row {
            acc.push_row(current_row, row_acc);
            current_row = entry.row;
            row_acc = F::ZERO;
        }
        row_acc += scale_by_entry(entry.value, col_weight(entry.column));
    }
    acc.push_row(current_row, row_acc);
    assert!(current_row < usize::MAX);
    acc.finish()
}

fn accumulate_witness_coefficients<F: Field>(
    entries: &[SparseEntry<F>],
    weights: &[F],
    batch: F,
    coefficients: &mut [F],
) {
    assert!(!entries.is_empty());
    assert!(batch != F::ZERO);
    let mut current_row = usize::MAX;
    let mut scaled_row = F::ZERO;
    for entry in entries {
        if entry.row != current_row {
            current_row = entry.row;
            scaled_row = if batch == F::ONE { weights[current_row] } else { batch * weights[current_row] };
        }
        coefficients[entry.column] += scale_by_entry(entry.value, scaled_row);
    }
}

fn matrix_vector_product<F: Field>(
    table_len: usize,
    public_entries: &[SparseEntry<F>],
    witness_entries: &[SparseEntry<F>],
    public_input: &[F],
    witness: &[F],
) -> Vec<F> {
    assert!(table_len.is_power_of_two());
    let mut product = vec![F::ZERO; table_len];
    for entry in public_entries {
        let input = public_input[entry.column];
        product[entry.row] += if input == F::ONE { entry.value } else { scale_by_entry(entry.value, input) };
    }
    for entry in witness_entries {
        product[entry.row] += scale_by_entry(entry.value, witness[entry.column]);
    }
    assert_eq!(product.len(), table_len);
    product
}

fn hash_split_matrix<F: Field, H: Hasher>(
    hash: &mut H,
    rows: usize,
    public_len: usize,
    public_entries: &[SparseEntry<F>],
    witness_entries: &[SparseEntry<F>],
    encoding: &mut [u8; 32],
) {
    let total = public_entries.len() + witness_entries.len();
    assert!(F::BYTES <= encoding.len());
    hash.update(&(rows as u64).to_le_bytes());
    hash.update(&(total as u64).to_le_bytes());
    let (mut p, mut w) = (0usize, 0usize);
    for _ in 0..total {
        let take_public = match (public_entries.get(p), witness_entries.get(w)) {
            (Some(pe), Some(we)) => pe.row <= we.row,
            (Some(_), None) => true,
            (None, Some(_)) => false,
            (None, None) => unreachable!("merged total entries"),
        };
        let (row, column, value) = if take_public {
            let entry = public_entries[p];
            p += 1;
            (entry.row, entry.column, entry.value)
        } else {
            let entry = witness_entries[w];
            w += 1;
            (entry.row, public_len + entry.column, entry.value)
        };
        hash.update(&(row as u64).to_le_bytes());
        hash.update(&(column as u64).to_le_bytes());
        value.write_bytes(&mut encoding[..F::BYTES]);
        hash.update(&encoding[..F::BYTES]);
    }
    assert_eq!(p, public_entries.len());
    assert_eq!(w, witness_entries.len());
}

fn compute_instance_digest<F: Field, H: Hasher>(
    rows: usize,
    public_input: &[F],
    witness_len: usize,
    public_entries: &[Vec<SparseEntry<F>>; MATRIX_COUNT],
    witness_entries: &[Vec<SparseEntry<F>>; MATRIX_COUNT],
) -> Digest {
    assert!(F::BYTES <= 32);
    assert!(!H::NAME.is_empty());
    let mut hash = H::new(Domain::Transcript);
    hash.update(PROTOCOL_LABEL);
    hash.update(b"/");
    hash.update(F::NAME.as_bytes());
    hash.update(b"/");
    hash.update(H::NAME.as_bytes());
    hash.update(b"/");
    hash.update(&(public_input.len() as u64).to_le_bytes());
    hash.update(&(witness_len as u64).to_le_bytes());
    let mut encoding = [0u8; 32];
    for &value in public_input {
        value.write_bytes(&mut encoding[..F::BYTES]);
        hash.update(&encoding[..F::BYTES]);
    }
    for index in 0..MATRIX_COUNT {
        hash_split_matrix(
            &mut hash,
            rows,
            public_input.len(),
            &public_entries[index],
            &witness_entries[index],
            &mut encoding,
        );
    }
    hash.finalize()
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
    mask_value: Option<F>,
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
        Self { alpha, batching, values, mask_value: Some(mask_value) }
    }

    fn new_baseline(transcript: &mut impl Challenges, alpha: Vec<F>, values: [F; MATRIX_COUNT]) -> Self {
        assert!(!alpha.is_empty());
        let gamma: F = transcript.challenge_field();
        let batching = [F::ONE, gamma, gamma * gamma, F::ZERO];
        assert_eq!(batching[0], F::ONE);
        Self { alpha, batching, values, mask_value: None }
    }

    fn target(&self, public_products: &[F; MATRIX_COUNT]) -> F {
        assert_eq!(self.batching[0], F::ONE);
        assert!(!self.alpha.is_empty());
        let initial = match self.mask_value {
            Some(mask_value) => self.batching[MATRIX_COUNT] * mask_value,
            None => F::ZERO,
        };
        self.values
            .iter()
            .zip(public_products)
            .zip(&self.batching)
            .fold(initial, |target, ((&value, &public), &weight)| target + weight * (value - public))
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
    let (zerocheck, sumcheck, batching) = match protocol.variant() {
        Variant::ZeroKnowledge => (
            (rounds + 1) as f64 / field_size,
            ((rounds - 1) * (DEGREE - 1)) as f64 / field_size + (DEGREE - 1) as f64 / (field_size - 2.0),
            MATRIX_COUNT as f64 / field_size,
        ),
        Variant::Baseline => (
            rounds as f64 / field_size,
            (rounds * (BASELINE_DEGREE - 1)) as f64 / field_size,
            (MATRIX_COUNT - 1) as f64 / field_size,
        ),
    };
    let reduction_error = list_size * (zerocheck + sumcheck + batching) * (1.0 + 1e-12);
    let total_error = (2f64.powf(-opening.total_bits) + reduction_error) * (1.0 + 1e-12);
    Ok(RoundSoundness {
        opening_bits: opening.total_bits,
        reduction_bits: -reduction_error.log2(),
        total_bits: -total_error.log2(),
    })
}

fn check_dimensions<F: RsField, H: Hasher>(instance: &R1cs<F>, protocol: &Protocol<F, H>) -> Result<()> {
    if protocol.parameters().num_variables != instance.num_variables_for(protocol.variant()) {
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
    let protocol_label = match protocol.variant() {
        Variant::ZeroKnowledge => PROTOCOL_LABEL,
        Variant::Baseline => BASELINE_PROTOCOL_LABEL,
    };
    let labels = [protocol_label, b"/", F::NAME.as_bytes(), b"/", H::NAME.as_bytes(), b"/"].concat();
    let digest = instance.digest::<H>();
    Ok([labels.as_slice(), &digest, &protocol.parameters().to_bytes()].concat())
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
        let count = F::from_integer(1usize << free);
        let weight_sum =
            if free == 0 { F::ZERO } else { F::from_integer(free) * F::from_integer(1usize << (free - 1)) };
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

fn round_evaluate<F: Field>(polynomial: &[F], point: F) -> F {
    assert!(!polynomial.is_empty());
    polynomial.iter().rev().fold(F::ZERO, |value, &coefficient| value * point + coefficient)
}

fn round_boolean_sum<F: Field>(polynomial: &[F]) -> F {
    assert!(!polynomial.is_empty());
    polynomial[0] + polynomial.iter().copied().fold(F::ZERO, |sum, coefficient| sum + coefficient)
}

fn round_challenge<F: Field>(transcript: &mut impl Challenges, last: bool) -> Result<F> {
    assert!(F::BITS >= 2);
    if !last {
        return Ok(transcript.challenge_field());
    }
    let mut stream = transcript.challenge_stream();
    for _ in 0..128 {
        let value = F::sample(|bytes| stream.fill(bytes));
        if value != F::ZERO && value != F::ONE {
            assert!(value != F::ZERO && value != F::ONE);
            return Ok(value);
        }
    }
    Err(Error::InvalidProof("could not sample a non-Boolean R1CS challenge"))
}

fn linear<F: Field>(table: &[F], index: usize, half: usize) -> [F; 2] {
    [table[index], table[index + half] - table[index]]
}

fn folding_round_last<F: Field>(
    products: &[Vec<F>; MATRIX_COUNT],
    equality: &[F],
    inner_masks: &[F; MATRIX_COUNT],
) -> Round<F> {
    assert_eq!(equality.len(), 2);
    assert!(products.iter().all(|product| product.len() == 2));
    let [a, b, c] = std::array::from_fn(|matrix| {
        let [constant, slope] = linear(&products[matrix], 0, 1);
        let mask = inner_masks[matrix];
        [constant, slope - mask, mask]
    });
    let residual = [
        a[0] * b[0] - c[0],
        a[0] * b[1] + a[1] * b[0] - c[1],
        a[0] * b[2] + a[1] * b[1] + a[2] * b[0] - c[2],
        a[1] * b[2] + a[2] * b[1],
        a[2] * b[2],
    ];
    let [constant, slope] = linear(equality, 0, 1);
    let mut round = [F::ZERO; DEGREE];
    for (degree, &coefficient) in residual.iter().enumerate() {
        round[degree] += coefficient * constant;
        round[degree + 1] += coefficient * slope;
    }
    round
}

fn add_baseline_rounds<F: Field>(dst: &mut BaselineRound<F>, src: BaselineRound<F>) {
    for (d, s) in dst.iter_mut().zip(src) {
        *d += s;
    }
}

fn folding_round_first<F: Field>(cpu: &Cpu, a: &[F], b: &[F], equality: &[F]) -> BaselineRound<F> {
    let half = equality.len() / 2;
    assert!(half > 0 && half.is_power_of_two());
    assert!(a.len() == equality.len() && b.len() == equality.len());
    let isa = cpu.isa();
    let (a_lo, a_hi) = a.split_at(half);
    let (b_lo, b_hi) = b.split_at(half);
    let (e_lo, e_hi) = equality.split_at(half);
    if half < PARALLEL_ROUND_THRESHOLD {
        return kernels::r1cs_round_first(isa, a_lo, a_hi, b_lo, b_hi, e_lo, e_hi);
    }
    let partials = parallel::fold_pieces(
        half,
        PARALLEL_ROUND_PIECE_MIN,
        || [F::ZERO; BASELINE_DEGREE],
        |acc, range| {
            let chunk = kernels::r1cs_round_first(
                isa,
                &a_lo[range.clone()],
                &a_hi[range.clone()],
                &b_lo[range.clone()],
                &b_hi[range.clone()],
                &e_lo[range.clone()],
                &e_hi[range],
            );
            add_baseline_rounds(acc, chunk);
        },
    );
    let mut round = [F::ZERO; BASELINE_DEGREE];
    for partial in partials {
        add_baseline_rounds(&mut round, partial);
    }
    round
}

struct FoldRoundPiece<'a, F> {
    start: usize,
    a0: &'a mut [F],
    a1: &'a mut [F],
    b0: &'a mut [F],
    b1: &'a mut [F],
    c0: &'a mut [F],
    c1: &'a mut [F],
    e0: &'a mut [F],
    e1: &'a mut [F],
    acc: BaselineRound<F>,
}

#[allow(clippy::too_many_arguments)]
fn fold_and_round_tile<F: Field>(
    isa: Isa,
    tile: usize,
    piece: &mut FoldRoundPiece<'_, F>,
    a2: &[F],
    a3: &[F],
    b2: &[F],
    b3: &[F],
    c2: &[F],
    c3: &[F],
    e2: &[F],
    e3: &[F],
    point: F,
) {
    let len = piece.a0.len();
    assert!(tile >= 1 && piece.e1.len() == len);
    let mut offset = 0;
    while offset < len {
        let stop = (offset + tile).min(len);
        let src = piece.start + offset..piece.start + stop;
        kernels::fold_slice(isa, &mut piece.a0[offset..stop], &a2[src.clone()], point);
        kernels::fold_slice(isa, &mut piece.a1[offset..stop], &a3[src.clone()], point);
        kernels::fold_slice(isa, &mut piece.b0[offset..stop], &b2[src.clone()], point);
        kernels::fold_slice(isa, &mut piece.b1[offset..stop], &b3[src.clone()], point);
        kernels::fold_slice(isa, &mut piece.c0[offset..stop], &c2[src.clone()], point);
        kernels::fold_slice(isa, &mut piece.c1[offset..stop], &c3[src.clone()], point);
        kernels::fold_slice(isa, &mut piece.e0[offset..stop], &e2[src.clone()], point);
        kernels::fold_slice(isa, &mut piece.e1[offset..stop], &e3[src], point);
        let chunk = kernels::r1cs_round_general(
            isa,
            &piece.a0[offset..stop],
            &piece.a1[offset..stop],
            &piece.b0[offset..stop],
            &piece.b1[offset..stop],
            &piece.c0[offset..stop],
            &piece.c1[offset..stop],
            &piece.e0[offset..stop],
            &piece.e1[offset..stop],
        );
        add_baseline_rounds(&mut piece.acc, chunk);
        offset = stop;
    }
    assert_eq!(offset, len);
}

#[allow(clippy::too_many_arguments)]
fn build_fold_round_pieces<'a, F: Field>(
    a0: &'a mut [F],
    a1: &'a mut [F],
    b0: &'a mut [F],
    b1: &'a mut [F],
    c0: &'a mut [F],
    c1: &'a mut [F],
    e0: &'a mut [F],
    e1: &'a mut [F],
) -> Vec<FoldRoundPiece<'a, F>> {
    let quarter = a0.len();
    assert!(quarter >= PARALLEL_ROUND_THRESHOLD && e1.len() == quarter);
    let pieces = (parallel::threads() * 4).min(quarter / PARALLEL_ROUND_PIECE_MIN).max(1);
    let piece_len = quarter.div_ceil(pieces);
    let (ia0, mut ia1) = (a0.chunks_mut(piece_len), a1.chunks_mut(piece_len));
    let (mut ib0, mut ib1) = (b0.chunks_mut(piece_len), b1.chunks_mut(piece_len));
    let (mut ic0, mut ic1) = (c0.chunks_mut(piece_len), c1.chunks_mut(piece_len));
    let (mut ie0, mut ie1) = (e0.chunks_mut(piece_len), e1.chunks_mut(piece_len));
    let mut tasks = Vec::with_capacity(pieces);
    let mut start = 0;
    for pa0 in ia0 {
        let chunk_len = pa0.len();
        tasks.push(FoldRoundPiece {
            start,
            a0: pa0,
            a1: ia1.next().expect("a1"),
            b0: ib0.next().expect("b0"),
            b1: ib1.next().expect("b1"),
            c0: ic0.next().expect("c0"),
            c1: ic1.next().expect("c1"),
            e0: ie0.next().expect("e0"),
            e1: ie1.next().expect("e1"),
            acc: [F::ZERO; BASELINE_DEGREE],
        });
        start += chunk_len;
    }
    assert_eq!(start, quarter);
    tasks
}

fn fold_and_r1cs_round<F: Field>(
    cpu: &Cpu,
    products: &mut [Vec<F>; MATRIX_COUNT],
    equality: &mut Vec<F>,
    point: F,
) -> BaselineRound<F> {
    let len = equality.len();
    assert!(len >= 4 && len.is_multiple_of(4));
    assert!(products.iter().all(|product| product.len() == len));
    let half = len / 2;
    let quarter = half / 2;
    let isa = cpu.isa();
    let tile = (cpu.profile().sumcheck_fused_tile_len::<F>() / 2).max(64);
    let [a, b, c] = products;
    let (a_dst, a_src) = a.split_at_mut(half);
    let (b_dst, b_src) = b.split_at_mut(half);
    let (c_dst, c_src) = c.split_at_mut(half);
    let (e_dst, e_src) = equality.split_at_mut(half);
    let (a0, a1) = a_dst.split_at_mut(quarter);
    let (b0, b1) = b_dst.split_at_mut(quarter);
    let (c0, c1) = c_dst.split_at_mut(quarter);
    let (e0, e1) = e_dst.split_at_mut(quarter);
    let (a2, a3) = a_src.split_at(quarter);
    let (b2, b3) = b_src.split_at(quarter);
    let (c2, c3) = c_src.split_at(quarter);
    let (e2, e3) = e_src.split_at(quarter);
    let round = if quarter < PARALLEL_ROUND_THRESHOLD || parallel::threads() <= 1 {
        let mut piece =
            FoldRoundPiece { start: 0, a0, a1, b0, b1, c0, c1, e0, e1, acc: [F::ZERO; BASELINE_DEGREE] };
        fold_and_round_tile(isa, tile, &mut piece, a2, a3, b2, b3, c2, c3, e2, e3, point);
        piece.acc
    } else {
        let mut tasks = build_fold_round_pieces(a0, a1, b0, b1, c0, c1, e0, e1);
        parallel::for_each_piece_mut(&mut tasks, 1, |_, slice| {
            for piece in slice {
                fold_and_round_tile(isa, tile, piece, a2, a3, b2, b3, c2, c3, e2, e3, point);
            }
        });
        let mut total = [F::ZERO; BASELINE_DEGREE];
        for task in tasks {
            add_baseline_rounds(&mut total, task.acc);
        }
        total
    };
    a.truncate(half);
    b.truncate(half);
    c.truncate(half);
    equality.truncate(half);
    round
}

fn fold_reduction_tables<F: Field>(
    cpu: &Cpu,
    products: &mut [Vec<F>; MATRIX_COUNT],
    equality: &mut Vec<F>,
    point: F,
) {
    let len = equality.len();
    assert!(len.is_multiple_of(2));
    assert!(products.iter().all(|product| product.len() == len));
    let [a, b, c] = products;
    if (2 * PARALLEL_ROUND_THRESHOLD..2 * PARALLEL_FOLD_MAX).contains(&len) {
        parallel::join(
            || parallel::join(|| cpu.fold(a, point), || cpu.fold(b, point)),
            || parallel::join(|| cpu.fold(c, point), || cpu.fold(equality, point)),
        );
    } else {
        cpu.fold(a, point);
        cpu.fold(b, point);
        cpu.fold(c, point);
        cpu.fold(equality, point);
    }
}

fn prove_reduction<F: Field, H: Hasher>(
    cpu: &Cpu,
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
    let mut equality = cpu.eq_table(&beta);
    let mut alpha = Vec::with_capacity(rounds);
    let mut target = F::ZERO;
    let mut base_round = if rounds > 1 {
        folding_round_first(cpu, &products[0], &products[1], &equality)
    } else {
        [F::ZERO; 4]
    };
    for index in 0..rounds {
        if index != 0 {
            polynomial = mask_round(outer_masks, &alpha);
        }
        let constraint_round = if index + 1 == rounds {
            folding_round_last(&products, &equality, &inner_masks)
        } else {
            [base_round[0], base_round[1], base_round[2], base_round[3], F::ZERO, F::ZERO]
        };
        for (coefficient, from_constraints) in polynomial.iter_mut().zip(constraint_round) {
            *coefficient += eta * from_constraints;
        }
        transcript.send_fields(&polynomial);
        let point = round_challenge(transcript, index + 1 == rounds)?;
        alpha.push(point);
        target = round_evaluate(&polynomial, point);
        if index + 2 < rounds {
            base_round = fold_and_r1cs_round(cpu, &mut products, &mut equality, point);
        } else {
            fold_reduction_tables(cpu, &mut products, &mut equality, point);
        }
    }
    assert_eq!(equality.len(), 1);
    assert!(products.iter().all(|product| product.len() == 1));
    let last = alpha[rounds - 1];
    let values = std::array::from_fn(|index| products[index][0] + inner_masks[index] * (last * last - last));
    transcript.send_fields(&values);
    Ok(ReducedClaim::new(transcript, alpha, &beta, eta, values, target))
}

fn prove_baseline_reduction<F: Field, H: Hasher>(
    cpu: &Cpu,
    transcript: &mut ProverTranscript<H>,
    mut products: [Vec<F>; MATRIX_COUNT],
    rounds: usize,
) -> ReducedClaim<F> {
    assert!(rounds >= 1);
    assert!(products.iter().all(|product| product.len() == 1usize << rounds));
    let beta: Vec<F> = transcript.challenge_fields(rounds);
    let mut equality = cpu.eq_table(&beta);
    let mut alpha = Vec::with_capacity(rounds);
    let mut polynomial = folding_round_first(cpu, &products[0], &products[1], &equality);
    for index in 0..rounds {
        transcript.send_fields(&polynomial);
        let point: F = transcript.challenge_field();
        alpha.push(point);
        if index + 1 < rounds {
            polynomial = fold_and_r1cs_round(cpu, &mut products, &mut equality, point);
        } else {
            fold_reduction_tables(cpu, &mut products, &mut equality, point);
        }
    }
    assert_eq!(equality.len(), 1);
    assert!(products.iter().all(|product| product.len() == 1));
    let values = std::array::from_fn(|index| products[index][0]);
    transcript.send_fields(&values);
    ReducedClaim::new_baseline(transcript, alpha, values)
}

pub fn prove<F: RsField, H: Hasher>(
    instance: &R1cs<F>,
    protocol: &Protocol<F, H>,
    witness: &[F],
    rng: &mut Rng,
) -> Result<Proof> {
    assert!(instance.rounds >= 1);
    let finished = prove_unreleased(instance, protocol, witness, rng)?;
    let proof = finished.release(|proof| verify(instance, protocol, proof))?;
    assert!(!proof.0.is_empty());
    Ok(proof)
}

fn build_padded_table<F: Field>(witness: &[F], total_len: usize) -> Vec<F> {
    assert!(witness.len() <= total_len);
    if total_len < 4 * PARALLEL_ZERO_PIECE_MIN || parallel::threads() <= 1 {
        let mut table = vec![F::ZERO; total_len];
        table[..witness.len()].copy_from_slice(witness);
        return table;
    }
    let mut table: Vec<F> = pages::vec_with_capacity(total_len);
    let spare = &mut table.spare_capacity_mut()[..total_len];
    let wlen = witness.len();
    parallel::for_each_piece_mut(spare, PARALLEL_ZERO_PIECE_MIN, |start, piece| {
        let copy_end = wlen.saturating_sub(start).min(piece.len());
        if copy_end > 0 {
            for (slot, &val) in piece[..copy_end].iter_mut().zip(&witness[start..start + copy_end]) {
                slot.write(val);
            }
        }
        for slot in &mut piece[copy_end..] {
            slot.write(F::ZERO);
        }
    });
    unsafe { table.set_len(total_len) };
    assert_eq!(table.len(), total_len);
    table
}

fn prove_unreleased<F: RsField, H: Hasher>(
    instance: &R1cs<F>,
    protocol: &Protocol<F, H>,
    witness: &[F],
    rng: &mut Rng,
) -> Result<Finished> {
    let statement = statement(instance, protocol)?;
    if witness.len() != instance.witness_len {
        return Err(Error::InvalidInput("the R1CS witness has the wrong length"));
    }
    let variant = protocol.variant();
    let cpu = protocol.cpu();
    if !variant.is_zero_knowledge() {
        let table = build_padded_table(witness, instance.baseline_commitment_len);
        let (products, committed) =
            parallel::join(|| instance.products(witness), || protocol.commit_unmarked(table, rng));
        let products = products?;
        let (commitment, committed_witness) = committed?;
        let mut transcript = ProverTranscript::new(&statement).with_gpu(protocol.gpu().cloned());
        transcript.send_digest(&commitment.0);
        let reduced = prove_baseline_reduction(cpu, &mut transcript, products, instance.rounds);
        let (coefficients, target) = instance.build_linear_claim(cpu, &reduced, variant);
        return protocol.prove_linear_in_transcript(transcript, committed_witness, coefficients, target, rng);
    }
    let inner_masks: [F; MATRIX_COUNT] = std::array::from_fn(|_| rng.field());
    let outer_masks: Vec<OuterMask<F>> =
        (0..=instance.rounds).map(|_| std::array::from_fn(|_| rng.field())).collect();
    let mut table = build_padded_table(witness, instance.commitment_len);
    let offset = instance.half_len;
    assert!(witness.len() <= offset);
    assert_eq!(outer_masks.len(), instance.rounds + 1);
    table[offset..offset + MATRIX_COUNT].copy_from_slice(&inner_masks);
    for (index, mask) in outer_masks.iter().enumerate() {
        let start = offset + MATRIX_COUNT + index * OUTER_POWERS;
        table[start..start + OUTER_POWERS].copy_from_slice(mask);
    }
    let (products, committed) =
        parallel::join(|| instance.products(witness), || protocol.commit_unmarked(table, rng));
    let products = products?;
    let (commitment, committed_witness) = committed?;
    let mut transcript = ProverTranscript::new(&statement).with_gpu(protocol.gpu().cloned());
    transcript.send_digest(&commitment.0);
    let reduced = prove_reduction(cpu, &mut transcript, products, inner_masks, &outer_masks)?;
    let (coefficients, target) = instance.build_linear_claim(cpu, &reduced, variant);
    protocol.prove_linear_in_transcript(transcript, committed_witness, coefficients, target, rng)
}

fn read_field_array<F: Field, H: Hasher, const N: usize>(
    transcript: &mut VerifierTranscript<H>,
) -> Result<[F; N]> {
    assert!(F::BYTES <= 32);
    let bytes = transcript.read_bytes(N * F::BYTES)?;
    assert_eq!(bytes.len(), N * F::BYTES);
    let mut values = [F::ZERO; N];
    for (slot, chunk) in values.iter_mut().zip(bytes.chunks_exact(F::BYTES)) {
        *slot =
            F::from_bytes(chunk).ok_or(Error::InvalidProof("a field element is not encoded canonically"))?;
    }
    Ok(values)
}

fn start_verify_baseline<'a, F: RsField, H: Hasher>(
    instance: &'a R1cs<F>,
    protocol: &'a Protocol<F, H>,
    mut transcript: VerifierTranscript<'a, H>,
    commitment: Commitment,
) -> Result<PendingVerification<'a, F, H>> {
    assert!(!protocol.variant().is_zero_knowledge());
    let beta = transcript.challenge_fields(instance.rounds);
    let mut alpha = Vec::with_capacity(instance.rounds);
    let mut target = F::ZERO;
    for _ in 0..instance.rounds {
        let polynomial: BaselineRound<F> = read_field_array(&mut transcript)?;
        if round_boolean_sum(&polynomial) != target {
            return Err(Error::InvalidProof("the R1CS sumcheck round does not match the claimed sum"));
        }
        let point = transcript.challenge_field();
        alpha.push(point);
        target = round_evaluate(&polynomial, point);
    }
    assert_eq!(alpha.len(), instance.rounds);
    let values: [F; MATRIX_COUNT] = read_field_array(&mut transcript)?;
    let [a, b, c] = values;
    let equality =
        alpha.iter().zip(&beta).fold(F::ONE, |acc, (&x, &y)| acc * ((F::ONE - x) * (F::ONE - y) + x * y));
    if (a * b - c) * equality != target {
        return Err(Error::InvalidProof("the R1CS sumcheck final evaluation does not match"));
    }
    let reduced = ReducedClaim::new_baseline(&mut transcript, alpha, values);
    Ok(PendingVerification { instance, protocol, transcript, commitment, reduced })
}

pub fn start_verify<'a, F: RsField, H: Hasher>(
    instance: &'a R1cs<F>,
    protocol: &'a Protocol<F, H>,
    proof: &'a Proof,
) -> Result<PendingVerification<'a, F, H>> {
    let mut transcript = VerifierTranscript::new(&statement(instance, protocol)?, &proof.0);
    let commitment = Commitment(transcript.read_digest()?);
    if !protocol.variant().is_zero_knowledge() {
        return start_verify_baseline(instance, protocol, transcript, commitment);
    }
    let mut target = transcript.read_field()?;
    let eta = transcript.challenge_field();
    let beta = transcript.challenge_fields(instance.rounds);
    let mut alpha = Vec::with_capacity(instance.rounds);
    for index in 0..instance.rounds {
        let polynomial: Round<F> = read_field_array(&mut transcript)?;
        if round_boolean_sum(&polynomial) != target {
            return Err(Error::InvalidProof("the R1CS sumcheck round does not match the claimed sum"));
        }
        let point = round_challenge(&mut transcript, index + 1 == instance.rounds)?;
        alpha.push(point);
        target = round_evaluate(&polynomial, point);
    }
    assert_eq!(alpha.len(), beta.len());
    assert_eq!(alpha.len(), instance.rounds);
    let values: [F; MATRIX_COUNT] = read_field_array(&mut transcript)?;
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
    let variant = pending.protocol.variant();
    let target = pending.reduced.target(&evaluations.products);
    let deferred =
        pending.protocol.verify_deferred_in_transcript(pending.transcript, &pending.commitment, target)?;
    assert!(deferred.disclosed_main.len().is_power_of_two());
    let suffix_bits = deferred.disclosed_main.len().ilog2() as usize;
    let suffix_mask = deferred.disclosed_main.len() - 1;
    assert_eq!(deferred.folding_challenges.len() + suffix_bits, pending.instance.num_variables_for(variant));
    let mut mask_value = F::ZERO;
    if variant.is_zero_knowledge() {
        let mut cached_prefix = usize::MAX;
        let mut cached_weight = F::ZERO;
        pending.reduced.with_mask_coefficients(pending.instance.half_len, |index, coefficient| {
            let prefix = index >> suffix_bits;
            let suffix = index & suffix_mask;
            if prefix != cached_prefix {
                cached_prefix = prefix;
                cached_weight = eq_at_index(&deferred.folding_challenges, prefix);
            }
            mask_value += coefficient * cached_weight * deferred.disclosed_main[suffix];
        });
    }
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
    assert!(!pending.disclosed_main.is_empty());
    assert!(!pending.reduced.alpha.is_empty());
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
