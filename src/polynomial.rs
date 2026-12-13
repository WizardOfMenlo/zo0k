use crate::arch::{Isa, kernels};
use crate::backend::Cpu;
use crate::field::Field;
use crate::parallel;
use std::mem::MaybeUninit;

const PARALLEL_THRESHOLD: usize = 1 << 15;
const MIN_PIECE: usize = 1 << 13;
const EQ_OUTER_MIN_VARS: usize = 14;
const EQ_LO_VARS: usize = 10;

fn eq_table_doubling<F: Field>(isa: Isa, point: &[F], allow_parallel: bool) -> Vec<F> {
    let total = 1usize << point.len();
    let mut table = Vec::with_capacity(total);
    table.push(F::ONE);
    for &coordinate in point.iter().rev() {
        let half = table.len();
        assert!(2 * half <= table.capacity());
        let (low, high) = {
            let ptr = table.as_mut_ptr();
            unsafe {
                (
                    std::slice::from_raw_parts_mut(ptr, half),
                    std::slice::from_raw_parts_mut(ptr.add(half).cast(), half),
                )
            }
        };
        if !allow_parallel || half < PARALLEL_THRESHOLD {
            kernels::eq_extend_uninit(isa, low, high, coordinate);
        } else {
            parallel::for_each_pair_mut(low, high, MIN_PIECE, |low_piece, high_piece| {
                kernels::eq_extend_uninit(isa, low_piece, high_piece, coordinate);
            });
        }
        unsafe { table.set_len(2 * half) };
    }
    assert_eq!(table.len(), total);
    table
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
    kernels::scale_to_uninit(isa, out_tile, row_tile(0), weights[0]);
    let out: &mut [F] = unsafe { std::slice::from_raw_parts_mut(out_tile.as_mut_ptr().cast(), len) };
    let groups = (rows - 1) / 4;
    for group in 0..groups {
        let r = 1 + group * 4;
        kernels::add_scaled_4_slice(
            isa,
            out,
            [row_tile(r), row_tile(r + 1), row_tile(r + 2), row_tile(r + 3)],
            [weights[r], weights[r + 1], weights[r + 2], weights[r + 3]],
        );
    }
    for (row, &weight) in weights.iter().enumerate().skip(1 + groups * 4) {
        kernels::add_scaled_slice(isa, out, row_tile(row), weight);
    }
}

impl Cpu {
    pub fn evaluate<F: Field>(&self, coefficients: &[F], x: F) -> F {
        let isa = self.isa();
        let len = coefficients.len();
        if len < PARALLEL_THRESHOLD {
            return kernels::eval_horner(isa, coefficients, x);
        }
        let pieces = parallel::map_pieces(len, MIN_PIECE, |range| {
            (range.len(), kernels::eval_horner(isa, &coefficients[range], x))
        });
        assert!(!pieces.is_empty());
        let mut value = F::ZERO;
        for (piece_len, piece_val) in pieces.into_iter().rev() {
            value = value * x.pow(piece_len as u64) + piece_val;
        }
        assert!(len >= PARALLEL_THRESHOLD);
        value
    }

    pub fn inner_product<F: Field>(&self, a: &[F], b: &[F]) -> F {
        let isa = self.isa();
        assert_eq!(a.len(), b.len());
        if a.len() < PARALLEL_THRESHOLD {
            kernels::inner_product(isa, a, b)
        } else {
            let pieces = parallel::map_pieces(a.len(), MIN_PIECE, |range| {
                kernels::inner_product(isa, &a[range.clone()], &b[range])
            });
            assert!(!pieces.is_empty());
            pieces.into_iter().fold(F::ZERO, |x, y| x + y)
        }
    }

    pub fn add_powers<F: Field>(&self, target: &mut [F], x: F, scale: F) {
        kernels::add_powers_slice(self.isa(), target, x, scale);
    }

    pub fn fold<F: Field>(&self, values: &mut Vec<F>, challenge: F) {
        let isa = self.isa();
        assert!(values.len().is_multiple_of(2));
        let half = values.len() / 2;
        let (low, high) = values.split_at_mut(half);
        if half < PARALLEL_THRESHOLD {
            kernels::fold_slice(isa, low, high, challenge);
        } else {
            let high = &*high;
            parallel::for_each_piece_mut(low, MIN_PIECE, |start, piece| {
                kernels::fold_slice(isa, piece, &high[start..start + piece.len()], challenge);
            });
        }
        values.truncate(half);
        assert_eq!(values.len(), half);
    }

    pub(crate) fn eq_table_serial<F: Field>(&self, point: &[F]) -> Vec<F> {
        let isa = self.isa();
        assert!(point.len() < usize::BITS as usize);
        let table = eq_table_doubling(isa, point, false);
        assert_eq!(table.len(), 1usize << point.len());
        table
    }

    pub fn eq_table<F: Field>(&self, point: &[F]) -> Vec<F> {
        let isa = self.isa();
        if point.len() < EQ_OUTER_MIN_VARS {
            return eq_table_doubling(isa, point, true);
        }
        let total = 1usize << point.len();
        let (hi_point, lo_point) = point.split_at(point.len() - EQ_LO_VARS);
        let eq_hi = eq_table_doubling(isa, hi_point, true);
        let eq_lo = eq_table_doubling(isa, lo_point, true);
        let lo_len = eq_lo.len();
        assert_eq!(eq_hi.len() * lo_len, total);
        let mut table: Vec<F> = Vec::with_capacity(total);
        let spare = &mut table.spare_capacity_mut()[..total];
        parallel::for_each_chunk_mut(spare, lo_len, MIN_PIECE, |idx, dst| {
            kernels::scale_to_uninit(isa, dst, &eq_lo, eq_hi[idx]);
        });
        unsafe { table.set_len(total) };
        assert_eq!(table.len(), total);
        table
    }

    pub(crate) fn fold_rows_serial<F: Field>(&self, table: &[F], weights: &[F]) -> Vec<F> {
        assert!(!weights.is_empty() && table.len().is_multiple_of(weights.len()));
        let width = table.len() / weights.len();
        if width == 0 {
            return Vec::new();
        }
        let isa = self.isa();
        if width == 1 {
            return vec![kernels::inner_product(isa, table, weights)];
        }
        let tile_len = self.profile().fold_rows_tile_len::<F>();
        let mut folded: Vec<F> = Vec::with_capacity(width);
        let spare = &mut folded.spare_capacity_mut()[..width];
        for (index, tile) in spare.chunks_mut(tile_len).enumerate() {
            fold_rows_tile_uninit(isa, table, weights, index * tile_len, tile);
        }
        unsafe { folded.set_len(width) };
        assert_eq!(folded.len(), width);
        folded
    }

    pub fn fold_rows<F: Field>(&self, table: &[F], weights: &[F]) -> Vec<F> {
        assert!(!weights.is_empty() && table.len().is_multiple_of(weights.len()));
        let width = table.len() / weights.len();
        if width == 0 {
            return Vec::new();
        }
        if width == 1 {
            return vec![self.inner_product(table, weights)];
        }
        let isa = self.isa();
        let tile_len = self.profile().fold_rows_tile_len::<F>();
        let mut folded: Vec<F> = Vec::with_capacity(width);
        let spare = &mut folded.spare_capacity_mut()[..width];
        let process = |piece_start: usize, piece: &mut [MaybeUninit<F>]| {
            for (index, tile) in piece.chunks_mut(tile_len).enumerate() {
                fold_rows_tile_uninit(isa, table, weights, piece_start + index * tile_len, tile);
            }
        };
        if width < PARALLEL_THRESHOLD {
            process(0, spare);
        } else {
            parallel::for_each_piece_mut(spare, MIN_PIECE, process);
        }
        unsafe { folded.set_len(width) };
        assert_eq!(folded.len(), width);
        folded
    }

    pub fn evaluate_multilinear<F: Field>(&self, table: &[F], point: &[F]) -> F {
        assert_eq!(table.len(), 1 << point.len());
        let mut values = table.to_vec();
        for &coordinate in point {
            self.fold(&mut values, coordinate);
        }
        assert_eq!(values.len(), 1);
        values[0]
    }

    pub fn round_coefficients<F: Field>(&self, a: &[F], b: &[F]) -> (F, F) {
        let isa = self.isa();
        assert_eq!(a.len(), b.len());
        assert!(a.len().is_multiple_of(2));
        let half = a.len() / 2;
        let (a_low, a_high) = a.split_at(half);
        let (b_low, b_high) = b.split_at(half);
        if half < PARALLEL_THRESHOLD {
            kernels::round_coefficients(isa, a_low, a_high, b_low, b_high)
        } else {
            let pieces = parallel::map_pieces(half, MIN_PIECE, |range| {
                kernels::round_coefficients(
                    isa,
                    &a_low[range.clone()],
                    &a_high[range.clone()],
                    &b_low[range.clone()],
                    &b_high[range],
                )
            });
            assert!(!pieces.is_empty());
            pieces.into_iter().fold((F::ZERO, F::ZERO), |x, y| (x.0 + y.0, x.1 + y.1))
        }
    }
}

pub fn evaluate<F: Field>(coefficients: &[F], x: F) -> F {
    Cpu::detect().evaluate(coefficients, x)
}

pub fn inner_product<F: Field>(a: &[F], b: &[F]) -> F {
    Cpu::detect().inner_product(a, b)
}

pub fn add_powers<F: Field>(target: &mut [F], x: F, scale: F) {
    Cpu::detect().add_powers(target, x, scale);
}

pub fn fold<F: Field>(values: &mut Vec<F>, challenge: F) {
    Cpu::detect().fold(values, challenge);
}

pub fn eq_table<F: Field>(point: &[F]) -> Vec<F> {
    Cpu::detect().eq_table(point)
}

pub fn fold_rows<F: Field>(table: &[F], weights: &[F]) -> Vec<F> {
    Cpu::detect().fold_rows(table, weights)
}

pub fn evaluate_multilinear<F: Field>(table: &[F], point: &[F]) -> F {
    Cpu::detect().evaluate_multilinear(table, point)
}

pub fn round_coefficients<F: Field>(a: &[F], b: &[F]) -> (F, F) {
    Cpu::detect().round_coefficients(a, b)
}
