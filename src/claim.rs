use crate::arch::{Isa, kernels};
use crate::backend::Cpu;
use crate::blake3;
use crate::field::Field;
use crate::gpu::Gpu;
use crate::parallel;
use crate::parameters::MASK_LEN;
use crate::reed_solomon::RsField;
use crate::witness::Row;
use std::mem::MaybeUninit;

const STACK_TERM_HALF_MAX: usize = 256;
const PARALLEL_EQ_DOT_MIN: usize = 1 << 14;
const POWER_CHECK_DOMAIN: &[u8] = b"zo0k/power-rows/check-point/";
const POWER_CHECK_BIT: u8 = 2;
const MAIN_MARK_DOMAIN: &[u8] = b"zo0k/main-rows/mark-point/";

#[derive(Clone, Debug)]
pub struct Claim<F, M> {
    pub main: M,
    pub aux: Vec<F>,
    pub target: F,
}

#[derive(Clone, Debug)]
pub struct FoldedClaim<F, M> {
    pub main: M,
    pub aux: Vec<F>,
    pub mask: Option<[F; MASK_LEN]>,
    pub target: F,
}

pub type ProverClaim<F> = Claim<F, Vec<F>>;
pub type ProverFoldedClaim<F> = FoldedClaim<F, Vec<F>>;

pub type VerifierClaim<F> = Claim<F, LinearForm<F>>;
pub type VerifierFoldedClaim<F> = FoldedClaim<F, LinearForm<F>>;

impl<F: Field> ProverFoldedClaim<F> {
    pub fn evaluate(&self, cpu: &Cpu, row: &Row<F>) -> F {
        assert_eq!(self.mask.is_some(), row.mask.is_some());
        let mask_dot = match (&self.mask, &row.mask) {
            (Some(a), Some(b)) => cpu.inner_product(a, b),
            (None, None) => F::ZERO,
            _ => unreachable!("folded claim and row masks match"),
        };
        cpu.inner_product(&self.main, &row.main) + cpu.inner_product(&self.aux, &row.aux) + mask_dot
    }
}

pub(crate) struct EqFactor<F> {
    pub hi: Vec<F>,
    pub lo: Vec<F>,
}

impl<F: Field> EqFactor<F> {
    pub(crate) fn new(cpu: &Cpu, point: &[F]) -> Self {
        let lo_bits = point.len().min(cpu.profile().claim_tile_log::<F>() as usize);
        let split = point.len() - lo_bits;
        let (hi_point, lo_point) = point.split_at(split);
        let hi = cpu.eq_table(hi_point);
        let lo = cpu.eq_table(lo_point);
        assert_eq!(hi.len(), 1usize << split);
        assert_eq!(lo.len(), 1usize << lo_bits);
        Self { hi, lo }
    }

    pub(crate) fn len(&self) -> usize {
        self.hi.len() * self.lo.len()
    }

    pub(crate) fn inner_product(&self, cpu: &Cpu, values: &[F]) -> F {
        let isa = cpu.isa();
        assert_eq!(values.len(), self.len());
        let tile = self.lo.len();
        let tiles = self.hi.len();
        assert!(tile >= 1 && tiles >= 1);
        if values.len() < PARALLEL_EQ_DOT_MIN || tiles < 2 {
            let mut sum = F::ZERO;
            for (t, &w) in self.hi.iter().enumerate() {
                sum += w * kernels::inner_product(isa, &self.lo, &values[t * tile..(t + 1) * tile]);
            }
            return sum;
        }
        let partials = parallel::fold_pieces(
            tiles,
            1,
            || F::ZERO,
            |sum, range| {
                for t in range {
                    let dot = kernels::inner_product(isa, &self.lo, &values[t * tile..(t + 1) * tile]);
                    *sum += self.hi[t] * dot;
                }
            },
        );
        partials.into_iter().fold(F::ZERO, |a, b| a + b)
    }

    pub(crate) fn to_dense_scaled(&self, cpu: &Cpu, scale: F) -> Vec<F> {
        let isa = cpu.isa();
        let total = self.len();
        let tile = self.lo.len();
        assert!(total >= 1 && tile >= 1);
        assert_eq!(total, self.hi.len() * tile);
        let mut out: Vec<F> = Vec::with_capacity(total);
        let spare = &mut out.spare_capacity_mut()[..total];
        if total < PARALLEL_EQ_DOT_MIN {
            for (t, dst) in spare.chunks_exact_mut(tile).enumerate() {
                kernels::scale_to_uninit(isa, dst, &self.lo, scale * self.hi[t]);
            }
        } else {
            parallel::for_each_chunk_mut(spare, tile, 1 << 11, |t, dst| {
                kernels::scale_to_uninit(isa, dst, &self.lo, scale * self.hi[t]);
            });
        }
        unsafe { out.set_len(total) };
        assert_eq!(out.len(), total);
        out
    }
}

pub(crate) struct EqFoldedClaim<F> {
    pub eq: EqFactor<F>,
    pub scale: F,
    pub mask: Option<[F; MASK_LEN]>,
    pub target: F,
}

#[derive(Clone, Copy, Debug)]
pub struct PowerRow<F> {
    pub scale: F,
    pub base: F,
}

pub trait MainCoefficients<F> {
    fn add_power_rows(&mut self, cpu: &Cpu, rows: &[PowerRow<F>]);

    fn add_power_rows_positioned(&mut self, cpu: &Cpu, rows: &[(PowerRow<F>, Option<usize>)])
    where
        F: Copy,
    {
        let plain: Vec<PowerRow<F>> = rows.iter().map(|&(row, _)| row).collect();
        self.add_power_rows(cpu, &plain);
    }
}

fn square_pow2<F: Field>(mut value: F, log_exp: u32) -> F {
    assert!(log_exp <= 63);
    for _ in 0..log_exp {
        value = value.square();
    }
    assert!(log_exp < 64);
    value
}

fn reset_powers_at<F: Field>(
    powers: &mut Vec<F>,
    rows: &[PowerRow<F>],
    tile_steps: &[F],
    tile_log: u32,
    pos: usize,
) {
    assert_eq!(rows.len(), tile_steps.len());
    powers.clear();
    let tile_len = 1usize << tile_log;
    if pos.is_multiple_of(tile_len) {
        let tile_idx = (pos >> tile_log) as u64;
        for (row, &step) in rows.iter().zip(tile_steps) {
            powers.push(row.scale * step.pow(tile_idx));
        }
    } else {
        let exp = pos as u64;
        for row in rows {
            powers.push(row.scale * row.base.pow(exp));
        }
    }
    assert_eq!(powers.len(), rows.len());
}

fn add_power_rows_slice<F: Field>(cpu: &Cpu, target: &mut [F], rows: &[PowerRow<F>]) {
    if rows.is_empty() || target.is_empty() {
        return;
    }
    assert!(target.len() <= isize::MAX as usize);
    let isa = cpu.isa();
    let tile_log = cpu.profile().claim_tile_log::<F>();
    let tile_len = 1usize << tile_log;
    assert_eq!(tile_len, cpu.profile().claim_tile_len::<F>());
    let tile_steps: Vec<F> = rows.iter().map(|row| square_pow2(row.base, tile_log)).collect();
    let piece_min = tile_len.max(1 << 11);
    parallel::for_each_piece_mut_with(
        target,
        piece_min,
        || (Vec::with_capacity(rows.len()), usize::MAX),
        |state, piece_start, piece| {
            if state.1 != piece_start {
                reset_powers_at(&mut state.0, rows, &tile_steps, tile_log, piece_start);
            }
            for tile in piece.chunks_mut(tile_len) {
                let full = tile.len() == tile_len;
                for ((row, power), &step) in rows.iter().zip(state.0.iter_mut()).zip(&tile_steps) {
                    kernels::add_powers_slice(isa, tile, row.base, *power);
                    *power *= if full { step } else { row.base.pow(tile.len() as u64) };
                }
            }
            state.1 = piece_start + piece.len();
        },
    );
}

impl<F: Field> MainCoefficients<F> for Vec<F> {
    fn add_power_rows(&mut self, cpu: &Cpu, rows: &[PowerRow<F>]) {
        add_power_rows_slice(cpu, self, rows);
    }
}

struct FusedPowerState<F> {
    lo_powers: Vec<F>,
    hi_powers: Vec<F>,
    next_tile: usize,
    constant: F,
    quadratic: F,
}

impl<F: Field> FusedPowerState<F> {
    fn new(rows_len: usize) -> Self {
        Self {
            lo_powers: Vec::with_capacity(rows_len),
            hi_powers: Vec::with_capacity(rows_len),
            next_tile: usize::MAX,
            constant: F::ZERO,
            quadratic: F::ZERO,
        }
    }

    fn sync_tile(&mut self, rows: &[PowerRow<F>], tile_steps: &[F], half_steps: &[F], tile_idx: usize) {
        assert!(rows.len() == tile_steps.len() && rows.len() == half_steps.len());
        if self.next_tile == tile_idx {
            return;
        }
        self.lo_powers.clear();
        self.hi_powers.clear();
        let exp = tile_idx as u64;
        for ((row, &step), &half_step) in rows.iter().zip(tile_steps).zip(half_steps) {
            let lo = row.scale * step.pow(exp);
            self.lo_powers.push(lo);
            self.hi_powers.push(lo * half_step);
        }
        self.next_tile = tile_idx;
        assert_eq!(self.lo_powers.len(), rows.len());
    }

    fn apply_and_advance(
        &mut self,
        isa: Isa,
        lo_tile: &mut [F],
        hi_tile: &mut [F],
        rows: &[PowerRow<F>],
        steps: &[F],
    ) {
        assert_eq!(lo_tile.len(), hi_tile.len());
        for (((row, lp), hp), &step) in
            rows.iter().zip(self.lo_powers.iter_mut()).zip(self.hi_powers.iter_mut()).zip(steps)
        {
            kernels::add_powers_slice(isa, lo_tile, row.base, *lp);
            kernels::add_powers_slice(isa, hi_tile, row.base, *hp);
            *lp *= step;
            *hp *= step;
        }
        self.next_tile += 1;
        assert_eq!(self.lo_powers.len(), rows.len());
    }
}

fn write_scaled_uninit<'a, F: Field>(
    isa: Isa,
    dst: &'a mut [MaybeUninit<F>],
    src: &[F],
    scale: F,
) -> &'a mut [F] {
    let len = dst.len();
    assert_eq!(len, src.len());
    kernels::scale_to_uninit(isa, dst, src, scale);
    let slice = unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<F>(), len) };
    assert_eq!(slice.len(), len);
    slice
}

fn scale_slice_parallel<F: Field>(isa: Isa, dst: &mut [F], scale: F) {
    assert!(dst.len() <= isize::MAX as usize);
    if scale == F::ONE || dst.is_empty() {
        return;
    }
    if dst.len() < PARALLEL_EQ_DOT_MIN {
        kernels::scale_slice(isa, dst, scale);
    } else {
        parallel::for_each_piece_mut(dst, 1 << 11, |_, piece| kernels::scale_slice(isa, piece, scale));
    }
    assert!(dst.len() < usize::MAX);
}

fn split_positioned<F: Copy>(rows: &[(PowerRow<F>, Option<usize>)]) -> (Vec<PowerRow<F>>, Vec<(usize, F)>) {
    let mut unpositioned = Vec::with_capacity(rows.len());
    let mut positioned = Vec::with_capacity(rows.len());
    for &(row, pos) in rows {
        match pos {
            Some(index) => positioned.push((index, row.scale)),
            None => unpositioned.push(row),
        }
    }
    assert_eq!(unpositioned.len() + positioned.len(), rows.len());
    assert!(unpositioned.len() <= rows.len());
    (unpositioned, positioned)
}

fn should_use_transposed<F: Field>(n: usize, positioned: &[(PowerRow<F>, Option<usize>)]) -> bool {
    const TRANSPOSE_MIN_LEN: usize = 1 << 16;
    const TRANSPOSE_MAX_THREADS: usize = 4;
    const MIN_QUERIES_PER_COSET_1T: usize = 7;
    const MIN_QUERIES_PER_COSET_MT: usize = 9;
    let threads = parallel::threads();
    assert!(threads >= 1);
    if threads > TRANSPOSE_MAX_THREADS
        || n < TRANSPOSE_MIN_LEN
        || !n.is_power_of_two()
        || positioned.len() < 16
    {
        return false;
    }
    let mut cosets: Vec<usize> = positioned.iter().filter_map(|&(_, pos)| pos.map(|i| i / n)).collect();
    if cosets.len() < 16 {
        return false;
    }
    let count = cosets.len();
    cosets.sort_unstable();
    cosets.dedup();
    assert!(!cosets.is_empty());
    let threshold = if threads <= 2 { MIN_QUERIES_PER_COSET_1T } else { MIN_QUERIES_PER_COSET_MT };
    count >= cosets.len().saturating_mul(threshold)
}

pub fn power_rows_point<F: Field>(rows: &[PowerRow<F>], len: usize) -> F {
    assert!(F::BYTES <= blake3::OUT_LEN && len >= 1);
    let mut hasher = blake3::Hasher::new();
    hasher.update(POWER_CHECK_DOMAIN).update(&(len as u64).to_le_bytes());
    let mut encoding = [0u8; blake3::OUT_LEN];
    for row in rows {
        row.scale.write_bytes(&mut encoding[..F::BYTES]);
        hasher.update(&encoding[..F::BYTES]);
        row.base.write_bytes(&mut encoding[..F::BYTES]);
        hasher.update(&encoding[..F::BYTES]);
    }
    let mut digest = hasher.finalize();
    digest[0] |= POWER_CHECK_BIT;
    let point = F::from_bytes(&digest[..F::BYTES]).expect("every string of the field length is an element");
    assert!(point != F::ZERO && point != F::ONE);
    point
}

pub fn power_rows_agree<F: Field>(cpu: &Cpu, rows: &[PowerRow<F>], sums: &[F]) -> bool {
    let len = sums.len();
    assert!(!rows.is_empty());
    assert!(len.is_power_of_two() && len <= isize::MAX as usize);
    let point = power_rows_point(rows, len);
    let mut expected = F::ZERO;
    for row in rows {
        let mut power = row.base * point;
        let mut product = row.scale;
        for _ in 0..len.trailing_zeros() {
            product *= F::ONE + power;
            power = power.square();
        }
        expected += product;
    }
    cpu.evaluate(sums, point) == expected
}

pub fn main_mark_point<F: Field>(rows: usize, main_len: usize) -> Vec<F> {
    assert!(F::BYTES <= blake3::OUT_LEN && rows >= 1 && main_len.is_power_of_two());
    let point: Vec<F> = (0..main_len.trailing_zeros())
        .map(|coordinate| {
            let mut hasher = blake3::Hasher::new();
            hasher.update(MAIN_MARK_DOMAIN).update(F::NAME.as_bytes());
            hasher.update(&(rows as u64).to_le_bytes()).update(&(main_len as u64).to_le_bytes());
            hasher.update(&u64::from(coordinate).to_le_bytes());
            let mut digest = hasher.finalize();
            digest[0] |= POWER_CHECK_BIT;
            F::from_bytes(&digest[..F::BYTES]).expect("every string of the field length is an element")
        })
        .collect();
    assert!(point.len() == main_len.trailing_zeros() as usize);
    assert!(point.iter().all(|&coordinate| coordinate != F::ZERO && coordinate != F::ONE));
    point
}

pub(crate) fn eq_dot_agrees<F: Field>(
    cpu: &Cpu,
    eq: &EqFactor<F>,
    folded_main: &[F],
    weights: &[F],
    values: &[F],
) -> bool {
    assert!(eq.len() == folded_main.len() && weights.len() == values.len());
    assert!(!weights.is_empty());
    eq.inner_product(cpu, folded_main) == cpu.inner_product(weights, values)
}

pub fn folded_main_agrees<F: Field>(
    cpu: &Cpu,
    point: &[F],
    folded_main: &[F],
    weights: &[F],
    values: &[F],
) -> bool {
    assert!(point.len() < usize::BITS as usize && folded_main.len() == 1 << point.len());
    assert!(weights.len() == values.len());
    eq_dot_agrees(cpu, &EqFactor::new(cpu, point), folded_main, weights, values)
}

fn device_takes<F: Field>(cpu: &Cpu, gpu: Option<&Gpu>, rows: usize, len: usize) -> bool {
    assert!(len >= 1);
    let Some(terms_min) = gpu.and_then(|gpu| gpu.power_terms_min::<F>(cpu.isa(), parallel::threads())) else {
        return false;
    };
    rows >= 1 && rows.saturating_mul(len) >= terms_min
}

fn device_power_rows<F: Field>(cpu: &Cpu, gpu: &Gpu, rows: &[PowerRow<F>], len: usize) -> Option<Vec<F>> {
    assert!(!rows.is_empty() && len.is_power_of_two());
    let pairs: Vec<(F, F)> = rows.iter().map(|row| (row.scale, row.base)).collect();
    let sums = gpu.power_rows(&pairs, len).ok()?;
    if sums.len() != len || !power_rows_agree(cpu, rows, &sums) {
        gpu.retire();
        assert!(gpu.is_retired());
        return None;
    }
    Some(sums)
}

fn add_device_power_rows<F: Field>(
    cpu: &Cpu,
    main_form: &mut [F],
    rows: &[PowerRow<F>],
    sums: Option<Vec<F>>,
) {
    let isa = cpu.isa();
    assert!(!rows.is_empty() && !main_form.is_empty());
    let Some(sums) = sums else {
        return add_power_rows_slice(cpu, main_form, rows);
    };
    assert_eq!(sums.len(), main_form.len());
    parallel::for_each_piece_mut(main_form, 1 << 11, |start, piece| {
        kernels::xor_slice(isa, piece, &sums[start..start + piece.len()]);
    });
}

fn materialize_fused_from_eq<F: Field>(
    isa: Isa,
    eq: &EqFactor<F>,
    scale: F,
    rows: &[PowerRow<F>],
    next_main: &[F],
) -> (Vec<F>, (F, F)) {
    let total = eq.len();
    let half = total / 2;
    let tile_len = eq.lo.len();
    let tile_log = tile_len.trailing_zeros();
    let half_tiles = half / tile_len;
    assert_eq!(eq.hi.len(), 2 * half_tiles);
    assert_eq!(next_main.len(), total);
    let tile_steps: Vec<F> = rows.iter().map(|r| square_pow2(r.base, tile_log)).collect();
    let half_steps: Vec<F> = rows.iter().map(|r| square_pow2(r.base, half.trailing_zeros())).collect();
    let (main_lo, main_hi) = next_main.split_at(half);
    let mut main_form: Vec<F> = Vec::with_capacity(total);
    let (form_lo, form_hi) = main_form.spare_capacity_mut()[..total].split_at_mut(half);
    let chunks_min = (1usize << 11).div_ceil(tile_len).max(1);
    let states = parallel::fold_pair_chunks_mut_with(
        form_lo,
        form_hi,
        tile_len,
        chunks_min,
        || FusedPowerState::new(rows.len()),
        |state, tile_start, lo_piece, hi_piece| {
            state.sync_tile(rows, &tile_steps, &half_steps, tile_start);
            for (k, (lo_u, hi_u)) in
                lo_piece.chunks_exact_mut(tile_len).zip(hi_piece.chunks_exact_mut(tile_len)).enumerate()
            {
                let t = tile_start + k;
                let lo_tile = write_scaled_uninit(isa, lo_u, &eq.lo, scale * eq.hi[t]);
                let hi_tile = write_scaled_uninit(isa, hi_u, &eq.lo, scale * eq.hi[half_tiles + t]);
                state.apply_and_advance(isa, lo_tile, hi_tile, rows, &tile_steps);
                let off = t * tile_len;
                let (tc, tq) = kernels::round_coefficients(
                    isa,
                    lo_tile,
                    hi_tile,
                    &main_lo[off..off + tile_len],
                    &main_hi[off..off + tile_len],
                );
                state.constant += tc;
                state.quadratic += tq;
            }
        },
    );
    unsafe { main_form.set_len(total) };
    let r0 = states.into_iter().fold((F::ZERO, F::ZERO), |a, s| (a.0 + s.constant, a.1 + s.quadratic));
    (main_form, r0)
}

pub(crate) fn materialize_and_round_from_eq<F: RsField>(
    cpu: &Cpu,
    gpu: Option<&Gpu>,
    eq: &EqFactor<F>,
    scale: F,
    positioned: &[(PowerRow<F>, Option<usize>)],
    next_main: &[F],
) -> (Vec<F>, (F, F)) {
    let total = eq.len();
    assert_eq!(next_main.len(), total);
    assert!(total >= 2 && total.is_power_of_two());
    if let Some(gpu) = gpu.filter(|_| device_takes::<F>(cpu, gpu, positioned.len(), total)) {
        let rows: Vec<PowerRow<F>> = positioned.iter().map(|&(row, _)| row).collect();
        let (sums, mut main_form) =
            parallel::join(|| device_power_rows(cpu, gpu, &rows, total), || eq.to_dense_scaled(cpu, scale));
        add_device_power_rows(cpu, &mut main_form, &rows, sums);
        let r0 = cpu.round_coefficients(&main_form, next_main);
        return (main_form, r0);
    }
    if should_use_transposed::<F>(total, positioned) {
        let (unpositioned, queries) = split_positioned(positioned);
        let mut main_form = eq.to_dense_scaled(cpu, scale);
        add_power_rows_slice(cpu, &mut main_form, &unpositioned);
        kernels::add_transposed_queries(cpu.isa(), cpu.profile(), &mut main_form, &queries);
        let r0 = cpu.round_coefficients(&main_form, next_main);
        return (main_form, r0);
    }
    let rows: Vec<PowerRow<F>> = positioned.iter().map(|&(row, _)| row).collect();
    if total / 2 < eq.lo.len() {
        let mut main_form = eq.to_dense_scaled(cpu, scale);
        add_power_rows_slice(cpu, &mut main_form, &rows);
        let r0 = cpu.round_coefficients(&main_form, next_main);
        return (main_form, r0);
    }
    materialize_fused_from_eq(cpu.isa(), eq, scale, &rows, next_main)
}

fn scale_add_fused<F: Field>(
    cpu: &Cpu,
    main_form: &mut [F],
    scale: F,
    rows: &[PowerRow<F>],
    next_main: &[F],
) -> (F, F) {
    let isa = cpu.isa();
    let total = main_form.len();
    let half = total / 2;
    let tile_len = cpu.profile().claim_tile_len::<F>();
    let tile_log = cpu.profile().claim_tile_log::<F>();
    assert_eq!(next_main.len(), total);
    assert!(half >= tile_len && half.is_multiple_of(tile_len));
    let tile_steps: Vec<F> = rows.iter().map(|r| square_pow2(r.base, tile_log)).collect();
    let half_steps: Vec<F> = rows.iter().map(|r| square_pow2(r.base, half.trailing_zeros())).collect();
    let (form_lo, form_hi) = main_form.split_at_mut(half);
    let (main_lo, main_hi) = next_main.split_at(half);
    let chunks_min = (1usize << 11).div_ceil(tile_len).max(1);
    let states = parallel::fold_pair_chunks_mut_with(
        form_lo,
        form_hi,
        tile_len,
        chunks_min,
        || FusedPowerState::new(rows.len()),
        |state, tile_start, lo_piece, hi_piece| {
            state.sync_tile(rows, &tile_steps, &half_steps, tile_start);
            for (k, (lo_tile, hi_tile)) in
                lo_piece.chunks_exact_mut(tile_len).zip(hi_piece.chunks_exact_mut(tile_len)).enumerate()
            {
                kernels::scale_slice(isa, lo_tile, scale);
                kernels::scale_slice(isa, hi_tile, scale);
                state.apply_and_advance(isa, lo_tile, hi_tile, rows, &tile_steps);
                let off = (tile_start + k) * tile_len;
                let (tc, tq) = kernels::round_coefficients(
                    isa,
                    lo_tile,
                    hi_tile,
                    &main_lo[off..off + tile_len],
                    &main_hi[off..off + tile_len],
                );
                state.constant += tc;
                state.quadratic += tq;
            }
        },
    );
    states.into_iter().fold((F::ZERO, F::ZERO), |a, s| (a.0 + s.constant, a.1 + s.quadratic))
}

pub(crate) fn scale_add_powers_and_round<F: RsField>(
    cpu: &Cpu,
    gpu: Option<&Gpu>,
    main_form: &mut [F],
    scale: F,
    positioned: &[(PowerRow<F>, Option<usize>)],
    next_main: &[F],
) -> (F, F) {
    let total = main_form.len();
    assert_eq!(next_main.len(), total);
    assert!(total >= 2 && total.is_power_of_two());
    if let Some(gpu) = gpu.filter(|_| device_takes::<F>(cpu, gpu, positioned.len(), total)) {
        let rows: Vec<PowerRow<F>> = positioned.iter().map(|&(row, _)| row).collect();
        let (sums, ()) = parallel::join(
            || device_power_rows(cpu, gpu, &rows, total),
            || scale_slice_parallel(cpu.isa(), main_form, scale),
        );
        add_device_power_rows(cpu, main_form, &rows, sums);
        return cpu.round_coefficients(main_form, next_main);
    }
    if should_use_transposed::<F>(total, positioned) {
        let (unpositioned, queries) = split_positioned(positioned);
        scale_slice_parallel(cpu.isa(), main_form, scale);
        add_power_rows_slice(cpu, main_form, &unpositioned);
        kernels::add_transposed_queries(cpu.isa(), cpu.profile(), main_form, &queries);
        return cpu.round_coefficients(main_form, next_main);
    }
    let rows: Vec<PowerRow<F>> = positioned.iter().map(|&(row, _)| row).collect();
    if total / 2 < cpu.profile().claim_tile_len::<F>() {
        kernels::scale_slice(cpu.isa(), main_form, scale);
        add_power_rows_slice(cpu, main_form, &rows);
        return cpu.round_coefficients(main_form, next_main);
    }
    scale_add_fused(cpu, main_form, scale, &rows, next_main)
}

#[derive(Clone, Copy, Debug)]
struct PowerTerm<F> {
    scale: F,
    base: F,
    position: Option<usize>,
    added_at_challenge: usize,
    added_at_scale: usize,
}

#[derive(Clone, Debug)]
pub struct LinearForm<F> {
    num_variables: usize,
    min_variables: usize,
    terms: Vec<Term<F>>,
    power_terms: Vec<PowerTerm<F>>,
    folded_challenges: Vec<F>,
    scales: Vec<F>,
}

#[derive(Clone, Debug)]
struct Term<F> {
    scale: F,
    factors: Vec<[F; 2]>,
}

fn fold_step_in_place<F: Field>(isa: Isa, lo: &mut [F], hi: &[F], zero: F, one: F) {
    assert_eq!(lo.len(), hi.len());
    if zero + one == F::ONE {
        kernels::fold_slice(isa, lo, hi, one);
    } else {
        for (l, &h) in lo.iter_mut().zip(hi) {
            *l = *l * zero + h * one;
        }
    }
    assert!(lo.len() <= isize::MAX as usize);
}

fn eval_term_in_buffer<F: Field>(isa: Isa, term: &Term<F>, folded: &mut [F], values_hi: &[F]) -> F {
    assert_eq!(folded.len(), values_hi.len());
    let [zero, one] = term.factors[0];
    fold_step_in_place(isa, folded, values_hi, zero, one);
    let mut active = folded.len();
    for &[zero, one] in &term.factors[1..] {
        let next = active / 2;
        let (lo, hi) = folded[..active].split_at_mut(next);
        fold_step_in_place(isa, lo, hi, zero, one);
        active = next;
    }
    assert_eq!(active, 1);
    term.scale * folded[0]
}

fn eval_term<F: Field>(isa: Isa, term: &Term<F>, values: &[F]) -> F {
    assert_eq!(values.len(), 1usize << term.factors.len());
    assert!(term.factors.len() <= 60);
    if term.factors.is_empty() {
        return term.scale * values[0];
    }
    let half = values.len() / 2;
    if half <= STACK_TERM_HALF_MAX {
        let mut buf = [F::ZERO; STACK_TERM_HALF_MAX];
        buf[..half].copy_from_slice(&values[..half]);
        return eval_term_in_buffer(isa, term, &mut buf[..half], &values[half..]);
    }
    let mut folded = values[..half].to_vec();
    eval_term_in_buffer(isa, term, &mut folded, &values[half..])
}

fn merge_positioned_scales<F: Field>(positioned: &mut [(usize, F)]) -> (Vec<usize>, Vec<F>) {
    assert!(!positioned.is_empty());
    positioned.sort_unstable_by_key(|&(pos, _)| pos);
    let mut positions = Vec::with_capacity(positioned.len());
    let mut scales = Vec::with_capacity(positioned.len());
    let mut i = 0;
    for _ in 0..positioned.len() {
        if i >= positioned.len() {
            break;
        }
        let pos = positioned[i].0;
        let mut scale = positioned[i].1;
        let mut j = i + 1;
        for _ in i + 1..positioned.len() {
            if j >= positioned.len() || positioned[j].0 != pos {
                break;
            }
            scale += positioned[j].1;
            j += 1;
        }
        if scale != F::ZERO {
            positions.push(pos);
            scales.push(scale);
        }
        i = j;
    }
    assert_eq!(positions.len(), scales.len());
    (positions, scales)
}

impl<F: Field> LinearForm<F> {
    pub fn evaluation(point: &[F]) -> Self {
        Self::evaluation_with_min_vars(point, 0)
    }

    pub(crate) fn zero_with_min_vars(num_variables: usize, min_variables: usize) -> Self {
        assert!(min_variables <= num_variables);
        assert!(num_variables <= 60);
        Self {
            num_variables,
            min_variables,
            terms: Vec::new(),
            power_terms: Vec::new(),
            folded_challenges: Vec::new(),
            scales: Vec::new(),
        }
    }

    pub(crate) fn evaluation_with_min_vars(point: &[F], min_variables: usize) -> Self {
        assert!(min_variables <= point.len());
        let factors = point.iter().map(|&z| [F::ONE - z, z]).collect();
        let form = Self {
            num_variables: point.len(),
            min_variables,
            terms: vec![Term { scale: F::ONE, factors }],
            power_terms: Vec::new(),
            folded_challenges: Vec::new(),
            scales: Vec::new(),
        };
        assert_eq!(form.num_variables, point.len());
        form
    }

    pub(crate) fn fix_and_scale(&mut self, challenges: &[F], batching: F) {
        assert!(challenges.len() <= self.num_variables);
        let old_vars = self.num_variables;
        let new_vars = old_vars - challenges.len();
        assert!(new_vars >= self.min_variables);
        for term in &mut self.terms {
            let mut factor = batching;
            for ([zero, one], &challenge) in term.factors.drain(..challenges.len()).zip(challenges) {
                factor *= zero + (one - zero) * challenge;
            }
            term.scale *= factor;
        }
        self.folded_challenges.extend_from_slice(challenges);
        if batching != F::ONE {
            self.scales.push(batching);
        }
        self.num_variables = new_vars;
        assert!(self.terms.iter().all(|term| term.factors.len() == self.num_variables));
    }

    pub fn fix(&mut self, challenges: &[F]) {
        self.fix_and_scale(challenges, F::ONE);
    }

    pub fn scale(&mut self, factor: F) {
        for term in &mut self.terms {
            term.scale *= factor;
        }
        if factor != F::ONE {
            self.scales.push(factor);
        }
    }

    fn scale_suffixes(&self) -> Vec<F> {
        let len = self.scales.len();
        let mut suffixes = vec![F::ONE; len + 1];
        for i in (0..len).rev() {
            suffixes[i] = suffixes[i + 1] * self.scales[i];
        }
        assert_eq!(suffixes.len(), len + 1);
        assert_eq!(suffixes[len], F::ONE);
        suffixes
    }

    fn resolve_power_scale(&self, term: &PowerTerm<F>, suffixes: &[F]) -> F {
        assert!(term.added_at_scale < suffixes.len());
        assert!(term.added_at_challenge <= self.folded_challenges.len());
        let scale = term.scale * suffixes[term.added_at_scale];
        if scale == F::ZERO {
            return F::ZERO;
        }
        let ch = &self.folded_challenges[term.added_at_challenge..];
        if ch.is_empty() {
            return scale;
        }
        scale * kernels::fold_power_factor(term.base, self.num_variables, ch)
    }

    pub fn evaluate(&self, cpu: &Cpu, values: &[F]) -> F {
        let isa = cpu.isa();
        assert!(self.num_variables <= 60);
        assert_eq!(values.len(), 1usize << self.num_variables);
        let mut total = F::ZERO;
        for term in &self.terms {
            total += eval_term(isa, term, values);
        }
        if self.power_terms.is_empty() {
            return total;
        }
        let suffixes = self.scale_suffixes();
        if values.len() == 1 {
            let sum: F = self.power_terms.iter().map(|t| self.resolve_power_scale(t, &suffixes)).sum();
            return total + sum * values[0];
        }
        for term in &self.power_terms {
            let scale = self.resolve_power_scale(term, &suffixes);
            if scale != F::ZERO {
                total += scale * kernels::eval_horner(isa, values, term.base);
            }
        }
        total
    }

    pub fn to_dense(&self, cpu: &Cpu) -> Vec<F> {
        let mut dense = vec![F::ZERO; 1 << self.num_variables];
        let mut tensor = Vec::with_capacity(dense.len());
        for term in &self.terms {
            tensor.clear();
            tensor.push(term.scale);
            for &[zero, one] in term.factors.iter().rev() {
                for i in 0..tensor.len() {
                    tensor.push(tensor[i] * one);
                    if zero != F::ONE {
                        tensor[i] *= zero;
                    }
                }
            }
            dense.iter_mut().zip(&tensor).for_each(|(entry, &value)| *entry += value);
        }
        if !self.power_terms.is_empty() {
            let suffixes = self.scale_suffixes();
            let power_rows: Vec<PowerRow<F>> = self
                .power_terms
                .iter()
                .filter_map(|term| {
                    let scale = self.resolve_power_scale(term, &suffixes);
                    (scale != F::ZERO).then_some(PowerRow { scale, base: term.base })
                })
                .collect();
            dense.add_power_rows(cpu, &power_rows);
        }
        assert_eq!(dense.len(), 1 << self.num_variables);
        dense
    }

    fn push_power_term(&mut self, row: PowerRow<F>, position: Option<usize>) {
        if row.scale == F::ZERO {
            return;
        }
        assert!(self.min_variables <= self.num_variables);
        self.power_terms.push(PowerTerm {
            scale: row.scale,
            base: row.base,
            position,
            added_at_challenge: self.folded_challenges.len(),
            added_at_scale: self.scales.len(),
        });
    }
}

impl<F: RsField> LinearForm<F> {
    pub(crate) fn evaluate_rs(&self, cpu: &Cpu, values: &[F]) -> F {
        let isa = cpu.isa();
        assert!(self.num_variables <= 60);
        assert_eq!(values.len(), 1usize << self.num_variables);
        let mut total = F::ZERO;
        for term in &self.terms {
            total += eval_term(isa, term, values);
        }
        if self.power_terms.is_empty() {
            return total;
        }
        let suffixes = self.scale_suffixes();
        if values.len() == 1 {
            let sum: F = self.power_terms.iter().map(|t| self.resolve_power_scale(t, &suffixes)).sum();
            return total + sum * values[0];
        }
        let mut positioned: Vec<(usize, F)> = Vec::with_capacity(self.power_terms.len());
        for term in &self.power_terms {
            let scale = self.resolve_power_scale(term, &suffixes);
            if scale == F::ZERO {
                continue;
            }
            match term.position {
                Some(pos) => positioned.push((pos, scale)),
                None => total += scale * kernels::eval_horner(isa, values, term.base),
            }
        }
        if !positioned.is_empty() {
            let (positions, scales) = merge_positioned_scales(&mut positioned);
            if !positions.is_empty() {
                let mut evals = vec![F::ZERO; positions.len()];
                kernels::evaluate_at_batch(isa, cpu.profile(), values, &positions, &mut evals);
                total += kernels::inner_product(isa, &scales, &evals);
            }
        }
        total
    }
}

impl<F: Field> MainCoefficients<F> for LinearForm<F> {
    fn add_power_rows(&mut self, _cpu: &Cpu, rows: &[PowerRow<F>]) {
        self.power_terms.reserve(rows.len());
        for &row in rows {
            self.push_power_term(row, None);
        }
        assert!(self.power_terms.len() <= self.power_terms.capacity());
        assert!(self.min_variables <= self.num_variables);
    }

    fn add_power_rows_positioned(&mut self, _cpu: &Cpu, rows: &[(PowerRow<F>, Option<usize>)]) {
        self.power_terms.reserve(rows.len());
        for &(row, position) in rows {
            self.push_power_term(row, position);
        }
        assert!(self.power_terms.len() <= self.power_terms.capacity());
        assert!(self.min_variables <= self.num_variables);
    }
}

impl<F: Field> VerifierClaim<F> {
    pub fn evaluation(point: &[F], value: F) -> Self {
        Self { main: LinearForm::evaluation(point), aux: Vec::new(), target: value }
    }

    pub(crate) fn evaluation_with_min_vars(point: &[F], value: F, min_vars: usize) -> Self {
        Self { main: LinearForm::evaluation_with_min_vars(point, min_vars), aux: Vec::new(), target: value }
    }
}

impl<F: Field> ProverClaim<F> {
    pub fn evaluation(cpu: &Cpu, point: &[F], value: F) -> Self {
        Self { main: cpu.eq_table(point), aux: Vec::new(), target: value }
    }
}
