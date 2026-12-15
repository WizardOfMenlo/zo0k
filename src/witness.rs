use crate::arch::kernels;
use crate::backend::Cpu;
use crate::error::{Error, Result};
use crate::field::Field;
use crate::gpu::{Gpu, MERKLE_ROWS_MAX, QueuedRows};
use crate::hash::Hasher;
use crate::mask::Mask;
use crate::merkle;
use crate::oracle::{Opening, Oracle};
use crate::pages;
use crate::parallel;
use crate::parameters::{MASK_LEN, Stage};
use crate::reed_solomon::{self, RsField};
use crate::rng::Rng;
use crate::sumcheck;
use crate::transcript::ProverTranscript;
use std::marker::PhantomData;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Row<F> {
    pub main: Vec<F>,
    pub aux: Vec<F>,
    pub mask: Option<[F; MASK_LEN]>,
    pub seed: Vec<F>,
}

impl<F: Field> Row<F> {
    pub fn sample(stage: &Stage, rng: &mut Rng) -> Self {
        let zero_knowledge = stage.is_zero_knowledge();
        let mask = zero_knowledge.then(|| [rng.field(), rng.field()]);
        let row = Self {
            main: rng.fields(stage.main_len),
            aux: rng.fields(stage.aux_len),
            mask,
            seed: rng.fields(stage.seed_len),
        };
        assert_eq!(row.mask.is_some(), zero_knowledge);
        assert_eq!(row.polynomial().len(), stage.dimension());
        row
    }

    pub fn add_scaled(&self, cpu: &Cpu, other: &Self, scale: F) -> Self {
        assert_eq!(self.main.len(), other.main.len());
        assert_eq!(self.aux.len(), other.aux.len());
        assert_eq!(self.seed.len(), other.seed.len());
        assert_eq!(self.mask.is_some(), other.mask.is_some());
        let combine = |a: &[F], b: &[F]| -> Vec<F> {
            let mut out = a.to_vec();
            kernels::add_scaled_slice(cpu.isa(), &mut out, b, scale);
            out
        };
        let mask = match (self.mask, other.mask) {
            (Some(a), Some(b)) => Some([a[0] + b[0] * scale, a[1] + b[1] * scale]),
            (None, None) => None,
            _ => unreachable!("row masks match"),
        };
        Self {
            main: combine(&self.main, &other.main),
            aux: combine(&self.aux, &other.aux),
            mask,
            seed: combine(&self.seed, &other.seed),
        }
    }

    pub fn polynomial(&self) -> Vec<F> {
        let mask: &[F] = self.mask.as_ref().map_or(&[], <[F; MASK_LEN]>::as_slice);
        [&self.seed[..], mask, &self.main, &self.aux].concat()
    }

    pub fn to_fields(&self) -> Vec<F> {
        let mask: &[F] = self.mask.as_ref().map_or(&[], <[F; MASK_LEN]>::as_slice);
        [&self.main[..], &self.aux, mask, &self.seed].concat()
    }

    pub fn from_fields(stage: &Stage, fields: &[F]) -> Self {
        assert_eq!(fields.len(), stage.dimension());
        let (main, rest) = fields.split_at(stage.main_len);
        let (aux, rest) = rest.split_at(stage.aux_len);
        let (mask_slice, seed) = rest.split_at(stage.mask_len);
        let mask = if stage.is_zero_knowledge() { Some([mask_slice[0], mask_slice[1]]) } else { None };
        assert_eq!(seed.len(), stage.seed_len);
        Self { main: main.to_vec(), aux: aux.to_vec(), mask, seed: seed.to_vec() }
    }
}

#[derive(Clone, Debug)]
pub struct Message<F> {
    pub main: Vec<F>,
    pub aux: Vec<F>,
    pub mask: Option<Mask<F>>,
    pub seeds: Vec<F>,
}

const COPY_PIECE_LEN_MIN: usize = 1 << 12;

fn copied<F: Field>(source: &[F]) -> Vec<F> {
    let len = source.len();
    let mut copy: Vec<F> = pages::vec_with_capacity(len);
    assert!(copy.is_empty() && copy.capacity() >= len);
    let spare = &mut copy.spare_capacity_mut()[..len];
    parallel::for_each_piece_mut(spare, COPY_PIECE_LEN_MIN, |start, piece| {
        for (slot, value) in piece.iter_mut().zip(&source[start..]) {
            slot.write(*value);
        }
    });
    unsafe { copy.set_len(len) };
    assert_eq!(copy.len(), len);
    copy
}

trait Encoder<F: RsField> {
    type Code;

    fn encode<const P: usize>(self, parts: &[[&[F]; P]], len: usize, main_part: usize) -> Self::Code;
}

struct OnCpu<'a>(&'a Cpu);

struct OnCpuCommit<'a, H>(&'a Cpu, PhantomData<H>);

struct OnDevice<'a> {
    gpu: &'a Gpu,
    kept_rows: Option<usize>,
}

impl<F: RsField> Encoder<F> for OnCpu<'_> {
    type Code = Vec<Vec<F>>;

    fn encode<const P: usize>(self, parts: &[[&[F]; P]], len: usize, main_part: usize) -> Vec<Vec<F>> {
        assert!(!parts.is_empty() && main_part < P);
        let encoded = kernels::encode_batch(self.0.isa(), self.0.profile(), parts, len);
        assert_eq!(encoded.len(), parts.len());
        encoded
    }
}

impl<F: RsField, H: Hasher> Encoder<F> for OnCpuCommit<'_, H> {
    type Code = Oracle<F>;

    fn encode<const P: usize>(self, parts: &[[&[F]; P]], len: usize, main_part: usize) -> Oracle<F> {
        assert!(!parts.is_empty() && main_part < P);
        let (rows, tree) = reed_solomon::encode_and_commit_batch_rs::<F, H, P>(parts, len, self.0);
        assert_eq!(rows.len(), parts.len());
        Oracle::from_parts(rows, tree)
    }
}

impl<F: RsField> Encoder<F> for OnDevice<'_> {
    type Code = Result<QueuedRows>;

    fn encode<const P: usize>(self, parts: &[[&[F]; P]], len: usize, main_part: usize) -> Result<QueuedRows> {
        assert!(!parts.is_empty() && main_part < P);
        let keep = self.kept_rows.map(|rows| (main_part, rows));
        let queued = self.gpu.queue_rows(parts, len, keep)?;
        assert!(queued.shape() == (parts.len(), len));
        Ok(queued)
    }
}

impl<F: RsField> Message<F> {
    pub fn new(stage: &Stage, main: Vec<F>, aux: Vec<F>, rng: &mut Rng) -> Self {
        assert_eq!(main.len(), stage.rows() * stage.main_len);
        assert_eq!(aux.len(), stage.rows() * stage.aux_len);
        let (mask, seeds) = if stage.is_zero_knowledge() {
            (Some(Mask::sample(stage.folding, rng)), rng.fields(stage.rows() * stage.seed_len))
        } else {
            (None, Vec::new())
        };
        assert_eq!(seeds.len(), stage.rows() * stage.seed_len);
        Self { main, aux, mask, seeds }
    }

    pub fn encode(&self, cpu: &Cpu, stage: &Stage, extra_row: Option<&Row<F>>) -> Vec<Vec<F>> {
        let total_rows = stage.rows() + usize::from(extra_row.is_some());
        let encoded = self.encode_with(stage, extra_row, OnCpu(cpu));
        assert_eq!(encoded.len(), total_rows);
        assert!(encoded.iter().all(|row| row.len() == stage.domain_size));
        encoded
    }

    fn commit_cpu<H: Hasher>(&self, cpu: &Cpu, stage: &Stage, extra_row: Option<&Row<F>>) -> Oracle<F> {
        let total_rows = stage.rows() + usize::from(extra_row.is_some());
        let oracle = self.encode_with(stage, extra_row, OnCpuCommit::<H>(cpu, PhantomData));
        assert_eq!(oracle.shape(), (total_rows, stage.domain_size));
        assert!(!oracle.is_on_device());
        oracle
    }

    fn encode_with<E: Encoder<F>>(&self, stage: &Stage, extra_row: Option<&Row<F>>, encoder: E) -> E::Code {
        let rows = stage.rows();
        let total_rows = rows + usize::from(extra_row.is_some());
        assert!(rows >= 1 && total_rows >= rows);
        assert_eq!(self.mask.is_some(), stage.is_zero_knowledge());
        let Some(mask) = &self.mask else {
            assert!(extra_row.is_none());
            assert!(self.seeds.is_empty() && self.aux.is_empty());
            let width = stage.main_len;
            let row_parts: Vec<[&[F]; 1]> =
                (0..rows).map(|row| [&self.main[row * width..(row + 1) * width]]).collect();
            return encoder.encode(&row_parts, stage.domain_size, 0);
        };
        let masks = mask.rows();
        fn of_row<F>(table: &[F], rows: usize, row: usize) -> &[F] {
            let width = table.len() / rows;
            &table[row * width..(row + 1) * width]
        }
        let mut row_parts: Vec<[&[F]; 4]> = Vec::with_capacity(total_rows);
        for (row, mask_row) in masks.iter().enumerate() {
            row_parts.push([
                of_row(&self.seeds, rows, row),
                &mask_row[..],
                of_row(&self.main, rows, row),
                of_row(&self.aux, rows, row),
            ]);
        }
        if let Some(extra) = extra_row {
            let extra_mask = extra.mask.as_ref().expect("zero-knowledge extra row carries a mask");
            row_parts.push([&extra.seed[..], &extra_mask[..], &extra.main[..], &extra.aux[..]]);
        }
        assert_eq!(row_parts.len(), total_rows);
        encoder.encode(&row_parts, stage.domain_size, 2)
    }

    pub(crate) fn copy_before_fold(&self) -> Self {
        let copy = Self {
            main: copied(&self.main),
            aux: copied(&self.aux),
            mask: self.mask.clone(),
            seeds: self.seeds.clone(),
        };
        assert!(copy.main.len() == self.main.len() && copy.aux.len() == self.aux.len());
        assert!(copy.seeds.len() == self.seeds.len() && copy.mask.is_some() == self.mask.is_some());
        copy
    }

    pub(crate) fn spent_or_kept(self, on_device: bool) -> (Option<Vec<F>>, Option<Self>) {
        assert!(!self.main.is_empty());
        assert!(self.mask.is_some() || self.seeds.is_empty());
        if on_device {
            return (None, Some(self));
        }
        let Self { main, .. } = self;
        (Some(main), None)
    }

    fn main_offered(cpu: &Cpu, gpu: &Gpu, stage: &Stage) -> bool {
        assert!(stage.rows() >= 1 && stage.main_len >= 1);
        let Some(terms_min) = gpu.main_terms_min::<F>(cpu.isa(), parallel::threads()) else {
            return false;
        };
        stage.main_len.is_power_of_two() && stage.rows().saturating_mul(stage.main_len) >= terms_min
    }

    fn commit_on_device<H: Hasher>(
        &self,
        cpu: &Cpu,
        gpu: &Gpu,
        stage: &Stage,
        extra_row: Option<&Row<F>>,
        marked: bool,
    ) -> Option<(Oracle<F>, Option<Vec<F>>)> {
        let rows = stage.rows() + usize::from(extra_row.is_some());
        assert!(rows >= 1 && stage.domain_size >= 1);
        let bytes_min = gpu.commit_bytes_min::<H, F>(cpu.isa(), parallel::threads())?;
        let bytes = rows.checked_mul(stage.domain_size)?.checked_mul(F::BYTES)?;
        if bytes < bytes_min || rows > MERKLE_ROWS_MAX {
            return None;
        }
        let kept_rows = (marked && Self::main_offered(cpu, gpu, stage)).then_some(stage.rows());
        let queued = self.encode_with(stage, extra_row, OnDevice { gpu, kept_rows }).ok()?;
        let marks = queued.marks_with(|| sumcheck::main_marks(cpu, &self.main, stage.rows()));
        let oracle = Oracle::commit_device::<H>(cpu, queued.finish().ok()?).ok()?;
        assert!(oracle.is_on_device() && oracle.shape() == (rows, stage.domain_size));
        assert!(marks.is_some() == oracle.kept().is_some() && (marked || marks.is_none()));
        Some((oracle, marks))
    }
}

pub struct Witness<F> {
    pub(crate) message: Message<F>,
    pub(crate) oracle: Oracle<F>,
    pub(crate) base_case_mask: Option<Row<F>>,
    pub(crate) marks: Option<Vec<F>>,
}

impl<F: RsField> Witness<F> {
    pub(crate) fn fits(&self, stage: &Stage, is_last: bool) -> bool {
        let rows = stage.rows();
        let zero_knowledge = stage.is_zero_knowledge();
        let has_mask = is_last && zero_knowledge;
        self.message.mask.as_ref().map(Mask::folding) == zero_knowledge.then_some(stage.folding)
            && self.message.main.len() == rows * stage.main_len
            && self.message.aux.len() == rows * stage.aux_len
            && self.message.seeds.len() == rows * stage.seed_len
            && self.base_case_mask.is_some() == has_mask
            && self.oracle.shape() == (rows + usize::from(has_mask), stage.domain_size)
    }

    pub(crate) fn commit<H: Hasher>(
        cpu: &Cpu,
        gpu: Option<&Gpu>,
        stage: &Stage,
        message: Message<F>,
        is_last: bool,
        rng: &mut Rng,
    ) -> Self {
        let witness = Self::commit_with::<H>(cpu, gpu, stage, message, is_last, rng, false);
        assert!(witness.marks.is_none() && witness.oracle.kept().is_none());
        witness
    }

    pub(crate) fn commit_marked<H: Hasher>(
        cpu: &Cpu,
        gpu: Option<&Gpu>,
        stage: &Stage,
        message: Message<F>,
        is_last: bool,
        rng: &mut Rng,
    ) -> Self {
        let witness = Self::commit_with::<H>(cpu, gpu, stage, message, is_last, rng, true);
        assert!(witness.marks.is_some() == witness.oracle.kept().is_some());
        assert!(witness.marks.as_ref().is_none_or(|marks| marks.len() == stage.rows()));
        witness
    }

    fn commit_with<H: Hasher>(
        cpu: &Cpu,
        gpu: Option<&Gpu>,
        stage: &Stage,
        message: Message<F>,
        is_last: bool,
        rng: &mut Rng,
        marked: bool,
    ) -> Self {
        let has_mask = is_last && stage.is_zero_knowledge();
        assert!(message.main.len() == stage.rows() * stage.main_len && stage.domain_size >= 1);
        let base_case_mask = has_mask.then(|| Row::sample(stage, rng));
        let extra = base_case_mask.as_ref();
        let total_rows = stage.rows() + usize::from(has_mask);
        let on_device = gpu.and_then(|gpu| message.commit_on_device::<H>(cpu, gpu, stage, extra, marked));
        let (oracle, marks) = match on_device {
            Some(committed) => committed,
            None => {
                let use_gpu_merkle =
                    gpu.is_some_and(|g| merkle::will_use_gpu::<H, F>(cpu, g, total_rows, stage.domain_size));
                let oracle = if use_gpu_merkle {
                    let rows = message.encode(cpu, stage, extra);
                    assert_eq!(rows.len(), total_rows);
                    Oracle::commit_with_gpu::<H>(cpu, gpu, rows)
                } else {
                    message.commit_cpu::<H>(cpu, stage, extra)
                };
                (oracle, None)
            }
        };
        assert!(oracle.shape() == (total_rows, stage.domain_size));
        Self { oracle, message, base_case_mask, marks }
    }
}

pub(crate) struct Committed<'a, F> {
    pub(crate) oracle: &'a Oracle<F>,
    pub(crate) stage: &'a Stage,
    pub(crate) message: Option<&'a Message<F>>,
    pub(crate) base_case_mask: Option<&'a Row<F>>,
}

impl<F: RsField> Committed<'_, F> {
    pub(crate) fn open<H: Hasher>(
        &self,
        cpu: &Cpu,
        transcript: &mut ProverTranscript<H>,
        positions: &[usize],
        width: usize,
    ) -> Result<Opening<F>> {
        assert!(self.message.is_some() || !self.oracle.is_on_device());
        let error = match self.oracle.try_open(cpu, transcript, positions, width) {
            Ok(opening) => return Ok(opening),
            Err(error) => error,
        };
        let Some(message) = self.message else {
            return Err(error);
        };
        let rebuilt = message.commit_cpu::<H>(cpu, self.stage, self.base_case_mask);
        if rebuilt.root() != self.oracle.root() {
            self.oracle.distrust();
            return Err(Error::Device(format!(
                "the gpu failed after it committed to a codeword that the cpu does not reproduce: {error}"
            )));
        }
        assert!(rebuilt.shape() == self.oracle.shape() && !rebuilt.is_on_device());
        Ok(rebuilt.open(cpu, transcript, positions, width))
    }
}
