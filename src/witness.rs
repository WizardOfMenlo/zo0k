use crate::arch::kernels;
use crate::backend::Cpu;
use crate::field::Field;
use crate::gpu::Gpu;
use crate::hash::Hasher;
use crate::mask::Mask;
use crate::oracle::Oracle;
use crate::parameters::{MASK_LEN, Stage};
use crate::reed_solomon::RsField;
use crate::rng::Rng;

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
            let encoded = kernels::encode_batch(cpu.isa(), cpu.profile(), &row_parts, stage.domain_size);
            assert_eq!(encoded.len(), rows);
            return encoded;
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
        let encoded = kernels::encode_batch(cpu.isa(), cpu.profile(), &row_parts, stage.domain_size);
        assert_eq!(encoded.len(), total_rows);
        encoded
    }
}

pub struct Witness<F> {
    pub(crate) message: Message<F>,
    pub(crate) oracle: Oracle<F>,
    pub(crate) base_case_mask: Option<Row<F>>,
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
        let has_mask = is_last && stage.is_zero_knowledge();
        let base_case_mask = has_mask.then(|| Row::sample(stage, rng));
        let rows = message.encode(cpu, stage, base_case_mask.as_ref());
        assert_eq!(rows.len(), stage.rows() + usize::from(has_mask));
        Self { oracle: Oracle::commit_with_gpu::<H>(cpu, gpu, rows), message, base_case_mask }
    }
}
