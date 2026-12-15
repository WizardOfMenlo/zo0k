use crate::arch::{Isa, kernels};
use crate::backend::Cpu;
use crate::error::{Error, Result};
use crate::field::{Field, Gf2_128, Gf2_256};
use crate::gpu::{DeviceRows, Gpu};
use crate::hash::{Digest, Domain, Hasher};
use crate::merkle::{self, MerkleTree};
use crate::parallel;
use crate::transcript::{ProverTranscript, VerifierTranscript};
use std::any::TypeId;

const PARALLEL_THRESHOLD: usize = 1 << 12;
const LEAF_BATCH_MAX: usize = Isa::HASH_LANES_MAX;
const POINTER_BITS_MIN: u32 = 16;

const DEVICE_LIES: &str = "the gpu reads back blocks that its commitment does not hold";

enum Rows<F> {
    Host(Vec<Vec<F>>),
    Device(DeviceRows),
}

pub struct Oracle<F> {
    rows: Rows<F>,
    tree: MerkleTree,
}

fn gathered_leaves<H: Hasher, F: Field>(
    isa: Isa,
    start: usize,
    width: usize,
    gathered: &[F],
    scratch: &mut Vec<u8>,
) -> Vec<Digest> {
    assert!(width >= 1 && !gathered.is_empty() && gathered.len().is_multiple_of(width));
    let count = gathered.len() / width;
    let leaf_len_bytes = 8 + width * F::BYTES;
    scratch.resize(count * leaf_len_bytes, 0);
    for (lane, (column, leaf)) in
        gathered.chunks_exact(width).zip(scratch.chunks_exact_mut(leaf_len_bytes)).enumerate()
    {
        leaf[..8].copy_from_slice(&((start + lane) as u64).to_le_bytes());
        for (element, bytes) in column.iter().zip(leaf[8..].chunks_exact_mut(F::BYTES)) {
            element.write_bytes(bytes);
        }
    }
    let mut leaves = vec![[0u8; 32]; count];
    kernels::hash_equal_len_batch::<H>(isa, Domain::MerkleLeaf, scratch, leaf_len_bytes, &mut leaves);
    assert_eq!(leaves.len(), count);
    leaves
}

impl<F: Field> Oracle<F> {
    pub fn commit<H: Hasher>(cpu: &Cpu, rows: Vec<Vec<F>>) -> Self {
        Self::commit_with_gpu::<H>(cpu, None, rows)
    }

    pub(crate) fn commit_with_gpu<H: Hasher>(cpu: &Cpu, gpu: Option<&Gpu>, rows: Vec<Vec<F>>) -> Self {
        assert!(!rows.is_empty());
        let len = rows[0].len();
        assert!(rows.iter().all(|row| row.len() == len));
        let tree = MerkleTree::from_rows_with_gpu::<H, F>(cpu, gpu, &rows);
        Self { tree, rows: Rows::Host(rows) }
    }

    pub(crate) fn from_parts(rows: Vec<Vec<F>>, tree: MerkleTree) -> Self {
        assert!(!rows.is_empty());
        let len = rows[0].len();
        assert!(rows.iter().all(|row| row.len() == len) && len > 0);
        Self { tree, rows: Rows::Host(rows) }
    }

    pub(crate) fn commit_device<H: Hasher>(cpu: &Cpu, held: DeviceRows) -> Result<Self> {
        held.holds::<F>()?;
        let (width, len) = held.shape();
        let skip_levels = merkle::skip_levels_of(len, 8 + width * F::BYTES);
        let roots = held.block_roots::<H>(skip_levels)?;
        let tree = MerkleTree::from_block_roots::<H>(cpu, roots, len, skip_levels);
        held.committed();
        assert!(tree.skip_levels() == skip_levels && held.shape() == (width, len));
        Ok(Self { tree, rows: Rows::Device(held) })
    }

    pub fn is_on_device(&self) -> bool {
        matches!(self.rows, Rows::Device(_))
    }

    pub(crate) fn device(&self) -> Option<&Gpu> {
        match &self.rows {
            Rows::Host(_) => None,
            Rows::Device(held) => Some(held.gpu()),
        }
    }

    pub(crate) fn kept(&self) -> Option<&DeviceRows> {
        let held = match &self.rows {
            Rows::Device(held) if held.kept_main().is_some() => Some(held),
            _ => None,
        };
        assert!(held.is_none() || self.is_on_device());
        held
    }

    pub(crate) fn distrust(&self) {
        if let Rows::Device(held) = &self.rows {
            held.distrust();
        }
    }

    pub fn shape(&self) -> (usize, usize) {
        match &self.rows {
            Rows::Host(rows) => (rows.len(), rows[0].len()),
            Rows::Device(held) => held.shape(),
        }
    }

    pub fn root(&self) -> Digest {
        self.tree.root()
    }

    pub fn open<H: Hasher>(
        &self,
        cpu: &Cpu,
        transcript: &mut ProverTranscript<H>,
        positions: &[usize],
        width: usize,
    ) -> Opening<F> {
        let Rows::Host(rows) = &self.rows else {
            panic!("device rows open through try_open, next to the message that rebuilds them");
        };
        assert!(width <= rows.len() && positions.iter().all(|&position| position < rows[0].len()));
        let opening = self.open_host(rows, cpu, transcript, positions, width);
        assert!(opening.positions.len() <= positions.len());
        opening
    }

    pub(crate) fn try_open<H: Hasher>(
        &self,
        cpu: &Cpu,
        transcript: &mut ProverTranscript<H>,
        positions: &[usize],
        width: usize,
    ) -> Result<Opening<F>> {
        let (rows, len) = self.shape();
        assert!(width <= rows && positions.iter().all(|&position| position < len));
        let opening = match &self.rows {
            Rows::Host(rows) => self.open_host(rows, cpu, transcript, positions, width),
            Rows::Device(held) => self.open_device(held, cpu, transcript, positions, width)?,
        };
        assert!(opening.positions.len() == opening.columns.len());
        Ok(opening)
    }

    fn open_host<H: Hasher>(
        &self,
        rows: &[Vec<F>],
        cpu: &Cpu,
        transcript: &mut ProverTranscript<H>,
        positions: &[usize],
        width: usize,
    ) -> Opening<F> {
        let positions = distinct(positions);
        assert!(width <= rows.len() && positions.last().is_none_or(|&last| last < rows[0].len()));
        let columns: Vec<Vec<F>> = positions
            .iter()
            .map(|&position| rows[..width].iter().map(|row| row[position]).collect())
            .collect();
        for column in &columns {
            transcript.send_fields(column);
        }
        for digest in self.tree.open_with_rows::<H, F>(cpu, rows, &positions) {
            transcript.send_digest(&digest);
        }
        assert!(columns.len() == positions.len() && columns.iter().all(|column| column.len() == width));
        Opening { positions, columns }
    }

    fn open_device<H: Hasher>(
        &self,
        held: &DeviceRows,
        cpu: &Cpu,
        transcript: &mut ProverTranscript<H>,
        positions: &[usize],
        width: usize,
    ) -> Result<Opening<F>> {
        let positions = distinct(positions);
        let (rows, len) = held.shape();
        let skip_levels = self.tree.skip_levels();
        assert!(width <= rows && positions.last().is_none_or(|&last| last < len));
        let mut blocks: Vec<usize> = positions.iter().map(|&position| position >> skip_levels).collect();
        blocks.dedup();
        let gathered = held.read_blocks::<F>(&blocks, skip_levels)?;
        assert_eq!(gathered.len(), blocks.len());
        let isa = cpu.isa();
        let leaves_of = |slot: usize, scratch: &mut Vec<u8>| {
            gathered_leaves::<H, F>(isa, blocks[slot] << skip_levels, rows, &gathered[slot], scratch)
        };
        let work = blocks.len().saturating_mul(1usize << skip_levels).saturating_mul(rows);
        let block_leaves: Vec<Vec<Digest>> = if work >= PARALLEL_THRESHOLD {
            parallel::map_range(blocks.len(), 1, |slot| leaves_of(slot, &mut Vec::new()))
        } else {
            let mut scratch = Vec::new();
            (0..blocks.len()).map(|slot| leaves_of(slot, &mut scratch)).collect()
        };
        let Some(digests) = self.tree.open_with_leaves::<H>(cpu, &positions, &block_leaves) else {
            held.distrust();
            return Err(Error::Device(DEVICE_LIES.into()));
        };
        let columns: Vec<Vec<F>> = positions
            .iter()
            .map(|&position| {
                let block = position >> skip_levels;
                let slot = blocks.binary_search(&block).expect("the block of an opened position was read");
                let at = (position - (block << skip_levels)) * rows;
                gathered[slot][at..at + width].to_vec()
            })
            .collect();
        for column in &columns {
            transcript.send_fields(column);
        }
        for digest in digests {
            transcript.send_digest(&digest);
        }
        Ok(Opening { positions, columns })
    }
}

pub struct Opening<F> {
    positions: Vec<usize>,
    columns: Vec<Vec<F>>,
}

pub fn leaf_scratch_batch(lanes: usize, leaves: usize, leaf_len_bytes: u64, pointer_bits: u32) -> usize {
    assert!((1..=LEAF_BATCH_MAX).contains(&lanes) && leaves >= 1);
    assert!(leaf_len_bytes >= 8 && (POINTER_BITS_MIN..=u64::BITS).contains(&pointer_bits));
    let scratch_bytes_max = (1u64 << (pointer_bits - 1)) - 1;
    let wanted = lanes.min(leaves) as u64;
    let batch = wanted.min(scratch_bytes_max / leaf_len_bytes) as usize;
    assert!(batch <= lanes && batch <= leaves);
    assert!(batch as u128 * u128::from(leaf_len_bytes) <= u128::from(scratch_bytes_max));
    batch
}

fn leaf_len_bytes<F: Field>(width: usize, rest_len: usize) -> Option<u64> {
    let elements = (width as u64).checked_add(rest_len as u64)?;
    elements.checked_mul(F::BYTES as u64)?.checked_add(8)
}

fn stream_leaf_slice<H: Hasher, F: Field>(
    positions: &[usize],
    columns: &[Vec<F>],
    rests: &[Vec<F>],
) -> Vec<(usize, Digest)> {
    assert!(positions.len() == columns.len() && positions.len() == rests.len());
    let leaves: Vec<(usize, Digest)> = positions
        .iter()
        .zip(columns)
        .zip(rests)
        .map(|((&pos, col), rest)| {
            (pos, merkle::leaf_digest::<H, F>(pos, col.iter().copied().chain(rest.iter().copied())))
        })
        .collect();
    assert!(leaves.len() == positions.len());
    leaves
}

pub fn hash_leaf_slice<H: Hasher, F: Field>(
    isa: Isa,
    positions: &[usize],
    columns: &[Vec<F>],
    rests: &[Vec<F>],
    width: usize,
    pointer_bits: u32,
) -> Vec<(usize, Digest)> {
    assert!(positions.len() == columns.len() && positions.len() == rests.len());
    assert!((POINTER_BITS_MIN..=usize::BITS).contains(&pointer_bits));
    let Some(first_rest) = rests.first() else {
        return Vec::new();
    };
    let rest_len = first_rest.len();
    let uniform = rests.iter().all(|rest| rest.len() == rest_len);
    let lanes = isa.hash_lanes();
    assert!(lanes.is_power_of_two() && lanes <= LEAF_BATCH_MAX);
    let batched = leaf_len_bytes::<F>(width, rest_len).filter(|_| uniform).and_then(|len_bytes| {
        let batch = leaf_scratch_batch(lanes, positions.len(), len_bytes, pointer_bits);
        (batch > 0).then_some((batch, len_bytes as usize))
    });
    let Some((leaf_batch, leaf_len_bytes)) = batched else {
        return stream_leaf_slice::<H, F>(positions, columns, rests);
    };
    let scratch_len_bytes = leaf_batch.checked_mul(leaf_len_bytes).expect("the batch was chosen to fit");
    let mut scratch = vec![0u8; scratch_len_bytes];
    let mut digests = [[0u8; 32]; LEAF_BATCH_MAX];
    let mut leaves = Vec::with_capacity(positions.len());
    let mut done = 0;
    while done < positions.len() {
        let batch = (positions.len() - done).min(leaf_batch);
        for lane in 0..batch {
            let index = done + lane;
            let base = lane * leaf_len_bytes;
            scratch[base..base + 8].copy_from_slice(&(positions[index] as u64).to_le_bytes());
            let mut offset = base + 8;
            for &element in &columns[index] {
                element.write_bytes(&mut scratch[offset..offset + F::BYTES]);
                offset += F::BYTES;
            }
            for &element in &rests[index] {
                element.write_bytes(&mut scratch[offset..offset + F::BYTES]);
                offset += F::BYTES;
            }
            assert!(offset == base + leaf_len_bytes);
        }
        let used_bytes = batch * leaf_len_bytes;
        kernels::hash_equal_len_batch::<H>(
            isa,
            Domain::MerkleLeaf,
            &scratch[..used_bytes],
            leaf_len_bytes,
            &mut digests[..batch],
        );
        for lane in 0..batch {
            leaves.push((positions[done + lane], digests[lane]));
        }
        done += batch;
    }
    assert!(leaves.len() == positions.len());
    leaves
}

impl<F: Field> Opening<F> {
    pub fn read<H: Hasher>(
        cpu: &Cpu,
        transcript: &mut VerifierTranscript<H>,
        root: &Digest,
        len: usize,
        positions: &[usize],
        width: usize,
        complete: impl Fn(usize, &[F]) -> Vec<F> + Sync,
    ) -> Result<Self> {
        let isa = cpu.isa();
        let positions = distinct(positions);
        let columns = positions.iter().map(|_| transcript.read_fields(width)).collect::<Result<Vec<_>>>()?;
        assert!(columns.len() == positions.len() && columns.iter().all(|column| column.len() == width));
        let rests: Vec<Vec<F>> =
            positions.iter().zip(&columns).map(|(&position, column)| complete(position, column)).collect();
        let leaves = hash_leaf_slice::<H, F>(isa, &positions, &columns, &rests, width, usize::BITS);
        assert!(leaves.len() == positions.len() && rests.len() == positions.len());
        let computed = merkle::root_from_opening::<H>(cpu, len, &leaves, || transcript.read_digest())?;
        if computed != *root {
            return Err(Error::InvalidProof("an opening does not match its commitment"));
        }
        Ok(Self { positions, columns })
    }

    pub fn entries(&self) -> (&[usize], &[Vec<F>]) {
        assert_eq!(self.positions.len(), self.columns.len());
        assert!(self.positions.windows(2).all(|pair| pair[0] < pair[1]));
        (&self.positions, &self.columns)
    }

    pub fn columns<'a>(&'a self, positions: &'a [usize]) -> impl Iterator<Item = &'a [F]> {
        positions.iter().map(|position| {
            let index = self.positions.binary_search(position).expect("the position was opened");
            &self.columns[index][..]
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn verify_folded<H: Hasher>(
        cpu: &Cpu,
        transcript: &mut VerifierTranscript<H>,
        root: &Digest,
        len: usize,
        unique: &[usize],
        width: usize,
        weights: &[F],
        mask_extra: Option<(&[F], F)>,
    ) -> Result<Vec<F>> {
        assert_eq!(weights.len(), width);
        assert!(unique.windows(2).all(|pair| pair[0] < pair[1]));
        if let Some((evals, _)) = mask_extra {
            assert_eq!(evals.len(), unique.len());
        }
        let col_bytes = width.checked_mul(F::BYTES).ok_or(Error::InvalidProof("the proof is too short"))?;
        let rest_len = usize::from(mask_extra.is_some());
        let isa = cpu.isa();
        let lanes = isa.hash_lanes();
        let batched = (!unique.is_empty()).then(|| leaf_len_bytes::<F>(width, rest_len)).flatten().and_then(
            |len_bytes| {
                let batch = leaf_scratch_batch(lanes, unique.len(), len_bytes, usize::BITS);
                (batch > 0).then_some((batch, len_bytes as usize))
            },
        );
        let (leaves, folded) = match batched {
            Some((leaf_batch, leaf_bytes)) => hash_folded_leaves_batched::<H, F>(
                isa, transcript, unique, width, col_bytes, weights, mask_extra, leaf_batch, leaf_bytes,
            )?,
            None => hash_folded_leaves_stream::<H, F>(
                isa, transcript, unique, width, col_bytes, weights, mask_extra,
            )?,
        };
        assert!(leaves.len() == unique.len() && folded.len() == unique.len());
        let computed = merkle::root_from_opening::<H>(cpu, len, &leaves, || transcript.read_digest())?;
        if computed != *root {
            return Err(Error::InvalidProof("an opening does not match its commitment"));
        }
        Ok(folded)
    }
}

fn read_and_fold_column<'a, H: Hasher, F: Field>(
    isa: Isa,
    transcript: &'a mut VerifierTranscript<H>,
    col_bytes: usize,
    col_buf: &mut [F],
    weights: &[F],
) -> Result<(&'a [u8], F)> {
    assert_eq!(col_bytes, col_buf.len() * F::BYTES);
    assert_eq!(weights.len(), col_buf.len());
    let raw = transcript.read_bytes(col_bytes)?;
    for (dst, chunk) in col_buf.iter_mut().zip(raw.chunks_exact(F::BYTES)) {
        *dst =
            F::from_bytes(chunk).ok_or(Error::InvalidProof("a field element is not encoded canonically"))?;
    }
    Ok((raw, kernels::inner_product(isa, col_buf, weights)))
}

type FoldedLeaves<F> = (Vec<(usize, Digest)>, Vec<F>);

#[allow(clippy::too_many_arguments)]
fn hash_folded_leaves_batched<H: Hasher, F: Field>(
    isa: Isa,
    transcript: &mut VerifierTranscript<H>,
    unique: &[usize],
    width: usize,
    col_bytes: usize,
    weights: &[F],
    mask_extra: Option<(&[F], F)>,
    leaf_batch: usize,
    leaf_bytes: usize,
) -> Result<FoldedLeaves<F>> {
    assert!(!unique.is_empty() && (1..=LEAF_BATCH_MAX).contains(&leaf_batch));
    assert!(leaf_bytes >= 8 + col_bytes);
    let raw_canonical =
        TypeId::of::<F>() == TypeId::of::<Gf2_128>() || TypeId::of::<F>() == TypeId::of::<Gf2_256>();
    let mut col_buf = vec![F::ZERO; width];
    let mut scratch = vec![0u8; leaf_batch * leaf_bytes];
    let mut digests = [[0u8; 32]; LEAF_BATCH_MAX];
    let (mut leaves, mut folded) = (Vec::with_capacity(unique.len()), Vec::with_capacity(unique.len()));
    for step in 0..unique.len().div_ceil(leaf_batch) {
        let done = step * leaf_batch;
        let batch = (unique.len() - done).min(leaf_batch);
        for lane in 0..batch {
            let index = done + lane;
            let (raw, dot) = read_and_fold_column(isa, transcript, col_bytes, &mut col_buf, weights)?;
            folded.push(dot);
            let base = lane * leaf_bytes;
            scratch[base..base + 8].copy_from_slice(&(unique[index] as u64).to_le_bytes());
            if raw_canonical {
                scratch[base + 8..base + 8 + col_bytes].copy_from_slice(raw);
            } else {
                for (i, &element) in col_buf.iter().enumerate() {
                    element.write_bytes(&mut scratch[base + 8 + i * F::BYTES..base + 8 + (i + 1) * F::BYTES]);
                }
            }
            if let Some((evals, combination)) = mask_extra {
                (evals[index] - dot * combination)
                    .write_bytes(&mut scratch[base + 8 + col_bytes..base + leaf_bytes]);
            }
        }
        kernels::hash_equal_len_batch::<H>(
            isa,
            Domain::MerkleLeaf,
            &scratch[..batch * leaf_bytes],
            leaf_bytes,
            &mut digests[..batch],
        );
        for (lane, &digest) in digests[..batch].iter().enumerate() {
            leaves.push((unique[done + lane], digest));
        }
    }
    Ok((leaves, folded))
}

fn hash_folded_leaves_stream<H: Hasher, F: Field>(
    isa: Isa,
    transcript: &mut VerifierTranscript<H>,
    unique: &[usize],
    width: usize,
    col_bytes: usize,
    weights: &[F],
    mask_extra: Option<(&[F], F)>,
) -> Result<FoldedLeaves<F>> {
    assert_eq!(weights.len(), width);
    let mut col_buf = vec![F::ZERO; width];
    let (mut leaves, mut folded) = (Vec::with_capacity(unique.len()), Vec::with_capacity(unique.len()));
    for (index, &pos) in unique.iter().enumerate() {
        let (_, dot) = read_and_fold_column(isa, transcript, col_bytes, &mut col_buf, weights)?;
        folded.push(dot);
        let extra = mask_extra.map(|(evals, combination)| evals[index] - dot * combination);
        leaves.push((pos, merkle::leaf_digest::<H, F>(pos, col_buf.iter().copied().chain(extra))));
    }
    assert_eq!(leaves.len(), unique.len());
    Ok((leaves, folded))
}

pub(crate) fn distinct_positions(positions: &[usize]) -> Vec<usize> {
    distinct(positions)
}

fn distinct(positions: &[usize]) -> Vec<usize> {
    let mut positions = positions.to_vec();
    positions.sort_unstable();
    positions.dedup();
    positions
}
