use crate::arch::{Isa, kernels};
use crate::backend::Cpu;
use crate::error::{Error, Result};
use crate::field::Field;
use crate::gpu::Gpu;
use crate::hash::{Digest, Domain, Hasher};
use crate::merkle::{self, MerkleTree};
use crate::parallel;
use crate::transcript::{ProverTranscript, VerifierTranscript};

const PARALLEL_THRESHOLD: usize = 1 << 12;
const LEAF_BATCH_MAX: usize = Isa::HASH_LANES_MAX;
const PARALLEL_LEAF_MIN: usize = 8;
const POINTER_BITS_MIN: u32 = 16;

pub struct Oracle<F> {
    rows: Vec<Vec<F>>,
    tree: MerkleTree,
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
        Self { tree, rows }
    }

    pub fn shape(&self) -> (usize, usize) {
        (self.rows.len(), self.rows[0].len())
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
        let positions = distinct(positions);
        let columns: Vec<Vec<F>> = positions
            .iter()
            .map(|&position| self.rows[..width].iter().map(|row| row[position]).collect())
            .collect();
        for column in &columns {
            transcript.send_fields(column);
        }
        for digest in self.tree.open_with_rows::<H, F>(cpu, &self.rows, &positions) {
            transcript.send_digest(&digest);
        }
        Opening { positions, columns }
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
        let rests: Vec<Vec<F>> = if positions.len() * width < PARALLEL_THRESHOLD {
            positions.iter().zip(&columns).map(|(&position, column)| complete(position, column)).collect()
        } else {
            parallel::map_range(positions.len(), 1, |index| complete(positions[index], &columns[index]))
        };
        let leaves: Vec<(usize, Digest)> = if positions.len() * width < PARALLEL_THRESHOLD {
            hash_leaf_slice::<H, F>(isa, &positions, &columns, &rests, width, usize::BITS)
        } else {
            let pieces = parallel::map_pieces(positions.len(), PARALLEL_LEAF_MIN, |range| {
                hash_leaf_slice::<H, F>(
                    isa,
                    &positions[range.clone()],
                    &columns[range.clone()],
                    &rests[range],
                    width,
                    usize::BITS,
                )
            });
            let mut flat = Vec::with_capacity(positions.len());
            for piece in pieces {
                flat.extend(piece);
            }
            flat
        };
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
}

fn distinct(positions: &[usize]) -> Vec<usize> {
    let mut positions = positions.to_vec();
    positions.sort_unstable();
    positions.dedup();
    positions
}
