use crate::arch::{CacheProfile, Isa, kernels};
use crate::backend::Cpu;
use crate::error::{Error, Result};
use crate::field::Field;
use crate::gpu::{Gpu, MERKLE_ROWS_MAX, MERKLE_SKIP_MAX};
use crate::hash::{Digest, Domain, Hasher};
use crate::parallel;
use std::ptr;

const PARALLEL_THRESHOLD: usize = 1 << 10;
pub(crate) const SUBTREE_HEIGHT: usize = 9;
pub(crate) const SUBTREE_LEAVES: usize = 1 << SUBTREE_HEIGHT;
const SUBTREE_PIECE_MIN: usize = 4;
const PRUNE_LEAVES_SMALL: usize = 1 << 15;
const PRUNE_LEAVES_LARGE: usize = 1 << 18;
const PRUNE_SKIP_NARROW: usize = 5;
const PRUNE_SKIP_WIDE: usize = 3;
const PRUNE_LEAF_NARROW_MAX: usize = 1024;
const OPEN_PARALLEL_WORK_MIN: usize = 8192;

fn subtree_piece_min(num_subtrees: usize, leaf_len_bytes: usize) -> usize {
    assert!(num_subtrees > 0 && leaf_len_bytes >= 8);
    let threads = parallel::threads();
    let piece_min = if leaf_len_bytes > PRUNE_LEAF_NARROW_MAX || num_subtrees < 16 * threads {
        1
    } else {
        SUBTREE_PIECE_MIN
    };
    assert!(piece_min == 1 || piece_min == SUBTREE_PIECE_MIN);
    piece_min
}

#[derive(Clone, Copy)]
struct RawMut(*mut Digest);

unsafe impl Send for RawMut {}
unsafe impl Sync for RawMut {}

pub fn leaf_digest<H: Hasher, F: Field>(position: usize, column: impl IntoIterator<Item = F>) -> Digest {
    let mut hasher = H::new(Domain::MerkleLeaf);
    hasher.update(&(position as u64).to_le_bytes());
    let mut buffer = [0u8; 1024];
    let capacity = buffer.len() / F::BYTES * F::BYTES;
    let mut filled = 0;
    for element in column {
        element.write_bytes(&mut buffer[filled..filled + F::BYTES]);
        filled += F::BYTES;
        if filled == capacity {
            hasher.update(&buffer[..capacity]);
            filled = 0;
        }
    }
    hasher.update(&buffer[..filled]);
    hasher.finalize()
}

#[inline(always)]
pub fn leaf_tile_row(rows_count: usize, visit: usize) -> usize {
    assert!(visit < rows_count);
    let row = if visit.is_multiple_of(2) { visit / 2 } else { rows_count - 1 - visit / 2 };
    assert!(row < rows_count);
    row
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn hash_rows_scratch_with<F: Field, S: AsRef<[F]>>(
    rows: &[S],
    slice_start: usize,
    leaf_start: usize,
    count: usize,
    profile: CacheProfile,
    lanes: usize,
    scratch: &mut Vec<u8>,
    out: &mut [Digest],
    mut hash_batch: impl FnMut(&[u8], usize, &mut [Digest]),
) {
    assert!(!rows.is_empty());
    assert!(out.len() == count);
    let leaf_len_bytes = 8 + rows.len() * F::BYTES;
    let tile_cap = profile.merkle_leaf_tile_len_for(leaf_len_bytes, lanes);
    let need_bytes = tile_cap * leaf_len_bytes;
    if scratch.len() < need_bytes {
        scratch.resize(need_bytes, 0);
    }
    let mut done = 0;
    while done < count {
        let batch = (count - done).min(tile_cap);
        let base = slice_start + done;
        let leaf_base = leaf_start + done;
        for lane in 0..batch {
            let off = lane * leaf_len_bytes;
            scratch[off..off + 8].copy_from_slice(&((leaf_base + lane) as u64).to_le_bytes());
        }
        for visit in 0..rows.len() {
            let row_index = leaf_tile_row(rows.len(), visit);
            let row = rows[row_index].as_ref();
            let col_off = 8 + row_index * F::BYTES;
            let slice = &row[base..base + batch];
            for (lane, &element) in slice.iter().enumerate() {
                let off = lane * leaf_len_bytes + col_off;
                element.write_bytes(&mut scratch[off..off + F::BYTES]);
            }
        }
        let used_bytes = batch * leaf_len_bytes;
        hash_batch(&scratch[..used_bytes], leaf_len_bytes, &mut out[done..done + batch]);
        done += batch;
    }
    assert!(done == count);
}

fn level_lengths(len: usize, levels_count: usize) -> Vec<usize> {
    assert!(len > 0);
    assert!(levels_count >= 1);
    let mut lens = Vec::with_capacity(levels_count);
    let mut width = len;
    for _ in 0..levels_count {
        lens.push(width);
        width = width.div_ceil(2);
    }
    assert!(lens.len() == levels_count);
    lens
}

fn choose_skip_levels(len: usize, leaf_len_bytes: usize) -> usize {
    assert!(len > 0 && leaf_len_bytes >= 8);
    let skip = if len < PRUNE_LEAVES_SMALL {
        0
    } else if len >= PRUNE_LEAVES_LARGE && leaf_len_bytes <= PRUNE_LEAF_NARROW_MAX {
        PRUNE_SKIP_NARROW
    } else {
        PRUNE_SKIP_WIDE
    };
    assert!(skip <= SUBTREE_HEIGHT);
    skip
}

fn write_disjoint(dst: RawMut, start: usize, limit: usize, src: &[Digest]) {
    assert!(start + src.len() <= limit);
    assert!(!src.is_empty());
    unsafe {
        ptr::copy_nonoverlapping(src.as_ptr(), dst.0.add(start), src.len());
    }
}

#[allow(clippy::too_many_arguments)]
fn build_subtree_from_depth<H: Hasher>(
    isa: Isa,
    subtree: usize,
    mut cur_len: usize,
    first_depth: usize,
    buf_a: &mut [Digest; SUBTREE_LEAVES],
    buf_b: &mut [Digest; SUBTREE_LEAVES / 2],
    ptrs: &[(RawMut, usize)],
    write_first_depth: usize,
) {
    assert!(cur_len > 0 && cur_len <= SUBTREE_LEAVES);
    assert!(first_depth <= SUBTREE_HEIGHT && ptrs.len() == SUBTREE_HEIGHT + 1);
    for depth in first_depth..SUBTREE_HEIGHT {
        let next_len = cur_len.div_ceil(2);
        let shift = SUBTREE_HEIGHT - depth - 1;
        let start = subtree << shift;
        let (dst, limit) = ptrs[depth + 1];
        if depth % 2 == 0 {
            kernels::hash_nodes::<H>(isa, &buf_a[..cur_len], &mut buf_b[..next_len]);
            if depth + 1 >= write_first_depth {
                write_disjoint(dst, start, limit, &buf_b[..next_len]);
            }
        } else {
            kernels::hash_nodes::<H>(isa, &buf_b[..cur_len], &mut buf_a[..next_len]);
            if depth + 1 >= write_first_depth {
                write_disjoint(dst, start, limit, &buf_a[..next_len]);
            }
        }
        cur_len = next_len;
    }
    assert!(cur_len == 1);
}

fn hash_level<H: Hasher>(isa: Isa, below: &[Digest]) -> Vec<Digest> {
    assert!(below.len() > 1);
    let out_len = below.len().div_ceil(2);
    let mut level = vec![[0u8; 32]; out_len];
    if below.len() < PARALLEL_THRESHOLD {
        kernels::hash_nodes::<H>(isa, below, &mut level);
        return level;
    }
    parallel::for_each_piece_mut(&mut level, 1 << 8, |start, out_slice| {
        let child_start = start * 2;
        let child_end = ((start + out_slice.len()) * 2).min(below.len());
        kernels::hash_nodes::<H>(isa, &below[child_start..child_end], out_slice);
    });
    assert!(level.len() == out_len);
    level
}

fn append_subtree_pass<H: Hasher>(isa: Isa, levels: &mut Vec<Vec<Digest>>) {
    let base_idx = levels.len() - 1;
    let len = levels[base_idx].len();
    assert!(len >= SUBTREE_LEAVES * 2);
    let lens = level_lengths(len, SUBTREE_HEIGHT + 1);
    for &level_len in &lens[1..] {
        levels.push(Vec::with_capacity(level_len));
    }
    let mut ptrs: Vec<(RawMut, usize)> = Vec::with_capacity(SUBTREE_HEIGHT + 1);
    ptrs.push((RawMut(ptr::null_mut()), 0));
    for (level, &n) in levels[base_idx + 1..].iter_mut().zip(&lens[1..]) {
        ptrs.push((RawMut(level.as_mut_ptr()), n));
    }
    let below_ref: &[Digest] = &levels[base_idx];
    let num_subtrees = len.div_ceil(SUBTREE_LEAVES);
    let piece_min = subtree_piece_min(num_subtrees, 64);
    parallel::map_pieces(num_subtrees, piece_min, |range| {
        let mut buf_a = [[0u8; 32]; SUBTREE_LEAVES];
        let mut buf_b = [[0u8; 32]; SUBTREE_LEAVES / 2];
        for subtree in range {
            let start = subtree << SUBTREE_HEIGHT;
            let end = ((subtree + 1) << SUBTREE_HEIGHT).min(len);
            let cur_len = end - start;
            let next_len = cur_len.div_ceil(2);
            kernels::hash_nodes::<H>(isa, &below_ref[start..end], &mut buf_b[..next_len]);
            let dst_start = subtree << (SUBTREE_HEIGHT - 1);
            write_disjoint(ptrs[1].0, dst_start, ptrs[1].1, &buf_b[..next_len]);
            build_subtree_from_depth::<H>(isa, subtree, next_len, 1, &mut buf_a, &mut buf_b, &ptrs, 1);
        }
    });
    for (level, &n) in levels[base_idx + 1..].iter_mut().zip(&lens[1..]) {
        unsafe { level.set_len(n) };
    }
    assert!(levels.last().expect("new top level").len() == lens[SUBTREE_HEIGHT]);
}

fn finish_levels<H: Hasher>(isa: Isa, levels: &mut Vec<Vec<Digest>>) {
    assert!(!levels.is_empty());
    for _ in 0..8 {
        if levels.last().expect("at least one level").len() < SUBTREE_LEAVES * 2 {
            break;
        }
        append_subtree_pass::<H>(isa, levels);
    }
    for _ in 0..64 {
        let below_len = levels.last().expect("at least one level").len();
        if below_len <= 1 {
            break;
        }
        let level = hash_level::<H>(isa, levels.last().expect("at least one level"));
        levels.push(level);
    }
    assert!(levels.last().expect("root level exists").len() == 1);
}

struct LocalSubtree {
    nodes: Vec<Digest>,
    offsets: [usize; SUBTREE_HEIGHT],
}

fn local_offsets(leaves: usize, skip_levels: usize) -> ([usize; SUBTREE_HEIGHT], usize) {
    assert!((1..=SUBTREE_HEIGHT).contains(&skip_levels));
    assert!(leaves >= 1 && leaves <= 1 << skip_levels);
    let mut offsets = [0usize; SUBTREE_HEIGHT];
    let mut total = leaves;
    let mut w = leaves;
    for offset in offsets.iter_mut().take(skip_levels).skip(1) {
        *offset = total;
        w = w.div_ceil(2);
        total += w;
    }
    (offsets, total)
}

fn fill_local_levels<H: Hasher>(
    isa: Isa,
    nodes: &mut [Digest],
    offsets: &[usize; SUBTREE_HEIGHT],
    leaves: usize,
    skip_levels: usize,
) -> usize {
    assert!((1..=SUBTREE_HEIGHT).contains(&skip_levels));
    let mut cur_len = leaves;
    for depth in 1..skip_levels {
        let prev_off = offsets[depth - 1];
        let next_off = offsets[depth];
        let next_len = cur_len.div_ceil(2);
        let (head, tail) = nodes.split_at_mut(next_off);
        kernels::hash_nodes::<H>(isa, &head[prev_off..prev_off + cur_len], &mut tail[..next_len]);
        cur_len = next_len;
    }
    assert!(cur_len >= 1 && cur_len == leaves.div_ceil(1 << (skip_levels - 1)));
    cur_len
}

fn build_local_tree<H: Hasher, F: Field>(
    cpu: &Cpu,
    rows: &[Vec<F>],
    block: usize,
    skip_levels: usize,
    num_leaves: usize,
    scratch: &mut Vec<u8>,
) -> LocalSubtree {
    assert!((1..=SUBTREE_HEIGHT).contains(&skip_levels));
    let start = block << skip_levels;
    let end = ((block + 1) << skip_levels).min(num_leaves);
    assert!(start < end);
    let cur_len = end - start;
    let (offsets, total) = local_offsets(cur_len, skip_levels);
    let mut nodes = vec![[0u8; 32]; total];
    kernels::hash_rows::<H, F>(cpu.isa(), cpu.profile(), rows, start, scratch, &mut nodes[..cur_len]);
    fill_local_levels::<H>(cpu.isa(), &mut nodes, &offsets, cur_len, skip_levels);
    assert!(nodes.len() == total);
    LocalSubtree { nodes, offsets }
}

fn local_tree_of_leaves<H: Hasher>(
    isa: Isa,
    leaves: &[Digest],
    skip_levels: usize,
) -> (LocalSubtree, Digest) {
    assert!((1..=SUBTREE_HEIGHT).contains(&skip_levels));
    let (offsets, total) = local_offsets(leaves.len(), skip_levels);
    let mut nodes = vec![[0u8; 32]; total];
    nodes[..leaves.len()].copy_from_slice(leaves);
    let top_len = fill_local_levels::<H>(isa, &mut nodes, &offsets, leaves.len(), skip_levels);
    let top = offsets[skip_levels - 1];
    let mut root = [[0u8; 32]; 1];
    kernels::hash_nodes::<H>(isa, &nodes[top..top + top_len], &mut root);
    assert!(top_len <= 2 && top + top_len == total);
    (LocalSubtree { nodes, offsets }, root[0])
}

pub struct MerkleTree {
    levels: Vec<Vec<Digest>>,
    num_leaves: usize,
    skip_levels: usize,
}

fn partial_block_root<H: Hasher, F: Field>(
    cpu: &Cpu,
    rows: &[Vec<F>],
    start: usize,
    count: usize,
    skip_levels: usize,
) -> Digest {
    assert!(count >= 1 && skip_levels <= MERKLE_SKIP_MAX && count < (1usize << skip_levels));
    let mut scratch = Vec::new();
    let mut cur = vec![[0u8; 32]; count];
    kernels::hash_rows::<H, F>(cpu.isa(), cpu.profile(), rows, start, &mut scratch, &mut cur);
    for _ in 0..skip_levels {
        let next_len = cur.len().div_ceil(2);
        let mut next = vec![[0u8; 32]; next_len];
        kernels::hash_nodes::<H>(cpu.isa(), &cur, &mut next);
        cur = next;
    }
    assert_eq!(cur.len(), 1);
    cur[0]
}

fn try_from_rows_gpu<H: Hasher, F: Field>(
    cpu: &Cpu,
    gpu: &Gpu,
    rows: &[Vec<F>],
    len: usize,
    leaf_len_bytes: usize,
    skip_levels: usize,
) -> Option<MerkleTree> {
    if !Gpu::has_merkle_kernel::<H, F>()
        || !gpu.supports_merkle()
        || rows.len() > MERKLE_ROWS_MAX
        || skip_levels > MERKLE_SKIP_MAX
        || gpu
            .merkle_bytes_min::<H>(cpu.isa(), parallel::threads())
            .is_none_or(|min| len.saturating_mul(leaf_len_bytes) < min)
    {
        return None;
    }
    let block_size = 1usize << skip_levels;
    let full_blocks = len / block_size;
    if full_blocks == 0 {
        return None;
    }
    let total_blocks = len.div_ceil(block_size);
    let mut level0 = vec![[0u8; 32]; total_blocks];
    gpu.hash_merkle_blocks::<H, F>(rows, 0, skip_levels, &mut level0[..full_blocks]).ok()?;
    if full_blocks < total_blocks {
        let tail_start = full_blocks * block_size;
        level0[full_blocks] =
            partial_block_root::<H, F>(cpu, rows, tail_start, len - tail_start, skip_levels);
    }
    let mut levels = vec![level0];
    finish_levels::<H>(cpu.isa(), &mut levels);
    assert_eq!(levels[0].len(), total_blocks);
    Some(MerkleTree { levels, num_leaves: len, skip_levels })
}

pub(crate) fn will_use_gpu<H: Hasher, F: Field>(cpu: &Cpu, gpu: &Gpu, rows_count: usize, len: usize) -> bool {
    if len < SUBTREE_LEAVES * 2 || !Gpu::has_merkle_kernel::<H, F>() || !gpu.supports_merkle() {
        return false;
    }
    let leaf_len_bytes = 8 + rows_count * F::BYTES;
    let skip_levels = choose_skip_levels(len, leaf_len_bytes);
    rows_count <= MERKLE_ROWS_MAX
        && skip_levels <= MERKLE_SKIP_MAX
        && len >= (1usize << skip_levels)
        && gpu
            .merkle_bytes_min::<H>(cpu.isa(), parallel::threads())
            .is_some_and(|min| len.saturating_mul(leaf_len_bytes) >= min)
}

pub(crate) struct TreeBuilder {
    levels: Vec<Vec<Digest>>,
    ptrs: Vec<(RawMut, usize)>,
    lens: Vec<usize>,
    num_leaves: usize,
    skip_levels: usize,
}

impl TreeBuilder {
    pub(crate) fn new(num_leaves: usize, leaf_len_bytes: usize) -> Self {
        assert!(num_leaves >= SUBTREE_LEAVES * 2 && leaf_len_bytes >= 8);
        let skip_levels = choose_skip_levels(num_leaves, leaf_len_bytes);
        let lens = level_lengths(num_leaves, SUBTREE_HEIGHT + 1);
        let mut levels: Vec<Vec<Digest>> =
            lens[skip_levels..].iter().map(|&n| Vec::with_capacity(n)).collect();
        let mut ptrs: Vec<(RawMut, usize)> = vec![(RawMut(ptr::null_mut()), 0); skip_levels];
        for (level, &n) in levels.iter_mut().zip(&lens[skip_levels..]) {
            ptrs.push((RawMut(level.as_mut_ptr()), n));
        }
        assert!(ptrs.len() == SUBTREE_HEIGHT + 1);
        Self { levels, ptrs, lens, num_leaves, skip_levels }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn hash_subtrees<H: Hasher, F: Field, S: AsRef<[F]>>(
        &self,
        isa: Isa,
        profile: CacheProfile,
        rows: &[S],
        slice_start: usize,
        leaf_start: usize,
        count: usize,
        scratch: &mut Vec<u8>,
    ) {
        assert!(leaf_start.is_multiple_of(SUBTREE_LEAVES) && count >= 1);
        assert!(leaf_start + count <= self.num_leaves);
        assert!(count.is_multiple_of(SUBTREE_LEAVES) || leaf_start + count == self.num_leaves);
        let mut buf_a = [[0u8; 32]; SUBTREE_LEAVES];
        let mut buf_b = [[0u8; 32]; SUBTREE_LEAVES / 2];
        let num_subtrees = count.div_ceil(SUBTREE_LEAVES);
        for local_sub in 0..num_subtrees {
            let local_off = local_sub << SUBTREE_HEIGHT;
            let cur_len = (count - local_off).min(SUBTREE_LEAVES);
            let col = leaf_start + local_off;
            let subtree = col >> SUBTREE_HEIGHT;
            kernels::hash_row_slices::<H, F, S>(
                isa,
                profile,
                rows,
                slice_start + local_off,
                col,
                scratch,
                &mut buf_a[..cur_len],
            );
            if self.skip_levels == 0 {
                write_disjoint(self.ptrs[0].0, col, self.ptrs[0].1, &buf_a[..cur_len]);
            }
            build_subtree_from_depth::<H>(
                isa,
                subtree,
                cur_len,
                0,
                &mut buf_a,
                &mut buf_b,
                &self.ptrs,
                self.skip_levels,
            );
        }
    }

    pub(crate) fn finish<H: Hasher>(mut self, isa: Isa) -> MerkleTree {
        for (level, &n) in self.levels.iter_mut().zip(&self.lens[self.skip_levels..]) {
            unsafe { level.set_len(n) };
        }
        finish_levels::<H>(isa, &mut self.levels);
        assert_eq!(self.levels.last().expect("root").len(), 1);
        MerkleTree { levels: self.levels, num_leaves: self.num_leaves, skip_levels: self.skip_levels }
    }
}

pub(crate) fn skip_levels_of(len: usize, leaf_len_bytes: usize) -> usize {
    assert!(len > 0 && leaf_len_bytes >= 8);
    let skip = if len < SUBTREE_LEAVES * 2 { 0 } else { choose_skip_levels(len, leaf_len_bytes) };
    assert!(skip <= MERKLE_SKIP_MAX);
    skip
}

impl MerkleTree {
    pub fn new<H: Hasher>(cpu: &Cpu, leaves: Vec<Digest>) -> Self {
        assert!(!leaves.is_empty());
        let num_leaves = leaves.len();
        let mut levels = vec![leaves];
        finish_levels::<H>(cpu.isa(), &mut levels);
        assert!(levels[0].len() == num_leaves);
        Self { levels, num_leaves, skip_levels: 0 }
    }

    pub(crate) fn from_block_roots<H: Hasher>(
        cpu: &Cpu,
        roots: Vec<Digest>,
        num_leaves: usize,
        skip_levels: usize,
    ) -> Self {
        assert!(num_leaves > 0 && skip_levels <= SUBTREE_HEIGHT);
        assert_eq!(roots.len(), num_leaves.div_ceil(1 << skip_levels));
        let mut levels = vec![roots];
        finish_levels::<H>(cpu.isa(), &mut levels);
        Self { levels, num_leaves, skip_levels }
    }

    pub(crate) fn skip_levels(&self) -> usize {
        assert!(self.skip_levels <= SUBTREE_HEIGHT);
        self.skip_levels
    }

    pub(crate) fn from_rows_with_gpu<H: Hasher, F: Field>(
        cpu: &Cpu,
        gpu: Option<&Gpu>,
        rows: &[Vec<F>],
    ) -> Self {
        assert!(!rows.is_empty());
        let len = rows[0].len();
        assert!(len > 0);
        assert!(rows.iter().all(|row| row.len() == len));
        let (isa, profile) = (cpu.isa(), cpu.profile());
        if len < SUBTREE_LEAVES * 2 {
            let mut leaves = vec![[0u8; 32]; len];
            let mut scratch = Vec::new();
            kernels::hash_rows::<H, F>(isa, profile, rows, 0, &mut scratch, &mut leaves);
            return Self::new::<H>(cpu, leaves);
        }
        let leaf_len_bytes = 8 + rows.len() * F::BYTES;
        let skip_levels = choose_skip_levels(len, leaf_len_bytes);
        if let Some(gpu) = gpu
            && let Some(tree) = try_from_rows_gpu::<H, F>(cpu, gpu, rows, len, leaf_len_bytes, skip_levels)
        {
            return tree;
        }
        let builder = TreeBuilder::new(len, leaf_len_bytes);
        let num_subtrees = len.div_ceil(SUBTREE_LEAVES);
        let piece_min = subtree_piece_min(num_subtrees, leaf_len_bytes);
        parallel::map_pieces(num_subtrees, piece_min, |range| {
            let mut scratch = Vec::new();
            let start = range.start << SUBTREE_HEIGHT;
            let end = (range.end << SUBTREE_HEIGHT).min(len);
            if start < end {
                builder.hash_subtrees::<H, F, Vec<F>>(
                    isa,
                    profile,
                    rows,
                    start,
                    start,
                    end - start,
                    &mut scratch,
                );
            }
        });
        builder.finish::<H>(isa)
    }

    pub fn root(&self) -> Digest {
        self.levels.last().expect("at least one level")[0]
    }

    pub fn open(&self, positions: &[usize]) -> Vec<Digest> {
        assert!(self.skip_levels == 0);
        let mut opening = Vec::new();
        let mut known = positions.to_vec();
        for level in &self.levels[..self.levels.len() - 1] {
            known = parents(&known, level.len(), |child, is_known| {
                if !is_known {
                    opening.push(level[child]);
                }
            });
        }
        opening
    }

    pub(crate) fn open_with_rows<H: Hasher, F: Field>(
        &self,
        cpu: &Cpu,
        rows: &[Vec<F>],
        positions: &[usize],
    ) -> Vec<Digest> {
        assert!(positions.windows(2).all(|pair| pair[0] < pair[1]));
        assert!(positions.last().is_none_or(|&last| last < self.num_leaves));
        if self.skip_levels == 0 || positions.is_empty() {
            return self.open(positions);
        }
        let k = self.skip_levels;
        let mut blocks: Vec<usize> = positions.iter().map(|&p| p >> k).collect();
        blocks.dedup();
        let work = blocks.len().saturating_mul(1usize << k).saturating_mul(rows.len());
        let local_trees: Vec<LocalSubtree> = if work >= OPEN_PARALLEL_WORK_MIN {
            parallel::map(&blocks, |&block| {
                let mut scratch = Vec::new();
                build_local_tree::<H, F>(cpu, rows, block, k, self.num_leaves, &mut scratch)
            })
        } else {
            let mut scratch = Vec::new();
            blocks
                .iter()
                .map(|&block| build_local_tree::<H, F>(cpu, rows, block, k, self.num_leaves, &mut scratch))
                .collect()
        };
        self.open_pruned(positions, &blocks, &local_trees)
    }

    pub(crate) fn open_with_leaves<H: Hasher>(
        &self,
        cpu: &Cpu,
        positions: &[usize],
        block_leaves: &[Vec<Digest>],
    ) -> Option<Vec<Digest>> {
        assert!(positions.windows(2).all(|pair| pair[0] < pair[1]));
        assert!(positions.last().is_none_or(|&last| last < self.num_leaves));
        let k = self.skip_levels;
        let mut blocks: Vec<usize> = positions.iter().map(|&p| p >> k).collect();
        blocks.dedup();
        assert_eq!(blocks.len(), block_leaves.len());
        if positions.is_empty() {
            return Some(Vec::new());
        }
        if k == 0 {
            let leaves = &self.levels[0];
            let agree = blocks.iter().zip(block_leaves).all(|(&block, found)| found[..] == [leaves[block]]);
            return agree.then(|| self.open(positions));
        }
        let mut local_trees = Vec::with_capacity(blocks.len());
        for (&block, leaves) in blocks.iter().zip(block_leaves) {
            let expected = ((block + 1) << k).min(self.num_leaves) - (block << k);
            if leaves.len() != expected {
                return None;
            }
            let (tree, root) = local_tree_of_leaves::<H>(cpu.isa(), leaves, k);
            if root != self.levels[0][block] {
                return None;
            }
            local_trees.push(tree);
        }
        Some(self.open_pruned(positions, &blocks, &local_trees))
    }

    fn open_pruned(
        &self,
        positions: &[usize],
        blocks: &[usize],
        local_trees: &[LocalSubtree],
    ) -> Vec<Digest> {
        let k = self.skip_levels;
        assert!(k >= 1 && blocks.len() == local_trees.len());
        assert!(positions.len() >= blocks.len() && !blocks.is_empty());
        let mut opening = Vec::new();
        let mut known = positions.to_vec();
        let mut width = self.num_leaves;
        for shift in (1..=k).rev() {
            let depth = k - shift;
            let mask = (1usize << shift) - 1;
            known = parents(&known, width, |child, is_known| {
                if !is_known {
                    let blk = child >> shift;
                    let off = child & mask;
                    let bi = blocks.binary_search(&blk).expect("block was computed");
                    let tree = &local_trees[bi];
                    opening.push(tree.nodes[tree.offsets[depth] + off]);
                }
            });
            width = width.div_ceil(2);
        }
        assert!(width == self.levels[0].len());
        for level in &self.levels[..self.levels.len() - 1] {
            known = parents(&known, level.len(), |child, is_known| {
                if !is_known {
                    opening.push(level[child]);
                }
            });
        }
        opening
    }
}

const STACK_OPENING_CAP: usize = 128;

enum OpeningBuf<T, const N: usize> {
    Stack([T; N]),
    Heap(Vec<T>),
}

impl<T: Copy, const N: usize> OpeningBuf<T, N> {
    fn new(len: usize, fill: T) -> Self {
        assert!(len >= 1 && N >= 1);
        if len <= N { Self::Stack([fill; N]) } else { Self::Heap(vec![fill; len]) }
    }

    fn as_mut(&mut self) -> &mut [T] {
        match self {
            Self::Stack(buf) => buf,
            Self::Heap(buf) => buf,
        }
    }
}

pub fn root_from_opening<H: Hasher>(
    cpu: &Cpu,
    num_leaves: usize,
    leaves: &[(usize, Digest)],
    mut next_digest: impl FnMut() -> Result<Digest>,
) -> Result<Digest> {
    let increasing = leaves.windows(2).all(|pair| pair[0].0 < pair[1].0);
    if leaves.is_empty() || !increasing || leaves.last().unwrap().0 >= num_leaves {
        return Err(Error::InvalidProof("invalid opened positions"));
    }
    let cap = leaves.len();
    let mut known_a = OpeningBuf::<usize, STACK_OPENING_CAP>::new(cap, 0);
    let mut known_b = OpeningBuf::<usize, STACK_OPENING_CAP>::new(cap, 0);
    let mut digests_a = OpeningBuf::<Digest, STACK_OPENING_CAP>::new(cap, [0u8; 32]);
    let mut digests_b = OpeningBuf::<Digest, STACK_OPENING_CAP>::new(cap, [0u8; 32]);
    let mut pairs_buf = OpeningBuf::<Digest, { STACK_OPENING_CAP * 2 }>::new(cap * 2, [0u8; 32]);
    let (mut known, mut next_known) = (known_a.as_mut(), known_b.as_mut());
    let (mut digests, mut next_digests) = (digests_a.as_mut(), digests_b.as_mut());
    let pairs = pairs_buf.as_mut();
    for (i, &(pos, digest)) in leaves.iter().enumerate() {
        known[i] = pos;
        digests[i] = digest;
    }
    let (mut active, mut width) = (cap, num_leaves);
    for _ in 0..64 {
        if width <= 1 {
            break;
        }
        let (mut next_len, mut pairs_len, mut index) = (0, 0, 0);
        for _ in 0..active {
            if index >= active {
                break;
            }
            let parent = known[index] / 2;
            let left_child = 2 * parent;
            if left_child + 1 < width {
                let left = if known[index] == left_child {
                    index += 1;
                    digests[index - 1]
                } else {
                    next_digest()?
                };
                let right = if index < active && known[index] == left_child + 1 {
                    index += 1;
                    digests[index - 1]
                } else {
                    next_digest()?
                };
                pairs[pairs_len] = left;
                pairs[pairs_len + 1] = right;
                pairs_len += 2;
            } else {
                assert!(known[index] == left_child);
                pairs[pairs_len] = digests[index];
                pairs_len += 1;
                index += 1;
            }
            next_known[next_len] = parent;
            next_len += 1;
        }
        assert!(index == active && next_len == pairs_len.div_ceil(2));
        kernels::hash_nodes::<H>(cpu.isa(), &pairs[..pairs_len], &mut next_digests[..next_len]);
        std::mem::swap(&mut known, &mut next_known);
        std::mem::swap(&mut digests, &mut next_digests);
        active = next_len;
        width = width.div_ceil(2);
    }
    assert!(active == 1);
    Ok(digests[0])
}

fn parents(known: &[usize], width: usize, mut visit: impl FnMut(usize, bool)) -> Vec<usize> {
    let mut parents: Vec<usize> = known.iter().map(|node| node / 2).collect();
    parents.dedup();
    let mut known = known.iter().peekable();
    for &parent in &parents {
        for child in 2 * parent..(2 * parent + 2).min(width) {
            visit(child, known.next_if_eq(&&child).is_some());
        }
    }
    parents
}
