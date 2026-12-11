use super::commit::{Companion, Rows};
use super::runtime::Runtime;
use super::{Input, SELF_TEST_FAILS, SELF_TEST_PARTS, SELF_TEST_SHAPES, Tier, bytes_of, bytes_of_mut};
use crate::arch::{CacheProfile, Isa, kernels};
use crate::field::Field;
use crate::gpu::Meter;
use crate::hash::{Blake3, Digest};
use crate::parallel;
use crate::reed_solomon::RsField;

const SEED: u64 = 0x7a6f_306b_2d67_7075;
const STEP: u64 = 0x9e37_79b9_7f4a_7c15;

type Checked = std::result::Result<(), String>;

struct Case {
    rows: usize,
    count: usize,
    len: usize,
    skip_levels: usize,
}

fn message<F: Field>(case: &Case, index: usize) -> Vec<Vec<F>> {
    assert!(case.rows >= 1 && case.count >= 2);
    let mut state = SEED ^ (index as u64);
    let mut rows = vec![vec![F::ZERO; case.count]; case.rows];
    for row in &mut rows {
        for word in bytes_of_mut(row).as_chunks_mut::<8>().0 {
            state = state.wrapping_add(STEP);
            let mut mixed = state;
            mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            *word = (mixed ^ (mixed >> 31)).to_le_bytes();
        }
    }
    assert!(rows.len() == case.rows && rows[0].len() == case.count);
    rows
}

fn roots_of<F: Field>(code: &[Vec<F>], skip_levels: usize) -> Vec<Digest> {
    assert!(!code.is_empty() && !code[0].is_empty());
    let mut level = vec![[0u8; 32]; code[0].len()];
    let mut scratch = Vec::new();
    kernels::hash_rows::<Blake3, F>(Isa::Portable, CacheProfile::X86_64, code, 0, &mut scratch, &mut level);
    for _ in 0..skip_levels {
        let mut parents = vec![[0u8; 32]; level.len().div_ceil(2)];
        kernels::hash_nodes::<Blake3>(Isa::Portable, &level, &mut parents);
        level = parents;
    }
    assert_eq!(level.len(), code[0].len().div_ceil(1 << skip_levels));
    level
}

fn check_code<F: Field>(rows: &Rows, meter: &Meter, expected: &[Vec<F>]) -> Checked {
    let (count, len) = rows.shape();
    assert!(expected.len() == count && expected.iter().all(|row| row.len() == len));
    let mut found = vec![vec![F::ZERO; len]; count];
    let mut views: Vec<&mut [u8]> = found.iter_mut().map(|row| bytes_of_mut(row)).collect();
    rows.download(meter, &mut views).map_err(|error| error.to_string())?;
    assert!(found.len() == expected.len() && found.iter().all(|row| row.len() == len));
    for (row, (found, expected)) in found.iter().zip(expected).enumerate() {
        if let Some(position) = found.iter().zip(expected).position(|(found, expected)| found != expected) {
            return Err(format!("the codeword differs from the cpu in row {row} at {position}"));
        }
    }
    Ok(())
}

fn check_roots<F: Field>(rows: &Rows, meter: &Meter, expected: &[Vec<F>], skip_levels: usize) -> Checked {
    assert!(!expected.is_empty() && expected[0].len() == rows.shape().1);
    let wanted = roots_of(expected, skip_levels);
    let found = rows.roots(meter, skip_levels).map_err(|error| error.to_string())?;
    assert!(!wanted.is_empty());
    if found.len() != wanted.len() {
        return Err(format!("the device has {} block roots, the cpu {}", found.len(), wanted.len()));
    }
    if let Some(block) = found.iter().zip(&wanted).position(|(found, wanted)| found != wanted) {
        return Err(format!("the root of block {block} differs from the cpu"));
    }
    Ok(())
}

fn check_blocks<F: Field>(rows: &Rows, meter: &Meter, expected: &[Vec<F>], skip_levels: usize) -> Checked {
    let (count, len) = rows.shape();
    let block_len = 1usize << skip_levels;
    assert!(count >= 1 && len >= 1 && skip_levels < usize::BITS as usize);
    let last = len.div_ceil(block_len) - 1;
    let blocks = [last, 0, last / 2];
    let mut staging = vec![F::ZERO; blocks.len() * block_len * count];
    rows.blocks(meter, &blocks, skip_levels, bytes_of_mut(&mut staging))
        .map_err(|error| error.to_string())?;
    assert!(expected.len() == count && staging.len() >= blocks.len() * count);
    for (slot, block) in blocks.into_iter().enumerate() {
        let start = block * block_len;
        for position in start..(start + block_len).min(len) {
            let column = &staging[(slot * block_len + position - start) * count..][..count];
            if column.iter().zip(expected).any(|(found, row)| *found != row[position]) {
                return Err(format!("the gathered block {block} differs from the cpu at {position}"));
            }
        }
    }
    Ok(())
}

fn check_case<F: RsField>(
    companion: &Companion,
    runtime: &'static Runtime,
    meter: &Meter,
    tier: Tier,
    (index, case): (usize, &Case),
) -> Checked {
    const { assert!(SELF_TEST_PARTS == 2) };
    let message = message::<F>(case, index);
    let cut = case.count / 3;
    let parts: Vec<[&[F]; SELF_TEST_PARTS]> = message.iter().map(|row| [&row[..cut], &row[cut..]]).collect();
    let expected = kernels::encode_batch(Isa::Portable, CacheProfile::X86_64, &parts, case.len);
    let flat: Vec<&[u8]> = parts.iter().flatten().map(|part| bytes_of(part)).collect();
    let input = Input { parts: &flat, per_row: SELF_TEST_PARTS, len: case.len };
    let rows = companion
        .encode_with(runtime, meter, tier, F::BYTES / 8, &input)
        .map_err(|error| error.to_string())?;
    assert!(rows.shape() == (case.rows, case.len) && expected.len() == case.rows);
    check_code(&rows, meter, &expected)?;
    check_roots(&rows, meter, &expected, case.skip_levels)?;
    check_blocks(&rows, meter, &expected, case.skip_levels)
}

pub(super) fn run<F: RsField>(
    companion: &Companion,
    runtime: &'static Runtime,
    meter: &Meter,
    tier: Tier,
) -> Checked {
    assert!(F::BYTES == 16 || F::BYTES == 32);
    assert!(Tier::ALL.contains(&tier));
    for (index, (rows, count, len, skip_levels)) in SELF_TEST_SHAPES.into_iter().enumerate() {
        let case = Case { rows, count, len, skip_levels };
        let checked =
            parallel::with_single_thread(|| check_case::<F>(companion, runtime, meter, tier, (index, &case)));
        if let Err(reason) = checked {
            let (tier, field) = (tier.name(), F::NAME);
            return Err(format!("{SELF_TEST_FAILS} ({tier} tier, {field}, shape {index}): {reason}"));
        }
    }
    Ok(())
}
