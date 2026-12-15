use crate::algebra::horner;
use crate::fields::{from_limbs, limbs, mul_reference, nonzero, special, uniform, uniforms};
use crate::prng::Prng;
use crate::report::{Ctx, Failure, ensure};
use crate::vectors::POW_LADDER_BITS_MIN;
use zo0k::arch::{CacheProfile, Isa, kernels};
use zo0k::field::BinaryField;
use zo0k::hash::{Digest, Domain};
use zo0k::merkle::leaf_digest;
use zo0k::oracle::Oracle;
use zo0k::{Blake3, Cpu, Field, Gf2_128, Gf2_256, Hasher, Keccak256, RsField};

const KERNEL_LEN_MAX: usize = 150;
const KERNEL_LONG_LEN_MAX: usize = 1100;
const HASH_INPUT_LEN_MAX: usize = 10240;
const HASH_LONG_LEN_MIN: usize = 40 << 10;
const HASH_LONG_LEN_MAX: usize = 110 << 10;
const HASH_CHILDREN_MAX: usize = 137;
const HASH_BATCH_COUNT_MAX: usize = 37;
const BLAKE3_SPECIAL_LENS: [usize; 4] = [64, 1024, 2048, 3072];
const KECCAK_SPECIAL_LENS: [usize; 3] = [104, 240, 376];
const CHUNK_LEN: usize = 1024;
const CHUNKS_MAX: usize = 9;
const CHUNK_TAIL_LENS: [usize; 6] = [0, 1, 63, 64, 65, 1023];
const LEAF_ROWS_MAX: usize = 66;
const LEAF_NARROW_ROWS_MAX: usize = 9;
const LEAF_LEN_MAX: usize = 80;
const LEAF_WIDE_PAYLOAD_BYTES_MIN: usize = 8192;
const LEAF_WIDE_PAYLOAD_BYTES_MAX: usize = 9600;
const LEAF_WIDE_LEN_MAX: usize = 40;
const LEAF_WIDE_COUNT_MIN: usize = 16;
const POW_COUNT_MAX: usize = 200;
const POW_LONG_COUNT_MAX: usize = 4127;
const POW_BITS_MAX: usize = 12;
const POW_SEQUENTIAL_PREFIX: u64 = 1536;
const POW_SMALL_START_MAX: usize = 64;
const POW_WRAP_LEAD_MAX: usize = 40;
const LARGE_BYTES: usize = 4 << 20;
const SMALL_ELEMS: usize = 1 << 12;
const TRANSPOSED_LEN: usize = 1 << 13;
const TRANSPOSED_QUERIES: usize = 40;
const TRANSPOSED_DENSE_QUERIES: usize = 140;
const BIT_SERIAL_LEN_MAX: usize = 40;
const BIT_SERIAL_CODE_LEN_MAX: usize = 160;
const BIT_SERIAL_POSITIONS: usize = 3;
const XOR_PHASES: usize = 4;
const BUTTERFLY_TAIL_LEN_MAX: usize = 40;
const RADIX4_CLASSES: usize = 4;

fn short_kernel_len(prng: &mut Prng) -> usize {
    let len = match prng.below(4) {
        0 => prng.range(0, 9),
        1 => prng.pick(&[8usize, 16, 32, 64, 128]) + prng.range(0, 2) - 1,
        _ => prng.range(0, KERNEL_LEN_MAX),
    };
    assert!(len <= KERNEL_LEN_MAX);
    len
}

fn long_kernel_len(prng: &mut Prng) -> usize {
    let len = match prng.below(4) {
        0 => prng.range(159, 161),
        1 => prng.range(767, 769),
        _ => 768 + 32 * prng.range(1, 10) + prng.range(0, 2) - 1,
    };
    assert!(len > KERNEL_LEN_MAX && len <= KERNEL_LONG_LEN_MAX);
    len
}

fn kernel_len(prng: &mut Prng) -> usize {
    let len = if prng.below(4) == 0 { long_kernel_len(prng) } else { short_kernel_len(prng) };
    assert!(len <= KERNEL_LONG_LEN_MAX);
    len
}

fn scalar<F: Field>(prng: &mut Prng) -> F {
    if prng.chance(30) { special(prng) } else { uniform(prng) }
}

fn base_scalar<F: Field>(prng: &mut Prng) -> F {
    let (low, _) = limbs(uniform::<F>(prng));
    let element: F = from_limbs(low, 0);
    assert_eq!(limbs(element), (low, 0));
    element
}

fn label<F: Field>(kernel: &str, len: usize, isa: Isa) -> String {
    assert!(!kernel.is_empty());
    format!("{}: {kernel} of {len} differs from the scalar reference on {}", F::NAME, isa.name())
}

fn reductions<F: Field>(prng: &mut Prng) -> Result<(), String> {
    let len = kernel_len(prng);
    let (a, b): (Vec<F>, Vec<F>) = (uniforms(prng, len), uniforms(prng, len));
    let (c, d): (Vec<F>, Vec<F>) = (uniforms(prng, len), uniforms(prng, len));
    let (x, base): (F, F) = (scalar(prng), base_scalar(prng));
    let mut dot = F::ZERO;
    let (mut constant, mut quadratic) = (F::ZERO, F::ZERO);
    for i in 0..len {
        dot += a[i] * b[i];
        constant += a[i] * c[i];
        quadratic += (b[i] - a[i]) * (d[i] - c[i]);
    }
    let (evaluation, base_evaluation) = (horner(&a, x), horner(&a, base));
    for &isa in Isa::available() {
        ensure(kernels::inner_product(isa, &a, &b) == dot, || label::<F>("inner_product", len, isa))?;
        ensure(kernels::round_coefficients(isa, &a, &b, &c, &d) == (constant, quadratic), || {
            label::<F>("round_coefficients", len, isa)
        })?;
        ensure(kernels::eval_horner(isa, &a, x) == evaluation, || label::<F>("eval_horner", len, isa))?;
        ensure(kernels::eval_horner(isa, &a, base) == base_evaluation, || {
            label::<F>("eval_horner at a base-field point", len, isa)
        })?;
    }
    assert!(a.len() == len && d.len() == len);
    Ok(())
}

fn with_powers<F: Field>(values: &[F], x: F, scale: F) -> Vec<F> {
    let mut power = scale;
    let mut sums = values.to_vec();
    for entry in &mut sums {
        *entry += power;
        power *= x;
    }
    assert_eq!(sums.len(), values.len());
    sums
}

fn updates<F: Field>(prng: &mut Prng) -> Result<(), String> {
    let len = kernel_len(prng);
    let (a, b): (Vec<F>, Vec<F>) = (uniforms(prng, len), uniforms(prng, len));
    let (x, s, base): (F, F, F) = (scalar(prng), scalar(prng), base_scalar(prng));
    let folded: Vec<F> = a.iter().zip(&b).map(|(&l, &h)| l + (h - l) * x).collect();
    let scaled: Vec<F> = a.iter().map(|&l| l * x).collect();
    let kept: Vec<F> = a.iter().zip(&scaled).map(|(&l, &h)| l - h).collect();
    let added: Vec<F> = a.iter().zip(&b).map(|(&l, &h)| l + h * s).collect();
    let summed: Vec<F> = a.iter().zip(&b).map(|(&l, &h)| l + h).collect();
    let (powers, base_powers) = (with_powers(&a, x, s), with_powers(&a, base, s));
    for &isa in Isa::available() {
        let run = |kernel: &dyn Fn(&mut Vec<F>)| {
            let mut values = a.clone();
            kernel(&mut values);
            values
        };
        ensure(run(&|v| kernels::fold_slice(isa, v, &b, x)) == folded, || {
            label::<F>("fold_slice", len, isa)
        })?;
        ensure(run(&|v| kernels::add_scaled_slice(isa, v, &b, s)) == added, || {
            label::<F>("add_scaled_slice", len, isa)
        })?;
        ensure(run(&|v| kernels::scale_slice(isa, v, x)) == scaled, || label::<F>("scale_slice", len, isa))?;
        ensure(run(&|v| kernels::scale_to(isa, v, &a, x)) == scaled, || label::<F>("scale_to", len, isa))?;
        ensure(run(&|v| kernels::add_powers_slice(isa, v, x, s)) == powers, || {
            label::<F>("add_powers_slice", len, isa)
        })?;
        ensure(run(&|v| kernels::add_powers_slice(isa, v, base, s)) == base_powers, || {
            label::<F>("add_powers_slice at a base-field point", len, isa)
        })?;
        ensure(run(&|v| kernels::xor_slice(isa, v, &b)) == summed, || label::<F>("xor_slice", len, isa))?;
        let (mut low, mut high) = (a.clone(), b.clone());
        kernels::eq_extend(isa, &mut low, &mut high, x);
        ensure(low == kept && high == scaled, || label::<F>("eq_extend", len, isa))?;
    }
    Ok(())
}

fn four_way<F: Field>(prng: &mut Prng) -> Result<(), String> {
    let len = kernel_len(prng);
    let base: Vec<F> = uniforms(prng, len);
    let sources: [Vec<F>; 4] = std::array::from_fn(|_| uniforms(prng, len));
    let weights: [F; 4] = std::array::from_fn(|_| scalar(prng));
    let mut expected = base.clone();
    for (source, &weight) in sources.iter().zip(&weights) {
        for (entry, &value) in expected.iter_mut().zip(source) {
            *entry += value * weight;
        }
    }
    let borrowed: [&[F]; 4] = std::array::from_fn(|k| sources[k].as_slice());
    for &isa in Isa::available() {
        let mut values = base.clone();
        kernels::add_scaled_4_slice(isa, &mut values, borrowed, weights);
        ensure(values == expected, || label::<F>("add_scaled_4_slice", len, isa))?;
    }
    assert_eq!(expected.len(), len);
    Ok(())
}

fn split_parts<'a, F: Field>(prng: &mut Prng, coefficients: &'a [F]) -> Vec<&'a [F]> {
    let first = prng.range(0, coefficients.len());
    let second = prng.range(first, coefficients.len());
    let parts = vec![&coefficients[..first], &coefficients[first..second], &coefficients[second..]];
    assert_eq!(parts.iter().map(|part| part.len()).sum::<usize>(), coefficients.len());
    parts
}

fn codes<F: RsField>(prng: &mut Prng) -> Result<(), String> {
    let len = prng.range(1, 260);
    let count = prng.range(0, len);
    let coefficients: Vec<F> = uniforms(prng, count);
    let parts = split_parts(prng, &coefficients);
    let profile =
        if prng.chance(50) { prng.pick(&CacheProfile::PRESETS) } else { prng.pick(&small_profiles()) };
    let positions: Vec<usize> =
        if len <= 48 { (0..len).collect() } else { (0..24).map(|_| prng.below(len)).collect() };
    let expected: Vec<F> = positions.iter().map(|&index| horner(&coefficients, F::point(index))).collect();
    let queries: Vec<(usize, F)> =
        (0..prng.range(0, 5)).map(|_| (prng.below(1 << 20), scalar(prng))).collect();
    let base: Vec<F> = uniforms(prng, count);
    let mut transposed = base.clone();
    for &(position, scale) in &queries {
        let point = F::point(position);
        let mut power = scale;
        for entry in &mut transposed {
            *entry += power;
            power *= point;
        }
    }
    let portable = kernels::encode_parts(Isa::Portable, profile, &parts, len);
    for &isa in Isa::available() {
        let show = || format!("{}: count {count}, len {len} on {} ({})", F::NAME, isa.name(), profile.name);
        let codeword = kernels::encode_parts(isa, profile, &parts, len);
        ensure(codeword == portable, || format!("encode_parts differs from portable, {}", show()))?;
        for (&index, &value) in positions.iter().zip(&expected) {
            ensure(codeword[index] == value, || format!("encode_parts at {index}, {}", show()))?;
            ensure(kernels::evaluate_at(isa, &coefficients, index) == value, || {
                format!("evaluate_at {index}, {}", show())
            })?;
        }
        let mut values = base.clone();
        kernels::add_transposed_queries(isa, profile, &mut values, &queries);
        ensure(values == transposed, || format!("add_transposed_queries, {}", show()))?;
    }
    Ok(())
}

fn hash_input_len(prng: &mut Prng, special_lens: &[usize]) -> usize {
    assert!(special_lens.iter().all(|special| (1..HASH_INPUT_LEN_MAX).contains(special)));
    let len = match prng.below(8) {
        0 => CHUNK_LEN * prng.range(1, CHUNKS_MAX) + prng.pick(&CHUNK_TAIL_LENS),
        1 | 2 => prng.range(0, 70),
        3 | 4 => prng.pick(special_lens) + prng.range(0, 2) - 1,
        _ => prng.range(0, 400),
    };
    assert!(len <= HASH_INPUT_LEN_MAX);
    len
}

fn long_input_len(prng: &mut Prng) -> usize {
    let len = if prng.below(8) == 0 {
        let drawn = prng.range(HASH_LONG_LEN_MIN, HASH_LONG_LEN_MAX);
        if prng.chance(25) { drawn / CHUNK_LEN * CHUNK_LEN } else { drawn }
    } else {
        prng.range(0, HASH_INPUT_LEN_MAX) * prng.range(1, 4)
    };
    assert!(len <= HASH_LONG_LEN_MAX);
    len
}

fn portable_hash<H: Hasher>(domain: Domain, bytes: &[u8]) -> Digest {
    assert!(Isa::Portable.is_supported());
    let digest = kernels::hash::<H>(Isa::Portable, domain, bytes);
    assert_eq!(digest.len(), 32);
    digest
}

fn nodes_and_batches<H: Hasher>(prng: &mut Prng, special_lens: &[usize]) -> Result<(), String> {
    let children: Vec<Digest> = (0..prng.range(1, HASH_CHILDREN_MAX)).map(|_| prng.seed_bytes()).collect();
    let parents: Vec<Digest> =
        children.chunks(2).map(|pair| portable_hash::<H>(Domain::MerkleNode, pair.as_flattened())).collect();
    let domain = prng.pick(&[Domain::MerkleLeaf, Domain::MerkleNode, Domain::Transcript, Domain::Challenge]);
    let (input_len, count) = (hash_input_len(prng, special_lens), prng.range(1, HASH_BATCH_COUNT_MAX));
    let inputs = prng.bytes(input_len * count);
    let digests: Vec<Digest> = (0..count)
        .map(|index| portable_hash::<H>(domain, &inputs[index * input_len..(index + 1) * input_len]))
        .collect();
    let long_len = long_input_len(prng);
    let long = prng.bytes(long_len);
    let long_digest = portable_hash::<H>(domain, &long);
    for &isa in Isa::available() {
        let show = || format!("{} on {}", H::NAME, isa.name());
        let mut out = vec![[0u8; 32]; parents.len()];
        kernels::hash_nodes::<H>(isa, &children, &mut out);
        ensure(out == parents, || format!("hash_nodes of {} children, {}", children.len(), show()))?;
        let mut out = vec![[0u8; 32]; count];
        kernels::hash_equal_len_batch::<H>(isa, domain, &inputs, input_len, &mut out);
        ensure(out == digests, || format!("a batch of {count} inputs of {input_len} bytes, {}", show()))?;
        ensure(kernels::hash::<H>(isa, domain, &long) == long_digest, || {
            format!("the hash of {} bytes, {}", long.len(), show())
        })?;
    }
    Ok(())
}

struct LeafShape {
    rows_count: usize,
    len: usize,
    start: usize,
    count: usize,
}

fn leaf_window(prng: &mut Prng, len: usize) -> (usize, usize) {
    assert!(len >= 1);
    let start = prng.below(len);
    let count = prng.range(0, len - start);
    assert!(start < len && start + count <= len);
    (start, count)
}

fn wide_leaf_shape<F: Field>(prng: &mut Prng) -> LeafShape {
    let rows_max = LEAF_WIDE_PAYLOAD_BYTES_MAX / F::BYTES;
    let rows_min = if prng.chance(50) { LEAF_WIDE_PAYLOAD_BYTES_MIN / F::BYTES } else { 1 };
    assert!(rows_max * F::BYTES > 8 * CHUNK_LEN && rows_max >= LEAF_WIDE_PAYLOAD_BYTES_MIN / F::BYTES);
    let rows_count = prng.range(rows_min, rows_max);
    let len = prng.range(LEAF_WIDE_COUNT_MIN, LEAF_WIDE_LEN_MAX);
    let (start, count) = if prng.chance(75) {
        let start = prng.range(0, len - LEAF_WIDE_COUNT_MIN);
        (start, prng.range(LEAF_WIDE_COUNT_MIN, len - start))
    } else {
        leaf_window(prng, len)
    };
    assert!((rows_min..=rows_max).contains(&rows_count) && start + count <= len);
    LeafShape { rows_count, len, start, count }
}

fn leaf_shape<F: Field>(prng: &mut Prng) -> LeafShape {
    let class = prng.below(16);
    if class == 0 {
        return wide_leaf_shape::<F>(prng);
    }
    let rows_max = if class <= 4 { LEAF_NARROW_ROWS_MAX } else { LEAF_ROWS_MAX };
    let (rows_count, len) = (prng.range(1, rows_max), prng.range(1, LEAF_LEN_MAX));
    let (start, count) = leaf_window(prng, len);
    assert!((1..=LEAF_ROWS_MAX).contains(&rows_count));
    assert!((1..=LEAF_LEN_MAX).contains(&len) && start + count <= len);
    LeafShape { rows_count, len, start, count }
}

fn leaf_bytes<F: Field>(position: usize, rows: &[Vec<F>]) -> Vec<u8> {
    assert!(rows.iter().all(|row| position < row.len()));
    let mut bytes = (position as u64).to_le_bytes().to_vec();
    for row in rows {
        let filled = bytes.len();
        bytes.resize(filled + F::BYTES, 0);
        row[position].write_bytes(&mut bytes[filled..]);
    }
    assert_eq!(bytes.len(), 8 + rows.len() * F::BYTES);
    bytes
}

fn leaves<H: Hasher, F: Field>(prng: &mut Prng) -> Result<(), String> {
    let LeafShape { rows_count, len, start, count } = leaf_shape::<F>(prng);
    let rows: Vec<Vec<F>> = (0..rows_count).map(|_| uniforms(prng, len)).collect();
    let profile = prng.pick(&sim_profiles());
    let expected: Vec<Digest> = (start..start + count)
        .map(|position| portable_hash::<H>(Domain::MerkleLeaf, &leaf_bytes(position, &rows)))
        .collect();
    for (position, digest) in (start..start + count).zip(&expected) {
        let streamed = leaf_digest::<H, F>(position, rows.iter().map(|row| row[position]));
        ensure(streamed == *digest, || {
            format!(
                "{} leaf_digest of {rows_count} {} rows at {position} differs from the portable hash",
                H::NAME,
                F::NAME
            )
        })?;
    }
    for &isa in Isa::available() {
        let mut out = vec![[0u8; 32]; count];
        let mut scratch = Vec::new();
        kernels::hash_rows::<H, F>(isa, profile, &rows, start, &mut scratch, &mut out);
        ensure(out == expected, || {
            format!(
                "{} leaves of {rows_count} {} rows, {count} from {start}, on {} ({})",
                H::NAME,
                F::NAME,
                isa.name(),
                profile.name
            )
        })?;
    }
    assert_eq!(expected.len(), count);
    Ok(())
}

fn work_bits<H: Hasher>(seed: &Digest, nonce: u64) -> u32 {
    let mut input = [0u8; 40];
    input[..32].copy_from_slice(seed);
    input[32..].copy_from_slice(&nonce.to_le_bytes());
    let digest = portable_hash::<H>(Domain::ProofOfWork, &input);
    let bits = u64::from_be_bytes(digest[..8].try_into().expect("eight bytes")).leading_zeros();
    assert!(bits <= 64);
    bits
}

fn start_before(prng: &mut Prng, boundary: u64, count: usize) -> u64 {
    assert!(boundary >= 1 << 31 && count <= POW_LONG_COUNT_MAX);
    let lead_max = if prng.chance(75) { count.min(POW_WRAP_LEAD_MAX) } else { count };
    let start = boundary - prng.range(0, lead_max) as u64;
    assert!(start <= boundary && boundary - start <= count as u64);
    start
}

fn work_range(prng: &mut Prng) -> (u64, usize) {
    let count_max = if prng.below(8) == 0 { POW_LONG_COUNT_MAX } else { POW_COUNT_MAX };
    let count = prng.range(0, count_max);
    let last = count.saturating_sub(1) as u64;
    let start = match prng.below(8) {
        0 => 0,
        1 => prng.range(0, POW_SMALL_START_MAX) as u64,
        2 => POW_SEQUENTIAL_PREFIX,
        3 | 4 => {
            let multiple = if prng.chance(50) { 1 } else { prng.range(1, u32::MAX as usize) as u64 };
            start_before(prng, multiple << 32, count)
        }
        5 => u64::MAX - last - prng.range(0, 2) as u64,
        6 => {
            let odd = if prng.chance(50) { 1 } else { 2 * prng.range(0, i32::MAX as usize) as u64 + 1 };
            start_before(prng, odd << 31, count)
        }
        _ => prng.next_u64() >> 1,
    };
    assert!(count <= POW_LONG_COUNT_MAX);
    assert!(count == 0 || start <= u64::MAX - last);
    (start, count)
}

fn work_threshold(prng: &mut Prng) -> u32 {
    const { assert!(POW_BITS_MAX as u32 + 1 >= POW_LADDER_BITS_MIN) };
    let bits =
        if prng.below(16) == 0 { prng.range(POW_BITS_MAX + 1, 64) } else { prng.below(POW_BITS_MAX + 1) };
    assert!(bits <= 64);
    bits as u32
}

fn work<H: Hasher>(prng: &mut Prng) -> Result<(), String> {
    let seed = prng.seed_bytes();
    let ((start, count), bits) = (work_range(prng), work_threshold(prng));
    let hits: Vec<u64> = (0..count as u64)
        .map(|offset| start + offset)
        .filter(|&nonce| work_bits::<H>(&seed, nonce) >= bits)
        .collect();
    let scored = [(count > 0).then_some(start), hits.first().copied(), hits.last().copied()];
    for &isa in Isa::available() {
        let show = || format!("{} on {}", H::NAME, isa.name());
        let (mut from, mut left) = (start, count);
        for expected in hits.iter().copied().map(Some).chain([None]) {
            let found = kernels::find_pow_nonce::<H>(isa, &seed, bits, from, left);
            ensure(found == expected, || {
                format!(
                    "the first nonce of {bits} bits among {left} from {from:#x} is {found:?}, not {expected:?}, {}",
                    show()
                )
            })?;
            if let Some(nonce) = found {
                left -= (nonce - from) as usize + 1;
                from = nonce.wrapping_add(1);
            }
        }
        for nonce in scored.into_iter().flatten() {
            ensure(kernels::pow_bits::<H>(isa, &seed, nonce) == work_bits::<H>(&seed, nonce), || {
                format!("the work of nonce {nonce:#x}, {}", show())
            })?;
        }
    }
    assert!(hits.len() <= count && hits.is_sorted());
    assert!(hits.iter().all(|&nonce| nonce >= start && nonce - start < count as u64));
    Ok(())
}

fn bit_serial_slices<F: Field>(prng: &mut Prng) -> Result<(), String> {
    let len = prng.range(1, BIT_SERIAL_LEN_MAX);
    let (a, b): (Vec<F>, Vec<F>) = (uniforms(prng, len), uniforms(prng, len));
    let (x, s): (F, F) = (scalar(prng), scalar(prng));
    let dot = a.iter().zip(&b).fold(F::ZERO, |sum, (&l, &h)| sum + mul_reference(l, h));
    let folded: Vec<F> = a.iter().zip(&b).map(|(&l, &h)| l + mul_reference(h - l, x)).collect();
    let added: Vec<F> = a.iter().zip(&b).map(|(&l, &h)| l + mul_reference(h, s)).collect();
    let (mut powers, mut power) = (a.clone(), s);
    for entry in &mut powers {
        *entry += power;
        power = mul_reference(power, x);
    }
    assert!(folded.len() == len && added.len() == len && powers.len() == len);
    for &isa in Isa::available() {
        let show = |kernel: &str| {
            format!("{}: {kernel} of {len} differs from the bit-serial reference on {}", F::NAME, isa.name())
        };
        ensure(kernels::inner_product(isa, &a, &b) == dot, || show("inner_product"))?;
        let mut values = a.clone();
        kernels::fold_slice(isa, &mut values, &b, x);
        ensure(values == folded, || show("fold_slice"))?;
        values.copy_from_slice(&a);
        kernels::add_scaled_slice(isa, &mut values, &b, s);
        ensure(values == added, || show("add_scaled_slice"))?;
        values.copy_from_slice(&a);
        kernels::add_powers_slice(isa, &mut values, x, s);
        ensure(values == powers, || show("add_powers_slice"))?;
    }
    Ok(())
}

fn bit_serial_codes<F: RsField>(prng: &mut Prng) -> Result<(), String> {
    let len = prng.range(1, BIT_SERIAL_CODE_LEN_MAX);
    let count = prng.range(1, len);
    let coefficients: Vec<F> = uniforms(prng, count);
    let parts = [&coefficients[..count / 2], &coefficients[count / 2..]];
    let profile = prng.pick(&small_profiles());
    let positions: [usize; BIT_SERIAL_POSITIONS] = std::array::from_fn(|_| prng.below(len));
    let expected = positions.map(|index| {
        let point = F::point(index);
        coefficients.iter().rev().fold(F::ZERO, |value, &c| mul_reference(value, point) + c)
    });
    assert!(count <= len && positions.iter().all(|&index| index < len));
    for &isa in Isa::available() {
        let codeword = kernels::encode_parts(isa, profile, &parts, len);
        assert_eq!(codeword.len(), len);
        for (&index, &value) in positions.iter().zip(&expected) {
            ensure(codeword[index] == value, || {
                format!(
                    "{}: encode_parts of {count} into {len} at {index} differs from the bit-serial reference on {} ({})",
                    F::NAME,
                    isa.name(),
                    profile.name
                )
            })?;
        }
    }
    Ok(())
}

fn xor_phases<F: Field>(prng: &mut Prng) -> Result<(), String> {
    let len = kernel_len(prng);
    let (a, b): (Vec<F>, Vec<F>) = (uniforms(prng, len + XOR_PHASES), uniforms(prng, len));
    let mut values = a.clone();
    for &isa in Isa::available() {
        for phase in 0..XOR_PHASES {
            values.copy_from_slice(&a);
            kernels::xor_slice(isa, &mut values[phase..phase + len], &b);
            let agrees = values.iter().zip(&a).enumerate().all(|(index, (&value, &before))| {
                let inside = (phase..phase + len).contains(&index);
                value == if inside { before + b[index - phase] } else { before }
            });
            ensure(agrees, || label::<F>(&format!("xor_slice from element {phase}"), len, isa))?;
        }
    }
    assert!(values.len() == len + XOR_PHASES && b.len() == len);
    Ok(())
}

fn twiddle(prng: &mut Prng) -> u128 {
    let drawn = match prng.below(8) {
        0 => 0,
        1 => 1,
        _ => limbs(uniform::<Gf2_128>(prng)).0,
    };
    assert_eq!(limbs(Gf2_128::from_base(drawn)), (drawn, 0));
    drawn
}

fn nonzero_twiddle(prng: &mut Prng) -> u128 {
    let (drawn, high) = limbs(nonzero::<Gf2_128>(prng));
    assert!(drawn != 0 && high == 0);
    drawn
}

fn radix4_twiddles(prng: &mut Prng, class: usize) -> [u128; 3] {
    assert!(class < RADIX4_CLASSES);
    let twiddles = match class {
        0 => [0, 0, nonzero_twiddle(prng)],
        1 | 2 => [nonzero_twiddle(prng), nonzero_twiddle(prng), nonzero_twiddle(prng)],
        _ => [twiddle(prng), twiddle(prng), twiddle(prng)],
    };
    assert!(class != 0 || (twiddles[0] == 0 && twiddles[1] == 0 && twiddles[2] != 0));
    twiddles
}

fn outer_twiddles(prng: &mut Prng) -> (u128, [u128; 2], [u128; 4]) {
    let (w4, w2) = (twiddle(prng), [twiddle(prng), twiddle(prng)]);
    let (first, third) = (twiddle(prng), twiddle(prng));
    let w1 = [first, first ^ w2[0] ^ w2[1], third, third ^ w2[0] ^ w2[1]];
    assert!(w1[1] == (w1[0] ^ w2[0] ^ w2[1]) && w1[3] == (w1[1] ^ w1[0] ^ w1[2]));
    (w4, w2, w1)
}

fn butterfly_reference<F: BinaryField>(low: &mut [F], high: &mut [F], twiddle: u128) {
    assert_eq!(low.len(), high.len());
    let scale = F::from_base(twiddle);
    for (l, h) in low.iter_mut().zip(high.iter_mut()) {
        *l += *h * scale;
        *h += *l;
    }
    assert_eq!(limbs(scale), (twiddle, 0));
}

fn transpose_reference<F: BinaryField>(low: &mut [F], high: &mut [F], twiddle: u128) {
    assert_eq!(low.len(), high.len());
    let scale = F::from_base(twiddle);
    for (l, h) in low.iter_mut().zip(high.iter_mut()) {
        *l += *h;
        *h += *l * scale;
    }
    assert_eq!(limbs(scale), (twiddle, 0));
}

type Halves<F> = (Vec<F>, Vec<F>);

fn pair_references<F: BinaryField>(low: &[F], high: &[F], twiddle: u128) -> [Halves<F>; 4] {
    assert_eq!(low.len(), high.len());
    let (mut forward, mut transposed) = ((low.to_vec(), high.to_vec()), (low.to_vec(), high.to_vec()));
    butterfly_reference(&mut forward.0, &mut forward.1, twiddle);
    transpose_reference(&mut transposed.0, &mut transposed.1, twiddle);
    let from_low = low.iter().map(|&l| l * F::from_base(twiddle)).collect();
    let from_high = high.iter().map(|&h| h * F::from_base(twiddle ^ 1)).collect();
    let references = [forward, transposed, (low.to_vec(), from_low), (high.to_vec(), from_high)];
    assert!(references.iter().all(|(l, h)| l.len() == low.len() && h.len() == low.len()));
    references
}

fn radix4_reference<F: BinaryField>(rows: &[Vec<F>; 4], twiddles: [u128; 3]) -> [Vec<F>; 4] {
    assert!(rows.iter().all(|row| row.len() == rows[0].len()));
    let [mut v0, mut v1, mut v2, mut v3] = rows.clone();
    butterfly_reference(&mut v0, &mut v2, twiddles[0]);
    butterfly_reference(&mut v1, &mut v3, twiddles[0]);
    butterfly_reference(&mut v0, &mut v1, twiddles[1]);
    butterfly_reference(&mut v2, &mut v3, twiddles[2]);
    assert_eq!(v0.len(), rows[0].len());
    [v0, v1, v2, v3]
}

fn butterflies<F: BinaryField>(prng: &mut Prng, len: usize, w: u128, quad: [u128; 3]) -> Result<(), String> {
    let rows: [Vec<F>; 4] = std::array::from_fn(|_| uniforms(prng, len));
    let pairs = pair_references(&rows[0], &rows[1], w);
    let fourth = radix4_reference(&rows, quad);
    assert!(rows.iter().all(|row| row.len() == len) && fourth.iter().all(|row| row.len() == len));
    for &isa in Isa::available() {
        let run = |kernel: &dyn Fn(&mut [F], &mut [F])| {
            let (mut low, mut high) = (rows[0].clone(), rows[1].clone());
            kernel(&mut low, &mut high);
            (low, high)
        };
        ensure(run(&|l, h| kernels::butterfly_slice(isa, l, h, w)) == pairs[0], || {
            label::<F>("butterfly_slice", len, isa)
        })?;
        ensure(run(&|l, h| kernels::transpose_butterfly_slice(isa, l, h, w)) == pairs[1], || {
            label::<F>("transpose_butterfly_slice", len, isa)
        })?;
        ensure(run(&|l, h| kernels::transpose_from_low(isa, l, h, w)) == pairs[2], || {
            label::<F>("transpose_from_low", len, isa)
        })?;
        ensure(run(&|l, h| kernels::transpose_from_high(isa, l, h, w)) == pairs[3], || {
            label::<F>("transpose_from_high", len, isa)
        })?;
        let mut values = rows.clone();
        let [v0, v1, v2, v3] = &mut values;
        kernels::butterfly_radix4(isa, [v0, v1, v2, v3], quad);
        ensure(values == fourth, || label::<F>(&format!("butterfly_radix4 with {quad:x?}"), len, isa))?;
    }
    Ok(())
}

fn outer_transposes<F: BinaryField>(prng: &mut Prng, octant_len: usize) -> Result<(), String> {
    assert!(octant_len >= 1);
    let base: Vec<F> = uniforms(prng, 8 * octant_len);
    let (w4, w2, w1) = outer_twiddles(prng);
    let mut octants: Vec<Vec<F>> = base.chunks(octant_len).map(<[F]>::to_vec).collect();
    let steps: [(usize, usize, u128); 12] = [
        (0, 1, w1[0]),
        (2, 3, w1[1]),
        (4, 5, w1[2]),
        (6, 7, w1[3]),
        (0, 2, w2[0]),
        (1, 3, w2[0]),
        (4, 6, w2[1]),
        (5, 7, w2[1]),
        (0, 4, w4),
        (1, 5, w4),
        (2, 6, w4),
        (3, 7, w4),
    ];
    for (low, high, twiddle) in steps {
        let (head, tail) = octants.split_at_mut(high);
        transpose_reference(&mut head[low], &mut tail[0], twiddle);
    }
    let expected = octants.concat();
    assert!(octants.len() == 8 && expected.len() == base.len());
    for &isa in Isa::available() {
        let mut values = base.clone();
        kernels::transpose_radix8_outer(isa, &mut values, w4, w2, w1);
        ensure(values == expected, || label::<F>("transpose_radix8_outer", base.len(), isa))?;
    }
    Ok(())
}

fn per_field<F: RsField>(ctx: &mut Ctx) -> Result<(), Failure> {
    ctx.check("isa_reduction_kernels", reductions::<F>)?;
    ctx.check("isa_update_kernels", updates::<F>)?;
    ctx.check("isa_four_way_kernel", four_way::<F>)?;
    ctx.check("isa_reed_solomon", codes::<F>)?;
    if ctx.prng.below(8) == 0 {
        ctx.check("isa_transposed_queries", transposed::<F>)?;
    }
    if ctx.prng.chance(50) {
        ctx.check("isa_merkle_leaves_blake3", leaves::<Blake3, F>)
    } else {
        ctx.check("isa_merkle_leaves_keccak256", leaves::<Keccak256, F>)
    }
}

pub fn scenario(ctx: &mut Ctx) -> Result<(), Failure> {
    if ctx.prng.chance(50) {
        per_field::<Gf2_128>(ctx)?;
    } else {
        per_field::<Gf2_256>(ctx)?;
    }
    ctx.check("isa_hash_batches_blake3", |prng| nodes_and_batches::<Blake3>(prng, &BLAKE3_SPECIAL_LENS))?;
    ctx.check("isa_hash_batches_keccak256", |prng| {
        nodes_and_batches::<Keccak256>(prng, &KECCAK_SPECIAL_LENS)
    })?;
    ctx.check("isa_proof_of_work_blake3", work::<Blake3>)?;
    ctx.check("isa_proof_of_work_keccak256", work::<Keccak256>)?;
    ctx.check("isa_kernels_match_bit_serial", |prng| {
        bit_serial_slices::<Gf2_128>(prng)?;
        bit_serial_codes::<Gf2_128>(prng)?;
        bit_serial_slices::<Gf2_256>(prng)?;
        bit_serial_codes::<Gf2_256>(prng)
    })?;
    ctx.check("isa_xor_slice_phases", |prng| {
        xor_phases::<Gf2_128>(prng)?;
        xor_phases::<Gf2_256>(prng)
    })?;
    ctx.check("isa_butterfly_kernels", |prng| {
        let (len, octant_len) = (kernel_len(prng), short_kernel_len(prng).max(1));
        let (w, class) = (twiddle(prng), prng.below(RADIX4_CLASSES));
        let quad = radix4_twiddles(prng, class);
        butterflies::<Gf2_128>(prng, len, w, quad)?;
        outer_transposes::<Gf2_128>(prng, octant_len)?;
        butterflies::<Gf2_256>(prng, len, w, quad)?;
        outer_transposes::<Gf2_256>(prng, octant_len)
    })?;
    ctx.check("isa_verifier_kernels", |prng| {
        verifier_kernels::<Gf2_128>(prng)?;
        verifier_kernels::<Gf2_256>(prng)
    })
}

fn eval_batch_case<F: RsField>(prng: &mut Prng, coeffs: &[F], positions: &[usize]) -> Result<(), String> {
    let expected: Vec<F> = positions.iter().map(|&pos| horner(coeffs, F::point(pos))).collect();
    let profile = prng.pick(&small_profiles());
    for &isa in Isa::available() {
        let mut out = vec![F::ZERO; positions.len()];
        kernels::evaluate_at_batch(isa, profile, coeffs, positions, &mut out);
        ensure(out == expected, || {
            format!(
                "{}: evaluate_at_batch len {} at {} positions on {} ({})",
                F::NAME,
                coeffs.len(),
                positions.len(),
                isa.name(),
                profile.name
            )
        })?;
    }
    assert_eq!(expected.len(), positions.len());
    Ok(())
}

fn verifier_eval_batch_shape<F: RsField>(prng: &mut Prng, count: usize, half: usize) -> Result<(), String> {
    assert!(half >= 8 && half.is_power_of_two() && half <= count && count <= 2 * half);
    let coeffs: Vec<F> = uniforms(prng, count);
    let cosets = [0usize, 1, 2, 3 + prng.below(60)];
    let mut dense = Vec::with_capacity(40);
    for &c in &cosets[..3] {
        let base = c * half;
        for oct in 0..8 {
            dense.push(base + oct * (half / 8) + prng.below(half / 8));
        }
    }
    dense.push(dense[0]);
    dense.reverse();
    eval_batch_case(prng, &coeffs, &dense)?;

    let mut sparse = Vec::with_capacity(12);
    for &c in &cosets[..2] {
        let base = c * half;
        sparse.push(base + prng.below(half / 8));
        sparse.push(base + half - 1 - prng.below(half / 8));
        sparse.push(base + half / 2 + prng.below(half / 8));
        sparse.push(base + half / 4 + prng.below(half / 8));
    }
    sparse.push(sparse[1]);
    eval_batch_case(prng, &coeffs, &sparse)
}

fn verifier_eval_batches<F: RsField>(prng: &mut Prng) -> Result<(), String> {
    let small_len = prng.pick(&[0usize, 1, 17, 64, 73, 128]);
    let small_coeffs: Vec<F> = uniforms(prng, small_len);
    let scattered: Vec<usize> = (0..prng.range(0, 16)).map(|_| prng.below(1 << 18)).collect();
    eval_batch_case(prng, &small_coeffs, &scattered)?;
    let (count, half) = prng.pick(&[(64usize, 64usize), (81, 64)]);
    verifier_eval_batch_shape::<F>(prng, count, half)
}

pub fn verifier_eval_batches_fixed() -> Result<(), String> {
    let mut prng = Prng::new(0x5eed_0036);
    let shapes = [(64usize, 64usize), (512, 512), (549, 512), (1091, 1024)];
    assert!(shapes.len() == 4);
    for (count, half) in shapes {
        verifier_eval_batch_shape::<Gf2_128>(&mut prng, count, half)?;
        verifier_eval_batch_shape::<Gf2_256>(&mut prng, count, half)?;
    }
    Ok(())
}

fn verifier_kernels<F: RsField>(prng: &mut Prng) -> Result<(), String> {
    let len = kernel_len(prng);
    let base: Vec<F> = uniforms(prng, len);
    let src: Vec<F> = uniforms(prng, len);
    let scale: F = scalar(prng);
    let narrow_scale: F = base_scalar(prng);
    let expected_scaled: Vec<F> = base.iter().zip(&src).map(|(&d, &s)| d + s * narrow_scale).collect();
    for &isa in Isa::available() {
        let mut dst = base.clone();
        kernels::add_scaled_slice(isa, &mut dst, &src, narrow_scale);
        ensure(dst == expected_scaled, || label::<F>("add_scaled_slice_base", len, isa))?;
    }
    for x in [scalar::<F>(prng), base_scalar::<F>(prng)] {
        let mut expected = base.clone();
        let mut power = scale;
        for entry in &mut expected {
            *entry += power;
            power *= x;
        }
        for &isa in Isa::available() {
            let mut dst = base.clone();
            let next = kernels::add_powers_next(isa, &mut dst, x, scale);
            ensure(dst == expected && next == power, || label::<F>("add_powers_next", len, isa))?;
        }
    }
    let num_vars = prng.range(0, 14);
    let ch_len = prng.range(0, 8);
    let ch: Vec<F> = uniforms(prng, ch_len);
    for base_pt in [scalar::<F>(prng), base_scalar::<F>(prng)] {
        let mut power = base_pt;
        for _ in 0..num_vars {
            power = power.square();
        }
        let mut expected = F::ONE;
        for (idx, &c) in ch.iter().rev().enumerate() {
            expected *= F::ONE + (power - F::ONE) * c;
            if idx + 1 < ch.len() {
                power = power.square();
            }
        }
        let got = kernels::fold_power_factor(base_pt, num_vars, &ch);
        ensure(got == expected, || {
            format!("{}: fold_power_factor vars={num_vars} ch={}", F::NAME, ch.len())
        })?;
    }
    verifier_eval_batches::<F>(prng)
}

type Combination = (Isa, CacheProfile);

const DETECTED_TIER_PERCENT: usize = 75;

fn small_profile(
    name: &'static str,
    tile_bytes: usize,
    slice_elems: usize,
    novel_tile: usize,
) -> CacheProfile {
    let profile = CacheProfile {
        name,
        fft_l1_bytes: 1024,
        fft_fused64_tile_bytes: tile_bytes,
        fft_fused64_min_half_bytes: 0,
        fft_fused64_split_elems: tile_bytes,
        fft_split_half_bytes: 0,
        fft_pow2_fused64_slice_bytes: 2 * tile_bytes,
        fft_novel_tile: novel_tile,
        fft_slice_elems: slice_elems,
        claim_tile_bytes: 4 * tile_bytes,
        sumcheck_fused_tile_bytes: 4 * tile_bytes,
        fold_rows_tile_bytes: 4 * tile_bytes,
        merkle_leaf_tile_bytes_max: 4 * tile_bytes,
    };
    assert!(profile.is_valid());
    assert!(profile.fft_use_fused64::<Gf2_128>(SMALL_ELEMS / 2));
    profile
}

fn small_profiles() -> [CacheProfile; 2] {
    [small_profile("sim-small-256", 256, 64, 8), small_profile("sim-small-512", 512, 256, 32)]
}

fn sim_profiles() -> Vec<CacheProfile> {
    let profiles = [&CacheProfile::PRESETS[..], &small_profiles()[..]].concat();
    assert!(profiles.len() >= 2 && profiles.iter().all(CacheProfile::is_valid));
    profiles
}

pub fn describe(cpu: &Cpu) -> String {
    format!("{} {}", cpu.isa().name(), cpu.profile().name)
}

pub fn seeded_cpu(seed: u64) -> Cpu {
    let mut prng = Prng::new(seed);
    let isa = if prng.chance(DETECTED_TIER_PERCENT) { Isa::detect() } else { prng.pick(Isa::available()) };
    let profile = prng.pick(&sim_profiles());
    let cpu = Cpu::new(isa, profile).expect("an available tier and a valid profile make a cpu");
    assert!(cpu.isa() == isa && cpu.profile() == profile);
    cpu
}

pub fn every_cpu() -> Vec<Cpu> {
    let profiles = sim_profiles();
    let cpus: Vec<Cpu> = combinations(Isa::available(), &profiles)
        .into_iter()
        .map(|(isa, profile)| Cpu::new(isa, profile).expect("an available tier and a valid profile"))
        .collect();
    assert_eq!(cpus.len(), Isa::available().len() * profiles.len());
    cpus
}

pub fn every_tier() -> Vec<Cpu> {
    let profiles = sim_profiles();
    let cpus: Vec<Cpu> = Isa::available()
        .iter()
        .enumerate()
        .map(|(index, &isa)| {
            Cpu::new(isa, profiles[index % profiles.len()]).expect("an available tier and a valid profile")
        })
        .collect();
    assert_eq!(cpus.len(), Isa::available().len());
    cpus
}

pub fn wide_cpus() -> Vec<Cpu> {
    let mut cpus = every_tier();
    for profile in sim_profiles() {
        let cpu = Cpu::detect().with_profile(profile).expect("the detected tier and a valid profile");
        if !cpus.contains(&cpu) {
            cpus.push(cpu);
        }
    }
    assert!(cpus.len() >= Isa::available().len() && cpus.len() >= sim_profiles().len());
    cpus
}

fn cpu_values() -> Result<(), String> {
    let detected = Cpu::detect();
    ensure(detected.isa() == Isa::detect() && detected.profile() == CacheProfile::detect(), || {
        "the detected cpu is not the detected tier and profile".into()
    })?;
    ensure(format!("{detected}") == format!("{} ({})", detected.isa(), detected.profile()), || {
        "cpu display does not match isa and profile".into()
    })?;
    ensure(Cpu::portable().isa() == Isa::Portable, || "the portable cpu is not portable".into())?;
    let tiers: Vec<Isa> = Cpu::available().iter().map(Cpu::isa).collect();
    ensure(tiers == Isa::available(), || format!("the available cpus are {tiers:?}"))?;
    for isa in Isa::ALL {
        ensure(Isa::from_name(isa.name()) == Some(isa) && format!("{isa}") == isa.name(), || {
            format!("isa {} does not round-trip its name", isa.name())
        })?;
        let made = Cpu::new(isa, CacheProfile::detect()).is_ok();
        let switched = detected.with_isa(isa).is_ok_and(|cpu| cpu.isa() == isa);
        ensure(made == isa.is_supported() && switched == isa.is_supported(), || {
            format!("a cpu on {} is made {made} and switched {switched}", isa.name())
        })?;
    }
    for unknown in ["", "PORTABLE", "x86_64-avx99"] {
        ensure(Isa::from_name(unknown).is_none() && CacheProfile::from_name(unknown).is_none(), || {
            format!("unknown name {unknown:?} was parsed")
        })?;
    }
    for preset in CacheProfile::PRESETS {
        ensure(
            CacheProfile::from_name(preset.name) == Some(preset) && format!("{preset}") == preset.name,
            || format!("cache profile {} does not round-trip its name", preset.name),
        )?;
    }
    let base = CacheProfile::detect();
    let too_big = CacheProfile::PROFILE_BYTES_MAX * 2;
    let invalid = [
        CacheProfile { fft_l1_bytes: 1000, ..base },
        CacheProfile { fft_l1_bytes: too_big, ..base },
        CacheProfile { fft_fused64_tile_bytes: 128, ..base },
        CacheProfile { fft_fused64_tile_bytes: too_big, ..base },
        CacheProfile { fft_pow2_fused64_slice_bytes: 0, ..base },
        CacheProfile { fft_pow2_fused64_slice_bytes: 300, ..base },
        CacheProfile { fft_slice_elems: 8, ..base },
        CacheProfile { fft_slice_elems: 1000, ..base },
        CacheProfile { claim_tile_bytes: 512, ..base },
        CacheProfile { sumcheck_fused_tile_bytes: 0, ..base },
        CacheProfile { merkle_leaf_tile_bytes_max: 8, ..base },
    ];
    for profile in invalid {
        let accepted = Cpu::new(Isa::Portable, profile).is_ok() || detected.with_profile(profile).is_ok();
        ensure(!profile.is_valid() && !accepted, || format!("an invalid profile is accepted: {profile:?}"))?;
    }
    for profile in sim_profiles() {
        let kept = detected.with_profile(profile).is_ok_and(|cpu| cpu.profile() == profile);
        ensure(kept, || format!("the profile {} is not kept", profile.name))?;
    }
    Ok(())
}

pub fn on_every_cpu(check: impl Fn(&Cpu) -> Result<(), String>) -> Result<(), String> {
    let cpus = every_tier();
    assert!(!cpus.is_empty());
    for cpu in &cpus {
        check(cpu).map_err(|detail| format!("{detail} [cpu {}]", describe(cpu)))?;
    }
    Ok(())
}

fn combinations(isas: &[Isa], profiles: &[CacheProfile]) -> Vec<Combination> {
    assert!(!isas.is_empty() && !profiles.is_empty());
    let all: Vec<Combination> =
        isas.iter().flat_map(|&isa| profiles.iter().map(move |&profile| (isa, profile))).collect();
    assert_eq!(all.len(), isas.len() * profiles.len());
    all
}

fn sampled_positions(prng: &mut Prng, count: usize, len: usize) -> Vec<usize> {
    assert!(count >= 1 && count <= len);
    let mut positions: Vec<usize> =
        [0, 1, count - 1, count, len - 2, len - 1].into_iter().filter(|&index| index < len).collect();
    for _ in 0..6 {
        positions.push(prng.below(len));
    }
    assert!(positions.iter().all(|&index| index < len));
    positions
}

fn encodings_agree<F: RsField>(
    prng: &mut Prng,
    combinations: &[Combination],
    count: usize,
    len: usize,
    serial: bool,
) -> Result<(), String> {
    let coefficients: Vec<F> = uniforms(prng, count);
    let parts = [&coefficients[..count / 3], &coefficients[count / 3..]];
    let positions = sampled_positions(prng, count, len);
    let (first_isa, first_profile) = combinations[0];
    let reference = kernels::encode_parts(first_isa, first_profile, &parts, len);
    for &index in &positions {
        ensure(reference[index] == horner(&coefficients, F::point(index)), || {
            format!("{}: an encoding of {count} into {len} at {index}", F::NAME)
        })?;
    }
    for &(isa, profile) in combinations {
        let show = || format!("{}: count {count}, len {len} on {} ({})", F::NAME, isa.name(), profile.name);
        let codeword = kernels::encode_parts(isa, profile, &parts, len);
        ensure(codeword == reference, || format!("an encoding differs, {}", show()))?;
        if serial {
            let alone =
                zo0k::parallel::with_single_thread(|| kernels::encode_parts(isa, profile, &parts, len));
            ensure(alone == reference, || format!("a serial encoding differs, {}", show()))?;
        }
    }
    Ok(())
}

fn batches_agree<F: RsField>(
    prng: &mut Prng,
    combinations: &[Combination],
    rows_count: usize,
    count: usize,
    len: usize,
) -> Result<(), String> {
    assert!(rows_count >= 2 && count <= len);
    let rows: Vec<Vec<F>> = (0..rows_count).map(|_| uniforms(prng, count)).collect();
    let parts: Vec<[&[F]; 2]> = rows.iter().map(|row| [&row[..count / 2], &row[count / 2..]]).collect();
    let positions = sampled_positions(prng, count, len);
    let (first_isa, first_profile) = combinations[0];
    let reference = kernels::encode_batch(first_isa, first_profile, &parts, len);
    for (row_index, (row, codeword)) in rows.iter().zip(&reference).enumerate() {
        let checked = if row_index == 0 { &positions[..] } else { &positions[..2] };
        for &index in checked {
            ensure(codeword[index] == horner(row, F::point(index)), || {
                format!("{}: a batch of {rows_count} x {count} into {len} at {index}", F::NAME)
            })?;
        }
    }
    for &(isa, profile) in combinations {
        let encoded = kernels::encode_batch(isa, profile, &parts, len);
        ensure(encoded == reference, || {
            format!(
                "{}: a batch of {rows_count} x {count} into {len} differs on {} ({})",
                F::NAME,
                isa.name(),
                profile.name
            )
        })?;
    }
    Ok(())
}

fn transposed_queries<F: RsField>(prng: &mut Prng, len: usize, dense: bool) -> Vec<(usize, F)> {
    assert!(len.is_power_of_two() && len >= 4096);
    let cosets: Vec<usize> = (0..3).map(|_| prng.below(1 << 10)).collect();
    let mut queries: Vec<(usize, F)> =
        (0..TRANSPOSED_QUERIES).map(|_| (prng.pick(&cosets) * len + prng.below(len), scalar(prng))).collect();
    if dense {
        let block = cosets[0] * len + 1024 * prng.below(len / 1024);
        queries.extend((0..TRANSPOSED_DENSE_QUERIES).map(|_| (block + prng.below(1024), uniform(prng))));
    }
    assert!(queries.len() >= TRANSPOSED_QUERIES);
    queries
}

fn transposed_agree<F: RsField>(
    prng: &mut Prng,
    combinations: &[Combination],
    len: usize,
    dense: bool,
) -> Result<(), String> {
    let queries: Vec<(usize, F)> = transposed_queries(prng, len, dense);
    let base: Vec<F> = uniforms(prng, len);
    let mut expected = base.clone();
    for &(position, scale) in &queries {
        let point = F::point(position);
        let mut power = scale;
        for entry in &mut expected {
            *entry += power;
            power *= point;
        }
    }
    for &(isa, profile) in combinations {
        let mut values = base.clone();
        kernels::add_transposed_queries(isa, profile, &mut values, &queries);
        ensure(values == expected, || {
            format!(
                "{}: {} transposed queries of {len} on {} ({})",
                F::NAME,
                queries.len(),
                isa.name(),
                profile.name
            )
        })?;
    }
    assert_eq!(expected.len(), len);
    Ok(())
}

fn carryless_tiers() -> Vec<Isa> {
    let mut tiers: Vec<Isa> =
        Isa::available().iter().copied().filter(|isa| isa.has_carryless_mul()).collect();
    if tiers.is_empty() {
        tiers.push(Isa::detect());
    }
    assert!(!tiers.is_empty() && tiers.iter().all(|isa| isa.is_supported()));
    tiers
}

fn transposed<F: RsField>(prng: &mut Prng) -> Result<(), String> {
    let tiers = [&[Isa::Portable][..], &carryless_tiers()[..]].concat();
    let all = combinations(&tiers, &small_profiles());
    let (len, dense) = (prng.pick(&[TRANSPOSED_LEN / 2, TRANSPOSED_LEN]), prng.chance(50));
    assert!(len.is_power_of_two() && len >= SMALL_ELEMS);
    assert!(all.len() >= 2 * small_profiles().len());
    transposed_agree::<F>(prng, &all, len, dense)
}

fn every_tier_for_field<F: RsField>() -> Result<(), String> {
    let mut prng = Prng::new(0x5eed_0031);
    let all = combinations(Isa::available(), &small_profiles());
    let n = SMALL_ELEMS;
    assert!(n.is_power_of_two() && n >= 1 << 12);
    encodings_agree::<F>(&mut prng, &all, n, n, true)?;
    encodings_agree::<F>(&mut prng, &all, n / 2 + 19, n + 73, false)?;
    encodings_agree::<F>(&mut prng, &all, n / 2, 2 * n + n / 8 + 5, true)?;
    batches_agree::<F>(&mut prng, &all, 8, n, 2 * n + n / 2 + n / 8 + 19)?;
    batches_agree::<F>(&mut prng, &all, 8, n + 19, 2 * n + n / 2 + 73)?;
    batches_agree::<F>(&mut prng, &all, 16, n / 4 + 7, n + n / 4 + 9)?;
    batches_agree::<F>(&mut prng, &all, 16, n / 8 + 7, n + n / 8 + 9)?;
    transposed_agree::<F>(&mut prng, &all, TRANSPOSED_LEN, false)?;
    transposed_agree::<F>(&mut prng, &all, TRANSPOSED_LEN / 2, true)
}

fn every_preset_for_field<F: RsField>() -> Result<(), String> {
    let mut prng = Prng::new(0x5eed_0032);
    let all = combinations(&carryless_tiers(), &CacheProfile::PRESETS);
    let full = LARGE_BYTES / F::BYTES;
    let threads = zo0k::parallel::threads();
    assert!(full.is_power_of_two() && full >= 1 << 17);
    encodings_agree::<F>(&mut prng, &all, full, full, true)?;
    encodings_agree::<F>(&mut prng, &all, full / 2 + 19, full + 73, false)?;
    encodings_agree::<F>(&mut prng, &all, full / 2, 2 * full + full / 8 + 5, true)?;
    batches_agree::<F>(&mut prng, &all, threads.div_ceil(2).max(2), full / 2, 2 * full - full / 8 + 19)?;
    batches_agree::<F>(&mut prng, &all, threads.max(2), full / 16 + 7, full / 4)?;
    transposed_agree::<F>(&mut prng, &all, TRANSPOSED_LEN, false)?;
    transposed_agree::<F>(&mut prng, &all, TRANSPOSED_LEN / 2, true)
}

fn architecture(isa: Isa) -> &'static str {
    let name = isa.name();
    let prefix = name.split('-').next().unwrap_or(name);
    assert!(!prefix.is_empty() && name.starts_with(prefix));
    prefix
}

fn tier_order() -> Result<(), String> {
    for isa in Isa::ALL {
        let family: Vec<Isa> =
            Isa::ALL.into_iter().filter(|other| architecture(*other) == architecture(isa)).collect();
        let supported = family.iter().filter(|tier| tier.is_supported()).count();
        assert!(family.contains(&isa) && supported <= family.len());
        ensure(family[..supported].iter().all(|tier| tier.is_supported()), || {
            format!("the supported tiers of {} are not a prefix of {family:?}", architecture(isa))
        })?;
    }
    ensure(Isa::available().last() == Some(&Isa::detect()), || {
        format!("the detected tier {} is not the last of {:?}", Isa::detect().name(), Isa::available())
    })
}

pub fn tiers_and_profiles() -> Result<(), String> {
    ensure(Isa::available().first() == Some(&Isa::Portable), || "portable is not the first tier".into())?;
    ensure(Isa::available().contains(&Isa::detect()), || "the detected tier is not available".into())?;
    ensure(Isa::ALL.iter().all(|isa| isa.is_supported() == Isa::available().contains(isa)), || {
        "the available tiers differ from the supported ones".into()
    })?;
    tier_order()?;
    ensure(CacheProfile::PRESETS.contains(&CacheProfile::detect()), || {
        "the detected cache profile is not a preset".into()
    })?;
    cpu_values()?;
    every_tier_for_field::<Gf2_256>()?;
    every_tier_for_field::<Gf2_128>()?;
    every_preset_for_field::<Gf2_256>()?;
    every_preset_for_field::<Gf2_128>()
}

fn serial_batch_agrees<F: RsField>(prng: &mut Prng, shape: (usize, usize, usize)) -> Result<(), String> {
    let (rows_count, count, len) = shape;
    assert!(rows_count >= 1 && count >= 2 && count <= len);
    let rows: Vec<Vec<F>> = (0..rows_count).map(|_| uniforms(prng, count)).collect();
    let parts: Vec<[&[F]; 2]> = rows.iter().map(|row| [&row[..count / 2], &row[count / 2..]]).collect();
    let positions = sampled_positions(prng, count, len);
    for profile in small_profiles() {
        let portable: Vec<Vec<F>> =
            parts.iter().map(|row| kernels::encode_parts(Isa::Portable, profile, row, len)).collect();
        for &index in &positions {
            ensure(portable[0][index] == horner(&rows[0], F::point(index)), || {
                format!("{}: a portable encoding of {count} into {len} at {index}", F::NAME)
            })?;
        }
        for &isa in Isa::available() {
            let encoded = zo0k::parallel::with_single_thread(|| {
                assert_eq!(zo0k::parallel::threads(), 1);
                kernels::encode_batch(isa, profile, &parts, len)
            });
            ensure(encoded == portable, || {
                format!(
                    "{}: a batch of {rows_count} x {count} into {len} at one thread differs from the portable encoding on {} ({})",
                    F::NAME,
                    isa.name(),
                    profile.name
                )
            })?;
        }
    }
    Ok(())
}

pub fn serial_batches() -> Result<(), String> {
    let mut prng = Prng::new(0x5eed_0033);
    let n = SMALL_ELEMS;
    let shapes = [(1, n, n), (1, n, 2 * n), (1, n + 1, 2 * n), (5, n, n), (5, n, 2 * n), (5, n + 1, 2 * n)];
    assert!(small_profiles().iter().all(|profile| profile.fft_use_fused64::<Gf2_128>(n)));
    assert!(small_profiles().iter().all(|profile| profile.fft_use_fused64::<Gf2_256>(n)));
    for shape in shapes {
        serial_batch_agrees::<Gf2_256>(&mut prng, shape)?;
        serial_batch_agrees::<Gf2_128>(&mut prng, shape)?;
    }
    Ok(())
}

pub fn butterfly_tails() -> Result<(), String> {
    let mut prng = Prng::new(0x5eed_0034);
    const { assert!(BUTTERFLY_TAIL_LEN_MAX > 4 * kernels::LANES_MAX * 2) };
    for len in 0..=BUTTERFLY_TAIL_LEN_MAX {
        for class in 0..RADIX4_CLASSES {
            let w = if class == 0 { twiddle(&mut prng) } else { nonzero_twiddle(&mut prng) };
            let quad = radix4_twiddles(&mut prng, class);
            butterflies::<Gf2_128>(&mut prng, len, w, quad)?;
            butterflies::<Gf2_256>(&mut prng, len, w, quad)?;
        }
        outer_transposes::<Gf2_128>(&mut prng, len.max(1))?;
        outer_transposes::<Gf2_256>(&mut prng, len.max(1))?;
    }
    Ok(())
}

pub fn keccak_streaming() -> Result<(), String> {
    let mut prng = Prng::new(0x5eed_0035);
    let lens = [0usize, 1, 103, 104, 105, 135, 136, 137, 272, 544, 1089, 4136];
    let splits = [1usize, 7, 136, 272, 500];
    for &len in &lens {
        let input = prng.bytes(len);
        let expected = portable_hash::<Keccak256>(Domain::Transcript, &input);
        let mut whole = Keccak256::new(Domain::Transcript);
        whole.update(&input);
        ensure(whole.finalize() == expected, || format!("keccak streaming whole len {len}"))?;
        for &step in &splits {
            let mut streamed = Keccak256::new(Domain::Transcript);
            for chunk in input.chunks(step) {
                streamed.update(chunk);
            }
            ensure(streamed.finalize() == expected, || {
                format!("keccak streaming len {len} in steps of {step}")
            })?;
        }
    }
    assert!(lens.len() == 12 && splits.len() == 5);
    Ok(())
}

fn r1cs_rounds_for_field<F: Field>(prng: &mut Prng, len: usize) -> Result<(), String> {
    let (a_lo, a_hi): (Vec<F>, Vec<F>) = (uniforms(prng, len), uniforms(prng, len));
    let (b_lo, b_hi): (Vec<F>, Vec<F>) = (uniforms(prng, len), uniforms(prng, len));
    let (c_lo, c_hi): (Vec<F>, Vec<F>) = (uniforms(prng, len), uniforms(prng, len));
    let (e_lo, e_hi): (Vec<F>, Vec<F>) = (uniforms(prng, len), uniforms(prng, len));
    let (mut s_lo, mut s_sl) = (F::ZERO, F::ZERO);
    let mut expected_gen = [F::ZERO; 4];
    for i in 0..len {
        let da = a_hi[i] - a_lo[i];
        let db = b_hi[i] - b_lo[i];
        let r2 = da * db;
        let es = e_hi[i] - e_lo[i];
        s_lo += r2 * e_lo[i];
        s_sl += r2 * es;
        let r0 = a_lo[i] * b_lo[i] - c_lo[i];
        let r_at_1 = a_hi[i] * b_hi[i] - c_hi[i];
        let r1 = r_at_1 - r0 - r2;
        let p0 = r0 * e_lo[i];
        let p3 = r2 * es;
        let p_at_1 = r_at_1 * e_hi[i];
        let p2 = r2 * e_lo[i] + r1 * es;
        expected_gen[0] += p0;
        expected_gen[1] += p_at_1 - p0 - p2 - p3;
        expected_gen[2] += p2;
        expected_gen[3] += p3;
    }
    let expected_first = [F::ZERO, -s_lo, s_lo - s_sl, s_sl];
    for &isa in Isa::available() {
        let got_first = kernels::r1cs_round_first(isa, &a_lo, &a_hi, &b_lo, &b_hi, &e_lo, &e_hi);
        ensure(got_first == expected_first, || label::<F>("r1cs_round_first", len, isa))?;
        let got_gen =
            kernels::r1cs_round_general(isa, &a_lo, &a_hi, &b_lo, &b_hi, &c_lo, &c_hi, &e_lo, &e_hi);
        ensure(got_gen == expected_gen, || label::<F>("r1cs_round_general", len, isa))?;
    }
    assert!(a_lo.len() == len && e_hi.len() == len);
    Ok(())
}

pub fn r1cs_round_kernels() -> Result<(), String> {
    let mut prng = Prng::new(0x5eed_0036);
    let lens: Vec<usize> = (0..=40).chain([63, 64, 65, 161, 769]).collect();
    for &len in &lens {
        r1cs_rounds_for_field::<Gf2_128>(&mut prng, len)?;
        r1cs_rounds_for_field::<Gf2_256>(&mut prng, len)?;
    }
    assert!(lens.len() == 46 && *lens.last().expect("non-empty") == 769);
    Ok(())
}

fn hash_row_slices_for<F: Field, H: Hasher>(prng: &mut Prng) -> Result<(), String> {
    let row_counts = [1usize, 2, 5, 16, 17];
    let counts = [1usize, 7, 8, 9, 15, 25];
    for &num_rows in &row_counts {
        let rows: Vec<Vec<F>> = (0..num_rows).map(|_| uniforms(prng, 64)).collect();
        let prefix = prng.range(1, 13);
        let sub_slices: Vec<&[F]> = rows.iter().map(|row| &row[prefix..]).collect();
        let leaf_offset = prng.range(17, 5000);
        for &count in &counts {
            let slice_start = prng.range(0, 12);
            let mut expected = vec![[0u8; 32]; count];
            for (i, dst) in expected.iter_mut().enumerate() {
                let col = sub_slices.iter().map(|s| s[slice_start + i]);
                *dst = leaf_digest::<H, F>(leaf_offset + i, col);
            }
            let mut scratch = Vec::new();
            let mut got = vec![[0u8; 32]; count];
            for &isa in Isa::available() {
                kernels::hash_row_slices::<H, F, &[F]>(
                    isa,
                    CacheProfile::detect(),
                    &sub_slices,
                    slice_start,
                    leaf_offset,
                    &mut scratch,
                    &mut got,
                );
                ensure(got == expected, || {
                    format!(
                        "{}/{}: hash_row_slices ({num_rows}x{count} off {slice_start}->{leaf_offset}) on {}",
                        F::NAME,
                        H::NAME,
                        isa.name()
                    )
                })?;
            }
        }
    }
    assert!(row_counts.len() == 5 && counts.len() == 6);
    Ok(())
}

fn fused_commit_agrees<F: RsField, H: Hasher>(
    prng: &mut Prng,
    shape: (usize, usize, usize),
    profile: CacheProfile,
) -> Result<(), String> {
    let (rows_count, count, len) = shape;
    assert!(rows_count >= 1 && count >= 2 && count < len);
    let rows: Vec<Vec<F>> = (0..rows_count).map(|_| uniforms(prng, count)).collect();
    let parts: Vec<[&[F]; 2]> = rows.iter().map(|row| [&row[..count / 2], &row[count / 2..]]).collect();
    let cpu = Cpu::new(Isa::detect(), profile).expect("detected isa and valid profile");
    let expected_rows = kernels::encode_batch(cpu.isa(), profile, &parts, len);
    let expected_root = Oracle::commit::<H>(&cpu, expected_rows.clone()).root();
    let (fused_rows, fused_tree) = kernels::encode_and_commit_batch::<F, H, 2>(&cpu, &parts, len);
    ensure(fused_rows == expected_rows && fused_tree.root() == expected_root, || {
        format!("{}/{}: fused commit {rows_count}x{count}->{len} on {}", F::NAME, H::NAME, profile.name)
    })?;
    let (serial_rows, serial_tree) =
        zo0k::parallel::with_single_thread(|| kernels::encode_and_commit_batch::<F, H, 2>(&cpu, &parts, len));
    ensure(serial_rows == expected_rows && serial_tree.root() == expected_root, || {
        format!("{}/{}: serial fused commit {rows_count}x{count}->{len}", F::NAME, H::NAME)
    })
}

pub fn fused_encode_commit_matches_unfused() -> Result<(), String> {
    let mut prng = Prng::new(0x5eed_0037);
    hash_row_slices_for::<Gf2_128, Blake3>(&mut prng)?;
    hash_row_slices_for::<Gf2_128, Keccak256>(&mut prng)?;
    hash_row_slices_for::<Gf2_256, Blake3>(&mut prng)?;
    hash_row_slices_for::<Gf2_256, Keccak256>(&mut prng)?;
    let fused_profile = small_profiles()[0];
    let fused_shapes = [(4, 32768, 65536), (5, 32768 + 73, 65536 + 777), (4, 32768 + 19, 98304 + 13)];
    assert!(fused_profile.fft_use_fused64::<Gf2_128>(32768));
    assert!(fused_profile.fft_use_fused64::<Gf2_256>(32768));
    for shape in fused_shapes {
        fused_commit_agrees::<Gf2_256, Blake3>(&mut prng, shape, fused_profile)?;
        fused_commit_agrees::<Gf2_128, Keccak256>(&mut prng, shape, fused_profile)?;
    }
    let radix8_profile = CacheProfile::APPLE_SILICON;
    assert!(!radix8_profile.fft_use_fused64::<Gf2_256>(32768));
    let radix8_shapes = [(4, 4096, 8192), (5, 4096 + 37, 12288 + 519), (16, 32768 + 17, 65536 + 777)];
    for shape in radix8_shapes {
        fused_commit_agrees::<Gf2_256, Blake3>(&mut prng, shape, radix8_profile)?;
        if shape.0 <= 5 {
            fused_commit_agrees::<Gf2_128, Keccak256>(&mut prng, shape, radix8_profile)?;
        }
    }
    Ok(())
}
