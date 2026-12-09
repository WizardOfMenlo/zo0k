use crate::algebra::horner;
use crate::fields::{special, uniform, uniforms};
use crate::prng::Prng;
use crate::report::{Ctx, Failure, ensure};
use zo0k::arch::{CacheProfile, Isa, kernels};
use zo0k::hash::{Digest, Domain};
use zo0k::merkle::leaf_digest;
use zo0k::{Blake3, Cpu, Field, Gf2_128, Gf2_256, Hasher, Keccak256, RsField};

const KERNEL_LEN_MAX: usize = 150;
const HASH_INPUT_LEN_MAX: usize = 2200;
const POW_COUNT_MAX: usize = 96;
const POW_BITS_MAX: usize = 7;
const LARGE_BYTES: usize = 4 << 20;
const SMALL_ELEMS: usize = 1 << 12;
const TRANSPOSED_LEN: usize = 1 << 13;
const TRANSPOSED_QUERIES: usize = 40;
const TRANSPOSED_DENSE_QUERIES: usize = 140;

fn kernel_len(prng: &mut Prng) -> usize {
    let len = match prng.below(4) {
        0 => prng.range(0, 9),
        1 => prng.pick(&[8usize, 16, 32, 64, 128]) + prng.range(0, 2) - 1,
        _ => prng.range(0, KERNEL_LEN_MAX),
    };
    assert!(len <= KERNEL_LEN_MAX);
    len
}

fn scalar<F: Field>(prng: &mut Prng) -> F {
    if prng.chance(30) { special(prng) } else { uniform(prng) }
}

fn label<F: Field>(kernel: &str, len: usize, isa: Isa) -> String {
    assert!(!kernel.is_empty());
    format!("{}: {kernel} of {len} differs from the scalar reference on {}", F::NAME, isa.name())
}

fn reductions<F: Field>(prng: &mut Prng) -> Result<(), String> {
    let len = kernel_len(prng);
    let (a, b): (Vec<F>, Vec<F>) = (uniforms(prng, len), uniforms(prng, len));
    let (c, d): (Vec<F>, Vec<F>) = (uniforms(prng, len), uniforms(prng, len));
    let x: F = scalar(prng);
    let mut dot = F::ZERO;
    let (mut constant, mut quadratic) = (F::ZERO, F::ZERO);
    for i in 0..len {
        dot += a[i] * b[i];
        constant += a[i] * c[i];
        quadratic += (b[i] - a[i]) * (d[i] - c[i]);
    }
    let evaluation = horner(&a, x);
    for &isa in Isa::available() {
        ensure(kernels::inner_product(isa, &a, &b) == dot, || label::<F>("inner_product", len, isa))?;
        ensure(kernels::round_coefficients(isa, &a, &b, &c, &d) == (constant, quadratic), || {
            label::<F>("round_coefficients", len, isa)
        })?;
        ensure(kernels::eval_horner(isa, &a, x) == evaluation, || label::<F>("eval_horner", len, isa))?;
    }
    Ok(())
}

fn updates<F: Field>(prng: &mut Prng) -> Result<(), String> {
    let len = kernel_len(prng);
    let (a, b): (Vec<F>, Vec<F>) = (uniforms(prng, len), uniforms(prng, len));
    let (x, s): (F, F) = (scalar(prng), scalar(prng));
    let folded: Vec<F> = a.iter().zip(&b).map(|(&l, &h)| l + (h - l) * x).collect();
    let scaled: Vec<F> = a.iter().map(|&l| l * x).collect();
    let kept: Vec<F> = a.iter().zip(&scaled).map(|(&l, &h)| l - h).collect();
    let added: Vec<F> = a.iter().zip(&b).map(|(&l, &h)| l + h * s).collect();
    let summed: Vec<F> = a.iter().zip(&b).map(|(&l, &h)| l + h).collect();
    let mut power = s;
    let mut powers = a.clone();
    for entry in &mut powers {
        *entry += power;
        power *= x;
    }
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

fn hash_input_len(prng: &mut Prng) -> usize {
    let len = match prng.below(4) {
        0 => prng.range(0, 70),
        1 => prng.pick(&[64usize, 136, 1024, 2048]) + prng.range(0, 2) - 1,
        _ => prng.range(0, 400),
    };
    assert!(len <= HASH_INPUT_LEN_MAX);
    len
}

fn nodes_and_batches<H: Hasher>(prng: &mut Prng) -> Result<(), String> {
    let children: Vec<Digest> = (0..prng.range(1, 41)).map(|_| prng.seed_bytes()).collect();
    let parents: Vec<Digest> =
        children.chunks(2).map(|pair| H::hash(Domain::MerkleNode, pair.as_flattened())).collect();
    let domain = prng.pick(&[Domain::MerkleLeaf, Domain::MerkleNode, Domain::Transcript, Domain::Challenge]);
    let (input_len, count) = (hash_input_len(prng), prng.range(1, 21));
    let inputs = prng.bytes(input_len * count);
    let digests: Vec<Digest> = (0..count)
        .map(|index| H::hash(domain, &inputs[index * input_len..(index + 1) * input_len]))
        .collect();
    let long_len = prng.range(0, HASH_INPUT_LEN_MAX) * prng.range(1, 4);
    let long = prng.bytes(long_len);
    let long_digest = H::hash(domain, &long);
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

fn leaves<H: Hasher, F: Field>(prng: &mut Prng) -> Result<(), String> {
    let (rows_count, len) = (prng.range(1, 9), prng.range(1, 60));
    let rows: Vec<Vec<F>> = (0..rows_count).map(|_| uniforms(prng, len)).collect();
    let start = prng.below(len);
    let count = prng.range(0, len - start);
    let profile = prng.pick(&CacheProfile::PRESETS);
    let expected: Vec<Digest> = (start..start + count)
        .map(|position| leaf_digest::<H, F>(position, rows.iter().map(|row| row[position])))
        .collect();
    for &isa in Isa::available() {
        let mut out = vec![[0u8; 32]; count];
        let mut scratch = Vec::new();
        kernels::hash_rows::<H, F>(isa, profile, &rows, start, &mut scratch, &mut out);
        ensure(out == expected, || {
            format!(
                "{} leaves of {rows_count} {} rows, {count} from {start}, on {}",
                H::NAME,
                F::NAME,
                isa.name()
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
    let digest = H::hash(Domain::ProofOfWork, &input);
    let bits = u64::from_be_bytes(digest[..8].try_into().expect("eight bytes")).leading_zeros();
    assert!(bits <= 64);
    bits
}

fn work<H: Hasher>(prng: &mut Prng) -> Result<(), String> {
    let seed = prng.seed_bytes();
    let start = if prng.chance(20) { u64::MAX - POW_COUNT_MAX as u64 } else { prng.next_u64() >> 1 };
    let (count, bits) = (prng.range(0, POW_COUNT_MAX), prng.below(POW_BITS_MAX + 1) as u32);
    let scores: Vec<u32> = (0..count as u64).map(|offset| work_bits::<H>(&seed, start + offset)).collect();
    let expected = scores.iter().position(|&score| score >= bits).map(|offset| start + offset as u64);
    for &isa in Isa::available() {
        let show = || format!("{} on {}", H::NAME, isa.name());
        let found = kernels::find_pow_nonce::<H>(isa, &seed, bits, start, count);
        ensure(found == expected, || {
            format!("the first nonce of {bits} bits among {count} from {start:#x}, {}", show())
        })?;
        if let Some(&score) = scores.first() {
            ensure(kernels::pow_bits::<H>(isa, &seed, start) == score, || {
                format!("the work of nonce {start:#x}, {}", show())
            })?;
        }
    }
    Ok(())
}

fn per_field<F: RsField>(ctx: &mut Ctx) -> Result<(), Failure> {
    ctx.check("isa_reduction_kernels", reductions::<F>)?;
    ctx.check("isa_update_kernels", updates::<F>)?;
    ctx.check("isa_four_way_kernel", four_way::<F>)?;
    ctx.check("isa_reed_solomon", codes::<F>)?;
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
    ctx.check("isa_hash_batches_blake3", nodes_and_batches::<Blake3>)?;
    ctx.check("isa_hash_batches_keccak256", nodes_and_batches::<Keccak256>)?;
    ctx.check("isa_proof_of_work_blake3", work::<Blake3>)?;
    ctx.check("isa_proof_of_work_keccak256", work::<Keccak256>)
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
    let all = combinations(&[Isa::detect()], &CacheProfile::PRESETS);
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

pub fn tiers_and_profiles() -> Result<(), String> {
    ensure(Isa::available().first() == Some(&Isa::Portable), || "portable is not the first tier".into())?;
    ensure(Isa::available().contains(&Isa::detect()), || "the detected tier is not available".into())?;
    ensure(Isa::ALL.iter().all(|isa| isa.is_supported() == Isa::available().contains(isa)), || {
        "the available tiers differ from the supported ones".into()
    })?;
    ensure(CacheProfile::PRESETS.contains(&CacheProfile::detect()), || {
        "the detected cache profile is not a preset".into()
    })?;
    cpu_values()?;
    every_tier_for_field::<Gf2_256>()?;
    every_tier_for_field::<Gf2_128>()?;
    every_preset_for_field::<Gf2_256>()?;
    every_preset_for_field::<Gf2_128>()
}
