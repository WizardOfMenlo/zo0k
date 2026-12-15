use crate::fields::{from_limbs, limbs, uniform};
use crate::prng::Prng;
use crate::report::{SKIP_WITHOUT_GUARD_PAGES, ensure, run_self, skip};
use std::fmt::{self, Arguments, Display, Formatter};
use std::hint::black_box;
use std::process::{ExitCode, ExitStatus};
use zo0k::arch::{CacheProfile, Isa, kernels};
use zo0k::field::BinaryField;
use zo0k::hash::{Digest, Domain};
use zo0k::{Blake3, Gf2_128, Gf2_256, Hasher, Keccak256, RsField, blake3};

const LEN_MAX: usize = 49;
const LONG_LENS: [usize; 3] = [65, 161, 769];
const REGION_BYTES: usize = 512 << 10;
const REGIONS: usize = 69;
const ROWS_COUNTS: [usize; 8] = [1, 2, 3, 6, 16, 33, 64, 67];
const BATCH_INPUT_LENS_BYTES: [usize; 14] = [0, 1, 8, 40, 64, 65, 72, 104, 105, 137, 240, 241, 1025, 1032];
const LONG_INPUT_LENS_BYTES: [usize; 10] = [63, 64, 65, 136, 137, 1023, 1025, 4097, 8193, 17409];
const WIDE_BATCH_INPUT_LENS_BYTES: [usize; 7] = [2048, 2056, 4096, 4104, 5121, 8192, 8193];
const WIDE_BATCH_COUNTS: [usize; 5] = [16, 24, 28, 31, 32];
const CHUNK_COUNTS: [usize; 4] = [4, 8, 12, 17];
const POSITIONS: usize = 1 << 20;
const QUERIES_MAX: usize = 3;
const POW_BITS_SOME: u32 = 3;
const POW_WIDE_START_MIN: u64 = 1 << 32;
const POW_NARROW_SHIFT_BITS: u32 = 33;
const CHILD_SEED: u64 = 0x5eed_0401;
const DONE_LABEL: &str = "guard done ";

#[cfg(all(
    any(target_os = "linux", target_os = "macos"),
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod os {
    use std::ffi::{c_int, c_void};
    use std::os::unix::process::ExitStatusExt;
    use std::process::ExitStatus;

    pub const SUPPORTED: bool = true;
    const TRAP_EXIT_CODE: c_int = 86;
    const PROTECTION_NONE: c_int = 0;
    const PROTECTION_READ_WRITE: c_int = 3;
    const MAP_PRIVATE_ANONYMOUS: c_int = if cfg!(target_os = "linux") { 0x22 } else { 0x1002 };
    const MAP_FAILED: usize = usize::MAX;
    const SIGNAL_BUS: c_int = if cfg!(target_os = "linux") { 7 } else { 10 };
    const SIGNAL_SEGV: c_int = 11;
    const SIGNAL_ERROR: usize = usize::MAX;
    const PAGE_BYTES_MIN: usize = 4096;

    unsafe extern "C" {
        fn mmap(
            address: *mut c_void,
            len_bytes: usize,
            protection: c_int,
            flags: c_int,
            file: c_int,
            offset: i64,
        ) -> *mut c_void;
        fn mprotect(address: *mut c_void, len_bytes: usize, protection: c_int) -> c_int;
        fn signal(number: c_int, handler: extern "C" fn(c_int)) -> usize;
        fn _exit(code: c_int) -> !;
    }

    extern "C" fn exit_on_fault(_number: c_int) {
        unsafe { _exit(TRAP_EXIT_CODE) }
    }

    pub fn map_guarded(data_len_bytes: usize, guard_len_bytes: usize) -> Option<*mut u8> {
        assert!(data_len_bytes > 0 && data_len_bytes.is_multiple_of(guard_len_bytes));
        let len_bytes = data_len_bytes + 2 * guard_len_bytes;
        let (protection, flags) = (PROTECTION_READ_WRITE, MAP_PRIVATE_ANONYMOUS);
        let base = unsafe { mmap(std::ptr::null_mut(), len_bytes, protection, flags, -1, 0) };
        if base.is_null() || base as usize == MAP_FAILED {
            return None;
        }
        let data = unsafe { base.cast::<u8>().add(guard_len_bytes) };
        let above = unsafe { data.add(data_len_bytes) };
        assert!((data as usize).is_multiple_of(PAGE_BYTES_MIN));
        let guarded = [base.cast::<u8>(), above]
            .map(|guard| unsafe { mprotect(guard.cast(), guard_len_bytes, PROTECTION_NONE) } == 0);
        (guarded == [true, true]).then_some(data)
    }

    pub fn exit_on_faults() -> bool {
        let handled =
            [SIGNAL_SEGV, SIGNAL_BUS].map(|number| unsafe { signal(number, exit_on_fault) } != SIGNAL_ERROR);
        assert_eq!(handled.len(), 2);
        handled.into_iter().all(|installed| installed)
    }

    pub fn trapped(status: &ExitStatus) -> bool {
        let by_signal = matches!(status.signal(), Some(SIGNAL_SEGV | SIGNAL_BUS));
        assert!(!(by_signal && status.code().is_some()));
        by_signal || status.code() == Some(TRAP_EXIT_CODE)
    }
}

#[cfg(not(all(
    any(target_os = "linux", target_os = "macos"),
    any(target_arch = "x86_64", target_arch = "aarch64")
)))]
mod os {
    pub const SUPPORTED: bool = false;

    pub fn map_guarded(_data_len_bytes: usize, _guard_len_bytes: usize) -> Option<*mut u8> {
        None
    }

    pub fn exit_on_faults() -> bool {
        false
    }

    pub fn trapped(_status: &std::process::ExitStatus) -> bool {
        false
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    Start,
    End,
}

impl Side {
    const ALL: [Self; 2] = [Self::End, Self::Start];
}

impl Display for Side {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Start => "starting at a guard",
            Self::End => "ending at a guard",
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Trap(Side),
    Kernels,
}

impl Stage {
    const ALL: [Self; 3] = [Self::Trap(Side::Start), Self::Trap(Side::End), Self::Kernels];

    const fn name(self) -> &'static str {
        match self {
            Self::Trap(Side::Start) => "trap-start",
            Self::Trap(Side::End) => "trap-end",
            Self::Kernels => "kernels",
        }
    }

    pub fn from_name(name: &str) -> Result<Self, String> {
        let found = Self::ALL.into_iter().find(|stage| stage.name() == name);
        assert!(found.is_none_or(|stage| stage.name() == name));
        found.ok_or_else(|| format!("unknown guard stage {name:?}"))
    }
}

#[allow(clippy::missing_safety_doc)]
unsafe trait Plain: Copy {}

unsafe impl Plain for u8 {}
unsafe impl Plain for Digest {}
unsafe impl Plain for Gf2_128 {}
unsafe impl Plain for Gf2_256 {}
unsafe impl<F: Plain> Plain for (usize, F) {}

struct Region {
    data: *mut u8,
    side: Side,
}

impl Region {
    fn new(prng: &mut Prng) -> Option<Self> {
        let data = os::map_guarded(REGION_BYTES, REGION_BYTES)?;
        let mut region = Self { data, side: Side::End };
        let bytes = region.slice::<u8>(REGION_BYTES);
        assert_eq!(bytes.len(), REGION_BYTES);
        for word in bytes.as_chunks_mut::<8>().0 {
            *word = prng.next_u64().to_le_bytes();
        }
        Some(region)
    }

    fn place<T>(&mut self, len: usize) -> *mut T {
        let len_bytes = len * size_of::<T>();
        assert!(len_bytes <= REGION_BYTES);
        let offset_bytes = match self.side {
            Side::Start => 0,
            Side::End => REGION_BYTES - len_bytes,
        };
        let first = unsafe { self.data.add(offset_bytes) }.cast::<T>();
        assert!(first.is_aligned());
        first
    }

    fn slice<T: Plain>(&mut self, len: usize) -> &mut [T] {
        let first = self.place::<T>(len);
        assert!(!first.is_null());
        unsafe { std::slice::from_raw_parts_mut(first, len) }
    }
}

fn rows<'a, F: Plain>(headers: &'a mut Region, data: &'a mut [Region], len: usize) -> &'a [Vec<F>] {
    assert!(!data.is_empty());
    let first = headers.place::<Vec<F>>(data.len());
    for (index, region) in data.iter_mut().enumerate() {
        let row = region.slice::<F>(len);
        unsafe { first.add(index).write(Vec::from_raw_parts(row.as_mut_ptr(), len, len)) };
    }
    unsafe { std::slice::from_raw_parts(first, data.len()) }
}

struct Run {
    regions: [Region; REGIONS],
    side: Side,
    prng: Prng,
    scratch: Vec<u8>,
    calls: usize,
}

impl Run {
    fn place(&mut self, side: Side) {
        self.side = side;
        for region in &mut self.regions {
            region.side = side;
        }
        assert!(self.regions.iter().all(|region| region.side == self.side));
    }
}

fn announce(calls: &mut usize, label: Arguments) {
    *calls += 1;
    println!("{label}");
}

fn reductions<F: RsField + Plain>(run: &mut Run, isa: Isa, len: usize) {
    let Run { regions, side, prng, calls, .. } = run;
    let [a, b, c, d, e, f, g, h, ..] = regions;
    let (a, b, c, d) = (a.slice::<F>(len), b.slice::<F>(len), c.slice::<F>(len), d.slice::<F>(len));
    let (e, f, g, h) = (e.slice::<F>(len), f.slice::<F>(len), g.slice::<F>(len), h.slice::<F>(len));
    let x: F = uniform(prng);
    let narrow: F = from_limbs(limbs(x).0, 0);
    let shape = format!("{len} {} elements {side}", F::NAME);
    let mut say = |kernel: &str| announce(calls, format_args!("{kernel} of {shape} on {isa}"));
    say("inner_product");
    black_box(kernels::inner_product(isa, a, b));
    say("round_coefficients");
    black_box(kernels::round_coefficients(isa, a, b, c, d));
    say("r1cs_round_first");
    black_box(kernels::r1cs_round_first(isa, a, b, c, d, e, f));
    say("r1cs_round_general");
    black_box(kernels::r1cs_round_general(isa, a, b, c, d, e, f, g, h));
    say("eval_horner");
    black_box(kernels::eval_horner(isa, a, x));
    black_box(kernels::eval_horner(isa, a, narrow));
    say("evaluate_at");
    black_box(kernels::evaluate_at(isa, a, prng.below(POSITIONS)));
    assert!(a.len() == len && h.len() == len);
    assert_eq!(limbs(narrow), (limbs(x).0, 0));
}

fn updates<F: RsField + Plain>(run: &mut Run, isa: Isa, len: usize) {
    let Run { regions, side, prng, calls, .. } = run;
    let [a, b, c, d, e, ..] = regions;
    let (a, b, c) = (a.slice::<F>(len), b.slice::<F>(len), c.slice::<F>(len));
    let (d, e) = (d.slice::<F>(len), e.slice::<F>(len));
    let (x, s): (F, F) = (uniform(prng), uniform(prng));
    let narrow: F = from_limbs(limbs(x).0, 0);
    let shape = format!("{len} {} elements {side}", F::NAME);
    let mut say = |kernel: &str| announce(calls, format_args!("{kernel} of {shape} on {isa}"));
    say("fold_slice");
    kernels::fold_slice(isa, a, b, x);
    say("eq_extend");
    kernels::eq_extend(isa, a, b, x);
    say("add_scaled_slice");
    kernels::add_scaled_slice(isa, a, b, s);
    kernels::add_scaled_slice(isa, a, b, narrow);
    say("add_scaled_4_slice");
    kernels::add_scaled_4_slice(isa, a, [&*b, &*c, &*d, &*e], [x, s, x, s]);
    say("scale_slice");
    kernels::scale_slice(isa, a, x);
    say("scale_to");
    kernels::scale_to(isa, a, b, x);
    say("add_powers_slice");
    kernels::add_powers_slice(isa, a, x, s);
    kernels::add_powers_slice(isa, a, narrow, s);
    say("add_powers_next");
    black_box(kernels::add_powers_next(isa, a, x, s));
    black_box(kernels::add_powers_next(isa, a, narrow, s));
    say("xor_slice");
    kernels::xor_slice(isa, a, b);
    black_box((&*a, &*b));
    assert!(a.len() == len && e.len() == len);
}

fn butterflies<F: RsField + BinaryField + Plain>(run: &mut Run, isa: Isa, len: usize) {
    let Run { regions, side, prng, calls, .. } = run;
    let [a, b, c, d, e, ..] = regions;
    let (a, b) = (a.slice::<F>(len), b.slice::<F>(len));
    let (c, d) = (c.slice::<F>(len), d.slice::<F>(len));
    let outer = e.slice::<F>(len - len % 8);
    let w: [u128; 4] = std::array::from_fn(|_| limbs(uniform::<Gf2_128>(prng)).0 | 1);
    let shape = format!("{len} {} elements {side}", F::NAME);
    let mut say = |kernel: &str| announce(calls, format_args!("{kernel} of {shape} on {isa}"));
    say("butterfly_slice");
    kernels::butterfly_slice(isa, a, b, w[0]);
    say("transpose_butterfly_slice");
    kernels::transpose_butterfly_slice(isa, a, b, w[0]);
    say("transpose_from_low");
    kernels::transpose_from_low(isa, a, b, w[0]);
    say("transpose_from_high");
    kernels::transpose_from_high(isa, a, b, w[0]);
    say("butterfly_radix4");
    kernels::butterfly_radix4(isa, [&mut *a, &mut *b, &mut *c, &mut *d], [w[0], w[1], w[2]]);
    kernels::butterfly_radix4(isa, [&mut *a, &mut *b, &mut *c, &mut *d], [0, 0, w[2]]);
    if !outer.is_empty() {
        say("transpose_radix8_outer");
        let (w2, p4) = ([w[1], w[2]], w[3] ^ 1);
        let w1 = [w[0], w[0] ^ w2[0] ^ w2[1], w[0] ^ p4, w[0] ^ w2[0] ^ w2[1] ^ p4];
        kernels::transpose_radix8_outer(isa, outer, w[3], w2, w1);
    }
    black_box((&*a, &*d, &*outer));
    assert!(a.len() == len && d.len() == len && outer.len().is_multiple_of(8));
}

fn codes<F: RsField + Plain>(run: &mut Run, isa: Isa, len: usize) {
    let Run { regions, side, prng, calls, .. } = run;
    let [a, b, c, d, e, f, g, h, ..] = regions;
    let profile = CacheProfile::PRESETS[len % CacheProfile::PRESETS.len()];
    let (low, high, wide) = (len / 2, len - len / 2, 2 * len + 3);
    let shape = format!("{len} {} elements {side}", F::NAME);
    let mut say = |kernel: &str| announce(calls, format_args!("{kernel} of {shape} on {isa}"));
    say("encode_parts");
    let parts = [&*a.slice::<F>(low), &*b.slice::<F>(high)];
    black_box(kernels::encode_parts(isa, profile, &parts, len.max(1)));
    black_box(kernels::encode_parts(isa, profile, &parts, wide));
    say("encode_batch");
    let batch = [
        [&*a.slice::<F>(low), &*b.slice::<F>(high)],
        [&*c.slice::<F>(low), &*d.slice::<F>(high)],
        [&*e.slice::<F>(low), &*f.slice::<F>(high)],
        [&*g.slice::<F>(low), &*h.slice::<F>(high)],
    ];
    black_box(kernels::encode_batch(isa, profile, &batch, wide));
    say("add_transposed_queries");
    let queries = b.slice::<(usize, F)>(len % (QUERIES_MAX + 1));
    for query in queries.iter_mut() {
        *query = (prng.below(POSITIONS), uniform(prng));
    }
    let values = a.slice::<F>(len);
    kernels::add_transposed_queries(isa, profile, values, queries);
    say("evaluate_at_batch");
    let qlen = len.min(16);
    let mut eval_pos = [0usize; 16];
    for (idx, pos) in eval_pos[..qlen].iter_mut().enumerate() {
        *pos = (idx * 37) % POSITIONS;
    }
    let eval_out = d.slice::<F>(qlen);
    kernels::evaluate_at_batch(isa, profile, values, &eval_pos[..qlen], eval_out);
    black_box((&*values, &*eval_out));
    assert!(values.len() == len && queries.len() <= QUERIES_MAX);
}

fn digests<H: Hasher>(run: &mut Run, isa: Isa, len: usize) {
    let Run { regions, side, prng, calls, .. } = run;
    let [a, b, ..] = regions;
    let with = format!("with {} {side} on {isa}", H::NAME);
    announce(calls, format_args!("hash of {len} bytes {with}"));
    black_box(kernels::hash::<H>(isa, Domain::Transcript, a.slice::<u8>(len)));
    announce(calls, format_args!("hash_nodes of {len} children {with}"));
    kernels::hash_nodes::<H>(isa, a.slice::<Digest>(len), b.slice::<Digest>(len.div_ceil(2)));
    for input_len in BATCH_INPUT_LENS_BYTES {
        announce(calls, format_args!("hash_equal_len_batch of {len} inputs of {input_len} bytes {with}"));
        let (inputs, out) = (a.slice::<u8>(len * input_len), b.slice::<Digest>(len));
        kernels::hash_equal_len_batch::<H>(isa, Domain::MerkleLeaf, inputs, input_len, out);
    }
    announce(calls, format_args!("find_pow_nonce of {len} nonces {with}"));
    let seed = &a.slice::<Digest>(1)[0];
    let draw = prng.next_u64() >> 1;
    let (wide, narrow) = (draw | POW_WIDE_START_MIN, draw >> POW_NARROW_SHIFT_BITS);
    let straddling = POW_WIDE_START_MIN - (len as u64).div_ceil(2);
    for start in [wide, narrow, straddling] {
        black_box(kernels::find_pow_nonce::<H>(isa, seed, 64, start, len));
        black_box(kernels::find_pow_nonce::<H>(isa, seed, POW_BITS_SOME, start, len));
        black_box(kernels::pow_bits::<H>(isa, seed, start));
    }
    black_box(b.slice::<Digest>(len));
    assert!(wide <= u64::MAX - LEN_MAX as u64 && len <= LEN_MAX);
    assert!(wide >= POW_WIDE_START_MIN && narrow + (LEN_MAX as u64) < POW_WIDE_START_MIN);
}

fn leaves<H: Hasher, F: RsField + Plain>(run: &mut Run, isa: Isa, len: usize) {
    let Run { regions, side, scratch, calls, .. } = run;
    let [out, headers, data @ ..] = regions;
    let profile = CacheProfile::PRESETS[len % CacheProfile::PRESETS.len()];
    let start = len % 3;
    assert!(ROWS_COUNTS.iter().all(|&rows_count| rows_count <= data.len()));
    for rows_count in ROWS_COUNTS {
        let shape = format!("{len} leaves from {start} of {rows_count} {} rows", F::NAME);
        announce(calls, format_args!("hash_rows of {shape} with {} {side} on {isa}", H::NAME));
        let rows = rows::<F>(headers, &mut data[..rows_count], start + len);
        let out = out.slice::<Digest>(len);
        kernels::hash_rows::<H, F>(isa, profile, rows, start, scratch, out);
        black_box(&*out);
        assert!(rows.len() == rows_count && out.len() == len);
    }
}

fn long_inputs<H: Hasher>(run: &mut Run, isa: Isa) {
    let Run { regions, side, calls, .. } = run;
    let [a, ..] = regions;
    for len in LONG_INPUT_LENS_BYTES {
        assert!(len > LEN_MAX && len <= REGION_BYTES);
        let bytes = a.slice::<u8>(len);
        announce(calls, format_args!("hash of {len} bytes with {} {side} on {isa}", H::NAME));
        black_box(kernels::hash::<H>(isa, Domain::Transcript, bytes));
        let mut streamed = H::new(Domain::Transcript);
        streamed.update(bytes);
        black_box(streamed.finalize());
    }
}

fn wide_batches<H: Hasher>(run: &mut Run, isa: Isa) {
    let Run { regions, side, calls, .. } = run;
    let [a, b, ..] = regions;
    const {
        assert!(
            WIDE_BATCH_COUNTS[0] == Isa::HASH_LANES_MAX && WIDE_BATCH_COUNTS[4] == 2 * Isa::HASH_LANES_MAX
        )
    };
    const { assert!(WIDE_BATCH_COUNTS[4] * WIDE_BATCH_INPUT_LENS_BYTES[6] <= REGION_BYTES) };
    for input_len in WIDE_BATCH_INPUT_LENS_BYTES {
        for count in WIDE_BATCH_COUNTS {
            assert!(input_len > LEN_MAX && count >= Isa::HASH_LANES_MAX);
            let with = format!("with {} {side} on {isa}", H::NAME);
            announce(
                calls,
                format_args!("hash_equal_len_batch of {count} inputs of {input_len} bytes {with}"),
            );
            let (inputs, out) = (a.slice::<u8>(count * input_len), b.slice::<Digest>(count));
            kernels::hash_equal_len_batch::<H>(isa, Domain::MerkleLeaf, inputs, input_len, out);
            black_box(&*out);
            assert!(inputs.len() <= REGION_BYTES && out.len() == count);
        }
    }
}

fn chunk_values(run: &mut Run, isa: Isa) {
    let Run { regions, side, prng, calls, .. } = run;
    let [a, b, ..] = regions;
    let key = b.slice::<Digest>(1)[0];
    for count in CHUNK_COUNTS {
        let start_counter = prng.next_u64() >> 1;
        announce(calls, format_args!("blake3 chunk_chaining_values of {count} chunks {side} on {isa}"));
        let chunks = a.slice::<u8>(count * blake3::CHUNK_LEN);
        let values = blake3::chunk_chaining_values_with_isa(isa, &key, chunks, start_counter);
        black_box(&values);
        assert!(values.len() == count && chunks.len() <= REGION_BYTES);
        assert!(start_counter <= u64::MAX - count as u64);
    }
}

fn field_kernels(run: &mut Run, isa: Isa, len: usize) {
    let calls_before = run.calls;
    reductions::<Gf2_128>(run, isa, len);
    updates::<Gf2_128>(run, isa, len);
    butterflies::<Gf2_128>(run, isa, len);
    codes::<Gf2_128>(run, isa, len);
    reductions::<Gf2_256>(run, isa, len);
    updates::<Gf2_256>(run, isa, len);
    butterflies::<Gf2_256>(run, isa, len);
    codes::<Gf2_256>(run, isa, len);
    assert!(len * size_of::<Gf2_256>() <= REGION_BYTES);
    assert!(run.calls > calls_before);
}

fn hash_kernels(run: &mut Run, isa: Isa, len: usize) {
    let calls_before = run.calls;
    digests::<Blake3>(run, isa, len);
    leaves::<Blake3, Gf2_128>(run, isa, len);
    leaves::<Blake3, Gf2_256>(run, isa, len);
    digests::<Keccak256>(run, isa, len);
    leaves::<Keccak256, Gf2_128>(run, isa, len);
    leaves::<Keccak256, Gf2_256>(run, isa, len);
    assert!(len <= LEN_MAX);
    assert!(run.calls > calls_before);
}

fn on_tier(run: &mut Run, isa: Isa) {
    assert!(isa.is_supported());
    for len in 0..=LEN_MAX {
        field_kernels(run, isa, len);
        hash_kernels(run, isa, len);
    }
    for len in LONG_LENS {
        assert!(len > LEN_MAX);
        field_kernels(run, isa, len);
    }
    long_inputs::<Blake3>(run, isa);
    long_inputs::<Keccak256>(run, isa);
    wide_batches::<Blake3>(run, isa);
    wide_batches::<Keccak256>(run, isa);
    chunk_values(run, isa);
    assert!(run.calls > LEN_MAX);
}

fn kernels_stage() -> Result<usize, String> {
    let mut prng = Prng::new(CHILD_SEED);
    let mapped: Vec<Region> = (0..REGIONS).map_while(|_| Region::new(&mut prng)).collect();
    let regions: [Region; REGIONS] =
        mapped.try_into().map_err(|_| "cannot map the guarded regions".to_string())?;
    ensure(os::exit_on_faults(), || "cannot handle faults".into())?;
    let mut run = Run { regions, side: Side::End, prng, scratch: Vec::new(), calls: 0 };
    for &isa in Isa::available() {
        for side in Side::ALL {
            run.place(side);
            on_tier(&mut run, isa);
        }
    }
    assert!(run.calls.is_multiple_of(Isa::available().len() * Side::ALL.len()));
    Ok(run.calls)
}

fn trap_labels(side: Side) -> [String; 2] {
    [format!("the byte of a slice {side}"), format!("the byte beyond a slice {side}")]
}

fn trap_stage(side: Side) -> Result<usize, String> {
    let mut prng = Prng::new(CHILD_SEED);
    let mut region = Region::new(&mut prng).ok_or("cannot map a guarded region")?;
    ensure(os::exit_on_faults(), || "cannot handle faults".into())?;
    region.side = side;
    let [inside, beyond] = trap_labels(side);
    println!("{inside}");
    let slice = region.slice::<u8>(1);
    slice[0] ^= 0xff;
    let ends = slice.as_mut_ptr_range();
    assert!(ends.start == region.data || ends.end == region.data.wrapping_add(REGION_BYTES));
    println!("{beyond}");
    let byte = match side {
        Side::Start => unsafe { ends.start.sub(1).read_volatile() },
        Side::End => unsafe { ends.end.read_volatile() },
    };
    Err(format!("the byte {byte:#04x} was read from a guard page"))
}

pub fn run_child(stage: Stage) -> ExitCode {
    drop(std::panic::take_hook());
    let outcome = match stage {
        Stage::Trap(side) => trap_stage(side),
        Stage::Kernels => kernels_stage(),
    };
    match outcome {
        Ok(calls) => {
            println!("{DONE_LABEL}{calls}");
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("guard: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run_stage(stage: Stage) -> Result<(ExitStatus, Vec<String>, String), String> {
    let output = run_self(&["--guard", stage.name()])?;
    let labels: Vec<String> = String::from_utf8_lossy(&output.stdout).lines().map(str::to_string).collect();
    let complaint = String::from_utf8_lossy(&output.stderr).trim().replace('\n', " ");
    ensure(!labels.is_empty(), || format!("the {} stage prints nothing: {complaint}", stage.name()))?;
    Ok((output.status, labels, complaint))
}

pub fn kernels_stay_in_bounds() -> Result<(), String> {
    if !os::SUPPORTED {
        skip(SKIP_WITHOUT_GUARD_PAGES);
        return Ok(());
    }
    for side in Side::ALL {
        let (status, labels, complaint) = run_stage(Stage::Trap(side))?;
        ensure(os::trapped(&status) && labels == trap_labels(side), || {
            format!("a read beyond a slice {side} does not trap: {status} after {labels:?} {complaint}")
        })?;
    }
    let (status, labels, complaint) = run_stage(Stage::Kernels)?;
    let (last, calls) = labels.split_last().expect("a stage that ran printed a label");
    ensure(!os::trapped(&status), || format!("an access outside a slice in {last}"))?;
    ensure(status.success(), || format!("the guarded kernels end with {status} in {last}: {complaint}"))?;
    let done = last.strip_prefix(DONE_LABEL).and_then(|count| count.parse::<usize>().ok());
    ensure(done == Some(calls.len()) && !calls.is_empty(), || {
        format!("the guarded kernels printed {} labels and then {last:?}", calls.len())
    })?;
    let share = calls.len() / Isa::available().len();
    for isa in Isa::available() {
        let on_tier = calls.iter().filter(|label| label.ends_with(&format!(" on {isa}"))).count();
        ensure(on_tier == share, || format!("{on_tier} of {} guarded calls ran on {isa}", calls.len()))?;
    }
    Ok(())
}
