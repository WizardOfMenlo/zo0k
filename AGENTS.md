# AGENTS.md

zo0k is a reference implementation of the zero-knowledge IOPP of the paper
*Zero-Knowledge IOPPs for Constrained Interleaved Codes*: a polynomial
commitment for multilinear evaluations over GF(2^128) and GF(2^256), with
BLAKE3 or Keccak-256 Merkle trees and Fiat–Shamir. It is cryptographic code:
a change that keeps honest proofs verifying can still break soundness or
zero knowledge. The simulator exists to catch exactly that.

## Rules

1. **No comments.** Do not write `//`, `///`, `//!` or `/* */` comments, doc
   attributes, or `#` comments in the TOML files. Names and structure carry the
   meaning. `lint` rejects every comment. It reads every `.rs` and `.toml`
   file and `wasm/run.mjs`; a file of another kind needs a row in `LISTED`
   (`src/bin/lint/walk.rs`).
2. **No unit tests.** `#[test]`, `#[cfg(test)]`, doctests, and a `tests/`
   directory are banned, and `lint` rejects them. Correctness is established by
   the deterministic simulator `sim` (`src/bin/sim/`), and only by it.
3. **Every change goes through the simulator.**
   - New behaviour → a new check in `src/bin/sim/`. A per-seed check goes in the
     module that matches the area. A deterministic check goes in
     `one_off_checks()` in `main.rs`.
   - A bug found by any means → first reproduce it as a failing seed or check.
     Append the seed to `sim/seeds.txt` as
     `0x<seed> <check> [isa=NAME] (<cause>)`, fix the bug, and keep the seed
     forever. A bug must never be able to come back. A seed found under
     `--isa NAME` carries `isa=NAME` right after the name of the check, and the
     gate replays it on that tier where the machine has it.
   - The draws of an existing per-seed module are append-only: a new per-seed
     check goes at the end of its module's scenario or gets a new stream in
     `run_scenario`. Otherwise every seed of the corpus stops reproducing its
     bug. The draws of the isa module were re-based once, in dcfc7f6, before
     this rule: an `isa_*` seed of an older hunt log does not reproduce.
   - Prove that a new check works: break the code it guards on purpose, confirm
     `sim` fails, then restore the code.
4. **Zero dependencies.** `[dependencies]` stays empty: std only. If a
   primitive is missing, write it here, verify it against an independent
   reference (published vectors, a differential run against the reference
   implementation in a throwaway harness), and record known answers in
   `src/bin/sim/vectors.rs`. Three places reach past std, without a crate and
   with nothing more linked at build time. `entropy` declares `getentropy` of
   the C library that std links (`ProcessPrng` on Windows) and seeds the
   prover's randomness from it. The GPU backend calls the operating
   system's own frameworks (Metal on macOS) and the OpenCL library and the
   CUDA driver library of the NVIDIA driver (Linux on x86-64) through
   `dlopen`: nothing is loaded until a `Gpu` is asked for, and the CUDA
   library not before the first device commit. `pages` declares `madvise` of the same C
   library and asks Linux for huge pages for buffers of at least
   `HUGE_ADVISE_BYTES_MIN` bytes: a hint that cannot change a proof byte. No
   run of the protocol can see it, so `src/bin/sim/pages.rs` reads
   `/proc/self/smaps` to require that the advice lands on the 2 MiB-aligned
   interior of a buffer, pins the two sizes, and reads every source file to
   pin the allocations that ask for it.
5. **TigerStyle.**
   - Assert preconditions, postconditions and invariants, at least two per
     non-trivial function.
   - Every loop has an explicit bound.
   - Avoid recursion; where it exists, it must have a fixed depth bound.
   - Functions are at most 70 lines, with simple and explicit control flow.
   - Sizes are explicit.
   - Do not allocate in hot loops.
   - Names put units and qualifiers last: `len_bytes`, `threads_max`.
   - Handle every error. Adversarial input (proofs, parameters, JSON, arguments)
     gives `Err` and never panics.
6. **Trunk only.** Work on `main`. When `./check.sh` passes, commit and push to
   `main`. There are no pull requests and no hosted CI: the agent thread is the
   review, and `./check.sh` on the agent's own machine is the CI.

## Commands

| Purpose | Command |
|---|---|
| Everything, before every push | `./check.sh` |
| Fast loop: lint, fmt, clippy, carry-less sim | `./check.sh quick` |
| WebAssembly gate: wasm builds, `sim.wasm` and `zo0k.wasm` in node | `./check.sh wasm` |
| Simulator gate | `cargo build --release --bins && target/release/sim` |
| Reproduce one seed | `cargo run --release --bin sim -- --seed 0x…` |
| Hunt for bugs with fresh seeds | `target/release/sim --hunt --seconds 600` |
| Seeds on one tier | `target/release/sim --isa NAME --fresh 200` |
| Reproduce one seed on a tier | `cargo run --release --bin sim -- --seed 0x… --isa NAME` |
| Hunt on one tier | `target/release/sim --hunt --seconds 600 --isa NAME` |
| Remove comments automatically | `cargo run --release --bin lint -- --fix` |

`sim` starts the `zo0k` binary for its CLI checks, so build it with
`--bins`. The gate takes about 40 s. With `--isa` the gate runs the corpus and
fresh seeds and no one-offs; a tier this machine lacks prints SKIP and exits 0.
`./check.sh` also runs:

- on an x86-64 host, `sim --isa NAME --fresh 200` for `x86_64-sse-pclmul`,
  `x86_64-avx2-pclmul` and `x86_64-avx2-vpclmul`, so the protocol checks also
  run on the tiers below the detected one;
- the simulator again over the portable field arithmetic, which uses no
  carry-less multiplication;
- on an x86-64 host, `nm -C` over `zo0k` and `sim`: the binaries hold no
  symbol of `core::core_arch` but `xsave::_xgetbv`, which the feature
  detection of std links. A kernel that uses an intrinsic without its target
  feature calls it out of line, and the symbol fails the gate. The build over
  the portable field arithmetic may also hold `_mm_clmulepi64_si128`;
- the MSRV check, `cargo +1.90`: the script reads the version from
  `rust-version` in `Cargo.toml`;
- on a host that is not x86-64, `cargo check` and `cargo clippy -D warnings`
  for `x86_64-unknown-linux-gnu`, so every machine type-checks the x86 code;
- on an Apple-silicon Mac, the simulator built for `x86_64-apple-darwin` and
  run under Rosetta 2, where the detected tier is `x86_64-sse-pclmul`, and
  `nm -C` over that build. The step prints `SKIP` when Rosetta 2 or the Rust
  target is missing.

The last line of `./check.sh` names every step that did not run: a tier the
host lacks, the run under Rosetta 2, `nm`, the wasm steps.

## Invariants that need care

- **Proofs are byte-reproducible.** For a fixed `Rng::from_seed`, proof
  bytes are a function of the statement and the seed only, whatever the thread
  count, the ISA tier and the cache profile, and whether a GPU accelerates the
  proofs of work and Merkle commitments. Do not change the proof format or
  the transcript order unless you mean to. If you do, mirror the change in `src/bin/sim/composed.rs` (an independent
  composed prover). The sim reports when the two are out of step.
  `protocol_recorded_proofs` pins the BLAKE3 digests of twelve fixed-seed
  proofs. A deliberate change of the proof format updates `RECORDED_PROOFS` in
  `src/bin/sim/fixed_protocol.rs` only after every gate machine prints the
  same list.
- **Known-answer vectors are the only guard against a wrong but
  self-consistent hash.** Never weaken or regenerate `src/bin/sim/vectors.rs`
  from the code under test.
- **The sim uses pub internals.** These are arch, gpu, claim, code_switch,
  mask, witness, sumcheck, base_case, oracle, merkle, transcript, parallel,
  pages, growth, blake3, keccak and json. If you rename one or narrow its visibility, update the sim.
- **Every ISA tier computes the same thing.** A build runs only the best tier
  the machine has, so a bug in any other tier is invisible to the protocol
  checks. `src/bin/sim/isa.rs` runs every kernel of `zo0k::arch::kernels` on
  every tier of `Isa::available()` against scalar references. A new kernel or
  a new tier is not done until that module reaches it on every tier. A tier
  executes only the lane methods its kernels call, so
  `isa_lane_methods_match_scalar` (`src/bin/sim/fields.rs`) runs every method
  of `Lane128` on the narrow and on the wide lane of every tier against
  bit-serial references, in `sim.wasm` too: a new lane method is not done
  until `LaneMethods` (`src/arch/gf2/lane128.rs`) has a field for it and that
  check a row. A kernel that only one thread count reaches needs a check at
  that thread count: `isa_serial_batches_match_portable` runs `encode_batch`
  under `parallel::with_single_thread`.
  `Isa::ALL` lists the tiers of each architecture from the weakest to the
  strongest, each needs the features of the one before it, and the detected
  tier is the last element of `Isa::available()`. On x86-64 the tier is
  always detected at run time: the build flags choose the scalar field
  arithmetic only. `dispatch_gf2!` (`src/arch/gf2/mod.rs`) has no wildcard
  arm, so a new tier does not build until it has one.
  A tier runs only what it detects. A machine that has the stronger features
  cannot see a kernel that needs more than its tier tests for, and Rosetta 2
  executes AVX2 code although it does not report AVX2. So
  `src/bin/sim/features.rs` holds the features of every tier and reads the
  sources: `Isa::is_supported` tests exactly those features, and the kernels
  that `dispatch_gf2!`, the BLAKE3 widths and the Keccak tier predicates give
  the tier enable no others. A new tier needs a row there.
  The same check reads the x86 intrinsics. Every name that starts with `_`
  and a lowercase letter in a gf2 lane file or in a width module of a hash
  (`src/arch/blake3/x86_64/`, `src/arch/keccak/x86_64/`) needs a row in
  `INTRINSIC_FEATURES`, with the feature that the standard library declares
  for it, and the kernels that reach the file enable that feature. A new
  intrinsic needs a row there. The check covers x86 only: the NEON and wasm
  lanes have no such rule.
  It rests on a layout. `src/arch/gf2/x86_64.rs` holds the xmm lanes and the
  kernel modules, and only a kernel module carries `#[target_feature]`; wider
  code lives in `x86_64/ymm.rs` and `x86_64/zmm.rs`, one file for each
  width, and a file of one width names no other. A tier reaches its kernels
  through one place only: `dispatch_gf2!`, `widths(isa)` and
  `dispatch_width!` for BLAKE3, a block of `if runs_eight_ways(isa)` or
  `if runs_four_ways(isa)` for Keccak. A tier module, a width or a tier that
  is named beside them fails the check. Outside `src/arch` no module names
  `target_feature`, `core::arch` or `std::arch`
  (`cpu_target_features_stay_in_arch`; `growth` is the one listed exception).
  The check reads spellings, so `./check.sh` also reads the binaries with
  `nm`: an intrinsic that a kernel uses without its feature is a symbol there.
  Every size- or shape-dependent path of a kernel lies inside a per-seed range
  of `src/bin/sim/isa.rs`. A kernel that changes path at a length, a lane
  count, a chunk count or a nonce boundary is not done until a draw of that
  module crosses the boundary on every tier. The references of that module are
  the portable tier (`kernels::hash::<H>(Isa::Portable, ..)`) and scalar field
  arithmetic, never the default path of the library.
  `src/bin/sim/vectors.rs` checks every hasher row on every tier and as every
  batch width up to 37, and the official keyed BLAKE3 vectors on every tier,
  whole and in updates of 1024 and 9216 bytes. It also holds proofs of work
  that every tier must find and must not pass: a kernel that filters on fewer
  bits than it is asked for is caught only there, so their bit counts (33 for
  BLAKE3, 34 for one row of Keccak-256) must stay above the filter width,
  which is 31 bits in the BLAKE3 kernels and in the x86 and wasm32 Keccak-256
  kernels. The per-seed check finds proofs of work of at most 12 bits, so the
  difficulties the protocol uses are found only in the ladders of that file:
  one nonce of exactly b bits for every b from 13 to 32, for BLAKE3 below and
  above 2^32 and for Keccak-256. A kernel's filter mask is tested there at
  every difficulty and in every mask byte, not only above the filter width: a
  ladder row is never removed, and the ladder starts where the per-seed range
  ends. The filters of the BLAKE3 kernels and of the x86 and wasm32 Keccak-256
  kernels stop at 31 bits (`POW_FILTER_BITS_MAX`) and a scalar check decides
  the rest, so the ladders reach every mask they can build. The aarch64
  Keccak-256 kernel builds a mask as long as the difficulty: above 32 bits it
  is tested by the 34-bit row of `POW_KECCAK256` alone. On x86 the Keccak-256
  sponge of a single input is the portable one on every tier, and that sponge
  is also the reference of the isa module, so a path of it is guarded by known
  answers alone: `HASHER_KECCAK256` keeps a row for each padding path (the
  first payload and a later block, with the two padding bits in one byte and
  with a padding block of its own). `src/bin/sim/guard.rs` runs every slice
  kernel on every tier with its slices against unmapped pages; a new kernel
  entry point is not done until that module calls it, and a new size threshold
  not until a length above it is in that module. A batch length runs as 16,
  24, 28, 31 and 32 inputs, so that each width of a tier takes the last group
  before the guard. On Linux a kernel that writes out of bounds can abort the
  gate before that check: `target/release/sim --guard kernels` prints the
  label of the call.
- **Bulk work runs on the protocol's `Cpu`.** A `Protocol` carries a `Cpu`
  (`src/backend.rs`): an ISA tier and a cache profile. A function that runs a
  bulk kernel takes `cpu: &Cpu` and calls `arch::kernels` with `cpu.isa()` and
  `cpu.profile()`. Field arithmetic is exact, so a call that runs on the
  detected tier instead gives the same bytes, and no run of the code can see
  it. `src/bin/sim/confined.rs` reads every source file outside `src/arch`
  and the simulator and rejects such a call, a default-tier kernel that is
  taken as a function value, and a module that names `::detect()`,
  `Isa::available`, `Isa::ALL` or `Cpu::all` more often than its row of
  `TIER_COUNTS` says. The sim draws the `Cpu` of every seed from the seed, and
  `protocol_proofs_independent_of_cpu` requires the same proof bytes on every
  tier and profile. One hash is outside this rule: the transcript and
  `blake3::Hasher` hash a single input on the detected tier (`H::hash`),
  whatever the `Cpu`, so that kernel runs on the lower tiers in
  `src/bin/sim/isa.rs` and `src/bin/sim/vectors.rs` only.
- **The GPU computes what the CPU computes.** A `Protocol` uses a GPU only
  when it is given one (`with_gpu`), and then to grind proofs of work and to
  build Merkle trees from the minimum bits and bytes of leaf input that
  `src/gpu/limits.rs` gives the class of the GPU. A discrete GPU (NVIDIA,
  through OpenCL) grinds proofs of work and builds no Merkle trees from rows
  on the host: it commits to large codewords on the device instead, as the
  next two items say. Metal and
  OpenCL run one kernel text (`src/gpu/shaders.rs`), and a `Gpu` proves its
  proof-of-work kernel against the portable tier of the CPU before its first
  search, in three windows: one below 2^32, one that starts four nonces below
  2^32 and whose answer must lie at or above 2^32, and one around a nonce of
  at least 32 bits. `gpu_self_test_crosses_the_low_word` records the answers
  of the first two (`SELF_TEST_ANSWERS` in `src/bin/sim/gpu.rs`): a change of
  `SELF_TEST_SEED`, `SELF_TEST_BITS` or `SELF_TEST_WINDOWS` needs new answers
  from an implementation that is not this crate.
  `Gpu::find_pow_nonce` returns
  the smallest nonce of its range and `Gpu::hash_merkle_blocks` computes the
  same subtree roots as the CPU kernels, so commitments and proof bytes do not
  change. The transcript checks each GPU nonce with one hash on the CPU, and
  both paths fall back to the CPU when the GPU fails or has no kernel for the
  hash. That hash shows that the nonce is valid, not that it is the smallest:
  a device that skips the smallest nonce and returns a later valid one gives a
  valid proof with other bytes, and only the self-test and
  `gpu_proof_of_work_matches_cpu` on a machine with that GPU stand against it.
  No run of the protocol can see where the work was done, so
  `src/bin/sim/gpu.rs` compares GPU searches and Merkle commitments with the
  CPU kernels and reads `Gpu::dispatches()` to require that the GPU did the
  work. `src/bin/sim/gpu_faults.rs` injects what a device can do wrong
  (`gpu::Fault`): a dispatch that fails, a nonce that is wrong or outside its
  window, a kernel that does not build, and a device that is lost. The loss
  sets a process-wide flag of the OpenCL backend, so that check runs in a
  child process (`sim --gpu-lost`). `gpu_limits_are_sane` pins the limits of
  each class and the class of each backend (`LIMITS_RECORDED`,
  `BACKEND_CLASSES`): change them together with `src/gpu/limits.rs` and the
  README. On a machine without a GPU these checks pass without running: a GPU
  kernel is not done until the sim has passed on a machine that has one. For
  the OpenCL text of the two proof-of-work kernels the gate holds that rule on
  every machine: `gpu_opencl_text_is_proven` compares the text with
  `OPENCL_PROVEN` in `src/bin/sim/gpu_text.rs`, the length and Keccak-256
  digest of the text with which the sim last passed on an NVIDIA machine. A
  change of that text fails the gate everywhere; renew the stamp only after
  the sim has passed on a machine with an NVIDIA GPU with that check as its
  only failure, and take the digest of `sim --gpu-text KERNEL opencl` from an
  implementation that is not this crate.
  A thread that holds the lock of the Metal device stays out of the thread
  pool. `Device::dispatch` (`src/gpu/metal.rs`) guards the answer buffer of a
  search and the staging buffers of the Merkle path. A thread that waits for
  its own job in the pool runs open pieces of the jobs of other threads
  (`help_slot_until_done` in `src/parallel.rs`); when such a piece calls the
  same device, the thread asks for the lock that it holds and the process
  hangs for good. `merkle_blocks` used to copy its rows on the pool under that
  lock. The lock is now taken in one place, `Device::hold`, which first bars
  the thread (`parallel::bar`), so pool use under it fails at once and without
  a race. A search holds it for its one command. `merkle_blocks` holds it
  twice and briefly: to take the buffers out (`Device::lease`) and to put them
  back (`Lease::drop`, which first waits for a command that is still in
  flight, also after an error or a panic). It stages and submits with no lock
  held. A call that finds no buffers makes its own, so two calls never share a
  staging or an output buffer. Of the buffers that come back the device keeps
  the larger one at each of its four places and frees the other outside the
  lock: it holds one set at rest, as before, and one more for each call that
  runs meanwhile. The build of a pipeline runs under a bar too. The dispatch
  counts and the proof bytes are unchanged.
  `gpu_metal_lock_bars_the_pool` (`src/bin/sim/confined.rs`) reads `metal.rs`
  on every machine, because only a Mac compiles it: the lock is taken once, in
  `hold`, after the bar; `hold` is called once each by `search`, `lease` and
  `shelve` and by nothing else, and none of the three names the pool or the
  staging; `Lease::drop` waits before it puts the buffers back. It reads
  spellings: pool use in a function that a holder calls is seen only by the
  bar, on a Mac. No run sees the order in `Lease::drop`: a command is in
  flight there only after an error, and the one error that the sim can inject
  there (`Fault::Fail`) retires the `Gpu`, so no later call takes the buffers.
  `gpu_merkle_threads_share_the_device` (`src/bin/sim/gpu_shared.rs`) runs the
  race on a machine with Metal, in a child process
  (`sim --gpu-merkle-shared`). On one `Gpu`, three threads hash Merkle blocks
  of 6 to 16 MiB of rows, each its own rows, in two to five chunks; two prove,
  over GF(2^256) with BLAKE3 and over GF(2^128) with Keccak-256, with a Merkle
  commitment and a proof of work that go to the GPU; and eight run joins whose
  pieces hash Merkle blocks and search nonces, after random pauses. Every
  root, nonce and proof must be the CPU's, the dispatches must be the sum of
  what each call takes alone, and the `Gpu` stays in use. Before and after the
  race a second pass over the shapes must make no buffer
  (`Gpu::merkle_buffers`): that is what sees a call that does not put its
  buffers back. The parent stops the child after 120 s and fails with a
  message that says no progress; a run takes about 1 s. With the lock held
  around the staging, as it was, the child stopped in 30 runs of 30, after 0
  to 144 of its 248 steps; with a bar under that lock
  `gpu_merkle_matches_cpu`, `gpu_merkle_chunks_match_cpu` and `cli_gpu_flag`
  panic as well. With calls that share the buffers of the device the first
  roots differ from the CPU's. Which buffer the device keeps when two come
  back changes only how often a buffer is made, and no check pins it. The
  OpenCL backend has no Merkle path, and it holds its lock without a bar:
  `gpu_opencl_names_no_pool` (`src/bin/sim/confined.rs`) reads its modules
  on every machine and requires that none names the thread pool.
- **The device commit computes what the CPU encode and Merkle tree compute.**
  On an NVIDIA GPU `Gpu::encode_rows` gives the codeword of
  `kernels::encode_batch` and leaves it on the device (`DeviceRows`);
  `block_roots` gives the level of the BLAKE3 Merkle tree above the pruned
  levels and `read_blocks` the opened blocks of columns. The prover uses it,
  as the next item says. It runs through the CUDA driver library
  (`libcuda.so.1`, loaded at the first device commit and never at
  `Gpu::detect`) on PTX text that
  `src/gpu/cuda/` emits; the library starts no process. The field multiply
  has two tiers of one emitter: `Tier::Clmad` uses the `clmad` instruction of
  PTX ISA 9.3, and `Tier::Soft` loads on every driver. A `Gpu` takes Clmad
  when the driver builds it and Soft otherwise, and a tier must first
  reproduce the portable CPU tier on `SELF_TEST_SHAPES` (codeword, block
  roots and gathered blocks): a tier that fails is dropped, and with no tier
  left `commit_bytes_min` is `None`.
  `gpu_commit_self_test_runs_every_entry` requires that those shapes reach
  every kernel entry on both tiers. The launches of an encode are the list of
  `gpu::cuda::plan::encode_steps`. `src/bin/sim/gpu_commit_model.rs` runs
  that list on the host on every machine, one device thread at a time,
  against the portable CPU tier, and fails on two threads of a launch that
  touch one element and on a read of an element that nothing wrote: a wrong
  plan is seen there first. `src/bin/sim/gpu_commit.rs` compares the device
  with the CPU kernels on fixed shapes and, in a stream of its own, on every
  seed, counts the dispatches and injects the faults (`Fault::Corrupt`
  and `Fault::CorruptRow` write into the device codeword). Like the other GPU checks it passes
  without running on a machine without such a GPU. A driver older than
  CUDA 13.3 refuses the Clmad text, so the sim proves that tier through a
  seam: when `ZO0K_PTXAS` names a `ptxas` that knows `clmad`, the sim
  assembles the text and loads the image with `Gpu::load_commit_image`. The
  library never reads the variable. A device kernel is not done until the sim
  has passed on a machine with an NVIDIA GPU with and without that variable:
  the verdict line names the tiers that ran. The tier was also proven with
  the driver building the text: with the PTX compiler library of driver
  620.73 put before the installed one, a `Gpu` takes Clmad by itself and the
  sim passes with `clmad and soft` in its verdict line. The driver keeps the
  modules it builds in a cache on disk, and after such a run the installed
  driver loads the Clmad module from there: run the sim with
  `CUDA_CACHE_DISABLE=1` when its verdict line must name the tier that the
  installed driver builds. `gpu_commit_ptx_text_is_proven`
  holds that rule on every machine: it compares the five module texts with
  `PTX_PROVEN` in `src/bin/sim/gpu_text.rs`. Renew a stamp as for
  `OPENCL_PROVEN`, from `sim --gpu-ptx MODULE`. `commit_bytes_min` of
  `src/gpu/limits.rs` is pinned with the other limits.
- **A prover with an NVIDIA GPU commits on the device and recovers on the
  CPU.** `Witness::commit` takes the device path when the protocol has a
  `Gpu`, `commit_bytes_min` offers the path for the hash and the field, and
  the codeword has at least that many bytes (rows times length times element
  bytes, with the extra row of the base case) and at most `MERKLE_ROWS_MAX`
  rows. It gives the row parts of
  `Message::encode` to `Gpu::queue_rows` and ends the encode with
  `QueuedRows::finish` (the two steps of `Gpu::encode_rows`, as the item of
  the two passes says), takes the block roots at the skip
  level that the CPU tree would choose (`merkle::skip_levels_of`) and builds
  the upper levels on the CPU. The `Oracle` then holds `DeviceRows` and no
  rows. Any error on the way gives the CPU commit. The root and every later
  proof byte are those of the CPU prover.
  To open, `Oracle::try_open` reads the opened blocks back in one gather
  before any byte goes to the transcript, hashes their leaves on the CPU and
  requires the block roots of the commitment, so the prover sends only
  columns that it committed to. A block that differs retires the `Gpu`.
  That check compares the device with itself: the block roots are what the
  device gave.
  A device that fails while it holds a codeword must not fail the proof. The
  prover keeps the message of a stage whose oracle is on the device until
  that stage is opened. The first message of an evaluation proof stays alive
  (`Message::spent_or_kept`). A stage that folds its message in place
  (`sumcheck::prove_inner`: every later stage, and the first stage of the
  R1CS path) takes a copy before the fold (`Message::copy_before_fold`).
  When the opening fails, `Committed::open` (`src/witness.rs`) encodes and
  commits that message on the CPU, requires the root of the commitment and
  opens the rows on the host. One case does not recover: the CPU gets
  another root, so the device committed to a codeword that the CPU does not
  reproduce. `Committed::open` retires the `Gpu` and `Protocol::prove`
  returns `Error::Device`. An oracle on the host pays nothing for this: no
  copy, and its message is dropped where it was before.
  A proof with a stage on the device passes the verifier before it leaves
  the crate. A device that commits to a wrong codeword and never fails
  passes every check above. So each stage hands up the `Gpu` that held its
  oracle (`Finished` in `src/lib.rs`; the first oracle, which comes from
  `Protocol::commit`, counts), and `Finished::release` runs the verifier on
  the finished proof in `Protocol::prove` and in `r1cs::prove`, the two
  public functions that return a proof. A rejection retires those `Gpu`s
  and gives `Error::Device`: no proof is returned. The fact that a stage was
  on the device travels with the proof, not through `Gpu::commits()`, which
  other threads move. This is enough for the columns: a wrong column is
  fixed by the root before the fold weights are drawn, so an opened column
  that is not the honest one fails the verifier's check except with
  negligible probability, and a proof that is returned discloses only
  columns that the honest prover would disclose. What remains is wrong data
  at positions that no query opens. The root then differs from the CPU's
  and the proof bytes are not those of the CPU; the proof verifies and holds
  no wrong column, but its Merkle paths hold hashes of what the device held
  at those positions. Only the self-test of the device commit and the sim
  on a machine with that GPU stand against that. The cost is one run of the
  verifier: 0.9 ms for `polylog-20` and `polylog-24` and 1.6 ms for
  `sublinear-20` on the machine of the first GPU table of the README. On the R1CS
  path it is one run of `r1cs::verify`, which also evaluates the matrices;
  that run has not been timed. A proof whose oracles were all on the host is
  not verified:
  `Finished` then holds an empty `Vec` and the CPU-only prover does what
  it did. A prover that a caller composes from the pub internals with a
  `Gpu` is outside this rule.
  A refusal for lack of device memory is not a failure of the device. A
  memory query, an allocation or a module load that the device refuses sends
  that stage to the CPU, the `Gpu` stays in use and the next stage asks
  again. Nothing that such a refusal produced is kept: the runtime, the
  modules, the tables and the proven tier of a field are stored only when
  no refusal happened while they were made (`runtime::settled`,
  `Companion::warm_up`), so one short out-of-memory during the first commit
  does not turn the device commit off. A wrong self-test answer, a text that
  does not build and a lost device stay final. A device that stays full
  costs one memory query for each commit: the warm-up first asks for
  `WARM_BYTES` and builds nothing when they are not free. When the CUDA
  side cannot start, the error names the cause (`Runtime::open`,
  `cuda::pick_device`): the library does not load or lacks a symbol,
  `cuInit` fails, no device or more than one has the name of the OpenCL
  device, the context is refused. A kernel that does not return blocks every
  prover of the process: `cuCtxSynchronize` has no deadline and runs under
  the lock of the runtime. Device memory is freed and not cleared. On a
  device that is nearly full, whether a stage commits on the device can
  depend on when the codeword before it is freed; the proof bytes cannot.
  `Gpu::lower_commit_bytes_min` is a seam for the sim. It lowers the limit of
  one `Gpu` and never raises it, so that small protocols commit on the
  device while `src/gpu/limits.rs` stays pinned; the library never calls it.
  `Gpu::commits()` counts the commitments that ran on the device.
  `src/bin/sim/gpu_prover.rs` holds the checks. In a stream of its own every
  seed proves a random evaluation or R1CS statement, over either field,
  zero-knowledge or plain, with the limit at zero, and requires the proof
  bytes of the CPU, the device commits, the dispatches and the memory
  requests (`Gpu::memory_requests()`) that the layout predicts. `gpu_prover_commits_above_the_limit` does that for one instance
  above the real limit, without the seam, over both fields.
  `gpu_prover_dispatch_failures_fall_back` fails each dispatch of a
  four-stage proof and of an R1CS proof in turn (`Fault::Fail`), and sampled
  dispatches of other shapes, and requires the proof bytes of the CPU every
  time. `gpu_prover_lying_gather_is_caught` makes a gather return a wrong
  element (`Fault::LieBlocks`). `gpu_prover_wrong_codeword_is_an_error`
  makes the device commit to a wrong codeword and then refuse memory
  (`Fault::Corrupt`, `Fault::Refuse`) and requires `Error::Device` and a
  retired `Gpu`. A refusal does not retire by itself, as `Fault::Fail`
  does, so the check sees the retirement of `Committed::open`.
  `gpu_prover_wrong_codeword_is_not_released` injects a wrong codeword and
  no failure, on every tier, for evaluation and R1CS proofs, zero-knowledge
  and plain. `Fault::Corrupt` changes the first element of the codeword,
  `Fault::CorruptRow` one element of every column. Each outcome must be a
  proof that verifies, with the `Gpu` in use, or `Error::Device` with the
  `Gpu` retired. A wrong row must be refused every time. Of the proofs
  with one wrong element at least one must be returned and at least one
  refused: `corrupted_seeds` holds sixteen fixed seeds for that, and one of
  them opens the wrong column. `gpu_prover_memory_refusals_fall_back`
  refuses device memory from each request of a four-stage proof and of an
  R1CS proof on (`Fault::Refuse`; a request is a memory query, an
  allocation, a module load or the context) and requires the proof bytes of
  the CPU, a `Gpu` that is not retired and, once the refusal is lifted, a
  proof on the same `Gpu` with the device commits and memory requests that
  the layout predicts. `gpu_prover_refused_warm_up_tries_again` does the
  same during the warm-up of a fresh `Gpu`, with a refusal that comes later
  from round to round. The context, the modules and the tables are made
  once in a process, so a child process (`sim --gpu-refused-warm`) runs
  the rounds from the first CUDA call on.
  `gpu_commit_device_choice_names_its_reason` pins `cuda::pick_device` on
  every machine. `gpu_commit_offsets_above_4_gib_match_cpu` encodes 17 rows
  of 2^23 elements of GF(2^256), 4.25 GiB on the device, where the last row
  starts at byte 2^32, and compares every block root and four gathered
  blocks with the CPU. It runs when the device has 8 GiB free and the host
  4 GiB, and passes without running otherwise.
  `gpu_prover_survives_device_loss` loses the device in a child process
  (`sim --gpu-lost-prover N`), because the loss is process-wide.
  `gpu_commit_limit_seam_only_lowers` pins the seam. Like the other GPU
  checks they pass without running on a machine without such a GPU. The
  reports of `bench` and `r1cs-bench` carry `gpu_commits` and
  `gpu_commit_tier`, the CLI warms the device commit where it warms the GPU,
  so that `gpu_dispatches` counts proofs only, and `cli_gpu_flag` checks
  both.
- **The device sums the power rows and the CPU checks the sum.** A stage
  ends by adding the rows `scale * base^i` of its out-of-domain point and of
  its queries to the next main form (`claim::materialize_and_round_from_eq`
  for `CodeSwitch::finish_from_eq`, `claim::scale_add_powers_and_round` for
  `finish_from_dense`). When the protocol has a `Gpu`, `power_terms_min`
  offers the kernel for the field and rows times length reach that limit,
  `Gpu::power_rows` computes `P[i]`, the sum of `scale * base^i` over the
  rows, on the device and downloads it once, while the CPU threads expand the
  equality factor or scale the main form. The CPU then adds `P` and computes
  the round coefficients. The kernel runs behind the warm-up, the tier choice
  and the self-test of the device commit (`SELF_TEST_POWERS`: rows of both
  kinds and two windows), and its entries `power` and `power_base` are part
  of the four field modules of `PTX_PROVEN`. One device thread owns
  `POWER_BLOCK_LEN` consecutive elements and keeps their sums in registers.
  The block is four elements by measurement on an RTX 4090 with the Soft
  tier: for 81 rows of 2^20 elements of GF(2^256) the kernel takes 7.8, 6.0,
  5.5 and 5.1 ms with blocks of 1, 2, 4 and 8, and the driver builds the
  text of that field in 1.0, 1.1, 2.1 and 3.1 s (0.8 s before the kernel);
  the driver keeps what it builds in its cache.
  For each row it multiplies the first power of its block together from a
  table that the host uploads (`plan::power_table`: one window of 256
  entries for every 8 bits of the block index, the scale in the first window)
  and walks the block with multiplications by the base. A row of GF(2^256)
  whose base lies in GF(2^128), as the base of every query row does, takes
  `power_base`, which multiplies by a base-field element;
  `cuda::power_groups` puts the other rows first, and each kind is one
  launch. The device buffer is a whole number of blocks and the host
  downloads the first `len` elements. The host allocates its vector while
  the kernel runs, with huge pages asked for (`src/bin/sim/pages.rs` pins
  that allocation). `plan::power_block` is the device thread on the host:
  `gpu_power_table_matches_cpu` and the per-seed `gpu_power_table_*` run it
  against the CPU on every machine.
  The prover uses no sum that it has not checked. `claim::power_rows_agree`
  takes a point `r` from the rows (`power_rows_point`: BLAKE3 over a domain
  tag, the length and every scale and base, with bit 1 of the first byte
  set, so `r` holds the term `x` and is neither 0 nor 1), evaluates `P` at
  `r` with `Cpu::evaluate` and requires the closed form: the sum over the
  rows of `scale * prod (1 + (base * r)^(2^j))` for `j` below `log2 len`.
  Two different vectors of `len` elements agree at fewer than `len` points,
  so a wrong sum that does not depend on `r` passes with probability below
  `len / 2^127`. `r` is a function of the rows: the check stands against a
  device that computes wrongly, not against one that aims at `r`. A sum that
  fails retires the `Gpu`. That call, and every call that the device answers
  with an error, takes the CPU path, so the proof bytes are those of the CPU
  prover. An error that does not retire the `Gpu`, as a refusal of memory
  or a shape that the kernel does not take, leaves the device in use: every
  later stage asks it again and pays for one more attempt. The verifier is
  unchanged, and a prover without a `Gpu` runs the code it ran before.
  `power_terms_min` of `src/gpu/limits.rs` is the least rows times length
  that goes to the device: 2^23 for the discrete class, where the device
  wins from about 2^22 on, and none for the unified class. It is pinned with
  the other limits. `Gpu::lower_power_terms_min` is the seam of the sim and
  only lowers it. `src/bin/sim/gpu_power.rs` holds the checks.
  `gpu_power_host_check_catches_a_wrong_element` runs the host check on
  every machine: the honest sum passes, and one wrong element fails at the
  first, the last and other positions. `gpu_power_rows_match_cpu` compares
  the device with the portable CPU tier on fixed shapes, over both fields and
  every tier: from one element to 2^20, and 2^22 over GF(2^128), with one row
  and with 81, with a base of 0 and of 1 and a scale of 0, with rows of one
  kind and of both; it counts the launches and the memory requests. A stream
  of its own does the same on every seed. `gpu_power_faults_are_refused`
  injects `Fault::LiePowers` (one wrong element in the returned sum, which
  the host check must refuse), `Fault::Fail` at each launch and
  `Fault::Refuse` at each memory request. In `src/bin/sim/gpu_prover.rs`
  every prover run with the limits at zero also predicts the launches and
  the memory requests of the power rows,
  `gpu_prover_lying_power_rows_are_caught` requires the proof bytes of the
  CPU and a retired `Gpu` from a prover whose device lies, and the sweeps of
  failed dispatches, refused memory and a lost device reach the new
  launches. No sim run crosses the real limit inside a prover: that takes a
  stage of about 2^17 elements with 64 rows, and only `bench` does it.
- **The device takes the two passes over the first message and the CPU
  checks both.** The first stage of an evaluation proof reads the whole
  first message twice: the inner product of every row with the equality
  factor of the point (`sumcheck::row_inner_products_factored`) and the fold
  of the rows with the weights of the folding challenges
  (`fold_rows_parallel` in `sumcheck::prove_evaluation`). `Protocol::commit`
  asks the device to keep the main rows when it commits there,
  `main_terms_min` offers the passes for the field and rows times main
  length reach that limit (`Witness::commit_marked`,
  `Gpu::encode_rows_keeping`). After the upload and before the encode the
  device copies the main part of every row into one more allocation
  (`cuMemcpyDtoD_v2`, one call for each row as the upload has; no kernel
  text and no dispatch), which also has room for the folded row and for the
  partial dots (`plan::Mains`), so the prover allocates nothing on the
  device. `Rows` holds it until the oracle is dropped. Keeping is best
  effort: when the memory query or the allocation is refused, the codeword
  is committed on the device without the copy, `DeviceRows::kept_main` is
  `None` and the passes run on the CPU. Only the witness of
  `Protocol::commit` is kept: a later stage is not, and the R1CS path
  commits through `Protocol::commit_unmarked`, because no such pass follows
  there.
  The two kernels are the entries `dots` and `fold` of the four field
  modules (`src/gpu/cuda/mains.rs`), behind the warm-up, the tier choice and
  the self-test of the device commit (`SELF_TEST_MAINS`: a tile of two
  pieces and a tile of one piece in the kept buffer, and a short tile in a
  scratch buffer), and part of `PTX_PROVEN`. In `dots` one device thread
  owns a piece of `DOT_PIECE_LEN` consecutive elements of one row, or a
  whole tile of the equality factor when that is shorter, multiplies them by
  the entries of the low table, which the host uploads, and xors the
  unreduced products: it reduces once. In GF(2^256) it keeps the three sums
  of the Karatsuba split. The host downloads the partial dots once
  (`DeviceRows::row_dots`) and finishes with the high table
  (`plan::finish_dots`). In `fold` one thread owns one column and sums
  `weights[r] * main[r][j]` the same way; the folded row stays on the device
  until one download into a host vector, which the host makes, with huge
  pages asked for, while the kernel runs (`DeviceRows::fold_rows`;
  `src/bin/sim/pages.rs` pins that allocation). Each pass is one launch and
  counts in `Gpu::dispatches()`. `plan::dot_piece` and `plan::fold_column`
  are the device threads on the host. The piece is 256 elements by
  measurement on an RTX 4090 with the Soft tier, for 16 rows of 2^20
  elements: over GF(2^256) the kernel takes 1.3 ms with pieces of 16, 1.9 ms
  with 64 and 2.5 ms with 256, the download of the partial dots 3.3, 0.7 and
  0.2 ms, and the whole step in the prover 28, 4.7 and 3.9 ms; over
  GF(2^128), where a tile has 512 elements, the step takes 12, 4.5 and 1.8
  ms. The fold kernel takes 1.3 ms and is done before the host has made its
  vector (4.4 ms for 32 MiB), so its block is one column. A kernel that
  reduces after every product takes the same time within 0.15 ms: both are
  bound by memory.
  The host uses nothing from the device that it has not checked against its
  own copy of the message. At commit, and only when the copy is kept, it
  computes one mark for each row: `marks[r]` is the inner product of row `r`
  of the host's main with the equality table of a fixed public point
  (`claim::main_mark_point`: BLAKE3 over a domain tag, the field, the rows,
  the length and the index of the coordinate, with bit 1 of the first byte
  set, so no coordinate is 0 or 1 and every entry of the table is nonzero).
  `Message::commit_on_device` computes them between the two steps of the
  commit on the device, while the device encodes (`QueuedRows::marks_with`
  around `sumcheck::main_marks`, on the CPU threads), and only when step one
  kept the copy: a commit whose step one fails or keeps no copy computes no
  mark. `Witness` holds the marks.
  In `Protocol::first_stage` the prover takes the row dots from the device,
  runs the rounds, takes the folded row from the device and then runs two
  checks side by side (`Aid::agrees`), each one `EqFactor::inner_product`
  over the folded row: its inner product with the mark table must be the sum
  of `weights[r] * marks[r]`, and its inner product with the equality factor
  of the point must be the sum of `weights[r] * row_dots[r]`. The first ties
  the folded row to the host's main: a folded row with one wrong element
  always fails, and a wrong folded row that does not depend on the mark
  point passes with probability below `log2(len) / 2^127`. It is the only
  check that sees a wrong copy on the device, from which both passes come
  out wrong and consistent. The second ties the row dots to the folded row:
  the weights come from challenges that are drawn after the dots are fixed
  in the statement, so wrong dots pass with probability below `folding /
  2^127`. A check is skipped only where its value came from the CPU: with
  the dots of the CPU the first check still runs on a folded row of the
  device, and with a folded row of the CPU the second still runs on the dots
  of the device. As with the power rows, the mark point is a function of
  the shape and the challenges are a function of the transcript: the checks
  stand against a device that computes wrongly, not against one that aims
  at them.
  A check that fails retires the `Gpu` (`DeviceRows::distrust`) and the
  first stage starts again on the CPU with a fresh transcript. It retires
  the `Gpu` that held the rows, with its clones; another `Gpu` value for
  the same physical device, from a second `Gpu::detect`, is not retired by
  it. `first_stage` runs at most twice, and it takes no `Rng`, so nothing
  was drawn. A pass
  that the device answers with an error takes the CPU path for that pass
  alone. The proof bytes are those of the CPU prover every time. After a
  retirement the opening goes through the recovery of `Committed::open`,
  which returns `Error::Device` when the device committed to another message
  than the host's, as it does when the upload itself was wrong.
  `Finished::release` still runs the verifier on a proof with a stage on the
  device. The verifier is unchanged, no draw of the `Rng` is added, and a
  prover without a `Gpu` that keeps the main computes no mark, makes no copy
  and runs no check: it runs the code it ran before.
  The device commit takes two sessions. Step one (`Gpu::queue_rows`,
  `Companion::queue`) computes the layout, asks for the memory, allocates,
  uploads, copies the main rows and puts the launches of the encode into the
  queue of the device. Its session ends without a wait
  (`Session::leave_queued`) and it returns a `QueuedRows`, which owns the
  codeword, the quotient scratch and the kept copy. Step two
  (`QueuedRows::finish`) takes a second session, waits for the device
  (`Session::wait_queued`), frees the quotient scratch and gives the
  `DeviceRows`; `Oracle::commit_device` follows as before. Between the two the
  caller holds no lock and no bar, and that is where the marks are computed:
  on the whole pool, or on the caller when `threads()` is 1. They must not run
  inside a session, as the next paragraph says, and beside the upload they
  share the memory of the host with it. `Gpu::encode_rows` and
  `Gpu::encode_rows_keeping` run the two steps back to back. Step one makes
  every launch and every memory request of the commit, in the order of the
  commit in one session, and step two makes none, so a fault that is injected
  at a launch or at a request lands where it did. The injected corruptions of
  the codeword (`Fault::Corrupt`, `Fault::CorruptRow`) move from before the
  wait to after it; they began with a download that waited, so the bytes are
  the same. `Fault::Lose` is also read at the wait of step two, after the real
  wait, because that is where the loss of a device shows between the steps. An
  error of step two gives the commit of the CPU, as an error of the encode
  does.
  A session that ends with work in the queue is new, and four things rested
  on its absence. `Runtime::release` waits for the device before it frees
  (`cuCtxSynchronize`, then `cuMemFree`, both under the lock of the runtime,
  so that nothing is queued between them): that wait was never needed and is
  now what the drop of a `QueuedRows` rests on. Dropped without step two, by
  an error or by a panic that unwinds, it frees its three buffers through
  `release`, so no buffer is freed under a kernel that uses it; a `QueuedRows`
  drops its buffers before its `Gpu`, and `Runtime::unload` waits as well, so
  no module is unloaded under its kernel either. `Session::drop` and
  `Scratch::drop` wait only when their own session launched or copied, which
  is still enough: only the launches of a session name its buffers. And an
  error of a queued launch used to surface in the session that launched it. It
  now surfaces at the first wait of any session, or of a `release`, and each
  of them marks the device as lost for the process (`Session::done`, the
  `dead` flag), so step two refuses and every prover goes to the CPU. Other
  threads may take sessions between the two steps. They allocate buffers of
  their own, the launches of all sessions run in one queue of the context, in
  order, and a download or a wait of another session therefore also waits for
  the encode, where it waited for the lock before. A `Gpu` counts, for the
  sim, the commits that are between their steps (`Gpu::queued_commits`), the
  sessions that start meanwhile (`Gpu::crossings`, counted in
  `Runtime::enter`) and the times the marks were computed (`Gpu::marks`).
  No run sees the waits. With the wait of step two taken out, and with the one
  of `release`, the sim passes on the device: every later call of a commit
  waits on its own, and the free of the driver appears to wait as well. So
  `gpu_commit_waits_before_it_frees` (`src/bin/sim/confined.rs`) reads the
  sources on every machine: the wait stands before the free in
  `Runtime::release`, before the unload in `Runtime::unload`, and before the
  injected corruptions and the drop of the quotient scratch in
  `Queued::finish`; `Session::wait_queued` calls the driver; and `QueuedRows`
  names its buffers before its `Gpu`. It reads spellings, as the other checks
  of that file do.
  A thread that holds a session of the CUDA runtime stays out of the thread
  pool. The runtime has one lock for the process (`Runtime::enter`,
  `Runtime::detached`), and a thread that waits for its own job in the pool
  runs open pieces of the jobs of other threads
  (`help_slot_until_done` in `src/parallel.rs`). When such a piece calls
  the device, as the pieces of the joins of `src/lib.rs` around
  `commit_and_open` and around the drop of an oracle and of the joins of
  `src/claim.rs` around the power rows do, the thread asks for the lock
  that it holds and the process hangs for good. So no host work that uses the
  pool runs inside a session: the marks run between the two sessions of a
  commit and not inside one, and the closures that a session calls only size
  a vector. With `threads()` at 1 a join runs its pieces one after the other
  on the caller, and the session of one piece has ended before the next
  starts. The rule is enforced: `parallel::bar` bars the calling thread
  until its guard is dropped, also by a panic, and `parallel::run` asserts
  that a thread that hands work to the pool is not barred. A `Session`
  holds a bar for its lifetime, and so do the two other process-wide locks
  of the device commit, the one that opens the runtime and the one of the
  warm-up, whose self-test runs under `with_single_thread`. Pool use under
  one of these locks therefore fails at once, on every run and without a
  race. Two checks hold the rule. `parallel_bar_keeps_a_thread_out_of_the_pool`
  pins the bar on every machine: under it a join and a search on two or more
  threads panic with `parallel::BARRED`, a single task and the pieces under
  `with_single_thread` run, bars nest, the bar of one thread does not bar
  another, and it is gone after the guard is dropped and after the panic.
  `gpu_prover_threads_share_the_device` runs the race itself on a machine with
  the GPU, in a child process (`sim --gpu-shared`): one thread commits 2^22
  entries of GF(2^128) with the copy kept 32 times, one proves 2^20 entries 8
  times, and five run joins whose pieces call the device (power rows, commits
  of a second protocol over GF(2^256), drops of device rows) after random
  pauses. Every commitment, proof and sum must be the CPU's, the device
  commits are counted and the `Gpu` stays in use. The check crosses the gap
  between the two steps: the other threads must have started at least 8
  sessions while a commit was between its steps (`Gpu::crossings`; a run
  counts some hundreds), and no commit may be left between its steps at the
  end. The parent stops the child after 240 s and fails with a message that
  says no progress; a run takes about 7 s. With the marks under the lock and
  the assertion off, the child stopped after 1 to 8 of its 40 steps in eight
  runs of eight. With a step two that never returns for its commits, the child
  counts the 8 proofs of its 40 steps and the parent stops it at 240 s.
  The copy costs device memory and a little commit time: rows times length,
  one more row and one 256th of the rows, in elements (546 MiB for
  `polylog-24`), from the commit until the first oracle is dropped. A proof of
  more than one stage drops it when the first stage is opened, beside the rest
  of the proof (the join of `Protocol::prove_evaluation` that drops the
  oracle); a proof of one stage holds it to its end. On an RTX 4090 the copy
  itself was timed inside the commit of `polylog-24`: 0.5 ms on the host for
  the memory query, the allocation and the copy calls, and about 1 ms for the
  copy of 512 MiB on the device. The marks are 22 to 28 ms of work for the CPU
  threads. Between the two steps of the commit they cost no wall time that a
  run shows: on 10 threads of an EPYC 7532 the commit of `polylog-24` takes
  0.3 to 0.5 ms longer with the copy and the marks than without, and that of
  2^24 entries of GF(2^128) about 1 ms, where the commits of five processes
  range over up to 2.5 ms. Where the marks run decides that. As a piece of a
  join beside the device commit, which is what the library did before the two
  steps, they overlap the upload and share the memory of the host with it:
  `polylog-24` then committed in 0.133 s instead of 0.120 s (0.113 s instead
  of 0.102 s with `clmad`) and 2^24 entries of GF(2^128) in 0.097 s instead of
  0.091 s (0.079 s instead of 0.073 s), with the two builds and the one before
  the marks left the session run in turn, five processes of five proofs each.
  Inside the session they cost nothing either, and the rule above forbids
  that.
  `main_terms_min` of `src/gpu/limits.rs` is the least rows times main length
  that is kept: 2^20 for the discrete class, where the two passes and their
  checks take about 0.6 ms instead of 1.2 ms over GF(2^128) and 1.2 ms instead
  of 3.6 ms over GF(2^256). There the copy and the marks add 0.1 ms to the
  commit of 2^20 entries of GF(2^128) and 0.5 ms to that of the 128 rows of
  `sublinear-20`, and nothing that a run shows for `polylog-20`; in the rows
  of 2^20 entries of the README a commit and its proof together take 2 to 5 ms
  less with the copy than without. The limit dates from a build whose marks
  cost wall time. In an earlier one, whose marks cost none, as now, the two
  sides were even at 2^18 over GF(2^128); that point has not been measured
  again and the limit stays where it is. There is none for the unified class.
  It is pinned with the other limits, and `Gpu::lower_main_terms_min` is the
  seam of the sim and only lowers it.
  `src/bin/sim/gpu_mains.rs` holds the checks.
  `gpu_main_host_checks_catch_a_wrong_value` runs the two host checks on
  every machine: the values of the CPU pass, one wrong element of the folded
  row fails the first check at the first, the last and other positions, one
  wrong row dot fails the second, and the fold of a main that differs from
  the marked one in one element fails the first; it also pins the mark point
  as a function of the shape. `gpu_main_models_match_cpu` runs the host
  models of the two device threads and the plans against the portable CPU
  tier on every machine, for every tile length of each shape.
  `gpu_main_passes_match_cpu` compares the device with the portable CPU tier
  on fixed shapes, over both fields and every tier: one row, 300 rows of 16,
  1000 rows of 2, 16 rows of 2^16, 3 rows of 2^18 over GF(2^128), plain and
  zero-knowledge layouts, tiles from one element to the whole row, weights
  and tables with zeros and ones; it counts the launches and the memory
  requests, requires the codeword beside the copy and refuses rows that
  cannot be kept. Streams of their own do both on every seed
  (`gpu_main_model_*`, `gpu_main_passes_*`). `gpu_main_faults_are_refused`
  injects a wrong partial dot and a wrong folded element (`Fault::LieDots`,
  `Fault::LieFold`), `Fault::Fail` at each launch, `Fault::Refuse` and
  `Fault::RefuseOnce` at each memory request of the copy and of the scratch
  buffer, a wrong copy (`Fault::CorruptKept`, which changes the kept
  rows and not the codeword, and `Fault::CorruptUpload`, which changes the
  upload before the copy and the encode), and dots that the device declines
  (`Fault::DeclineDots`: `DeviceRows::row_dots` returns an error without a
  launch, a memory request or a retirement, and the fold still answers).
  In `src/bin/sim/gpu_prover.rs`
  every prover run with the limits at zero also predicts the two launches
  and the two memory requests of the copy, for evaluation proofs and for
  none of the R1CS proofs; `gpu_prover_keeps_above_the_limit` proves 2^20
  entries over both fields above the real limit, without the seam;
  `gpu_prover_lying_passes_are_caught` requires the proof bytes of the CPU,
  a retired `Gpu` and exactly the dispatches up to the second pass from a
  prover whose device lies in either pass or holds a wrong copy, and
  `Error::Device` from one whose upload was wrong;
  `gpu_prover_lone_lying_pass_is_caught` makes one pass lie while the
  other comes from the CPU, so that a check that is skipped because one
  value came from the CPU is seen: a wrong partial dot with the launch of
  the fold failed (`Fault::LieDots` and `Fault::Fail`), and a wrong folded
  element with the dots declined (`Fault::LieFold` and
  `Fault::DeclineDots`; a prover never needs the scratch buffer of the
  dots, because its tile has at least `DOT_PIECE_LEN` elements or the whole
  row, so no refusal of memory sends its dots to the CPU, and every other
  failure of the dots retires the `Gpu` before the fold). Both require the
  proof bytes of the CPU, a retired `Gpu` and the dispatches up to the one
  pass that ran;
  `gpu_prover_refused_copy_falls_back` refuses the memory of the copy once
  and requires the proof bytes of the CPU, a `Gpu` in use and a device
  commit without the two launches. The sweeps of failed dispatches, refused
  memory and a lost device reach the new launches and requests.
  `src/bin/sim/gpu_steps.rs` holds the checks of the two steps.
  `gpu_commit_two_steps_match_cpu` runs them apart on every tier and over both
  fields. Step one must make every launch and every memory request of the
  commit and step two none, and one commit is counted between its steps.
  Meanwhile other users take seven sessions (the power rows, a second commit
  with its block roots and gathered blocks, a memory query), which the `Gpu`
  must count. The codeword, the block roots, the gathered blocks and the fold
  and the dots of the copy must be the CPU's. Without a copy `marks_with` must
  not call its closure. A refusal of memory that starts between the steps must
  not fail step two, which asks for none, and must fail the block roots after
  it. `gpu_commit_dropped_step_frees_the_device` drops a `QueuedRows` without
  step two, with and without the copy: the free memory of the device must be
  what it was before step one, the commit is no longer counted between its
  steps and the next commit is the CPU's. It does the same with a `QueuedRows`
  that holds the last handle of its `Gpu` and reads the memory through a
  second `Gpu`. `gpu_commit_failures_between_steps_fall_back` fails a launch
  of another user of the same `Gpu` between the steps (`Fault::Fail` at the
  power rows): step two must return `Error::Device` without a launch, the
  memory must come back, that `Gpu` must commit no more and a second `Gpu`
  must commit like the CPU. A child process (`sim --gpu-lost-queued`) loses
  the device after step one (`Fault::Lose`): step two must name the loss, and
  that `Gpu` and a second one must refuse to commit.
  `gpu_prover_marks_wait_for_the_copy` (`src/bin/sim/confined.rs`) reads the
  library: `main_marks` is called in `src/witness.rs` alone and once, in the
  closure of `marks_with`, after the call of step one and before `finish`. In
  `src/bin/sim/gpu_prover.rs` every prover run requires that `Gpu::marks()`
  moved by one for a proof that keeps the copy and by none otherwise, and that
  no commit is left between its steps. A dispatch that fails before step one
  of the first commit has made its launches, and a refused copy, must leave
  the marks uncounted, and the sweep of the lost device has a position at the
  wait of step two of the first commit.
- **Paper outputs must match.** `paper/scaling-tables.tex` and
  `paper/frontiers.csv` must equal the output of `zo0k paper`, which the sim
  checks.
- **A wasm tier is invisible to the native sim.** A change to
  `src/arch/*/wasm32.rs`, to a 32-bit code path or to the wasm build flags is
  not done until `./check.sh wasm` has passed. It builds `sim.wasm` and
  `zo0k.wasm` for `wasm32-wasip1` and `wasm32-wasip1-threads` and a `sim.wasm`
  with overflow checks, and `target/release/sim --wasm`
  (`src/bin/sim/wasm.rs`) runs them in node through `wasm/run.mjs`. It needs
  node 24.4 or newer on `PATH` or named in `ZO0K_NODE`. `./check.sh` runs the
  same steps where the wasm targets and node are installed, and its last line
  names the steps it skipped. A trap must never read as a rejection:
  `wasm_runner_reports_traps` pins exit code 134 and the `run.mjs: ...
  RuntimeError` line of the runner with `sim --trap main|worker`, and every
  negative case of the gate requires its error text on stderr and neither
  `panicked` nor `run.mjs:`. A size that adversarial parameters reach on the
  verifier path is computed in u64 or with checked arithmetic by a function
  that takes the pointer width, and a one-off tests it for 32 bits on every
  host (`oracle::leaf_scratch_batch`, `oracle_leaf_scratch_fits`): a 64-bit
  sim cannot see a 32-bit wrap.
  Each of the three `sim.wasm` runs takes the one-offs, the corpus and 200
  fresh seeds (`WASM_FRESH_SEEDS`, and `OVERFLOW_FRESH_SEEDS` for the build
  with overflow checks), and the driver fails a run whose verdict names
  another count. On an M4 Max a run takes about 34 s in node and the three
  run side by side: `./check.sh wasm` takes about 4 minutes from an empty
  `target` directory and about 35 s with the builds in place.
- **A thread of a wasm threads build can see an old memory size.** In node a
  thread learns that another thread grew the shared memory when it next
  enters a function, and a bulk copy or fill into the new pages before that
  traps. `zo0k::growth::GrowthAware` is the global allocator of `zo0k.wasm`
  and `sim.wasm` on wasm32: after every allocation it compares the end of the
  block with the size its thread sees, and a growth of zero pages brings the
  thread up to date. The trap is a race that no single run can rely on, so
  `sim --growth` runs sixteen threads that allocate and copy and fails on a
  block that ends beyond the size its thread sees, and
  `wasm_threads_follow_memory_growth` runs it 32 times in node: without the
  allocator about half of the runs fail. A new binary that runs on wasm needs
  the `#[global_allocator]` lines of `src/bin/zo0k/main.rs`.
- **The wasm kernels use no pointers.** Linear memory has no guard pages, so
  the guard-page check cannot run there. `wasm_kernels_use_no_pointers` reads
  the three wasm kernel files instead: none holds a pointer token, and the
  gf2 lane, whose trait methods are `unsafe fn`, holds no `unsafe` block.
  A check that cannot run on wasm is named `cli_*` or calls
  `report::skip`, and a new skip name goes into the
  lists of `src/bin/sim/wasm.rs`: the wasm gate fails on a skip it does not
  expect.

## Map

| Paper / concern | Module |
|---|---|
| Layout, encodings, communication | `parameters`, `costs` |
| Mask polynomial | `mask` |
| Steps 1–3: mask sum, batching, sumcheck | `sumcheck` |
| Step 4: code switch | `code_switch` |
| Step 5: base case | `base_case` |
| Claims, succinct linear forms | `claim` |
| Reed–Solomon (additive FFT, Cantor basis) | `reed_solomon`, `witness` |
| Merkle commitments | `merkle`, `oracle` |
| Round-by-round soundness | `soundness` |
| Fiat–Shamir, proof of work | `transcript` |
| Query counts and proof-of-work tuning | `tuning` |
| Fields | `field` |
| Hashes | `hash`, `blake3`, `keccak` |
| ISA tiers, cache profiles, per-ISA kernels | `arch` |
| The `Cpu` a protocol runs on | `backend` |
| The `Gpu` a protocol may offload to (Metal, OpenCL on NVIDIA), the device commit, the power rows and the two passes over the kept rows on NVIDIA (CUDA) | `gpu`, `gpu::cuda` |
| Parallelism, JSON, entropy, huge pages | `parallel`, `json`, `entropy`, `pages` |
| Memory growth under the threads of a wasm build | `growth` |
| Protocol composition | `lib.rs` |
| CLI | `src/bin/zo0k/` |
| Simulator | `src/bin/sim/` |
| Wasm gate: driver of `sim.wasm` and `zo0k.wasm` in node | `src/bin/sim/wasm.rs` |
| WASI host for node, the one script file that `lint` accepts | `wasm/run.mjs` |
| Lint | `src/bin/lint/` |
