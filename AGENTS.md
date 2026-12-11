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
   system's own frameworks (Metal on macOS) and the OpenCL library of the
   NVIDIA driver (Linux on x86-64) through `dlopen`, and nothing is loaded
   until a `Gpu` is asked for. `pages` declares `madvise` of the same C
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
  through OpenCL) grinds proofs of work and builds no Merkle trees. Metal and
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
| The `Gpu` a protocol may offload to (Metal, OpenCL on NVIDIA) | `gpu` |
| Parallelism, JSON, entropy, huge pages | `parallel`, `json`, `entropy`, `pages` |
| Memory growth under the threads of a wasm build | `growth` |
| Protocol composition | `lib.rs` |
| CLI | `src/bin/zo0k/` |
| Simulator | `src/bin/sim/` |
| Wasm gate: driver of `sim.wasm` and `zo0k.wasm` in node | `src/bin/sim/wasm.rs` |
| WASI host for node, the one script file that `lint` accepts | `wasm/run.mjs` |
| Lint | `src/bin/lint/` |
