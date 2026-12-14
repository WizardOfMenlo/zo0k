# AGENTS.md

zo0k is a reference implementation of the zero-knowledge IOPP of the paper
*Zero-Knowledge IOPPs for Constrained Interleaved Codes*: a polynomial
commitment for multilinear evaluations over GF(2^128) and GF(2^256), with
BLAKE3 or Keccak-256 Merkle trees and Fiat–Shamir. It is cryptographic code:
a change that keeps honest proofs verifying can still break soundness or
zero knowledge. The simulator exists to catch exactly that.

## Rules

1. **No comments.** Do not write `//`, `///`, `//!` or `/* */` comments, doc
   attributes, or `#` comments in TOML files. Names and structure carry the
   meaning. `lint` rejects every comment and checks `.rs`, `.toml`, and
   `wasm/run.mjs`; other repo files need a row in `LISTED` (`src/bin/lint/walk.rs`).
2. **No unit tests.** `#[test]`, `#[cfg(test)]`, doctests, and a `tests/`
   directory are banned, and `lint` rejects them. Correctness is established by
   the deterministic simulator `sim` (`src/bin/sim/`).
3. **Every change goes through the simulator.**
   - New behaviour → a new check in `src/bin/sim/` (per-seed in the matching
     module, deterministic in `one_off_checks()` in `main.rs`).
   - A bug found by any means → first reproduce it as a failing seed or check,
     append the seed to `sim/seeds.txt` as `0x<seed> <check> [isa=NAME] (<cause>)`,
     fix the bug, and keep the seed forever.
   - Keep draws of existing per-seed modules append-only (or add a new stream in
     `run_scenario`) so corpus seeds keep reproducing their bugs.
   - Prove a new check works by breaking the code it guards, confirming `sim`
     fails, then restoring the code.
4. **Zero dependencies.** `[dependencies]` stays empty: std only. Primitives
   written here must be verified against an independent reference and pinned in
   `src/bin/sim/vectors.rs`. Only three places reach past std (all via standard
   OS libraries, zero build-time dependencies): `entropy` (`getentropy` /
   `ProcessPrng`), `gpu` (`dlopen` for Metal, OpenCL, and CUDA driver loaded
   lazily), and `pages` (`madvise` huge-page hint on Linux).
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
   `main`.

## Commands

| Purpose | Command |
|---|---|
| Full CI gate before pushing | `./check.sh` |
| Fast loop: lint, fmt, clippy, 100-seed sim | `./check.sh quick` |
| WebAssembly gate: wasm builds + node runner | `./check.sh wasm` |
| Simulator gate (500 fresh seeds) | `cargo build --release --bins && target/release/sim` |
| Reproduce one seed | `cargo run --release --bin sim -- --seed 0x…` |
| Hunt for bugs with fresh seeds | `target/release/sim --hunt --seconds 600` |
| Seeds on one tier | `target/release/sim --isa NAME --fresh 100` |
| Remove comments automatically | `cargo run --release --bin lint -- --fix` |

`sim` runs the `zo0k` binary for CLI checks, so build with `--bins`. With `--isa`
the gate runs corpus + fresh seeds and skips one-offs (a tier the host lacks
prints `SKIP` and exits 0). `./check.sh` runs:

- native release build, `lint`, `fmt`, `clippy`, and `sim` (500 fresh seeds;
  `quick` runs 100);
- on x86-64: `nm -C` inline-intrinsic check on `zo0k` and `sim`, plus `sim --isa`
  for lower x86 tiers (`sse-pclmul`, `avx2-pclmul`, `avx2-vpclmul`);
- portable arithmetic build (no carry-less multiply) + `sim --fresh 100`;
- MSRV check (`cargo +<rust-version> check --all-targets`);
- on non-x86-64: `cargo clippy --target x86_64-unknown-linux-gnu -- -D warnings`;
- on Apple Silicon: `x86_64-apple-darwin` build + `sim --fresh 100` under
  Rosetta 2 + `nm -C`;
- WebAssembly checks and `sim --wasm` in Node (where targets and Node >= 24.4
  are installed).

## Invariants that need care

- **Proofs are byte-reproducible.** For a fixed `Rng::from_seed`, proof bytes
  depend only on the statement and seed, regardless of thread count, ISA tier,
  cache profile, or GPU acceleration. Mirror any deliberate format/transcript
  change in `src/bin/sim/composed.rs` and update `RECORDED_PROOFS` in
  `src/bin/sim/fixed_protocol.rs` after verifying across architectures.
- **Verifier is strictly single-threaded.** Verification never dispatches to the
  thread pool (`verifier_is_single_threaded` checks `parallel::dispatches()`).
- **Known-answer vectors guard against self-consistent hash bugs.** Never
  weaken or regenerate `src/bin/sim/vectors.rs` from the code under test. Keep
  the PoW difficulty ladders (13..=32 bits and above the 31-bit filter width).
- **The sim uses pub internals.** `arch`, `gpu`, `claim`, `code_switch`, `mask`,
  `witness`, `sumcheck`, `base_case`, `oracle`, `merkle`, `transcript`,
  `parallel`, `pages`, `growth`, `blake3`, `keccak`, and `json`.
- **Every ISA tier computes the same thing.** `src/bin/sim/isa.rs`,
  `src/bin/sim/fields.rs` (`LaneMethods`), `src/bin/sim/vectors.rs`, and
  `src/bin/sim/guard.rs` (unmapped guard pages) verify every kernel across every
  available tier against scalar/portable references. `nm -C` in `./check.sh`
  rejects out-of-line `core::core_arch` calls. Bulk protocol work runs on the
  protocol's `Cpu` (`cpu.isa()`, `cpu.profile()`).
- **The GPU computes what the CPU computes.** Metal (unified) and OpenCL/CUDA
  (discrete NVIDIA) offload PoW, Merkle trees, device codeword commits, power
  rows, and first-message passes while producing identical proof bytes and
  falling back cleanly to CPU on errors or device loss.
  - Self-tests verify kernels against the portable CPU tier before first use.
  - Threads holding the Metal lock stay out of the thread pool (`parallel::bar`)
    to prevent work-stealing deadlocks.
  - `src/bin/sim/gpu_text.rs` pins OpenCL and PTX text digests (`OPENCL_PROVEN`,
    `PTX_PROVEN`); renew only after passing `sim` on an NVIDIA GPU.
  - Host models (`gpu_commit_model.rs`, `gpu_power.rs`, `gpu_mains.rs`) check
    CUDA launch schedules on every machine.
- **Paper outputs must match.** `paper/scaling-tables.tex` and
  `paper/frontiers.csv` must match `zo0k paper`.
- **WebAssembly and 32-bit targets.** Changes to `src/arch/*/wasm32.rs` or
  32-bit sizing need `./check.sh wasm` (Node >= 24.4). Wasm binaries use
  `zo0k::growth::GrowthAware` as `#[global_allocator]` so worker threads observe
  shared memory growth before bulk copies. Traps must exit 134 with `run.mjs: ...
  RuntimeError`, never look like proof rejections.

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
| GPU offload (Metal, OpenCL, CUDA PTX) | `gpu`, `gpu::cuda` |
| Parallelism, JSON, entropy, huge pages | `parallel`, `json`, `entropy`, `pages` |
| Memory growth under wasm threads | `growth` |
| Protocol composition & R1CS | `lib.rs`, `r1cs.rs` |
| CLI | `src/bin/zo0k/` |
| Simulator & wasm driver | `src/bin/sim/` |
| WASI host for node | `wasm/run.mjs` |
| Lint | `src/bin/lint/` |
