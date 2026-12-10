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
   meaning. `lint` rejects every comment.
2. **No unit tests.** `#[test]`, `#[cfg(test)]`, doctests, and a `tests/`
   directory are banned, and `lint` rejects them. Correctness is established by
   the deterministic simulator `sim` (`src/bin/sim/`), and only by it.
3. **Every change goes through the simulator.**
   - New behaviour → a new check in `src/bin/sim/`. A per-seed check goes in the
     module that matches the area. A deterministic check goes in
     `one_off_checks()` in `main.rs`.
   - A bug found by any means → first reproduce it as a failing seed or check.
     Append the seed to `sim/seeds.txt` as `0x<seed> <check> (<cause>)`, fix the
     bug, and keep the seed forever. A bug must never be able to come back.
   - Prove that a new check works: break the code it guards on purpose, confirm
     `sim` fails, then restore the code.
4. **Zero dependencies.** `[dependencies]` stays empty: std only. If a
   primitive is missing, write it here, verify it against an independent
   reference (published vectors, a differential run against the reference
   implementation in a throwaway harness), and record known answers in
   `src/bin/sim/vectors.rs`. The GPU backend is the one place that reaches
   past std: it calls the operating system's own frameworks (Metal on macOS)
   and the OpenCL library of the NVIDIA driver (Linux on x86-64) through
   `dlopen`. That is still no crate and nothing linked at build time, and
   nothing is loaded until a `Gpu` is asked for.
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
| Simulator gate | `cargo build --release --bins && target/release/sim` |
| Reproduce one seed | `cargo run --release --bin sim -- --seed 0x…` |
| Hunt for bugs with fresh seeds | `target/release/sim --hunt --seconds 600` |
| Remove comments automatically | `cargo run --release --bin lint -- --fix` |

`sim` starts the `zo0k` binary for its CLI checks, so build it with
`--bins`. The gate takes about 35 s. `./check.sh` also runs:

- the simulator again over the portable field arithmetic, which uses no
  carry-less multiplication;
- the MSRV check, `cargo +1.90`: the script reads the version from
  `rust-version` in `Cargo.toml`;
- on a host that is not x86-64, `cargo check` and `cargo clippy -D warnings`
  for `x86_64-unknown-linux-gnu`, so every machine type-checks the x86 code;
- on an Apple-silicon Mac, the simulator built for `x86_64-apple-darwin` and
  run under Rosetta 2, where the detected tier is `x86_64-sse-pclmul`. The
  step prints `SKIP` when Rosetta 2 or the Rust target is missing.

## Invariants that need care

- **Proofs are byte-reproducible.** For a fixed `Rng::from_seed`, proof
  bytes are a function of the statement and the seed only, whatever the thread
  count, the ISA tier and the cache profile, and whether a GPU accelerates the
  proofs of work and Merkle commitments. Do not change the proof format or
  the transcript order unless you mean to. If you do, mirror the change in `src/bin/sim/composed.rs` (an independent
  composed prover). The sim reports when the two are out of step.
- **Known-answer vectors are the only guard against a wrong but
  self-consistent hash.** Never weaken or regenerate `src/bin/sim/vectors.rs`
  from the code under test.
- **The sim uses pub internals.** These are arch, gpu, claim, code_switch,
  mask, witness, sumcheck, base_case, oracle, merkle, transcript, parallel,
  blake3, keccak and json. If you rename one or narrow its visibility, update the sim.
- **Every ISA tier computes the same thing.** A build runs only the best tier
  the machine has, so a bug in any other tier is invisible to the protocol
  checks. `src/bin/sim/isa.rs` runs every kernel of `zo0k::arch::kernels` on
  every tier of `Isa::available()` against scalar references. A new kernel or
  a new tier is not done until that module reaches it on every tier.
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
  that `dispatch_gf2!` gives the tier enable no others. A new tier needs a
  row there.
- **Bulk work runs on the protocol's `Cpu`.** A `Protocol` carries a `Cpu`
  (`src/backend.rs`): an ISA tier and a cache profile. A function that runs a
  bulk kernel takes `cpu: &Cpu` and calls `arch::kernels` with `cpu.isa()` and
  `cpu.profile()`. Field arithmetic is exact, so a call that runs on the
  detected tier instead gives the same bytes, and no run of the code can see
  it. `src/bin/sim/confined.rs` reads the sources and rejects such a call. The
  sim draws the `Cpu` of every seed from the seed, and
  `protocol_proofs_independent_of_cpu` requires the same proof bytes on every
  tier and profile.
- **The GPU computes what the CPU computes.** A `Protocol` uses a GPU only
  when it is given one (`with_gpu`), and then to grind proofs of work and to
  build Merkle trees from the minimum bits and bytes of leaf input that
  `src/gpu/limits.rs` gives the class of the GPU. A discrete GPU (NVIDIA,
  through OpenCL) grinds proofs of work and builds no Merkle trees. Metal and
  OpenCL run one kernel text (`src/gpu/shaders.rs`), and a `Gpu` proves its
  proof-of-work kernel against the CPU before its first search.
  `Gpu::find_pow_nonce` returns
  the smallest nonce of its range and `Gpu::hash_merkle_blocks` computes the
  same subtree roots as the CPU kernels, so commitments and proof bytes do not
  change. The transcript checks each GPU nonce with one hash on the CPU, and
  both paths fall back to the CPU when the GPU fails or has no kernel for the
  hash. No run of the protocol can see where the work was done, so
  `src/bin/sim/gpu.rs` compares GPU searches and Merkle commitments with the
  CPU kernels and reads `Gpu::dispatches()` to require that the GPU did the
  work. On a machine without a GPU these checks pass without running: a GPU
  kernel is not done until the sim has passed on a machine that has one.
- **Paper outputs must match.** `paper/scaling-tables.tex` and
  `paper/frontiers.csv` must equal the output of `zo0k paper`, which the sim
  checks.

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
| Parallelism, JSON, entropy | `parallel`, `json`, `entropy` |
| Protocol composition | `lib.rs` |
| CLI | `src/bin/zo0k/` |
| Simulator | `src/bin/sim/` |
| Lint | `src/bin/lint/` |
