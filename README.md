# zo0k

*This implementation is an academic prototype and has not been audited. Please use at your own risk.*

A zero-dependency Rust reference implementation of the zero-knowledge IOPP from *Zero-Knowledge IOPPs for Constrained Interleaved Codes*, compiled into a non-interactive argument for multilinear polynomial evaluations (plus an experimental sparse R1CS reduction).

It implements the paper's construction with Reed–Solomon codes (additive FFT over a Cantor basis), unsalted Merkle trees, and Fiat–Shamir. It is generic over the field and hash function, shipping `GF(2^256)` (default) and `GF(2^128)`, with BLAKE3 (default) and Keccak-256. It also includes the soundness/size analysis and reproduces the paper's tables and frontier figure. Field arithmetic is not constant time, and proof encodings may change between versions.

## Quick start

Requires Rust 1.90+.

```sh
./check.sh                                                  # full CI gate (lint, sim, portable, MSRV, cross, Rosetta, wasm)
./check.sh quick                                            # fast loop (lint, fmt, clippy, 100-seed sim)
cargo run --release -- bench --num-variables 20             # standard parameters
cargo run --release -- bench --paper polylog-20             # row from the paper's tables
cargo run --release -- bench --paper polylog-20 --no-zk     # non-ZK baseline comparison
cargo run --release -- bench --paper polylog-20 --seed 0x1  # deterministic proof (not zero-knowledge)
cargo run --release -- bench --num-variables 20 --field gf2_128
cargo run --release -- bench --paper polylog-20 --gpu       # Metal (macOS) or OpenCL/CUDA (NVIDIA)
cargo run --release -- analyze --paper polylog-20           # layout, soundness errors, sizes
cargo run --release -- search --num-variables 20            # search for a parameter schedule
cargo run --release --example evaluation                    # short library example
```

- `bench` commits to a `2^n`-element table, proves an evaluation, verifies it, and prints median + per-repeat times and sizes as JSON. Pass `--out DIR` to save `statement.json` and `proof.bin`, and verify with `zo0k verify DIR`.
- Common flags: `--field gf2_256|gf2_128`, `--hash blake3|keccak256`, `--threads N`, `--isa <ISA>`, `--profile apple-silicon|arm64-generic|x86_64`, `--no-zk` (`Variant::Baseline`), and `--seed S` (deterministic prover randomness, non-ZK). Run `zo0k help` for all options.
- Verification always runs on a single thread; prover parallelism is controlled by `--threads`.
- Bulk kernels dispatch at run time to the best supported ISA tier (`portable`, `aarch64-neon`, `aarch64-neon-aes`, `aarch64-neon-aes-sha3`, `x86_64-sse-pclmul`, `x86_64-avx2-pclmul`, `x86_64-avx2-vpclmul`, `x86_64-avx512-vpclmul`). `.cargo/config.toml` enables carry-less multiply for scalar arithmetic (`+pclmulqdq` / `+aes`); downstream crates should enable it in their own `RUSTFLAGS`.
- **GPU (`--gpu` / `Protocol::with_gpu(Gpu::detect()?)`)**: loads OS frameworks/drivers lazily via `dlopen` (zero build-time dependencies) and produces byte-identical proofs with automatic CPU fallback on errors or device loss.
  - **macOS (Metal)**: offloads PoW (`>= 22` bits) and Merkle trees (`>= 8 MiB` of leaves).
  - **Linux x86-64 (NVIDIA OpenCL + CUDA)**: offloads PoW (`>= 16` bits), BLAKE3 device encode+commit (`>= 4 MiB`), stage power-row sums (`>= 2^23` terms), and the two passes over the first message (`>= 2^20` entries). Device results are host-checked (and device-committed proofs are self-verified before returning). Supports both `clmad` (CUDA 13.3+) and integer `soft` PTX multiplication.
- **Linux huge pages**: `zo0k::pages::advise_huge` hints `MADV_HUGEPAGE` on 2 MiB-aligned interiors of buffers `>= 8 MiB` (`zo0k::pages::vec_with_capacity` does the same for caller-allocated tables).

## Experimental R1CS reduction

Implements the binary-field zero-knowledge R1CS reduction from the paper, composed with a fresh zo0k opening commitment:

```sh
cargo run --release -- r1cs-bench --instance examples/r1cs/instance.json \
    --witness examples/r1cs/witness.json --repeats 3 --out r1cs-proof.bin
cargo run --release -- r1cs-verify --instance examples/r1cs/instance.json \
    --proof r1cs-proof.bin
```

An instance JSON specifies `rows`, `witness_len`, `public`, and sparse `[row, column, value]` triples for `A`, `B`, `C` (field elements are `0`, `1`, or fixed-width little-endian hex). Pass `--params FILE` for explicit trusted opening parameters, or `--security BITS` to derive standard parameters automatically.

Use `r1cs::verify` for local verification, or the three-step deferred workflow (`r1cs::start_verify` → `R1cs::evaluate_public_inputs` → `r1cs::prepare_opening` → `R1cs::evaluate_witness_matrices` → `r1cs::finish_verify`) to time or separate the sparse matrix scans from the polylogarithmic opening check.

## Library

```rust
use zo0k::{Blake3, Field, Gf2_256, Parameters, Protocol, Rng};

fn main() -> Result<(), zo0k::Error> {
    let parameters = Parameters::standard(10, 100, Gf2_256::SIZE)?;
    let protocol = Protocol::<Gf2_256, Blake3>::new(parameters)?;
    let mut rng = Rng::from_entropy();
    let table = rng.fields(1 << 10);
    let point = rng.fields(10);

    let (commitment, witness) = protocol.commit(table, &mut rng)?;
    let (value, proof) = protocol.prove(&commitment, witness, &point, &mut rng)?;
    protocol.verify(&commitment, &point, value, &proof)
}
```

Tables list multilinear evaluations on `{0, 1}^n` in lexicographic order. `prove` consumes `witness` so a commitment's randomness is never reused. `Protocol<F, H>` accepts any `F: RsField` (every `BinaryField` gets the additive FFT automatically) and `H: Hasher` (32-byte domain-separated digests). Use `Protocol::with_variant(parameters, Variant::Baseline)` for the non-ZK variant.

### Parameters

```json
{
  "num_variables": 20,
  "stages": [
    { "folding": 3, "domain_size": 448512, "queries": 87 },
    { "folding": 3, "domain_size": 133120, "queries": 52 },
    { "folding": 3, "domain_size": 50688, "queries": 34 },
    { "folding": 3, "domain_size": 19968, "queries": 26 }
  ],
  "security_bits": 100,
  "pow_bits": 24,
  "johnson_slack": 0.0002
}
```

Each stage commits to `2^folding` Reed–Solomon codewords of length `domain_size` and opens `queries` columns. Optional per-round grinding fields (`sumcheck_pow_bits`, `ood_pow_bits`, `base_case_pow_bits`) are supported and automatically assigned by `tuning::assign_pow_bits` / `Parameters::standard` when needed (e.g., over `GF(2^128)`).

## Performance

### Apple M4 Max (16 threads commit/prove, 1 thread verify)

Paper table rows (`GF(2^256)`, BLAKE3, 24-bit PoW per stage):

| Row | Table | Commit | Prove | Verify | Argument |
|---|---|---|---|---|---|
| `sublinear-20` | 32 MiB | 0.011 s | 0.011 s | 0.69 ms | 544 KiB |
| `polylog-20` | 32 MiB | 0.011 s | 0.058 s | 0.34 ms | 125 KiB |
| `polylog-24` | 512 MiB | 0.19 s | 0.12 s | 0.37 ms | 165 KiB |
| `polylog-26` | 2 GiB | 0.86 s | 0.34 s | 0.38 ms | 182 KiB |

With Keccak-256 on `polylog-20`/`polylog-24`, committing is ~1.5x slower, verifying ~1.6x slower, and proving ~3–5x slower.

With `--gpu` on the M4 Max 40-core GPU (byte-identical commitments and proofs):

| Row | Hash | CPU (Commit / Prove) | `--gpu` (Commit / Prove) |
|---|---|---|---|
| `polylog-20` | BLAKE3 | 0.012 s / 0.113 s | 0.010 s / 0.022 s |
| `polylog-24` | BLAKE3 | 0.190 s / 0.119 s | 0.166 s / 0.078 s |
| `polylog-26` | BLAKE3 | 0.860 s / 0.353 s | 0.757 s / 0.267 s |
| `polylog-20` | Keccak-256 | 0.017 s / 0.235 s | 0.013 s / 0.091 s |
| `polylog-24` | Keccak-256 | 0.254 s / 0.272 s | 0.183 s / 0.115 s |
| `polylog-26` | Keccak-256 | 1.133 s / 0.747 s | 0.780 s / 0.354 s |

### x86-64 CPU and NVIDIA RTX 4090

Commit / prove / verify medians (`bench --paper ROW --seed S`; 32 threads on EPYC 9575F / 9965 with `x86_64-avx512-vpclmul`, 13 threads on EPYC 7452 with `x86_64-avx2-pclmul`):

| Row | Hash | EPYC 9575F | EPYC 9965 | EPYC 7452 |
|---|---|---|---|---|
| `polylog-24` | BLAKE3 | 0.162 s / 0.086 s / 0.54 ms | 0.137 s / 0.102 s / 0.70 ms | 0.824 s / 0.329 s / 0.95 ms |
| `polylog-24` | Keccak-256 | 0.174 s / 0.154 s / 0.85 ms | 0.158 s / 0.192 s / 1.11 ms | 1.070 s / 1.317 s / 1.93 ms |
| `polylog-20` | BLAKE3 | 0.0089 s / 0.025 s / 0.57 ms | 0.013 s / 0.041 s / 0.72 ms | 0.041 s / 0.110 s / 0.96 ms |
| `sublinear-20` | BLAKE3 | 0.010 s / 0.014 s / 0.76 ms | 0.015 s / 0.019 s / 0.99 ms | 0.059 s / 0.056 s / 1.44 ms |

NVIDIA RTX 4090 with `--gpu` (BLAKE3 commit + power rows + first-message passes on 10 threads of an EPYC 7532; `soft` = driver 595.112, `clmad` = driver 620.73 PTX compiler):

| Row | `--gpu` (`soft`, Commit / Prove) | `--gpu` (`clmad`, Commit / Prove) |
|---|---|---|
| `polylog-24` | 0.120 s / 0.117 s | 0.101 s / 0.115 s |
| `polylog-20` | 0.0083 s / 0.032 s | 0.0078 s / 0.031 s |
| `sublinear-20` | 0.0136 s / 0.0069 s | 0.0129 s / 0.0065 s |
| `2^24` entries of `GF(2^128)` | 0.091 s / 0.055 s | 0.074 s / 0.056 s |
| `2^20` entries of `GF(2^128)` | 0.0070 s / 0.016 s | 0.0063 s / 0.015 s |

With Keccak-256 on EPYC 7452 + RTX 4090 (CPU commits, GPU PoW): `polylog-20` proves in `0.077 s` (vs `1.583 s` CPU) and `polylog-24` in `0.356 s` (vs `1.316 s` CPU).

### `GF(2^128)`

Over `GF(2^128)`, the non-query soundness errors are larger, so `zo0k search --field gf2_128` / `Parameters::standard` increases `johnson_slack` and adds per-round grinding (up to `--max-pow-bits`, default 24). M4 Max medians for 100-bit security (BLAKE3):

| Table | PoW Limit | Slack | Commit | Prove | Verify | Argument |
|---|---|---|---|---|---|---|
| `2^20` entries (16 MiB) | 24 | 0.015 | 0.0063 s | 0.12 s | 0.24 ms | 93 KiB |
| `2^20` entries (16 MiB) | 18 | 0.03 | 0.0063 s | 0.048 s | 0.25 ms | 97 KiB |
| `2^24` entries (256 MiB) | 24 | 0.025 | 0.11 s | 0.17 s | 0.38 ms | 129 KiB |
| `2^26` entries (1 GiB) | 24 | 0.03 | 0.45 s | 0.46 s | 0.48 ms | 151 KiB |

## WebAssembly

zo0k builds for `wasm32-wasip1` (single-threaded, runs in Node >= 24.4 and wasmtime), `wasm32-wasip1-threads` (1–64 threads in Node via `wasm/run.mjs`), and `wasm32-unknown-unknown` (library only; use `Rng::from_seed`). Proofs are byte-identical to native builds.

```sh
rustup target add wasm32-wasip1 wasm32-wasip1-threads wasm32-unknown-unknown
cargo build --release --bin zo0k --target wasm32-wasip1
cargo build --release --bin zo0k --target wasm32-wasip1-threads
node wasm/run.mjs target/wasm32-wasip1/release/zo0k.wasm bench --num-variables 18
node wasm/run.mjs target/wasm32-wasip1-threads/release/zo0k.wasm --threads 8 bench --num-variables 18
./check.sh wasm
```

- Build flags live in `.cargo/config.toml` (`+simd128`, `no-vectorize-slp`, 8 MiB stack, 4 GiB max shared memory); downstream crates must pass them directly. Default tier is `wasm32-simd128` (`--isa portable` selects scalar fallback).
- On `wasm32-wasip1-threads`, `zo0k.wasm` and `sim.wasm` install `zo0k::growth::GrowthAware` as `#[global_allocator]` so worker threads observe shared memory growth before bulk copies.
- `wasm32` targets support at most 31 variables and 4 GiB linear memory (~10.1x table size + 9 MiB for the prover: up to `2^23` over `GF(2^256)` and `2^24` over `GF(2^128)`). `wasm/run.mjs` is a minimal Node host for trusted modules (exits 134 on traps); use wasmtime for untrusted modules.

Standard `2^18`-entry medians in Node (`wasm32-simd128`, BLAKE3):

| Field | Threads | M4 Max (Commit / Prove) | EPYC 9965 (Commit / Prove) |
|---|---|---|---|
| `GF(2^256)` | 1 | 0.466 s / 0.094 s (verify 1.5 ms) | 0.986 s / 0.205 s (verify 2.8 ms) |
| `GF(2^256)` | 4 | 0.118 s / 0.029 s | 0.255 s / 0.065 s |
| `GF(2^256)` | 8 | 0.060 s / 0.023 s | 0.129 s / 0.051 s |
| `GF(2^128)` | 1 | 0.238 s / 0.140 s (verify 0.8 ms) | 0.506 s / 0.230 s (verify 1.6 ms) |

## Structure

| Paper / concern | Module |
|---|---|
| Layout, encodings, communication | `parameters`, `costs` |
| Mask polynomial | `mask` |
| Steps 1–3: mask sum, batching, sumcheck | `sumcheck` |
| Step 4: code switch | `code_switch` |
| Step 5: base case | `base_case` |
| Claims, succinct linear forms | `claim` |
| Reed–Solomon codes (additive FFT, Cantor basis) | `reed_solomon`, `witness` |
| Merkle commitments without salts | `merkle`, `oracle` |
| Round-by-round soundness & parameter tuning | `soundness`, `tuning` |
| Fiat–Shamir, proof of work | `transcript` |
| Fields (`GF(2^128)`, `GF(2^256)`) & hashes (BLAKE3, Keccak-256) | `field`, `hash`, `blake3`, `keccak` |
| ISA tiers, cache profiles, `Cpu` | `arch`, `backend` |
| GPU offload (Metal, OpenCL, CUDA PTX) | `gpu`, `gpu::cuda` |
| Threads, JSON, OS entropy, huge pages, wasm growth | `parallel`, `json`, `entropy`, `pages`, `growth` |
| Protocol composition & R1CS | `lib.rs`, `r1cs.rs` |

## Testing

The crate has no unit tests; correctness is established by the deterministic simulator `src/bin/sim`. Each seed exercises random fields, hashes, schedules, tables, points, and adversarial inputs against independent references. Reproduce any seed with `cargo run --release --bin sim -- --seed <seed>`. Regression seeds live in `sim/seeds.txt`. See `AGENTS.md` for contribution rules.

## Implementation choices

- **Fields**: `GF(2^128) = GF(2)[x]/(x^128 + x^7 + x^2 + x + 1)`; `GF(2^256)` extends it by `u^2 + u + x^121`.
- **Domain & encoding**: first `n` elements (binary order) of a Cantor basis span, encoded with the Lin–Chung–Han additive FFT.
- **Unsalted Merkle commitments**: each row carries `t + 1` random seed coordinates for query count `t`; the base-case mask symbol at queried positions is recomputed and authenticated by the verifier.
- **Code switch**: batching weights are powers of a single challenge; the out-of-domain check uses one sample with a uniform nonzero vector on the pad.
- **Fiat–Shamir & PoW**: transcript binds field, hash, parameters, commitment, claim, and all prover messages; PoW finds the smallest 8-byte nonce achieving the target leading zero bits.
- **Soundness**: evaluates the paper's round-by-round errors under the Johnson bound and mutual correlated agreement, dividing each round's error by `2^bits` for its preceding PoW.

## Reproducing the paper's evaluation

`paper/tables.json` and `paper/frontiers.json` store the paper's configurations:

```sh
cargo run --release -- paper
uv run --with reportlab paper/plot_frontiers.py paper/frontiers.csv paper/size-frontiers.pdf
```

`zo0k search --num-variables N [--stages 1] [--no-zk]` runs the same heuristic schedule search (within ~1% of the recorded configurations).

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
