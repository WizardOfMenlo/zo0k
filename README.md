# zo0k
*This implementation is an academic prototype, and has not been carefully audited. Please use at your own risk*

A reference implementation of the zero-knowledge IOPP of the paper
*Zero-Knowledge IOPPs for Constrained Interleaved Codes*, compiled into a
non-interactive argument for evaluations of a committed multilinear polynomial.

The crate implements the construction of the paper's section "Full
construction of the zero-knowledge IOPP" with Reed–Solomon codes, Merkle trees
without salts, and the Fiat–Shamir transformation. It is generic over the
field and the hash function, and provides the fields `GF(2^256)` and
`GF(2^128)` and the hash functions BLAKE3 and Keccak-256. The paper's
evaluation uses `GF(2^256)` and BLAKE3, which are the defaults. The crate also
contains the soundness and size analysis behind that evaluation, and
reproduces its tables and figure.

This is research software. It has not been audited, its field arithmetic is
not constant time, and the encoding of its proofs can change between versions.

## Quick start

```sh
./check.sh                                             # lint, simulator, portable arithmetic, MSRV
cargo build --release --bins && target/release/sim    # the deterministic simulator alone
cargo run --release -- bench --num-variables 20        # standard parameters
cargo run --release -- bench --paper polylog-20        # a row of the paper's tables
cargo run --release -- bench --paper polylog-20 --no-zk # non-ZK baseline comparison
cargo run --release -- bench --paper polylog-20 --seed 0x1 # the same proof on every run and machine (not zero-knowledge)
cargo run --release -- bench --num-variables 20 --field gf2_128
cargo run --release -- bench --paper polylog-20 --gpu   # proofs of work, commitments and, on NVIDIA, prover sums on the GPU
cargo run --release -- analyze --paper polylog-20      # layout, errors, sizes
cargo run --release -- search --num-variables 20       # find a schedule
cargo run --release --example evaluation               # a short program on the library
```

`bench` commits to a table of `2^n` field elements, proves an evaluation,
verifies the proof, and reports median times and sizes. With `--out DIR` it
saves the statement and the proof, which `zo0k verify DIR` checks. With
`--seed S` (a 64-bit number, at most 20 decimal digits or `0x` and at most 16
hexadecimal digits) the prover draws its randomness from that seed, so every
repeat, every run and every machine produces the same proof. Such a proof is
not zero-knowledge: the run says so on stderr, reports the seed as
`prover_seed`, and `--out` also writes `prover_seed.txt`. `--profile NAME`
runs the bulk kernels with another cache profile (`apple-silicon`,
`arm64-generic`, `x86_64`) and the report names it as `profile`. Next to the
median times the report lists the time of every repeat in
`commit_seconds_each`, `prove_seconds_each` and `verify_seconds_each`. Every
command takes `--field gf2_256|gf2_128` and `--hash blake3|keccak256`, and
`--threads N` limits the worker threads; zo0k warns on stderr when N exceeds
the CPUs available to the process. Verification always runs on the calling
thread (`verifier_is_single_threaded` in `sim` checks that verification
dispatches no worker jobs). `--serial-verifier` is still accepted on
`bench`, `verify`, `r1cs-bench`, and `r1cs-verify` and reports
`verifier_threads: 1`, without changing SIMD, prover threading, or the proof
format. Pass `--no-zk` to `bench`,
`r1cs-bench`, `r1cs-verify`, `analyze`, or `search` to run the non-ZK baseline
protocol (`Variant::Baseline`) without row seeds, sumcheck masks, code-switch
auxiliary/pad blocks, base-case masks, or R1CS reduction masks; `verify` reads
the variant from `statement.json`. Library users can construct the baseline
protocol with `Protocol::with_variant(parameters, Variant::Baseline)` and
`Parameters::standard_for(..., Variant::Baseline, ...)`, and wrap any
synchronous call in `zo0k::parallel::with_single_thread`; the limit
applies only to that call on the current thread. Run `zo0k help` for all options.

Building needs Rust 1.90 or later and a 64-bit or 32-bit target; a 32-bit
target such as wasm32 takes at most 31 variables. Bulk kernels dispatch at
run time to the best instruction-set tier supported by the machine (`portable`,
`aarch64-neon`, `aarch64-neon-aes`, `aarch64-neon-aes-sha3`,
`x86_64-sse-pclmul`, `x86_64-avx2-pclmul`, `x86_64-avx2-vpclmul`,
`x86_64-avx512-vpclmul`), and `bench`, `verify`,
`r1cs-bench`, and `r1cs-verify` accept `--isa <ISA>` (and library users can
pass `Protocol::with_cpu`) to pin a tier. On x86-64 the tier is detected when
the program runs, whatever the build flags: `x86_64-sse-pclmul` needs
PCLMULQDQ, SSE4.1 and SSSE3, `x86_64-avx2-pclmul` needs AVX2 as well,
`x86_64-avx2-vpclmul` adds VPCLMULQDQ, and `x86_64-avx512-vpclmul` adds
AVX-512 F, VL, BW and DQ.
Scalar field arithmetic uses carry-less multiplication instructions
(PCLMULQDQ on x86-64, PMULL on AArch64) when the build enables them, and a slow
portable implementation otherwise. `.cargo/config.toml` enables them. That file
applies to builds in this repository only: a crate that depends on this one has
to enable them itself, with `RUSTFLAGS="-C target-feature=+pclmulqdq"` on x86-64
and `RUSTFLAGS="-C target-feature=+aes"` on AArch64, or with
`RUSTFLAGS="-C target-cpu=native"`. On x86-64 these flags choose the scalar
arithmetic only: they do not change the tier of the bulk kernels.

On macOS the prover can offload proofs of work and large Merkle commitments to
the GPU, through Metal: pass `--gpu` to `bench` or `r1cs-bench`, or give a
protocol a GPU with `Protocol::with_gpu(Gpu::detect()?)`. The commitments and
proofs are byte for byte those of the CPU prover, and the reports name the GPU
and count its dispatches. Only proofs of work of at least 22 bits and Merkle
trees with at least 8 MiB of leaf data go to the GPU: below those thresholds
the CPU is done before the GPU wakes up. The crate still has no dependencies
and links nothing more. It loads the system frameworks at run time, when a GPU
is first asked for, which takes about 25 ms, and compiles a hash kernel when it
is first used, which takes about 0.1 s the first time and a few milliseconds
once the system has cached the kernel.
Threads may share one `Gpu`. A thread that holds the lock of the Metal device
does no work on the thread pool: a proof-of-work search holds it for one
command, and a Merkle commitment only to take its staging buffers and to put
them back. Commitments of several threads copy their rows side by side, each
into buffers of its own, and the device keeps one set of buffers afterwards.

On Linux on x86-64 with an NVIDIA GPU the same `--gpu` and `Gpu::detect()`
offload proofs of work of at least 16 bits, through OpenCL, and, through
CUDA, BLAKE3 commitments to codewords of at least 4 MiB, the power rows of
a stage from 2^23 terms on and the two passes over the first message of an
evaluation proof from 2^20 entries on, as described below.
A Merkle tree over rows that the CPU encoded stays on the CPU there: a
discrete GPU would have to copy the leaves over the bus, and the wide hash
kernels of the CPU are done first.
zo0k loads the OpenCL library of the NVIDIA driver (`libnvidia-opencl.so.1`)
at run time, when a GPU is first asked for, and needs no OpenCL loader and no
CUDA toolkit. The OpenCL context, queue, buffer and kernels are created once
and live until the process ends: zo0k releases none of them, and a start that
fails half way leaves what it had created. A driver that reports a failure
sends the work back to the CPU, and the process then asks the device for
nothing more; a driver that does not return hangs the prover, because zo0k
waits for a dispatch without a deadline. Both systems run the same kernel
text, and a GPU has to reproduce known answers of the CPU before its first
search, one of them above 2^32. The prover checks every nonce of the GPU with
one hash on the CPU: that shows the nonce is valid, and that it is the
smallest one, which the equal proof bytes need, rests on those known answers
and on the simulator's run on a machine with the GPU. On other systems
`Gpu::detect` returns `None`.

On the same machines the prover also encodes and commits on the GPU. A stage
with a BLAKE3 Merkle tree and a codeword of at least 4 MiB uploads its
message rows. The device converts and Reed–Solomon encodes them, keeps the
codeword, hashes the Merkle leaves and the lower levels of the tree and
returns the block roots, and the CPU builds the levels above. When the
queries are known, the prover reads the opened blocks back, hashes them on
the CPU, requires the block roots of its commitment and only then writes the
columns into the proof. Commitments and proofs stay byte for byte those of
the CPU prover. The path goes through the CUDA driver library
(`libcuda.so.1`, loaded at the first device commit, with no CUDA toolkit),
and a GPU has to reproduce the CPU on a few small inputs before its first
encode. Commitments with Keccak-256 stay on the CPU. The library offers the
same steps on their own: `Gpu::encode_rows`, `DeviceRows::block_roots` and
`DeviceRows::read_blocks`.

The device also takes one sum of the prover. When a stage ends, the prover
adds a row of powers `scale * base^i` to its next claim for the
out-of-domain point and for every query of the stage: 81 rows of 2^20
elements for `polylog-24`, 82 ms of a proof of 191 ms on 10 threads of an
EPYC 7452. When rows times length reach 2^23, the device computes the sum of
those rows and the CPU downloads it once, while its threads do the rest of
the step. That works for both fields and both hashes. The prover checks the
sum before it uses it: it derives a point from the rows with BLAKE3,
evaluates the downloaded vector at that point and compares with the closed
form of the same sum, which costs 2.5 ms for 2^20 elements of GF(2^256). A
wrong sum that does not depend on the point passes with probability below
2^-99. A sum that fails the check sends the step to the CPU and the GPU is
used no more; any error of the device sends the step to the CPU as well.
The proof stays byte for byte that of the CPU prover. The point is a
function of the rows, so the check stands against a device that computes
wrongly, not against one that aims at the point. Below 2^23 terms the CPU
is done before the device has answered. `Gpu::power_rows` offers the step
on its own.

The device also takes the two passes that an evaluation proof makes over its
whole first message. Before the first round the prover needs the inner product
of every row of the message with the equality table of the point, and after
the last round of the first stage it folds the rows into one: for the 16 rows
of 2^20 elements of `polylog-24`, about 27 ms and 30 ms on 10 threads of an
EPYC 7542. When `Protocol::commit` commits on the device and the table has at
least 2^20 entries, the device keeps a copy of the message rows beside the
codeword, with room for the two results. It makes the copy itself, before the
encode. The copy takes the bytes of the table once more, one row and a 256th
of the table: 546 MiB of device memory for `polylog-24`, from the commit
until the proof has opened its first stage. The prover then frees it with the
first codeword, beside the rest of the proof. A proof of one stage holds both
to its end, and a witness that is never proved until it is dropped. The copy
itself adds 1 to 1.5 ms to the commit of `polylog-24` and up to 0.5 ms to one
of 2^20 entries. For the first pass the prover uploads a table of 256 or 512
weights, the device sums pieces of 256 elements and the host finishes the
inner products: 3.9 ms. For the second it uploads the fold weights and
downloads the folded row once: 7.9 ms, most of it for the new vector of the
host and the download of 32 MiB.

The host uses neither result unchecked, and it checks them against its own
copy of the message. The commit on the device runs in two steps: the first
uploads the message and hands the encode to the device, the second waits for
the codeword. Between the two, while the device encodes, the CPU threads
compute one number for each row: its inner product with the equality table of
a point that the shape of the message fixes. The host would wait at that
point, so the copy and the numbers together add about 1 ms or less to the
commit, as the tables below show, and the numbers are computed only when the
device kept the copy. After the last round the prover requires two equations
over the folded row, one inner product each, 3 ms together for 2^20 elements
of GF(2^256): the folded row against those numbers, and the inner products of
the device against the folded row. A folded row with one wrong element always
fails the first equation, which is also the one that sees a wrong copy on the
device. A wrong folded row that does not depend on the point, and wrong inner
products, pass with probability below 2^-122. A check that fails sends the
first stage back to the CPU with a fresh transcript, and the GPU is used no
more; an error of the device sends that pass to the CPU. The proof stays byte
for byte that of the CPU prover, and the verifier is unchanged. If the device
had committed to another message than the host's, the prover finds that when
it opens the commitment and returns `Error::Device`, as described below. As
with the power rows, the point and the challenges are functions of data that
the device has, so the checks stand against a device that computes wrongly,
not against one that aims at them. When the device has no memory for the copy,
it commits without it and the CPU makes the passes. A commitment with
Keccak-256, a later stage and the R1CS path keep nothing.
`Gpu::encode_rows_keeping`, `DeviceRows::row_dots` and `DeviceRows::fold_rows`
offer the steps on their own, and `Gpu::queue_rows` and `QueuedRows::finish`
the two steps of the commit.

A device that fails does not fail the proof. An error before the root is
known gives the commitment of the CPU. After that the codeword exists on the
device only, so the prover keeps the message of such a stage until the stage
is opened. If the device has failed by then, the prover encodes and commits the
message on the CPU, requires the root that it has already sent, and opens
the rows on the host. The first message of an evaluation proof is kept as it
is. A later stage, and the first stage of an R1CS proof, folds its message in
place and takes a copy first: about 3 ms for 32 MiB, and 21 ms for the
512 MiB of an R1CS witness of 2^24 elements of GF(2^256), under 1% of the
time of that proof. A commitment on the CPU keeps nothing and copies nothing.
One failure is an error: when the CPU gets another root, the device had
committed to a codeword that the CPU does not reproduce, that root is
already in the transcript, and `Protocol::prove` returns `Error::Device` and
uses the GPU no more.

The prover verifies its own proof when a stage of it was committed on the
device, in `Protocol::prove` and in `r1cs::prove`, before it returns the
proof. The check of the opened blocks compares the device with itself, so it
does not see a device that commits to a wrong codeword and never fails. The
verifier does, for every column that is opened: the wrong column is fixed
before the fold weights are drawn, so it fails the verifier's check except
with negligible probability. That proof is not returned: the call gives
`Error::Device` and the GPU is used no more. A proof that is returned
therefore discloses only columns that the honest prover would disclose. What
remains is wrong data at positions that no query opens. The root is then not
the one of the CPU and the proof is not byte for byte that of the CPU. It
verifies and holds no wrong column, but the hashes on its Merkle paths are
hashes of what the device held at those positions. Only the self-test of the
device and the simulator's run on a machine with the GPU stand against that.
The verification costs its own time: on the machine of the first GPU table
below 0.9 ms for `polylog-20` and `polylog-24`, inside the spread of their
proving times, and 1.6 ms for `sublinear-20`, which proves in 12.6 ms
instead of 11.1 ms. On the R1CS path the verifier also evaluates the
matrices, and that run has not been timed. A proof with every stage on the
CPU is not verified by the prover and costs what it did.

A device without free memory is not a failed device. The stage is committed on
the CPU, the GPU stays in use and the next stage asks again, also when the
memory runs out during the first commit of the process. When the CUDA side
cannot start, the warning of `--gpu` names the cause: the driver library that
does not load, `cuInit` that fails, or no device or two devices with the name
of the OpenCL device. As with OpenCL, a driver that does not return hangs
every prover of the process: the device commit waits without a deadline, and
one lock serves the process. Threads that prove on one GPU take turns at that
lock, and a thread that holds it does no work on the thread pool. A commit
takes it twice, to start the encode and to wait for it, and not in between.
zo0k frees device memory without clearing it, so a message and its codeword
stay in the memory of the GPU until it is used again. On a device that is
nearly full, whether a stage commits on the device can depend on when the
codeword of the stage before is freed; the bytes of the proof do not.

The device multiplies in the field in one of two ways. One uses the
carry-less multiply instruction of PTX (`clmad`), which the driver builds
from CUDA 13.3 on. The other uses integer instructions only and loads on
every driver. A `Gpu` takes the first when its driver builds it. The reports
of `bench` and `r1cs-bench` carry `gpu_commits`, the commitments of the
timed proofs that ran on the device, and `gpu_commit_tier`: `clmad`, `soft`,
or `none` when the device commits to nothing.

In `bench` on such a machine a commit that stays on the CPU (a codeword
below 4 MiB, or Keccak-256) can read slower with `--gpu` (about 94 ms
against 61 ms for `polylog-20` with Keccak-256 on 13 threads of an EPYC
7452) although it runs the same code on the CPU: grinding on the CPU
leaves the cores at full clock for the commit of the next repeat, and with the
proofs of work on the GPU a governor that follows the load (`schedutil`) keeps
them near 2 GHz instead of 3 GHz.

On Linux the prover asks for transparent huge pages for its codewords:
`zo0k::pages::advise_huge` calls `madvise` with `MADV_HUGEPAGE` on the part of
a buffer that is aligned to 2 MiB, for buffers of at least 8 MiB. Where the
system setting is `madvise`, which most distributions ship, a codeword of 2 GiB
then takes about a thousand page faults instead of half a million, and freeing
it no longer holds up the stage that runs beside it. The call is a hint. It
changes no byte of a commitment or a proof, it does nothing where the setting
is `never` and on other systems, and a failure is ignored. The table given to
`Protocol::commit` is the caller's allocation: allocate it with
`zo0k::pages::vec_with_capacity`, as `zo0k bench` does, and it gets huge pages
too. With glibc, `GLIBC_TUNABLES=glibc.malloc.hugetlb=1` does the same for
every large allocation of a process. `madvise` is declared by hand and comes
from the C library that std links: the crate still has no dependencies.

## Experimental R1CS reduction

The two commands below implement the binary-field specialization of the
paper's section “Zero-knowledge reduction from R1CS” and apply zo0k to its
output claim. The input is three sparse matrices over the selected field,
public inputs, and the prover's witness. The same fresh commitment holds
the witness and the reduction's masks and is used for the zo0k opening.

```sh
cargo run --release -- r1cs-bench --instance examples/r1cs/instance.json \
    --witness examples/r1cs/witness.json --repeats 3 --out r1cs-proof.bin
cargo run --release -- r1cs-verify --instance examples/r1cs/instance.json \
    --proof r1cs-proof.bin
```

The instance JSON fields are `rows`, `witness_len`, `public`, `A`, `B`,
and `C`. A matrix is a list of zero-based `[row, column, value]` triples.
The input columns are the public input followed by the witness; the code
pads the row and column domains to the sizes used by the paper. Repeated
entries are added; sparse ordering, explicit zeros, and repeated entries that
cancel do not affect the instance digest. Each field element is either the JSON integer 0 or 1 or the
fixed-width hexadecimal encoding used by `bench --out` (64 digits over
GF(2^256), least significant byte first). The witness file is an array of
field elements and is not required for verification.

The verifier accepts the instance and opening parameters from the caller,
not from the proof. When using explicit opening parameters, give the same
trusted `--params` file to both commands. Otherwise the commands derive
standard parameters for the padded commitment, reserving one additional
opening bit for composition. The selected `--security` (or the trusted
parameter file's target) is checked against the composed round-by-round
bound.

Use `r1cs::verify` for complete local verification. For benchmarks or
separate in-process verification steps, the library exposes the workflow
below. The evaluation objects are tied to their originating request; they
are not serialized claims for an external evaluator:

1. `r1cs::start_verify` verifies the R1CS sumcheck and returns its point
   `alpha()`. `R1cs::evaluate_public_inputs` computes the contributions of
   the public-input columns at that point.
2. `r1cs::prepare_opening` verifies the zo0k opening up to the final
   linear equality. It returns a request that includes the folding
   challenges and the authenticated disclosed row from the base case.
3. `R1cs::evaluate_witness_matrices` computes the scalar contribution from
   the witness columns by scanning the sparse entries. `r1cs::finish_verify`
   checks the final equality after checking that the evaluations answer
   that request.

The verifier does not materialize or fold a witness-length coefficient
vector. The cost of the two public matrix scans is reported separately as
`public_matrix_evaluation_seconds`. With the paper's polylogarithmic
zo0k schedule, the other steps are polylogarithmic in the instance size.
The sublinear-verifier schedule still has its usual larger base case.
Instance parsing, hashing the public instance, and constructing the
protocol parameters happen before the timing runs.

The CLI reports separate opening, reduction, and composed round-by-round
bounds. The reduction uses the initial code's list-size bound and adds the
errors for zerocheck, the degree-five sumcheck (with the last challenge
outside `{0, 1}`), and the degree-three batching polynomial. Do not
interpret these numbers as end-to-end Fiat–Shamir security. This is research
code, not an audited production SNARK. Fresh commitment and random-oracle
caveats from the base implementation still apply. An incomplete deferred
check is not successful verification.

## Library

```rust
use zo0k::{Blake3, Field, Gf2_256, Parameters, Protocol, Rng};

fn main() -> Result<(), zo0k::Error> {
    // Tables of 2^10 entries, 100 bits of security.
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

The command-line tool adds no dependencies to those of the library: it parses
its arguments by hand and reads and writes JSON with the module `zo0k::json`.

A table lists the values of a multilinear polynomial on `{0,1}^n` in
lexicographic order, and `prove` returns the value of that polynomial at the
point together with the proof. A commitment can be opened once: `prove`
consumes the witness, because the protocol is zero knowledge on fresh inputs,
that is, when the randomness of the commitment has not been used by another
proof.

### Fields and hash functions

`Protocol<F, H>` works for every field `F: RsField` and hash function
`H: Hasher`.

* A `Field` supplies arithmetic, an encoding and uniform sampling. An
  `RsField` also has Reed–Solomon codes: evaluation points and an encoder.
  Every `BinaryField`, a field that contains `GF(2^128)`, is an `RsField`
  through the additive FFT of `reed_solomon`. A field of another kind
  implements `RsField` with its own encoder.
* A `Hasher` is an incremental hash function with 32-byte digests and one
  independent function per `Domain` (Merkle leaves, Merkle nodes, transcript,
  challenges, proof of work). Merkle trees, the Fiat–Shamir transformation and
  the proof of work are built from it.

The soundness error depends on the size of the field, so parameters are
checked against the field of the protocol.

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

Stage `i` has an oracle of `2^folding` rows, each a codeword of a Reed–Solomon
code of length `domain_size`, and is queried `queries` times. Every stage but
the last is a sumcheck followed by a code switch, and the last is a sumcheck
followed by the base case. One stage gives the paper's sublinear protocol.

`pow_bits` is the number of bits of the proof of work before every round of
queries. Three further proofs of work are optional and absent above: a stage
can set `sumcheck_pow_bits`, for a proof of work before each folding challenge
of its sumcheck, and `ood_pow_bits`, for one before the out-of-domain sample of
its code switch; `base_case_pow_bits`, next to `pow_bits`, is for one before
the combination challenge of the base case. A small field needs them; see
[`GF(2^128)`](#gf2128).

The soundness analysis divides the error of a round by `2^bits` for the proof
of work that precedes it. Parameters are accepted only if the sum of these
quotients over the field of the protocol is at most `2^-security_bits`.
`analyze --optimize-queries` (or `tuning::optimize_queries`) chooses the query
counts of a schedule, `tuning::assign_pow_bits` its optional proofs of work,
and `Parameters::standard` a whole schedule.

## Performance

Median times on an Apple M4 Max (commit and prove on 16 threads, verify on
one thread), for rows of the paper's tables. Proving includes 24 bits of proof
of work per stage, which takes most of the proving time on small tables.

| Row | Table | Commit | Prove | Verify | Argument |
|---|---|---|---|---|---|
| `sublinear-20` | 32 MiB | 0.011 s | 0.011 s | 0.69 ms | 544 KiB |
| `polylog-20` | 32 MiB | 0.011 s | 0.058 s | 0.34 ms | 125 KiB |
| `polylog-24` | 512 MiB | 0.19 s | 0.12 s | 0.37 ms | 165 KiB |
| `polylog-26` | 2 GiB | 0.86 s | 0.34 s | 0.38 ms | 182 KiB |

With Keccak-256, on `polylog-20` and `polylog-24`, committing takes about half
again as long, verifying about 1.6 times as long, and proving about three to
five times as long.

With `--gpu` the 40-core GPU of that machine accelerates proofs of work and
large Merkle commitments (double-buffered over pre-pinned shared staging).
Median commit and proving times with identical commitments and proofs:

| Row | Hash | CPU (Commit / Prove) | With the GPU (Commit / Prove) |
|---|---|---|---|
| `polylog-20` | BLAKE3 | 0.012 s / 0.113 s | 0.010 s / 0.022 s |
| `polylog-24` | BLAKE3 | 0.190 s / 0.119 s | 0.166 s / 0.078 s |
| `polylog-26` | BLAKE3 | 0.860 s / 0.353 s | 0.757 s / 0.267 s |
| `polylog-20` | Keccak-256 | 0.017 s / 0.235 s | 0.013 s / 0.091 s |
| `polylog-24` | Keccak-256 | 0.254 s / 0.272 s | 0.183 s / 0.115 s |
| `polylog-26` | Keccak-256 | 1.133 s / 0.747 s | 0.780 s / 0.354 s |

Running flat out, the GPU tries about 9.8 billion BLAKE3 nonces a second and
1.1 billion Keccak-256 nonces a second, and builds 2 GiB Merkle trees in ~25 ms
(BLAKE3, 2.4x CPU) and ~35 ms (Keccak-256, 3.5x CPU). A single small proof sees
less than peak PoW throughput because the GPU slows its clock when it idles
between proofs of work and takes several milliseconds of load to ramp back up.

### x86-64

On x86-64 the tier is detected when the process starts, from
`x86_64-sse-pclmul` up to `x86_64-avx512-vpclmul`, and `--isa NAME` selects a
weaker one. Median times of `bench --paper ROW --seed S` in five processes,
each the median of six proofs, on rented containers of shared hosts that ran
other jobs at the time: 32 threads of an AMD EPYC 9575F (Zen 5) and of an EPYC
9965 (Zen 5c), both on `x86_64-avx512-vpclmul`, and 13 threads of an EPYC 7452
(Zen 2) on `x86_64-avx2-pclmul`. Between the processes of one build the times
ranged over up to 7% of their median on the EPYC 9575F and up to 28% on the
other two. The seed is fixed because the proving time depends on the proofs of
work: `S` is 0x2e for `polylog-24`, 0xa for `polylog-20` and 0x6b for
`sublinear-20` with BLAKE3, and 0x4 for `polylog-24` with Keccak-256. Commit /
prove / verify:

| Row | Hash | EPYC 9575F | EPYC 9965 | EPYC 7452 |
|---|---|---|---|---|
| `polylog-24` | BLAKE3 | 0.162 s / 0.086 s / 0.54 ms | 0.137 s / 0.102 s / 0.70 ms | 0.824 s / 0.329 s / 0.95 ms |
| `polylog-24` | Keccak-256 | 0.174 s / 0.154 s / 0.85 ms | 0.158 s / 0.192 s / 1.11 ms | 1.070 s / 1.317 s / 1.93 ms |
| `polylog-20` | BLAKE3 | 0.0089 s / 0.025 s / 0.57 ms | 0.013 s / 0.041 s / 0.72 ms | 0.041 s / 0.110 s / 0.96 ms |
| `sublinear-20` | BLAKE3 | 0.010 s / 0.014 s / 0.76 ms | 0.015 s / 0.019 s / 0.99 ms | 0.059 s / 0.056 s / 1.44 ms |

The same rows against the library of commit `0a6408a`, whose x86-64 build
used SSE and PCLMULQDQ only, run alternately with the current one. Commit /
prove, times faster:

| Row | Hash | EPYC 9575F | EPYC 9965 | EPYC 7452 |
|---|---|---|---|---|
| `polylog-24` | BLAKE3 | 2.6x / 5.8x | 3.8x / 6.0x | 1.4x / 4.4x |
| `polylog-24` | Keccak-256 | 3.4x / 8.0x | 4.7x / 8.2x | 1.4x / 2.4x |
| `polylog-20` | BLAKE3 | 3.0x / 10.6x | 2.6x / 8.7x | 1.9x / 7.3x |
| `sublinear-20` | BLAKE3 | 2.7x / 5.4x | 2.5x / 5.9x | 1.3x / 4.0x |

Verifying is 1.4 to 1.9 times faster. On one thread of the EPYC 9575F,
`polylog-20` commits in 0.064 s and proves in 0.283 s, 5.4 and 16.6 times
faster, in two processes of two proofs each. The older library was measured
through a copy of today's `bench`, which takes `--seed`. That build is not in
the repository: the gains are not gated and not reproducible from the
repository alone.

With `--gpu` an NVIDIA GeForce RTX 4090 takes the proofs of work and, with
BLAKE3, the commitments. The GPU tables of this section are from machines
with that GPU, driver 595.112 and different CPUs, and each table names its
machine. Commit and proving times with BLAKE3 on 7 threads of an
AMD EPYC 7402 (Zen 2, `x86_64-avx2-pclmul`) with an RTX 4090 and driver
595.112, each the median of five proofs in one process, with identical
commitments and proofs. The
seeds are those above, and 0x4 for `bench --num-variables N --field gf2_128`.
The middle column is the library before it committed on the device, when the
GPU took the proofs of work only. Commit / prove:

| Row | CPU | `--gpu`, proofs of work only | `--gpu` |
|---|---|---|---|
| `polylog-24` | 0.888 s / 0.493 s | 0.890 s / 0.361 s | 0.118 s / 0.210 s |
| `polylog-20` | 0.050 s / 0.168 s | 0.052 s / 0.041 s | 0.0082 s / 0.046 s |
| `sublinear-20` | 0.053 s / 0.044 s | 0.066 s / 0.019 s | 0.013 s / 0.013 s |
| `2^24` entries of `GF(2^128)` | 0.910 s / 0.322 s | 0.909 s / 0.133 s | 0.089 s / 0.118 s |
| `2^20` entries of `GF(2^128)` | 0.049 s / 0.045 s | 0.049 s / 0.012 s | 0.0068 s / 0.017 s |

The last column is with the multiply in integer instructions: driver
595.112 does not build `clmad`. With the PTX compiler library
of driver 620.73 in the place of the installed one the same GPU builds it,
and `polylog-24` commits in 0.099 s and proves in 0.208 s, and `2^24`
entries of `GF(2^128)` in 0.072 s and 0.118 s. The three small rows commit
0.5 to 0.7 ms faster and prove as before.

`polylog-20` and `2^20` entries of `GF(2^128)` prove 5 ms slower in the
last column than in the middle one. The reason is the one given in the quick
start: the commit no longer keeps the cores busy, and they have clocked down
when the proof starts. In a build that keeps every thread busy for 45 ms
between the commit and the proof, the two rows prove in 0.030 s and 0.012 s.

That table is from before the device summed the power rows of a stage. On
10 threads of an AMD EPYC 7452 (Zen 2, `x86_64-avx2-pclmul`) with an RTX
4090 and driver 595.112, `--gpu` before that step and now, each the median of three
processes of five proofs, the two builds run in turn, with the seeds above.
Commit / prove:

| Row | `--gpu` before | `--gpu` now |
|---|---|---|
| `polylog-24` | 0.120 s / 0.197 s | 0.119 s / 0.152 s |
| `polylog-20` | 0.0088 s / 0.046 s | 0.0092 s / 0.037 s |
| `sublinear-20` | 0.013 s / 0.012 s | 0.013 s / 0.012 s |
| `2^24` entries of `GF(2^128)` | 0.089 s / 0.107 s | 0.092 s / 0.071 s |
| `2^20` entries of `GF(2^128)` | 0.0070 s / 0.019 s | 0.0069 s / 0.018 s |

The commits are the same code in both columns. `sublinear-20` and `2^20`
entries of `GF(2^128)` have no stage of 2^23 terms and send nothing more to
the device: the largest step of the second is 73 rows of 2^16 elements, where
the device and the CPU both take about 4 ms. In `polylog-24` the step of 81
rows of 2^20 elements of GF(2^256) takes 28 to 36 ms instead of 75 to 82 ms.
The kernel is done in under 6 ms, while the host makes the vector for the
sum. The download of 32 MiB takes 3 to 7 ms, the table of the host and the
device memory 5 to 9 ms, the check 2.5 ms, and the CPU then adds the sum and
computes the round in about 4 ms. In `polylog-20` the step of 88 rows of
2^17 takes 7 to 12 ms instead of 19 to 22 ms, and with 74 rows of 2^20
elements of GF(2^128) 13 to 17 ms instead of 43 to 52 ms. For `polylog-24`,
`polylog-20`, `2^24` entries of `GF(2^128)` and `polylog-20` with
Keccak-256, the proof that `bench --out` saves is the same file without
`--gpu`, with it, and with it and the `clmad` multiply. With the PTX
compiler library of driver 620.73, which builds `clmad`, the three rows
that changed read 0.099 s / 0.195 s before and 0.100 s / 0.148 s now for
`polylog-24`, 0.0078 s / 0.046 s and 0.0085 s / 0.033 s for `polylog-20`,
and 0.071 s / 0.106 s and 0.073 s / 0.072 s for `2^24` entries of
`GF(2^128)`. A prover without a GPU runs the code it ran before:
`polylog-24` proves in 0.140 s and `polylog-20` in 0.076 s on 16 threads of
an M4 Max, as before the change (0.141 s and 0.075 s).

Both tables are from before the device took the two passes over the first
message. On 10 threads of an AMD EPYC 7532 (Zen 2, `x86_64-avx2-pclmul`)
with an RTX 4090 and driver 595.112, on a machine that gives the process
10.2 CPUs, `--gpu` in three states of the library: at commit `8e57041`,
where the device commits, with the power rows on the device as well, and
now. Each is the median of five processes of five proofs, the three builds
run in turn, with the seeds above. Commit / prove:

| Row | Device commit | With the power rows | Now |
|---|---|---|---|
| `polylog-24` | 0.119 s / 0.198 s | 0.120 s / 0.156 s | 0.120 s / 0.117 s |
| `polylog-20` | 0.0083 s / 0.044 s | 0.0089 s / 0.034 s | 0.0083 s / 0.032 s |
| `sublinear-20` | 0.0131 s / 0.0118 s | 0.0130 s / 0.0118 s | 0.0136 s / 0.0069 s |
| `2^24` entries of `GF(2^128)` | 0.089 s / 0.108 s | 0.090 s / 0.073 s | 0.091 s / 0.055 s |
| `2^20` entries of `GF(2^128)` | 0.0068 s / 0.018 s | 0.0068 s / 0.019 s | 0.0070 s / 0.016 s |

On the same machine with the PTX compiler library of driver 620.73, which
builds `clmad`:

| Row | Device commit | With the power rows | Now |
|---|---|---|---|
| `polylog-24` | 0.100 s / 0.197 s | 0.100 s / 0.153 s | 0.101 s / 0.115 s |
| `polylog-20` | 0.0077 s / 0.046 s | 0.0082 s / 0.032 s | 0.0078 s / 0.031 s |
| `sublinear-20` | 0.0124 s / 0.0117 s | 0.0124 s / 0.0118 s | 0.0129 s / 0.0065 s |
| `2^24` entries of `GF(2^128)` | 0.072 s / 0.106 s | 0.073 s / 0.072 s | 0.074 s / 0.056 s |
| `2^20` entries of `GF(2^128)` | 0.0062 s / 0.017 s | 0.0062 s / 0.017 s | 0.0063 s / 0.015 s |

Every row now keeps a copy of its first message on the device: each table
has at least 2^20 entries. The passes were timed one by one on 10 threads of
an AMD EPYC 7542 (Zen 2, `x86_64-avx2-pclmul`) with an RTX 4090 and driver
595.112. In `polylog-24` the two passes took about 27 ms and 30 ms of the
proof on the CPU. On the device the first takes 3.9 ms, the second 7.9 ms
and the two checks 3 ms. In `sublinear-20`, with 128 rows of 2^13 elements,
the passes and their checks take about 1 ms instead of 6.6 ms.

The commit pays for the copy, and next to nothing for the numbers that tie the
folded row to the message of the host. Timed inside the commit of `polylog-24`
on the EPYC 7542, the memory query, the allocation and the 16 copy calls take
0.5 ms on the host, and the device copies the 512 MiB in about 1 ms. The
numbers are 22 to 28 ms of work for the CPU threads, and they are computed
between the two steps of the device commit, while the device encodes and the
host would otherwise wait. The last column is from a later run than the two
others, again with the three builds in turn; the builds of the first two
columns came within 0.7 ms of their commits there and within 3 ms of their
proofs. In that run the commits of the last column are slower than those of
the middle one by 0.3 and 0.5 ms for `polylog-24`, by 1.0 and 0.9 ms for
`2^24` entries of `GF(2^128)`, by 0.5 ms for `sublinear-20` and by 0.1 ms for
`2^20` entries of `GF(2^128)`, and faster by 0.5 ms for `polylog-20`. The
commits of its five processes ranged over up to 2.5 ms for the two large rows
and over less than 1 ms for the others.

Where the numbers run matters. The thread that talks to the device holds the
one lock of the CUDA side, and work for the thread pool under that lock can
stop a process in which several threads use one device, for good. So the
numbers are not a step under that lock. As a piece of work beside the upload
they share the memory of the host with it: a build that did that committed
`polylog-24` in 0.133 s and 0.113 s and `2^24` entries of `GF(2^128)` in 0.097
s and 0.079 s, where the two steps take 0.120 s and 0.102 s, and 0.091 s and
0.073 s, with the builds run in turn. Between the two steps the thread holds
no lock, and other threads may use the device.

A commit and its proof together take 36 ms less than in the middle column for
`polylog-24` in that run, 16 and 17 ms less for `2^24` entries of `GF(2^128)`,
and 2 to 5 ms less for the three small rows. About 10 of the 36 ms are chance:
the proving time of `polylog-24` falls into two groups about 10 ms apart on
that machine, and the median of a run lands in either. The build of the last
column proved in 0.117 s in the run of the table and in 0.127 s in another,
and in 0.115 s and 0.119 s with `clmad`.

For all five rows the proof that `bench --out` saves is the same file
without `--gpu`, at commit `8e57041` and now, with `--gpu`, and with
`--gpu` and the `clmad` multiply; for `polylog-20` with Keccak-256 it is
the same file without and with `--gpu`. A prover without a GPU runs the
code it ran before: on 16 threads of an M4 Max `polylog-24` commits in
0.202 s and proves in 0.135 s (0.202 s and 0.138 s before the change), and
`polylog-20` in 0.0120 s and 0.074 s (0.0119 s and 0.073 s).

A process pays for the device once, outside these times
(`gpu_detect_seconds`, `gpu_warm_seconds`). With the kernels in the cache of
the driver, opening the GPU takes about 0.18 s and making the kernels ready
0.15 s. Of these, 0.14 s are for the device commit: the CUDA library, its
context, the kernels and the self-test. With that cache off
(`CUDA_CACHE_DISABLE=1`, as in the tables) the two steps take 0.95 s and 0.6
to 0.8 s, and the second took 0.14 s before the device commit. Those times
are from before the kernel of the power rows. It adds 0.02 s to the second
step with the cache. With the cache off, and once on a machine with it, the
driver builds the kernel: 0.1 to 0.2 s more for GF(2^128) and 1.0 to 1.3 s
more for GF(2^256) with the multiply in integer instructions, 0.08 s more
with `clmad`. The two kernels of the passes over the first message add 0.01
s to the second step with the cache for GF(2^256) and nothing that the runs
show for GF(2^128). With the cache off the driver builds them in 0.2 to 0.3
s for GF(2^256) and 0.05 s for GF(2^128) with the multiply in integer
instructions, and in 0.02 to 0.04 s with `clmad`.

With Keccak-256 the commitment stays on the CPU and the GPU takes the proofs
of work. Median commit and proving times on 13 threads of an AMD EPYC 7452
(Zen 2, `x86_64-avx2-pclmul`) with an RTX 4090 and driver 595.112, with
identical commitments and proofs, and the seed 0xa for `polylog-20`:

| Row | Hash | CPU (Commit / Prove) | With the GPU (Commit / Prove) |
|---|---|---|---|
| `polylog-20` | Keccak-256 | 0.061 s / 1.583 s | 0.094 s / 0.077 s |
| `polylog-24` | Keccak-256 | 1.091 s / 1.316 s | 1.093 s / 0.356 s |

The commit of the small row reads slower with `--gpu` for the reason given
in the quick start: the cores clock down when the grinding leaves the CPU.

### `GF(2^128)`

On the same schedule, the smaller field is about twice as fast and its proofs
are a quarter to a half smaller. It needs other schedules, however: the errors
that do not depend on the queries are inversely proportional to the size of
the field. The largest is the mutual correlated agreement error of the first
sumcheck round, which the analysis bounds in the list-decoding regime. Over
`GF(2^128)` the rows of the paper's tables therefore have between 41 and 56
bits of security instead of 100:

```sh
cargo run --release -- analyze --paper polylog-24 --field gf2_128
```

Two changes bring the smaller field to the target. A larger Johnson slack
lowers those errors, at the cost of more queries, and proofs of work before
the sumcheck challenges, the out-of-domain samples and the combination
challenge of the base case cover the rest. `zo0k search --field gf2_128` gives
each of those rounds the fewest bits that the target needs, at most
`--max-pow-bits` (24 by default, as before the queries), with the smallest
slack for which that limit suffices. `Parameters::standard` does the same.
The results for 100 bits, with 24 bits before the queries:

| Table | Limit | Slack | Commit | Prove | Verify | Argument |
|---|---|---|---|---|---|---|
| `2^20` entries, 16 MiB | 24 | 0.015 | 0.0063 s | 0.12 s | 0.24 ms | 93 KiB |
| `2^20` entries, 16 MiB | 18 | 0.03 | 0.0063 s | 0.048 s | 0.25 ms | 97 KiB |
| `2^24` entries, 256 MiB | 24 | 0.025 | 0.11 s | 0.17 s | 0.38 ms | 129 KiB |
| `2^26` entries, 1 GiB | 24 | 0.03 | 0.45 s | 0.46 s | 0.48 ms | 151 KiB |

Compared with the rows for the same tables over `GF(2^256)`, the arguments are
between a sixth and a quarter smaller, and committing is 1.7 to 1.9 times
faster. Proving takes longer with the limit of 24 bits, because up to four
rounds per stage then have a proof of work of that size. A smaller limit
trades argument size for that time: at `2^20` entries, a limit of 18 bits
costs 4% of the argument size and takes about two fifths of the time.

As for the rows of the paper's tables, the bound on the soundness error of the
interactive protocol is about `2^-76` for these schedules, and the proofs of
work account for the remaining 24 bits.

## WebAssembly

zo0k builds for WASI. The command line and the simulator run in node, on one
thread or on up to 64, and the single-thread build also runs in wasmtime. A
proof made there is byte for byte the proof that the native prover makes from
the same seed: the gate compares 24 proofs and statements with the native
ones.

```sh
rustup target add wasm32-wasip1 wasm32-wasip1-threads wasm32-unknown-unknown
cargo build --release --bins --target wasm32-wasip1
cargo build --release --bins --target wasm32-wasip1-threads
node wasm/run.mjs target/wasm32-wasip1/release/zo0k.wasm bench --num-variables 18
node wasm/run.mjs target/wasm32-wasip1-threads/release/zo0k.wasm --threads 8 bench --num-variables 18
mkdir out
node wasm/run.mjs --dir out::/out target/wasm32-wasip1/release/zo0k.wasm bench --num-variables 18 --out /out/proof
wasmtime run --dir out::/out target/wasm32-wasip1/release/zo0k.wasm verify /out/proof
target/release/zo0k verify out/proof                   # the native verifier reads the same files
./check.sh wasm                                        # the WebAssembly gate
```

| Target | Built | Threads | In the gate |
|---|---|---|---|
| `wasm32-wasip1` | `zo0k.wasm`, `sim.wasm` | 1 | run in node |
| `wasm32-wasip1-threads` | the same, on a shared memory | 1 to 64 | run in node, on real threads |
| `wasm32-unknown-unknown` | the library | 1 | type-checked, not run |

`wasm/run.mjs` is a WASI host for node 24.4 or newer that uses only what node
ships. `--dir HOST::GUEST` gives the module a directory of the host under the
name `GUEST`, `--env NAME=VALUE` gives it a variable, and for the threads
build the script starts one `Worker` for each thread that the module asks
for. A directory given with `--dir` is not a boundary: `node:wasi` refuses
`..` out of it but follows a symbolic link inside it to wherever the link
points, for reads and for writes. The node host is for modules you trust, and
a module you do not trust belongs in a runtime that confines it, such as
wasmtime. When the module traps, and a Rust panic is a trap, the script
prints a line `run.mjs: ... RuntimeError: ...` and exits with 134; the gate
pins both, for the main thread and for a worker. wasmtime runs the
single-thread build as it is. wasmtime 51 no longer
supports WASI threads, so the threads build was run in node only. On
`wasm32-unknown-unknown` there is no source of entropy: `Rng::from_entropy`
panics there, and the caller makes the prover's randomness with
`Rng::from_seed` from 32 random bytes of its host.

The flags of these builds are in `.cargo/config.toml`, so a build in this
repository needs none on the command line. A `RUSTFLAGS` variable replaces
them and has to be unset, as `./check.sh` does, and a crate that depends on
this one has to pass them itself:

- `-C target-feature=+simd128` on wasm32. The modules need an engine with
  128-bit SIMD. A build with `RUSTFLAGS="-C target-feature=-simd128"` has the
  `portable` tier only; the gate type-checks it and does not run it.
- `-C no-vectorize-slp` on wasm32. A release `zo0k.wasm` then has no
  `i64x2.mul` instruction, and 24 without the flag. In node on the M4 Max
  and on the EPYC 9965 the two builds take the same time for `2^18` entries of
  `GF(2^256)`, within 0.3%, on both tiers.
- `-C link-arg=-zstack-size=8388608` on WASI: a main stack of 8 MiB. Every
  worker thread has a stack of 8 MiB of its own inside the linear memory.
- `-C link-arg=--max-memory=4294967296` on `wasm32-wasip1-threads`: a shared
  memory states its maximum, and this one is the 4 GiB of wasm32.

Built with rustc 1.100.0, the release `zo0k.wasm` for `wasm32-wasip1` is
2.53 MB, and 0.70 MB after `gzip -9`.

WebAssembly has no carry-less multiplication, and two tiers run there:

- `portable` multiplies field elements with integer multiplications, in
  constant time and without tables, and hashes with scalar code.
- `wasm32-simd128`, the default, multiplies with the extended multiplications
  of 128-bit SIMD, hashes four BLAKE3 inputs at a time (Merkle nodes, leaves
  of at most 1024 bytes, proofs of work) and three Keccak-256 states at a time
  (two in SIMD registers and one in scalar code).

`--isa portable`, or `Protocol::with_cpu`, selects the first: it is the
fallback for an engine or a CPU on which the SIMD tier loses. It lost on none
of the four CPUs below.

### Times on one thread

Tables of `2^18` entries with the standard parameters, on one thread:
`bench --num-variables 18 --seed S`, commit / prove. Each number is the median
of five processes, and a process reports the median of five proofs. The seed
is fixed because the proving time over `GF(2^128)` depends on the proofs of
work: `S` is 5 with BLAKE3 and 32 with Keccak-256, the seeds whose proving
time on the M4 Max in node is nearest the mean of the seeds 1 to 32, and 1
over `GF(2^256)`. The machines are an Apple M4 Max (macOS, node 26.14.0) and
three Linux containers on shared hosts that ran other jobs at the time (node
26.15.0): an AMD EPYC 9965 (Zen 5c), an EPYC 9575F (Zen 5) and an EPYC 7452
(Zen 2). wasmtime is 51.0.1 everywhere.

| Field, hash | Engine | M4 Max | Gain | EPYC 9965 | Gain |
|---|---|---|---|---|---|
| `GF(2^256)`, BLAKE3 | node | 0.466 s / 0.094 s | 7.1x / 7.2x | 0.986 s / 0.205 s | 6.7x / 6.5x |
|  | wasmtime | 0.498 s / 0.099 s | 6.4x / 7.0x | 0.788 s / 0.159 s | 9.6x / 12.1x |
| `GF(2^128)`, BLAKE3 | node | 0.238 s / 0.140 s | 7.0x / 4.3x | 0.506 s / 0.230 s | 6.4x / 4.9x |
|  | wasmtime | 0.254 s / 0.141 s | 6.2x / 4.5x | 0.402 s / 0.200 s | 9.0x / 6.2x |
| `GF(2^256)`, Keccak-256 | node | 0.514 s / 0.099 s | 6.5x / 6.9x | 1.11 s / 0.214 s | 6.1x / 6.4x |
|  | wasmtime | 0.576 s / 0.107 s | 5.7x / 6.5x | 0.939 s / 0.172 s | 8.2x / 11.2x |
| `GF(2^128)`, Keccak-256 | node | 0.277 s / 0.498 s | 6.2x / 2.1x | 0.600 s / 1.02 s | 5.5x / 2.1x |
|  | wasmtime | 0.312 s / 0.631 s | 5.3x / 2.1x | 0.515 s / 1.17 s | 7.3x / 2.0x |

The gains are over the first build of this code that ran on wasm32, with a
bit-serial carry-less multiplication and scalar hashes, run alternately with
the current build. That module is not in the repository: the gain columns are
not gated, not reproducible from the repository. Verifying takes 1.5 ms over
`GF(2^256)` and 0.8 ms over `GF(2^128)` with BLAKE3 on the M4 Max in node,
and 2.8 ms and 1.6 ms on the EPYC 9965.

The same `GF(2^256)` row with BLAKE3 in node on each CPU, with the slowdown of
`--isa portable` (commit / prove) and one thread of the native build:

| CPU | Commit / prove | Gain | `--isa portable` is slower by | Native, default tier |
|---|---|---|---|---|
| Apple M4 Max | 0.466 s / 0.094 s | 7.1x / 7.2x | 1.37x / 1.34x | 0.050 s / 0.0091 s |
| EPYC 9965 (Zen 5c) | 0.986 s / 0.205 s | 6.7x / 6.5x | 1.15x / 1.13x | 0.059 s / 0.018 s |
| EPYC 9575F (Zen 5) | 0.754 s / 0.156 s | 6.8x / 6.6x | 1.15x / 1.13x | 0.053 s / 0.016 s |
| EPYC 7452 (Zen 2) | 1.53 s / 0.312 s | 6.6x / 6.5x | 1.35x / 1.33x | not measured |

Over `GF(2^128)` with BLAKE3 the portable tier commits 1.1 to 1.4 times
slower and proves 2.5 to 3.4 times slower on these CPUs, because its proofs
of work hash one nonce at a time. One thread of WebAssembly commits 9 to 17
times slower than one thread of the native default tier.

Proofs of work on one thread, in nanoseconds per nonce. These numbers come
from a harness that calls `zo0k::arch::kernels` and is not in the repository:
not gated, not reproducible from the repository.

| CPU | Engine | BLAKE3, `portable` | BLAKE3, `wasm32-simd128` | Keccak-256, `portable` | Keccak-256, `wasm32-simd128` |
|---|---|---|---|---|---|
| Apple M4 Max | node | 58.9 | 19.7 (3.0x) | 148.2 | 91.6 (1.62x) |
|  | wasmtime | 67.7 | 19.7 (3.4x) | 206.8 | 117.4 (1.76x) |
| EPYC 9965 (Zen 5c) | node | 103.4 | 28.0 (3.7x) | 299.3 | 187.6 (1.60x) |
|  | wasmtime | 116.8 | 26.5 (4.4x) | 328.3 | 216.5 (1.52x) |
| EPYC 9575F (Zen 5) | node | 78.6 | 21.4 (3.7x) | 234.0 | 145.7 (1.61x) |
|  | wasmtime | 89.1 | 20.0 (4.5x) | 261.4 | 171.2 (1.53x) |
| EPYC 7452 (Zen 2) | node | 163.8 | 30.0 (5.5x) | 460.1 | 354.1 (1.30x) |
|  | wasmtime | 203.0 | 29.8 (6.8x) | 575.6 | 433.0 (1.33x) |

### Threads

`--threads` defaults to 1 on WebAssembly, because WASI does not tell a module
how many CPUs there are. The threads build starts at most 64 threads. Above
that, and for any `--threads` above 1 on the single-thread build, zo0k prints
`warning: --threads N is above the K threads this target can start: running
with K`. The workers start when the first parallel region runs, so the first
commitment of a process is slower than the ones after it. In node, for `2^18`
entries of `GF(2^256)` with BLAKE3, steady is the median of five proofs in a
process and first is the first commitment of a new process (medians of five
processes each):

| Threads | M4 Max, commit: steady / first | M4 Max, prove | EPYC 9965, commit: steady / first | EPYC 9965, prove |
|---|---|---|---|---|
| 1 | 0.460 s / 0.469 s | 0.093 s | 0.982 s / 1.01 s | 0.200 s |
| 4 | 0.118 s / 0.129 s | 0.029 s | 0.255 s / 0.278 s | 0.065 s |
| 8 | 0.060 s / 0.073 s | 0.023 s | 0.129 s / 0.181 s | 0.051 s |

Eight threads commit 7.7 times faster than one on the M4 Max and 7.6 times
faster on the EPYC 9965 (6.8 times at `2^20` entries there, 4.45 s against
0.650 s). With eight threads the first commitment of a process takes 1.22
times the steady one on the M4 Max and 1.40 times on the EPYC 9965, and a
whole `bench --repeats 1` process takes 0.630 s, 0.234 s and 0.175 s with 1,
4 and 8 threads on the M4 Max.

A shared memory grows under every thread at once, but in node 26 a thread can
go on with the old size after another thread has grown the memory: it learns
the new size when it next enters a function. A thread that waits for the lock
of the allocator while another thread grows the memory can come back with a
block in the new pages, and its next bulk copy into that block traps with
`memory access out of bounds`. A program that only allocates and copies on
sixteen threads traps in about half of its runs, on the M4 Max and on the
EPYC 9965. So `zo0k.wasm` and `sim.wasm` install `zo0k::growth::GrowthAware`
as their global allocator on wasm32. It compares the end of every new block
with the memory size its thread sees and, when the block ends beyond it, asks
for a growth of zero pages, which brings the thread up to date. A program
that links this crate into a threads build of its own needs the same line.
With V8's explicit bounds checks (`node --wasm-enforce-bounds-checks`) the
allocator of wasi-libc traps in the same window before it returns, and zo0k
does not guard that mode.

### Memory and limits

A 32-bit target takes at most 31 variables, and a wasm32 memory holds at most
4 GiB. The linear memory of the prover grows to about 10.1 times the size of
the table plus 9 MiB, and it never shrinks: 90 MiB for `2^18` entries of
`GF(2^256)`, 1.27 GiB for `2^22`, 2.53 GiB for `2^23`, and 2.54 GiB for
`2^24` entries of `GF(2^128)` (read when `bench --repeats 1` exits, in node
on the M4 Max with one thread). Those two are the largest standard tables
that fit. Before it commits, zo0k adds up the message and the codeword of each
stage and refuses the parameters when one stage alone is more than the target
can address, with `invalid parameters: the prover needs more memory than this
target can address`: for the standard parameters from `2^24` entries over
`GF(2^256)` and from `2^25` over `GF(2^128)`. That sum is a lower bound
on what the prover holds: parameters that pass it can still exhaust the
memory, and then the module traps. The verifier has no such check. It holds
the proof, one column buffer at a time, a table of `2^folding` elements
and a scratch for the leaves it hashes, each of them up to the size of the
proof. A proof of 512 MiB that opens one column of `2^24` elements of
`GF(2^256)` is rejected as an invalid proof, and the gate runs that case; a
statement that folds 25 variables in one stage with a proof of 1 GiB exhausts
the 4 GiB, and the module traps where the native verifier answers `invalid
proof`. On the M4 Max in node, `2^23`
entries of `GF(2^256)` take 20.6 s to commit and 2.3 s to prove on one
thread, and 2.6 s and 0.41 s on eight (one run each).

### Not measured, not shipped

Nothing here was measured on Intel CPUs, on ARM64 CPUs other than the M4 Max,
in a browser, or on the engines SpiderMonkey and JavaScriptCore, and the
repository has no host for a browser.

Three changes were measured on the M4 Max in node and left out. A cache
profile for wasm: the three presets commit within 0.5% of each other at
`2^18` and `2^20` entries and with 1 and 8 threads, so wasm runs the `x86_64`
profile. Choosing the tier when the module is compiled: within 0.4%. Starting
the workers when `--threads` is read: it takes 3.5% off a whole
`bench --repeats 1` process with 8 threads and 7.8% off its first commitment,
and changes nothing after that. Kernels that index tables with field elements
were not built, because the indices would be bytes of the witness. The builds
use no `wasm-opt`, no relaxed SIMD, no wide arithmetic, no 64-bit memory and
no WASI 0.2.

## Structure

| Paper | Module |
|---|---|
| Layout and encodings; communication | `parameters`, `costs` |
| The mask polynomial | `mask` |
| Steps 1–3 of a stage: mask sum, batching, sumcheck rounds | `sumcheck` |
| Step 4: code switch | `code_switch` |
| Step 5: base case | `base_case` |
| Claims and succinct linear forms | `claim` |
| Reed–Solomon codes and their encoding | `reed_solomon`, `witness` |
| Merkle commitments without salts | `merkle`, `oracle` |
| Round-by-round soundness errors | `soundness` |
| Fiat–Shamir transformation, proof of work | `transcript` |
| Choice of query counts and proofs of work | `tuning` |
| Fields: the `Field` trait, `GF(2^128)`, `GF(2^256)` | `field` |
| Hash functions: the `Hasher` trait, BLAKE3, Keccak-256 | `hash`, `blake3`, `keccak` |
| Instruction-set tiers, cache profiles, the CPU of a protocol | `arch`, `backend` |
| Proof-of-work and Merkle kernels on the GPU (Metal, OpenCL on NVIDIA), encode, commit, power rows and the two passes over the first message on an NVIDIA GPU (CUDA) | `gpu` |
| Threads, JSON, operating-system entropy, huge pages | `parallel`, `json`, `entropy`, `pages` |

`lib.rs` composes the stages into `Protocol::commit`, `prove` and `verify`.
Each of `sumcheck`, `code_switch` and `base_case` holds the prover and the
verifier of one reduction side by side.

## Testing

The crate has no unit tests. `src/bin/sim` is a deterministic simulator. Each
seed generates random fields, hashes, schedules, tables, points and
adversarial inputs, and checks the protocol, its components, the analysis and
the command-line tool against independent references. A failing seed
reproduces with `cargo run --release --bin sim -- --seed <seed>`.
`sim/seeds.txt` collects the seeds that once failed, and every run replays
them. `AGENTS.md` has the rules for changes.

## What the paper leaves to the implementation

* **Fields.** `GF(2^128)` is `GF(2)[x]/(x^128 + x^7 + x^2 + x + 1)`, and
  `GF(2^256)` is its extension by `u^2 + u + x^121`.
* **Evaluation domain.** The code of length `n` evaluates at the first `n`
  elements, in binary order, of the span of a Cantor basis (`reed_solomon`).
  Encoding is the additive FFT of Lin, Chung and Han.
* **Seeds.** A row has `t + 1` seed coordinates for query count `t`, which is
  the variant of the paper that commits without salts.
* **Batching in a code switch.** The coefficients are the powers of one
  challenge, and the out-of-domain sample is one point with a uniform nonzero
  vector on the pad, as in the paper's Reed–Solomon paragraph.
* **Base case.** The symbol of the mask at a queried position is computed by
  the verifier and authenticated, and is not part of the proof.
* **Fiat–Shamir.** The transcript binds the field, the hash function, the
  parameters, the commitment and the claim, and then every prover message.
  Challenges are digests of the transcript state and a counter.
* **Proof of work.** A proof of work before a verifier message is the
  smallest 8-byte nonce whose hash with the transcript state has a given
  number of leading zero bits. There is one before every round of queries
  (`pow_bits`), and optionally before every folding challenge of a sumcheck,
  before an out-of-domain sample and before the combination challenge of the
  base case. The batching challenge of a sumcheck has none.
* **Soundness analysis.** `soundness` evaluates the round-by-round errors of
  the paper's theorems with the Johnson bound for list sizes and the mutual
  correlated agreement bound of Ben-Sasson, Carmon, Haböck, Kopparty and Saraf
  for Reed–Solomon codes. Those errors bound the soundness error of the
  interactive protocol. The security target bounds the sum of the errors
  after each is divided by `2^bits` for its proof of work, which raises the
  cost of an attempt at the challenges of that round.

## Reproducing the paper's evaluation

`paper/tables.json` and `paper/frontiers.json` hold the configurations that the
paper's parameter search selected: for every row of its two tables, and for the
frontiers of its figure.

```sh
cargo run --release -- paper                 # writes paper/scaling-tables.tex, paper/frontiers.csv
uv run --with reportlab paper/plot_frontiers.py paper/frontiers.csv paper/size-frontiers.pdf
```

`zo0k search --num-variables N [--stages 1] [--baseline]` runs a search of the
same kind: it minimizes the expected argument size over the folding parameters
and domain sizes, under a limit on the IOP proof length. It takes seconds and
its results are within about one percent of the configurations above, which
come from a longer search. Both are heuristics that end in local optima. Over
`GF(2^256)` the search uses no proof of work other than that of the queries,
as the paper's configurations do.

Sizes are *IOP proof length* (all oracles and direct messages, including the
proof-of-work nonces) and *argument size* (the compiled proof). The argument
size depends on the sampled queries, so the tables report its expectation,
which `costs` computes in closed form.

The comparison without zero knowledge is `Variant::Baseline`: the same protocol
without seeds, masks, auxiliary blocks, pads, the mask sum and batching
challenge of every sumcheck, the mask of the base case, and (for R1CS) the
inner/outer reduction masks. It has the same accounting as well as a prover and
verifier, selected via `Protocol::with_variant(parameters, Variant::Baseline)`
or `--no-zk` on the CLI.

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
