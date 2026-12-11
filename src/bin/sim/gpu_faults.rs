use crate::fields::uniforms;
use crate::fixed_protocol::parameters;
use crate::gpu::{merkle_bytes_min, pow_bits_min, work};
use crate::gpu_commit::commit_bytes_min;
use crate::prng::Prng;
use crate::protocol::{prove, verify};
use crate::report::{ensure, guarded, run_self};
use std::process::ExitCode;
use zo0k::gpu::{Fault, Kernel};
use zo0k::parameters::Variant;
use zo0k::{Blake3, Error, Field, Gf2_128, Gf2_256, Gpu, Hasher, Keccak256, Protocol, RsField};

const FAIL_AFTER: [u64; 3] = [0, 1, 3];
const HIGH_BITS: u32 = 24;
const LIE_BITS_MIN: u32 = 20;
const SELF_TEST_DISPATCHES: u64 = 3;
const SMALL_BITS: u32 = 9;
const SMALL_NONCES: u64 = 1 << 12;
const POISON_NAME: &str = "zo0k_undeclared";
const QUICK_STATEMENTS: [usize; 2] = [2151, 2530];
const PROOF_WORK_ROUNDS: u64 = 3;
const FAIL_CAUSE: &str = "an injected fault fails the gpu dispatch";
const WINDOW_CAUSE: &str = "the gpu reports a nonce outside its window";
const LOSE_AFTER: u64 = 1;
const LOST_CHILD: &str = "--gpu-lost";
const LOST_DONE: &str = "gpu-lost: done on ";

fn bits_min<H: Hasher>(gpu: &Gpu, tag: &str) -> Result<u32, String> {
    pow_bits_min::<H>(gpu).ok_or_else(|| format!("{tag}: a new gpu has no {} proof-of-work minimum", H::NAME))
}

fn warmed(tag: &str) -> Result<Option<Gpu>, String> {
    let Some(gpu) = Gpu::detect() else {
        return Ok(None);
    };
    for round in 0..2 {
        gpu.warm::<Blake3>().map_err(|e| format!("{tag}: warm {round} for blake3: {e}"))?;
        gpu.warm::<Keccak256>().map_err(|e| format!("{tag}: warm {round} for keccak256: {e}"))?;
        let dispatches = gpu.dispatches();
        ensure(dispatches == 2 * SELF_TEST_DISPATCHES && !gpu.is_retired(), || {
            format!("{tag}: {dispatches} dispatches after warm {round} of two hashes")
        })?;
    }
    Ok(Some(gpu))
}

fn transcript_agrees<H: Hasher>(gpu: &Gpu, tag: &str, index: usize, bits: u32) -> Result<(), String> {
    let statement = format!("zo0k/sim/gpu-faults/{}", QUICK_STATEMENTS[index]).into_bytes();
    let expected = work::<H>(&statement, None, bits);
    let proof = work::<H>(&statement, Some(gpu), bits);
    ensure(proof == expected, || format!("{tag}: {} gives another nonce at {bits} bits", H::NAME))
}

fn proof_agrees<F: RsField, H: Hasher>(gpu: &Gpu, tag: &str, bits: u32) -> Result<(), String> {
    let tag = format!("{tag}: {}/{}", F::NAME, H::NAME);
    let variant = Variant::ZeroKnowledge;
    let mut prng = Prng::new(0x5eed_6740);
    let mut parameters = parameters::<F>(9, &[(2, 1100), (3, 300)], 0, variant)?;
    parameters.stages[0].sumcheck_pow_bits = bits;
    parameters.base_case_pow_bits = bits;
    let (table, point): (Vec<F>, Vec<F>) = (uniforms(&mut prng, 1 << 9), uniforms(&mut prng, 9));
    let new =
        || Protocol::<F, H>::with_variant(parameters.clone(), variant).map_err(|e| format!("{tag}: {e}"));
    let (on_cpu, on_gpu) = (new()?, new()?.with_gpu(gpu.clone()));
    let expected = prove(&on_cpu, table.clone(), &point, [29; 32]).map_err(|e| format!("{tag}: {e}"))?;
    let instance = prove(&on_gpu, table, &point, [29; 32]).map_err(|e| format!("{tag}: {e}"))?;
    ensure(instance.commitment == expected.commitment && instance.proof == expected.proof, || {
        format!("{tag}: the gpu gives another proof at {bits} bits")
    })?;
    verify(&on_cpu, &instance).map_err(|e| format!("{tag}: {e}"))
}

fn retired_gpu_refuses(gpu: &Gpu, tag: &str) -> Result<(), String> {
    let before = gpu.dispatches();
    ensure(gpu.is_retired(), || format!("{tag}: the gpu is not retired"))?;
    let seed = [0x33u8; 32];
    let searches = [
        gpu.find_pow_nonce::<Blake3>(&seed, SMALL_BITS, 0, SMALL_NONCES),
        gpu.find_pow_nonce::<Keccak256>(&seed, SMALL_BITS, 0, SMALL_NONCES),
    ];
    for (index, outcome) in searches.into_iter().enumerate() {
        ensure(matches!(outcome, Err(Error::Device(_))), || {
            format!("{tag}: search {index} on a retired gpu gives {outcome:?}")
        })?;
    }
    let rows = vec![vec![Gf2_256::ONE; 64]; 4];
    let mut blocks = [[0u8; 32]; 8];
    let trees = [
        gpu.hash_merkle_blocks::<Blake3, Gf2_256>(&rows, 0, 3, &mut blocks),
        gpu.hash_merkle_blocks::<Keccak256, Gf2_256>(&rows, 0, 3, &mut blocks),
    ];
    for (index, outcome) in trees.into_iter().enumerate() {
        ensure(matches!(outcome, Err(Error::Device(_))), || {
            format!("{tag}: merkle call {index} on a retired gpu gives {outcome:?}")
        })?;
    }
    let warm = [gpu.warm::<Blake3>(), gpu.warm::<Keccak256>()];
    ensure(warm.iter().all(|outcome| matches!(outcome, Err(Error::Device(_)))), || {
        format!("{tag}: warming a retired gpu gives {warm:?}")
    })?;
    let bits = [pow_bits_min::<Blake3>(gpu), pow_bits_min::<Keccak256>(gpu)];
    let bytes = [merkle_bytes_min::<Blake3>(gpu), merkle_bytes_min::<Keccak256>(gpu)];
    ensure(bits == [None; 2] && bytes == [None; 2], || {
        format!("{tag}: a retired gpu has minimums {bits:?} and {bytes:?}")
    })?;
    let commit = [commit_bytes_min::<Gf2_128>(gpu), commit_bytes_min::<Gf2_256>(gpu)];
    let encoded = gpu.encode_rows(&[[&rows[0][..]]], 128).map(|held| held.shape());
    let warmed = gpu.warm_commit::<Gf2_256>();
    let refused = matches!(encoded, Err(Error::Device(_))) && matches!(warmed, Err(Error::Device(_)));
    ensure(commit == [None; 2] && refused, || {
        format!(
            "{tag}: a retired gpu has device commit minimums {commit:?}, encodes {encoded:?} and warms {warmed:?}"
        )
    })?;
    let dispatches = gpu.dispatches() - before;
    ensure(dispatches == 0, || format!("{tag}: {dispatches} dispatches on a retired gpu"))
}

fn fail_falls_back(after: u64) -> Result<(), String> {
    let tag = format!("a dispatch failure after {after}");
    let Some(gpu) = warmed(&tag)? else {
        return Ok(());
    };
    let (blake3_bits, keccak_bits) = (bits_min::<Blake3>(&gpu, &tag)?, bits_min::<Keccak256>(&gpu, &tag)?);
    let before = gpu.dispatches();
    gpu.inject(Fault::Fail { from_dispatch: before + after });
    transcript_agrees::<Blake3>(&gpu, &tag, 0, blake3_bits)?;
    if after > 1 {
        proof_agrees::<Gf2_128, Keccak256>(&gpu, &tag, keccak_bits)?;
    } else {
        proof_agrees::<Gf2_256, Blake3>(&gpu, &tag, blake3_bits)?;
    }
    let dispatches = gpu.dispatches() - before;
    ensure(dispatches == after && gpu.is_retired(), || {
        format!("{tag}: {dispatches} dispatches after a proof, retired {}", gpu.is_retired())
    })?;
    transcript_agrees::<Keccak256>(&gpu, &tag, 0, keccak_bits)?;
    transcript_agrees::<Blake3>(&gpu, &tag, 1, HIGH_BITS.max(blake3_bits))?;
    transcript_agrees::<Keccak256>(&gpu, &tag, 1, HIGH_BITS.max(keccak_bits))?;
    retired_gpu_refuses(&gpu, &tag)
}

fn self_test_failure_names_its_cause<H: Hasher>(fault: Fault, cause: &str) -> Result<(), String> {
    let tag = format!("{fault:?} in the {} self-test", H::NAME);
    assert!(!cause.is_empty() && cause != "self-test");
    let Some(gpu) = Gpu::detect() else {
        return Ok(());
    };
    let bits = bits_min::<H>(&gpu, &tag)?;
    gpu.inject(fault);
    for round in 0..2 {
        let found = gpu.find_pow_nonce::<H>(&[0x77; 32], SMALL_BITS, 0, SMALL_NONCES);
        let named = matches!(&found, Err(Error::Device(reason)) if reason.contains("self-test") && reason.contains(cause));
        ensure(named, || format!("{tag}: search {round} gives {found:?}, which does not name {cause:?}"))?;
    }
    let dispatches = gpu.dispatches();
    let dispatched = u64::from(matches!(fault, Fault::LieWindow { .. }));
    ensure(dispatches == dispatched && gpu.is_retired(), || {
        format!("{tag}: {dispatches} dispatches, retired {}", gpu.is_retired())
    })?;
    transcript_agrees::<H>(&gpu, &tag, 0, bits)?;
    retired_gpu_refuses(&gpu, &tag)
}

pub fn faults_fall_back_to_cpu() -> Result<(), String> {
    const { assert!(FAIL_AFTER[0] == 0 && FAIL_AFTER[2] <= PROOF_WORK_ROUNDS) };
    for after in FAIL_AFTER {
        fail_falls_back(after)?;
    }
    let fail = Fault::Fail { from_dispatch: 0 };
    self_test_failure_names_its_cause::<Blake3>(fail, FAIL_CAUSE)?;
    self_test_failure_names_its_cause::<Keccak256>(fail, FAIL_CAUSE)
}

fn unproven_kernel_is_refused<H: Hasher>(gpu: &Gpu, tag: &str, stage: u64) -> Result<(), String> {
    assert!(stage < SELF_TEST_DISPATCHES);
    let bits = bits_min::<H>(gpu, tag)?;
    let before = gpu.dispatches();
    gpu.inject(Fault::LieNonce { from_dispatch: before + stage });
    let found = gpu.find_pow_nonce::<H>(&[0x44; 32], SMALL_BITS, 0, SMALL_NONCES);
    let refused = matches!(&found, Err(Error::Device(reason)) if reason.contains("self-test"));
    ensure(refused, || format!("{tag}: a {} search gives {found:?}", H::NAME))?;
    let tested = gpu.dispatches() - before;
    ensure(tested == stage + 1, || format!("{tag}: {tested} dispatches in the {} self-test", H::NAME))?;
    let warm = gpu.warm::<H>();
    let refused = matches!(&warm, Err(Error::Device(reason)) if reason.contains("self-test"));
    ensure(refused, || format!("{tag}: warming {} gives {warm:?}", H::NAME))?;
    transcript_agrees::<H>(gpu, tag, stage as usize % QUICK_STATEMENTS.len(), bits)?;
    let dispatches = gpu.dispatches() - before;
    ensure(dispatches == tested && !gpu.is_retired(), || {
        format!("{tag}: {dispatches} dispatches with a {} kernel that fails its self-test", H::NAME)
    })
}

fn lie_in_self_test(stage: u64) -> Result<(), String> {
    let tag = format!("a lying nonce from dispatch {stage} of the self-test");
    let Some(gpu) = Gpu::detect() else {
        return Ok(());
    };
    unproven_kernel_is_refused::<Blake3>(&gpu, &tag, stage)?;
    unproven_kernel_is_refused::<Keccak256>(&gpu, &tag, stage)
}

fn lie_after_self_test<H: Hasher>(index: usize) -> Result<(), String> {
    let tag = format!("a lying nonce after the {} self-test", H::NAME);
    let Some(gpu) = warmed(&tag)? else {
        return Ok(());
    };
    let bits = bits_min::<H>(&gpu, &tag)?.max(LIE_BITS_MIN);
    let before = gpu.dispatches();
    gpu.inject(Fault::LieNonce { from_dispatch: before });
    transcript_agrees::<H>(&gpu, &tag, index, bits)?;
    let dispatches = gpu.dispatches() - before;
    ensure(dispatches > 0 && gpu.is_retired(), || {
        format!("{tag}: {dispatches} dispatches, retired {}", gpu.is_retired())
    })?;
    retired_gpu_refuses(&gpu, &tag)
}

fn window_lie_falls_back<H: Hasher>(index: usize) -> Result<(), String> {
    let tag = format!("a nonce outside the window of a {} transcript", H::NAME);
    let Some(gpu) = warmed(&tag)? else {
        return Ok(());
    };
    let bits = bits_min::<H>(&gpu, &tag)?.max(LIE_BITS_MIN);
    let before = gpu.dispatches();
    gpu.inject(Fault::LieWindow { from_dispatch: before });
    transcript_agrees::<H>(&gpu, &tag, index, bits)?;
    let dispatches = gpu.dispatches() - before;
    ensure(dispatches == 1 && gpu.is_retired(), || {
        format!("{tag}: {dispatches} dispatches, retired {}", gpu.is_retired())
    })?;
    retired_gpu_refuses(&gpu, &tag)
}

fn window_lie_is_refused<H: Hasher>() -> Result<(), String> {
    let tag = format!("a nonce outside the window of a {} search", H::NAME);
    let Some(gpu) = warmed(&tag)? else {
        return Ok(());
    };
    let before = gpu.dispatches();
    gpu.inject(Fault::LieWindow { from_dispatch: before });
    let found = gpu.find_pow_nonce::<H>(&[0x66; 32], SMALL_BITS, 0, SMALL_NONCES);
    let refused = matches!(&found, Err(Error::Device(reason)) if reason == WINDOW_CAUSE);
    ensure(refused, || format!("{tag}: the search gives {found:?}"))?;
    let dispatches = gpu.dispatches() - before;
    ensure(dispatches == 1 && gpu.is_retired(), || {
        format!("{tag}: {dispatches} dispatches, retired {}", gpu.is_retired())
    })?;
    retired_gpu_refuses(&gpu, &tag)
}

pub fn lies_are_caught() -> Result<(), String> {
    for stage in 0..SELF_TEST_DISPATCHES {
        lie_in_self_test(stage)?;
    }
    lie_after_self_test::<Blake3>(1)?;
    lie_after_self_test::<Keccak256>(0)?;
    window_lie_falls_back::<Blake3>(0)?;
    window_lie_falls_back::<Keccak256>(1)?;
    window_lie_is_refused::<Blake3>()?;
    window_lie_is_refused::<Keccak256>()?;
    let lie = Fault::LieWindow { from_dispatch: 0 };
    self_test_failure_names_its_cause::<Blake3>(lie, WINDOW_CAUSE)?;
    self_test_failure_names_its_cause::<Keccak256>(lie, WINDOW_CAUSE)
}

fn lost_device_is_final(other: &Gpu, bits: u32, tag: &str) -> Result<(), String> {
    assert!(bits >= 1 && !tag.is_empty());
    let again = Gpu::detect();
    if other.backend() != "opencl" {
        ensure(again.is_some() && !other.is_retired(), || {
            format!("{tag}: the loss of one {} device retires another", other.backend())
        })?;
        let before = other.dispatches();
        transcript_agrees::<Blake3>(other, tag, 1, bits)?;
        let dispatches = other.dispatches() - before;
        return ensure(dispatches > 0, || format!("{tag}: {dispatches} dispatches on another device"));
    }
    ensure(again.is_none(), || format!("{tag}: the lost opencl device is detected again"))?;
    for kernel in Kernel::ALL {
        let built = crate::gpu_text::opencl_build(kernel);
        ensure(built.is_none(), || format!("{tag}: a lost opencl device builds {kernel:?}: {built:?}"))?;
    }
    transcript_agrees::<Blake3>(other, tag, 1, bits)?;
    retired_gpu_refuses(other, tag)
}

fn lost_device_stage() -> Result<String, String> {
    let tag = "a lost device";
    crate::gpu_commit::lost_device_stage()?;
    let (Some(gpu), Some(other)) = (warmed(tag)?, warmed(tag)?) else {
        return Err("this process detects no gpu".into());
    };
    let (blake3_bits, keccak_bits) = (bits_min::<Blake3>(&gpu, tag)?, bits_min::<Keccak256>(&gpu, tag)?);
    let before = gpu.dispatches();
    gpu.inject(Fault::Lose { from_dispatch: before + LOSE_AFTER });
    transcript_agrees::<Blake3>(&gpu, tag, 0, blake3_bits)?;
    proof_agrees::<Gf2_128, Keccak256>(&gpu, tag, keccak_bits)?;
    let dispatches = gpu.dispatches() - before;
    ensure(dispatches == LOSE_AFTER && gpu.is_retired(), || {
        format!("{tag}: {dispatches} dispatches after a proof, retired {}", gpu.is_retired())
    })?;
    transcript_agrees::<Keccak256>(&gpu, tag, 1, HIGH_BITS.max(keccak_bits))?;
    retired_gpu_refuses(&gpu, tag)?;
    lost_device_is_final(&other, blake3_bits, tag)?;
    Ok(format!("{} [{}]", gpu.name(), gpu.backend()))
}

pub fn lost_device_child() -> ExitCode {
    assert!(LOST_DONE.ends_with(' ') && LOST_CHILD.starts_with("--"));
    match guarded(lost_device_stage) {
        Ok(device) => {
            println!("{LOST_DONE}{device}");
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("gpu-lost: {error}");
            ExitCode::FAILURE
        }
    }
}

pub fn device_loss_is_final() -> Result<(), String> {
    let Some(gpu) = crate::gpu::device() else {
        return Ok(());
    };
    let output = run_self(&[LOST_CHILD])?;
    let printed = String::from_utf8_lossy(&output.stdout).trim().to_string();
    let complaint = String::from_utf8_lossy(&output.stderr).trim().replace('\n', " ");
    let done = format!("{LOST_DONE}{} [{}]", gpu.name(), gpu.backend());
    ensure(output.status.success() && printed == done, || {
        format!(
            "a process that loses its gpu ends with {} after printing {printed:?}: {complaint}",
            output.status
        )
    })?;
    ensure(!gpu.is_retired() && Gpu::detect().is_some(), || {
        "the loss of the gpu in another process retires the gpu of this one".into()
    })
}

fn build_fails<H: Hasher>(gpu: &Gpu, tag: &str) -> Result<(), String> {
    let before = gpu.dispatches();
    let found = gpu.find_pow_nonce::<H>(&[0x55; 32], SMALL_BITS, 0, SMALL_NONCES);
    let named = matches!(&found, Err(Error::Device(reason)) if reason.contains(POISON_NAME));
    ensure(named, || format!("{tag}: a {} search gives {found:?}", H::NAME))?;
    let warm = gpu.warm::<H>();
    let named = matches!(&warm, Err(Error::Device(reason)) if reason.contains(POISON_NAME));
    ensure(named, || format!("{tag}: warming {} gives {warm:?}", H::NAME))?;
    let dispatches = gpu.dispatches() - before;
    ensure(dispatches == 0, || format!("{tag}: {dispatches} dispatches of a {} kernel", H::NAME))
}

pub fn kernel_build_failure_falls_back() -> Result<(), String> {
    let tag = "a kernel that does not build";
    let Some(poisoned) = Gpu::detect() else {
        return Ok(());
    };
    let (blake3_bits, keccak_bits) =
        (bits_min::<Blake3>(&poisoned, tag)?, bits_min::<Keccak256>(&poisoned, tag)?);
    poisoned.inject(Fault::Build);
    build_fails::<Blake3>(&poisoned, tag)?;
    build_fails::<Keccak256>(&poisoned, tag)?;
    transcript_agrees::<Keccak256>(&poisoned, tag, 0, keccak_bits)?;
    proof_agrees::<Gf2_128, Blake3>(&poisoned, tag, blake3_bits)?;
    let dispatches = poisoned.dispatches();
    ensure(dispatches == 0 && !poisoned.is_retired(), || {
        format!("{tag}: {dispatches} dispatches, retired {}", poisoned.is_retired())
    })?;
    let tag = "a gpu next to one whose kernel does not build";
    let Some(healthy) = Gpu::detect() else {
        return Err(format!("{tag}: it is not detected"));
    };
    transcript_agrees::<Blake3>(&healthy, tag, 1, blake3_bits)?;
    transcript_agrees::<Keccak256>(&healthy, tag, 1, keccak_bits)?;
    let dispatches = healthy.dispatches();
    ensure(dispatches > 2 * SELF_TEST_DISPATCHES, || format!("{tag}: {dispatches} dispatches"))?;
    let tag = "a built kernel that no longer builds";
    healthy.inject(Fault::Build);
    build_fails::<Blake3>(&healthy, tag)?;
    build_fails::<Keccak256>(&healthy, tag)
}
