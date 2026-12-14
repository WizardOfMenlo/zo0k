mod algebra;
mod analysis;
mod cli;
mod composed;
mod confined;
mod features;
mod fields;
mod fixed;
mod fixed_protocol;
mod gpu;
mod gpu_commit;
mod gpu_commit_model;
mod gpu_faults;
mod gpu_mains;
mod gpu_power;
mod gpu_prover;
mod gpu_shared;
mod gpu_steps;
mod gpu_text;
mod growth;
mod guard;
mod hashes;
mod isa;
mod json;
mod pages;
mod primitives;
mod prng;
mod protocol;
mod r1cs_protocol;
mod report;
mod rounds;
mod threads;
mod vectors;
#[cfg(not(target_family = "wasm"))]
mod wasm;
mod zk;

use prng::mix;
use report::{Ctx, Failure, ensure, guarded, run_self};
use std::fs::OpenOptions;
use std::io::Write;
use std::process::ExitCode;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use zo0k::arch::Isa;
use zo0k::gpu::Kernel;
use zo0k::gpu::shaders::Dialect;

const GATE_FRESH_SEEDS: usize = 1000;
const WASM_FRESH_SEEDS: usize = 200;
const HUNT_SECONDS_DEFAULT: u64 = 300;
const HUNT_SEEDS_MAX: u64 = 1 << 32;
const SEEDS_FILE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/sim/seeds.txt");
const USAGE: &str = "usage: sim [--isa NAME] [--fresh N | --seed S | --hunt [--seconds T]] | sim --gpu-text KERNEL DIALECT | sim --gpu-ptx MODULE | sim --gpu-lost | sim --gpu-lost-prover N | sim --gpu-lost-queued | sim --gpu-refused-warm | sim --gpu-shared | sim --gpu-merkle-shared | sim --wasm [--fresh N] | sim --growth | sim --trap main|worker";
const TRAP_MESSAGE: &str = "sim --trap asks for this panic";
const UNKNOWN_ISA: &str = "x86_64-avx99";
const FORCED_CHILD_SEED: u64 = 0xa;

type OneOff = (&'static str, fn() -> Result<(), String>);

#[cfg(target_arch = "wasm32")]
#[global_allocator]
static ALLOCATOR: zo0k::growth::GrowthAware = zo0k::growth::GrowthAware;

fn one_off_checks() -> Vec<OneOff> {
    vec![
        ("json_reader", json::self_test),
        ("hash_known_answer_vectors", vectors::check),
        ("field_moduli_irreducible", fields::moduli_are_irreducible),
        ("field_edge_products", fields::edge_products),
        ("field_known_products", fields::known_products),
        ("transcript_malformed_proofs", primitives::malformed_transcripts),
        ("transcript_uniform_positions", primitives::uniform_positions),
        ("merkle_every_shape_and_subset", primitives::fixed_openings),
        ("merkle_leaf_tile_reads_every_row_once", primitives::leaf_tile_rows),
        ("oracle_wide_openings", primitives::wide_oracle),
        ("polynomial_large_tables", algebra::large_polynomials),
        ("reed_solomon_cantor_basis", algebra::cantor_basis),
        ("reed_solomon_shapes_and_blocks", algebra::encodings),
        ("reed_solomon_batch_pow2", algebra::batch_pow2_encodings),
        ("isa_tiers_and_cache_profiles_agree", isa::tiers_and_profiles),
        ("isa_serial_batches_match_portable", isa::serial_batches),
        ("isa_lane_methods_match_scalar", fields::lane_methods_match_scalar),
        ("isa_butterfly_tails", isa::butterfly_tails),
        ("keccak_streaming_matches_portable", isa::keccak_streaming),
        ("verifier_is_single_threaded", fixed_protocol::verifier_is_single_threaded),
        ("isa_tier_features_are_detected", features::tier_features_are_detected),
        ("huge_pages_advised", pages::huge_pages_advised),
        ("zero_knowledge_rank_conditions", zk::zero_knowledge_fixed),
        ("parameters_recorded_layout", fixed::recorded_layout),
        ("parameters_invalid_rejected", fixed::invalid_parameters),
        ("soundness_recorded_code_bounds", fixed::recorded_code_bounds),
        ("soundness_recorded_values", fixed::recorded_soundness),
        ("soundness_targets_and_grinding", fixed::soundness_targets),
        ("costs_expected_openings", fixed::expected_openings),
        ("tuning_queries", fixed::queries_are_tuned),
        ("tuning_standard_parameters", fixed::standard_parameters),
        ("tuning_grinding_assignment", fixed::grinding_is_assigned),
        ("costs_wide_leaf_counts", fixed::wide_leaf_counts),
        ("costs_wide_oracle_bytes", fixed::wide_oracle_bytes),
        ("rng_entropy_seeds_differ", vectors::entropy_seeds_differ),
        ("parallel_threads_limit_is_reachable", threads::threads_limit_is_reachable),
        ("protocol_wide_parameters_reject_short_proofs", fixed_protocol::wide_parameters_reject_short_proofs),
        ("parallel_wide_ranges", threads::wide_ranges),
        ("threads_fresh_blocks_follow_memory_growth", growth::fresh_blocks_are_covered),
        ("parameters_address_space", fixed::address_space),
        ("protocol_commit_checks_address_space", fixed_protocol::commit_checks_address_space),
        ("oracle_leaf_scratch_fits", fixed_protocol::leaf_scratch_fits),
        ("tuning_standard_parameters_recorded", fixed::standard_parameters_recorded),
        ("protocol_schedules_gf2_256_blake3", fixed_protocol::schedules_gf2_256_blake3),
        ("protocol_schedules_gf2_128_blake3", fixed_protocol::schedules_gf2_128_blake3),
        ("protocol_schedules_gf2_256_keccak256", fixed_protocol::schedules_gf2_256_keccak256),
        ("protocol_schedules_gf2_128_keccak256", fixed_protocol::schedules_gf2_128_keccak256),
        ("protocol_baseline_schedules_and_threads", fixed_protocol::baseline_schedules_and_threads),
        ("protocol_fields_and_hashes_bind", fixed_protocol::fields_and_hashes_bind),
        ("single_thread_scope", threads::single_thread_scope),
        ("parallel_bar_keeps_a_thread_out_of_the_pool", threads::bar_keeps_a_thread_out_of_the_pool),
        ("protocol_proofs_independent_of_threads", fixed_protocol::threads_agree),
        ("protocol_proofs_independent_of_cpu", fixed_protocol::cpus_agree),
        ("sim_isa_flag_and_corpus_token", isa_flag_and_corpus_token),
        ("isa_kernels_stay_in_bounds", guard::kernels_stay_in_bounds),
        ("protocol_recorded_proofs", fixed_protocol::recorded_proofs),
        ("cpu_default_tier_is_confined", confined::default_tier_is_confined),
        ("cpu_target_features_stay_in_arch", confined::target_features_stay_in_arch),
        ("cli_lint_rejects_spellings", confined::lint_rejects_spellings),
        ("wasm_kernels_use_no_pointers", confined::wasm_kernels_use_no_pointers),
        ("gpu_proof_of_work_matches_cpu", gpu::searches),
        ("gpu_merkle_matches_cpu", gpu::merkle),
        ("gpu_transcripts_match_cpu", gpu::transcripts),
        ("gpu_proofs_match_cpu", gpu::protocols),
        ("gpu_limits_are_sane", gpu::limits_are_sane),
        ("gpu_self_test_crosses_the_low_word", gpu::self_test_windows),
        ("gpu_device_loss_is_final", gpu_faults::device_loss_is_final),
        ("gpu_merkle_chunks_match_cpu", gpu::merkle_chunks),
        ("gpu_kernel_text_is_portable", gpu_text::kernel_text_is_portable),
        ("gpu_opencl_text_builds", gpu_text::opencl_text_builds),
        ("gpu_opencl_text_is_proven", gpu_text::opencl_text_is_proven),
        ("gpu_faults_fall_back_to_cpu", gpu_faults::faults_fall_back_to_cpu),
        ("gpu_lies_are_caught", gpu_faults::lies_are_caught),
        ("gpu_kernel_build_failure_falls_back", gpu_faults::kernel_build_failure_falls_back),
        ("gpu_commit_schedule_matches_cpu", gpu_commit_model::schedule_matches_cpu),
        ("gpu_commit_self_test_runs_every_entry", gpu_commit_model::self_test_covers_every_entry),
        ("gpu_commit_ptx_text_is_proven", gpu_text::ptx_text_is_proven),
        ("gpu_commit_encode_matches_cpu", gpu_commit::encode_matches_cpu),
        ("gpu_commit_merkle_and_blocks_match_cpu", gpu_commit::merkle_matches_cpu),
        ("gpu_commit_offsets_above_4_gib_match_cpu", gpu_commit::far_offsets_match_cpu),
        ("gpu_commit_faults_are_refused", gpu_commit::faults_are_refused),
        ("gpu_commit_device_choice_names_its_reason", gpu_commit::device_choice_names_its_reason),
        ("gpu_commit_two_steps_match_cpu", gpu_steps::two_steps_match_cpu),
        ("gpu_commit_dropped_step_frees_the_device", gpu_steps::dropped_step_frees_the_device),
        ("gpu_commit_failures_between_steps_fall_back", gpu_steps::failures_between_steps_fall_back),
        ("gpu_commit_waits_before_it_frees", confined::device_waits_before_it_frees),
        ("gpu_power_host_check_catches_a_wrong_element", gpu_power::host_check_catches_a_wrong_element),
        ("gpu_power_table_matches_cpu", gpu_power::table_matches_cpu),
        ("gpu_power_rows_match_cpu", gpu_power::device_matches_cpu),
        ("gpu_power_faults_are_refused", gpu_power::faults_are_refused),
        ("gpu_power_limit_seam_only_lowers", gpu_power::limit_seam_only_lowers),
        ("gpu_main_host_checks_catch_a_wrong_value", gpu_mains::host_checks_catch_a_wrong_value),
        ("gpu_main_models_match_cpu", gpu_mains::models_match_cpu),
        ("gpu_main_passes_match_cpu", gpu_mains::passes_match_cpu),
        ("gpu_main_faults_are_refused", gpu_mains::faults_are_refused),
        ("gpu_main_limit_seam_only_lowers", gpu_mains::limit_seam_only_lowers),
        ("gpu_commit_limit_seam_only_lowers", gpu_prover::seam_only_lowers),
        ("gpu_prover_commits_above_the_limit", gpu_prover::commits_above_the_limit),
        ("gpu_prover_keeps_above_the_limit", gpu_prover::keeps_above_the_limit),
        ("gpu_prover_dispatch_failures_fall_back", gpu_prover::dispatch_failures_fall_back),
        ("gpu_prover_lying_gather_is_caught", gpu_prover::lying_gather_is_caught),
        ("gpu_prover_lying_power_rows_are_caught", gpu_prover::lying_powers_are_caught),
        ("gpu_prover_lying_passes_are_caught", gpu_prover::lying_passes_are_caught),
        ("gpu_prover_lone_lying_pass_is_caught", gpu_prover::lone_lying_pass_is_caught),
        ("gpu_prover_refused_copy_falls_back", gpu_prover::refused_copy_falls_back),
        ("gpu_prover_marks_wait_for_the_copy", confined::marks_wait_for_the_copy),
        ("gpu_prover_wrong_codeword_is_an_error", gpu_prover::wrong_codeword_is_an_error),
        ("gpu_prover_wrong_codeword_is_not_released", gpu_prover::wrong_codeword_is_not_released),
        ("gpu_prover_memory_refusals_fall_back", gpu_prover::memory_refusals_fall_back),
        ("gpu_prover_refused_warm_up_tries_again", gpu_prover::refused_warm_up_tries_again),
        ("gpu_prover_survives_device_loss", gpu_prover::device_loss_is_survived),
        ("gpu_prover_threads_share_the_device", gpu_prover::threads_share_the_device),
        ("gpu_merkle_threads_share_the_device", gpu_shared::threads_share_the_device),
        ("gpu_metal_lock_bars_the_pool", confined::metal_lock_bars_the_pool),
        ("gpu_opencl_names_no_pool", confined::opencl_names_no_pool),
        ("cli_gpu_hidden_device", cli::gpu_hidden_device),
        ("cli_binary_is_fresh", cli::binary_is_fresh),
        ("cli_bench_and_verify", cli::bench_and_verify),
        ("cli_serial_verifier", cli::serial_verifier),
        ("cli_isa_flag", cli::isa_flag),
        ("cli_seed_flag", cli::seed_flag),
        ("cli_profile_flag", cli::profile_flag),
        ("cli_bench_repeat_times", cli::repeat_times),
        ("cli_threads_warning", cli::threads_warning),
        ("cli_gpu_flag", cli::gpu_flag),
        ("cli_sparse_r1cs", cli::sparse_r1cs),
        ("cli_no_zk", cli::no_zk),
        ("r1cs_zero_knowledge_masks", r1cs_protocol::zero_knowledge_masks),
        ("r1cs_edge_cases_and_invalid_inputs", r1cs_protocol::edge_cases_and_invalid_inputs),
        ("baseline_sparse_r1cs", r1cs_protocol::baseline_sparse_r1cs),
        ("multi_stage_sparse_r1cs", r1cs_protocol::multi_stage_sparse_r1cs),
        ("canonical_sparse_r1cs", r1cs_protocol::canonical_sparse_r1cs),
        ("cli_bench_with_keccak", cli::bench_with_keccak),
        ("cli_search_is_admissible", cli::search_is_admissible),
        ("cli_paper_rows", cli::paper_rows),
        ("cli_small_field_search", cli::small_field_search),
        ("cli_paper_reproduction", cli::paper_reproduction),
    ]
}

#[derive(Debug, PartialEq, Eq)]
enum Mode {
    Gate { fresh: usize },
    Seed(u64),
    Hunt { seconds: u64 },
    GpuText(Kernel, Dialect),
    GpuPtx(zo0k::gpu::cuda::Module),
    GpuLost,
    GpuLostProver(u64),
    GpuLostQueued,
    GpuRefusedWarm,
    GpuShared,
    GpuMerkleShared,
    Guard(guard::Stage),
    Wasm { fresh: usize },
    Growth,
    Trap(TrapSite),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TrapSite {
    Main,
    Worker,
}

type Replay = (u64, Option<Isa>);

fn parse_seed(text: &str) -> Result<u64, String> {
    let parsed = match text.strip_prefix("0x") {
        Some(hex) => u64::from_str_radix(hex, 16),
        None => text.parse(),
    };
    parsed.map_err(|_| format!("not a seed: {text:?}"))
}

fn parse_mode(words: &[&str]) -> Result<Mode, String> {
    let number = |text: &str| text.parse::<u64>().map_err(|_| format!("not a number: {text:?}"));
    match words {
        [] => Ok(Mode::Gate { fresh: GATE_FRESH_SEEDS }),
        ["--fresh", count] => Ok(Mode::Gate { fresh: number(count)? as usize }),
        ["--seed", seed] => Ok(Mode::Seed(parse_seed(seed)?)),
        ["--hunt"] => Ok(Mode::Hunt { seconds: HUNT_SECONDS_DEFAULT }),
        ["--hunt", "--seconds", seconds] => Ok(Mode::Hunt { seconds: number(seconds)? }),
        ["--gpu-text", kernel, dialect] => {
            gpu_text::parse_text(kernel, dialect).map(|(kernel, dialect)| Mode::GpuText(kernel, dialect))
        }
        ["--gpu-ptx", module] => gpu_text::parse_ptx(module).map(Mode::GpuPtx),
        ["--gpu-lost"] => Ok(Mode::GpuLost),
        ["--gpu-lost-prover", after] => Ok(Mode::GpuLostProver(number(after)?)),
        ["--gpu-lost-queued"] => Ok(Mode::GpuLostQueued),
        ["--gpu-refused-warm"] => Ok(Mode::GpuRefusedWarm),
        ["--gpu-shared"] => Ok(Mode::GpuShared),
        ["--gpu-merkle-shared"] => Ok(Mode::GpuMerkleShared),
        ["--guard", stage] => guard::Stage::from_name(stage).map(Mode::Guard),
        ["--wasm"] => Ok(Mode::Wasm { fresh: WASM_FRESH_SEEDS }),
        ["--wasm", "--fresh", count] => Ok(Mode::Wasm { fresh: number(count)? as usize }),
        ["--growth"] => Ok(Mode::Growth),
        ["--trap", "main"] => Ok(Mode::Trap(TrapSite::Main)),
        ["--trap", "worker"] => Ok(Mode::Trap(TrapSite::Worker)),
        _ => Err(format!("unknown arguments {words:?}")),
    }
}

fn split_isa(arguments: &[String]) -> Result<(Vec<&str>, Option<&str>), String> {
    let mut rest = Vec::with_capacity(arguments.len());
    let mut name = None;
    let mut words = arguments.iter().map(String::as_str);
    for _ in 0..arguments.len() {
        let Some(word) = words.next() else { break };
        if word != "--isa" {
            rest.push(word);
            continue;
        }
        let value = words.next().ok_or("--isa needs the name of a tier")?;
        if name.replace(value).is_some() {
            return Err("--isa is given twice".into());
        }
    }
    assert!(rest.len() <= arguments.len());
    assert!(name.is_none() || rest.len() + 2 == arguments.len());
    Ok((rest, name))
}

fn parse_arguments(arguments: &[String]) -> Result<(Mode, Option<Isa>), String> {
    let (rest, name) = split_isa(arguments)?;
    let mode = parse_mode(&rest)?;
    let Some(name) = name else {
        return Ok((mode, None));
    };
    let known: Vec<&str> = Isa::ALL.iter().map(|isa| isa.name()).collect();
    assert!(!known.is_empty());
    let isa = Isa::from_name(name)
        .ok_or_else(|| format!("unknown isa {name:?}: the tiers are {}", known.join(", ")))?;
    if matches!(mode, Mode::Guard(_)) {
        return Err("--guard takes no --isa".into());
    }
    if matches!(mode, Mode::Wasm { .. }) {
        return Err("--wasm takes no --isa".into());
    }
    if mode == Mode::Growth {
        return Err("--growth takes no --isa".into());
    }
    if matches!(mode, Mode::Trap(_)) {
        return Err("--trap takes no --isa".into());
    }
    Ok((mode, Some(isa)))
}

fn isa_flag(forced: Option<Isa>) -> String {
    assert!(forced.is_none_or(|isa| isa.is_supported()));
    forced.map_or_else(String::new, |isa| format!(" --isa {}", isa.name()))
}

fn entropy_seed() -> u64 {
    use std::hash::{BuildHasher, Hasher};
    let mut hasher = std::collections::hash_map::RandomState::new().build_hasher();
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos());
    hasher.write_u128(nanos);
    hasher.write_u32(if cfg!(target_family = "wasm") { 0 } else { std::process::id() });
    let seed = hasher.finish();
    assert!(nanos > 0 || seed != 0);
    seed
}

pub fn run_scenario(seed: u64, verbose: bool, forced: Option<Isa>) -> Result<usize, Failure> {
    type Module = fn(&mut Ctx) -> Result<(), Failure>;
    let modules: [(u64, Module); 16] = [
        (1, fields::scenario),
        (2, primitives::scenario),
        (3, algebra::scenario),
        (4, rounds::scenario),
        (5, analysis::scenario),
        (6, zk::scenario),
        (7, protocol::scenario),
        (8, threads::scenario),
        (9, hashes::scenario),
        (10, r1cs_protocol::scenario),
        (11, isa::scenario),
        (12, gpu::scenario),
        (13, gpu_commit::scenario),
        (14, gpu_prover::scenario),
        (15, gpu_power::scenario),
        (16, gpu_mains::scenario),
    ];
    let mut checks = 0;
    for (stream, module) in modules {
        let mut ctx = Ctx::new(mix(seed, stream), verbose, forced);
        let outcome = module(&mut ctx);
        checks += ctx.checks_run;
        outcome?;
    }
    assert!(checks > 0);
    Ok(checks)
}

fn repro(seed: u64, forced: Option<Isa>) -> String {
    format!("cargo run --release --bin sim -- --seed {seed:#018x}{}", isa_flag(forced))
}

fn report_seed_failure(seed: u64, forced: Option<Isa>, failure: &Failure) {
    assert!(!failure.check.is_empty());
    let repro = repro(seed, forced);
    println!("FAIL seed={seed:#018x} check={}: {} | repro: {repro}", failure.check, failure.detail);
}

fn parse_corpus_line(line: &str) -> Result<Replay, String> {
    let mut tokens = line.split_whitespace();
    let seed = parse_seed(tokens.next().ok_or("a corpus line without a seed")?)?;
    let check = tokens.next().unwrap_or("");
    if check.starts_with("isa=") {
        return Err(format!("{seed:#018x}: {check} stands before the name of the check"));
    }
    let third = tokens.next().unwrap_or("");
    if let Some(stray) = tokens.find(|token| token.starts_with("isa=")) {
        return Err(format!("{seed:#018x}: {stray} does not follow the name of the check"));
    }
    let Some(name) = third.strip_prefix("isa=") else {
        return Ok((seed, None));
    };
    let isa = Isa::from_name(name).ok_or_else(|| format!("{seed:#018x}: unknown isa {name:?}"))?;
    assert_eq!(isa.name(), name);
    Ok((seed, Some(isa)))
}

fn corpus_line(seed: u64, check: &str, forced: Option<Isa>) -> String {
    assert!(!check.is_empty() && !check.contains(char::is_whitespace) && !check.starts_with("isa="));
    let token = forced.map_or_else(String::new, |isa| format!(" isa={}", isa.name()));
    let line = format!("{seed:#018x} {check}{token}");
    assert!(line.split_whitespace().count() == 2 + usize::from(forced.is_some()));
    line
}

fn load_corpus() -> Result<Vec<Replay>, String> {
    let text = std::fs::read_to_string(SEEDS_FILE).map_err(|e| format!("{SEEDS_FILE}: {e}"))?;
    let mut replays = Vec::new();
    for line in text.lines().map(str::trim).filter(|line| !line.is_empty() && !line.starts_with('#')) {
        replays.push(parse_corpus_line(line)?);
    }
    assert!(replays.len() <= text.lines().count());
    Ok(replays)
}

fn append_corpus(seed: u64, check: &str, forced: Option<Isa>) -> Result<(), String> {
    let known = load_corpus()?;
    if known.contains(&(seed, forced)) {
        return Ok(());
    }
    let line = corpus_line(seed, check, forced);
    let mut file = OpenOptions::new().append(true).open(SEEDS_FILE).map_err(|e| e.to_string())?;
    writeln!(file, "{line}").map_err(|e| e.to_string())?;
    assert!(parse_corpus_line(&line) == Ok((seed, forced)));
    Ok(())
}

fn corpus_tokens() -> Result<(), String> {
    let portable = Some(Isa::Portable);
    let cases: [(&str, Option<Replay>); 13] = [
        ("0x7", Some((7, None))),
        ("7 some_check", Some((7, None))),
        ("0x7 some_check (a cause)", Some((7, None))),
        ("0x7 some_check (isa=portable is a cause)", Some((7, None))),
        ("0x7 some_check isa=portable", Some((7, portable))),
        ("0x7 some_check isa=portable (a cause)", Some((7, portable))),
        ("0x7 isa=portable some_check", None),
        ("0x7 some_check (a cause) isa=portable", None),
        ("0x7 some_check isa=portable isa=portable", None),
        ("0x7 some_check isa=x86_64-avx99", None),
        ("0x7 some_check isa=", None),
        ("some_check isa=portable", None),
        ("", None),
    ];
    for (line, expected) in cases {
        let parsed = parse_corpus_line(line).ok();
        ensure(parsed == expected, || format!("the corpus line {line:?} parses as {parsed:?}"))?;
    }
    for forced in Isa::ALL.into_iter().map(Some).chain([None]) {
        let line = corpus_line(7, "some_check", forced);
        let parsed = parse_corpus_line(&format!("{line} (a cause)"));
        ensure(parsed == Ok((7, forced)), || format!("the corpus line {line:?} parses as {parsed:?}"))?;
    }
    let lacking = Isa::ALL.into_iter().find(|isa| !isa.is_supported());
    let corpus: Vec<Replay> =
        [(1, None), (2, portable)].into_iter().chain(lacking.map(|isa| (3, Some(isa)))).collect();
    assert!(corpus.len() == 2 + usize::from(lacking.is_some()));
    assert!(lacking.is_none_or(|isa| !Isa::available().contains(&isa)));
    for forced in [None, portable, Some(Isa::detect())] {
        let replays = corpus_replays(&corpus, forced);
        ensure(replays == [(1, forced), (2, portable)], || {
            format!("the corpus {corpus:?} is replayed as {replays:?} under {forced:?}")
        })?;
    }
    Ok(())
}

const REJECTED_ARGUMENTS: [&[&str]; 23] = [
    &["--gpu-merkle-shared", "7"],
    &["--gpu-shared", "7"],
    &["--gpu-lost-queued", "7"],
    &["--gpu-lost", "50"],
    &["--gpu-lost-prover"],
    &["--gpu-lost-prover", "soon"],
    &["--gpu-lost-prover", "7", "8"],
    &["--gpu-refused-warm", "7"],
    &["--gpu-ptx"],
    &["--gpu-ptx", "bogus"],
    &["--wasm", "50"],
    &["--isa", "portable", "--wasm"],
    &["--growth", "50"],
    &["--isa", "portable", "--growth"],
    &["--trap"],
    &["--trap", "thread"],
    &["--isa", "portable", "--trap", "main"],
    &["--isa"],
    &["--fresh", "50", "--isa"],
    &["--isa", "portable", "--isa", "portable"],
    &["--isa", UNKNOWN_ISA],
    &["--isa", "portable", "--guard", "kernels"],
    &["--isa", "portable", "--bogus"],
];

fn argument_forms() -> Result<(), String> {
    const { assert!(GATE_FRESH_SEEDS != 50 && HUNT_SECONDS_DEFAULT != 20 && WASM_FRESH_SEEDS != 50) };
    let portable = Some(Isa::Portable);
    let accepted: [(&[&str], Mode, Option<Isa>); 18] = [
        (&["--gpu-merkle-shared"], Mode::GpuMerkleShared, None),
        (&["--gpu-lost"], Mode::GpuLost, None),
        (&["--gpu-lost-prover", "7"], Mode::GpuLostProver(7), None),
        (&["--gpu-lost-queued"], Mode::GpuLostQueued, None),
        (&["--gpu-refused-warm"], Mode::GpuRefusedWarm, None),
        (&["--gpu-shared"], Mode::GpuShared, None),
        (&["--gpu-ptx", "common"], Mode::GpuPtx(zo0k::gpu::cuda::Module::Common), None),
        (&["--wasm"], Mode::Wasm { fresh: WASM_FRESH_SEEDS }, None),
        (&["--growth"], Mode::Growth, None),
        (&["--trap", "main"], Mode::Trap(TrapSite::Main), None),
        (&["--trap", "worker"], Mode::Trap(TrapSite::Worker), None),
        (&["--wasm", "--fresh", "50"], Mode::Wasm { fresh: 50 }, None),
        (&["--fresh", "50"], Mode::Gate { fresh: 50 }, None),
        (&["--isa", "portable"], Mode::Gate { fresh: GATE_FRESH_SEEDS }, portable),
        (&["--isa", "portable", "--fresh", "50"], Mode::Gate { fresh: 50 }, portable),
        (&["--seed", "0x1", "--isa", "portable"], Mode::Seed(1), portable),
        (&["--hunt", "--isa", "portable"], Mode::Hunt { seconds: HUNT_SECONDS_DEFAULT }, portable),
        (&["--hunt", "--seconds", "20", "--isa", "portable"], Mode::Hunt { seconds: 20 }, portable),
    ];
    let parse = |words: &[&str]| {
        let arguments: Vec<String> = words.iter().map(|word| word.to_string()).collect();
        parse_arguments(&arguments)
    };
    for (words, mode, forced) in accepted {
        let parsed = parse(words);
        ensure(parsed == Ok((mode, forced)), || format!("the arguments {words:?} parse as {parsed:?}"))?;
    }
    for words in REJECTED_ARGUMENTS {
        let parsed = parse(words);
        ensure(parsed.is_err(), || format!("the arguments {words:?} parse as {parsed:?}"))?;
    }
    for isa in Isa::ALL {
        let parsed = parse(&["--seed", "0x1", "--isa", isa.name()]);
        ensure(parsed == Ok((Mode::Seed(1), Some(isa))), || format!("--isa {isa} parses as {parsed:?}"))?;
    }
    assert!(Isa::from_name(UNKNOWN_ISA).is_none() && Isa::Portable.is_supported());
    ensure(repro(7, portable).ends_with(" --seed 0x0000000000000007 --isa portable"), || {
        format!("the repro line of a forced seed is {:?}", repro(7, portable))
    })?;
    ensure(!repro(7, None).contains("--isa") && tiers(portable).starts_with("--isa portable, "), || {
        format!("the forced tier is misreported: {:?}, {:?}", repro(7, None), tiers(portable))
    })
}

fn forced_children() -> Result<(), String> {
    assert!(Isa::from_name(UNKNOWN_ISA).is_none());
    if cfg!(target_family = "wasm") {
        report::skip("sim_isa_flag_children");
        return Ok(());
    }
    let seed = format!("{FORCED_CHILD_SEED:#x}");
    let ran = |arguments: &[&str]| {
        let output = run_self(arguments)?;
        Ok::<_, String>((output.status.code(), String::from_utf8_lossy(&output.stdout).into_owned()))
    };
    let (code, printed) = ran(&["--seed", &seed, "--isa", UNKNOWN_ISA])?;
    ensure(code == Some(2) && printed.is_empty(), || {
        format!("--isa {UNKNOWN_ISA} exits with {code:?} after printing {printed:?}")
    })?;
    if let Some(lacking) = Isa::ALL.into_iter().find(|isa| !isa.is_supported()) {
        let (code, printed) = ran(&["--seed", &seed, "--isa", lacking.name()])?;
        let skip = format!("sim SKIP: this machine lacks isa {lacking}, ");
        ensure(code == Some(0) && printed.starts_with(&skip) && printed.lines().count() == 1, || {
            format!("--isa {lacking} exits with {code:?} after printing {printed:?}")
        })?;
    }
    let (code, printed) = ran(&["--isa", "portable", "--seed", &seed])?;
    let cpus: Vec<&str> = printed.lines().filter_map(|line| line.strip_prefix("  cpu ")).collect();
    let detected = format!("{} ", Isa::detect());
    let moved = cpus.iter().filter(|cpu| cpu.starts_with("portable ")).count();
    let kept = cpus.iter().filter(|cpu| cpu.starts_with(&detected)).count();
    let verdict = format!("sim PASS: seed {FORCED_CHILD_SEED:#018x} --isa portable, ");
    let passed = printed.lines().last().is_some_and(|line| line.starts_with(&verdict));
    let failure = printed.lines().find(|line| line.starts_with("FAIL")).unwrap_or("no check of it fails");
    assert!(moved <= cpus.len() && kept <= cpus.len());
    ensure(code == Some(0) && passed && moved > 0 && (kept == 0 || Isa::detect() == Isa::Portable), || {
        format!("--isa portable --seed {seed} exits with {code:?} on the cpus {cpus:?}: {failure}")
    })
}

fn isa_flag_and_corpus_token() -> Result<(), String> {
    corpus_tokens()?;
    argument_forms()?;
    report::forced_cpus()?;
    forced_children()
}

fn run_one_offs() -> (usize, usize) {
    let mut checks = one_off_checks();
    checks.retain(|(name, _)| !(cfg!(target_family = "wasm") && name.starts_with("cli_")));
    let mut failures = 0;
    for (name, check) in &checks {
        if let Err(detail) = guarded(check) {
            println!("FAIL one-off={name}: {detail} | repro: cargo build --release && target/release/sim");
            failures += 1;
        }
    }
    assert!(failures <= checks.len());
    (checks.len(), failures)
}

fn run_seeds(replays: impl Iterator<Item = Replay>) -> (usize, usize) {
    let (mut count, mut failures) = (0, 0);
    for (seed, forced) in replays {
        count += 1;
        if let Err(failure) = run_scenario(seed, false, forced) {
            report_seed_failure(seed, forced, &failure);
            failures += 1;
        }
    }
    assert!(failures <= count);
    (count, failures)
}

fn corpus_replays(corpus: &[Replay], forced: Option<Isa>) -> Vec<Replay> {
    assert!(forced.is_none_or(|isa| isa.is_supported()));
    let replays: Vec<Replay> = corpus
        .iter()
        .map(|&(seed, isa)| (seed, isa.or(forced)))
        .filter(|(_, isa)| isa.is_none_or(|isa| isa.is_supported()))
        .collect();
    assert!(replays.len() <= corpus.len());
    replays
}

fn run_corpus(forced: Option<Isa>) -> (usize, usize) {
    let corpus = match load_corpus() {
        Ok(corpus) => corpus,
        Err(error) => {
            println!("FAIL corpus: {error}");
            return (1, 1);
        }
    };
    let replays = corpus_replays(&corpus, forced);
    let skipped = corpus.len() - replays.len();
    if skipped > 0 {
        println!("sim corpus: skipped {skipped} of {} seeds, this machine lacks their isa", corpus.len());
    }
    assert!(replays.len() <= corpus.len());
    run_seeds(replays.into_iter())
}

fn arithmetic() -> &'static str {
    if cfg!(any(
        all(target_arch = "aarch64", target_feature = "aes"),
        all(target_arch = "x86_64", target_feature = "pclmulqdq")
    )) {
        "carry-less"
    } else {
        "portable"
    }
}

fn tiers(forced: Option<Isa>) -> String {
    let detected = format!("isa {} of {} tiers", Isa::detect().name(), Isa::available().len());
    assert!(forced.is_none_or(|isa| isa.is_supported()));
    match forced {
        Some(isa) => format!("--isa {}, detected {detected}", isa.name()),
        None => detected,
    }
}

fn report_limits() -> usize {
    let skipped = report::skipped();
    let unexpected = report::skips_unexpected(&skipped);
    for name in &unexpected {
        println!(
            "FAIL skip={name}: only a wasm target may skip this check | repro: cargo build --release && target/release/sim"
        );
    }
    let names: String = skipped.iter().map(|name| format!(" {name}")).collect();
    println!("sim limits: threads {}; skipped {}:{names}", zo0k::parallel::threads_limit(), skipped.len());
    assert!(unexpected.len() <= skipped.len());
    assert!(names.split_whitespace().count() == skipped.len());
    unexpected.len()
}

fn run_gate(fresh: usize, forced: Option<Isa>) -> usize {
    let start = Instant::now();
    let (one_offs, one_off_failures) = if forced.is_none() { run_one_offs() } else { (0, 0) };
    let passed = if forced.is_none() {
        format!("{}/{one_offs}", one_offs - one_off_failures)
    } else {
        "not run".to_string()
    };
    let (corpus_count, corpus_failures) = run_corpus(forced);
    let base = entropy_seed();
    let (fresh_count, fresh_failures) = run_seeds((0..fresh as u64).map(|i| (base.wrapping_add(i), forced)));
    let failures = one_off_failures + corpus_failures + fresh_failures + report_limits();
    let verdict = if failures == 0 { "PASS" } else { "FAIL" };
    println!(
        "sim {verdict}: one-offs {passed}, corpus {}/{corpus_count}, fresh {}/{fresh_count} (seeds {base:#018x}..+{fresh}), {:.1} s, {} arithmetic, {}, {}",
        corpus_count - corpus_failures,
        fresh_count - fresh_failures,
        start.elapsed().as_secs_f64(),
        arithmetic(),
        tiers(forced),
        gpu::describe(),
    );
    failures
}

fn run_single(seed: u64, forced: Option<Isa>) -> usize {
    let flag = isa_flag(forced);
    println!("sim seed {seed:#018x}{flag}");
    let start = Instant::now();
    match run_scenario(seed, true, forced) {
        Ok(checks) => {
            let seconds = start.elapsed().as_secs_f64();
            println!("sim PASS: seed {seed:#018x}{flag}, {checks} checks, {seconds:.1} s");
            0
        }
        Err(failure) => {
            report_seed_failure(seed, forced, &failure);
            1
        }
    }
}

fn run_hunt(seconds: u64, forced: Option<Isa>) -> usize {
    let start = Instant::now();
    let budget = Duration::from_secs(seconds);
    let base = entropy_seed();
    let flag = isa_flag(forced);
    println!("sim hunt: seeds from {base:#018x} for {seconds} s{flag}");
    for i in 0..HUNT_SEEDS_MAX {
        if start.elapsed() >= budget {
            println!(
                "sim PASS: hunt of {i} seeds {base:#018x}..+{i}{flag}, {:.1} s",
                start.elapsed().as_secs_f64()
            );
            return 0;
        }
        let seed = base.wrapping_add(i);
        if let Err(failure) = run_scenario(seed, false, forced) {
            report_seed_failure(seed, forced, &failure);
            if let Err(error) = append_corpus(seed, &failure.check, forced) {
                println!("FAIL corpus: cannot record {seed:#018x}: {error}");
            }
            return 1;
        }
    }
    0
}

fn trap(site: TrapSite) {
    assert!(matches!(site, TrapSite::Main | TrapSite::Worker));
    assert!(!TRAP_MESSAGE.is_empty());
    panic!("{TRAP_MESSAGE} on the {site:?} thread");
}

fn run_trap(site: TrapSite) -> usize {
    let outcome = match site {
        TrapSite::Main => {
            trap(site);
            Ok(())
        }
        TrapSite::Worker => std::thread::Builder::new()
            .spawn(move || trap(site))
            .map_err(|e| format!("no worker thread starts: {e}"))
            .and_then(|worker| worker.join().map_err(|_| "the process outlives the panic".to_string())),
    };
    let detail = outcome.err().unwrap_or_else(|| "the panic returned".to_string());
    assert!(!detail.is_empty());
    println!("FAIL trap: {detail}");
    1
}

#[cfg(not(target_family = "wasm"))]
fn run_wasm(fresh: usize) -> usize {
    wasm::run(fresh)
}

#[cfg(target_family = "wasm")]
fn run_wasm(fresh: usize) -> usize {
    println!("FAIL wasm: a wasm sim cannot drive the {fresh} seeds of a wasm gate");
    1
}

fn main() -> ExitCode {
    report::install_panic_hook();
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let (mode, forced) = match parse_arguments(&arguments) {
        Ok(parsed) => parsed,
        Err(error) => {
            eprintln!("error: {error}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    if let Some(isa) = forced.filter(|isa| !isa.is_supported()) {
        let available: Vec<&str> = Isa::available().iter().map(|isa| isa.name()).collect();
        println!("sim SKIP: this machine lacks isa {}, it has {}", isa.name(), available.join(", "));
        return ExitCode::SUCCESS;
    }
    let failures = match mode {
        Mode::Gate { fresh } => run_gate(fresh, forced),
        Mode::Seed(seed) => run_single(seed, forced),
        Mode::Hunt { seconds } => run_hunt(seconds, forced),
        Mode::GpuText(kernel, dialect) => gpu_text::print_text(kernel, dialect),
        Mode::GpuPtx(module) => gpu_text::print_ptx(module),
        Mode::GpuLost => return gpu_faults::lost_device_child(),
        Mode::GpuLostProver(after) => return gpu_prover::lost_child(after),
        Mode::GpuLostQueued => return gpu_steps::lost_between_child(),
        Mode::GpuRefusedWarm => return gpu_prover::refused_warm_child(),
        Mode::GpuShared => return gpu_prover::shared_child(),
        Mode::GpuMerkleShared => return gpu_shared::child(),
        Mode::Guard(stage) => return guard::run_child(stage),
        Mode::Wasm { fresh } => run_wasm(fresh),
        Mode::Growth => growth::run(),
        Mode::Trap(site) => run_trap(site),
    };
    if failures == 0 { ExitCode::SUCCESS } else { ExitCode::FAILURE }
}
