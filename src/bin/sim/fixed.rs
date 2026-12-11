use crate::analysis::{VARIANTS, exact_expected_opening, layout_invariants, soundness_invariants};
use crate::prng::Prng;
use crate::report::ensure;
use zo0k::costs::{Costs, ExpectedOpening};
use zo0k::merkle::MerkleTree;
use zo0k::parameters::{
    Layout, MASK_LEN, MAX_NUM_VARIABLES, MAX_QUERIES, Parameters, Round, StageParameters, Variant,
};
use zo0k::reed_solomon::MAX_DOMAIN_SIZE;
use zo0k::soundness::{CodeBounds, Soundness, analyze};
use zo0k::tuning::{
    Analysis, STANDARD_MAX_NUM_VARIABLES, assign_pow_bits, assign_pow_bits_and_slack, optimize_queries,
    polish_queries, uniform_queries,
};
use zo0k::{Blake3, Digest, Field, FieldSize, Gf2_128, Gf2_256, Protocol, RsField};

const FIELD: FieldSize = Gf2_256::SIZE;

fn paper_parameters(pow_bits: u32) -> Parameters {
    Parameters {
        num_variables: 20,
        stages: [(3, 448512, 87), (3, 133120, 52), (3, 50688, 34), (3, 19968, 26)]
            .map(|(folding, domain_size, queries)| StageParameters::new(folding, domain_size, queries))
            .to_vec(),
        security_bits: 100,
        pow_bits,
        base_case_pow_bits: 0,
        johnson_slack: 0.0002,
    }
}

fn schedule(pow_bits: u32) -> Parameters {
    Parameters {
        num_variables: 20,
        stages: [(4, 448512), (3, 133120), (3, 50688), (3, 19968)]
            .map(|(folding, domain_size)| StageParameters::new(folding, domain_size, 0))
            .to_vec(),
        security_bits: 100,
        pow_bits,
        base_case_pow_bits: 0,
        johnson_slack: 0.0002,
    }
}

fn error(e: zo0k::Error) -> String {
    e.to_string()
}

pub fn recorded_layout() -> Result<(), String> {
    let parameters = paper_parameters(24);
    let layout = Layout::new(&parameters, Variant::ZeroKnowledge).map_err(error)?;
    let mains: Vec<usize> = layout.stages.iter().map(|s| s.main_len).collect();
    ensure(mains == [1 << 17, 1 << 14, 1 << 11, 1 << 8], || format!("main lengths {mains:?}"))?;
    ensure(layout.oracle_len() == 8 * (448512 + 133120 + 50688 + 19968) + 19968, || "oracle length".into())?;
    let last = layout.last();
    ensure(
        layout.message_len() == 2 * 12 + 2 * 4 + last.main_len + last.aux_len + last.seed_len + 2,
        || "message length".into(),
    )?;
    ensure(layout.round_count() == 12 + 3 * 4, || "round count".into())?;
    let baseline = Layout::new(&parameters, Variant::Baseline).map_err(error)?;
    ensure(baseline.oracle_len() == 8 * (448512 + 133120 + 50688 + 19968), || {
        "baseline oracle length".into()
    })?;
    ensure(baseline.message_len() == 2 * 12 + 3 + 256 && baseline.round_count() == 12 + 7, || {
        "baseline lengths".into()
    })?;
    for stage in &baseline.stages {
        ensure((stage.aux_len, stage.mask_len, stage.seed_len, stage.pad_len) == (0, 0, 0, 0), || {
            "baseline randomness".into()
        })?;
    }
    let mut ground = parameters.clone();
    ground.stages[1].sumcheck_pow_bits = 7;
    ground.stages[2].ood_pow_bits = 5;
    ground.base_case_pow_bits = 9;
    for variant in VARIANTS {
        layout_invariants(&parameters, variant)?;
        layout_invariants(&ground, variant)?;
    }
    ensure(MASK_LEN == 2, || "the mask has two entries".into())
}

const ORACLE_RULE: &str = "invalid parameters: the oracles have more than 2^48 field elements";

pub fn invalid_parameters() -> Result<(), String> {
    let edits: [fn(&mut Parameters); 22] = [
        |p| p.stages.clear(),
        |p| p.stages[1].folding = 0,
        |p| p.stages[0].folding = 12,
        |p| p.stages[2].queries = 0,
        |p| p.stages[3].domain_size = 291,
        |p| p.stages[0].domain_size = usize::try_from(MAX_DOMAIN_SIZE + 1).unwrap_or(0),
        |p| p.stages[0].folding = usize::MAX,
        |p| p.stages.iter_mut().for_each(|stage| stage.folding = 1 << (usize::BITS - 2)),
        |p| p.num_variables = 41,
        |p| p.security_bits = 0,
        |p| p.security_bits = 257,
        |p| p.security_bits = u32::MAX,
        |p| p.stages[0].queries = usize::MAX,
        |p| p.stages[0].queries = MAX_QUERIES + 1,
        |p| p.stages[0].domain_size = if usize::BITS > 32 { usize::MAX } else { 0 },
        |p| p.johnson_slack = f64::NAN,
        |p| p.johnson_slack = 0.0001,
        |p| p.pow_bits = 41,
        |p| p.base_case_pow_bits = 41,
        |p| p.stages[0].sumcheck_pow_bits = 41,
        |p| p.stages[0].ood_pow_bits = 41,
        |p| p.stages[3].ood_pow_bits = 1,
    ];
    for (index, edit) in edits.iter().enumerate() {
        let mut parameters = paper_parameters(24);
        edit(&mut parameters);
        ensure(Layout::new(&parameters, Variant::ZeroKnowledge).is_err(), || {
            format!("invalid edit {index} is accepted")
        })?;
    }
    let domain_size = usize::try_from(MAX_DOMAIN_SIZE).unwrap_or(usize::MAX);
    let huge = Parameters {
        num_variables: MAX_NUM_VARIABLES,
        stages: vec![StageParameters::new(MAX_NUM_VARIABLES, domain_size, 8)],
        security_bits: 1,
        pow_bits: 0,
        base_case_pow_bits: 0,
        johnson_slack: 0.1,
    };
    let rejected = Layout::new(&huge, Variant::ZeroKnowledge).map_err(error);
    ensure(rejected == Err(ORACLE_RULE.into()), || format!("oracles above 2^48 give {rejected:?}"))?;
    let edits: [fn(&mut Parameters); 3] = [
        |p| p.stages[0].sumcheck_pow_bits = 20,
        |p| p.stages[0].ood_pow_bits = 6,
        |p| p.base_case_pow_bits = 15,
    ];
    let mut encodings = vec![paper_parameters(24).to_bytes()];
    for edit in edits {
        let mut parameters = paper_parameters(24);
        edit(&mut parameters);
        Layout::new(&parameters, Variant::ZeroKnowledge).map_err(error)?;
        encodings.push(parameters.to_bytes());
    }
    encodings.sort();
    encodings.dedup();
    ensure(encodings.len() == 4, || "proofs of work are not bound by the encoding".into())
}

pub fn recorded_code_bounds() -> Result<(), String> {
    let (d, n, slack) = (131162usize, 448512usize, 0.0002);
    let bounds = CodeBounds::new(d, n, slack).map_err(error)?;
    let rho = (d - 1) as f64 / n as f64;
    let delta = 1.0 - ((d + 1) as f64 / n as f64).sqrt() - slack;
    ensure((bounds.delta - delta).abs() < 1e-15 && bounds.delta < delta, || "delta".into())?;
    let johnson = (1.0 - rho) / ((1.0 - delta).powi(2) - rho);
    ensure(bounds.list_size >= johnson && bounds.list_size < johnson + 1.0 + 1e-6, || "list size".into())?;
    ensure(bounds.delta < 1.0 - rho.sqrt(), || "delta beyond Johnson".into())?;
    let m = (rho.sqrt() / (1.0 - rho.sqrt() - delta)).ceil().max(3.0) + 0.5;
    let mca = (2.0 * m.powi(5) + 3.0 * m * delta * rho) / (3.0 * rho.powf(1.5)) * n as f64 + m / rho.sqrt();
    ensure((bounds.mca_numerator / mca - 1.0).abs() < 1e-9, || "mca numerator".into())?;
    for dimension in [n, n - 2, 1, 0] {
        ensure(CodeBounds::new(dimension, n, slack).is_err(), || {
            format!("a code of dimension {dimension} is accepted")
        })?;
    }
    Ok(())
}

pub fn recorded_soundness() -> Result<(), String> {
    let close = |actual: f64, expected: f64| (actual / expected - 1.0).abs() < 1e-12;
    let parameters = paper_parameters(24);
    let layout = Layout::new(&parameters, Variant::ZeroKnowledge).map_err(error)?;
    let soundness = analyze(&layout, &parameters, 256).map_err(error)?;
    let codes = [
        (131162, 0.4590224708398836, 3205.0, 2.4732947342722602e23),
        (16451, 0.6482495194362331, 5630.0, 2.066351765865866e22),
        (2094, 0.7964990369780394, 7936.0, 6.096142117124786e20),
        (291, 0.8788727597441442, 6634.0, 2.2855128317013386e18),
    ];
    for (code, (dimension, delta, list_size, mca)) in soundness.codes.iter().zip(codes) {
        ensure(code.dimension == dimension && code.list_size == list_size, || {
            format!("code of dimension {dimension}")
        })?;
        ensure(close(code.delta, delta) && close(code.mca_numerator, mca), || {
            format!("bounds of dimension {dimension}")
        })?;
    }
    let rounds = [
        (Round::SumcheckBatching, 2.7678920219077695e-74, 0.0),
        (Round::Fold(1), 8.543916084641106e-54, 0.0),
        (Round::Fold(2), 4.271958042320553e-54, 0.0),
        (Round::Fold(3), 2.1359790211602764e-54, 0.0),
        (Round::OutOfDomain, 1.7951991056916693e-65, 0.0),
        (Round::QueryAndBatch, 4.2787033489359916e-72, 3.646471006694588e-31),
    ];
    for (round, (kind, algebraic, query)) in soundness.rounds.iter().zip(rounds) {
        ensure((round.stage, round.round) == (0, kind), || format!("round {kind:?}"))?;
        ensure(round.pow_bits == if kind == Round::QueryAndBatch { 24 } else { 0 }, || {
            format!("pow of {kind:?}")
        })?;
        ensure(close(round.algebraic * 2f64.powi(round.pow_bits as i32), algebraic), || {
            format!("algebraic error of {kind:?}")
        })?;
        ensure(round.query == query || close(round.query, query), || format!("query error of {kind:?}"))?;
    }
    let last = &soundness.rounds[22..];
    ensure((last[0].round, last[1].round) == (Round::BaseCaseCombination, Round::BaseCaseQuery), || {
        "last rounds".into()
    })?;
    ensure(
        close(last[0].algebraic, 1.973807404940402e-59) && close(last[1].query, 8.700966316775354e-32),
        || "base case errors".into(),
    )?;
    ensure(
        close(soundness.total_bits, 100.00237296826924)
            && close(soundness.algebraic_bits, 175.36281156799046),
        || "total bits".into(),
    )?;
    let mut baseline = parameters.clone();
    for (stage, (domain_size, queries)) in
        baseline.stages.iter_mut().zip([(452608, 86), (138240, 51), (46592, 35), (17664, 26)])
    {
        (stage.domain_size, stage.queries) = (domain_size, queries);
    }
    let layout = Layout::new(&baseline, Variant::Baseline).map_err(error)?;
    let soundness = analyze(&layout, &baseline, 256).map_err(error)?;
    ensure(
        close(soundness.total_bits, 100.00981160174943)
            && close(soundness.algebraic_bits, 175.36369215618043),
        || "baseline bits".into(),
    )
}

pub fn soundness_targets() -> Result<(), String> {
    let parameters = paper_parameters(24);
    for variant in VARIANTS {
        soundness_invariants(&parameters, variant, FIELD)?;
    }
    let layout = Layout::new(&parameters, Variant::ZeroKnowledge).map_err(error)?;
    ensure(analyze(&layout, &parameters, 128).is_err(), || "the smaller field meets 100 bits".into())?;
    let weak = paper_parameters(0);
    ensure(analyze(&layout, &weak, 256).is_err(), || "no grinding meets 100 bits".into())?;
    let mut fewer = paper_parameters(24);
    fewer.stages[0].queries -= 3;
    let layout = Layout::new(&fewer, Variant::ZeroKnowledge).map_err(error)?;
    ensure(analyze(&layout, &fewer, 256).is_err(), || "fewer queries meet the target".into())?;
    fewer.security_bits = 90;
    ensure(analyze(&layout, &fewer, 256).is_ok(), || "a lower target is not met".into())?;
    let mut ground = paper_parameters(24);
    ground.stages[0].sumcheck_pow_bits = 20;
    ground.stages[1].ood_pow_bits = 6;
    ground.base_case_pow_bits = 11;
    let layout = Layout::new(&ground, Variant::ZeroKnowledge).map_err(error)?;
    let before = Soundness::new(&layout, &paper_parameters(24), 128).map_err(error)?;
    let after = Soundness::new(&layout, &ground, 128).map_err(error)?;
    ensure(after.algebraic_bits > before.algebraic_bits + 2.0, || {
        "grinding does not improve the algebraic error".into()
    })?;
    let baseline = Layout::new(&ground, Variant::Baseline).map_err(error)?;
    let rounds = Soundness::new(&baseline, &ground, 128).map_err(error)?.rounds;
    ensure(rounds.iter().all(|round| round.pow_bits != 11), || {
        "the baseline credits a base case combination".into()
    })
}

pub fn expected_openings() -> Result<(), String> {
    for num_leaves in [1usize, 2, 3, 5, 8, 9, 11] {
        for queries in 1..=3u32 {
            exact_expected_opening(num_leaves, queries)?;
        }
    }
    let (num_leaves, queries) = (9792, 69);
    let tree = MerkleTree::new::<Blake3>(&zo0k::Cpu::detect(), vec![Digest::default(); num_leaves]);
    let mut prng = Prng::new(0x5eed_0030);
    let trials = 300;
    let mut digests = 0;
    for _ in 0..trials {
        let mut positions: Vec<usize> = (0..queries).map(|_| prng.below(num_leaves)).collect();
        positions.sort_unstable();
        positions.dedup();
        digests += tree.open(&positions).len();
    }
    let expected = ExpectedOpening::new(num_leaves, queries).digests;
    ensure((digests as f64 / trials as f64 / expected - 1.0).abs() < 0.01, || {
        "sampled openings differ from the expectation".into()
    })
}

const WIDE_LEAF_DEPTH: u64 = 32;
const WIDE_LEAF_DEPTH_SUMS: [(u64, u64); 2] =
    [((1 << 31) + 1, (1 << 36) + 1), ((1 << 32) - 1, WIDE_LEAF_DEPTH * ((1 << 32) - 1) - 1)];
const WIDE_QUERIES: [usize; 3] = [2, 64, 4096];

pub fn wide_leaf_counts() -> Result<(), String> {
    for (num_leaves, depth_sum) in WIDE_LEAF_DEPTH_SUMS {
        assert!(num_leaves > 1 << 31 && num_leaves <= u64::from(u32::MAX));
        assert!(depth_sum > (WIDE_LEAF_DEPTH - 1) * num_leaves && depth_sum < WIDE_LEAF_DEPTH * num_leaves);
        let count = usize::try_from(num_leaves).map_err(|_| format!("{num_leaves} leaves do not fit"))?;
        let single = ExpectedOpening::new(count, 1);
        let path = depth_sum as f64 / num_leaves as f64;
        ensure((single.leaves - 1.0).abs() < 1e-6 && (single.digests - path).abs() < 1e-3, || {
            format!(
                "one query in {num_leaves} leaves opens {} leaves and {} digests",
                single.leaves, single.digests
            )
        })?;
        for queries in WIDE_QUERIES {
            let opening = ExpectedOpening::new(count, queries);
            let (most, collisions) = (queries as f64, (queries * queries) as f64 / num_leaves as f64);
            let leaves_fit = opening.leaves <= most && opening.leaves > most - collisions;
            let digests_fit =
                opening.digests > single.digests && opening.digests <= most * WIDE_LEAF_DEPTH as f64;
            ensure(leaves_fit && digests_fit, || {
                format!(
                    "{queries} queries in {num_leaves} leaves open {} leaves and {} digests",
                    opening.leaves, opening.digests
                )
            })?;
        }
    }
    Ok(())
}

const WIDE_NUM_VARIABLES: usize = 25;
const WIDE_ORACLE_BYTES: u64 = 4_582_309_888;

pub fn wide_oracle_bytes() -> Result<(), String> {
    const { assert!(WIDE_ORACLE_BYTES > u32::MAX as u64 && WIDE_NUM_VARIABLES <= STANDARD_MAX_NUM_VARIABLES) };
    let field = Gf2_128::SIZE;
    let parameters = Parameters::standard(WIDE_NUM_VARIABLES, 100, field).map_err(error)?;
    let layout = Layout::new(&parameters, Variant::ZeroKnowledge).map_err(error)?;
    let rows: u128 = layout.stages.iter().map(|s| s.rows() as u128 * s.domain_size as u128).sum();
    let cells = rows + layout.last().domain_size as u128;
    ensure(u128::from(layout.oracle_len()) == cells, || {
        format!("the oracles hold {cells} cells, the layout counts {}", layout.oracle_len())
    })?;
    let costs = Costs::new(&layout, &parameters, field.bytes);
    ensure(costs.oracle_bytes == WIDE_ORACLE_BYTES && u128::from(costs.oracle_bytes) == 16 * cells, || {
        format!("the oracles of {cells} cells take {} bytes, not {WIDE_ORACLE_BYTES}", costs.oracle_bytes)
    })?;
    let rest = costs.message_bytes + costs.pow_nonce_bytes;
    ensure(rest > 0 && costs.iop_bytes == WIDE_ORACLE_BYTES + rest, || {
        format!("the proof of {WIDE_ORACLE_BYTES} oracle bytes and {rest} others takes {}", costs.iop_bytes)
    })?;
    wide_stage_costs()
}

type WideStageCosts = (usize, (usize, usize, usize), usize, u64, u64);

const WIDE_STAGE_COSTS: [WideStageCosts; 3] = [
    (31, (28, 1 << 12, 100), 16, 17_592_186_109_952, 2_704),
    (31, (1, 1 << 31, 100), 16, 103_079_215_104, 17_179_870_896),
    (30, (2, 1 << 30, 50), 32, 171_798_691_840, 8_589_936_480),
];

fn wide_stage_costs() -> Result<(), String> {
    for (num_variables, (folding, domain_size, queries), field_bytes, oracle_bytes, message_bytes) in
        WIDE_STAGE_COSTS
    {
        assert!(folding <= num_variables && num_variables <= MAX_NUM_VARIABLES);
        assert!(oracle_bytes > u64::from(u32::MAX) && queries < domain_size);
        let parameters = Parameters {
            num_variables,
            stages: vec![StageParameters::new(folding, domain_size, queries)],
            security_bits: 1,
            pow_bits: 0,
            base_case_pow_bits: 0,
            johnson_slack: 0.02,
        };
        let stage =
            format!("a stage of {folding} folds over {domain_size} points for {num_variables} variables");
        let layout = Layout::new(&parameters, Variant::ZeroKnowledge).map_err(error)?;
        let costs = Costs::new(&layout, &parameters, field_bytes);
        let sizes = (costs.oracle_bytes, costs.message_bytes, costs.pow_nonce_bytes, costs.root_bytes);
        ensure(sizes == (oracle_bytes, message_bytes, 0, 32), || {
            format!("{stage} costs {sizes:?} bytes, not {oracle_bytes} and {message_bytes}")
        })?;
        ensure(costs.iop_bytes == oracle_bytes + message_bytes, || {
            format!("{stage} has a proof of {} bytes", costs.iop_bytes)
        })?;
        let column_bytes = field_bytes as f64 * (1u64 << folding) as f64;
        let most = queries as f64;
        let least = most - most * most / domain_size as f64;
        let opening = costs.expected_opening_bytes;
        ensure(opening > column_bytes * least && opening <= (column_bytes + 1024.0) * most, || {
            format!("{stage} opens {opening} bytes for {queries} columns of {column_bytes} bytes")
        })?;
        let argument = (32 + message_bytes) as f64 + opening;
        ensure((costs.expected_argument_bytes - argument).abs() <= 1e-9 * argument, || {
            format!("{stage} has an argument of {} bytes, not {argument}", costs.expected_argument_bytes)
        })?;
    }
    Ok(())
}

const PROVER_BYTES_MIN: [(usize, [u64; 2]); 4] = [
    (22, [603_979_776, 1_207_959_552]),
    (23, [1_207_959_552, 2_415_919_104]),
    (24, [2_415_919_104, 4_831_838_208]),
    (25, [4_831_838_208, 9_663_676_416]),
];
const PROVER_PEAK_BYTES: [(usize, [u64; 2]); 2] =
    [(22, [608_217_116, 1_212_216_092]), (24, [2_432_740_108, 4_848_678_188])];

pub fn address_space() -> Result<(), String> {
    let fields = [Gf2_128::SIZE, Gf2_256::SIZE];
    assert!(fields[0].bytes == 16 && fields[1].bytes == 32);
    for (num_variables, recorded) in PROVER_BYTES_MIN {
        for (field, bytes_min) in fields.into_iter().zip(recorded) {
            let parameters = Parameters::standard(num_variables, 100, field).map_err(error)?;
            let layout = Layout::new(&parameters, Variant::ZeroKnowledge).map_err(error)?;
            let needed = layout.prover_bytes_min(num_variables, field.bytes);
            let prover = format!("a prover of 2^{num_variables} entries of {} bytes", field.bytes);
            ensure(needed == bytes_min, || {
                format!("{prover} needs {needed} bytes at least, not {bytes_min}")
            })?;
            let beyond = num_variables >= if field.bytes == 16 { 25 } else { 24 };
            ensure((needed > u64::from(u32::MAX)) == beyond, || {
                format!("{prover} needs {needed} bytes, which is on the wrong side of 2^32")
            })?;
        }
    }
    for (num_variables, peaks) in PROVER_PEAK_BYTES {
        let recorded = PROVER_BYTES_MIN.iter().find(|row| row.0 == num_variables);
        let recorded = recorded.ok_or_else(|| format!("no minimum is recorded for {num_variables}"))?.1;
        for (bytes_min, peak) in recorded.into_iter().zip(peaks) {
            ensure(bytes_min <= peak && peak - bytes_min < bytes_min / 64, || {
                format!("the minimum {bytes_min} is not just below the measured peak {peak}")
            })?;
        }
    }
    later_stage_address_space()
}

const LATER_STAGE_NUM_VARIABLES: usize = 12;
const LATER_STAGE_SCHEDULE: [(usize, usize, usize); 2] = [(2, 1 << 12, 3), (10, 1 << 17, 3)];
const LATER_STAGE_BYTES_MIN: [(Variant, [u64; 2]); 2] = [
    (Variant::ZeroKnowledge, [2_147_516_416, 4_295_032_832]),
    (Variant::Baseline, [2_147_500_032, 4_295_000_064]),
];

pub fn later_stage_parameters() -> Parameters {
    let parameters = Parameters {
        num_variables: LATER_STAGE_NUM_VARIABLES,
        stages: LATER_STAGE_SCHEDULE
            .map(|(folding, domain_size, queries)| StageParameters::new(folding, domain_size, queries))
            .to_vec(),
        security_bits: 1,
        pow_bits: 0,
        base_case_pow_bits: 0,
        johnson_slack: 0.02,
    };
    assert!(parameters.stages.len() == 2);
    assert!(parameters.stages[0].domain_size < parameters.stages[1].domain_size);
    parameters
}

fn later_stage_address_space() -> Result<(), String> {
    let fields = [Gf2_128::SIZE, Gf2_256::SIZE];
    let parameters = later_stage_parameters();
    assert!(fields[0].bytes == 16 && fields[1].bytes == 32);
    for (variant, recorded) in LATER_STAGE_BYTES_MIN {
        let layout = Layout::new(&parameters, variant).map_err(error)?;
        assert!(layout.stages.len() == 2);
        for (field, bytes_min) in fields.into_iter().zip(recorded) {
            let needed = layout.prover_bytes_min(parameters.num_variables, field.bytes);
            let prover =
                format!("a {variant:?} prover of {} bytes whose second stage is the largest", field.bytes);
            ensure(needed == bytes_min, || {
                format!("{prover} needs {needed} bytes at least, not {bytes_min}")
            })?;
            ensure((needed > u64::from(u32::MAX)) == (field.bytes == 32), || {
                format!("{prover} needs {needed} bytes, which is on the wrong side of 2^32")
            })?;
        }
    }
    Ok(())
}

pub fn queries_are_tuned() -> Result<(), String> {
    for variant in VARIANTS {
        let mut parameters = schedule(24);
        let queries = uniform_queries(&parameters, variant).map_err(error)?;
        for (stage, &count) in parameters.stages.iter_mut().zip(&queries) {
            stage.queries = count;
        }
        let analysis = Analysis::new(&parameters, variant, FIELD).map_err(error)?;
        for (stage, code) in analysis.layout.stages.iter().zip(&analysis.soundness.codes) {
            let error_bits = |queries: usize| -(queries as f64) * (1.0 - code.delta).log2();
            ensure(error_bits(stage.queries) >= 81.0 && error_bits(stage.queries - 1) < 81.01, || {
                "uniform queries".into()
            })?;
        }
        let mut parameters = schedule(24);
        let best = optimize_queries(&mut parameters, variant, FIELD).map_err(error)?;
        let optimized: Vec<usize> = parameters.stages.iter().map(|stage| stage.queries).collect();
        ensure(optimized.iter().sum::<usize>() < queries.iter().sum::<usize>(), || {
            "optimized queries are not fewer".into()
        })?;
        let polished = polish_queries(&mut parameters.clone(), variant, FIELD, None).map_err(error)?;
        ensure(polished.costs.expected_argument_bytes <= best.costs.expected_argument_bytes, || {
            "polished".into()
        })?;
        let within = polish_queries(&mut parameters.clone(), variant, FIELD, Some(best.costs.iop_bytes))
            .map_err(error)?;
        ensure(within.costs.iop_bytes <= best.costs.iop_bytes, || "polished within a limit".into())?;
        ensure(
            best.soundness.total_bits >= 100.0
                && best.soundness.total_bits < 100.5
                && best.parameters == parameters,
            || "optimized".into(),
        )?;
        for stage in 0..optimized.len() {
            let mut fewer = parameters.clone();
            fewer.stages[stage].queries -= 1;
            ensure(Analysis::new(&fewer, variant, FIELD).is_err(), || {
                format!("one query fewer at stage {stage}")
            })?;
        }
        let mut again = schedule(24);
        optimize_queries(&mut again, variant, FIELD).map_err(error)?;
        ensure(again == parameters, || "optimization is not deterministic".into())?;
    }
    let mut small = schedule(24);
    small.stages[3].domain_size = 400;
    ensure(uniform_queries(&small, Variant::ZeroKnowledge).is_err(), || "a small domain has queries".into())?;
    small.stages.clear();
    ensure(uniform_queries(&small, Variant::ZeroKnowledge).is_err(), || "no stages have queries".into())
}

pub fn standard_parameters() -> Result<(), String> {
    for num_variables in (1..=22).chain([STANDARD_MAX_NUM_VARIABLES]) {
        let mut parameters = Parameters::standard(num_variables, 100, FIELD).map_err(error)?;
        let analysis = Analysis::new(&parameters, Variant::ZeroKnowledge, FIELD).map_err(error)?;
        ensure(analysis.soundness.total_bits >= 100.0, || {
            format!("standard {num_variables} misses 100 bits")
        })?;
        let folded: usize = parameters.stages.iter().map(|stage| stage.folding).sum();
        ensure(folded <= num_variables, || format!("standard {num_variables} folds {folded}"))?;
        let baseline = optimize_queries(&mut parameters, Variant::Baseline, FIELD).is_ok();
        ensure(baseline == (num_variables > 1), || format!("baseline queries for {num_variables}"))?;
        let std_base = Parameters::standard_for(num_variables, 100, Variant::Baseline, FIELD);
        ensure(std_base.is_ok() == (num_variables > 1), || format!("standard baseline for {num_variables}"))?;
        if let Ok(base_params) = std_base {
            let base_analysis = Analysis::new(&base_params, Variant::Baseline, FIELD).map_err(error)?;
            ensure(
                base_analysis.soundness.total_bits >= 100.0 && base_params.base_case_pow_bits == 0,
                || format!("standard baseline {num_variables} misses 100 bits"),
            )?;
        }
    }
    for invalid in [0, STANDARD_MAX_NUM_VARIABLES + 1, 41, usize::MAX] {
        ensure(Parameters::standard(invalid, 100, FIELD).is_err(), || format!("standard {invalid} exists"))?;
    }
    ensure(
        Parameters::standard(10, 0, FIELD).is_err() && Parameters::standard(10, u32::MAX, FIELD).is_err(),
        || "standard targets".into(),
    )?;
    let field = Gf2_128::SIZE;
    for num_variables in [1, 2, 7, 13, 19] {
        let parameters = Parameters::standard(num_variables, 100, field).map_err(error)?;
        let analysis = Analysis::new(&parameters, Variant::ZeroKnowledge, field).map_err(error)?;
        ensure(analysis.soundness.total_bits >= 100.0 && parameters.pow_bits == 0, || {
            format!("small standard {num_variables}")
        })?;
        ensure(analysis.soundness.rounds.iter().all(|round| round.pow_bits <= 24), || {
            "standard grinding limit".into()
        })?;
        ensure(parameters.stages.iter().all(|stage| stage.sumcheck_pow_bits > 0), || {
            "standard sumcheck grinding".into()
        })?;
        let std_base = Parameters::standard_for(num_variables, 100, Variant::Baseline, field);
        ensure(std_base.is_ok() == (num_variables > 1), || {
            format!("small standard baseline {num_variables}")
        })?;
        if let Ok(base_params) = std_base {
            let base_analysis = Analysis::new(&base_params, Variant::Baseline, field).map_err(error)?;
            ensure(
                base_analysis.soundness.total_bits >= 100.0
                    && base_params.pow_bits == 0
                    && base_params.base_case_pow_bits == 0,
                || format!("small standard baseline {num_variables} target"),
            )?;
        }
    }
    let parameters = Parameters::standard(12, 100, FIELD).map_err(error)?;
    ensure(Analysis::new(&parameters, Variant::ZeroKnowledge, field).is_err(), || {
        "the larger field's parameters suffice".into()
    })?;
    let small = Parameters::standard(12, 60, field).map_err(error)?;
    let analysis = Analysis::new(&small, Variant::ZeroKnowledge, field).map_err(error)?;
    let large = Analysis::new(&small, Variant::ZeroKnowledge, FIELD).map_err(error)?;
    ensure(
        analysis.soundness.total_bits >= 60.0 && 2 * analysis.costs.oracle_bytes == large.costs.oracle_bytes,
        || "field size in costs".into(),
    )
}

const STANDARD_RECORDED_MAX: usize = 31;
const STANDARD_MARGIN_BITS: f64 = 1e-6;

const STANDARD_RECORDED: [(&str, [u32; STANDARD_RECORDED_MAX]); 4] = [
    (
        "gf2_128/ZeroKnowledge",
        [
            0x4cf3db83, 0xa74849cc, 0x1edbdcc0, 0x57063949, 0xa9e63418, 0x287d3671, 0xaef2274b, 0x3ba8ba84,
            0x87e514da, 0x7d0a46f7, 0x08a0bed8, 0x9ee08bf3, 0xcf7655e2, 0x8a01c8b8, 0xfb556e0c, 0xc4b0519b,
            0x26623cfb, 0x09b1c219, 0x4b738405, 0x3173e078, 0x2a4e850e, 0x052f2939, 0x8a902239, 0x2d013467,
            0xaae7963e, 0xdf6a9f6a, 0x55b62110, 0x1478fa04, 0xba7ad2ed, 0xa59722b7, 0x4bd462ad,
        ],
    ),
    (
        "gf2_256/ZeroKnowledge",
        [
            0xc1cfeaa2, 0x8e2ae356, 0x8de80986, 0x4313969a, 0x5e924ed6, 0x5534538f, 0x18471ac8, 0x5ccf7a2d,
            0x6eaedd92, 0xec709127, 0xce106b56, 0x97116526, 0xcf1c8737, 0xd8bc3471, 0x76abb65f, 0x9fe60ae3,
            0xb82fb280, 0x791dba64, 0x5c280c9a, 0x27c2a130, 0x253ddcf2, 0x530b1d17, 0x809de381, 0xf30996b8,
            0x2fc17e02, 0xa15996db, 0xdb23139c, 0x9507ca28, 0xf0472dcd, 0x0455d3fd, 0xb45f0f16,
        ],
    ),
    (
        "gf2_128/Baseline",
        [
            0, 0x288be676, 0xabb34f83, 0x4c220970, 0x1dc2ce92, 0x2110b2ad, 0x4d529627, 0xb7d32eda,
            0x5c06ffb2, 0x8dcdb7d5, 0x73d55f2c, 0x91495ec8, 0x53eccaf8, 0x451e62c2, 0x74bc91d2, 0x15a5ce3c,
            0x5dc6a7b3, 0xb684193a, 0x4995749c, 0x213fc258, 0x2d225405, 0x3b2e6213, 0xe5fba2c3, 0x251481e2,
            0x8aab121b, 0xbb854902, 0x0c9c4efb, 0xa05d4d50, 0xd8b41dc6, 0x5d3cc0cb, 0x6f7f5665,
        ],
    ),
    (
        "gf2_256/Baseline",
        [
            0, 0x83daba9f, 0xa66469d8, 0xa6307688, 0x639e0ca7, 0x523a6a13, 0x80f9b10a, 0x4e7cac16,
            0x3aade703, 0x2d46637c, 0xc79c9583, 0x78595551, 0x5b73cfcb, 0x19890e5f, 0x5fa476c6, 0x700a7b92,
            0x1ce3754d, 0xf988936f, 0xce7412d7, 0x63c318ff, 0x328424f5, 0xc7e49dad, 0xc8846d3d, 0x71f0b75e,
            0x63873972, 0x20a616fa, 0xe0d23e09, 0xe3dc367b, 0x629c6e02, 0x2d2ad18a, 0x0e874f51,
        ],
    ),
];

fn standard_fingerprints<F: RsField>(variant: Variant) -> Result<(String, Vec<u32>), String> {
    let tag = format!("{}/{variant:?}", F::NAME);
    let mut fingerprints = Vec::with_capacity(STANDARD_RECORDED_MAX);
    for num_variables in 1..=STANDARD_RECORDED_MAX {
        let Ok(parameters) = Parameters::standard_for(num_variables, 100, variant, F::SIZE) else {
            ensure(num_variables == 1 && variant == Variant::Baseline, || {
                format!("{tag}: there are no standard parameters for {num_variables} variables")
            })?;
            fingerprints.push(0);
            continue;
        };
        let protocol = Protocol::<F, Blake3>::with_variant(parameters.clone(), variant)
            .map_err(|e| format!("{tag}: the standard parameters for {num_variables} variables: {e}"))?;
        let bits = Soundness::new(protocol.layout(), &parameters, F::BITS).map_err(error)?.total_bits;
        ensure(bits >= 100.0 + STANDARD_MARGIN_BITS, || {
            format!("{tag}: the standard parameters for {num_variables} variables reach {bits} bits only")
        })?;
        let digest = zo0k::blake3::hash(&parameters.to_bytes());
        fingerprints.push(u32::from_le_bytes(digest[..4].try_into().expect("a digest has 32 bytes")));
    }
    assert_eq!(fingerprints.len(), STANDARD_RECORDED_MAX);
    assert!(fingerprints[1..].iter().all(|&fingerprint| fingerprint != 0));
    Ok((tag, fingerprints))
}

pub fn standard_parameters_recorded() -> Result<(), String> {
    const { assert!(STANDARD_RECORDED_MAX <= STANDARD_MAX_NUM_VARIABLES) };
    let mut made = Vec::with_capacity(STANDARD_RECORDED.len());
    for variant in VARIANTS {
        made.push(standard_fingerprints::<Gf2_128>(variant)?);
        made.push(standard_fingerprints::<Gf2_256>(variant)?);
    }
    let mut differing = Vec::new();
    for ((tag, fingerprints), (recorded_tag, recorded)) in made.iter().zip(STANDARD_RECORDED) {
        ensure(tag == recorded_tag, || format!("{tag} stands where {recorded_tag} is recorded"))?;
        let pairs = fingerprints.iter().zip(recorded).enumerate();
        differing.extend(
            pairs
                .filter(|(_, (made, recorded))| **made != *recorded)
                .map(|(index, _)| format!("{tag}/{}", index + 1)),
        );
    }
    ensure(made.len() == STANDARD_RECORDED.len() && differing.is_empty(), || {
        format!("the standard parameters of {differing:?} are not the recorded ones; all are now {made:#x?}")
    })
}

pub fn slack_grid() -> Vec<f64> {
    let mantissas = [10, 12, 15, 20, 25, 30, 40, 50, 60, 80];
    let scales = [1e6, 1e5, 1e4, 1e3, 1e2];
    let values = scales.iter().flat_map(|scale| mantissas.map(|mantissa| mantissa as f64 / scale));
    let grid: Vec<f64> =
        values.filter(|slack| zo0k::parameters::JOHNSON_SLACK_RANGE.contains(slack)).collect();
    assert!(grid.is_sorted_by(|a, b| a < b));
    grid
}

fn algebraic_bits(parameters: &Parameters, variant: Variant, field: FieldSize) -> Result<f64, String> {
    let mut trial = parameters.clone();
    for (stage, queries) in trial.stages.iter_mut().zip(uniform_queries(parameters, variant).map_err(error)?)
    {
        stage.queries = queries;
    }
    let layout = Layout::new(&trial, variant).map_err(error)?;
    Ok(Soundness::new(&layout, &trial, field.bits).map_err(error)?.algebraic_bits)
}

fn slots(parameters: &mut Parameters) -> Vec<&mut u32> {
    let mut slots = vec![&mut parameters.base_case_pow_bits];
    for stage in &mut parameters.stages {
        slots.extend([&mut stage.sumcheck_pow_bits, &mut stage.ood_pow_bits]);
    }
    slots
}

pub fn grinding_is_assigned() -> Result<(), String> {
    for variant in VARIANTS {
        let mut parameters = schedule(24);
        parameters.stages[0].sumcheck_pow_bits = 9;
        parameters.stages[1].ood_pow_bits = 2;
        parameters.base_case_pow_bits = 3;
        assign_pow_bits_and_slack(&mut parameters, variant, FIELD, 24).map_err(error)?;
        ensure(parameters == schedule(24), || "the larger field gets grinding".into())?;
        assign_pow_bits(&mut parameters, variant, FIELD, 0).map_err(error)?;
        ensure(parameters == schedule(24), || "the larger field gets grinding without a budget".into())?;
    }
    let grid = slack_grid();
    ensure(
        (grid[0], grid[grid.len() - 1]) == (0.0002, 0.1) && grid.contains(&0.025) && grid.contains(&0.0012),
        || "slack grid".into(),
    )?;
    let field = Gf2_128::SIZE;
    for variant in VARIANTS {
        small_field_grinding(variant, field, &grid)?;
    }
    let mut parameters = schedule(24);
    ensure(assign_pow_bits_and_slack(&mut parameters, Variant::ZeroKnowledge, field, 3).is_err(), || {
        "three bits suffice".into()
    })?;
    ensure(parameters == schedule(24), || "a failed assignment changes the parameters".into())
}

fn small_field_grinding(variant: Variant, field: FieldSize, grid: &[f64]) -> Result<(), String> {
    let limit = 24;
    let mut parameters = schedule(24);
    ensure(assign_pow_bits(&mut parameters.clone(), variant, field, limit).is_err(), || {
        "the smallest slack suffices".into()
    })?;
    assign_pow_bits_and_slack(&mut parameters, variant, field, limit).map_err(error)?;
    let position = grid
        .iter()
        .position(|&slack| slack == parameters.johnson_slack)
        .ok_or("the slack is not on the grid")?;
    let mut smaller = schedule(24);
    smaller.johnson_slack = grid[position - 1];
    ensure(assign_pow_bits(&mut smaller, variant, field, limit).is_err(), || {
        "a smaller slack suffices".into()
    })?;
    ensure(algebraic_bits(&parameters, variant, field)? >= 101.0, || {
        "the algebraic error misses its budget".into()
    })?;
    let count = slots(&mut parameters).len();
    let mut ground = 0;
    for index in 0..count {
        let mut fewer = parameters.clone();
        let bits = slots(&mut fewer).swap_remove(index);
        ensure(*bits <= limit, || "a slot exceeds the limit".into())?;
        if *bits > 0 {
            *bits -= 1;
            ground += 1;
            ensure(algebraic_bits(&fewer, variant, field)? < 101.0, || {
                format!("slot {index} is not minimal")
            })?;
        }
    }
    ensure(
        parameters.stages.iter().all(|stage| stage.sumcheck_pow_bits > 0)
            && parameters.stages[3].ood_pow_bits == 0,
        || "sumcheck grinding".into(),
    )?;
    ensure(
        (parameters.base_case_pow_bits > 0) == (variant == Variant::ZeroKnowledge) && ground >= 5,
        || "base case grinding".into(),
    )?;
    let analysis = optimize_queries(&mut parameters, variant, field).map_err(error)?;
    let nonces = analysis.soundness.rounds.iter().filter(|round| round.pow_bits > 0).count();
    ensure(
        analysis.soundness.total_bits >= 100.0 && analysis.costs.pow_nonce_bytes == 8 * nonces as u64,
        || "nonce bytes".into(),
    )?;
    ensure(nonces > analysis.layout.stages.len() + 10, || "too few proofs of work".into())
}
