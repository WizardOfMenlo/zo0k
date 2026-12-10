use crate::report::ensure;
use std::fs;
use zo0k::arch::Isa;

const ARCH_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/src/arch");
const ARCH_DIRS_MAX: usize = 64;
const ARCH_FILES_MIN: usize = 16;
const ATTRIBUTE: &str = "target_feature(";
const ENABLE: &str = "target_feature(enable = \"";
const DETECTED: &str = "_feature_detected!(\"";
const COMPILED: &str = "cfg!(target_feature = \"";
const KERNELS: &str = "define_gf2_isa_kernels!(";
const BLAKE3_DISPATCH: &str = "blake3/x86_64.rs";
const BLAKE3_WIDE: &str = "blake3/wide.rs";
const WIDTHS: &str = "const fn widths(isa: Isa) -> &'static [Width] {";
const WIDTH_DISPATCH: &str = "macro_rules! dispatch_width {";
const WIDTH: &str = "Width::";
const WIDE_HASH_FEATURE: &str = "avx512f";
const WIDE_HASH_LANES: usize = 16;
const NARROW_HASH_LANES: usize = 8;
const _: () = assert!(NARROW_HASH_LANES < WIDE_HASH_LANES && WIDE_HASH_LANES <= Isa::HASH_LANES_MAX);
const TIER_FEATURES: [(Isa, &[&str]); 9] = [
    (Isa::Portable, &[]),
    (Isa::Neon, &["neon"]),
    (Isa::NeonAes, &["neon", "aes"]),
    (Isa::NeonAesSha3, &["neon", "aes", "sha3"]),
    (Isa::SsePclmul, &["pclmulqdq", "sse4.1", "ssse3"]),
    (Isa::Avx2Pclmul, &["pclmulqdq", "sse4.1", "ssse3", "avx2"]),
    (Isa::Avx2Vpclmul, &["pclmulqdq", "sse4.1", "ssse3", "avx2", "vpclmulqdq"]),
    (
        Isa::Avx512Vpclmul,
        &[
            "pclmulqdq",
            "sse4.1",
            "ssse3",
            "avx2",
            "vpclmulqdq",
            "avx512f",
            "avx512vl",
            "avx512bw",
            "avx512dq",
        ],
    ),
    (Isa::WasmSimd128, &["simd128"]),
];

type Source = (String, String);
type Arm<'a> = (Vec<&'a str>, &'a str);

fn detected(feature: &str) -> Option<bool> {
    #[cfg(target_arch = "x86_64")]
    {
        match feature {
            "pclmulqdq" => Some(std::arch::is_x86_feature_detected!("pclmulqdq")),
            "sse4.1" => Some(std::arch::is_x86_feature_detected!("sse4.1")),
            "ssse3" => Some(std::arch::is_x86_feature_detected!("ssse3")),
            "avx2" => Some(std::arch::is_x86_feature_detected!("avx2")),
            "vpclmulqdq" => Some(std::arch::is_x86_feature_detected!("vpclmulqdq")),
            "avx512f" => Some(std::arch::is_x86_feature_detected!("avx512f")),
            "avx512vl" => Some(std::arch::is_x86_feature_detected!("avx512vl")),
            "avx512bw" => Some(std::arch::is_x86_feature_detected!("avx512bw")),
            "avx512dq" => Some(std::arch::is_x86_feature_detected!("avx512dq")),
            _ => None,
        }
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        match feature {
            "neon" => Some(std::arch::is_aarch64_feature_detected!("neon")),
            "aes" => Some(std::arch::is_aarch64_feature_detected!("aes")),
            "sha3" => Some(std::arch::is_aarch64_feature_detected!("sha3")),
            _ => None,
        }
    }
    #[cfg(target_arch = "wasm32")]
    {
        match feature {
            "simd128" => Some(cfg!(target_feature = "simd128")),
            _ => None,
        }
    }
    #[cfg(not(any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_endian = "little"),
        target_arch = "wasm32"
    )))]
    {
        let _ = feature;
        None
    }
}

fn conjunction(isa: Isa, features: &[&str]) -> Result<String, String> {
    let test = match architecture(isa) {
        "x86_64" => "std::arch::is_x86_feature_detected!(",
        "aarch64" => "std::arch::is_aarch64_feature_detected!(",
        "wasm32" => "cfg!(target_feature=",
        _ if features.is_empty() => return Ok("true".to_string()),
        other => return Err(format!("{}: the sim knows no feature test for {other}", isa.name())),
    };
    let tests: Vec<String> = features.iter().map(|feature| format!("{test}\"{feature}\")")).collect();
    ensure(!tests.is_empty(), || format!("{} needs no feature of its architecture", isa.name()))?;
    Ok(tests.join("&&"))
}

fn architecture(isa: Isa) -> &'static str {
    let name = isa.name();
    let prefix = name.split('-').next().unwrap_or(name);
    assert!(!prefix.is_empty() && name.starts_with(prefix));
    prefix
}

fn is_word(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

fn between<'a>(source: &'a str, start: &str, end: &str) -> Option<&'a str> {
    assert!(!start.is_empty() && !end.is_empty());
    let (_, tail) = source.split_once(start)?;
    let (body, _) = tail.split_once(end)?;
    Some(body)
}

fn module_body<'a>(text: &'a str, module: &str) -> Option<&'a str> {
    assert!(!module.is_empty() && module.chars().all(is_word));
    let header = format!("mod {module} {{");
    let (at, _) = text.match_indices(&header).find(|&(at, _)| !text[..at].ends_with(is_word))?;
    let (body, _) = text[at + header.len()..].split_once("\n}\n")?;
    Some(body)
}

fn quoted<'a>(source: &'a str, marker: &str) -> Vec<&'a str> {
    assert!(marker.ends_with('"'));
    let mut found = Vec::new();
    for (at, _) in source.match_indices(marker) {
        let tail = &source[at + marker.len()..];
        if let Some(end) = tail.find('"') {
            found.push(&tail[..end]);
        }
    }
    assert!(found.len() <= source.matches(marker).count());
    found
}

fn enabled<'a>(name: &str, source: &'a str) -> Result<Vec<&'a str>, String> {
    let lists = quoted(source, ENABLE);
    ensure(lists.len() == source.matches(ATTRIBUTE).count(), || {
        format!("{name}: the scan cannot read a target_feature attribute")
    })?;
    let mut features: Vec<&str> = lists.iter().flat_map(|list| list.split(',')).map(str::trim).collect();
    features.sort_unstable();
    features.dedup();
    ensure(features.iter().all(|feature| !feature.is_empty()), || {
        format!("{name}: a target_feature attribute enables nothing")
    })?;
    Ok(features)
}

fn pattern_variants<'a>(head: &'a str, owner: &str) -> Vec<&'a str> {
    assert!(!owner.is_empty());
    let mut variants = Vec::new();
    let mut rest = head.trim_end();
    for _ in 0..Isa::ALL.len() {
        let (before, variant) = rest.split_at(rest.trim_end_matches(is_word).len());
        let path = before.strip_suffix("::").and_then(|path| path.strip_suffix(owner));
        let Some(path) = path.filter(|_| !variant.is_empty()) else { break };
        variants.push(variant);
        let Some(more) = path.trim_end().strip_suffix('|') else { break };
        rest = more.trim_end();
    }
    assert!(variants.len() <= Isa::ALL.len());
    variants
}

fn arms<'a>(region: &'a str, owner: &str) -> Vec<Arm<'a>> {
    let cuts: Vec<usize> = region.match_indices("=>").map(|(at, _)| at).collect();
    let mut found = Vec::with_capacity(cuts.len());
    for (index, &cut) in cuts.iter().enumerate() {
        let end = cuts.get(index + 1).copied().unwrap_or(region.len());
        let variants = pattern_variants(&region[..cut], owner);
        if !variants.is_empty() {
            found.push((variants, &region[cut + 2..end]));
        }
    }
    assert!(found.len() <= cuts.len());
    found
}

fn kernel_lanes(region: &str) -> Vec<&str> {
    let lanes: Vec<&str> = region
        .match_indices(KERNELS)
        .map(|(at, _)| region[at + KERNELS.len()..].trim_start())
        .map(|tail| &tail[..tail.len() - tail.trim_start_matches(is_word).len()])
        .collect();
    assert!(lanes.len() == region.matches(KERNELS).count());
    assert!(lanes.iter().all(|lane| lane.chars().all(is_word)));
    lanes
}

fn width_modules(isa: Isa, text: &str) -> Result<Vec<String>, String> {
    let name = isa.name();
    let table = between(text, WIDTHS, "\n}\n").ok_or("the scan lost the widths of the BLAKE3 kernels")?;
    let dispatch = between(text, WIDTH_DISPATCH, "\n}\n").ok_or("the scan lost dispatch_width!")?;
    let variant = format!("{isa:?}");
    let lists: Vec<&str> = arms(table, "Isa")
        .into_iter()
        .filter(|(variants, _)| variants.contains(&variant.as_str()))
        .map(|(_, body)| body)
        .collect();
    ensure(lists.len() == 1, || format!("{name}: {} arms give it BLAKE3 kernels", lists.len()))?;
    let widths = arms(dispatch, "Width");
    let mut modules = Vec::new();
    for (at, _) in lists[0].match_indices(WIDTH) {
        let tail = &lists[0][at + WIDTH.len()..];
        let width = &tail[..tail.len() - tail.trim_start_matches(is_word).len()];
        let bodies: Vec<&str> =
            widths.iter().filter(|(variants, _)| variants.contains(&width)).map(|(_, body)| *body).collect();
        ensure(bodies.len() == 1, || {
            format!("{name}: dispatch_width! has {} arms for {width}", bodies.len())
        })?;
        let (head, _) = bodies[0].split_once("::$fn_name").ok_or_else(|| {
            format!("{name}: the arm of dispatch_width! for {width} calls no kernel module")
        })?;
        modules.push(head[head.trim_end_matches(is_word).len()..].to_string());
    }
    assert!(modules.len() == lists[0].matches(WIDTH).count());
    ensure(modules.iter().all(|module| !module.is_empty()), || {
        format!("{name}: an arm of dispatch_width! names no kernel module")
    })?;
    Ok(modules)
}

fn scans_read_examples() -> Result<(), String> {
    let example = "match self { Self::A => true, #[cfg(x)] Self::B | Self::C => { is_a_feature_detected!(\"q\") \
                   && other!(\"p\") } (Self::D, _) => false, _ => false }";
    let shape: Vec<(Vec<&str>, Vec<&str>)> = arms(example, "Self")
        .into_iter()
        .map(|(variants, body)| (variants, quoted(body, DETECTED)))
        .collect();
    ensure(shape == [(vec!["A"], vec![]), (vec!["C", "B"], vec!["q"])], || {
        format!("the scan misreads match arms: {shape:?}")
    })?;
    let attributes =
        "#[target_feature(enable = \"b,a\")] fn f() {} #[target_feature(enable = \"b\")] fn g() {}";
    ensure(enabled("example", attributes)? == ["a", "b"], || "the scan misreads enabled features".into())?;
    ensure(enabled("example", "#[target_feature(\n    enable = \"a\"\n)]").is_err(), || {
        "the scan accepts an attribute that it cannot read".into()
    })?;
    let wanted = "std::arch::is_x86_feature_detected!(\"a\")&&std::arch::is_x86_feature_detected!(\"b\")";
    ensure(conjunction(Isa::SsePclmul, &["a", "b"]).as_deref() == Ok(wanted), || {
        "the scan writes a wrong conjunction".into()
    })?;
    ensure(conjunction(Isa::Portable, &[]).as_deref() == Ok("true"), || {
        "the scan expects a test on the portable tier".into()
    })?;
    let compiled = "cfg!(target_feature = \"a\") && cfg!(target_feature = \"b\")";
    let wanted: String = compiled.chars().filter(|c| !c.is_whitespace()).collect();
    ensure(
        conjunction(Isa::WasmSimd128, &["a", "b"]) == Ok(wanted) && quoted(compiled, COMPILED) == ["a", "b"],
        || "the scan misreads a compile-time feature test".into(),
    )?;
    let kernels = "define_gf2_isa_kernels!(A, #[x]);\ndefine_gf2_isa_kernels!(\n    B,\n    #[y]\n);";
    ensure(kernel_lanes(kernels) == ["A", "B"], || "the scan misreads the lane of a kernel module".into())?;
    let table =
        " match isa { Isa::SsePclmul | Isa::Avx2Pclmul => &[Width::B, Width::A], Isa::Portable => &[] }";
    let dispatch = " ($w:expr, $fn_name:ident) => { match $w { Width::A => unsafe { a::$fn_name() }, \
                    Width::B => unsafe { b::$fn_name() } } };";
    let widths = format!("{WIDTHS}{table}\n}}\n{WIDTH_DISPATCH}{dispatch}\n}}\n");
    ensure(
        width_modules(Isa::Avx2Pclmul, &widths).as_deref() == Ok(&["b".to_string(), "a".to_string()][..])
            && width_modules(Isa::Portable, &widths).as_deref() == Ok(&[][..])
            && width_modules(Isa::Neon, &widths).is_err(),
        || "the scan misreads the widths of a tier".into(),
    )?;
    let modules = "submod b {\n    x\n}\npub(crate) mod b {\n    y\n}\n";
    ensure(module_body(modules, "b") == Some("\n    y") && module_body(modules, "a").is_none(), || {
        "the scan misreads a module".into()
    })
}

fn arch_sources() -> Result<Vec<Source>, String> {
    let mut sources = Vec::new();
    let mut pending = vec![String::new()];
    for _ in 0..ARCH_DIRS_MAX {
        let Some(relative) = pending.pop() else { break };
        let directory = format!("{ARCH_DIR}/{relative}");
        let entries = fs::read_dir(&directory).map_err(|e| format!("{directory}: {e}"))?;
        for entry in entries {
            let entry = entry.map_err(|e| format!("{directory}: {e}"))?;
            let name = format!("{relative}{}", entry.file_name().to_string_lossy());
            if entry.path().is_dir() {
                pending.push(format!("{name}/"));
            } else if name.ends_with(".rs") {
                let text = fs::read_to_string(entry.path()).map_err(|e| format!("{name}: {e}"))?;
                sources.push((name, text));
            }
        }
    }
    ensure(pending.is_empty(), || format!("more than {ARCH_DIRS_MAX} directories under {ARCH_DIR}"))?;
    ensure(sources.len() >= ARCH_FILES_MIN, || format!("the arch modules moved: {} found", sources.len()))?;
    sources.sort();
    Ok(sources)
}

fn source<'a>(sources: &'a [Source], name: &str) -> Result<&'a str, String> {
    let found = sources.iter().find(|(path, _)| path == name);
    found.map(|(_, text)| text.as_str()).ok_or_else(|| format!("the arch module {name} moved"))
}

fn table_is_nested() -> Result<(), String> {
    let tiers: Vec<Isa> = TIER_FEATURES.iter().map(|(isa, _)| *isa).collect();
    ensure(tiers == Isa::ALL, || format!("the feature table lists {tiers:?}, the tiers are {:?}", Isa::ALL))?;
    for pair in TIER_FEATURES.windows(2) {
        let ((weak, weak_features), (strong, strong_features)) = (pair[0], pair[1]);
        let nested = weak_features.iter().all(|feature| strong_features.contains(feature));
        ensure(nested || architecture(weak) != architecture(strong), || {
            format!("{} does not need every feature of {}", strong.name(), weak.name())
        })?;
    }
    ensure(TIER_FEATURES[0].1.is_empty(), || "the portable tier needs a feature".into())
}

fn detection_matches(isa: Isa, features: &[&str], sources: &[Source]) -> Result<(), String> {
    let name = isa.name();
    let native = architecture(isa) == std::env::consts::ARCH;
    let unknown: Vec<&str> = features.iter().copied().filter(|feature| detected(feature).is_none()).collect();
    ensure(unknown.is_empty() || !native, || format!("{name}: the sim cannot detect {unknown:?}"))?;
    let expected = features.iter().all(|feature| detected(feature) == Some(true));
    ensure(isa.is_supported() == expected, || {
        let found: Vec<&str> = features.iter().copied().filter(|f| detected(f) == Some(true)).collect();
        format!(
            "{name}: is_supported is {}, of its features {features:?} the machine has {found:?}",
            !expected
        )
    })?;
    let region = between(source(sources, "mod.rs")?, "fn is_supported(self) -> bool {", "\n    }\n")
        .ok_or("the scan lost Isa::is_supported")?;
    let variant = format!("{isa:?}");
    let bodies: Vec<&str> = arms(region, "Self")
        .into_iter()
        .filter(|(variants, _)| variants.contains(&variant.as_str()))
        .map(|(_, body)| body)
        .collect();
    ensure(bodies.len() == 1, || format!("{name}: is_supported has {} arms for it", bodies.len()))?;
    let wanted = conjunction(isa, features)?;
    let written: String = bodies[0].chars().filter(|c| !c.is_whitespace()).collect();
    let rest = written.strip_prefix('{').unwrap_or(&written).strip_prefix(wanted.as_str());
    ensure(rest.is_some_and(|rest| rest.starts_with([',', '}'])), || {
        let tested = [quoted(bodies[0], DETECTED), quoted(bodies[0], COMPILED)].concat();
        format!("{name}: is_supported tests {tested:?}, it is not the conjunction of {features:?}")
    })
}

fn gf2_module(isa: Isa, sources: &[Source]) -> Result<String, String> {
    let name = isa.name();
    let region = between(source(sources, "gf2/mod.rs")?, "macro_rules! dispatch_gf2 {", "\n}\n")
        .ok_or("the scan lost dispatch_gf2!")?;
    let variant = format!("{isa:?}");
    let mut modules = Vec::new();
    for (variants, body) in arms(region, "Isa") {
        if !variants.contains(&variant.as_str()) || body.trim_start().starts_with("unreachable!()") {
            continue;
        }
        let (head, _) = body
            .split_once("::$fn_name")
            .ok_or_else(|| format!("{name}: an arm of dispatch_gf2! calls no kernel module"))?;
        let start = head.trim_end_matches(|c: char| is_word(c) || c == ':').len();
        modules.push(head[start..].to_string());
    }
    ensure(modules.len() == 1 && !modules[0].is_empty(), || {
        format!("{name}: dispatch_gf2! runs it on {} kernel modules", modules.len())
    })?;
    Ok(modules.remove(0))
}

fn lane_has_carryless_mul(lane: &str, sources: &[Source]) -> Result<bool, String> {
    let header = format!("impl Lane128 for {lane} {{");
    let mut flags = Vec::new();
    for (_, text) in sources {
        if let Some((_, tail)) = text.split_once(&header) {
            flags.push(between(tail, "const HAS_CLMUL: bool = ", ";"));
        }
    }
    ensure(flags.len() == 1, || format!("{} implementations of Lane128 for {lane:?}", flags.len()))?;
    match flags[0] {
        Some("true") => Ok(true),
        Some("false") => Ok(false),
        other => Err(format!("{lane}: HAS_CLMUL reads {other:?}")),
    }
}

fn dispatch_matches(isa: Isa, features: &[&str], sources: &[Source]) -> Result<(), String> {
    let name = isa.name();
    let module = gf2_module(isa, sources)?;
    let (file, inner) = match module.split_once("::") {
        Some((file, inner)) => (file, Some(inner)),
        None => (module.as_str(), None),
    };
    let file_name = format!("gf2/{file}.rs");
    let text = source(sources, &file_name)?;
    let region = match inner {
        Some(inner) => {
            module_body(text, inner).ok_or_else(|| format!("{name}: {file_name} has no module {inner}"))?
        }
        None => text,
    };
    let extra: Vec<&str> =
        enabled(&file_name, region)?.into_iter().filter(|feature| !features.contains(feature)).collect();
    ensure(extra.is_empty(), || {
        format!(
            "{name} runs the gf2 kernels of {module}, which enable {extra:?}: the tier detects {features:?}"
        )
    })?;
    let lanes = kernel_lanes(region);
    ensure(lanes.len() == 1, || format!("{name}: {module} expands {} sets of gf2 kernels", lanes.len()))?;
    let carryless = lane_has_carryless_mul(lanes[0], sources)?;
    ensure(isa.has_carryless_mul() == carryless, || {
        format!(
            "{name}: has_carryless_mul is {}, its lane {} has HAS_CLMUL {carryless}",
            !carryless, lanes[0]
        )
    })
}

fn blake3_dispatch_matches(isa: Isa, features: &[&str], sources: &[Source]) -> Result<(), String> {
    let name = isa.name();
    for file_name in [BLAKE3_DISPATCH, BLAKE3_WIDE] {
        let enabled_here = enabled(file_name, source(sources, file_name)?)?;
        ensure(enabled_here.is_empty(), || {
            format!("{file_name} enables {enabled_here:?}: only a width module enables features")
        })?;
    }
    let directory = BLAKE3_DISPATCH.strip_suffix(".rs").ok_or("the BLAKE3 dispatch is not a Rust file")?;
    let modules = width_modules(isa, source(sources, BLAKE3_DISPATCH)?)?;
    assert!(modules.len() <= Isa::ALL.len());
    for module in &modules {
        let file_name = format!("{directory}/{module}.rs");
        let enabled_here = enabled(&file_name, source(sources, &file_name)?)?;
        ensure(!enabled_here.is_empty(), || format!("{file_name} enables no target feature"))?;
        let extra: Vec<&str> =
            enabled_here.into_iter().filter(|feature| !features.contains(feature)).collect();
        ensure(extra.is_empty(), || {
            format!(
                "{name} runs the BLAKE3 kernels of x86_64::{module}, which enable {extra:?}: \
                 the tier detects {features:?}"
            )
        })?;
    }
    Ok(())
}

fn hash_lanes_match(isa: Isa, features: &[&str]) -> Result<(), String> {
    let wanted = if features.contains(&WIDE_HASH_FEATURE) { WIDE_HASH_LANES } else { NARROW_HASH_LANES };
    assert!(wanted.is_power_of_two() && wanted <= Isa::HASH_LANES_MAX);
    let lanes = isa.hash_lanes();
    assert!(lanes.is_power_of_two() && lanes <= Isa::HASH_LANES_MAX);
    ensure(lanes == wanted, || {
        format!(
            "{} hashes {lanes} leaves at once, a tier that detects {features:?} hashes {wanted}",
            isa.name()
        )
    })
}

fn kernels_stay_inside_architectures(sources: &[Source]) -> Result<(), String> {
    for (name, text) in sources {
        let allowed: Vec<&str> = TIER_FEATURES
            .iter()
            .filter(|(isa, _)| name.split(['/', '.']).any(|part| part == architecture(*isa)))
            .flat_map(|(_, features)| features.iter().copied())
            .collect();
        let extra: Vec<&str> =
            enabled(name, text)?.into_iter().filter(|feature| !allowed.contains(feature)).collect();
        ensure(extra.is_empty(), || {
            format!("{name} enables {extra:?}, which no tier of its architecture detects")
        })?;
    }
    Ok(())
}

pub fn tier_features_are_detected() -> Result<(), String> {
    scans_read_examples()?;
    table_is_nested()?;
    let sources = arch_sources()?;
    for (isa, features) in TIER_FEATURES {
        detection_matches(isa, features, &sources)?;
        dispatch_matches(isa, features, &sources)?;
        blake3_dispatch_matches(isa, features, &sources)?;
        hash_lanes_match(isa, features)?;
    }
    kernels_stay_inside_architectures(&sources)
}
