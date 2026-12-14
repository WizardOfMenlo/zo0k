use crate::report::ensure;
use std::io::Write;
use zo0k::gpu::Kernel;
use zo0k::gpu::cuda::{self, Module};
use zo0k::gpu::shaders::{self, Dialect};

const SOURCE_BYTES_MAX: usize = 1 << 18;
const COMMENT_MARKERS: [&str; 2] = ["//", "/*"];
const OPENCL_FOREIGN: [&str; 7] = ["[[", "::", "constexpr", "static_cast", "using ", "#include", "metal"];
const SPELLINGS: [(&str, bool); 12] = [
    ("thread", false),
    ("device", false),
    ("threadgroup", false),
    ("params_mem", false),
    ("memory_order_relaxed", false),
    ("atomic_load_explicit", false),
    ("atomic_fetch_min_explicit", false),
    ("threadgroup_barrier", false),
    ("GROUP_MEMORY", false),
    ("uint2", true),
    ("uint4", true),
    ("ROW", false),
];
const OPENCL_PROVEN_ON: &str = "NVIDIA GeForce RTX 4090";
const OPENCL_PROVEN: [(Kernel, usize, &str); 2] = [
    (Kernel::PowBlake3, 4656, "53aa87c245320d344cd8c37a22c39baf52f09602c651f827e020e69fe698d48f"),
    (Kernel::PowKeccak256, 8623, "42e3eecb65ff5ca43a987855d85bdcad5d483489a45dba57ac1e9662def654c0"),
];
const PTX_PROVEN_ON: &str = "NVIDIA GeForce RTX 4090";
const PTX_PROVEN: [(Module, usize, &str); 5] = [
    (Module::Common, 119325, "620dfcb9c4cff2dff893800cebcf3d75f8087bd3364f339c8817e2e7ae93bcb0"),
    (
        Module::Field { tier: cuda::Tier::Soft, words: 2 },
        193985,
        "90cb072252afcd4a39654f43a924aa91b7f025d075d3b1da95eb85b1a576537d",
    ),
    (
        Module::Field { tier: cuda::Tier::Soft, words: 4 },
        597689,
        "79c95d5ce73c341af1062fb1f32e392313a474185efb3e009cb66a74b261e5db",
    ),
    (
        Module::Field { tier: cuda::Tier::Clmad, words: 2 },
        69671,
        "5c41b1f5fc58085b451de65bc10e47f15d7d11a253c89da1e63671323a08961d",
    ),
    (
        Module::Field { tier: cuda::Tier::Clmad, words: 4 },
        139020,
        "b6cfb9152adb71a9b7a4776658c3bc43814ca296b54b25f3ab724b5258214fee",
    ),
];
const PTX_BYTES_MAX: usize = 1 << 22;
const PTX_HEADERS: [&str; 2] =
    [".version 6.0\n.target sm_50\n.address_size 64\n", ".version 9.3\n.target sm_80\n.address_size 64\n"];
const POW_ENTRY_SUFFIX: &str = "_pow";
const TOKENS_SAMPLE: &str = "thread_nonces threadgroup thread uint2 v = uint2 (1u, 0x2fu); p.uint4(0u)";
const TOKENS_EXPECTED: [(&str, bool); 8] = [
    ("thread_nonces", false),
    ("threadgroup", false),
    ("thread", false),
    ("uint2", false),
    ("v", false),
    ("uint2", true),
    ("p", false),
    ("uint4", true),
];

fn identifiers(text: &str) -> Vec<(&str, bool)> {
    assert!(text.len() <= SOURCE_BYTES_MAX && text.is_ascii());
    let bytes = text.as_bytes();
    let in_word = |byte: u8| byte.is_ascii_alphanumeric() || byte == b'_';
    let mut tokens = Vec::new();
    let mut resume = 0;
    for at in 0..bytes.len() {
        if at < resume || !in_word(bytes[at]) {
            continue;
        }
        resume = at + bytes[at..].iter().take_while(|&&byte| in_word(byte)).count();
        if bytes[at].is_ascii_digit() {
            continue;
        }
        let follower = bytes[resume..].iter().find(|byte| !byte.is_ascii_whitespace());
        tokens.push((&text[at..resume], follower == Some(&b'(')));
    }
    assert!(resume <= bytes.len() && tokens.len() <= bytes.len());
    tokens
}

fn defined_names(prelude: &str) -> Vec<&str> {
    assert!(!prelude.is_empty() && prelude.ends_with('\n'));
    let names: Vec<&str> = prelude
        .lines()
        .filter_map(|line| line.strip_prefix("#define "))
        .filter_map(|rest| identifiers(rest).first().map(|&(name, _)| name))
        .collect();
    assert!(names.len() <= prelude.lines().count());
    names
}

fn is_spelling(name: &str, called: bool) -> bool {
    assert!(!name.is_empty());
    SPELLINGS.iter().any(|&(spelling, call_only)| spelling == name && (called || !call_only))
}

fn text_is_clean(kernel: Kernel, dialect: Dialect) -> Result<(), String> {
    let source = shaders::source(kernel, dialect);
    let label = format!("{} [{}]", shaders::function(kernel), dialect.name());
    assert!(!source.is_empty() && source.len() <= SOURCE_BYTES_MAX);
    ensure(source.is_ascii(), || format!("{label}: the kernel text is not ascii"))?;
    for marker in COMMENT_MARKERS {
        let line = source.lines().position(|line| line.contains(marker));
        ensure(line.is_none(), || {
            format!("{label}: a comment marker {marker} in line {} of the kernel text", line.unwrap_or(0) + 1)
        })?;
    }
    ensure(source.starts_with(shaders::prelude(dialect)), || {
        format!("{label}: the kernel text does not start with its prelude")
    })?;
    let entry = format!("kernel void {}(", shaders::function(kernel));
    let entries = source.matches(&entry).count();
    ensure(entries == 1, || format!("{label}: {entries} entry points {entry:?} in the kernel text"))
}

fn opencl_text_is_mapped(kernel: Kernel) -> Result<(), String> {
    let source = shaders::source(kernel, Dialect::OpenCl);
    let prelude = shaders::prelude(Dialect::OpenCl);
    let label = shaders::function(kernel);
    assert!(source.len() > prelude.len() && source.is_ascii());
    for foreign in OPENCL_FOREIGN {
        let line = source.lines().position(|line| line.contains(foreign));
        ensure(line.is_none(), || {
            format!("{label}: {foreign:?} in line {} of the opencl text", line.unwrap_or(0) + 1)
        })?;
    }
    let defined = defined_names(prelude);
    let body = source.strip_prefix(prelude).ok_or_else(|| format!("{label}: no opencl prelude"))?;
    for (name, called) in identifiers(body) {
        ensure(!is_spelling(name, called) || defined.contains(&name), || {
            format!("{label}: the opencl text uses {name}, and the opencl prelude has no #define for it")
        })?;
    }
    Ok(())
}

fn scan_and_list_are_sound() -> Result<(), String> {
    let scanned = identifiers(TOKENS_SAMPLE);
    ensure(scanned == TOKENS_EXPECTED, || format!("the identifier scan misreads a text: {scanned:?}"))?;
    ensure(
        is_spelling("uint2", true) && !is_spelling("uint2", false) && !is_spelling("thread_nonces", false),
        || "the spelling list misreads a name".into(),
    )?;
    let defined = defined_names(shaders::prelude(Dialect::OpenCl));
    for name in &defined {
        ensure(SPELLINGS.iter().any(|&(spelling, _)| spelling == *name), || {
            format!("the opencl prelude defines {name}, which the text check does not list")
        })?;
    }
    let poison = shaders::POISON;
    let marked = COMMENT_MARKERS.iter().chain(&OPENCL_FOREIGN).any(|marker| poison.contains(marker));
    ensure(!marked && poison.starts_with('\n') && poison.ends_with('\n'), || {
        format!("the poison text {poison:?} is not a line of both dialects")
    })
}

pub fn kernel_text_is_portable() -> Result<(), String> {
    scan_and_list_are_sound()?;
    for kernel in Kernel::ALL {
        for dialect in Dialect::ALL {
            text_is_clean(kernel, dialect)?;
        }
        opencl_text_is_mapped(kernel)?;
    }
    Ok(())
}

#[cfg(any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64")))]
pub fn opencl_build(kernel: Kernel) -> Option<Result<(), String>> {
    assert!(Kernel::ALL.contains(&kernel));
    zo0k::gpu::opencl::build_only(kernel)
}

#[cfg(not(any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))))]
pub fn opencl_build(kernel: Kernel) -> Option<Result<(), String>> {
    assert!(Kernel::ALL.contains(&kernel));
    None
}

pub fn opencl_text_builds() -> Result<(), String> {
    let mut built = 0;
    for kernel in Kernel::ALL {
        match opencl_build(kernel) {
            None => {}
            Some(Ok(())) => built += 1,
            Some(Err(log)) => {
                return Err(format!("{}: the opencl text does not build: {log}", shaders::function(kernel)));
            }
        }
    }
    assert!(built <= Kernel::ALL.len());
    ensure(built == 0 || built == Kernel::ALL.len(), || {
        format!("an opencl compiler takes {built} of {} kernel texts", Kernel::ALL.len())
    })?;
    let on_opencl = crate::gpu::device().is_some_and(|gpu| gpu.backend() == "opencl");
    ensure(!on_opencl || built == Kernel::ALL.len(), || "an opencl device compiles no kernel text".into())
}

pub fn opencl_text_is_proven() -> Result<(), String> {
    assert!(!OPENCL_PROVEN_ON.is_empty() && OPENCL_PROVEN.len() <= Kernel::ALL.len());
    for kernel in Kernel::ALL {
        let name = shaders::function(kernel);
        let stamps = OPENCL_PROVEN.iter().filter(|(proven, _, _)| *proven == kernel).count();
        let wanted = usize::from(name.ends_with(POW_ENTRY_SUFFIX));
        ensure(stamps == wanted, || format!("{name}: {stamps} stamps of its opencl text, not {wanted}"))?;
    }
    for (kernel, len_bytes, recorded) in OPENCL_PROVEN {
        let name = shaders::function(kernel);
        let source = shaders::source(kernel, Dialect::OpenCl);
        let digest: String =
            zo0k::keccak::keccak256(source.as_bytes()).iter().map(|byte| format!("{byte:02x}")).collect();
        assert!(digest.len() == 64 && recorded.len() == 64);
        ensure(source.len() == len_bytes && digest == recorded, || {
            format!(
                "{name}: the opencl text has {} bytes and the keccak-256 digest {digest}, and the simulator last passed on an {OPENCL_PROVEN_ON} with a text of {len_bytes} bytes and the digest {recorded}: pass the simulator on a machine with an NVIDIA gpu with this as its only failure, then record the new text in OPENCL_PROVEN",
                source.len()
            )
        })?;
    }
    Ok(())
}

pub fn parse_text(kernel: &str, dialect: &str) -> Result<(Kernel, Dialect), String> {
    let kernels = Kernel::ALL.map(shaders::function);
    let dialects = Dialect::ALL.map(Dialect::name);
    assert!(kernels.iter().chain(&dialects).all(|name| !name.is_empty()));
    let kernel_at = kernels.iter().position(|&name| name == kernel);
    let dialect_at = dialects.iter().position(|&name| name == dialect);
    match (kernel_at, dialect_at) {
        (Some(kernel_at), Some(dialect_at)) => Ok((Kernel::ALL[kernel_at], Dialect::ALL[dialect_at])),
        (None, _) => Err(format!("unknown kernel {kernel:?}: the kernels are {}", kernels.join(", "))),
        (_, None) => Err(format!("unknown dialect {dialect:?}: the dialects are {}", dialects.join(", "))),
    }
}

pub fn print_text(kernel: Kernel, dialect: Dialect) -> usize {
    let source = shaders::source(kernel, dialect);
    assert!(!source.is_empty() && source.ends_with('\n'));
    let written = std::io::stdout().lock().write_all(source.as_bytes());
    if let Err(error) = &written {
        eprintln!("error: cannot print the kernel text: {error}");
    }
    usize::from(written.is_err())
}

fn ptx_text_is_clean(module: Module) -> Result<(), String> {
    let (name, source) = (module.name(), cuda::source(module));
    assert!(!source.is_empty() && source.len() <= PTX_BYTES_MAX);
    ensure(source.is_ascii() && source.ends_with("}\n\n"), || format!("{name}: the ptx text is not ascii"))?;
    for marker in COMMENT_MARKERS {
        let line = source.lines().position(|line| line.contains(marker));
        ensure(line.is_none(), || {
            format!("{name}: a comment marker {marker} in line {} of the ptx text", line.unwrap_or(0) + 1)
        })?;
    }
    let header = PTX_HEADERS[usize::from(matches!(module, Module::Field { tier: cuda::Tier::Clmad, .. }))];
    ensure(source.starts_with(header), || format!("{name}: the ptx text does not start with {header:?}"))?;
    let uses_clmad = source.contains("clmad.");
    ensure(uses_clmad == (header == PTX_HEADERS[1]), || {
        format!("{name}: the ptx text under {header:?} uses the clmad instruction: {uses_clmad}")
    })?;
    let entries = cuda::entries(module);
    let found = source.matches(".visible .entry ").count();
    ensure(found == entries.len(), || {
        format!("{name}: {found} entries in the ptx text, not {}", entries.len())
    })?;
    for entry in entries {
        let count = source.matches(&format!(".visible .entry {entry}(\n")).count();
        ensure(count == 1, || format!("{name}: {count} entries {entry} in the ptx text"))?;
    }
    Ok(())
}

pub fn ptx_text_is_proven() -> Result<(), String> {
    assert!(!PTX_PROVEN_ON.is_empty() && PTX_PROVEN.len() == Module::ALL.len());
    ensure(!COMMENT_MARKERS.iter().any(|marker| cuda::POISON.contains(marker)), || {
        format!("the poison text {:?} holds a comment marker", cuda::POISON)
    })?;
    for module in Module::ALL {
        ptx_text_is_clean(module)?;
        let name = module.name();
        let stamps: Vec<(usize, &str)> = PTX_PROVEN
            .iter()
            .filter(|(proven, _, _)| *proven == module)
            .map(|&(_, len, digest)| (len, digest))
            .collect();
        let [(len_bytes, recorded)] = stamps[..] else {
            return Err(format!("{name}: {} stamps of its ptx text, not one", stamps.len()));
        };
        let source = cuda::source(module);
        let digest: String =
            zo0k::keccak::keccak256(source.as_bytes()).iter().map(|byte| format!("{byte:02x}")).collect();
        assert!(digest.len() == 64);
        ensure(source.len() == len_bytes && digest == recorded, || {
            format!(
                "{name}: the ptx text has {} bytes and the keccak-256 digest {digest}, and the simulator last passed on an {PTX_PROVEN_ON} with a text of {len_bytes} bytes and the digest {recorded}: pass the simulator on a machine with an NVIDIA gpu with this as its only failure, then record the new text in PTX_PROVEN",
                source.len()
            )
        })?;
    }
    Ok(())
}

pub fn parse_ptx(name: &str) -> Result<Module, String> {
    let names = Module::ALL.map(Module::name);
    assert!(names.iter().all(|known| !known.is_empty()));
    match names.iter().position(|&known| known == name) {
        Some(at) => Ok(Module::ALL[at]),
        None => Err(format!("unknown ptx module {name:?}: the modules are {}", names.join(", "))),
    }
}

pub fn print_ptx(module: Module) -> usize {
    let source = cuda::source(module);
    assert!(!source.is_empty() && source.ends_with('\n'));
    let written = std::io::stdout().lock().write_all(source.as_bytes());
    if let Err(error) = &written {
        eprintln!("error: cannot print the ptx text: {error}");
    }
    usize::from(written.is_err())
}
