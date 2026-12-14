mod args;
mod bench;
mod paper;
mod r1cs;
mod search;

use args::{Command, Invocation, Matches};
use std::error::Error;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;
use zo0k::arch::Isa;
use zo0k::json::ToJson;
use zo0k::tuning::{Analysis, optimize_queries};
use zo0k::{
    Blake3, Cpu, Field, FieldSize, Gf2_128, Gf2_256, Gpu, Hasher, Keccak256, Parameters, Protocol, Variant,
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

#[cfg(target_arch = "wasm32")]
#[global_allocator]
static ALLOCATOR: zo0k::growth::GrowthAware = zo0k::growth::GrowthAware;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FieldChoice {
    Gf2_256,
    Gf2_128,
}

impl FieldChoice {
    const NAMES: [&str; 2] = [Gf2_256::NAME, Gf2_128::NAME];

    fn from_name(name: &str) -> Option<Self> {
        let choice = match name {
            Gf2_256::NAME => Self::Gf2_256,
            Gf2_128::NAME => Self::Gf2_128,
            _ => return None,
        };
        assert!(Self::NAMES.contains(&name));
        Some(choice)
    }

    fn size(self) -> FieldSize {
        match self {
            Self::Gf2_256 => Gf2_256::SIZE,
            Self::Gf2_128 => Gf2_128::SIZE,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HashChoice {
    Blake3,
    Keccak256,
}

impl HashChoice {
    const NAMES: [&str; 2] = [Blake3::NAME, Keccak256::NAME];

    fn from_name(name: &str) -> Option<Self> {
        let choice = match name {
            Blake3::NAME => Self::Blake3,
            Keccak256::NAME => Self::Keccak256,
            _ => return None,
        };
        assert!(Self::NAMES.contains(&name));
        Some(choice)
    }
}

macro_rules! with_types {
    ($field:expr, $hash:expr, $($function:ident)::+, $($argument:expr),*) => {
        match ($field, $hash) {
            ($crate::FieldChoice::Gf2_256, $crate::HashChoice::Blake3) => {
                $($function)::+::<zo0k::Gf2_256, zo0k::Blake3>($($argument),*)
            }
            ($crate::FieldChoice::Gf2_256, $crate::HashChoice::Keccak256) => {
                $($function)::+::<zo0k::Gf2_256, zo0k::Keccak256>($($argument),*)
            }
            ($crate::FieldChoice::Gf2_128, $crate::HashChoice::Blake3) => {
                $($function)::+::<zo0k::Gf2_128, zo0k::Blake3>($($argument),*)
            }
            ($crate::FieldChoice::Gf2_128, $crate::HashChoice::Keccak256) => {
                $($function)::+::<zo0k::Gf2_128, zo0k::Keccak256>($($argument),*)
            }
        }
    };
}
use with_types;

struct Source {
    params: Option<PathBuf>,
    paper: Option<String>,
    num_variables: Option<usize>,
    security: u32,
    optimize_queries: bool,
}

impl Source {
    fn new(matches: &Matches) -> Self {
        let source = Self {
            params: matches.path("params"),
            paper: matches.text("paper"),
            num_variables: matches.count("num-variables"),
            security: matches.bits("security").expect("a default security target"),
            optimize_queries: matches.flag("optimize-queries"),
        };
        let given = [source.params.is_some(), source.paper.is_some(), source.num_variables.is_some()];
        assert!(given.iter().filter(|&&is_given| is_given).count() <= 1);
        source
    }

    fn parameters(&self, variant: Variant, field: FieldSize) -> Result<Parameters> {
        let mut parameters = match (&self.params, &self.paper, self.num_variables) {
            (Some(path), _, _) => zo0k::json::from_slice(&fs::read(path)?)?,
            (_, Some(row), _) => {
                let selected = paper::table_row(row)?;
                match variant {
                    Variant::ZeroKnowledge => selected.zero_knowledge,
                    Variant::Baseline => selected.baseline,
                }
            }
            (_, _, Some(num_variables)) => {
                Parameters::standard_for(num_variables, self.security, variant, field)?
            }
            _ => return Err("give --params FILE, --paper ROW or --num-variables N".into()),
        };
        if self.optimize_queries {
            optimize_queries(&mut parameters, variant, field)?;
        }
        assert!(self.num_variables.is_none_or(|num_variables| parameters.num_variables == num_variables));
        assert!(self.num_variables.is_none() || parameters.security_bits == self.security);
        Ok(parameters)
    }
}

fn main() {
    let arguments: Vec<std::ffi::OsString> = std::env::args_os().skip(1).collect();
    let invocation = match args::parse(&arguments) {
        Ok(invocation) => invocation,
        Err(exit) => {
            assert!(exit.code == 0 || exit.code == 2);
            assert!(!exit.text.is_empty());
            if exit.code == 0 {
                print!("{}", exit.text);
            } else {
                eprint!("{}", exit.text);
            }
            std::process::exit(exit.code);
        }
    };
    if let Err(error) = run(&invocation) {
        eprintln!("error: {error}");
        std::process::exit(1);
    }
}

fn cpu(selected: Option<Isa>) -> Result<Cpu> {
    let detected = Cpu::detect();
    let Some(isa) = selected else {
        return Ok(detected);
    };
    if !isa.is_supported() {
        let supported: Vec<&str> = Isa::available().iter().map(|&tier| tier.name()).collect();
        return Err(format!(
            "--isa {} is not supported on this machine (available: {})",
            isa.name(),
            supported.join(", ")
        )
        .into());
    }
    let cpu = detected.with_isa(isa)?;
    assert_eq!(cpu.isa(), isa);
    Ok(cpu)
}

fn gpu(wanted: bool) -> Result<Option<Gpu>> {
    if !wanted {
        return Ok(None);
    }
    let gpu = Gpu::detect().ok_or("--gpu needs a GPU that zo0k supports, and this machine has none")?;
    assert!(gpu.dispatches() == 0);
    Ok(Some(gpu))
}

struct GpuStart {
    device: Option<Gpu>,
    detect_seconds: f64,
    warm_seconds: f64,
    warm_dispatches: u64,
}

impl GpuStart {
    fn new<H: Hasher>(wanted: bool) -> Result<Self> {
        let start = Instant::now();
        let Some(device) = gpu(wanted)? else {
            assert!(!wanted);
            return Ok(Self { device: None, detect_seconds: 0.0, warm_seconds: 0.0, warm_dispatches: 0 });
        };
        let detect_seconds = start.elapsed().as_secs_f64();
        let start = Instant::now();
        if let Err(error) = device.warm::<H>() {
            eprintln!("warning: the gpu does no proof of work for {}: {error}", H::NAME);
        }
        let warm_seconds = start.elapsed().as_secs_f64();
        let warm_dispatches = device.dispatches();
        assert!(detect_seconds.is_finite() && detect_seconds >= 0.0);
        assert!(warm_seconds.is_finite() && warm_seconds >= 0.0);
        Ok(Self { device: Some(device), detect_seconds, warm_seconds, warm_dispatches })
    }

    fn warm_commit<F: zo0k::Field, H: Hasher>(&mut self, cpu: &Cpu) {
        let Some(device) = &self.device else {
            assert!(self.warm_dispatches == 0);
            return;
        };
        assert!(device.commits() == 0);
        let threads = zo0k::parallel::threads();
        if device.commit_bytes_min::<H, F>(cpu.isa(), threads).is_none()
            && device.power_terms_min::<F>(cpu.isa(), threads).is_none()
        {
            return;
        }
        let start = Instant::now();
        if let Err(error) = device.warm_commit::<F>() {
            eprintln!("warning: the gpu commits to no codeword over {}: {error}", F::NAME);
        }
        self.warm_seconds += start.elapsed().as_secs_f64();
        self.warm_dispatches = device.dispatches();
        assert!(self.warm_seconds.is_finite() && self.warm_seconds >= 0.0);
    }

    fn name(&self) -> &str {
        self.device.as_ref().map_or("none", Gpu::name)
    }

    fn commits(&self) -> u64 {
        let commits = self.device.as_ref().map_or(0, Gpu::commits);
        assert!(commits == 0 || self.device.is_some());
        assert!(commits <= self.proof_dispatches());
        commits
    }

    fn commit_tier<F: zo0k::Field>(&self) -> &'static str {
        let tier = self.device.as_ref().and_then(Gpu::commit_tier::<F>);
        assert!(tier.is_none() || self.device.is_some());
        tier.map_or("none", zo0k::gpu::cuda::Tier::name)
    }

    fn proof_dispatches(&self) -> u64 {
        let Some(device) = &self.device else {
            assert!(self.warm_dispatches == 0);
            return 0;
        };
        let dispatches = device.dispatches();
        assert!(dispatches >= self.warm_dispatches);
        dispatches - self.warm_dispatches
    }
}

fn on_backend<F: zo0k::RsField, H: Hasher>(
    protocol: Protocol<F, H>,
    cpu: Cpu,
    gpu: Option<&Gpu>,
) -> Protocol<F, H> {
    let protocol = protocol.with_cpu(cpu);
    match gpu {
        Some(gpu) => protocol.with_gpu(gpu.clone()),
        None => protocol,
    }
}

fn with_verifier<T>(serial: bool, f: impl FnOnce() -> T) -> T {
    if serial { zo0k::parallel::with_single_thread(f) } else { f() }
}

fn warn_if_above_limit(threads: usize) {
    assert!(threads <= zo0k::parallel::THREADS_MAX);
    if threads <= 1 {
        return;
    }
    let limit = zo0k::parallel::threads_limit();
    assert!((1..=zo0k::parallel::THREADS_MAX).contains(&limit));
    if threads > limit {
        eprintln!(
            "warning: --threads {threads} is above the {limit} threads this target can start: running with \
             {limit}"
        );
    }
}

fn warn_if_oversubscribed(threads: usize) {
    assert!(threads <= zo0k::parallel::THREADS_MAX);
    let Ok(available) = std::thread::available_parallelism() else {
        return;
    };
    assert!(available.get() >= 1);
    if threads > available.get() {
        eprintln!(
            "warning: --threads {threads} exceeds the {available} CPUs available to this process: times will \
             be longer and noisier"
        );
    }
}

fn run(invocation: &Invocation) -> Result<()> {
    if let Some(threads) = invocation.threads {
        if threads > zo0k::parallel::THREADS_MAX {
            return Err(format!("--threads is at most {}", zo0k::parallel::THREADS_MAX).into());
        }
        zo0k::parallel::set_threads(threads);
        warn_if_above_limit(threads);
        if !cfg!(target_family = "wasm") {
            warn_if_oversubscribed(threads);
        }
    }
    let field = invocation.field.size();
    let matches = &invocation.matches;
    assert!(invocation.threads.is_none_or(|threads| threads <= usize::MAX / 2));
    assert!(field.bits == 128 || field.bits == 256);
    match invocation.command {
        Command::Bench => {
            let arguments = bench::Bench::new(matches);
            with_types!(invocation.field, invocation.hash, bench::bench, &arguments)
        }
        Command::Verify => {
            let cpu = cpu(matches.isa("isa"))?;
            with_verifier(matches.flag("serial-verifier"), || {
                bench::verify(matches.positional.as_ref().expect("a directory"), cpu)
            })
        }
        Command::R1csBench => with_types!(invocation.field, invocation.hash, r1cs::bench, matches),
        Command::R1csVerify => with_verifier(matches.flag("serial-verifier"), || {
            with_types!(invocation.field, invocation.hash, r1cs::verify, matches)
        }),
        Command::Analyze => {
            let source = Source::new(matches);
            let variant = if matches.flag("baseline") || matches.flag("no-zk") {
                Variant::Baseline
            } else {
                Variant::ZeroKnowledge
            };
            let parameters = source.parameters(variant, field)?;
            let analysis = Analysis::ignoring_target(&parameters, variant, field)?;
            println!("{}", analysis.to_json().to_string_pretty());
            Ok(analysis.soundness.check(parameters.security_bits)?)
        }
        Command::Paper => paper::paper(&paper::Paper::new(matches)),
        Command::Search => search::search(&search::Search::new(matches), field),
    }
}
