use crate::isa;
use crate::prng::{Prng, mix};
use std::collections::BTreeSet;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::process::{Command, Output, Stdio};
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};
use zo0k::Cpu;
use zo0k::arch::Isa;

static PANIC_MESSAGE: Mutex<Option<String>> = Mutex::new(None);
static SKIPPED: Mutex<BTreeSet<&'static str>> = Mutex::new(BTreeSet::new());

pub const SKIP_WITHOUT_GUARD_PAGES: &str = "isa_kernels_stay_in_bounds";

pub struct Failure {
    pub check: String,
    pub detail: String,
}

pub struct Ctx {
    pub prng: Prng,
    pub cpu: Cpu,
    pub verbose: bool,
    pub checks_run: usize,
}

const CPU_STREAM: u64 = 0x0063_7075;
const FORCED_SEEDS: u64 = 64;
const WAIT_POLL_MILLIS: u64 = 20;
const WAIT_SECONDS_MAX: u64 = 3600;

pub fn install_panic_hook() {
    std::panic::set_hook(Box::new(|info| {
        let message = info.to_string();
        if cfg!(panic = "abort") {
            eprintln!("{message}");
        }
        if let Ok(mut slot) = PANIC_MESSAGE.lock() {
            *slot = Some(message);
        }
    }));
    assert!(PANIC_MESSAGE.lock().is_ok());
}

fn take_panic_message() -> String {
    let taken = PANIC_MESSAGE.lock().ok().and_then(|mut slot| slot.take());
    let message = taken.unwrap_or_else(|| "a panic without a message".to_string());
    assert!(!message.is_empty());
    message.replace('\n', " ")
}

pub fn guarded<T>(body: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
    let outcome = catch_unwind(AssertUnwindSafe(body));
    match outcome {
        Ok(result) => result,
        Err(_) => Err(format!("panic: {}", take_panic_message())),
    }
}

pub fn ensure(condition: bool, detail: impl FnOnce() -> String) -> Result<(), String> {
    if condition { Ok(()) } else { Err(detail()) }
}

pub fn skip(name: &'static str) {
    assert!(!name.is_empty() && !name.contains(char::is_whitespace));
    let mut skipped = SKIPPED.lock().unwrap_or_else(PoisonError::into_inner);
    skipped.insert(name);
    assert!(skipped.contains(name));
}

pub fn skipped() -> Vec<&'static str> {
    let names: Vec<&'static str> =
        SKIPPED.lock().unwrap_or_else(PoisonError::into_inner).iter().copied().collect();
    assert!(names.is_sorted());
    assert!(names.iter().all(|name| !name.is_empty()));
    names
}

pub fn skips_unexpected(names: &[&'static str]) -> Vec<&'static str> {
    let on_wasm = cfg!(target_family = "wasm");
    let unexpected: Vec<&'static str> =
        names.iter().copied().filter(|&name| !on_wasm && name != SKIP_WITHOUT_GUARD_PAGES).collect();
    assert!(unexpected.len() <= names.len());
    assert!(!on_wasm || unexpected.is_empty());
    unexpected
}

pub fn run_self(arguments: &[&str]) -> Result<Output, String> {
    assert!(!arguments.is_empty());
    let binary = std::env::current_exe().map_err(|e| format!("no current executable: {e}"))?;
    let output = Command::new(&binary)
        .args(arguments)
        .output()
        .map_err(|e| format!("cannot run {}: {e}", binary.display()))?;
    assert!(output.status.code().is_some() || !output.status.success());
    Ok(output)
}

pub fn run_self_within(arguments: &[&str], seconds_max: u64) -> Result<(Output, bool), String> {
    assert!(!arguments.is_empty() && (1..=WAIT_SECONDS_MAX).contains(&seconds_max));
    let binary = std::env::current_exe().map_err(|e| format!("no current executable: {e}"))?;
    let mut child = Command::new(&binary)
        .args(arguments)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("cannot run {}: {e}", binary.display()))?;
    let mut exited = false;
    for _ in 0..seconds_max * 1000 / WAIT_POLL_MILLIS {
        let status = child.try_wait().map_err(|e| format!("cannot wait for {}: {e}", binary.display()))?;
        exited = status.is_some();
        if exited {
            break;
        }
        std::thread::sleep(Duration::from_millis(WAIT_POLL_MILLIS));
    }
    if !exited {
        child.kill().map_err(|e| format!("cannot stop {}: {e}", binary.display()))?;
    }
    let output = child.wait_with_output().map_err(|e| format!("cannot read {}: {e}", binary.display()))?;
    assert!(output.status.code().is_some() || !output.status.success());
    Ok((output, exited))
}

pub fn forced_cpus() -> Result<(), String> {
    let detected = Isa::detect();
    assert!(Isa::available().contains(&detected));
    let mut moved = 0;
    for &isa in Isa::available() {
        for seed in 0..FORCED_SEEDS {
            let seeded = isa::seeded_cpu(mix(seed, CPU_STREAM));
            let on_detected = seeded.isa() == detected;
            let expected = Cpu::new(if on_detected { isa } else { seeded.isa() }, seeded.profile());
            let (drawn, forced) = (Ctx::new(seed, false, None).cpu, Ctx::new(seed, false, Some(isa)).cpu);
            ensure(drawn == seeded && Ok(forced) == expected.map_err(|e| e.to_string()), || {
                format!(
                    "seed {seed:#x} draws {}, runs on {} and under --isa {isa} on {}",
                    isa::describe(&seeded),
                    isa::describe(&drawn),
                    isa::describe(&forced)
                )
            })?;
            moved += usize::from(on_detected);
        }
    }
    assert!(moved <= Isa::available().len() * FORCED_SEEDS as usize);
    ensure(moved >= Isa::available().len(), || format!("{moved} seeds draw the detected tier {detected}"))
}

impl Ctx {
    pub fn new(seed: u64, verbose: bool, forced: Option<Isa>) -> Self {
        let seeded = isa::seeded_cpu(mix(seed, CPU_STREAM));
        let cpu = match forced {
            Some(isa) if seeded.isa() == Isa::detect() => {
                seeded.with_isa(isa).expect("a forced tier is one this machine has")
            }
            _ => seeded,
        };
        let ctx = Self { prng: Prng::new(seed), cpu, verbose, checks_run: 0 };
        assert_eq!(ctx.checks_run, 0);
        assert!(forced.is_none_or(|isa| ctx.cpu.isa() == isa || seeded.isa() != Isa::detect()));
        ctx.note(|| format!("cpu {}", isa::describe(&ctx.cpu)));
        ctx
    }

    pub fn check<T>(
        &mut self,
        name: &'static str,
        body: impl FnOnce(&mut Prng) -> Result<T, String>,
    ) -> Result<T, Failure> {
        assert!(!name.is_empty());
        let start = Instant::now();
        let prng = &mut self.prng;
        let outcome = guarded(|| body(prng));
        self.checks_run += 1;
        if self.verbose {
            let status = if outcome.is_ok() { "ok  " } else { "FAIL" };
            println!("  {status} {name} ({:.1} ms)", start.elapsed().as_secs_f64() * 1e3);
        }
        let cpu = isa::describe(&self.cpu);
        outcome.map_err(|detail| Failure { check: name.to_string(), detail: format!("{detail} [cpu {cpu}]") })
    }

    pub fn note(&self, text: impl FnOnce() -> String) {
        if self.verbose {
            println!("  {}", text());
        }
    }
}
