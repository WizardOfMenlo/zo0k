use super::driver::{Api, Handle, Status};
use super::{
    FIELDS, Module, POISON, POISON_REPORT, TIERS, Tier, entries, field_slot, pick_device, plan, source,
};
use crate::error::{Error, Result};
use crate::gpu::Meter;
use crate::parallel::{self, Bar};
use std::cell::Cell;
use std::ffi::{CString, c_int, c_uint, c_void};
use std::mem;
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};

const DEVICES_MAX: c_int = 8;
const NAME_BYTES_MAX: usize = 256;
const CAPABILITY_MAJOR: c_int = 75;
const CAPABILITY_MINOR: c_int = 76;
const JIT_ERROR_LOG: c_int = 5;
const JIT_ERROR_LOG_BYTES: c_int = 6;
const JIT_LOG_BYTES_MAX: usize = 4 << 10;
const STATUS_OUT_OF_MEMORY: Status = 2;
const STATUS_INJECTED_LOSS: Status = 999;
const BLOCK_THREADS: usize = 256;
pub(super) const ARGS_MAX: usize = 8;
pub(super) const IMAGE_BYTES_MAX: usize = 64 << 20;
const MEMORY_SPARE_BYTES: usize = 64 << 20;
const POINT_ENTRY_BYTES: usize = 16;
const TABLES_BYTES: usize = plan::POINT_TABLES * plan::POINT_TABLE_LEN * POINT_ENTRY_BYTES;

type Built = std::result::Result<Loaded, String>;

static RUNTIME: OnceLock<std::result::Result<Runtime, String>> = OnceLock::new();
static OPENING: Mutex<()> = Mutex::new(());

pub(super) fn settled<'s, T>(
    slot: &'s OnceLock<std::result::Result<T, String>>,
    meter: &Meter,
    make: impl FnOnce() -> std::result::Result<T, String>,
) -> std::result::Result<&'s T, String> {
    if let Some(known) = slot.get() {
        return known.as_ref().map_err(String::clone);
    }
    let refusals = meter.refusals();
    let made = make();
    assert!(meter.refusals() >= refusals);
    if let Err(reason) = &made
        && meter.refusals() != refusals
    {
        assert!(!reason.is_empty());
        return Err(reason.clone());
    }
    slot.get_or_init(|| made).as_ref().map_err(String::clone)
}

pub(super) struct Loaded {
    module: Handle,
    names: Vec<String>,
    functions: Vec<Handle>,
}

unsafe impl Send for Loaded {}
unsafe impl Sync for Loaded {}

impl Loaded {
    pub(super) fn function(&self, name: &str) -> Handle {
        assert!(self.names.len() == self.functions.len() && !self.module.is_null());
        let index = self.names.iter().position(|known| known == name).expect("an entry of the module");
        let function = self.functions[index];
        assert!(!function.is_null());
        function
    }
}

#[derive(Clone, Copy)]
pub(super) struct Args {
    slots: [u64; ARGS_MAX],
    len: usize,
}

impl Args {
    pub(super) fn new() -> Self {
        Self { slots: [0; ARGS_MAX], len: 0 }
    }

    pub(super) fn wide(mut self, value: u64) -> Self {
        assert!(self.len < ARGS_MAX);
        self.slots[self.len] = value;
        self.len += 1;
        assert!(self.len <= ARGS_MAX);
        self
    }

    pub(super) fn narrow(self, value: u32) -> Self {
        const { assert!(cfg!(target_endian = "little")) };
        self.wide(u64::from(value))
    }
}

pub(super) struct Runtime {
    api: Api,
    name: String,
    context: Handle,
    capability: (u32, u32),
    lock: Mutex<()>,
    dead: AtomicBool,
    common: OnceLock<Built>,
    fields: [[OnceLock<Built>; TIERS]; FIELDS],
    tables: OnceLock<std::result::Result<u64, String>>,
}

unsafe impl Send for Runtime {}
unsafe impl Sync for Runtime {}

fn device_named(api: &Api, name: &str) -> std::result::Result<c_int, String> {
    assert!(!name.is_empty());
    let mut count: c_int = 0;
    let status = unsafe { (api.device_count)(&mut count) };
    if status != 0 || !(1..=DEVICES_MAX).contains(&count) {
        return Err(format!(
            "cuda counts {count} devices (status {status}), and 1 to {DEVICES_MAX} are taken"
        ));
    }
    let mut devices = Vec::with_capacity(count as usize);
    let mut names = Vec::with_capacity(count as usize);
    for ordinal in 0..count {
        let mut device: c_int = 0;
        let status = unsafe { (api.device_get)(&mut device, ordinal) };
        if status != 0 {
            return Err(format!("cuDeviceGet fails with status {status} for device {ordinal}"));
        }
        let mut bytes = [0u8; NAME_BYTES_MAX];
        let status = unsafe { (api.device_name)(bytes.as_mut_ptr().cast(), NAME_BYTES_MAX as c_int, device) };
        if status != 0 {
            return Err(format!("cuDeviceGetName fails with status {status} for device {ordinal}"));
        }
        let end = bytes.iter().position(|&byte| byte == 0).unwrap_or(NAME_BYTES_MAX);
        devices.push(device);
        names.push(String::from_utf8_lossy(&bytes[..end]).trim().to_string());
    }
    assert!(devices.len() == names.len() && devices.len() == count as usize);
    pick_device(&names, name).map(|ordinal| devices[ordinal])
}

fn attribute(api: &Api, device: c_int, which: c_int) -> std::result::Result<u32, String> {
    assert!(which == CAPABILITY_MAJOR || which == CAPABILITY_MINOR);
    let mut value: c_int = 0;
    let status = unsafe { (api.device_attribute)(&mut value, which, device) };
    match u32::try_from(value) {
        Ok(value) if status == 0 && value >= 1 => Ok(value),
        Ok(value) if status == 0 && which == CAPABILITY_MINOR => Ok(value),
        _ => Err(format!("cuda gives the attribute {which} of the device as {value} (status {status})")),
    }
}

impl Runtime {
    fn open(name: &str, meter: &Meter) -> std::result::Result<Self, String> {
        if name.is_empty() {
            return Err("the gpu has no name to find its cuda device by".into());
        }
        let api = Api::load()?;
        let status = unsafe { (api.init)(0) };
        if status != 0 {
            return Err(format!("cuInit fails with status {status}"));
        }
        let device = device_named(&api, name)?;
        let capability =
            (attribute(&api, device, CAPABILITY_MAJOR)?, attribute(&api, device, CAPABILITY_MINOR)?);
        let mut context: Handle = ptr::null_mut();
        let status = if meter.admits() {
            unsafe { (api.context_retain)(&mut context, device) }
        } else {
            STATUS_OUT_OF_MEMORY
        };
        if status == STATUS_OUT_OF_MEMORY {
            meter.starve();
        }
        if status != 0 || context.is_null() {
            return Err(format!("cuDevicePrimaryCtxRetain fails with status {status}"));
        }
        assert!(capability.0 >= 1 && !context.is_null());
        let runtime = Self {
            api,
            name: name.to_string(),
            context,
            capability,
            lock: Mutex::new(()),
            dead: AtomicBool::new(false),
            common: OnceLock::new(),
            fields: [const { [const { OnceLock::new() }; TIERS] }; FIELDS],
            tables: OnceLock::new(),
        };
        assert!(runtime.common.get().is_none() && runtime.tables.get().is_none() && !runtime.is_dead());
        Ok(runtime)
    }

    pub(super) fn get(name: &str, meter: &Meter) -> std::result::Result<&'static Self, String> {
        let runtime = match RUNTIME.get() {
            Some(opened) => opened.as_ref().map_err(String::clone)?,
            None => {
                let _opening = OPENING.lock().unwrap_or_else(PoisonError::into_inner);
                let _bar = parallel::bar();
                settled(&RUNTIME, meter, || Self::open(name, meter))?
            }
        };
        assert!(!runtime.name.is_empty() && !runtime.context.is_null());
        if runtime.name != name {
            return Err(format!(
                "the cuda device of this process is {}, and the gpu is {name}",
                runtime.name
            ));
        }
        assert!(runtime.name == name && runtime.capability.0 >= 1);
        Ok(runtime)
    }

    pub(super) fn opened() -> Option<&'static Self> {
        RUNTIME.get()?.as_ref().ok()
    }

    pub(super) fn is_unusable() -> bool {
        match RUNTIME.get() {
            None => false,
            Some(Err(_)) => true,
            Some(Ok(runtime)) => runtime.is_dead(),
        }
    }

    pub(super) fn is_dead(&self) -> bool {
        self.dead.load(Ordering::Relaxed)
    }

    pub(super) fn capability(&self) -> (u32, u32) {
        assert!(self.capability.0 >= 1);
        self.capability
    }

    pub(super) fn enter<'a>(&'static self, meter: &'a Meter) -> Result<Session<'a>> {
        assert!(!self.context.is_null() && !self.name.is_empty());
        meter.alive()?;
        if self.is_dead() {
            return Err(Error::Device("the cuda device is lost".into()));
        }
        let guard = self.lock.lock().unwrap_or_else(PoisonError::into_inner);
        let bar = parallel::bar();
        let status = unsafe { (self.api.context_push)(self.context) };
        let session = Session {
            runtime: self,
            meter,
            pending: Cell::new(false),
            entered: status == 0,
            _guard: guard,
            _bar: bar,
        };
        session.done("cuCtxPushCurrent", status)?;
        meter.enters();
        assert!(session.entered && parallel::is_barred());
        Ok(session)
    }

    fn detached(&'static self, work: impl FnOnce(&Api)) {
        let _guard = self.lock.lock().unwrap_or_else(PoisonError::into_inner);
        let _bar = parallel::bar();
        assert!(!self.context.is_null() && parallel::is_barred());
        if unsafe { (self.api.context_push)(self.context) } != 0 {
            return;
        }
        work(&self.api);
        let mut popped: Handle = ptr::null_mut();
        let _ = unsafe { (self.api.context_pop)(&mut popped) };
    }

    pub(super) fn release(&'static self, pointer: u64) {
        assert!(pointer != 0);
        self.detached(|api| {
            if unsafe { (api.synchronize)() } != 0 {
                self.dead.store(true, Ordering::Relaxed);
            }
            let _ = unsafe { (api.memory_free)(pointer) };
        });
    }

    pub(super) fn unload(&'static self, loaded: &Loaded) {
        assert!(!loaded.module.is_null());
        self.detached(|api| {
            if unsafe { (api.synchronize)() } != 0 {
                self.dead.store(true, Ordering::Relaxed);
            }
            let _ = unsafe { (api.module_unload)(loaded.module) };
        });
    }
}

pub(super) struct Session<'a> {
    runtime: &'static Runtime,
    meter: &'a Meter,
    pending: Cell<bool>,
    entered: bool,
    _guard: MutexGuard<'static, ()>,
    _bar: Bar,
}

impl Drop for Session<'_> {
    fn drop(&mut self) {
        if !self.entered {
            return;
        }
        self.settle();
        let mut popped: Handle = ptr::null_mut();
        let _ = unsafe { (self.runtime.api.context_pop)(&mut popped) };
    }
}

pub(super) struct Scratch<'s> {
    session: &'s Session<'s>,
    pointer: u64,
}

impl Drop for Scratch<'_> {
    fn drop(&mut self) {
        assert!(self.pointer != 0);
        self.session.settle();
        let _ = unsafe { (self.session.runtime.api.memory_free)(self.pointer) };
    }
}

impl Scratch<'_> {
    pub(super) fn pointer(&self) -> u64 {
        assert!(self.pointer != 0);
        self.pointer
    }

    pub(super) fn keep(self) -> u64 {
        let pointer = self.pointer;
        mem::forget(self);
        assert!(pointer != 0);
        pointer
    }
}

impl<'a> Session<'a> {
    pub(super) fn meter(&self) -> &'a Meter {
        self.meter
    }

    fn done(&self, call: &str, status: Status) -> Result<()> {
        assert!(!call.is_empty());
        if status == 0 {
            return Ok(());
        }
        self.runtime.dead.store(true, Ordering::Relaxed);
        self.meter.retire();
        assert!(self.runtime.is_dead());
        Err(Error::Device(format!("cuda {call} fails with status {status}: the device is lost")))
    }

    fn settle(&self) {
        if !self.pending.replace(false) {
            return;
        }
        let status = unsafe { (self.runtime.api.synchronize)() };
        if self.done("cuCtxSynchronize", status).is_err() {
            assert!(self.runtime.is_dead());
        }
    }

    pub(super) fn synchronize(&self) -> Result<()> {
        self.pending.set(false);
        let status = unsafe { (self.runtime.api.synchronize)() };
        self.done("cuCtxSynchronize", status)
    }

    pub(super) fn leave_queued(self) {
        assert!(self.entered && parallel::is_barred());
        self.pending.set(false);
    }

    pub(super) fn wait_queued(&self) -> Result<()> {
        assert!(self.entered && !self.runtime.context.is_null());
        let waited = unsafe { (self.runtime.api.synchronize)() };
        self.pending.set(false);
        let status = if self.meter.loses() { STATUS_INJECTED_LOSS } else { waited };
        self.done("cuCtxSynchronize", status)
    }

    pub(super) fn adopt(&self, pointer: u64) -> Scratch<'_> {
        assert!(pointer != 0 && self.entered);
        Scratch { session: self, pointer }
    }

    pub(super) fn memory(&self) -> Result<(usize, usize)> {
        assert!(self.entered && !self.runtime.context.is_null());
        let (mut free, mut total) = (0usize, 0usize);
        let status = unsafe { (self.runtime.api.memory_info)(&mut free, &mut total) };
        self.done("cuMemGetInfo", status)?;
        Ok((free.min(total), total))
    }

    pub(super) fn require(&self, bytes: usize) -> Result<()> {
        assert!(bytes >= 1 && self.entered);
        let (free, total) = self.memory()?;
        let refusals = self.meter.refusals();
        let free = if self.meter.admits() { free } else { 0 };
        if bytes.saturating_add(MEMORY_SPARE_BYTES) > free {
            self.meter.starve();
            assert!(self.meter.refusals() > refusals);
            return Err(Error::Device(format!(
                "the cuda device has {free} of {total} bytes free, the device commit needs {bytes}"
            )));
        }
        Ok(())
    }

    pub(super) fn alloc(&self, bytes: usize) -> Result<Scratch<'_>> {
        assert!(bytes >= 1 && self.entered);
        let mut pointer = 0u64;
        let status = if self.meter.admits() {
            unsafe { (self.runtime.api.memory_alloc)(&mut pointer, bytes) }
        } else {
            STATUS_OUT_OF_MEMORY
        };
        if status == STATUS_OUT_OF_MEMORY {
            self.meter.starve();
            return Err(Error::Device(format!("the cuda device has no {bytes} bytes of memory")));
        }
        self.done("cuMemAlloc", status)?;
        if pointer == 0 {
            return Err(Error::Device("cuda allocates a null pointer".into()));
        }
        assert!(status == 0 && pointer != 0);
        Ok(Scratch { session: self, pointer })
    }

    pub(super) fn upload(&self, target: u64, bytes: &[u8]) -> Result<()> {
        assert!(target != 0 && !bytes.is_empty());
        let status = unsafe { (self.runtime.api.copy_in)(target, bytes.as_ptr().cast(), bytes.len()) };
        self.pending.set(false);
        self.done("cuMemcpyHtoD", status)
    }

    pub(super) fn download(&self, source: u64, out: &mut [u8]) -> Result<()> {
        assert!(source != 0 && !out.is_empty());
        let status = unsafe { (self.runtime.api.copy_out)(out.as_mut_ptr().cast(), source, out.len()) };
        self.pending.set(false);
        self.done("cuMemcpyDtoH", status)
    }

    pub(super) fn copy(&self, target: u64, source: u64, bytes: usize) -> Result<()> {
        assert!(target != 0 && source != 0 && bytes >= 1);
        assert!(target.abs_diff(source) >= bytes as u64);
        let status = unsafe { (self.runtime.api.copy_within)(target, source, bytes) };
        self.pending.set(true);
        self.done("cuMemcpyDtoD", status)
    }

    pub(super) fn launch(&self, function: Handle, threads: usize, rows: usize, args: &Args) -> Result<()> {
        assert!(!function.is_null() && (1..=ARGS_MAX).contains(&args.len));
        assert!(threads >= 1 && threads as u64 <= plan::REGION_MAX && (1..=plan::ROWS_MAX).contains(&rows));
        let mut slots = args.slots;
        let mut pointers: [*mut c_void; ARGS_MAX] = [ptr::null_mut(); ARGS_MAX];
        for (pointer, slot) in pointers.iter_mut().zip(slots.iter_mut()) {
            *pointer = ptr::from_mut(slot).cast();
        }
        let grid = (threads.div_ceil(BLOCK_THREADS) as c_uint, rows as c_uint);
        let (block, params) = (BLOCK_THREADS as c_uint, pointers.as_mut_ptr());
        let launch = self.runtime.api.launch;
        let status = if self.meter.loses() {
            STATUS_INJECTED_LOSS
        } else {
            unsafe {
                launch(function, grid.0, grid.1, 1, block, 1, 1, 0, ptr::null_mut(), params, ptr::null_mut())
            }
        };
        self.done("cuLaunchKernel", status)?;
        self.pending.set(true);
        self.meter.complete()
    }

    pub(super) fn load(&self, image: &[u8], names: Vec<String>) -> Built {
        assert!(!names.is_empty() && names.iter().all(|name| !name.is_empty()));
        if image.is_empty() || image.len() > IMAGE_BYTES_MAX {
            return Err(format!("a module image of {} bytes", image.len()));
        }
        let api = &self.runtime.api;
        let mut text = Vec::with_capacity(image.len() + 1);
        text.extend_from_slice(image);
        text.push(0);
        let mut log = vec![0u8; JIT_LOG_BYTES_MAX];
        let mut options = [JIT_ERROR_LOG, JIT_ERROR_LOG_BYTES];
        let mut values = [log.as_mut_ptr().cast::<c_void>(), ptr::without_provenance_mut(JIT_LOG_BYTES_MAX)];
        let mut module: Handle = ptr::null_mut();
        let status = if self.meter.admits() {
            unsafe {
                (api.module_load)(
                    &mut module,
                    text.as_ptr().cast(),
                    options.len() as c_uint,
                    options.as_mut_ptr(),
                    values.as_mut_ptr(),
                )
            }
        } else {
            STATUS_OUT_OF_MEMORY
        };
        if status == STATUS_OUT_OF_MEMORY {
            self.meter.starve();
        }
        if status != 0 || module.is_null() {
            let end = log.iter().position(|&byte| byte == 0).unwrap_or(log.len());
            let report = String::from_utf8_lossy(&log[..end]);
            return Err(format!("cuda loads no module (status {status}): {}", report.trim()));
        }
        assert!(!module.is_null() && text.last() == Some(&0));
        self.functions(module, names)
    }

    fn functions(&self, module: Handle, names: Vec<String>) -> Built {
        assert!(!module.is_null() && !names.is_empty());
        let api = &self.runtime.api;
        let mut functions = Vec::with_capacity(names.len());
        for name in &names {
            let mut function: Handle = ptr::null_mut();
            let status = match CString::new(name.as_str()) {
                Ok(entry) => unsafe { (api.module_function)(&mut function, module, entry.as_ptr()) },
                Err(_) => -1,
            };
            if status != 0 || function.is_null() {
                let unloaded = unsafe { (api.module_unload)(module) };
                return Err(format!(
                    "the cuda module has no {name} entry (status {status}, unload {unloaded})"
                ));
            }
            functions.push(function);
        }
        assert_eq!(functions.len(), names.len());
        Ok(Loaded { module, names, functions })
    }

    pub(super) fn discard(&self, loaded: &Loaded) {
        assert!(!loaded.module.is_null());
        let _ = unsafe { (self.runtime.api.module_unload)(loaded.module) };
    }

    pub(super) fn load_poisoned(&self) -> String {
        assert!(self.entered && !POISON.is_empty());
        let mut text = source(Module::Common);
        let clean_bytes = text.len();
        text.push_str(POISON);
        assert!(text.len() > clean_bytes);
        match self.load(text.as_bytes(), entries(Module::Common)) {
            Ok(loaded) => {
                self.discard(&loaded);
                format!("{POISON_REPORT} builds")
            }
            Err(reason) => format!("{POISON_REPORT}: {reason}"),
        }
    }

    fn module(
        &self,
        slot: &'static OnceLock<Built>,
        module: Module,
    ) -> std::result::Result<&'static Loaded, String> {
        assert!(self.entered && Module::ALL.contains(&module));
        let built = settled(slot, self.meter, || self.load(source(module).as_bytes(), entries(module)));
        let loaded = built.map_err(|reason| format!("the {} ptx module: {reason}", module.name()))?;
        assert!(!loaded.module.is_null() && loaded.names.len() == entries(module).len());
        Ok(loaded)
    }

    pub(super) fn common(&self) -> Result<&'static Loaded> {
        self.module(&self.runtime.common, Module::Common).map_err(Error::Device)
    }

    pub(super) fn field(&self, tier: Tier, words: usize) -> std::result::Result<&'static Loaded, String> {
        self.module(&self.runtime.fields[field_slot(words)][tier.slot()], Module::Field { tier, words })
    }

    pub(super) fn tables(&self) -> Result<u64> {
        let made = || self.make_tables().map_err(|error| error.to_string());
        settled(&self.runtime.tables, self.meter, made).copied().map_err(Error::Device)
    }

    fn make_tables(&self) -> Result<u64> {
        let mut bytes = Vec::with_capacity(TABLES_BYTES);
        for table in plan::point_tables() {
            for entry in table {
                bytes.extend_from_slice(&entry.to_le_bytes());
            }
        }
        assert_eq!(bytes.len(), TABLES_BYTES);
        let buffer = self.alloc(TABLES_BYTES)?;
        self.upload(buffer.pointer(), &bytes)?;
        let pointer = buffer.keep();
        assert!(pointer != 0);
        Ok(pointer)
    }
}
