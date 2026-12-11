use super::api::Handle;
use super::build::{self, Session};
use crate::error::{Error, Result};
use crate::gpu::limits::Class;
use crate::gpu::shaders::{self, Dialect};
use crate::gpu::{Kernel, MERKLE_ROWS_MAX, MERKLE_SKIP_MAX, Meter};
use crate::hash::Digest;
use std::ffi::{CString, c_void};
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};

type Compiled = std::result::Result<Program, String>;

const DEVICE_NAME: u32 = 0x102B;
const DEVICE_HOST_UNIFIED_MEMORY: u32 = 0x1035;
const KERNEL_WORK_GROUP_SIZE: u32 = 0x11B0;
const MEM_READ_WRITE: u64 = 1;
const QUEUE_IN_ORDER: u64 = 0;
const BLOCKING: u32 = 1;
const QUEUED: u32 = 0;
const NAME_BYTES_MAX: usize = 256;
const GROUP_THREADS_MAX: usize = 256;
const THREADS_MAX: usize = 1 << 26;
const PARAMS_INDEX: u32 = 0;
const PARAMS_BYTES_MAX: usize = 128;
const BEST_INDEX: u32 = 1;
const BEST_BYTES: usize = 4;
const PROGRAMS: usize = 5;
const MERKLE_PARAMS_BYTES: usize = 96;
const OUT_OF_RESOURCES: i32 = -5;

static NOT_FOUND: u32 = u32::MAX;
static RUNTIME: OnceLock<Option<Runtime>> = OnceLock::new();

struct Program {
    kernel: Handle,
    group_threads: usize,
}

struct Runtime {
    session: &'static Session,
    name: String,
    class: Class,
    queue: Handle,
    best: Handle,
    programs: [OnceLock<Compiled>; PROGRAMS],
    dispatch: Mutex<()>,
    dead: AtomicBool,
}

unsafe impl Send for Runtime {}
unsafe impl Sync for Runtime {}

pub(in crate::gpu) struct Device {
    runtime: &'static Runtime,
    meter: Meter,
}

pub(super) fn is_lost() -> bool {
    RUNTIME.get().and_then(Option::as_ref).is_some_and(Runtime::is_dead)
}

impl Runtime {
    fn load() -> Option<Self> {
        const { assert!(BEST_BYTES == size_of::<u32>() && PROGRAMS == Kernel::ALL.len()) };
        let session = Session::shared()?;
        let api = &session.api;
        let mut status = 0i32;
        let queue = unsafe {
            (api.create_command_queue)(session.context, session.device, QUEUE_IN_ORDER, &mut status)
        };
        if status != 0 || queue.is_null() {
            return None;
        }
        let best = unsafe {
            (api.create_buffer)(session.context, MEM_READ_WRITE, BEST_BYTES, ptr::null_mut(), &mut status)
        };
        if status != 0 || best.is_null() {
            return None;
        }
        let mut name = [0u8; NAME_BYTES_MAX];
        let name_bytes = build::device_info(api, session.device, DEVICE_NAME, &mut name)?;
        let name = String::from_utf8_lossy(&name[..name_bytes]).trim_end_matches('\0').trim().to_string();
        let mut unified = [0u8; size_of::<u32>()];
        if build::device_info(api, session.device, DEVICE_HOST_UNIFIED_MEMORY, &mut unified)? != unified.len()
        {
            return None;
        }
        let class = if u32::from_ne_bytes(unified) == 0 { Class::Discrete } else { Class::Unified };
        assert!(!queue.is_null() && !best.is_null());
        Some(Self {
            session,
            name,
            class,
            queue,
            best,
            programs: [const { OnceLock::new() }; PROGRAMS],
            dispatch: Mutex::new(()),
            dead: AtomicBool::new(false),
        })
    }

    fn get() -> Option<&'static Self> {
        RUNTIME.get_or_init(Self::load).as_ref()
    }

    fn is_dead(&self) -> bool {
        self.dead.load(Ordering::Relaxed)
    }

    fn done(&self, call: &str, status: i32) -> Result<()> {
        assert!(!call.is_empty());
        if status == 0 {
            return Ok(());
        }
        self.dead.store(true, Ordering::Relaxed);
        assert!(self.is_dead());
        Err(Error::Device(format!("opencl {call} fails with status {status}: the device is lost")))
    }

    fn compile(&self, kernel: Kernel) -> Compiled {
        let session = self.session;
        let name = shaders::function(kernel);
        assert!(!name.is_empty());
        let source = shaders::source(kernel, Dialect::OpenCl);
        let program = session.build(&source).map_err(|reason| format!("the {name} kernel: {reason}"))?;
        let entry = CString::new(name).map_err(|_| format!("the kernel name {name:?} holds a nul byte"))?;
        let mut status = 0i32;
        let handle = unsafe { (session.api.create_kernel)(program, entry.as_ptr(), &mut status) };
        if status != 0 || handle.is_null() {
            let released = session.release(program).err().unwrap_or_default();
            return Err(format!("the opencl program has no {name} kernel (status {status}) {released}"));
        }
        let mut group_threads = 0usize;
        let status = unsafe {
            (session.api.get_kernel_work_group_info)(
                handle,
                session.device,
                KERNEL_WORK_GROUP_SIZE,
                size_of::<usize>(),
                (&raw mut group_threads).cast(),
                ptr::null_mut(),
            )
        };
        if status != 0 || group_threads == 0 {
            return Err(format!("the {name} kernel has empty work groups (status {status})"));
        }
        let group_threads = group_threads.min(GROUP_THREADS_MAX);
        assert!((1..=GROUP_THREADS_MAX).contains(&group_threads));
        Ok(Program { kernel: handle, group_threads })
    }

    fn compile_poisoned(&self, kernel: Kernel) -> String {
        let name = shaders::function(kernel);
        let mut source = shaders::source(kernel, Dialect::OpenCl);
        let clean_bytes = source.len();
        source.push_str(shaders::POISON);
        assert!(!name.is_empty() && source.len() > clean_bytes);
        match self.session.build(&source) {
            Ok(program) => {
                let released = self.session.release(program).err().unwrap_or_default();
                format!("the poisoned {name} kernel builds {released}")
            }
            Err(reason) => format!("the {name} kernel: {reason}"),
        }
    }

    fn launch(
        &self,
        program: &Program,
        params: &[u8],
        (global, local): (usize, usize),
        lost: bool,
    ) -> Result<u32> {
        assert!(!params.is_empty() && params.len() <= PARAMS_BYTES_MAX);
        assert!(local >= 1 && global >= local && global.is_multiple_of(local));
        let api = &self.session.api;
        let unset = (&raw const NOT_FOUND).cast::<c_void>();
        let status = unsafe {
            (api.enqueue_write_buffer)(
                self.queue,
                self.best,
                QUEUED,
                0,
                BEST_BYTES,
                unset,
                0,
                ptr::null(),
                ptr::null_mut(),
            )
        };
        self.done("clEnqueueWriteBuffer", status)?;
        let status = unsafe {
            (api.set_kernel_arg)(program.kernel, PARAMS_INDEX, params.len(), params.as_ptr().cast())
        };
        self.done("clSetKernelArg", status)?;
        let best = (&raw const self.best).cast::<c_void>();
        let status = unsafe { (api.set_kernel_arg)(program.kernel, BEST_INDEX, size_of::<Handle>(), best) };
        self.done("clSetKernelArg", status)?;
        let enqueue = || unsafe {
            (api.enqueue_nd_range_kernel)(
                self.queue,
                program.kernel,
                1,
                ptr::null(),
                &global,
                &local,
                0,
                ptr::null(),
                ptr::null_mut(),
            )
        };
        let status = if lost { OUT_OF_RESOURCES } else { enqueue() };
        self.done("clEnqueueNDRangeKernel", status)?;
        let mut found = NOT_FOUND;
        let status = unsafe {
            (api.enqueue_read_buffer)(
                self.queue,
                self.best,
                BLOCKING,
                0,
                BEST_BYTES,
                (&raw mut found).cast(),
                0,
                ptr::null(),
                ptr::null_mut(),
            )
        };
        self.done("clEnqueueReadBuffer", status)?;
        Ok(found)
    }
}

impl Device {
    pub(in crate::gpu) fn detect() -> Option<Self> {
        let runtime = Runtime::get()?;
        if runtime.is_dead() {
            return None;
        }
        let device = Self { runtime, meter: Meter::new() };
        assert!(device.meter.dispatches() == 0);
        assert!(!device.runtime.queue.is_null() && !device.runtime.best.is_null());
        Some(device)
    }

    pub(in crate::gpu) fn name(&self) -> &str {
        &self.runtime.name
    }

    pub(in crate::gpu) fn backend(&self) -> &'static str {
        "opencl"
    }

    pub(in crate::gpu) fn class(&self) -> Class {
        self.runtime.class
    }

    pub(in crate::gpu) fn meter(&self) -> &Meter {
        &self.meter
    }

    pub(in crate::gpu) fn is_dead(&self) -> bool {
        self.runtime.is_dead()
    }

    pub(in crate::gpu) fn supports_merkle(&self) -> bool {
        false
    }

    pub(in crate::gpu) fn prepare(&self, kernel: Kernel) -> Result<()> {
        self.program(kernel).map(|_| ())
    }

    fn program(&self, kernel: Kernel) -> Result<&'static Program> {
        let runtime = self.runtime;
        if self.meter.poisoned() {
            return Err(Error::Device(runtime.compile_poisoned(kernel)));
        }
        let slot = kernel.slot();
        assert!(slot < PROGRAMS);
        match runtime.programs[slot].get_or_init(|| runtime.compile(kernel)) {
            Ok(program) => {
                assert!((1..=GROUP_THREADS_MAX).contains(&program.group_threads));
                assert!(!program.kernel.is_null());
                Ok(program)
            }
            Err(reason) => Err(Error::Device(reason.clone())),
        }
    }

    pub(in crate::gpu) fn search(
        &self,
        kernel: Kernel,
        params: &[u8],
        threads: usize,
    ) -> Result<Option<u32>> {
        assert!(!params.is_empty() && params.len() <= PARAMS_BYTES_MAX);
        assert!((1..=THREADS_MAX).contains(&threads));
        self.meter.alive()?;
        let runtime = self.runtime;
        if runtime.is_dead() {
            return Err(Error::Device("the opencl device is lost".into()));
        }
        let program = self.program(kernel)?;
        let local = threads.min(program.group_threads);
        let global = threads.div_ceil(local) * local;
        let _dispatch = runtime.dispatch.lock().unwrap_or_else(PoisonError::into_inner);
        let found = runtime.launch(program, params, (global, local), self.meter.loses())?;
        self.meter.complete()?;
        Ok((found != NOT_FOUND).then_some(found))
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::gpu) fn merkle_blocks(
        &self,
        kernel: Kernel,
        _params_template: &[u8; MERKLE_PARAMS_BYTES],
        rows: &[(*const u8, usize)],
        _start: usize,
        elem_bytes: usize,
        skip_levels: usize,
        _out: &mut [Digest],
    ) -> Result<()> {
        assert!(!rows.is_empty() && rows.len() <= MERKLE_ROWS_MAX);
        assert!(skip_levels <= MERKLE_SKIP_MAX && (elem_bytes == 16 || elem_bytes == 32));
        self.meter.alive()?;
        let name = shaders::function(kernel);
        Err(Error::Device(format!("the opencl backend has no pipeline for the {name} kernel")))
    }
}
