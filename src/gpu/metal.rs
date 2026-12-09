use super::{PowKernel, shaders};
use crate::error::{Error, Result};
use std::ffi::{CStr, c_char, c_int, c_void};
use std::mem::transmute;
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};

type Id = *mut c_void;
type Sel = *mut c_void;
type Compiled = std::result::Result<Pipeline, String>;

const RTLD_NOW: c_int = 2;
const OBJC: &CStr = c"/usr/lib/libobjc.A.dylib";
const METAL: &CStr = c"/System/Library/Frameworks/Metal.framework/Metal";
const FRAMEWORKS: [&CStr; 4] = [
    OBJC,
    c"/System/Library/Frameworks/Foundation.framework/Foundation",
    c"/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics",
    METAL,
];
const COMMAND_STATUS_COMPLETED: usize = 4;
const STRING_ENCODING_UTF8: usize = 4;
const STORAGE_MODE_SHARED: usize = 0;
const GROUP_THREADS_MAX: usize = 1024;
const PARAMS_INDEX: usize = 0;
const PARAMS_BYTES_MAX: usize = 4096;
const BEST_INDEX: usize = 1;
const BEST_BYTES: usize = 4;
const THREADS_MAX: usize = 1 << 26;
const NOT_FOUND: u32 = u32::MAX;
const PIPELINES: usize = 2;

unsafe extern "C" {
    fn dlopen(path: *const c_char, mode: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MtlSize {
    width: usize,
    height: usize,
    depth: usize,
}

struct Runtime {
    class: unsafe extern "C" fn(*const c_char) -> Id,
    selector: unsafe extern "C" fn(*const c_char) -> Sel,
    send: unsafe extern "C" fn(),
    pool_push: unsafe extern "C" fn() -> *mut c_void,
    pool_pop: unsafe extern "C" fn(*mut c_void),
    default_device: unsafe extern "C" fn() -> Id,
}

static RUNTIME: OnceLock<Option<Runtime>> = OnceLock::new();

fn symbol(handle: *mut c_void, name: &CStr) -> Option<*mut c_void> {
    assert!(!handle.is_null());
    assert!(!name.is_empty());
    let address = unsafe { dlsym(handle, name.as_ptr()) };
    (!address.is_null()).then_some(address)
}

impl Runtime {
    fn load() -> Option<Self> {
        assert!(FRAMEWORKS[0] == OBJC && FRAMEWORKS[FRAMEWORKS.len() - 1] == METAL);
        let mut handles = [ptr::null_mut(); FRAMEWORKS.len()];
        for (slot, framework) in handles.iter_mut().zip(FRAMEWORKS) {
            let handle = unsafe { dlopen(framework.as_ptr(), RTLD_NOW) };
            if handle.is_null() {
                return None;
            }
            *slot = handle;
        }
        let objc = handles[0];
        let metal = handles[handles.len() - 1];
        let class = symbol(objc, c"objc_getClass")?;
        let selector = symbol(objc, c"sel_registerName")?;
        let send = symbol(objc, c"objc_msgSend")?;
        let pool_push = symbol(objc, c"objc_autoreleasePoolPush")?;
        let pool_pop = symbol(objc, c"objc_autoreleasePoolPop")?;
        let default_device = symbol(metal, c"MTLCreateSystemDefaultDevice")?;
        unsafe {
            Some(Self {
                class: transmute::<*mut c_void, unsafe extern "C" fn(*const c_char) -> Id>(class),
                selector: transmute::<*mut c_void, unsafe extern "C" fn(*const c_char) -> Sel>(selector),
                send: transmute::<*mut c_void, unsafe extern "C" fn()>(send),
                pool_push: transmute::<*mut c_void, unsafe extern "C" fn() -> *mut c_void>(pool_push),
                pool_pop: transmute::<*mut c_void, unsafe extern "C" fn(*mut c_void)>(pool_pop),
                default_device: transmute::<*mut c_void, unsafe extern "C" fn() -> Id>(default_device),
            })
        }
    }

    fn get() -> Option<&'static Self> {
        RUNTIME.get_or_init(Self::load).as_ref()
    }

    fn pool(&'static self) -> Pool {
        Pool { runtime: self, pool: unsafe { (self.pool_push)() } }
    }

    fn owned(&'static self, object: Id) -> Option<Owned> {
        if object.is_null() {
            return None;
        }
        Some(Owned { runtime: self, object })
    }
}

macro_rules! msg {
    ($runtime:expr, $ret:ty, $obj:expr, $sel:literal $(, $arg:expr => $ty:ty)* $(,)?) => {{
        let runtime: &Runtime = $runtime;
        let send = transmute::<unsafe extern "C" fn(), unsafe extern "C" fn(Id, Sel $(, $ty)*) -> $ret>(runtime.send);
        send($obj, (runtime.selector)($sel.as_ptr()) $(, $arg)*)
    }};
}

struct Pool {
    runtime: &'static Runtime,
    pool: *mut c_void,
}

impl Drop for Pool {
    fn drop(&mut self) {
        unsafe { (self.runtime.pool_pop)(self.pool) }
    }
}

struct Owned {
    runtime: &'static Runtime,
    object: Id,
}

impl Drop for Owned {
    fn drop(&mut self) {
        assert!(!self.object.is_null());
        unsafe { msg!(self.runtime, (), self.object, c"release") }
    }
}

unsafe fn text(runtime: &Runtime, string: Id) -> String {
    if string.is_null() {
        return String::new();
    }
    let bytes = unsafe { msg!(runtime, *const c_char, string, c"UTF8String") };
    if bytes.is_null() {
        return String::new();
    }
    unsafe { CStr::from_ptr(bytes) }.to_string_lossy().into_owned()
}

unsafe fn describe(runtime: &Runtime, error: Id) -> String {
    if error.is_null() {
        return String::new();
    }
    unsafe { text(runtime, msg!(runtime, Id, error, c"localizedDescription")) }
}

fn ns_string(runtime: &'static Runtime, value: &str) -> Option<Owned> {
    assert!(!value.is_empty());
    let string = unsafe {
        let class = (runtime.class)(c"NSString".as_ptr());
        if class.is_null() {
            return None;
        }
        let empty = msg!(runtime, Id, class, c"alloc");
        if empty.is_null() {
            return None;
        }
        msg!(
            runtime,
            Id,
            empty,
            c"initWithBytes:length:encoding:",
            value.as_ptr().cast::<c_void>() => *const c_void,
            value.len() => usize,
            STRING_ENCODING_UTF8 => usize,
        )
    };
    runtime.owned(string)
}

struct Pipeline {
    state: Owned,
    group_threads: usize,
}

pub(super) struct Device {
    runtime: &'static Runtime,
    name: String,
    pipelines: [OnceLock<Compiled>; PIPELINES],
    dispatch: Mutex<()>,
    dispatches: AtomicU64,
    best_contents: *mut u32,
    best: Owned,
    queue: Owned,
    device: Owned,
}

unsafe impl Send for Device {}
unsafe impl Sync for Device {}

impl Device {
    pub(super) fn detect() -> Option<Self> {
        const { assert!(BEST_BYTES == size_of::<u32>()) };
        let runtime = Runtime::get()?;
        assert!(runtime.owned(ptr::null_mut()).is_none());
        let _pool = runtime.pool();
        let device = runtime.owned(unsafe { (runtime.default_device)() })?;
        let queue = runtime.owned(unsafe { msg!(runtime, Id, device.object, c"newCommandQueue") })?;
        let best = runtime.owned(unsafe {
            msg!(
                runtime,
                Id,
                device.object,
                c"newBufferWithLength:options:",
                BEST_BYTES => usize,
                STORAGE_MODE_SHARED => usize,
            )
        })?;
        let best_contents = unsafe { msg!(runtime, *mut c_void, best.object, c"contents") }.cast::<u32>();
        if best_contents.is_null() || !best_contents.is_aligned() {
            return None;
        }
        let name = unsafe { text(runtime, msg!(runtime, Id, device.object, c"name")) };
        Some(Self {
            runtime,
            name,
            pipelines: [const { OnceLock::new() }; PIPELINES],
            dispatch: Mutex::new(()),
            dispatches: AtomicU64::new(0),
            best_contents,
            best,
            queue,
            device,
        })
    }

    pub(super) fn name(&self) -> &str {
        &self.name
    }

    pub(super) fn dispatches(&self) -> u64 {
        self.dispatches.load(Ordering::Relaxed)
    }

    fn library(&self, kernel: PowKernel) -> std::result::Result<Owned, String> {
        let runtime = self.runtime;
        let source = shaders::source(kernel);
        assert!(!source.is_empty());
        let source = ns_string(runtime, &source).ok_or("metal gave no string for the shader")?;
        let mut error: Id = ptr::null_mut();
        let library = unsafe {
            msg!(
                runtime,
                Id,
                self.device.object,
                c"newLibraryWithSource:options:error:",
                source.object => Id,
                ptr::null_mut() => Id,
                &mut error => *mut Id,
            )
        };
        runtime.owned(library).ok_or_else(|| {
            let reason = unsafe { describe(runtime, error) };
            format!("metal rejects the {} shader: {reason}", shaders::function(kernel))
        })
    }

    fn compile(&self, kernel: PowKernel) -> Compiled {
        let runtime = self.runtime;
        let _pool = runtime.pool();
        let function_name = shaders::function(kernel);
        assert!(!function_name.is_empty());
        let library = self.library(kernel)?;
        let name = ns_string(runtime, function_name).ok_or("metal gave no string for the kernel name")?;
        let function =
            unsafe { msg!(runtime, Id, library.object, c"newFunctionWithName:", name.object => Id) };
        let function = runtime
            .owned(function)
            .ok_or_else(|| format!("the metal library has no {function_name} kernel"))?;
        let mut error: Id = ptr::null_mut();
        let state = unsafe {
            msg!(
                runtime,
                Id,
                self.device.object,
                c"newComputePipelineStateWithFunction:error:",
                function.object => Id,
                &mut error => *mut Id,
            )
        };
        let state = runtime.owned(state).ok_or_else(|| {
            let reason = unsafe { describe(runtime, error) };
            format!("metal builds no {function_name} pipeline: {reason}")
        })?;
        let group_threads = unsafe { msg!(runtime, usize, state.object, c"maxTotalThreadsPerThreadgroup") }
            .min(GROUP_THREADS_MAX);
        if group_threads == 0 {
            return Err(format!("the {function_name} pipeline has empty thread groups"));
        }
        assert!(group_threads <= GROUP_THREADS_MAX);
        Ok(Pipeline { state, group_threads })
    }

    fn pipeline(&self, kernel: PowKernel) -> Result<&Pipeline> {
        let slot = match kernel {
            PowKernel::Blake3 => 0,
            PowKernel::Keccak256 => 1,
        };
        match self.pipelines[slot].get_or_init(|| self.compile(kernel)) {
            Ok(pipeline) => {
                assert!((1..=GROUP_THREADS_MAX).contains(&pipeline.group_threads));
                assert!(!pipeline.state.object.is_null());
                Ok(pipeline)
            }
            Err(reason) => Err(Error::Device(reason.clone())),
        }
    }

    pub(super) fn search(&self, kernel: PowKernel, params: &[u8], threads: usize) -> Result<Option<u32>> {
        assert!(!params.is_empty() && params.len() <= PARAMS_BYTES_MAX);
        assert!((1..=THREADS_MAX).contains(&threads));
        let runtime = self.runtime;
        let pipeline = self.pipeline(kernel)?;
        let group_threads = threads.min(pipeline.group_threads);
        let groups = MtlSize { width: threads.div_ceil(group_threads), height: 1, depth: 1 };
        let group = MtlSize { width: group_threads, height: 1, depth: 1 };
        let _dispatch = self.dispatch.lock().unwrap_or_else(PoisonError::into_inner);
        let _pool = runtime.pool();
        let command = unsafe { msg!(runtime, Id, self.queue.object, c"commandBuffer") };
        if command.is_null() {
            return Err(Error::Device("metal gave no command buffer".into()));
        }
        let encoder = unsafe { msg!(runtime, Id, command, c"computeCommandEncoder") };
        if encoder.is_null() {
            return Err(Error::Device("metal gave no compute command encoder".into()));
        }
        let status = unsafe {
            self.best_contents.write_volatile(NOT_FOUND);
            msg!(runtime, (), encoder, c"setComputePipelineState:", pipeline.state.object => Id);
            msg!(
                runtime,
                (),
                encoder,
                c"setBytes:length:atIndex:",
                params.as_ptr().cast::<c_void>() => *const c_void,
                params.len() => usize,
                PARAMS_INDEX => usize,
            );
            msg!(
                runtime,
                (),
                encoder,
                c"setBuffer:offset:atIndex:",
                self.best.object => Id,
                0usize => usize,
                BEST_INDEX => usize,
            );
            msg!(
                runtime,
                (),
                encoder,
                c"dispatchThreadgroups:threadsPerThreadgroup:",
                groups => MtlSize,
                group => MtlSize,
            );
            msg!(runtime, (), encoder, c"endEncoding");
            msg!(runtime, (), command, c"commit");
            msg!(runtime, (), command, c"waitUntilCompleted");
            msg!(runtime, usize, command, c"status")
        };
        if status != COMMAND_STATUS_COMPLETED {
            let reason = unsafe { describe(runtime, msg!(runtime, Id, command, c"error")) };
            return Err(Error::Device(format!("the metal command ended with status {status}: {reason}")));
        }
        let best = unsafe { self.best_contents.read_volatile() };
        self.dispatches.fetch_add(1, Ordering::Relaxed);
        Ok((best != NOT_FOUND).then_some(best))
    }
}
