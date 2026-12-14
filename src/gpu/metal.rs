use super::limits::Class;
use super::{Kernel, MERKLE_ROWS_MAX, MERKLE_SKIP_MAX, Meter, shaders};
use crate::error::{Error, Result};
use crate::hash::Digest;
use crate::parallel;
use std::ffi::{CStr, c_char, c_int, c_void};
use std::mem::{self, transmute};
use std::ptr;
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};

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
const RESOURCE_USAGE_READ: usize = 1;
const GROUP_THREADS_MAX: usize = 1024;
const PARAMS_INDEX: usize = 0;
const PARAMS_BYTES_MAX: usize = 4096;
const BEST_INDEX: usize = 1;
const ROW_ADDRS_INDEX: usize = 1;
const OUT_DIGESTS_INDEX: usize = 2;
const BEST_BYTES: usize = 4;
const THREADS_MAX: usize = 1 << 26;
const NOT_FOUND: u32 = u32::MAX;
const PIPELINES: usize = 5;
const COPY_PARALLEL_BYTES_MIN: usize = 256 << 10;
const MERKLE_PARAMS_BYTES: usize = 96;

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

struct SharedBuffer {
    buffer: Owned,
    contents: *mut u8,
    cap_bytes: usize,
    gpu_addr: u64,
}

#[derive(Default)]
struct MerkleSlot {
    staging: Option<SharedBuffer>,
    out: Option<SharedBuffer>,
}

#[derive(Default)]
struct Workspace {
    slots: [MerkleSlot; 2],
}

struct InFlight {
    command: Owned,
    slot: usize,
    done: usize,
    blocks: usize,
    completed: bool,
}

impl Drop for InFlight {
    fn drop(&mut self) {
        if !self.completed {
            unsafe { msg!(self.command.runtime, (), self.command.object, c"waitUntilCompleted") }
        }
    }
}

struct Held<'a> {
    workspace: MutexGuard<'a, Workspace>,
    _bar: parallel::Bar,
}

struct Lease<'a> {
    device: &'a Device,
    inflight: Option<InFlight>,
    workspace: Workspace,
}

impl Drop for Lease<'_> {
    fn drop(&mut self) {
        drop(self.inflight.take());
        assert!(self.inflight.is_none());
        let spare = self.device.shelve(mem::take(&mut self.workspace));
        drop(spare);
    }
}

fn keep_larger(kept: &mut Option<SharedBuffer>, back: &mut Option<SharedBuffer>) {
    let cap_bytes = |slot: &Option<SharedBuffer>| slot.as_ref().map_or(0, |buf| buf.cap_bytes);
    let (kept_bytes, back_bytes) = (cap_bytes(kept), cap_bytes(back));
    if back_bytes > kept_bytes {
        mem::swap(kept, back);
    }
    assert!(cap_bytes(kept) == kept_bytes.max(back_bytes));
    assert!(cap_bytes(back) == kept_bytes.min(back_bytes));
}

struct RowSources<'a>(&'a [(*const u8, usize)]);

unsafe impl Sync for RowSources<'_> {}

pub(super) struct Device {
    runtime: &'static Runtime,
    name: String,
    has_gpu_address: bool,
    pipelines: [OnceLock<Compiled>; PIPELINES],
    dispatch: Mutex<Workspace>,
    meter: Meter,
    best_contents: *mut u32,
    best: Owned,
    queue: Owned,
    device: Owned,
}

unsafe impl Send for Device {}
unsafe impl Sync for Device {}

fn patch_merkle_params(
    template: &[u8; MERKLE_PARAMS_BYTES],
    start_col: u64,
    num_blocks: u32,
) -> [u8; MERKLE_PARAMS_BYTES] {
    assert!(num_blocks >= 1);
    let mut params = *template;
    params[64..72].copy_from_slice(&start_col.to_le_bytes());
    params[80..84].copy_from_slice(&num_blocks.to_le_bytes());
    params
}

fn stage_rows(
    rows: &[(*const u8, usize)],
    src_off: usize,
    chunk_row_bytes: usize,
    staging_ptr: *mut u8,
    staging_addr: u64,
    row_addrs: &mut [u64],
) {
    assert!(!rows.is_empty() && rows.len() == row_addrs.len());
    assert!(chunk_row_bytes > 0 && !staging_ptr.is_null());
    let total_bytes = rows.len() * chunk_row_bytes;
    let dst_all = unsafe { std::slice::from_raw_parts_mut(staging_ptr, total_bytes) };
    let sources = RowSources(rows);
    let sources_ref = &sources;
    parallel::for_each_piece_mut(dst_all, COPY_PARALLEL_BYTES_MIN, |byte_start, dst| {
        let row_list = sources_ref.0;
        let mut pos = byte_start;
        let mut written = 0usize;
        for _ in 0..=row_list.len() {
            if written >= dst.len() {
                break;
            }
            let row = pos / chunk_row_bytes;
            let row_off = pos % chunk_row_bytes;
            let take = (chunk_row_bytes - row_off).min(dst.len() - written);
            let (row_ptr, row_len_bytes) = row_list[row];
            assert!(src_off + row_off + take <= row_len_bytes);
            unsafe {
                ptr::copy_nonoverlapping(row_ptr.add(src_off + row_off), dst.as_mut_ptr().add(written), take);
            }
            pos += take;
            written += take;
        }
        assert_eq!(written, dst.len());
    });
    for (r, addr) in row_addrs.iter_mut().enumerate() {
        *addr = staging_addr + (r * chunk_row_bytes) as u64;
    }
}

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
        let has_gpu_address = unsafe {
            let sel = (runtime.selector)(c"gpuAddress".as_ptr());
            msg!(runtime, u8, best.object, c"respondsToSelector:", sel => Sel) != 0
        };
        let name = unsafe { text(runtime, msg!(runtime, Id, device.object, c"name")) };
        Some(Self {
            runtime,
            name,
            has_gpu_address,
            pipelines: [const { OnceLock::new() }; PIPELINES],
            dispatch: Mutex::new(Workspace::default()),
            meter: Meter::new(),
            best_contents,
            best,
            queue,
            device,
        })
    }

    pub(super) fn name(&self) -> &str {
        &self.name
    }

    pub(super) fn backend(&self) -> &'static str {
        "metal"
    }

    pub(super) fn class(&self) -> Class {
        Class::Unified
    }

    pub(super) fn meter(&self) -> &Meter {
        &self.meter
    }

    pub(super) fn is_dead(&self) -> bool {
        false
    }

    pub(super) fn supports_merkle(&self) -> bool {
        self.has_gpu_address
    }

    pub(super) fn prepare(&self, kernel: Kernel) -> Result<()> {
        self.pipeline(kernel).map(|_| ())
    }

    fn library(&self, kernel: Kernel, suffix: &str) -> std::result::Result<Owned, String> {
        let runtime = self.runtime;
        let source = shaders::source(kernel, shaders::Dialect::Metal) + suffix;
        assert!(!source.is_empty() && source.ends_with(suffix));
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

    fn compile(&self, kernel: Kernel, suffix: &str) -> Compiled {
        let runtime = self.runtime;
        let _pool = runtime.pool();
        let function_name = shaders::function(kernel);
        assert!(!function_name.is_empty());
        let library = self.library(kernel, suffix)?;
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

    fn pipeline(&self, kernel: Kernel) -> Result<&Pipeline> {
        let slot = kernel.slot();
        assert!(slot < PIPELINES);
        if self.meter.poisoned() {
            let reason = match self.compile(kernel, shaders::POISON) {
                Ok(_) => "the poisoned kernel builds".to_string(),
                Err(reason) => reason,
            };
            assert!(!reason.is_empty());
            return Err(Error::Device(reason));
        }
        let compiled = self.pipelines[slot].get_or_init(|| {
            let _bar = parallel::bar();
            self.compile(kernel, "")
        });
        match compiled {
            Ok(pipeline) => {
                assert!((1..=GROUP_THREADS_MAX).contains(&pipeline.group_threads));
                assert!(!pipeline.state.object.is_null());
                Ok(pipeline)
            }
            Err(reason) => Err(Error::Device(reason.clone())),
        }
    }

    fn hold(&self) -> Held<'_> {
        let bar = parallel::bar();
        let workspace = self.dispatch.lock().unwrap_or_else(PoisonError::into_inner);
        assert!(parallel::is_barred());
        Held { workspace, _bar: bar }
    }

    fn lease(&self) -> Lease<'_> {
        let workspace = mem::take(&mut *self.hold().workspace);
        Lease { device: self, inflight: None, workspace }
    }

    fn shelve(&self, mut back: Workspace) -> Workspace {
        let mut held = self.hold();
        for (kept, mine) in held.workspace.slots.iter_mut().zip(back.slots.iter_mut()) {
            keep_larger(&mut kept.staging, &mut mine.staging);
            keep_larger(&mut kept.out, &mut mine.out);
        }
        drop(held);
        back
    }

    pub(super) fn search(&self, kernel: Kernel, params: &[u8], threads: usize) -> Result<Option<u32>> {
        assert!(!params.is_empty() && params.len() <= PARAMS_BYTES_MAX);
        assert!((1..=THREADS_MAX).contains(&threads));
        self.meter.alive()?;
        if self.meter.loses() {
            self.meter.retire();
            return Err(Error::Device("an injected fault loses the metal device".into()));
        }
        let runtime = self.runtime;
        let pipeline = self.pipeline(kernel)?;
        let group_threads = threads.min(pipeline.group_threads);
        let groups = MtlSize { width: threads.div_ceil(group_threads), height: 1, depth: 1 };
        let group = MtlSize { width: group_threads, height: 1, depth: 1 };
        let _held = self.hold();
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
        self.meter.complete()?;
        Ok((best != NOT_FOUND).then_some(best))
    }

    fn buffer<'a>(
        &self,
        slot: &'a mut Option<SharedBuffer>,
        need_bytes: usize,
        need_addr: bool,
    ) -> Result<&'a SharedBuffer> {
        assert!(need_bytes > 0);
        let runtime = self.runtime;
        if slot.as_ref().is_none_or(|buf| buf.cap_bytes < need_bytes) {
            let cap_bytes = need_bytes.next_power_of_two().max(4096);
            let raw = unsafe {
                msg!(
                    runtime,
                    Id,
                    self.device.object,
                    c"newBufferWithLength:options:",
                    cap_bytes => usize,
                    STORAGE_MODE_SHARED => usize,
                )
            };
            let buffer =
                runtime.owned(raw).ok_or_else(|| Error::Device("metal gave no shared buffer".into()))?;
            let contents = unsafe { msg!(runtime, *mut c_void, buffer.object, c"contents") }.cast::<u8>();
            if contents.is_null() {
                return Err(Error::Device("metal gave a null buffer mapping".into()));
            }
            let gpu_addr =
                if need_addr { unsafe { msg!(runtime, u64, buffer.object, c"gpuAddress") } } else { 0 };
            *slot = Some(SharedBuffer { buffer, contents, cap_bytes, gpu_addr });
            self.meter.makes_buffer();
        }
        let buf = slot.as_ref().expect("buffer allocated");
        assert!(buf.cap_bytes >= need_bytes && !buf.contents.is_null());
        Ok(buf)
    }

    #[allow(clippy::too_many_arguments)]
    fn submit_merkle(
        &self,
        pipeline: &Pipeline,
        params: &[u8; MERKLE_PARAMS_BYTES],
        row_addrs: &[u64],
        staging_obj: Id,
        out_buf: &SharedBuffer,
        slot: usize,
        done: usize,
        blocks: usize,
        block_size: usize,
    ) -> Result<InFlight> {
        assert!(!row_addrs.is_empty() && row_addrs.len() <= MERKLE_ROWS_MAX);
        assert!(blocks >= 1 && block_size.is_power_of_two() && block_size <= 32);
        let runtime = self.runtime;
        let max_tg = (pipeline.group_threads.min(shaders::MERKLE_GROUP_THREADS) / block_size) * block_size;
        if max_tg < block_size {
            return Err(Error::Device("the metal merkle pipeline threadgroup is too small".into()));
        }
        let total_threads = blocks * block_size;
        let group_threads = total_threads.min(max_tg);
        let groups = MtlSize { width: total_threads.div_ceil(group_threads), height: 1, depth: 1 };
        let group = MtlSize { width: group_threads, height: 1, depth: 1 };
        let _pool = runtime.pool();
        let command_raw = unsafe { msg!(runtime, Id, self.queue.object, c"commandBuffer") };
        if command_raw.is_null() {
            return Err(Error::Device("metal gave no command buffer".into()));
        }
        let command = runtime
            .owned(unsafe { msg!(runtime, Id, command_raw, c"retain") })
            .ok_or_else(|| Error::Device("metal failed to retain command buffer".into()))?;
        let encoder = unsafe { msg!(runtime, Id, command.object, c"computeCommandEncoder") };
        if encoder.is_null() {
            return Err(Error::Device("metal gave no compute command encoder".into()));
        }
        let addrs_bytes = size_of_val(row_addrs);
        assert!(addrs_bytes <= PARAMS_BYTES_MAX);
        unsafe {
            msg!(runtime, (), encoder, c"setComputePipelineState:", pipeline.state.object => Id);
            msg!(runtime, (), encoder, c"setBytes:length:atIndex:", params.as_ptr().cast::<c_void>() => *const c_void, params.len() => usize, PARAMS_INDEX => usize);
            msg!(runtime, (), encoder, c"setBytes:length:atIndex:", row_addrs.as_ptr().cast::<c_void>() => *const c_void, addrs_bytes => usize, ROW_ADDRS_INDEX => usize);
            msg!(runtime, (), encoder, c"setBuffer:offset:atIndex:", out_buf.buffer.object => Id, 0usize => usize, OUT_DIGESTS_INDEX => usize);
            msg!(runtime, (), encoder, c"useResource:usage:", staging_obj => Id, RESOURCE_USAGE_READ => usize);
            msg!(runtime, (), encoder, c"dispatchThreadgroups:threadsPerThreadgroup:", groups => MtlSize, group => MtlSize);
            msg!(runtime, (), encoder, c"endEncoding");
            msg!(runtime, (), command.object, c"commit");
        }
        Ok(InFlight { command, slot, done, blocks, completed: false })
    }

    fn finish_merkle(&self, mut inflight: InFlight, workspace: &Workspace, out: &mut [Digest]) -> Result<()> {
        assert!(inflight.slot < workspace.slots.len());
        assert!(inflight.done + inflight.blocks <= out.len());
        let runtime = self.runtime;
        let _pool = runtime.pool();
        let status = unsafe {
            msg!(runtime, (), inflight.command.object, c"waitUntilCompleted");
            msg!(runtime, usize, inflight.command.object, c"status")
        };
        inflight.completed = true;
        if status != COMMAND_STATUS_COMPLETED {
            let reason = unsafe { describe(runtime, msg!(runtime, Id, inflight.command.object, c"error")) };
            return Err(Error::Device(format!(
                "the metal merkle command ended with status {status}: {reason}"
            )));
        }
        let out_buf =
            workspace.slots[inflight.slot].out.as_ref().expect("in-flight slot has an output buffer");
        let out_bytes = inflight.blocks * size_of::<Digest>();
        assert!(out_bytes <= out_buf.cap_bytes);
        unsafe {
            ptr::copy_nonoverlapping(
                out_buf.contents,
                out[inflight.done..].as_mut_ptr().cast::<u8>(),
                out_bytes,
            );
        }
        self.meter.complete()?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn stage_and_submit_chunk(
        &self,
        pipeline: &Pipeline,
        slot: &mut MerkleSlot,
        slot_idx: usize,
        params_template: &[u8; MERKLE_PARAMS_BYTES],
        rows: &[(*const u8, usize)],
        row_addrs: &mut [u64],
        start: usize,
        done: usize,
        chunk_blocks: usize,
        block_size: usize,
        elem_bytes: usize,
    ) -> Result<InFlight> {
        assert!(chunk_blocks >= 1 && rows.len() == row_addrs.len());
        assert!(slot_idx < 2 && block_size.is_power_of_two());
        let chunk_row_bytes = chunk_blocks * block_size * elem_bytes;
        let staging_bytes = rows.len() * chunk_row_bytes;
        let out_bytes = chunk_blocks * size_of::<Digest>();
        let col_start = start + done * block_size;
        let (staging_ptr, staging_addr, staging_obj) = {
            let s = self.buffer(&mut slot.staging, staging_bytes, true)?;
            (s.contents, s.gpu_addr, s.buffer.object)
        };
        stage_rows(rows, col_start * elem_bytes, chunk_row_bytes, staging_ptr, staging_addr, row_addrs);
        let out_buf = self.buffer(&mut slot.out, out_bytes, false)?;
        let params = patch_merkle_params(params_template, col_start as u64, chunk_blocks as u32);
        self.submit_merkle(
            pipeline,
            &params,
            row_addrs,
            staging_obj,
            out_buf,
            slot_idx,
            done,
            chunk_blocks,
            block_size,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn merkle_blocks(
        &self,
        kernel: Kernel,
        params_template: &[u8; MERKLE_PARAMS_BYTES],
        rows: &[(*const u8, usize)],
        start: usize,
        elem_bytes: usize,
        skip_levels: usize,
        out: &mut [Digest],
    ) -> Result<()> {
        assert!(!rows.is_empty() && rows.len() <= MERKLE_ROWS_MAX);
        assert!(skip_levels <= MERKLE_SKIP_MAX && (elem_bytes == 16 || elem_bytes == 32));
        self.meter.alive()?;
        if !self.has_gpu_address {
            return Err(Error::Device("metal gpuAddress is not supported on this system".into()));
        }
        if out.is_empty() {
            return Ok(());
        }
        let block_size = 1usize << skip_levels;
        let pipeline = self.pipeline(kernel)?;
        let blocks_per_chunk = super::merkle_chunk_blocks(out.len(), rows.len(), elem_bytes, skip_levels);
        let steps = out.len().div_ceil(blocks_per_chunk);
        let mut row_addrs = vec![0u64; rows.len()];
        let mut lease = self.lease();
        let mut done = 0usize;
        for step in 0..steps {
            let slot_idx = step & 1;
            let chunk_blocks = (out.len() - done).min(blocks_per_chunk);
            let next = self.stage_and_submit_chunk(
                pipeline,
                &mut lease.workspace.slots[slot_idx],
                slot_idx,
                params_template,
                rows,
                &mut row_addrs,
                start,
                done,
                chunk_blocks,
                block_size,
                elem_bytes,
            )?;
            if let Some(prev) = lease.inflight.replace(next) {
                self.finish_merkle(prev, &lease.workspace, out)?;
            }
            done += chunk_blocks;
        }
        assert_eq!(done, out.len());
        if let Some(last) = lease.inflight.take() {
            self.finish_merkle(last, &lease.workspace, out)?;
        }
        Ok(())
    }
}
