use std::ffi::{CStr, c_char, c_int, c_void};
use std::mem::transmute;
use std::ptr;

pub(super) type Handle = *mut c_void;
type Table = *const *mut c_void;

const RTLD_NOW: c_int = 2;
#[cfg(target_os = "macos")]
const LIBRARY: &CStr = c"/System/Library/Frameworks/OpenCL.framework/OpenCL";
#[cfg(not(target_os = "macos"))]
const LIBRARY: &CStr = c"libnvidia-opencl.so.1";
#[cfg(not(target_os = "macos"))]
const EXTENSION_LOOKUP: &CStr = c"clGetExtensionFunctionAddress";
#[cfg(not(target_os = "macos"))]
const ICD_PLATFORM_IDS: &CStr = c"clIcdGetPlatformIDsKHR";
#[cfg(not(target_os = "macos"))]
const PLATFORM_IDS_SLOT: usize = 0;
#[cfg(not(target_os = "macos"))]
const SLOTS_MAX: usize = 60;
pub(super) const PLATFORMS_MAX: usize = 8;
const PLATFORM_VERSION: u32 = 0x0901;
const VERSION_PREFIX: &[u8] = b"OpenCL ";
const VERSION_BYTES_MAX: usize = 256;

unsafe extern "C" {
    fn dlopen(path: *const c_char, mode: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

macro_rules! api {
    ($( $field:ident, $symbol:literal, $slot:literal, fn($($arg:ty),*) -> $ret:ty; )*) => {
        #[derive(Clone, Copy)]
        #[cfg_attr(target_os = "macos", allow(dead_code))]
        pub(super) struct Api {
            $( pub(super) $field: unsafe extern "C" fn($($arg),*) -> $ret, )*
        }

        impl Api {
            fn resolve(resolver: &dyn Fn(&CStr, usize) -> *mut c_void) -> Option<Self> {
                Some(Self {
                    $( $field: {
                        let address = resolver($symbol, $slot);
                        if address.is_null() {
                            return None;
                        }
                        unsafe { transmute::<*mut c_void, unsafe extern "C" fn($($arg),*) -> $ret>(address) }
                    }, )*
                })
            }
        }
    };
}

api! {
    get_platform_ids, c"clGetPlatformIDs", 0, fn(u32, *mut Handle, *mut u32) -> i32;
    get_platform_info, c"clGetPlatformInfo", 1, fn(Handle, u32, usize, *mut c_void, *mut usize) -> i32;
    get_device_ids, c"clGetDeviceIDs", 2, fn(Handle, u64, u32, *mut Handle, *mut u32) -> i32;
    get_device_info, c"clGetDeviceInfo", 3, fn(Handle, u32, usize, *mut c_void, *mut usize) -> i32;
    create_context, c"clCreateContext", 4,
        fn(*const isize, u32, *const Handle, *mut c_void, *mut c_void, *mut i32) -> Handle;
    create_command_queue, c"clCreateCommandQueue", 9, fn(Handle, Handle, u64, *mut i32) -> Handle;
    create_buffer, c"clCreateBuffer", 14, fn(Handle, u64, usize, *mut c_void, *mut i32) -> Handle;
    create_program_with_source, c"clCreateProgramWithSource", 26,
        fn(Handle, u32, *const *const c_char, *const usize, *mut i32) -> Handle;
    release_program, c"clReleaseProgram", 29, fn(Handle) -> i32;
    build_program, c"clBuildProgram", 30,
        fn(Handle, u32, *const Handle, *const c_char, *mut c_void, *mut c_void) -> i32;
    get_program_build_info, c"clGetProgramBuildInfo", 33,
        fn(Handle, Handle, u32, usize, *mut c_void, *mut usize) -> i32;
    create_kernel, c"clCreateKernel", 34, fn(Handle, *const c_char, *mut i32) -> Handle;
    set_kernel_arg, c"clSetKernelArg", 38, fn(Handle, u32, usize, *const c_void) -> i32;
    get_kernel_work_group_info, c"clGetKernelWorkGroupInfo", 40,
        fn(Handle, Handle, u32, usize, *mut c_void, *mut usize) -> i32;
    enqueue_read_buffer, c"clEnqueueReadBuffer", 48,
        fn(Handle, Handle, u32, usize, usize, *mut c_void, u32, *const Handle, *mut Handle) -> i32;
    enqueue_write_buffer, c"clEnqueueWriteBuffer", 49,
        fn(Handle, Handle, u32, usize, usize, *const c_void, u32, *const Handle, *mut Handle) -> i32;
    enqueue_nd_range_kernel, c"clEnqueueNDRangeKernel", 59,
        fn(Handle, Handle, u32, *const usize, *const usize, *const usize, u32, *const Handle, *mut Handle) -> i32;
}

impl Api {
    fn platform_ids(&self) -> ([Handle; PLATFORMS_MAX], usize) {
        let mut ids = [ptr::null_mut(); PLATFORMS_MAX];
        let mut count = 0u32;
        let status = unsafe { (self.get_platform_ids)(PLATFORMS_MAX as u32, ids.as_mut_ptr(), &mut count) };
        let len = if status == 0 { (count as usize).min(PLATFORMS_MAX) } else { 0 };
        assert!(len <= PLATFORMS_MAX && ids.len() == PLATFORMS_MAX);
        (ids, len)
    }

    fn speaks_opencl(&self, platform: Handle) -> bool {
        assert!(!platform.is_null());
        assert!(VERSION_PREFIX.len() < VERSION_BYTES_MAX);
        let mut version = [0u8; VERSION_BYTES_MAX];
        let mut len_bytes = 0usize;
        let status = unsafe {
            (self.get_platform_info)(
                platform,
                PLATFORM_VERSION,
                version.len(),
                version.as_mut_ptr().cast(),
                &mut len_bytes,
            )
        };
        status == 0 && len_bytes <= version.len() && version.starts_with(VERSION_PREFIX)
    }
}

fn table_of(platform: Handle) -> Option<Table> {
    let object = platform.cast::<Table>();
    if object.is_null() || !object.is_aligned() {
        return None;
    }
    let table = unsafe { object.read() };
    (!table.is_null() && table.is_aligned()).then_some(table)
}

struct Library {
    api: Api,
    table: Table,
}

impl Library {
    #[cfg(target_os = "macos")]
    fn load() -> Option<Self> {
        assert!(!LIBRARY.is_empty());
        let handle = unsafe { dlopen(LIBRARY.as_ptr(), RTLD_NOW) };
        if handle.is_null() {
            return None;
        }
        let api = Api::resolve(&|symbol, _| {
            assert!(!symbol.is_empty());
            unsafe { dlsym(handle, symbol.as_ptr()) }
        })?;
        Some(Self { api, table: ptr::null() })
    }

    #[cfg(not(target_os = "macos"))]
    fn load() -> Option<Self> {
        assert!(!LIBRARY.is_empty() && PLATFORM_IDS_SLOT < SLOTS_MAX);
        let handle = unsafe { dlopen(LIBRARY.as_ptr(), RTLD_NOW) };
        if handle.is_null() {
            return None;
        }
        let lookup = unsafe { dlsym(handle, EXTENSION_LOOKUP.as_ptr()) };
        if lookup.is_null() {
            return None;
        }
        let lookup =
            unsafe { transmute::<*mut c_void, unsafe extern "C" fn(*const c_char) -> *mut c_void>(lookup) };
        let listing = unsafe { lookup(ICD_PLATFORM_IDS.as_ptr()) };
        if listing.is_null() {
            return None;
        }
        let list = unsafe {
            transmute::<*mut c_void, unsafe extern "C" fn(u32, *mut Handle, *mut u32) -> i32>(listing)
        };
        let mut ids = [ptr::null_mut(); PLATFORMS_MAX];
        let mut count = 0u32;
        if unsafe { list(PLATFORMS_MAX as u32, ids.as_mut_ptr(), &mut count) } != 0 {
            return None;
        }
        let len = (count as usize).min(PLATFORMS_MAX);
        let table = ids[..len].iter().find_map(|&id| table_of(id))?;
        let api = Api::resolve(&|_, slot| {
            assert!(slot < SLOTS_MAX);
            if slot == PLATFORM_IDS_SLOT { listing } else { unsafe { table.add(slot).read() } }
        })?;
        Some(Self { api, table })
    }

    fn serves(&self, platform: Handle) -> bool {
        if platform.is_null() {
            return false;
        }
        self.table.is_null() || table_of(platform) == Some(self.table)
    }
}

pub(super) struct Platform {
    pub(super) api: Api,
    pub(super) id: Handle,
}

pub(super) fn platforms() -> Vec<Platform> {
    let Some(library) = Library::load() else {
        return Vec::new();
    };
    let (ids, len) = library.api.platform_ids();
    let mut found = Vec::with_capacity(len);
    for &id in &ids[..len] {
        if library.serves(id) && library.api.speaks_opencl(id) {
            found.push(Platform { api: library.api, id });
        }
    }
    assert!(found.len() <= len && len <= PLATFORMS_MAX);
    found
}
