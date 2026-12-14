use std::ffi::{CStr, c_char, c_int, c_uint, c_void};
use std::mem::transmute;

pub(super) type Handle = *mut c_void;
pub(super) type Status = c_int;

const RTLD_NOW: c_int = 2;
const LIBRARY: &CStr = c"libcuda.so.1";

unsafe extern "C" {
    fn dlopen(path: *const c_char, mode: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

macro_rules! api {
    ($( $field:ident, $symbol:literal, fn($($arg:ty),*) -> $ret:ty; )*) => {
        #[derive(Clone, Copy)]
        pub(super) struct Api {
            $( pub(super) $field: unsafe extern "C" fn($($arg),*) -> $ret, )*
        }

        impl Api {
            pub(super) fn load() -> std::result::Result<Self, String> {
                assert!(!LIBRARY.is_empty());
                let library = unsafe { dlopen(LIBRARY.as_ptr(), RTLD_NOW) };
                if library.is_null() {
                    return Err(format!("the cuda driver library {} does not load", LIBRARY.to_string_lossy()));
                }
                Ok(Self {
                    $( $field: {
                        let symbol: &CStr = $symbol;
                        assert!(!symbol.is_empty());
                        let address = unsafe { dlsym(library, symbol.as_ptr()) };
                        if address.is_null() {
                            return Err(format!(
                                "the cuda driver library {} has no {}",
                                LIBRARY.to_string_lossy(),
                                symbol.to_string_lossy()
                            ));
                        }
                        unsafe { transmute::<*mut c_void, unsafe extern "C" fn($($arg),*) -> $ret>(address) }
                    }, )*
                })
            }
        }
    };
}

api! {
    init, c"cuInit", fn(c_uint) -> Status;
    device_count, c"cuDeviceGetCount", fn(*mut c_int) -> Status;
    device_get, c"cuDeviceGet", fn(*mut c_int, c_int) -> Status;
    device_name, c"cuDeviceGetName", fn(*mut c_char, c_int, c_int) -> Status;
    device_attribute, c"cuDeviceGetAttribute", fn(*mut c_int, c_int, c_int) -> Status;
    context_retain, c"cuDevicePrimaryCtxRetain", fn(*mut Handle, c_int) -> Status;
    context_push, c"cuCtxPushCurrent_v2", fn(Handle) -> Status;
    context_pop, c"cuCtxPopCurrent_v2", fn(*mut Handle) -> Status;
    synchronize, c"cuCtxSynchronize", fn() -> Status;
    module_load, c"cuModuleLoadDataEx",
        fn(*mut Handle, *const c_void, c_uint, *mut c_int, *mut *mut c_void) -> Status;
    module_unload, c"cuModuleUnload", fn(Handle) -> Status;
    module_function, c"cuModuleGetFunction", fn(*mut Handle, Handle, *const c_char) -> Status;
    memory_alloc, c"cuMemAlloc_v2", fn(*mut u64, usize) -> Status;
    memory_free, c"cuMemFree_v2", fn(u64) -> Status;
    memory_info, c"cuMemGetInfo_v2", fn(*mut usize, *mut usize) -> Status;
    copy_in, c"cuMemcpyHtoD_v2", fn(u64, *const c_void, usize) -> Status;
    copy_out, c"cuMemcpyDtoH_v2", fn(*mut c_void, u64, usize) -> Status;
    copy_within, c"cuMemcpyDtoD_v2", fn(u64, u64, usize) -> Status;
    launch, c"cuLaunchKernel",
        fn(Handle, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, Handle, *mut *mut c_void, *mut *mut c_void) -> Status;
}
