use super::api::{self, Api, Handle, Platform};
use std::ffi::c_char;
use std::ptr;
use std::sync::OnceLock;

const DEVICES_MAX: usize = 8;
const DEVICE_TYPE_GPU: u64 = 1 << 2;
const DEVICE_VENDOR_ID: u32 = 0x1001;
#[cfg(target_os = "macos")]
const VENDOR_WANTED: Option<u32> = None;
#[cfg(not(target_os = "macos"))]
const VENDOR_WANTED: Option<u32> = Some(0x10DE);
const PROGRAM_BUILD_LOG: u32 = 0x1183;
const BUILD_LOG_BYTES_MAX: usize = 16 << 10;
const BUILD_LOG_QUERY_BYTES_MAX: usize = 1 << 20;
const SOURCE_BYTES_MAX: usize = 1 << 18;

static SESSION: OnceLock<Option<Session>> = OnceLock::new();

pub(super) struct Session {
    pub(super) api: Api,
    pub(super) device: Handle,
    pub(super) context: Handle,
}

unsafe impl Send for Session {}
unsafe impl Sync for Session {}

pub(super) fn device_info(api: &Api, device: Handle, param: u32, out: &mut [u8]) -> Option<usize> {
    assert!(!device.is_null());
    assert!(!out.is_empty());
    let mut len_bytes = 0usize;
    let status =
        unsafe { (api.get_device_info)(device, param, out.len(), out.as_mut_ptr().cast(), &mut len_bytes) };
    (status == 0 && len_bytes <= out.len()).then_some(len_bytes)
}

fn is_wanted(api: &Api, device: Handle) -> bool {
    if device.is_null() {
        return false;
    }
    let Some(wanted) = VENDOR_WANTED else {
        return true;
    };
    let mut vendor = [0u8; size_of::<u32>()];
    let len_bytes = device_info(api, device, DEVICE_VENDOR_ID, &mut vendor);
    len_bytes == Some(vendor.len()) && u32::from_ne_bytes(vendor) == wanted
}

fn gpu_of(platform: &Platform) -> Option<Handle> {
    assert!(!platform.id.is_null());
    let mut devices = [ptr::null_mut(); DEVICES_MAX];
    let mut count = 0u32;
    let status = unsafe {
        (platform.api.get_device_ids)(
            platform.id,
            DEVICE_TYPE_GPU,
            DEVICES_MAX as u32,
            devices.as_mut_ptr(),
            &mut count,
        )
    };
    if status != 0 {
        return None;
    }
    let len = (count as usize).min(DEVICES_MAX);
    assert!(len <= DEVICES_MAX);
    devices[..len].iter().copied().find(|&device| is_wanted(&platform.api, device))
}

impl Session {
    fn open() -> Option<Self> {
        let platforms = api::platforms();
        assert!(platforms.len() <= api::PLATFORMS_MAX);
        for platform in &platforms {
            let Some(device) = gpu_of(platform) else {
                continue;
            };
            let mut status = 0i32;
            let context = unsafe {
                (platform.api.create_context)(
                    ptr::null(),
                    1,
                    &device,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    &mut status,
                )
            };
            if status != 0 || context.is_null() {
                return None;
            }
            assert!(!device.is_null());
            return Some(Self { api: platform.api, device, context });
        }
        None
    }

    pub(super) fn shared() -> Option<&'static Self> {
        SESSION.get_or_init(Self::open).as_ref()
    }

    fn build_log(&self, program: Handle) -> String {
        assert!(!program.is_null());
        let info = self.api.get_program_build_info;
        let mut len_bytes = 0usize;
        let status =
            unsafe { info(program, self.device, PROGRAM_BUILD_LOG, 0, ptr::null_mut(), &mut len_bytes) };
        if status != 0 || len_bytes == 0 || len_bytes > BUILD_LOG_QUERY_BYTES_MAX {
            return format!("no build log (status {status}, {len_bytes} bytes)");
        }
        let mut log = vec![0u8; len_bytes];
        let status = unsafe {
            info(program, self.device, PROGRAM_BUILD_LOG, log.len(), log.as_mut_ptr().cast(), &mut len_bytes)
        };
        if status != 0 || len_bytes > log.len() {
            return format!("no build log (status {status}, {len_bytes} bytes)");
        }
        let kept = &log[..len_bytes.min(BUILD_LOG_BYTES_MAX)];
        assert!(kept.len() <= BUILD_LOG_BYTES_MAX);
        String::from_utf8_lossy(kept).trim_end_matches('\0').trim_end().to_string()
    }

    pub(super) fn build(&self, source: &str) -> Result<Handle, String> {
        assert!(!source.is_empty() && source.len() <= SOURCE_BYTES_MAX);
        assert!(!self.context.is_null() && !self.device.is_null());
        let text = source.as_ptr().cast::<c_char>();
        let len_bytes = source.len();
        let mut status = 0i32;
        let program =
            unsafe { (self.api.create_program_with_source)(self.context, 1, &text, &len_bytes, &mut status) };
        if status != 0 || program.is_null() {
            return Err(format!("opencl takes no program source (status {status})"));
        }
        let status = unsafe {
            (self.api.build_program)(program, 1, &self.device, c"".as_ptr(), ptr::null_mut(), ptr::null_mut())
        };
        if status != 0 {
            let log = self.build_log(program);
            let released = unsafe { (self.api.release_program)(program) };
            return Err(format!("opencl builds no program (status {status}, release {released}): {log}"));
        }
        Ok(program)
    }

    pub(super) fn release(&self, program: Handle) -> Result<(), String> {
        assert!(!program.is_null());
        assert!(!self.context.is_null());
        let status = unsafe { (self.api.release_program)(program) };
        if status != 0 {
            return Err(format!("opencl releases no program (status {status})"));
        }
        Ok(())
    }
}
