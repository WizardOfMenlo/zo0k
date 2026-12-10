use super::Kernel;
use super::shaders::{self, Dialect};

mod api;
mod build;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod device;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(super) use device::Device;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn is_lost() -> bool {
    device::is_lost()
}

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
fn is_lost() -> bool {
    false
}

pub fn build_only(kernel: Kernel) -> Option<Result<(), String>> {
    assert!(Kernel::ALL.contains(&kernel));
    if is_lost() {
        return None;
    }
    let session = build::Session::shared()?;
    let source = shaders::source(kernel, Dialect::OpenCl);
    assert!(source.contains(shaders::function(kernel)));
    Some(session.build(&source).and_then(|program| session.release(program)))
}
