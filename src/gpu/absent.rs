use super::PowKernel;
use crate::error::Result;

pub(super) enum Device {}

impl Device {
    pub(super) fn detect() -> Option<Self> {
        None
    }

    pub(super) fn name(&self) -> &str {
        match *self {}
    }

    pub(super) fn dispatches(&self) -> u64 {
        match *self {}
    }

    pub(super) fn search(&self, _kernel: PowKernel, _params: &[u8], _threads: usize) -> Result<Option<u32>> {
        match *self {}
    }
}
