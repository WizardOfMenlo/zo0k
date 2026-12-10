use super::limits::Class;
use super::{Kernel, Meter};
use crate::error::Result;
use crate::hash::Digest;

pub(super) enum Device {}

impl Device {
    pub(super) fn detect() -> Option<Self> {
        None
    }

    pub(super) fn name(&self) -> &str {
        match *self {}
    }

    pub(super) fn backend(&self) -> &'static str {
        match *self {}
    }

    pub(super) fn class(&self) -> Class {
        match *self {}
    }

    pub(super) fn meter(&self) -> &Meter {
        match *self {}
    }

    pub(super) fn is_dead(&self) -> bool {
        match *self {}
    }

    pub(super) fn supports_merkle(&self) -> bool {
        match *self {}
    }

    #[allow(dead_code)]
    pub(super) fn prepare(&self, _kernel: Kernel) -> Result<()> {
        match *self {}
    }

    pub(super) fn search(&self, _kernel: Kernel, _params: &[u8], _threads: usize) -> Result<Option<u32>> {
        match *self {}
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn merkle_blocks(
        &self,
        _kernel: Kernel,
        _params_template: &[u8; 96],
        _rows: &[(*const u8, usize)],
        _start: usize,
        _elem_bytes: usize,
        _skip_levels: usize,
        _out: &mut [Digest],
    ) -> Result<()> {
        match *self {}
    }
}
