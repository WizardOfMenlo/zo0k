use super::plan::Mains;
use super::{Input, PowerJob, Tier};
use crate::error::{Error, Result};
use crate::gpu::Meter;
use crate::hash::Digest;

const ABSENT: &str = "this target has no gpu device commit";

pub(crate) struct Companion;

pub(crate) enum Rows {}

pub(crate) enum Queued {}

impl Companion {
    pub(crate) fn new() -> Self {
        Self
    }

    pub(crate) fn failed(&self, _words: usize) -> bool {
        true
    }

    pub(crate) fn force_soft(&self) {}

    pub(crate) fn tier(&self, _words: usize) -> Option<Tier> {
        None
    }

    pub(crate) fn capability(&self, _name: &str, _meter: &Meter) -> Option<(u32, u32)> {
        None
    }

    pub(crate) fn memory_free(&self, _name: &str, _meter: &Meter) -> Option<usize> {
        None
    }

    pub(crate) fn load_image(&self, _name: &str, _meter: &Meter, _words: usize, _image: &[u8]) -> Result<()> {
        Err(Error::InvalidInput(ABSENT))
    }

    pub(crate) fn warm(&self, _name: &str, _meter: &Meter, _words: usize) -> Result<()> {
        Err(Error::InvalidInput(ABSENT))
    }

    pub(crate) fn power<'h>(
        &self,
        _name: &str,
        _meter: &Meter,
        _words: usize,
        _job: &PowerJob<'_>,
        _host: impl FnOnce() -> &'h mut [u8],
    ) -> Result<()> {
        Err(Error::InvalidInput(ABSENT))
    }

    pub(crate) fn dots(&self, _meter: &Meter, rows: &Rows, _lo: &[u8], _out: &mut [u8]) -> Result<()> {
        match *rows {}
    }

    pub(crate) fn fold<'h>(
        &self,
        _meter: &Meter,
        rows: &Rows,
        _weights: &[u8],
        _host: impl FnOnce() -> &'h mut [u8],
    ) -> Result<()> {
        match *rows {}
    }

    pub(crate) fn queue(
        &self,
        _name: &str,
        _meter: &Meter,
        _words: usize,
        _input: &Input<'_>,
    ) -> Result<Queued> {
        Err(Error::InvalidInput(ABSENT))
    }
}

impl Queued {
    pub(crate) fn shape(&self) -> (usize, usize) {
        match *self {}
    }

    pub(crate) fn words(&self) -> usize {
        match *self {}
    }

    pub(crate) fn kept(&self) -> Option<Mains> {
        match *self {}
    }

    pub(crate) fn finish(self, _meter: &Meter) -> Result<Rows> {
        match self {}
    }
}

impl Rows {
    pub(crate) fn shape(&self) -> (usize, usize) {
        match *self {}
    }

    pub(crate) fn words(&self) -> usize {
        match *self {}
    }

    pub(crate) fn kept(&self) -> Option<Mains> {
        match *self {}
    }

    pub(crate) fn roots(&self, _meter: &Meter, _skip_levels: usize) -> Result<Vec<Digest>> {
        match *self {}
    }

    pub(crate) fn blocks(
        &self,
        _meter: &Meter,
        _blocks: &[usize],
        _skip_levels: usize,
        _out: &mut [u8],
    ) -> Result<()> {
        match *self {}
    }

    pub(crate) fn download(&self, _meter: &Meter, _outs: &mut [&mut [u8]]) -> Result<()> {
        match *self {}
    }
}
