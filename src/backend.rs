use crate::arch::{CacheProfile, Isa};
use crate::error::{Error, Result};
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cpu {
    isa: Isa,
    profile: CacheProfile,
}

impl fmt::Display for Cpu {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} ({})", self.isa, self.profile)
    }
}

impl Cpu {
    #[inline(always)]
    pub fn detect() -> Self {
        Self { isa: Isa::detect(), profile: CacheProfile::detect() }
    }

    pub fn portable() -> Self {
        Self { isa: Isa::Portable, profile: CacheProfile::detect() }
    }

    pub fn new(isa: Isa, profile: CacheProfile) -> Result<Self> {
        if !isa.is_supported() {
            return Err(Error::InvalidInput("this machine does not support the instruction set"));
        }
        if !profile.is_valid() {
            return Err(Error::InvalidInput("the cache profile is not valid"));
        }
        let cpu = Self { isa, profile };
        assert!(Isa::available().contains(&cpu.isa));
        assert!(cpu.profile.is_valid());
        Ok(cpu)
    }

    pub fn with_isa(self, isa: Isa) -> Result<Self> {
        Self::new(isa, self.profile)
    }

    pub fn with_profile(self, profile: CacheProfile) -> Result<Self> {
        Self::new(self.isa, profile)
    }

    pub fn available() -> Vec<Self> {
        let profile = CacheProfile::detect();
        let cpus: Vec<Self> = Isa::available().iter().map(|&isa| Self { isa, profile }).collect();
        assert!(!cpus.is_empty());
        assert!(cpus.contains(&Self::portable()) && cpus.contains(&Self::detect()));
        cpus
    }

    #[inline(always)]
    pub const fn isa(&self) -> Isa {
        self.isa
    }

    #[inline(always)]
    pub const fn profile(&self) -> CacheProfile {
        self.profile
    }
}
