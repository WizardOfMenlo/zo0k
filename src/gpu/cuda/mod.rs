use crate::field::{Field, Gf2_128, Gf2_256};
use std::any::TypeId;
use std::slice;

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
mod absent;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod commit;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod driver;
mod field;
mod mains;
pub mod plan;
mod power;
mod ptx;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod runtime;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod selftest;
mod tree;
mod xor;

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
pub(crate) use absent::{Companion, Queued, Rows};
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) use commit::{Companion, Queued, Rows};
pub use plan::{Layout, Step};

pub const FIELDS: usize = 2;
pub const TIERS: usize = 2;
pub const POISON: &str = "\nzo0k_undeclared;\n";
pub const POISON_REPORT: &str = "the poisoned ptx module";
pub const SELF_TEST_FAILS: &str = "the gpu device commit fails its self-test";
pub const SELF_TEST_SHAPES: [(usize, usize, usize, usize); 3] =
    [(3, 228, 434, 3), (2, 64, 200, 0), (140, 35, 71, 5)];
pub const SELF_TEST_PARTS: usize = 2;
pub const SELF_TEST_POWERS: (usize, usize, usize) = (2, 3, 1 << 14);
pub const POWER_ENTRY: &str = "power";
pub const POWER_BASE_ENTRY: &str = "power_base";
pub const DOTS_ENTRY: &str = "dots";
pub const FOLD_ENTRY: &str = "fold";
pub const SELF_TEST_MAINS: (usize, usize, usize, [usize; 3]) = (5, 3, 1024, [512, 256, 16]);
const BASE_BYTES: usize = 16;

#[cfg_attr(not(all(target_os = "linux", target_arch = "x86_64")), allow(dead_code))]
pub(crate) struct Input<'p> {
    pub(crate) parts: &'p [&'p [u8]],
    pub(crate) per_row: usize,
    pub(crate) len: usize,
    pub(crate) keep: Option<(usize, usize)>,
}

#[cfg_attr(not(all(target_os = "linux", target_arch = "x86_64")), allow(dead_code))]
pub(crate) struct PowerJob<'p> {
    pub(crate) table: &'p [u8],
    pub(crate) wide: usize,
    pub(crate) narrow: usize,
    pub(crate) plan: plan::Powers,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tier {
    Clmad,
    Soft,
}

impl Tier {
    pub const ALL: [Self; TIERS] = [Self::Clmad, Self::Soft];

    pub const fn name(self) -> &'static str {
        match self {
            Self::Clmad => "clmad",
            Self::Soft => "soft",
        }
    }

    pub const fn radix_max(self) -> u32 {
        match self {
            Self::Clmad => plan::RADIX_CLMAD_MAX,
            Self::Soft => plan::RADIX_SOFT_MAX,
        }
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(crate) const fn slot(self) -> usize {
        match self {
            Self::Clmad => 0,
            Self::Soft => 1,
        }
    }

    const fn header(self) -> &'static str {
        match self {
            Self::Clmad => ptx::HEADER_CLMAD,
            Self::Soft => ptx::HEADER_SOFT,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Module {
    Common,
    Field { tier: Tier, words: usize },
}

impl Module {
    pub const ALL: [Self; 1 + FIELDS * TIERS] = [
        Self::Common,
        Self::Field { tier: Tier::Soft, words: 2 },
        Self::Field { tier: Tier::Soft, words: 4 },
        Self::Field { tier: Tier::Clmad, words: 2 },
        Self::Field { tier: Tier::Clmad, words: 4 },
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Self::Common => "common",
            Self::Field { tier: Tier::Soft, words: 2 } => "soft-gf2_128",
            Self::Field { tier: Tier::Soft, .. } => "soft-gf2_256",
            Self::Field { tier: Tier::Clmad, words: 2 } => "clmad-gf2_128",
            Self::Field { tier: Tier::Clmad, .. } => "clmad-gf2_256",
        }
    }
}

pub fn field_words<F: Field>() -> Option<usize> {
    let known = TypeId::of::<F>() == TypeId::of::<Gf2_128>() || TypeId::of::<F>() == TypeId::of::<Gf2_256>();
    if !known || !cfg!(target_endian = "little") || size_of::<F>() != F::BYTES {
        return None;
    }
    let words = F::BYTES / 8;
    assert!(words == 2 || words == 4);
    Some(words)
}

pub fn pick_device(names: &[String], wanted: &str) -> std::result::Result<usize, String> {
    let named: Vec<usize> = names
        .iter()
        .enumerate()
        .filter(|(_, name)| name.as_str() == wanted)
        .map(|(ordinal, _)| ordinal)
        .collect();
    assert!(named.len() <= names.len() && named.iter().all(|&ordinal| ordinal < names.len()));
    let picked = match named[..] {
        [ordinal] if !wanted.is_empty() => Ok(ordinal),
        [] => Err(format!("no cuda device is named {wanted:?}: cuda has {names:?}")),
        _ => Err(format!(
            "{} cuda devices are named {wanted:?}, and the gpu is one of them: cuda has {names:?}",
            named.len()
        )),
    };
    assert!(picked.as_ref().is_err() || picked.as_ref().is_ok_and(|&ordinal| names[ordinal] == wanted));
    picked
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) const fn field_slot(words: usize) -> usize {
    assert!(words == 2 || words == 4);
    words / 2 - 1
}

pub fn source(module: Module) -> String {
    let text = match module {
        Module::Common => {
            let mut text = ptx::HEADER_SOFT.to_string();
            text.push_str(&xor::kernels(2));
            text.push_str(&xor::kernels(4));
            text.push_str(&tree::kernels());
            text
        }
        Module::Field { tier, words } => field::module(tier, words, &plan::twiddles()),
    };
    assert!(text.is_ascii() && text.starts_with(".version"));
    assert!(entries(module).iter().all(|entry| text.contains(&format!(".entry {entry}("))));
    text
}

pub fn entries(module: Module) -> Vec<String> {
    let names: Vec<String> = match module {
        Module::Common => {
            let mut names = Vec::new();
            for words in [2, 4] {
                names.extend(["xor_range", "quotient", "taylor"].map(|name| format!("{name}_{words}")));
                names.extend(
                    (plan::SMALL_LOG_MIN..=plan::SMALL_LOG_MAX).map(|log| format!("small{log}_{words}")),
                );
                names.push(format!("gather_{words}"));
            }
            names.extend(["leaf_chunks", "leaf_parent", "node"].map(str::to_string));
            names
        }
        Module::Field { tier, words } => std::iter::once("expand".to_string())
            .chain((1..=tier.radix_max()).map(|radix| format!("fft_r{radix}")))
            .chain(power_entries(words, 1, 1).into_iter().map(|(entry, _, _)| entry.to_string()))
            .chain([DOTS_ENTRY, FOLD_ENTRY].map(str::to_string))
            .collect(),
    };
    assert!(!names.is_empty() && names.iter().all(|name| !name.is_empty()));
    assert!(names.iter().enumerate().all(|(index, name)| !names[..index].contains(name)));
    names
}

pub fn step_entry(step: Step, words: usize) -> (bool, String) {
    assert!(words == 2 || words == 4);
    let (in_field_module, name) = match step {
        Step::Xor { .. } => (false, format!("xor_range_{words}")),
        Step::Quotient => (false, format!("quotient_{words}")),
        Step::Taylor { .. } => (false, format!("taylor_{words}")),
        Step::Small { log, .. } => (false, format!("small{log}_{words}")),
        Step::Expand => (true, "expand".to_string()),
        Step::Fft { radix, .. } => (true, format!("fft_r{radix}")),
    };
    assert!(!name.is_empty() && in_field_module == matches!(step, Step::Expand | Step::Fft { .. }));
    (in_field_module, name)
}

pub fn power_entries(words: usize, wide: usize, narrow: usize) -> Vec<(&'static str, usize, usize)> {
    assert!(words == 2 || words == 4);
    let groups = if words == 2 {
        vec![(POWER_ENTRY, 0, wide + narrow)]
    } else {
        vec![(POWER_ENTRY, 0, wide), (POWER_BASE_ENTRY, wide, narrow)]
    };
    let launched: Vec<(&'static str, usize, usize)> =
        groups.into_iter().filter(|&(_, _, count)| count > 0).collect();
    assert!(launched.iter().map(|&(_, _, count)| count).sum::<usize>() == wide + narrow);
    launched
}

pub fn power_groups<F: Field>(rows: &[(F, F)]) -> (Vec<(F, F)>, usize) {
    assert!(field_words::<F>().is_some());
    let is_narrow = |base: &F| {
        let bytes = bytes_of(std::slice::from_ref(base));
        bytes.len() > BASE_BYTES && bytes[BASE_BYTES..].iter().all(|&byte| byte == 0)
    };
    let mut sorted: Vec<(F, F)> = rows.iter().copied().filter(|(_, base)| !is_narrow(base)).collect();
    let wide_len = sorted.len();
    sorted.extend(rows.iter().copied().filter(|(_, base)| is_narrow(base)));
    assert!(sorted.len() == rows.len() && wide_len <= rows.len());
    (sorted, wide_len)
}

pub(crate) fn bytes_of<F: Field>(values: &[F]) -> &[u8] {
    assert!(field_words::<F>().is_some() && size_of::<F>() == F::BYTES);
    let bytes = unsafe { slice::from_raw_parts(values.as_ptr().cast::<u8>(), size_of_val(values)) };
    assert_eq!(bytes.len(), values.len() * F::BYTES);
    bytes
}

pub(crate) fn bytes_of_mut<F: Field>(values: &mut [F]) -> &mut [u8] {
    assert!(field_words::<F>().is_some() && size_of::<F>() == F::BYTES);
    let len_bytes = size_of_val(values);
    let bytes = unsafe { slice::from_raw_parts_mut(values.as_mut_ptr().cast::<u8>(), len_bytes) };
    assert_eq!(bytes.len(), len_bytes);
    bytes
}
