use crate::arch::Isa;

pub const HASHES: usize = 2;
pub const BLAKE3: usize = 0;
pub const KECCAK256: usize = 1;
pub const POW_BITS_FLOOR: u32 = 12;
pub const MERKLE_BYTES_FLOOR: usize = 1 << 20;
pub const COMMIT_BYTES_FLOOR: usize = 1 << 20;
pub const POWER_TERMS_FLOOR: usize = 1 << 16;
pub const MAIN_TERMS_FLOOR: usize = 1 << 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    Unified,
    Discrete,
}

impl Class {
    pub const ALL: [Self; 2] = [Self::Unified, Self::Discrete];
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    pub pow_bits_min: [Option<u32>; HASHES],
    pub merkle_bytes_min: [Option<usize>; HASHES],
    pub commit_bytes_min: [Option<usize>; HASHES],
    pub power_terms_min: Option<usize>,
    pub main_terms_min: Option<usize>,
}

const UNIFIED: Limits = Limits {
    pow_bits_min: [Some(22), Some(22)],
    merkle_bytes_min: [Some(8 << 20), Some(8 << 20)],
    commit_bytes_min: [None, None],
    power_terms_min: None,
    main_terms_min: None,
};
const DISCRETE: Limits = Limits {
    pow_bits_min: [Some(16), Some(16)],
    merkle_bytes_min: [None, None],
    commit_bytes_min: [Some(4 << 20), None],
    power_terms_min: Some(1 << 23),
    main_terms_min: Some(1 << 20),
};

pub const fn of(class: Class, _isa: Isa, _threads: usize) -> Limits {
    const { assert!(BLAKE3 < HASHES && KECCAK256 < HASHES && BLAKE3 != KECCAK256) };
    const { assert!(POW_BITS_FLOOR >= 1 && POW_BITS_FLOOR <= 64 && MERKLE_BYTES_FLOOR >= 1) };
    const { assert!(COMMIT_BYTES_FLOOR >= 1 && POWER_TERMS_FLOOR >= 1 && MAIN_TERMS_FLOOR >= 1) };
    match class {
        Class::Unified => UNIFIED,
        Class::Discrete => DISCRETE,
    }
}
