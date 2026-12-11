pub(crate) mod blake3;
pub(crate) mod gf2;
pub(crate) mod keccak;
pub mod kernels;

use crate::field::Field;
use std::fmt;
use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Isa {
    Portable,
    Neon,
    NeonAes,
    NeonAesSha3,
    SsePclmul,
    Avx2Pclmul,
    Avx2Vpclmul,
    Avx512Vpclmul,
    WasmSimd128,
}

impl Isa {
    pub const ALL: [Self; 9] = [
        Self::Portable,
        Self::Neon,
        Self::NeonAes,
        Self::NeonAesSha3,
        Self::SsePclmul,
        Self::Avx2Pclmul,
        Self::Avx2Vpclmul,
        Self::Avx512Vpclmul,
        Self::WasmSimd128,
    ];

    pub const HASH_LANES_MAX: usize = 16;

    pub const fn name(self) -> &'static str {
        match self {
            Self::Portable => "portable",
            Self::Neon => "aarch64-neon",
            Self::NeonAes => "aarch64-neon-aes",
            Self::NeonAesSha3 => "aarch64-neon-aes-sha3",
            Self::SsePclmul => "x86_64-sse-pclmul",
            Self::Avx2Pclmul => "x86_64-avx2-pclmul",
            Self::Avx2Vpclmul => "x86_64-avx2-vpclmul",
            Self::Avx512Vpclmul => "x86_64-avx512-vpclmul",
            Self::WasmSimd128 => "wasm32-simd128",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        let found = Self::ALL.into_iter().find(|isa| isa.name() == name);
        assert!(found.is_none_or(|isa| isa.name() == name));
        found
    }

    pub const fn has_carryless_mul(self) -> bool {
        matches!(
            self,
            Self::NeonAes
                | Self::NeonAesSha3
                | Self::SsePclmul
                | Self::Avx2Pclmul
                | Self::Avx2Vpclmul
                | Self::Avx512Vpclmul
        )
    }

    pub const fn hash_lanes(self) -> usize {
        let lanes: usize = match self {
            Self::Avx512Vpclmul => 16,
            _ => 8,
        };
        assert!(lanes >= 8 && lanes.is_power_of_two());
        assert!(lanes <= Self::HASH_LANES_MAX);
        lanes
    }

    #[inline(always)]
    pub fn detect() -> Self {
        #[cfg(all(
            target_arch = "aarch64",
            target_endian = "little",
            target_feature = "neon",
            target_feature = "aes",
            target_feature = "sha3"
        ))]
        {
            Self::NeonAesSha3
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            Self::WasmSimd128
        }
        #[cfg(all(target_arch = "wasm32", not(target_feature = "simd128")))]
        {
            Self::Portable
        }
        #[cfg(not(any(
            all(
                target_arch = "aarch64",
                target_endian = "little",
                target_feature = "neon",
                target_feature = "aes",
                target_feature = "sha3"
            ),
            target_arch = "wasm32",
        )))]
        {
            static DETECTED: OnceLock<Isa> = OnceLock::new();
            *DETECTED.get_or_init(detect_runtime)
        }
    }

    pub fn is_supported(self) -> bool {
        match self {
            Self::Portable => true,
            #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
            Self::Neon => std::arch::is_aarch64_feature_detected!("neon"),
            #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
            Self::NeonAes => {
                std::arch::is_aarch64_feature_detected!("neon")
                    && std::arch::is_aarch64_feature_detected!("aes")
            }
            #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
            Self::NeonAesSha3 => {
                std::arch::is_aarch64_feature_detected!("neon")
                    && std::arch::is_aarch64_feature_detected!("aes")
                    && std::arch::is_aarch64_feature_detected!("sha3")
            }
            #[cfg(target_arch = "x86_64")]
            Self::SsePclmul => {
                std::arch::is_x86_feature_detected!("pclmulqdq")
                    && std::arch::is_x86_feature_detected!("sse4.1")
                    && std::arch::is_x86_feature_detected!("ssse3")
            }
            #[cfg(target_arch = "x86_64")]
            Self::Avx2Pclmul => {
                std::arch::is_x86_feature_detected!("pclmulqdq")
                    && std::arch::is_x86_feature_detected!("sse4.1")
                    && std::arch::is_x86_feature_detected!("ssse3")
                    && std::arch::is_x86_feature_detected!("avx2")
            }
            #[cfg(target_arch = "x86_64")]
            Self::Avx2Vpclmul => {
                std::arch::is_x86_feature_detected!("pclmulqdq")
                    && std::arch::is_x86_feature_detected!("sse4.1")
                    && std::arch::is_x86_feature_detected!("ssse3")
                    && std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("vpclmulqdq")
            }
            #[cfg(target_arch = "x86_64")]
            Self::Avx512Vpclmul => {
                std::arch::is_x86_feature_detected!("pclmulqdq")
                    && std::arch::is_x86_feature_detected!("sse4.1")
                    && std::arch::is_x86_feature_detected!("ssse3")
                    && std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("vpclmulqdq")
                    && std::arch::is_x86_feature_detected!("avx512f")
                    && std::arch::is_x86_feature_detected!("avx512vl")
                    && std::arch::is_x86_feature_detected!("avx512bw")
                    && std::arch::is_x86_feature_detected!("avx512dq")
            }
            #[cfg(target_arch = "wasm32")]
            Self::WasmSimd128 => cfg!(target_feature = "simd128"),
            _ => false,
        }
    }

    pub fn available() -> &'static [Self] {
        static AVAILABLE: OnceLock<Vec<Isa>> = OnceLock::new();
        AVAILABLE.get_or_init(|| {
            let list: Vec<Isa> = Self::ALL.into_iter().filter(|isa| isa.is_supported()).collect();
            assert!(!list.is_empty());
            assert_eq!(list[0], Self::Portable);
            list
        })
    }

    pub const fn compiled_has_carryless_mul() -> bool {
        gf2::has_compiled_carryless_mul()
    }
}

impl fmt::Display for Isa {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

#[cfg(not(any(
    all(
        target_arch = "aarch64",
        target_endian = "little",
        target_feature = "neon",
        target_feature = "aes",
        target_feature = "sha3"
    ),
    target_arch = "wasm32",
)))]
fn detect_runtime() -> Isa {
    let available = Isa::available();
    assert!(!available.is_empty() && available.len() <= Isa::ALL.len());
    let detected = available[available.len() - 1];
    assert!(detected.is_supported());
    detected
}

const _: () = assert!(
    CacheProfile::APPLE_SILICON.is_valid()
        && CacheProfile::ARM64_GENERIC.is_valid()
        && CacheProfile::X86_64.is_valid()
);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheProfile {
    pub name: &'static str,
    pub fft_l1_bytes: usize,
    pub fft_fused64_tile_bytes: usize,
    pub fft_fused64_min_half_bytes: usize,
    pub fft_fused64_split_elems: usize,
    pub fft_split_half_bytes: usize,
    pub fft_pow2_fused64_slice_bytes: usize,
    pub fft_novel_tile: usize,
    pub fft_slice_elems: usize,
    pub claim_tile_bytes: usize,
    pub sumcheck_fused_tile_bytes: usize,
    pub fold_rows_tile_bytes: usize,
    pub merkle_leaf_tile_bytes_max: usize,
}

impl CacheProfile {
    pub const APPLE_SILICON: Self = Self {
        name: "apple-silicon",
        fft_l1_bytes: 65536,
        fft_fused64_tile_bytes: 4096,
        fft_fused64_min_half_bytes: 2 << 20,
        fft_fused64_split_elems: 4096,
        fft_split_half_bytes: 4 << 20,
        fft_pow2_fused64_slice_bytes: 16384,
        fft_novel_tile: 512,
        fft_slice_elems: 1 << 14,
        claim_tile_bytes: 16384,
        sumcheck_fused_tile_bytes: 8192,
        fold_rows_tile_bytes: 16384,
        merkle_leaf_tile_bytes_max: 16384,
    };

    pub const ARM64_GENERIC: Self = Self {
        name: "arm64-generic",
        fft_l1_bytes: 32768,
        fft_fused64_tile_bytes: 4096,
        fft_fused64_min_half_bytes: 1 << 20,
        fft_fused64_split_elems: 4096,
        fft_split_half_bytes: 2 << 20,
        fft_pow2_fused64_slice_bytes: 16384,
        fft_novel_tile: 512,
        fft_slice_elems: 1 << 14,
        claim_tile_bytes: 16384,
        sumcheck_fused_tile_bytes: 8192,
        fold_rows_tile_bytes: 16384,
        merkle_leaf_tile_bytes_max: 16384,
    };

    pub const X86_64: Self = Self {
        name: "x86_64",
        fft_l1_bytes: 32768,
        fft_fused64_tile_bytes: 2048,
        fft_fused64_min_half_bytes: 1 << 20,
        fft_fused64_split_elems: 2048,
        fft_split_half_bytes: 2 << 20,
        fft_pow2_fused64_slice_bytes: 8192,
        fft_novel_tile: 512,
        fft_slice_elems: 1 << 13,
        claim_tile_bytes: 8192,
        sumcheck_fused_tile_bytes: 8192,
        fold_rows_tile_bytes: 8192,
        merkle_leaf_tile_bytes_max: 131072,
    };

    pub const PRESETS: [Self; 3] = [Self::APPLE_SILICON, Self::ARM64_GENERIC, Self::X86_64];

    pub const PROFILE_BYTES_MAX: usize = 64 << 20;

    pub fn from_name(name: &str) -> Option<Self> {
        let found = Self::PRESETS.into_iter().find(|profile| profile.name == name);
        assert!(found.is_none_or(|profile| profile.name == name && profile.is_valid()));
        found
    }

    pub const fn is_valid(&self) -> bool {
        let max = Self::PROFILE_BYTES_MAX;
        let fft_blocks = self.fft_l1_bytes >= 1024
            && self.fft_l1_bytes <= max
            && self.fft_l1_bytes.is_power_of_two()
            && self.fft_fused64_tile_bytes >= 256
            && self.fft_fused64_tile_bytes <= max
            && self.fft_fused64_tile_bytes.is_power_of_two()
            && self.fft_pow2_fused64_slice_bytes >= 256
            && self.fft_pow2_fused64_slice_bytes <= max
            && self.fft_pow2_fused64_slice_bytes.is_power_of_two();
        let fft_slices = self.fft_fused64_split_elems >= self.fft_fused64_tile_bytes
            && self.fft_fused64_split_elems <= max
            && self.fft_fused64_split_elems.is_power_of_two()
            && self.fft_novel_tile >= 1
            && self.fft_novel_tile <= max
            && self.fft_novel_tile.is_power_of_two()
            && self.fft_slice_elems >= 16
            && self.fft_slice_elems <= max
            && self.fft_slice_elems.is_power_of_two();
        let tiles = self.claim_tile_bytes >= 1024
            && self.claim_tile_bytes <= max
            && self.claim_tile_bytes.is_power_of_two()
            && self.sumcheck_fused_tile_bytes >= 1024
            && self.sumcheck_fused_tile_bytes <= max
            && self.fold_rows_tile_bytes >= 1024
            && self.fold_rows_tile_bytes <= max
            && self.merkle_leaf_tile_bytes_max >= 1024
            && self.merkle_leaf_tile_bytes_max <= max;
        fft_blocks && fft_slices && tiles
    }

    #[inline(always)]
    pub const fn detect() -> Self {
        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        {
            Self::APPLE_SILICON
        }
        #[cfg(all(target_arch = "aarch64", not(target_os = "macos")))]
        {
            Self::ARM64_GENERIC
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            Self::X86_64
        }
    }

    #[inline(always)]
    pub fn fft_l1_block_len<F: Field>(self) -> usize {
        assert!(self.fft_l1_bytes >= 1024 && self.fft_l1_bytes.is_power_of_two());
        let raw = (self.fft_l1_bytes / F::BYTES).max(2048);
        let elems = 1usize << raw.ilog2();
        assert!(elems >= 2048 && elems.is_power_of_two());
        elems
    }

    #[inline(always)]
    pub fn fft_fused64_tile<F: Field>(self) -> usize {
        assert!(self.fft_fused64_tile_bytes >= 256 && self.fft_fused64_tile_bytes.is_power_of_two());
        let raw = (self.fft_fused64_tile_bytes / F::BYTES).max(16);
        let tile = 1usize << raw.ilog2();
        assert!(tile >= 16 && tile.is_power_of_two());
        tile
    }

    #[inline(always)]
    pub fn fft_fused64_oct_stride<F: Field>(self, tile: usize) -> usize {
        assert!(tile >= 16 && tile.is_power_of_two());
        let stride = 8 * tile + (128 / F::BYTES).max(1);
        assert!(stride > 8 * tile);
        stride
    }

    #[inline(always)]
    pub fn fft_use_fused64<F: Field>(self, half: usize) -> bool {
        let tile = self.fft_fused64_tile::<F>();
        half >= 64 * tile && half * F::BYTES >= self.fft_fused64_min_half_bytes
    }

    #[inline(always)]
    pub fn claim_tile_log<F: Field>(self) -> u32 {
        assert!(self.claim_tile_bytes >= 1024 && self.claim_tile_bytes.is_power_of_two());
        let raw = (self.claim_tile_bytes / F::BYTES).max(256);
        let log = raw.ilog2();
        assert!(log >= 8);
        log
    }

    #[inline(always)]
    pub fn claim_tile_len<F: Field>(self) -> usize {
        1usize << self.claim_tile_log::<F>()
    }

    #[inline(always)]
    pub fn sumcheck_fused_tile_len<F: Field>(self) -> usize {
        assert!(self.sumcheck_fused_tile_bytes >= 1024);
        let elems = self.sumcheck_fused_tile_bytes / F::BYTES;
        let clamped = elems.clamp(64, 512);
        assert!((64..=512).contains(&clamped));
        clamped
    }

    #[inline(always)]
    pub fn fold_rows_tile_len<F: Field>(self) -> usize {
        assert!(self.fold_rows_tile_bytes >= 1024);
        let len = (self.fold_rows_tile_bytes / F::BYTES).max(256);
        assert!(len >= 256);
        len
    }

    #[inline(always)]
    pub fn merkle_leaf_tile_len(self, leaf_len_bytes: usize) -> usize {
        self.merkle_leaf_tile_len_for(leaf_len_bytes, 8)
    }

    #[inline(always)]
    pub fn merkle_leaf_tile_len_for(self, leaf_len_bytes: usize, lanes_max: usize) -> usize {
        assert!(leaf_len_bytes >= 8);
        assert!(self.merkle_leaf_tile_bytes_max >= 1024);
        assert!(lanes_max.is_power_of_two() && (4..=Isa::HASH_LANES_MAX).contains(&lanes_max));
        let mut lanes = lanes_max;
        for _ in 0..Isa::HASH_LANES_MAX.ilog2() {
            if lanes == 4 || leaf_len_bytes <= self.merkle_leaf_tile_bytes_max / lanes {
                break;
            }
            lanes /= 2;
        }
        assert!(lanes >= 4 && lanes <= lanes_max);
        assert!(lanes == 4 || lanes * leaf_len_bytes <= self.merkle_leaf_tile_bytes_max);
        lanes
    }
}

impl fmt::Display for CacheProfile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name)
    }
}
