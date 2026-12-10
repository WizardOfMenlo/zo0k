use super::super::wide::define_keccak_wide_kernels;
use std::arch::x86_64::*;

type V = __m512i;

pub(crate) const WAYS: usize = 8;

macro_rules! rol {
    ($x:expr, $n:literal) => {
        _mm512_rol_epi64::<$n>($x)
    };
}

#[inline(always)]
fn is_available() -> bool {
    std::arch::is_x86_feature_detected!("avx512f") && std::arch::is_x86_feature_detected!("avx512vl")
}

#[inline(always)]
unsafe fn xor(a: V, b: V) -> V {
    unsafe { _mm512_xor_si512(a, b) }
}

#[inline(always)]
unsafe fn xor5(a: V, b: V, c: V, d: V, e: V) -> V {
    unsafe { _mm512_ternarylogic_epi64::<0x96>(_mm512_ternarylogic_epi64::<0x96>(a, b, c), d, e) }
}

#[inline(always)]
unsafe fn chi(a: V, b: V, c: V) -> V {
    unsafe { _mm512_ternarylogic_epi64::<0xD2>(a, b, c) }
}

#[inline(always)]
unsafe fn set1(lane: u64) -> V {
    unsafe { _mm512_set1_epi64(lane as i64) }
}

#[inline(always)]
unsafe fn load_lanes(base: *const u8, stride: usize) -> V {
    unsafe {
        _mm512_setr_epi64(
            base.cast::<i64>().read_unaligned(),
            base.add(stride).cast::<i64>().read_unaligned(),
            base.add(2 * stride).cast::<i64>().read_unaligned(),
            base.add(3 * stride).cast::<i64>().read_unaligned(),
            base.add(4 * stride).cast::<i64>().read_unaligned(),
            base.add(5 * stride).cast::<i64>().read_unaligned(),
            base.add(6 * stride).cast::<i64>().read_unaligned(),
            base.add(7 * stride).cast::<i64>().read_unaligned(),
        )
    }
}

#[inline(always)]
unsafe fn store_lanes(base: *mut u8, stride: usize, lanes: V) {
    let mut ways = [0u64; WAYS];
    unsafe {
        _mm512_storeu_si512(ways.as_mut_ptr().cast(), lanes);
        for (way, &lane) in ways.iter().enumerate() {
            base.add(way * stride).cast::<u64>().write_unaligned(lane);
        }
    }
}

#[inline(always)]
unsafe fn nonce_lanes(first: u64) -> V {
    unsafe { _mm512_add_epi64(set1(first), _mm512_setr_epi64(0, 1, 2, 3, 4, 5, 6, 7)) }
}

#[inline(always)]
unsafe fn zero_lanes_mask(lanes: V, filter: u64) -> u32 {
    unsafe { _mm512_testn_epi64_mask(lanes, set1(filter)) as u32 }
}

define_keccak_wide_kernels!(#[target_feature(enable = "avx512f,avx512vl")]);
