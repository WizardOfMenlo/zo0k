use crate::arch::blake3::wide::define_blake3_wide_kernels;
use std::arch::x86_64::*;

type V = __m512i;

pub(crate) const WAYS: usize = 16;

#[inline(always)]
unsafe fn add(a: V, b: V) -> V {
    unsafe { _mm512_add_epi32(a, b) }
}

#[inline(always)]
unsafe fn xor(a: V, b: V) -> V {
    unsafe { _mm512_xor_si512(a, b) }
}

#[inline(always)]
unsafe fn set1(word: u32) -> V {
    unsafe { _mm512_set1_epi32(word as i32) }
}

#[inline(always)]
unsafe fn rot16(a: V) -> V {
    unsafe { _mm512_ror_epi32::<16>(a) }
}

#[inline(always)]
unsafe fn rot12(a: V) -> V {
    unsafe { _mm512_ror_epi32::<12>(a) }
}

#[inline(always)]
unsafe fn rot8(a: V) -> V {
    unsafe { _mm512_ror_epi32::<8>(a) }
}

#[inline(always)]
unsafe fn rot7(a: V) -> V {
    unsafe { _mm512_ror_epi32::<7>(a) }
}

#[inline(always)]
unsafe fn counter_lanes(first: u32) -> V {
    unsafe {
        let lanes = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        _mm512_add_epi32(_mm512_set1_epi32(first as i32), lanes)
    }
}

#[inline(always)]
unsafe fn load_words(words: &[u32; WAYS]) -> V {
    unsafe { _mm512_loadu_si512(words.as_ptr().cast()) }
}

#[inline(always)]
unsafe fn quarter_rows(a: V, b: V, c: V, d: V) -> [V; 4] {
    unsafe {
        let (ab_low, ab_high) = (_mm512_unpacklo_epi32(a, b), _mm512_unpackhi_epi32(a, b));
        let (cd_low, cd_high) = (_mm512_unpacklo_epi32(c, d), _mm512_unpackhi_epi32(c, d));
        [
            _mm512_unpacklo_epi64(ab_low, cd_low),
            _mm512_unpackhi_epi64(ab_low, cd_low),
            _mm512_unpacklo_epi64(ab_high, cd_high),
            _mm512_unpackhi_epi64(ab_high, cd_high),
        ]
    }
}

#[inline(always)]
unsafe fn load_quarter(base: *const u8, stride: usize) -> [V; 4] {
    unsafe {
        quarter_rows(
            _mm512_loadu_si512(base.cast()),
            _mm512_loadu_si512(base.add(stride).cast()),
            _mm512_loadu_si512(base.add(2 * stride).cast()),
            _mm512_loadu_si512(base.add(3 * stride).cast()),
        )
    }
}

#[inline(always)]
unsafe fn merge_quarters(low: &[V; 4], high: &[V; 4]) -> [V; 8] {
    unsafe {
        [
            _mm512_shuffle_i32x4::<0x88>(low[0], high[0]),
            _mm512_shuffle_i32x4::<0x88>(low[1], high[1]),
            _mm512_shuffle_i32x4::<0x88>(low[2], high[2]),
            _mm512_shuffle_i32x4::<0x88>(low[3], high[3]),
            _mm512_shuffle_i32x4::<0xdd>(low[0], high[0]),
            _mm512_shuffle_i32x4::<0xdd>(low[1], high[1]),
            _mm512_shuffle_i32x4::<0xdd>(low[2], high[2]),
            _mm512_shuffle_i32x4::<0xdd>(low[3], high[3]),
        ]
    }
}

#[inline(always)]
unsafe fn load_msg(base: *const u8, stride: usize) -> [V; 16] {
    unsafe {
        let low = merge_quarters(&load_quarter(base, stride), &load_quarter(base.add(4 * stride), stride));
        let high = merge_quarters(
            &load_quarter(base.add(8 * stride), stride),
            &load_quarter(base.add(12 * stride), stride),
        );
        let mut m = [_mm512_setzero_si512(); 16];
        for word in 0..8 {
            m[word] = _mm512_shuffle_i32x4::<0x88>(low[word], high[word]);
            m[8 + word] = _mm512_shuffle_i32x4::<0xdd>(low[word], high[word]);
        }
        m
    }
}

#[inline(always)]
unsafe fn store_cv(cv: &[V; 8], out: *mut u8) {
    unsafe {
        let low = quarter_rows(cv[0], cv[1], cv[2], cv[3]);
        let high = quarter_rows(cv[4], cv[5], cv[6], cv[7]);
        let near = _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11);
        let far = _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15);
        for lane in 0..4 {
            let digests = _mm512_permutex2var_epi64(low[lane], near, high[lane]);
            _mm256_storeu_si256(out.add(32 * lane).cast(), _mm512_castsi512_si256(digests));
            _mm256_storeu_si256(out.add(32 * (4 + lane)).cast(), _mm512_extracti64x4_epi64::<1>(digests));
            let digests = _mm512_permutex2var_epi64(low[lane], far, high[lane]);
            _mm256_storeu_si256(out.add(32 * (8 + lane)).cast(), _mm512_castsi512_si256(digests));
            _mm256_storeu_si256(out.add(32 * (12 + lane)).cast(), _mm512_extracti64x4_epi64::<1>(digests));
        }
    }
}

#[inline(always)]
unsafe fn hit_mask(word: V, filter: u32) -> u32 {
    unsafe { _mm512_testn_epi32_mask(word, _mm512_set1_epi32(filter as i32)) as u32 }
}

define_blake3_wide_kernels!(#[target_feature(enable = "avx512f,avx512vl")]);
