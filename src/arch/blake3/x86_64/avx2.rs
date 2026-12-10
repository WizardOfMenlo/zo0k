use crate::arch::blake3::wide::define_blake3_wide_kernels;
use std::arch::x86_64::*;

type V = __m256i;

pub(crate) const WAYS: usize = 8;

#[inline(always)]
unsafe fn add(a: V, b: V) -> V {
    unsafe { _mm256_add_epi32(a, b) }
}

#[inline(always)]
unsafe fn xor(a: V, b: V) -> V {
    unsafe { _mm256_xor_si256(a, b) }
}

#[inline(always)]
unsafe fn set1(word: u32) -> V {
    unsafe { _mm256_set1_epi32(word as i32) }
}

#[inline(always)]
unsafe fn rot16(a: V) -> V {
    unsafe {
        let bytes = _mm_setr_epi8(2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13);
        _mm256_shuffle_epi8(a, _mm256_broadcastsi128_si256(bytes))
    }
}

#[inline(always)]
unsafe fn rot12(a: V) -> V {
    unsafe { _mm256_or_si256(_mm256_srli_epi32::<12>(a), _mm256_slli_epi32::<20>(a)) }
}

#[inline(always)]
unsafe fn rot8(a: V) -> V {
    unsafe {
        let bytes = _mm_setr_epi8(1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8, 13, 14, 15, 12);
        _mm256_shuffle_epi8(a, _mm256_broadcastsi128_si256(bytes))
    }
}

#[inline(always)]
unsafe fn rot7(a: V) -> V {
    unsafe { _mm256_or_si256(_mm256_srli_epi32::<7>(a), _mm256_slli_epi32::<25>(a)) }
}

#[inline(always)]
unsafe fn counter_lanes(first: u32) -> V {
    unsafe { _mm256_add_epi32(_mm256_set1_epi32(first as i32), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7)) }
}

#[inline(always)]
unsafe fn load_words(words: &[u32; WAYS]) -> V {
    unsafe { _mm256_loadu_si256(words.as_ptr().cast()) }
}

#[inline(always)]
unsafe fn quarter_rows(a: V, b: V, c: V, d: V) -> [V; 4] {
    unsafe {
        let (ab_low, ab_high) = (_mm256_unpacklo_epi32(a, b), _mm256_unpackhi_epi32(a, b));
        let (cd_low, cd_high) = (_mm256_unpacklo_epi32(c, d), _mm256_unpackhi_epi32(c, d));
        [
            _mm256_unpacklo_epi64(ab_low, cd_low),
            _mm256_unpackhi_epi64(ab_low, cd_low),
            _mm256_unpacklo_epi64(ab_high, cd_high),
            _mm256_unpackhi_epi64(ab_high, cd_high),
        ]
    }
}

#[inline(always)]
unsafe fn transpose(rows: &[V; 8]) -> [V; 8] {
    unsafe {
        let low = quarter_rows(rows[0], rows[1], rows[2], rows[3]);
        let high = quarter_rows(rows[4], rows[5], rows[6], rows[7]);
        [
            _mm256_permute2x128_si256::<0x20>(low[0], high[0]),
            _mm256_permute2x128_si256::<0x20>(low[1], high[1]),
            _mm256_permute2x128_si256::<0x20>(low[2], high[2]),
            _mm256_permute2x128_si256::<0x20>(low[3], high[3]),
            _mm256_permute2x128_si256::<0x31>(low[0], high[0]),
            _mm256_permute2x128_si256::<0x31>(low[1], high[1]),
            _mm256_permute2x128_si256::<0x31>(low[2], high[2]),
            _mm256_permute2x128_si256::<0x31>(low[3], high[3]),
        ]
    }
}

#[inline(always)]
unsafe fn load_rows(base: *const u8, stride: usize) -> [V; 8] {
    unsafe {
        [
            _mm256_loadu_si256(base.cast()),
            _mm256_loadu_si256(base.add(stride).cast()),
            _mm256_loadu_si256(base.add(2 * stride).cast()),
            _mm256_loadu_si256(base.add(3 * stride).cast()),
            _mm256_loadu_si256(base.add(4 * stride).cast()),
            _mm256_loadu_si256(base.add(5 * stride).cast()),
            _mm256_loadu_si256(base.add(6 * stride).cast()),
            _mm256_loadu_si256(base.add(7 * stride).cast()),
        ]
    }
}

#[inline(always)]
unsafe fn load_msg(base: *const u8, stride: usize) -> [V; 16] {
    unsafe {
        let mut m = [_mm256_setzero_si256(); 16];
        let (low, high) = m.split_at_mut(8);
        low.copy_from_slice(&transpose(&load_rows(base, stride)));
        high.copy_from_slice(&transpose(&load_rows(base.add(32), stride)));
        m
    }
}

#[inline(always)]
unsafe fn store_cv(cv: &[V; 8], out: *mut u8) {
    unsafe {
        let digests = transpose(cv);
        for (lane, &digest) in digests.iter().enumerate() {
            _mm256_storeu_si256(out.add(32 * lane).cast(), digest);
        }
    }
}

#[inline(always)]
unsafe fn hit_mask(word: V, filter: u32) -> u32 {
    unsafe {
        let masked = _mm256_and_si256(word, _mm256_set1_epi32(filter as i32));
        let clear = _mm256_cmpeq_epi32(masked, _mm256_setzero_si256());
        _mm256_movemask_ps(_mm256_castsi256_ps(clear)) as u32
    }
}

define_blake3_wide_kernels!(#[target_feature(enable = "avx2")]);
