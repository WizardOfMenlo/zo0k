use crate::arch::blake3::wide::define_blake3_wide_kernels;
use std::arch::x86_64::*;

type V = __m128i;

pub(crate) const WAYS: usize = 4;

#[inline(always)]
unsafe fn add(a: V, b: V) -> V {
    unsafe { _mm_add_epi32(a, b) }
}

#[inline(always)]
unsafe fn xor(a: V, b: V) -> V {
    unsafe { _mm_xor_si128(a, b) }
}

#[inline(always)]
unsafe fn set1(word: u32) -> V {
    unsafe { _mm_set1_epi32(word as i32) }
}

#[inline(always)]
unsafe fn rot16(a: V) -> V {
    unsafe { _mm_shuffle_epi8(a, _mm_setr_epi8(2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13)) }
}

#[inline(always)]
unsafe fn rot12(a: V) -> V {
    unsafe { _mm_or_si128(_mm_srli_epi32::<12>(a), _mm_slli_epi32::<20>(a)) }
}

#[inline(always)]
unsafe fn rot8(a: V) -> V {
    unsafe { _mm_shuffle_epi8(a, _mm_setr_epi8(1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8, 13, 14, 15, 12)) }
}

#[inline(always)]
unsafe fn rot7(a: V) -> V {
    unsafe { _mm_or_si128(_mm_srli_epi32::<7>(a), _mm_slli_epi32::<25>(a)) }
}

#[inline(always)]
unsafe fn counter_lanes(first: u32) -> V {
    unsafe { _mm_add_epi32(_mm_set1_epi32(first as i32), _mm_setr_epi32(0, 1, 2, 3)) }
}

#[inline(always)]
unsafe fn load_words(words: &[u32; WAYS]) -> V {
    unsafe { _mm_loadu_si128(words.as_ptr().cast()) }
}

#[inline(always)]
unsafe fn quarter_rows(a: V, b: V, c: V, d: V) -> [V; 4] {
    unsafe {
        let (ab_low, ab_high) = (_mm_unpacklo_epi32(a, b), _mm_unpackhi_epi32(a, b));
        let (cd_low, cd_high) = (_mm_unpacklo_epi32(c, d), _mm_unpackhi_epi32(c, d));
        [
            _mm_unpacklo_epi64(ab_low, cd_low),
            _mm_unpackhi_epi64(ab_low, cd_low),
            _mm_unpacklo_epi64(ab_high, cd_high),
            _mm_unpackhi_epi64(ab_high, cd_high),
        ]
    }
}

#[inline(always)]
unsafe fn load_msg(base: *const u8, stride: usize) -> [V; 16] {
    unsafe {
        let mut m = [_mm_setzero_si128(); 16];
        for (quarter, words) in m.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let first = base.add(16 * quarter);
            *words = quarter_rows(
                _mm_loadu_si128(first.cast()),
                _mm_loadu_si128(first.add(stride).cast()),
                _mm_loadu_si128(first.add(2 * stride).cast()),
                _mm_loadu_si128(first.add(3 * stride).cast()),
            );
        }
        m
    }
}

#[inline(always)]
unsafe fn store_cv(cv: &[V; 8], out: *mut u8) {
    unsafe {
        let low = quarter_rows(cv[0], cv[1], cv[2], cv[3]);
        let high = quarter_rows(cv[4], cv[5], cv[6], cv[7]);
        for lane in 0..WAYS {
            _mm_storeu_si128(out.add(32 * lane).cast(), low[lane]);
            _mm_storeu_si128(out.add(32 * lane + 16).cast(), high[lane]);
        }
    }
}

#[inline(always)]
unsafe fn hit_mask(word: V, filter: u32) -> u32 {
    unsafe {
        let clear = _mm_cmpeq_epi32(_mm_and_si128(word, _mm_set1_epi32(filter as i32)), _mm_setzero_si128());
        _mm_movemask_ps(_mm_castsi128_ps(clear)) as u32
    }
}

define_blake3_wide_kernels!(#[target_feature(enable = "sse4.1,ssse3")]);
