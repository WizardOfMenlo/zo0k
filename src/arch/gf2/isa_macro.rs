macro_rules! define_gf2_isa_kernels {
    ($lane:ty $(, $(#[$attr:meta])+)?) => {
        use crate::arch::gf2::kernels_128 as k128;
        use crate::arch::gf2::kernels_256 as k256;
        use crate::arch::gf2::lane128::{self, KernelHooks, Mul128};
        use crate::field::{Gf2_128, Gf2_256};
        use std::mem::MaybeUninit;

        #[derive(Clone, Copy)]
        struct Hooks;

        #[inline(never)]
        $($(#[$attr])+)?
        unsafe fn radix8_rows_compact_impl(
            rows: &mut [[<$lane as lane128::Lane128>::V; 8]],
            m4: Mul128<$lane>,
            m2_0: Mul128<$lane>,
            m1_0: Mul128<$lane>,
            p2: Mul128<$lane>,
            p4: Mul128<$lane>,
        ) {
            unsafe { lane128::radix8_rows_compact_body(rows, m4, m2_0, m1_0, p2, p4) };
        }

        #[inline(never)]
        $($(#[$attr])+)?
        unsafe fn radix8_rows_partial_impl(
            rows: &mut [[<$lane as lane128::Lane128>::V; 8]],
            m4: Mul128<$lane>,
            m2_0: Mul128<$lane>,
            m1_0: Mul128<$lane>,
            p2: Mul128<$lane>,
            p4: Mul128<$lane>,
            octants: usize,
        ) {
            unsafe { lane128::radix8_rows_partial_body(rows, m4, m2_0, m1_0, p2, p4, octants) };
        }

        #[inline(never)]
        $($(#[$attr])+)?
        unsafe fn eval_horner_blocked_128_impl(coefficients: &[Gf2_128], x: u128) -> Gf2_128 {
            unsafe { k128::eval_horner_blocked_body::<$lane>(coefficients, x) }
        }

        #[inline(never)]
        $($(#[$attr])+)?
        unsafe fn eval_horner_blocked_base_256_impl(coefficients: &[Gf2_256], x: u128) -> Gf2_256 {
            unsafe { k256::eval_horner_blocked_base_body::<$lane>(coefficients, x) }
        }

        #[inline(never)]
        $($(#[$attr])+)?
        unsafe fn eval_horner_blocked_full_256_impl(coefficients: &[Gf2_256], x: Gf2_256) -> Gf2_256 {
            unsafe { k256::eval_horner_blocked_full_body::<$lane>(coefficients, x) }
        }

        #[inline(never)]
        #[allow(clippy::too_many_arguments)]
        $($(#[$attr])+)?
        unsafe fn copy_radix8_full_128_impl(
            novel_low: [&[Gf2_128]; 8],
            novel_high: [&[Gf2_128]; 8],
            dst: &mut [&mut [MaybeUninit<Gf2_128>]],
            len: usize,
            pw_eff: Mul128<$lane>,
            m4: Mul128<$lane>,
            m2_0: Mul128<$lane>,
            m1_0: Mul128<$lane>,
            p2: Mul128<$lane>,
            p4: Mul128<$lane>,
        ) {
            unsafe {
                k128::copy_radix8_full_body::<$lane, Hooks>(
                    novel_low, novel_high, dst, len, pw_eff, m4, m2_0, m1_0, p2, p4,
                )
            };
        }

        #[inline(never)]
        #[allow(clippy::too_many_arguments)]
        $($(#[$attr])+)?
        unsafe fn copy_radix8_ragged_128_impl(
            novel_low: [&[Gf2_128]; 8],
            novel_high: [&[Gf2_128]; 8],
            dst: &mut [&mut [MaybeUninit<Gf2_128>]],
            start: usize,
            end: usize,
            pw_eff: Mul128<$lane>,
            tw: &[Mul128<$lane>; 5],
        ) {
            unsafe { k128::copy_radix8_ragged_body(novel_low, novel_high, dst, start, end, pw_eff, tw) };
        }

        #[inline(never)]
        $($(#[$attr])+)?
        unsafe fn copy_radix8_pure_8_128_impl(
            novel_low: [&[Gf2_128]; 8],
            dst: &mut [&mut [MaybeUninit<Gf2_128>]],
            start: usize,
            end: usize,
            tw: &[Mul128<$lane>; 5],
        ) {
            unsafe { k128::copy_radix8_pure_8_body(novel_low, dst, start, end, tw) };
        }

        #[inline(never)]
        $($(#[$attr])+)?
        unsafe fn copy_radix8_pure_partial_128_impl(
            novel_low: [&[Gf2_128]; 8],
            dst: &mut [&mut [MaybeUninit<Gf2_128>]],
            start: usize,
            end: usize,
            tw: &[Mul128<$lane>; 5],
        ) {
            unsafe { k128::copy_radix8_pure_partial_body(novel_low, dst, start, end, tw) };
        }

        #[inline(never)]
        $($(#[$attr])+)?
        unsafe fn copy_radix8_strided_8_zero_128_impl(
            src: &[Gf2_128],
            src_stride: usize,
            dst: &mut [MaybeUninit<Gf2_128>],
            dst_stride: usize,
            len: usize,
            tw: &[(u128, u128); 5],
        ) {
            unsafe { k128::copy_radix8_strided_8_zero_body::<$lane>(src, src_stride, dst, dst_stride, len, tw) };
        }

        #[inline(never)]
        $($(#[$attr])+)?
        unsafe fn copy_radix8_strided_8_nonzero_128_impl(
            src: &[Gf2_128],
            src_stride: usize,
            dst: &mut [MaybeUninit<Gf2_128>],
            dst_stride: usize,
            len: usize,
            tw: &[(u128, u128); 5],
        ) {
            unsafe {
                k128::copy_radix8_strided_8_nonzero_body::<$lane>(src, src_stride, dst, dst_stride, len, tw)
            };
        }

        #[inline(never)]
        $($(#[$attr])+)?
        unsafe fn copy_radix8_from_strided_zero_128_impl(
            src: &[Gf2_128],
            src_stride: usize,
            dst: [&mut [MaybeUninit<Gf2_128>]; 8],
            tw: &[(u128, u128); 5],
        ) {
            unsafe { k128::copy_radix8_from_strided_zero_body::<$lane>(src, src_stride, dst, tw) };
        }

        #[inline(never)]
        $($(#[$attr])+)?
        unsafe fn copy_radix8_from_strided_nonzero_128_impl(
            src: &[Gf2_128],
            src_stride: usize,
            dst: [&mut [MaybeUninit<Gf2_128>]; 8],
            tw: &[(u128, u128); 5],
        ) {
            unsafe { k128::copy_radix8_from_strided_nonzero_body::<$lane>(src, src_stride, dst, tw) };
        }

        #[inline(never)]
        $($(#[$attr])+)?
        unsafe fn copy_radix8_to_strided_zero_128_impl(
            src: [&[Gf2_128]; 8],
            dst: &mut [MaybeUninit<Gf2_128>],
            dst_stride: usize,
            tw: &[(u128, u128); 5],
        ) {
            unsafe { k128::copy_radix8_to_strided_zero_body::<$lane>(src, dst, dst_stride, tw) };
        }

        #[inline(never)]
        $($(#[$attr])+)?
        unsafe fn copy_radix8_to_strided_nonzero_128_impl(
            src: [&[Gf2_128]; 8],
            dst: &mut [MaybeUninit<Gf2_128>],
            dst_stride: usize,
            tw: &[(u128, u128); 5],
        ) {
            unsafe { k128::copy_radix8_to_strided_nonzero_body::<$lane>(src, dst, dst_stride, tw) };
        }

        #[inline(never)]
        #[allow(clippy::too_many_arguments)]
        $($(#[$attr])+)?
        unsafe fn copy_radix8_full_256_impl(
            novel_low: [&[Gf2_256]; 8],
            novel_high: [&[Gf2_256]; 8],
            dst: &mut [&mut [MaybeUninit<Gf2_256>]],
            len: usize,
            pw_eff: Mul128<$lane>,
            m4: Mul128<$lane>,
            m2_0: Mul128<$lane>,
            m1_0: Mul128<$lane>,
            p2: Mul128<$lane>,
            p4: Mul128<$lane>,
        ) {
            unsafe {
                k256::copy_radix8_full_body::<$lane, Hooks>(
                    novel_low, novel_high, dst, len, pw_eff, m4, m2_0, m1_0, p2, p4,
                )
            };
        }

        #[inline(never)]
        #[allow(clippy::too_many_arguments)]
        $($(#[$attr])+)?
        unsafe fn copy_radix8_ragged_256_impl(
            novel_low: [&[Gf2_256]; 8],
            novel_high: [&[Gf2_256]; 8],
            dst: &mut [&mut [MaybeUninit<Gf2_256>]],
            start: usize,
            end: usize,
            pw_eff: Mul128<$lane>,
            tw: &[Mul128<$lane>; 5],
        ) {
            unsafe { k256::copy_radix8_ragged_body(novel_low, novel_high, dst, start, end, pw_eff, tw) };
        }

        #[inline(never)]
        $($(#[$attr])+)?
        unsafe fn copy_radix8_pure_8_256_impl(
            novel_low: [&[Gf2_256]; 8],
            dst: &mut [&mut [MaybeUninit<Gf2_256>]],
            start: usize,
            end: usize,
            tw: &[Mul128<$lane>; 5],
        ) {
            unsafe { k256::copy_radix8_pure_8_body(novel_low, dst, start, end, tw) };
        }

        #[inline(never)]
        $($(#[$attr])+)?
        unsafe fn copy_radix8_pure_partial_256_impl(
            novel_low: [&[Gf2_256]; 8],
            dst: &mut [&mut [MaybeUninit<Gf2_256>]],
            start: usize,
            end: usize,
            tw: &[Mul128<$lane>; 5],
        ) {
            unsafe { k256::copy_radix8_pure_partial_body(novel_low, dst, start, end, tw) };
        }

        #[inline(never)]
        $($(#[$attr])+)?
        unsafe fn copy_radix8_strided_8_zero_256_impl(
            src: &[Gf2_256],
            src_stride: usize,
            dst: &mut [MaybeUninit<Gf2_256>],
            dst_stride: usize,
            len: usize,
            tw: &[(u128, u128); 5],
        ) {
            unsafe { k256::copy_radix8_strided_8_zero_body::<$lane>(src, src_stride, dst, dst_stride, len, tw) };
        }

        #[inline(never)]
        $($(#[$attr])+)?
        unsafe fn copy_radix8_strided_8_nonzero_256_impl(
            src: &[Gf2_256],
            src_stride: usize,
            dst: &mut [MaybeUninit<Gf2_256>],
            dst_stride: usize,
            len: usize,
            tw: &[(u128, u128); 5],
        ) {
            unsafe {
                k256::copy_radix8_strided_8_nonzero_body::<$lane>(src, src_stride, dst, dst_stride, len, tw)
            };
        }

        #[inline(never)]
        $($(#[$attr])+)?
        unsafe fn copy_radix8_from_strided_zero_256_impl(
            src: &[Gf2_256],
            src_stride: usize,
            dst: [&mut [MaybeUninit<Gf2_256>]; 8],
            tw: &[(u128, u128); 5],
        ) {
            unsafe { k256::copy_radix8_from_strided_zero_body::<$lane>(src, src_stride, dst, tw) };
        }

        #[inline(never)]
        $($(#[$attr])+)?
        unsafe fn copy_radix8_from_strided_nonzero_256_impl(
            src: &[Gf2_256],
            src_stride: usize,
            dst: [&mut [MaybeUninit<Gf2_256>]; 8],
            tw: &[(u128, u128); 5],
        ) {
            unsafe { k256::copy_radix8_from_strided_nonzero_body::<$lane>(src, src_stride, dst, tw) };
        }

        #[inline(never)]
        $($(#[$attr])+)?
        unsafe fn copy_radix8_to_strided_zero_256_impl(
            src: [&[Gf2_256]; 8],
            dst: &mut [MaybeUninit<Gf2_256>],
            dst_stride: usize,
            tw: &[(u128, u128); 5],
        ) {
            unsafe { k256::copy_radix8_to_strided_zero_body::<$lane>(src, dst, dst_stride, tw) };
        }

        #[inline(never)]
        $($(#[$attr])+)?
        unsafe fn copy_radix8_to_strided_nonzero_256_impl(
            src: [&[Gf2_256]; 8],
            dst: &mut [MaybeUninit<Gf2_256>],
            dst_stride: usize,
            tw: &[(u128, u128); 5],
        ) {
            unsafe { k256::copy_radix8_to_strided_nonzero_body::<$lane>(src, dst, dst_stride, tw) };
        }

        #[inline(never)]
        $($(#[$attr])+)?
        unsafe fn radix8_stride8_chunk_256_impl<const TRANSPOSE: bool>(
            chunk: &mut [Gf2_256; 64],
            twiddles: &[Mul128<$lane>; 5],
        ) {
            unsafe { k256::radix8_stride8_chunk_body::<$lane, TRANSPOSE>(chunk, twiddles) };
        }

        impl KernelHooks<$lane> for Hooks {
            #[inline(always)]
            unsafe fn radix8_rows_compact(
                rows: &mut [[<$lane as lane128::Lane128>::V; 8]],
                m4: Mul128<$lane>,
                m2_0: Mul128<$lane>,
                m1_0: Mul128<$lane>,
                p2: Mul128<$lane>,
                p4: Mul128<$lane>,
            ) {
                unsafe { radix8_rows_compact_impl(rows, m4, m2_0, m1_0, p2, p4) };
            }

            #[inline(always)]
            unsafe fn radix8_rows_partial(
                rows: &mut [[<$lane as lane128::Lane128>::V; 8]],
                m4: Mul128<$lane>,
                m2_0: Mul128<$lane>,
                m1_0: Mul128<$lane>,
                p2: Mul128<$lane>,
                p4: Mul128<$lane>,
                octants: usize,
            ) {
                unsafe { radix8_rows_partial_impl(rows, m4, m2_0, m1_0, p2, p4, octants) };
            }

            #[inline(always)]
            unsafe fn eval_horner_blocked_128(coefficients: &[Gf2_128], x: u128) -> Gf2_128 {
                unsafe { eval_horner_blocked_128_impl(coefficients, x) }
            }

            #[inline(always)]
            unsafe fn eval_horner_blocked_base_256(coefficients: &[Gf2_256], x: u128) -> Gf2_256 {
                unsafe { eval_horner_blocked_base_256_impl(coefficients, x) }
            }

            #[inline(always)]
            unsafe fn eval_horner_blocked_full_256(coefficients: &[Gf2_256], x: Gf2_256) -> Gf2_256 {
                unsafe { eval_horner_blocked_full_256_impl(coefficients, x) }
            }

            #[inline(always)]
            unsafe fn copy_radix8_full_128(
                novel_low: [&[Gf2_128]; 8],
                novel_high: [&[Gf2_128]; 8],
                dst: &mut [&mut [MaybeUninit<Gf2_128>]],
                len: usize,
                pw_eff: Mul128<$lane>,
                m4: Mul128<$lane>,
                m2_0: Mul128<$lane>,
                m1_0: Mul128<$lane>,
                p2: Mul128<$lane>,
                p4: Mul128<$lane>,
            ) {
                unsafe {
                    copy_radix8_full_128_impl(novel_low, novel_high, dst, len, pw_eff, m4, m2_0, m1_0, p2, p4)
                };
            }

            #[inline(always)]
            unsafe fn copy_radix8_ragged_128(
                novel_low: [&[Gf2_128]; 8],
                novel_high: [&[Gf2_128]; 8],
                dst: &mut [&mut [MaybeUninit<Gf2_128>]],
                start: usize,
                end: usize,
                pw_eff: Mul128<$lane>,
                tw: &[Mul128<$lane>; 5],
            ) {
                unsafe { copy_radix8_ragged_128_impl(novel_low, novel_high, dst, start, end, pw_eff, tw) };
            }

            #[inline(always)]
            unsafe fn copy_radix8_pure_8_128(
                novel_low: [&[Gf2_128]; 8],
                dst: &mut [&mut [MaybeUninit<Gf2_128>]],
                start: usize,
                end: usize,
                tw: &[Mul128<$lane>; 5],
            ) {
                unsafe { copy_radix8_pure_8_128_impl(novel_low, dst, start, end, tw) };
            }

            #[inline(always)]
            unsafe fn copy_radix8_pure_partial_128(
                novel_low: [&[Gf2_128]; 8],
                dst: &mut [&mut [MaybeUninit<Gf2_128>]],
                start: usize,
                end: usize,
                tw: &[Mul128<$lane>; 5],
            ) {
                unsafe { copy_radix8_pure_partial_128_impl(novel_low, dst, start, end, tw) };
            }

            #[inline(always)]
            unsafe fn copy_radix8_strided_8_zero_128(
                src: &[Gf2_128],
                src_stride: usize,
                dst: &mut [MaybeUninit<Gf2_128>],
                dst_stride: usize,
                len: usize,
                tw: &[(u128, u128); 5],
            ) {
                unsafe { copy_radix8_strided_8_zero_128_impl(src, src_stride, dst, dst_stride, len, tw) };
            }

            #[inline(always)]
            unsafe fn copy_radix8_strided_8_nonzero_128(
                src: &[Gf2_128],
                src_stride: usize,
                dst: &mut [MaybeUninit<Gf2_128>],
                dst_stride: usize,
                len: usize,
                tw: &[(u128, u128); 5],
            ) {
                unsafe { copy_radix8_strided_8_nonzero_128_impl(src, src_stride, dst, dst_stride, len, tw) };
            }

            #[inline(always)]
            unsafe fn copy_radix8_full_256(
                novel_low: [&[Gf2_256]; 8],
                novel_high: [&[Gf2_256]; 8],
                dst: &mut [&mut [MaybeUninit<Gf2_256>]],
                len: usize,
                pw_eff: Mul128<$lane>,
                m4: Mul128<$lane>,
                m2_0: Mul128<$lane>,
                m1_0: Mul128<$lane>,
                p2: Mul128<$lane>,
                p4: Mul128<$lane>,
            ) {
                unsafe {
                    copy_radix8_full_256_impl(novel_low, novel_high, dst, len, pw_eff, m4, m2_0, m1_0, p2, p4)
                };
            }

            #[inline(always)]
            unsafe fn copy_radix8_ragged_256(
                novel_low: [&[Gf2_256]; 8],
                novel_high: [&[Gf2_256]; 8],
                dst: &mut [&mut [MaybeUninit<Gf2_256>]],
                start: usize,
                end: usize,
                pw_eff: Mul128<$lane>,
                tw: &[Mul128<$lane>; 5],
            ) {
                unsafe { copy_radix8_ragged_256_impl(novel_low, novel_high, dst, start, end, pw_eff, tw) };
            }

            #[inline(always)]
            unsafe fn copy_radix8_pure_8_256(
                novel_low: [&[Gf2_256]; 8],
                dst: &mut [&mut [MaybeUninit<Gf2_256>]],
                start: usize,
                end: usize,
                tw: &[Mul128<$lane>; 5],
            ) {
                unsafe { copy_radix8_pure_8_256_impl(novel_low, dst, start, end, tw) };
            }

            #[inline(always)]
            unsafe fn copy_radix8_pure_partial_256(
                novel_low: [&[Gf2_256]; 8],
                dst: &mut [&mut [MaybeUninit<Gf2_256>]],
                start: usize,
                end: usize,
                tw: &[Mul128<$lane>; 5],
            ) {
                unsafe { copy_radix8_pure_partial_256_impl(novel_low, dst, start, end, tw) };
            }

            #[inline(always)]
            unsafe fn copy_radix8_strided_8_zero_256(
                src: &[Gf2_256],
                src_stride: usize,
                dst: &mut [MaybeUninit<Gf2_256>],
                dst_stride: usize,
                len: usize,
                tw: &[(u128, u128); 5],
            ) {
                unsafe { copy_radix8_strided_8_zero_256_impl(src, src_stride, dst, dst_stride, len, tw) };
            }

            #[inline(always)]
            unsafe fn copy_radix8_strided_8_nonzero_256(
                src: &[Gf2_256],
                src_stride: usize,
                dst: &mut [MaybeUninit<Gf2_256>],
                dst_stride: usize,
                len: usize,
                tw: &[(u128, u128); 5],
            ) {
                unsafe { copy_radix8_strided_8_nonzero_256_impl(src, src_stride, dst, dst_stride, len, tw) };
            }

            #[inline(always)]
            unsafe fn radix8_stride8_chunk_256<const TRANSPOSE: bool>(
                chunk: &mut [Gf2_256; 64],
                twiddles: &[Mul128<$lane>; 5],
            ) {
                unsafe { radix8_stride8_chunk_256_impl::<TRANSPOSE>(chunk, twiddles) };
            }
        }

        $($(#[$attr])+)?
        pub(crate) unsafe fn inner_product_128(a: &[Gf2_128], b: &[Gf2_128]) -> Gf2_128 {
            unsafe { k128::inner_product::<$lane>(a, b) }
        }

        $($(#[$attr])+)?
        pub(crate) unsafe fn round_coefficients_128(
            a_low: &[Gf2_128],
            a_high: &[Gf2_128],
            b_low: &[Gf2_128],
            b_high: &[Gf2_128],
        ) -> (Gf2_128, Gf2_128) {
            unsafe { k128::round_coefficients::<$lane>(a_low, a_high, b_low, b_high) }
        }

        $($(#[$attr])+)?
        pub(crate) unsafe fn fold_slice_128(low: &mut [Gf2_128], high: &[Gf2_128], challenge: Gf2_128) {
            unsafe { k128::fold_slice::<$lane>(low, high, challenge) };
        }

        $($(#[$attr])+)?
        pub(crate) unsafe fn eq_extend_uninit_128(
            low: &mut [Gf2_128],
            high: &mut [MaybeUninit<Gf2_128>],
            coordinate: Gf2_128,
        ) {
            unsafe { k128::eq_extend_uninit::<$lane>(low, high, coordinate) };
        }

        $($(#[$attr])+)?
        pub(crate) unsafe fn add_scaled_slice_128(dst: &mut [Gf2_128], src: &[Gf2_128], scale: Gf2_128) {
            unsafe { k128::add_scaled_slice::<$lane>(dst, src, scale) };
        }

        $($(#[$attr])+)?
        pub(crate) unsafe fn scale_slice_128(dst: &mut [Gf2_128], scale: Gf2_128) {
            unsafe { k128::scale_slice::<$lane>(dst, scale) };
        }

        $($(#[$attr])+)?
        pub(crate) unsafe fn scale_to_uninit_128(
            dst: &mut [MaybeUninit<Gf2_128>],
            src: &[Gf2_128],
            scale: Gf2_128,
        ) {
            unsafe { k128::scale_to_uninit::<$lane>(dst, src, scale) };
        }

        #[allow(clippy::too_many_arguments)]
        $($(#[$attr])+)?
        pub(crate) unsafe fn add_scaled_4_slice_128(
            dst: &mut [Gf2_128],
            s0: &[Gf2_128],
            w0: Gf2_128,
            s1: &[Gf2_128],
            w1: Gf2_128,
            s2: &[Gf2_128],
            w2: Gf2_128,
            s3: &[Gf2_128],
            w3: Gf2_128,
        ) {
            unsafe { k128::add_scaled_4_slice::<$lane>(dst, s0, w0, s1, w1, s2, w2, s3, w3) };
        }

        $($(#[$attr])+)?
        pub(crate) unsafe fn add_powers_slice_128(target: &mut [Gf2_128], x: Gf2_128, scale: Gf2_128) {
            unsafe { k128::add_powers_slice::<$lane>(target, x, scale) };
        }

        $($(#[$attr])+)?
        pub(crate) unsafe fn xor_slice_128(dst: &mut [Gf2_128], src: &[Gf2_128]) {
            unsafe { k128::xor_slice::<$lane>(dst, src) };
        }

        $($(#[$attr])+)?
        pub(crate) unsafe fn eval_horner_base_128(coefficients: &[Gf2_128], x: u128) -> Gf2_128 {
            unsafe { k128::eval_horner_base::<$lane, Hooks>(coefficients, x) }
        }

        $($(#[$attr])+)?
        pub(crate) unsafe fn butterfly_slice_128(low: &mut [Gf2_128], high: &mut [Gf2_128], twiddle: u128) {
            unsafe { k128::butterfly_slice::<$lane>(low, high, twiddle) };
        }

        $($(#[$attr])+)?
        pub(crate) unsafe fn butterfly_radix4_128(
            v0: &mut [Gf2_128],
            v1: &mut [Gf2_128],
            v2: &mut [Gf2_128],
            v3: &mut [Gf2_128],
            w: u128,
            w0: u128,
            w1: u128,
        ) {
            unsafe { k128::butterfly_radix4::<$lane>(v0, v1, v2, v3, w, w0, w1) };
        }

        $($(#[$attr])+)?
        pub(crate) unsafe fn butterfly_radix8_steps_128(
            values: &mut [Gf2_128],
            base4: u128,
            base2: u128,
            base1: u128,
            steps: &[[(u128, u128); 16]; 3],
        ) {
            unsafe { k128::radix8_steps::<$lane, false>(values, base4, base2, base1, steps) };
        }

        $($(#[$attr])+)?
        pub(crate) unsafe fn butterfly_radix8_stride8_128(
            values: &mut [Gf2_128],
            base4: u128,
            base2: u128,
            base1: u128,
            steps: &[[(u128, u128); 16]; 3],
        ) {
            unsafe { k128::radix8_stride8::<$lane, false>(values, base4, base2, base1, steps) };
        }

        $($(#[$attr])+)?
        pub(crate) unsafe fn butterfly_radix8_octants_128(
            octants: [&mut [Gf2_128]; 8],
            w4: u128,
            w2: [u128; 2],
            w1: [u128; 4],
        ) {
            unsafe { k128::butterfly_radix8_octants::<$lane>(octants, w4, w2, w1) };
        }

        $($(#[$attr])+)?
        pub(crate) unsafe fn butterfly_radix8_outer_128(
            values: &mut [Gf2_128],
            w4: u128,
            w2_0: u128,
            w2_1: u128,
            w1: [u128; 4],
        ) {
            unsafe { k128::butterfly_radix8_outer::<$lane>(values, w4, w2_0, w2_1, w1) };
        }

        $($(#[$attr])+)?
        pub(crate) unsafe fn copy_radix8_strided_uninit_128(
            src: &[Gf2_128],
            src_stride: usize,
            dst: &mut [MaybeUninit<Gf2_128>],
            dst_stride: usize,
            len: usize,
            tw: &[(u128, u128); 5],
            zero_prefix: bool,
        ) {
            if zero_prefix {
                unsafe { copy_radix8_strided_8_zero_128_impl(src, src_stride, dst, dst_stride, len, tw) };
            } else {
                unsafe { copy_radix8_strided_8_nonzero_128_impl(src, src_stride, dst, dst_stride, len, tw) };
            }
        }

        $($(#[$attr])+)?
        pub(crate) unsafe fn copy_radix8_from_strided_uninit_128(
            src: &[Gf2_128],
            src_stride: usize,
            dst: [&mut [MaybeUninit<Gf2_128>]; 8],
            tw: &[(u128, u128); 5],
            zero_prefix: bool,
        ) {
            if zero_prefix {
                unsafe { copy_radix8_from_strided_zero_128_impl(src, src_stride, dst, tw) };
            } else {
                unsafe { copy_radix8_from_strided_nonzero_128_impl(src, src_stride, dst, tw) };
            }
        }

        $($(#[$attr])+)?
        pub(crate) unsafe fn copy_radix8_to_strided_uninit_128(
            src: [&[Gf2_128]; 8],
            dst: &mut [MaybeUninit<Gf2_128>],
            dst_stride: usize,
            tw: &[(u128, u128); 5],
            zero_prefix: bool,
        ) {
            if zero_prefix {
                unsafe { copy_radix8_to_strided_zero_128_impl(src, dst, dst_stride, tw) };
            } else {
                unsafe { copy_radix8_to_strided_nonzero_128_impl(src, dst, dst_stride, tw) };
            }
        }

        #[allow(clippy::too_many_arguments)]
        $($(#[$attr])+)?
        pub(crate) unsafe fn copy_half_radix8_octants_uninit_128(
            novel_low: [&[Gf2_128]; 8],
            novel_high: [&[Gf2_128]; 8],
            dst: &mut [&mut [MaybeUninit<Gf2_128>]],
            w_eff: u128,
            w4: u128,
            w2: [u128; 2],
            w1: [u128; 4],
        ) {
            unsafe {
                k128::copy_half_radix8_octants_uninit::<$lane, Hooks>(
                    novel_low, novel_high, dst, w_eff, w4, w2, w1,
                )
            };
        }

        #[allow(clippy::too_many_arguments)]
        $($(#[$attr])+)?
        pub(crate) unsafe fn copy_half_radix8_partial_uninit_128(
            novel_low: &[Gf2_128],
            novel_high: &[Gf2_128],
            dst: &mut [MaybeUninit<Gf2_128>],
            octants: usize,
            w_eff: u128,
            w4: u128,
            w2: [u128; 2],
            w1: [u128; 4],
        ) {
            unsafe {
                k128::copy_half_radix8_partial_uninit::<$lane, Hooks>(
                    novel_low, novel_high, dst, octants, w_eff, w4, w2, w1,
                )
            };
        }

        #[allow(clippy::too_many_arguments)]
        $($(#[$attr])+)?
        pub(crate) unsafe fn copy_half_radix4_uninit_128(
            novel_low: &[Gf2_128],
            novel_high: &[Gf2_128],
            dst: &mut [MaybeUninit<Gf2_128>],
            w_eff: u128,
            w: u128,
            w0: u128,
            w1: u128,
        ) {
            unsafe { k128::copy_half_radix4_uninit::<$lane>(novel_low, novel_high, dst, w_eff, w, w0, w1) };
        }

        $($(#[$attr])+)?
        pub(crate) unsafe fn copy_half_uninit_128(
            novel_low: &[Gf2_128],
            novel_high: &[Gf2_128],
            dst: &mut [MaybeUninit<Gf2_128>],
            w_eff: u128,
        ) {
            unsafe { k128::copy_half_uninit::<$lane>(novel_low, novel_high, dst, w_eff) };
        }

        $($(#[$attr])+)?
        pub(crate) unsafe fn transpose_butterfly_slice_128(
            low: &mut [Gf2_128],
            high: &mut [Gf2_128],
            twiddle: u128,
        ) {
            unsafe { k128::transpose_butterfly_slice::<$lane>(low, high, twiddle) };
        }

        $($(#[$attr])+)?
        pub(crate) unsafe fn transpose_from_low_128(
            low: &[Gf2_128],
            high: &mut [Gf2_128],
            twiddle: u128,
        ) {
            unsafe { k128::transpose_from_low::<$lane>(low, high, twiddle) };
        }

        $($(#[$attr])+)?
        pub(crate) unsafe fn transpose_from_high_128(
            low: &mut [Gf2_128],
            high: &mut [Gf2_128],
            twiddle: u128,
        ) {
            unsafe { k128::transpose_from_high::<$lane>(low, high, twiddle) };
        }

        $($(#[$attr])+)?
        pub(crate) unsafe fn transpose_radix8_steps_128(
            values: &mut [Gf2_128],
            base4: u128,
            base2: u128,
            base1: u128,
            steps: &[[(u128, u128); 16]; 3],
        ) {
            unsafe { k128::radix8_steps::<$lane, true>(values, base4, base2, base1, steps) };
        }

        $($(#[$attr])+)?
        pub(crate) unsafe fn transpose_radix8_stride8_128(
            values: &mut [Gf2_128],
            base4: u128,
            base2: u128,
            base1: u128,
            steps: &[[(u128, u128); 16]; 3],
        ) {
            unsafe { k128::radix8_stride8::<$lane, true>(values, base4, base2, base1, steps) };
        }

        $($(#[$attr])+)?
        pub(crate) unsafe fn transpose_radix8_outer_128(
            values: &mut [Gf2_128],
            w4: u128,
            w2: [u128; 2],
            w1: [u128; 4],
        ) {
            unsafe { k128::transpose_radix8_outer::<$lane>(values, w4, w2, w1) };
        }

        $($(#[$attr])+)?
        pub(crate) unsafe fn inner_product_256(a: &[Gf2_256], b: &[Gf2_256]) -> Gf2_256 {
            unsafe { k256::inner_product::<$lane>(a, b) }
        }

        $($(#[$attr])+)?
        pub(crate) unsafe fn round_coefficients_256(
            a_low: &[Gf2_256],
            a_high: &[Gf2_256],
            b_low: &[Gf2_256],
            b_high: &[Gf2_256],
        ) -> (Gf2_256, Gf2_256) {
            unsafe { k256::round_coefficients::<$lane>(a_low, a_high, b_low, b_high) }
        }

        $($(#[$attr])+)?
        pub(crate) unsafe fn fold_slice_256(low: &mut [Gf2_256], high: &[Gf2_256], challenge: Gf2_256) {
            unsafe { k256::fold_slice::<$lane>(low, high, challenge) };
        }

        $($(#[$attr])+)?
        pub(crate) unsafe fn eq_extend_uninit_256(
            low: &mut [Gf2_256],
            high: &mut [MaybeUninit<Gf2_256>],
            coordinate: Gf2_256,
        ) {
            unsafe { k256::eq_extend_uninit::<$lane>(low, high, coordinate) };
        }

        $($(#[$attr])+)?
        pub(crate) unsafe fn add_scaled_slice_256(dst: &mut [Gf2_256], src: &[Gf2_256], scale: Gf2_256) {
            unsafe { k256::add_scaled_slice::<$lane>(dst, src, scale) };
        }

        $($(#[$attr])+)?
        pub(crate) unsafe fn scale_slice_256(dst: &mut [Gf2_256], scale: Gf2_256) {
            unsafe { k256::scale_slice::<$lane>(dst, scale) };
        }

        $($(#[$attr])+)?
        pub(crate) unsafe fn scale_to_uninit_256(
            dst: &mut [MaybeUninit<Gf2_256>],
            src: &[Gf2_256],
            scale: Gf2_256,
        ) {
            unsafe { k256::scale_to_uninit::<$lane>(dst, src, scale) };
        }

        #[allow(clippy::too_many_arguments)]
        $($(#[$attr])+)?
        pub(crate) unsafe fn add_scaled_4_slice_256(
            dst: &mut [Gf2_256],
            s0: &[Gf2_256],
            w0: Gf2_256,
            s1: &[Gf2_256],
            w1: Gf2_256,
            s2: &[Gf2_256],
            w2: Gf2_256,
            s3: &[Gf2_256],
            w3: Gf2_256,
        ) {
            unsafe { k256::add_scaled_4_slice::<$lane>(dst, s0, w0, s1, w1, s2, w2, s3, w3) };
        }

        $($(#[$attr])+)?
        pub(crate) unsafe fn eval_horner_slice_256(coefficients: &[Gf2_256], x: Gf2_256) -> Gf2_256 {
            unsafe { k256::eval_horner_slice::<$lane, Hooks>(coefficients, x) }
        }

        $($(#[$attr])+)?
        pub(crate) unsafe fn add_powers_slice_256(target: &mut [Gf2_256], x: Gf2_256, scale: Gf2_256) {
            unsafe { k256::add_powers_slice::<$lane>(target, x, scale) };
        }

        $($(#[$attr])+)?
        pub(crate) unsafe fn xor_slice_256(dst: &mut [Gf2_256], src: &[Gf2_256]) {
            unsafe { k256::xor_slice::<$lane>(dst, src) };
        }

        $($(#[$attr])+)?
        pub(crate) unsafe fn eval_horner_base_256(coefficients: &[Gf2_256], x: u128) -> Gf2_256 {
            unsafe { k256::eval_horner_base::<$lane, Hooks>(coefficients, x) }
        }

        $($(#[$attr])+)?
        pub(crate) unsafe fn butterfly_slice_256(low: &mut [Gf2_256], high: &mut [Gf2_256], twiddle: u128) {
            unsafe { k256::butterfly_slice::<$lane>(low, high, twiddle) };
        }

        $($(#[$attr])+)?
        pub(crate) unsafe fn butterfly_radix4_256(
            v0: &mut [Gf2_256],
            v1: &mut [Gf2_256],
            v2: &mut [Gf2_256],
            v3: &mut [Gf2_256],
            w: u128,
            w0: u128,
            w1: u128,
        ) {
            unsafe { k256::butterfly_radix4::<$lane>(v0, v1, v2, v3, w, w0, w1) };
        }

        $($(#[$attr])+)?
        pub(crate) unsafe fn butterfly_radix8_steps_256(
            values: &mut [Gf2_256],
            base4: u128,
            base2: u128,
            base1: u128,
            steps: &[[(u128, u128); 16]; 3],
        ) {
            unsafe { k256::radix8_steps::<$lane, false>(values, base4, base2, base1, steps) };
        }

        $($(#[$attr])+)?
        pub(crate) unsafe fn butterfly_radix8_stride8_256(
            values: &mut [Gf2_256],
            base4: u128,
            base2: u128,
            base1: u128,
            steps: &[[(u128, u128); 16]; 3],
        ) {
            unsafe { k256::radix8_stride8::<$lane, Hooks, false>(values, base4, base2, base1, steps) };
        }

        $($(#[$attr])+)?
        pub(crate) unsafe fn butterfly_radix8_octants_256(
            octants: [&mut [Gf2_256]; 8],
            w4: u128,
            w2: [u128; 2],
            w1: [u128; 4],
        ) {
            unsafe { k256::butterfly_radix8_octants::<$lane>(octants, w4, w2, w1) };
        }

        $($(#[$attr])+)?
        pub(crate) unsafe fn butterfly_radix8_outer_256(
            values: &mut [Gf2_256],
            w4: u128,
            w2_0: u128,
            w2_1: u128,
            w1: [u128; 4],
        ) {
            unsafe { k256::butterfly_radix8_outer::<$lane>(values, w4, w2_0, w2_1, w1) };
        }

        $($(#[$attr])+)?
        pub(crate) unsafe fn copy_radix8_strided_uninit_256(
            src: &[Gf2_256],
            src_stride: usize,
            dst: &mut [MaybeUninit<Gf2_256>],
            dst_stride: usize,
            len: usize,
            tw: &[(u128, u128); 5],
            zero_prefix: bool,
        ) {
            if zero_prefix {
                unsafe { copy_radix8_strided_8_zero_256_impl(src, src_stride, dst, dst_stride, len, tw) };
            } else {
                unsafe { copy_radix8_strided_8_nonzero_256_impl(src, src_stride, dst, dst_stride, len, tw) };
            }
        }

        $($(#[$attr])+)?
        pub(crate) unsafe fn copy_radix8_from_strided_uninit_256(
            src: &[Gf2_256],
            src_stride: usize,
            dst: [&mut [MaybeUninit<Gf2_256>]; 8],
            tw: &[(u128, u128); 5],
            zero_prefix: bool,
        ) {
            if zero_prefix {
                unsafe { copy_radix8_from_strided_zero_256_impl(src, src_stride, dst, tw) };
            } else {
                unsafe { copy_radix8_from_strided_nonzero_256_impl(src, src_stride, dst, tw) };
            }
        }

        $($(#[$attr])+)?
        pub(crate) unsafe fn copy_radix8_to_strided_uninit_256(
            src: [&[Gf2_256]; 8],
            dst: &mut [MaybeUninit<Gf2_256>],
            dst_stride: usize,
            tw: &[(u128, u128); 5],
            zero_prefix: bool,
        ) {
            if zero_prefix {
                unsafe { copy_radix8_to_strided_zero_256_impl(src, dst, dst_stride, tw) };
            } else {
                unsafe { copy_radix8_to_strided_nonzero_256_impl(src, dst, dst_stride, tw) };
            }
        }

        #[allow(clippy::too_many_arguments)]
        $($(#[$attr])+)?
        pub(crate) unsafe fn copy_half_radix8_octants_uninit_256(
            novel_low: [&[Gf2_256]; 8],
            novel_high: [&[Gf2_256]; 8],
            dst: &mut [&mut [MaybeUninit<Gf2_256>]],
            w_eff: u128,
            w4: u128,
            w2: [u128; 2],
            w1: [u128; 4],
        ) {
            unsafe {
                k256::copy_half_radix8_octants_uninit::<$lane, Hooks>(
                    novel_low, novel_high, dst, w_eff, w4, w2, w1,
                )
            };
        }

        #[allow(clippy::too_many_arguments)]
        $($(#[$attr])+)?
        pub(crate) unsafe fn copy_half_radix8_partial_uninit_256(
            novel_low: &[Gf2_256],
            novel_high: &[Gf2_256],
            dst: &mut [MaybeUninit<Gf2_256>],
            octants: usize,
            w_eff: u128,
            w4: u128,
            w2: [u128; 2],
            w1: [u128; 4],
        ) {
            unsafe {
                k256::copy_half_radix8_partial_uninit::<$lane, Hooks>(
                    novel_low, novel_high, dst, octants, w_eff, w4, w2, w1,
                )
            };
        }

        #[allow(clippy::too_many_arguments)]
        $($(#[$attr])+)?
        pub(crate) unsafe fn copy_half_radix4_uninit_256(
            novel_low: &[Gf2_256],
            novel_high: &[Gf2_256],
            dst: &mut [MaybeUninit<Gf2_256>],
            w_eff: u128,
            w: u128,
            w0: u128,
            w1: u128,
        ) {
            unsafe { k256::copy_half_radix4_uninit::<$lane>(novel_low, novel_high, dst, w_eff, w, w0, w1) };
        }

        $($(#[$attr])+)?
        pub(crate) unsafe fn copy_half_uninit_256(
            novel_low: &[Gf2_256],
            novel_high: &[Gf2_256],
            dst: &mut [MaybeUninit<Gf2_256>],
            w_eff: u128,
        ) {
            unsafe { k256::copy_half_uninit::<$lane>(novel_low, novel_high, dst, w_eff) };
        }

        $($(#[$attr])+)?
        pub(crate) unsafe fn transpose_butterfly_slice_256(
            low: &mut [Gf2_256],
            high: &mut [Gf2_256],
            twiddle: u128,
        ) {
            unsafe { k256::transpose_butterfly_slice::<$lane>(low, high, twiddle) };
        }

        $($(#[$attr])+)?
        pub(crate) unsafe fn transpose_from_low_256(
            low: &[Gf2_256],
            high: &mut [Gf2_256],
            twiddle: u128,
        ) {
            unsafe { k256::transpose_from_low::<$lane>(low, high, twiddle) };
        }

        $($(#[$attr])+)?
        pub(crate) unsafe fn transpose_from_high_256(
            low: &mut [Gf2_256],
            high: &mut [Gf2_256],
            twiddle: u128,
        ) {
            unsafe { k256::transpose_from_high::<$lane>(low, high, twiddle) };
        }

        $($(#[$attr])+)?
        pub(crate) unsafe fn transpose_radix8_steps_256(
            values: &mut [Gf2_256],
            base4: u128,
            base2: u128,
            base1: u128,
            steps: &[[(u128, u128); 16]; 3],
        ) {
            unsafe { k256::radix8_steps::<$lane, true>(values, base4, base2, base1, steps) };
        }

        $($(#[$attr])+)?
        pub(crate) unsafe fn transpose_radix8_stride8_256(
            values: &mut [Gf2_256],
            base4: u128,
            base2: u128,
            base1: u128,
            steps: &[[(u128, u128); 16]; 3],
        ) {
            unsafe { k256::radix8_stride8::<$lane, Hooks, true>(values, base4, base2, base1, steps) };
        }

        $($(#[$attr])+)?
        pub(crate) unsafe fn transpose_radix8_outer_256(
            values: &mut [Gf2_256],
            w4: u128,
            w2: [u128; 2],
            w1: [u128; 4],
        ) {
            unsafe { k256::transpose_radix8_outer::<$lane>(values, w4, w2, w1) };
        }

        $($(#[$attr])+)?
        pub(crate) unsafe fn lane_methods(
            wide: bool,
            a: &[u128; lane128::LANES_MAX],
            b: &[u128; lane128::LANES_MAX],
            c: &[u128; lane128::LANES_MAX],
        ) -> lane128::LaneMethods {
            unsafe {
                if wide {
                    lane128::lane_methods::<<$lane as lane128::Lane128>::W>(a, b, c)
                } else {
                    lane128::lane_methods::<$lane>(a, b, c)
                }
            }
        }
    };
}
pub(crate) use define_gf2_isa_kernels;
