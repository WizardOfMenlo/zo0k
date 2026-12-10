pub const HUGE_ADVISE_BYTES_MIN: usize = 8 << 20;
pub const HUGE_PAGE_BYTES: usize = 2 << 20;

#[cfg(target_os = "linux")]
mod os {
    use std::ffi::{c_int, c_void};

    const ADVICE_HUGE_PAGE: c_int = 14;

    unsafe extern "C" {
        fn madvise(address: *mut c_void, len_bytes: usize, advice: c_int) -> c_int;
    }

    pub fn advise(address: *mut u8, len_bytes: usize) -> bool {
        assert!(len_bytes > 0 && len_bytes.is_multiple_of(super::HUGE_PAGE_BYTES));
        assert!((address as usize).is_multiple_of(super::HUGE_PAGE_BYTES));
        let status = unsafe { madvise(address.cast::<c_void>(), len_bytes, ADVICE_HUGE_PAGE) };
        status == 0
    }
}

#[cfg(not(target_os = "linux"))]
mod os {
    pub fn advise(_address: *mut u8, _len_bytes: usize) -> bool {
        false
    }
}

pub fn advise_huge(ptr: *mut u8, len_bytes: usize) -> bool {
    if len_bytes < HUGE_ADVISE_BYTES_MIN {
        return false;
    }
    let start = ptr as usize;
    let (Some(end), Some(first)) =
        (start.checked_add(len_bytes), start.checked_next_multiple_of(HUGE_PAGE_BYTES))
    else {
        return false;
    };
    let last = end - end % HUGE_PAGE_BYTES;
    if first >= last {
        return false;
    }
    assert!(start <= first && last <= end);
    assert!((last - first).is_multiple_of(HUGE_PAGE_BYTES));
    os::advise(ptr.wrapping_add(first - start), last - first)
}

pub fn vec_with_capacity<T>(capacity: usize) -> Vec<T> {
    let mut values: Vec<T> = Vec::with_capacity(capacity);
    assert!(values.is_empty() && values.capacity() >= capacity);
    advise_huge(values.as_mut_ptr().cast::<u8>(), capacity * size_of::<T>());
    values
}
