use std::alloc::{GlobalAlloc, Layout, System};

pub const PAGE_BYTES: usize = 1 << 16;
pub const TRACKED: bool = cfg!(target_arch = "wasm32");

#[cfg(target_arch = "wasm32")]
mod view {
    use core::arch::wasm32::{memory_grow, memory_size};

    pub fn pages() -> usize {
        memory_size(0)
    }

    pub fn refresh() -> usize {
        let before = memory_size(0);
        let shared = memory_grow(0, 0);
        let after = memory_size(0);
        assert!(after >= before);
        assert!(shared == usize::MAX || after >= shared);
        after
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod view {
    pub fn pages() -> usize {
        usize::MAX / super::PAGE_BYTES
    }

    pub fn refresh() -> usize {
        pages()
    }
}

pub fn view_pages() -> usize {
    view::pages()
}

pub fn covers(address: usize, len_bytes: usize) -> bool {
    if !TRACKED {
        return true;
    }
    let end = address as u64 + len_bytes as u64;
    end <= view::pages() as u64 * PAGE_BYTES as u64
}

pub fn observe(address: usize, len_bytes: usize) -> bool {
    if covers(address, len_bytes) {
        return false;
    }
    let pages = view::refresh();
    assert!(pages >= 1);
    assert!(covers(address, len_bytes));
    true
}

pub struct GrowthAware;

unsafe impl GlobalAlloc for GrowthAware {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let block = unsafe { System.alloc(layout) };
        if !block.is_null() {
            observe(block as usize, layout.size());
        }
        block
    }

    unsafe fn dealloc(&self, block: *mut u8, layout: Layout) {
        unsafe { System.dealloc(block, layout) }
    }
}
