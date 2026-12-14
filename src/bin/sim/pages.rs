use crate::report::ensure;
use std::fs;
use zo0k::pages::{self, advise_huge, vec_with_capacity};

const SOURCE_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/src");
const SOURCE_DIRS_MAX: usize = 64;
const SOURCE_FILES_MIN: usize = 64;
const SIM_DIR: &str = "bin/sim";
const LIBRARY_MODULE: &str = "pages.rs";
const ADVISED_NAMES: [&str; 2] = ["vec_with_capacity", "advise_huge"];
const ADVISED_PATH: &str = "pages::";
const ADVISED_CALLS: [&str; 2] = ["(", "::<"];
const ADVICE: &str = "madvise";
const ADVISED_SITES: [(&str, usize); 4] =
    [("bin/zo0k/bench.rs", 1), ("gpu/mod.rs", 2), ("reed_solomon.rs", 3), ("witness.rs", 1)];
const HUGE_PAGE_BYTES: usize = 2 << 20;
const HUGE_ADVISE_BYTES_MIN: usize = 8 << 20;
const BUFFER_BYTES: usize = 16 << 20;
const SMALL_LENS_BYTES: [usize; 5] = [0, 1, 4096, HUGE_PAGE_BYTES, HUGE_ADVISE_BYTES_MIN - 1];
const CAPACITIES: [usize; 4] = [0, 1, 4097, HUGE_ADVISE_BYTES_MIN / size_of::<u64>()];
const SMAPS_EXAMPLE: &str = "7f000000-7f200000 rw-p 00000000 00:00 0 \nSize: 2048 kB\nVmFlags: rd wr mr mw \
    me ac sd \n7f200000-80200000 rw-p 00000000 00:00 0 \nRss: 0 kB\nVmFlags: rd wr mr mw me ac sd hg \n\
    80200000-80400000 rw-p 00000000 00:00 0 [heap]\nVmFlags: rd wr nh \n";
const SMAPS_EXAMPLE_HUGE: [Range; 1] = [(0x7f20_0000, 0x8020_0000)];

type Range = (usize, usize);

fn interior(start: usize, len_bytes: usize) -> Range {
    assert!(start <= usize::MAX - len_bytes - HUGE_PAGE_BYTES);
    let first = start.div_ceil(HUGE_PAGE_BYTES) * HUGE_PAGE_BYTES;
    let last = (start + len_bytes) / HUGE_PAGE_BYTES * HUGE_PAGE_BYTES;
    assert!(first >= start && first - start < HUGE_PAGE_BYTES);
    (first, last.max(first))
}

fn huge_ranges(smaps: &str) -> Vec<Range> {
    let mut ranges = Vec::new();
    let mut mapping: Option<Range> = None;
    for line in smaps.lines() {
        let mut words = line.split_whitespace();
        let Some(first) = words.next() else { continue };
        if first == "VmFlags:" {
            let flagged = words.any(|flag| flag == "hg");
            if let Some(range) = mapping.take().filter(|_| flagged) {
                ranges.push(range);
            }
        } else if let Some((start, end)) = first.split_once('-')
            && let (Ok(start), Ok(end)) = (usize::from_str_radix(start, 16), usize::from_str_radix(end, 16))
        {
            mapping = Some((start, end));
        }
    }
    assert!(ranges.iter().all(|&(start, end)| start < end));
    assert!(ranges.len() <= smaps.len());
    ranges
}

fn huge_within(ranges: &[Range], region: Range) -> Vec<Range> {
    assert!(region.0 <= region.1);
    let mut pieces: Vec<Range> = ranges
        .iter()
        .map(|&(start, end)| (start.max(region.0), end.min(region.1)))
        .filter(|&(start, end)| start < end)
        .collect();
    pieces.sort_unstable();
    let mut merged: Vec<Range> = Vec::with_capacity(pieces.len());
    for piece in pieces {
        match merged.last_mut() {
            Some(last) if last.1 >= piece.0 => last.1 = last.1.max(piece.1),
            _ => merged.push(piece),
        }
    }
    assert!(merged.iter().all(|&(start, end)| region.0 <= start && start < end && end <= region.1));
    merged
}

fn sizes_are_pinned() -> Result<(), String> {
    let (page_bytes, advise_bytes_min) = (pages::HUGE_PAGE_BYTES, pages::HUGE_ADVISE_BYTES_MIN);
    ensure(page_bytes == HUGE_PAGE_BYTES, || {
        format!("the library takes a huge page of {page_bytes} bytes, not of {HUGE_PAGE_BYTES}")
    })?;
    ensure(advise_bytes_min == HUGE_ADVISE_BYTES_MIN, || {
        format!("the library advises buffers from {advise_bytes_min} bytes, not from {HUGE_ADVISE_BYTES_MIN}")
    })
}

fn scan_reads_smaps() -> Result<(), String> {
    let ranges = huge_ranges(SMAPS_EXAMPLE);
    ensure(ranges == SMAPS_EXAMPLE_HUGE, || format!("the scan reads {ranges:x?} from the example"))?;
    let split = [(0x1000, 0x3000), (0x5000, 0x6000), (0x3000, 0x4000), (0x8000, 0x9000)];
    let within = huge_within(&split, (0x2000, 0x8800));
    let expected = [(0x2000, 0x4000), (0x5000, 0x6000), (0x8000, 0x8800)];
    ensure(within == expected, || format!("the scan merges {split:x?} to {within:x?}"))?;
    let (first, last) = interior(3 * HUGE_PAGE_BYTES - 1, 2 * HUGE_PAGE_BYTES + 1);
    ensure((first, last) == (3 * HUGE_PAGE_BYTES, 5 * HUGE_PAGE_BYTES), || {
        format!("the interior of an unaligned buffer is {first:#x}..{last:#x}")
    })
}

fn small_and_unmapped_refused() -> Result<(), String> {
    let mut small = vec![0u8; HUGE_ADVISE_BYTES_MIN];
    for len_bytes in SMALL_LENS_BYTES {
        assert!(len_bytes < HUGE_ADVISE_BYTES_MIN && len_bytes <= small.len());
        ensure(!advise_huge(small.as_mut_ptr(), len_bytes), || {
            format!("advise_huge accepts {len_bytes} bytes, below {HUGE_ADVISE_BYTES_MIN}")
        })?;
    }
    let top = std::ptr::null_mut::<u8>().wrapping_sub(BUFFER_BYTES);
    for back_bytes in [0, 1, BUFFER_BYTES / 2, HUGE_PAGE_BYTES + 1] {
        let ptr = top.wrapping_add(back_bytes).wrapping_sub(HUGE_PAGE_BYTES);
        ensure(!advise_huge(ptr, BUFFER_BYTES), || {
            format!("advise_huge reports success at the unmapped address {ptr:p}")
        })?;
    }
    ensure(cfg!(target_os = "linux") || !advise_huge(small.as_mut_ptr(), small.len()), || {
        "advise_huge reports success off Linux".into()
    })
}

fn vectors_have_capacity() -> Result<(), String> {
    for capacity in CAPACITIES {
        let values: Vec<u64> = vec_with_capacity(capacity);
        assert!(capacity * size_of::<u64>() <= HUGE_ADVISE_BYTES_MIN);
        ensure(values.is_empty() && values.capacity() >= capacity, || {
            format!("vec_with_capacity({capacity}) has {} of capacity {}", values.len(), values.capacity())
        })?;
    }
    Ok(())
}

fn source_names() -> Result<Vec<String>, String> {
    let mut names = Vec::new();
    let mut pending = vec![String::new()];
    for _ in 0..SOURCE_DIRS_MAX {
        let Some(relative) = pending.pop() else { break };
        let directory = format!("{SOURCE_DIR}/{relative}");
        let entries = fs::read_dir(&directory).map_err(|e| format!("{directory}: {e}"))?;
        for entry in entries {
            let entry = entry.map_err(|e| format!("{directory}: {e}"))?;
            let name = format!("{relative}{}", entry.file_name().to_string_lossy());
            let is_dir = entry.path().is_dir();
            if is_dir && name != SIM_DIR {
                pending.push(format!("{name}/"));
            } else if !is_dir && name.ends_with(".rs") && name != LIBRARY_MODULE {
                names.push(name);
            }
        }
    }
    ensure(pending.is_empty(), || format!("more than {SOURCE_DIRS_MAX} directories under {SOURCE_DIR}"))?;
    ensure(names.len() >= SOURCE_FILES_MIN, || format!("the sources moved: {} found", names.len()))?;
    names.sort();
    let missing: Vec<&str> =
        ADVISED_SITES.iter().map(|&(name, _)| name).filter(|name| !names.iter().any(|n| n == name)).collect();
    ensure(missing.is_empty(), || format!("the advised modules moved: {missing:?} missing"))?;
    Ok(names)
}

fn advised_calls(source: &str) -> (usize, usize) {
    let mut calls = 0;
    for name in ADVISED_NAMES {
        let path = format!("{ADVISED_PATH}{name}");
        let tails = source.match_indices(&path).map(|(at, _)| &source[at + path.len()..]);
        calls += tails.filter(|tail| ADVISED_CALLS.iter().any(|call| tail.starts_with(call))).count();
    }
    let named: usize = ADVISED_NAMES.iter().map(|name| source.matches(name).count()).sum();
    assert!(calls <= named && named <= source.len());
    (calls, named)
}

fn large_buffers_are_advised() -> Result<(), String> {
    let example = "let a = Vec::with_capacity(n); let b = pages::vec_with_capacity::<F>(n); \
                   let c: Vec<F> = vec_with_capacity(n); advise_huge(ptr, len_bytes);";
    ensure(advised_calls(example) == (1, 3), || "the scan misreads a call".into())?;
    let renamed = "use zo0k::pages::vec_with_capacity as fresh; let a: Vec<F> = fresh(n); \
                   pages::advise_huge(ptr, len_bytes);";
    ensure(advised_calls(renamed) == (1, 2), || "the scan misses a name that is no call".into())?;
    for name in source_names()? {
        let source =
            fs::read_to_string(format!("{SOURCE_DIR}/{name}")).map_err(|e| format!("{name}: {e}"))?;
        let expected =
            ADVISED_SITES.iter().find(|(pinned, _)| *pinned == name).map_or(0, |&(_, count)| count);
        let (found, named) = advised_calls(&source);
        ensure(found == expected && named == expected, || {
            format!(
                "{name} asks for huge pages at {found} allocations and names {ADVISED_NAMES:?} {named} times, \
                 not {expected}: each use is a call through {ADVISED_PATH}"
            )
        })?;
        let advice = source.matches(ADVICE).count();
        ensure(advice == 0, || {
            format!("{name} names {ADVICE} {advice} times: only {LIBRARY_MODULE} declares it")
        })?;
    }
    Ok(())
}

#[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
mod os {
    use super::Range;
    use std::ffi::{c_int, c_void};

    const PROTECTION_READ_WRITE: c_int = 3;
    const MAP_PRIVATE_ANONYMOUS: c_int = 0x22;
    const MAP_FAILED: usize = usize::MAX;
    const ADVICE_HUGE_PAGE: c_int = 14;
    const SMAPS: &str = "/proc/self/smaps";

    unsafe extern "C" {
        fn mmap(
            address: *mut c_void,
            len_bytes: usize,
            protection: c_int,
            flags: c_int,
            file: c_int,
            offset: i64,
        ) -> *mut c_void;
        fn munmap(address: *mut c_void, len_bytes: usize) -> c_int;
        fn madvise(address: *mut c_void, len_bytes: usize, advice: c_int) -> c_int;
    }

    pub struct Region {
        base: *mut u8,
        len_bytes: usize,
    }

    impl Region {
        pub fn map(len_bytes: usize) -> Result<Self, String> {
            assert!(len_bytes > 0 && len_bytes.is_multiple_of(super::HUGE_PAGE_BYTES));
            let (protection, flags) = (PROTECTION_READ_WRITE, MAP_PRIVATE_ANONYMOUS);
            let base = unsafe { mmap(std::ptr::null_mut(), len_bytes, protection, flags, -1, 0) };
            if base.is_null() || base as usize == MAP_FAILED {
                return Err(format!("cannot map {len_bytes} bytes"));
            }
            assert!(base as usize <= usize::MAX - len_bytes);
            Ok(Self { base: base.cast(), len_bytes })
        }

        pub fn range(&self) -> Range {
            (self.base as usize, self.base as usize + self.len_bytes)
        }

        pub fn at(&self, offset_bytes: usize) -> *mut u8 {
            assert!(offset_bytes <= self.len_bytes);
            self.base.wrapping_add(offset_bytes)
        }
    }

    impl Drop for Region {
        fn drop(&mut self) {
            let status = unsafe { munmap(self.base.cast(), self.len_bytes) };
            assert_eq!(status, 0);
        }
    }

    pub fn advise(region: &Region, range: Range) -> bool {
        let (start, end) = region.range();
        assert!(start <= range.0 && range.0 < range.1 && range.1 <= end);
        let address = region.at(range.0 - start);
        unsafe { madvise(address.cast(), range.1 - range.0, ADVICE_HUGE_PAGE) == 0 }
    }

    pub fn huge_ranges() -> Option<Vec<Range>> {
        let smaps = std::fs::read_to_string(SMAPS).ok()?;
        let ranges = super::huge_ranges(&smaps);
        assert!(ranges.len() <= smaps.len());
        Some(ranges)
    }
}

#[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
mod observed {
    use super::os::{self, Region};
    use super::{BUFFER_BYTES, HUGE_ADVISE_BYTES_MIN, HUGE_PAGE_BYTES, Range};
    use super::{advise_huge, huge_within, interior, vec_with_capacity};
    use crate::report::ensure;

    const REGION_BYTES: usize = BUFFER_BYTES + 2 * HUGE_PAGE_BYTES;
    const OFFSETS_BYTES: [usize; 6] =
        [0, 1, 4096, HUGE_PAGE_BYTES - 1, HUGE_PAGE_BYTES, HUGE_PAGE_BYTES + 16];
    const BUFFER_LENS_BYTES: [usize; 3] = [BUFFER_BYTES, HUGE_ADVISE_BYTES_MIN, HUGE_ADVISE_BYTES_MIN - 1];
    const FRESH_VEC_BYTES: usize = 64 << 20;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Kernel {
        Records,
        Refuses,
        Hides,
    }

    fn huge_in(region: Range) -> Result<Vec<Range>, String> {
        let ranges = os::huge_ranges().ok_or("the mappings of the process cannot be read any more")?;
        Ok(huge_within(&ranges, region))
    }

    fn kernel() -> Result<Kernel, String> {
        let region = Region::map(REGION_BYTES)?;
        let (start, end) = region.range();
        let expected = interior(start, end - start);
        assert!(start < end && end - start == REGION_BYTES);
        assert!(start <= expected.0 && expected.0 < expected.1 && expected.1 <= end);
        if !os::advise(&region, expected) {
            return Ok(Kernel::Refuses);
        }
        let recorded =
            os::huge_ranges().is_some_and(|ranges| huge_within(&ranges, (start, end)) == [expected]);
        Ok(if recorded { Kernel::Records } else { Kernel::Hides })
    }

    fn buffer_advice(kernel: Kernel, offset_bytes: usize, len_bytes: usize) -> Result<(), String> {
        assert!(offset_bytes + len_bytes <= REGION_BYTES && len_bytes <= BUFFER_BYTES);
        let region = Region::map(REGION_BYTES)?;
        let (base, end) = region.range();
        let boundary = interior(base, REGION_BYTES).0;
        let start = boundary + offset_bytes;
        assert!(boundary.is_multiple_of(HUGE_PAGE_BYTES) && boundary - base < HUGE_PAGE_BYTES);
        assert!(start + len_bytes <= end);
        let large = len_bytes >= HUGE_ADVISE_BYTES_MIN;
        let advised = advise_huge(region.at(start - base), len_bytes);
        let show = || format!("{len_bytes} bytes at {start:#x}");
        ensure(advised == (large && kernel != Kernel::Refuses), || {
            format!("advise_huge returns {advised} for {}, the kernel {kernel:?}", show())
        })?;
        if kernel != Kernel::Records {
            return Ok(());
        }
        let expected = if large { vec![interior(start, len_bytes)] } else { Vec::new() };
        let huge = huge_in(region.range())?;
        ensure(huge == expected, || {
            format!("{} is advised at {huge:x?}, not at its interior {expected:x?}", show())
        })
    }

    fn fresh_vec_advice() -> Result<(), String> {
        let mut values: Vec<u64> = vec_with_capacity(FRESH_VEC_BYTES / size_of::<u64>());
        assert!(values.is_empty() && values.capacity() >= FRESH_VEC_BYTES / size_of::<u64>());
        let expected = interior(values.as_mut_ptr() as usize, FRESH_VEC_BYTES);
        assert!(expected.1 - expected.0 >= FRESH_VEC_BYTES - 2 * HUGE_PAGE_BYTES);
        let huge = huge_in(expected)?;
        ensure(huge == [expected], || {
            format!("a vector of {FRESH_VEC_BYTES} bytes is advised at {huge:x?}, not at {expected:x?}")
        })
    }

    pub fn exact_interior() -> Result<(), String> {
        let kernel = kernel()?;
        let mut cases = 0;
        for offset_bytes in OFFSETS_BYTES {
            for len_bytes in BUFFER_LENS_BYTES {
                buffer_advice(kernel, offset_bytes, len_bytes)?;
                cases += 1;
            }
        }
        assert_eq!(cases, OFFSETS_BYTES.len() * BUFFER_LENS_BYTES.len());
        if kernel == Kernel::Records {
            fresh_vec_advice()?;
        }
        Ok(())
    }
}

#[cfg(not(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64"))))]
mod observed {
    pub fn exact_interior() -> Result<(), String> {
        Ok(())
    }
}

pub fn huge_pages_advised() -> Result<(), String> {
    sizes_are_pinned()?;
    scan_reads_smaps()?;
    small_and_unmapped_refused()?;
    vectors_have_capacity()?;
    large_buffers_are_advised()?;
    observed::exact_interior()
}
