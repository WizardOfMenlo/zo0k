use crate::prng::Prng;
use crate::report::{Ctx, Failure, ensure, guarded, skip};
use std::sync::atomic::{AtomicUsize, Ordering};
use zo0k::parallel;

pub const THREAD_CHOICES: [usize; 5] = [1, 2, 3, 5, 0];
const LEN_MAX: usize = 5000;
const JOIN_DEPTH_MAX: usize = 7;
const LIMIT_ITEMS: usize = 4096;
const WIDE_SEARCH_LEN: usize = 1 << 28;
const WIDE_SEARCH_PIECE_LEN_MIN: usize = 1 << 10;
const WIDE_SEARCH_HITS: [usize; 2] = [5, WIDE_SEARCH_LEN - 3];
const WIDE_MAP_LEN: usize = 1 << 23;

pub fn granted(threads: usize) -> usize {
    let granted = threads.min(parallel::threads_limit());
    assert!(granted <= threads);
    granted
}

pub struct ThreadsGuard;

impl ThreadsGuard {
    pub fn set(threads: usize) -> Self {
        assert!(threads <= parallel::THREADS_MAX);
        parallel::set_threads(threads);
        assert!(threads == 0 || parallel::threads() == granted(threads));
        ThreadsGuard
    }
}

impl Drop for ThreadsGuard {
    fn drop(&mut self) {
        parallel::set_threads(0);
        assert!(parallel::threads() >= 1);
    }
}

fn check_serial_primitives(caller: std::thread::ThreadId) -> Result<(), String> {
    let same_range = parallel::map_range(128, 1, |_| std::thread::current().id() == caller);
    ensure(same_range.iter().all(|&same| same), || "serial map_range dispatches a worker".into())?;
    let pieces = parallel::map_pieces(128, 1, |range| (range, std::thread::current().id() == caller));
    ensure(pieces.len() == 1 && pieces[0] == (0..128, true), || {
        "serial map_pieces splits or dispatches work".into()
    })?;
    let mut flags = vec![false; 128];
    parallel::for_each_piece_mut(&mut flags, 1, |_, piece| {
        piece.fill(std::thread::current().id() == caller);
    });
    ensure(flags.iter().all(|&same| same), || "serial for_each_piece_mut dispatches a worker".into())?;
    flags.fill(false);
    parallel::for_each_chunk_mut(&mut flags, 4, 1, |_, chunk| {
        chunk.fill(std::thread::current().id() == caller);
    });
    ensure(flags.iter().all(|&same| same), || "serial for_each_chunk_mut dispatches a worker".into())?;
    let (left, right) = parallel::join(|| std::thread::current().id(), || std::thread::current().id());
    ensure(left == caller && right == caller, || "serial join dispatches a worker".into())?;
    let foreign = AtomicUsize::new(0);
    let found = parallel::find_first(0..128, 1, |index| {
        if std::thread::current().id() != caller {
            foreign.fetch_add(1, Ordering::Relaxed);
        }
        index == 127
    });
    ensure(found == Some(127) && foreign.load(Ordering::Relaxed) == 0, || {
        "serial find_first dispatches a worker".into()
    })
}

pub fn single_thread_scope() -> Result<(), String> {
    if parallel::threads_limit() == 1 {
        skip("single_thread_scope");
        return Ok(());
    }
    let _guard = ThreadsGuard::set(3);
    let caller = std::thread::current().id();
    let guarded_result = parallel::with_single_thread(|| {
        ensure(parallel::threads() == 1, || "serial scope uses multiple threads".into())?;
        let nested = parallel::with_single_thread(parallel::threads);
        ensure(nested == 1 && parallel::threads() == 1, || "nested serial scopes leak".into())?;
        let others = std::thread::spawn(parallel::threads).join().map_err(|_| "observer panicked")?;
        ensure(others == 3, || "serial scope changes another thread's budget".into())?;
        check_serial_primitives(caller)?;
        parallel::set_threads(4);
        ensure(parallel::threads() == 1, || "set_threads overrides active serial scope".into())
    });
    guarded_result?;
    ensure(parallel::threads() == 4, || "serial scope hides global budget after exit".into())?;
    let worker_results = parallel::map_range(16, 1, |_| {
        parallel::with_single_thread(|| {
            let worker = std::thread::current().id();
            let (a, b) = parallel::join(|| std::thread::current().id(), || std::thread::current().id());
            a == worker && b == worker && parallel::threads() == 1
        })
    });
    ensure(worker_results.iter().all(|&ok| ok) && parallel::threads() == 4, || {
        "serial scope inside pool workers fails or leaks".into()
    })?;
    if cfg!(panic = "abort") {
        skip("single_thread_scope_panics");
        return Ok(());
    }
    let panicked: Result<(), String> =
        guarded(|| parallel::with_single_thread(|| panic!("sim-injected panic")));
    ensure(panicked.is_err() && parallel::threads() == 4, || "serial scope leaks after a panic".into())
}

fn bar_spares_serial_work(caller: std::thread::ThreadId) -> Result<(), String> {
    ensure(!parallel::is_barred(), || "a thread starts barred".into())?;
    let outer = parallel::bar();
    let inner = parallel::bar();
    drop(inner);
    ensure(parallel::is_barred(), || "the inner guard lifts the outer bar".into())?;
    let single = parallel::map_range(1, 1, |index| index + 7);
    ensure(single == [7], || "a barred thread does not run a single task".into())?;
    parallel::with_single_thread(|| check_serial_primitives(caller))?;
    drop(outer);
    ensure(!parallel::is_barred(), || "a bar outlives its guard".into())
}

fn bar_panics() -> Result<(), String> {
    let joined = guarded(|| {
        let _bar = parallel::bar();
        Ok(parallel::join(|| 1, || 2))
    });
    ensure(joined.as_ref().is_err_and(|e| e.contains(parallel::BARRED)), || {
        format!("a barred thread joins on the pool: {joined:?}")
    })?;
    ensure(!parallel::is_barred(), || "a bar outlives the panic of its thread".into())?;
    let searched = guarded(|| {
        let _bar = parallel::bar();
        Ok(parallel::find_first(0..64, 1, |index| index == 63))
    });
    ensure(searched.as_ref().is_err_and(|e| e.contains(parallel::BARRED)), || {
        format!("a barred thread searches on the pool: {searched:?}")
    })?;
    let pieces = guarded(|| {
        Ok(parallel::map_range(8, 1, |index| {
            let _bar = parallel::bar();
            parallel::join(|| index, || index).0
        }))
    });
    ensure(pieces.as_ref().is_err_and(|e| e.contains(parallel::BARRED)), || {
        format!("a barred piece joins on the pool: {pieces:?}")
    })?;
    let after = parallel::map_range(64, 1, |_| parallel::is_barred());
    ensure(!parallel::is_barred() && after.iter().all(|&barred| !barred), || {
        "a thread stays barred after a panic".into()
    })
}

pub fn bar_keeps_a_thread_out_of_the_pool() -> Result<(), String> {
    let _guard = ThreadsGuard::set(3);
    bar_spares_serial_work(std::thread::current().id())?;
    if parallel::threads_limit() == 1 {
        skip("parallel_bar_pool");
        return Ok(());
    }
    let held = parallel::bar();
    let observer = std::thread::spawn(|| (parallel::is_barred(), parallel::join(|| 1, || 2)));
    let observed = observer.join().map_err(|_| "the observer panicked")?;
    ensure(observed == (false, (1, 2)), || "the bar of one thread bars another".into())?;
    drop(held);
    let pooled = parallel::map_range(64, 1, |index| (index, parallel::is_barred()));
    ensure(pooled.iter().enumerate().all(|(at, &(index, barred))| at == index && !barred), || {
        "the pool stays barred after the guard is dropped".into()
    })?;
    if cfg!(panic = "abort") {
        skip("parallel_bar_panics");
        return Ok(());
    }
    bar_panics()
}

pub fn threads_limit_is_reachable() -> Result<(), String> {
    let limit = parallel::threads_limit();
    ensure(limit == 1 || (parallel::THREADS_WASM_MAX..=parallel::THREADS_MAX).contains(&limit), || {
        format!("the thread limit is {limit}")
    })?;
    let threads = limit.min(parallel::THREADS_WASM_MAX);
    let _guard = ThreadsGuard::set(threads);
    ensure(parallel::threads() == threads, || {
        format!("{threads} threads are within the limit {limit}, {} run", parallel::threads())
    })?;
    let serial: Vec<u64> = (0..LIMIT_ITEMS).map(|index| scramble(index as u64)).collect();
    let mapped = parallel::map_range(LIMIT_ITEMS, 1, |index| scramble(index as u64));
    assert_eq!(serial.len(), LIMIT_ITEMS);
    ensure(mapped == serial, || format!("map_range on {threads} threads differs from the serial result"))
}

pub fn wide_ranges() -> Result<(), String> {
    const { assert!(WIDE_SEARCH_LEN as u64 * 32 >= 1 << 32 && WIDE_MAP_LEN as u64 * 512 >= 1 << 32) };
    let _guard = ThreadsGuard::set(2);
    for hit in WIDE_SEARCH_HITS {
        assert!(hit < WIDE_SEARCH_LEN);
        let found = parallel::find_first(0..WIDE_SEARCH_LEN, WIDE_SEARCH_PIECE_LEN_MIN, |index| index == hit);
        ensure(found == Some(hit), || format!("find_first in {WIDE_SEARCH_LEN} gives {found:?}, not {hit}"))?;
    }
    let items: Vec<u8> =
        (0..WIDE_MAP_LEN).map(|index| (index as u8).wrapping_mul(29) ^ (index >> 11) as u8).collect();
    let image = |item: &u8| item.rotate_left(3) ^ 0x5a;
    let expected: Vec<u8> = items.iter().map(image).collect();
    let mapped = parallel::map(&items, image);
    assert_eq!(expected.len(), WIDE_MAP_LEN);
    ensure(mapped == expected, || format!("map of {WIDE_MAP_LEN} bytes differs from the sequential result"))
}

fn values(prng: &mut Prng, len: usize) -> Vec<u64> {
    let values: Vec<u64> = (0..len).map(|_| prng.next_u64()).collect();
    assert_eq!(values.len(), len);
    values
}

fn scramble(value: u64) -> u64 {
    let mut state = value;
    crate::prng::splitmix64(&mut state)
}

fn maps(prng: &mut Prng, items: &[u64], piece_len_min: usize) -> Result<(), String> {
    let len = items.len();
    let expected: Vec<u64> = items.iter().map(|&v| scramble(v)).collect();
    ensure(parallel::map(items, |&v| scramble(v)) == expected, || format!("map of {len} differs"))?;
    let keep = prng.range(1, 16) as u64;
    let filtered: Vec<u64> = items.iter().filter(|&&v| v % keep == 0).map(|&v| scramble(v)).collect();
    let found = parallel::filter_map(items, |&v| (v % keep == 0).then(|| scramble(v)));
    ensure(found == filtered, || format!("filter_map of {len} differs"))?;
    let ranged = parallel::map_range(len, piece_len_min, |i| scramble(items[i]));
    ensure(ranged == expected, || format!("map_range of {len} with pieces of {piece_len_min} differs"))?;
    let chunk_len = prng.range(1, 70);
    let chunks: Vec<u64> =
        items.chunks(chunk_len).map(|c| c.iter().fold(0, |a, &v| a ^ scramble(v))).collect();
    let mapped =
        parallel::map_chunks(items, chunk_len, piece_len_min, |c| c.iter().fold(0, |a, &v| a ^ scramble(v)));
    ensure(mapped == chunks, || format!("map_chunks of {len} by {chunk_len} differs"))?;
    let pieces = parallel::map_pieces(len, piece_len_min, |range| range);
    ensure(!pieces.is_empty() && pieces[0].start == 0, || {
        format!("map_pieces of {len} does not start at zero")
    })?;
    ensure(pieces.windows(2).all(|w| w[0].end == w[1].start), || format!("map_pieces of {len} has gaps"))?;
    ensure(pieces.last().is_some_and(|r| r.end == len), || format!("map_pieces of {len} drops the end"))?;
    ensure(pieces.iter().all(|r| r.len() >= piece_len_min.min(len)) || pieces.len() == 1, || {
        "a piece is too short".into()
    })
}

fn mutations(prng: &mut Prng, items: &[u64], piece_len_min: usize) -> Result<(), String> {
    let len = items.len();
    let mut indices = vec![usize::MAX; len];
    parallel::for_each_piece_mut(&mut indices, piece_len_min, |start, piece| {
        piece.iter_mut().enumerate().for_each(|(offset, slot)| *slot = start + offset);
    });
    ensure(indices.iter().enumerate().all(|(i, &v)| i == v), || {
        format!("for_each_piece_mut of {len} misplaces pieces")
    })?;
    let chunk_len = prng.range(1, 70);
    let mut chunks = vec![usize::MAX; len];
    parallel::for_each_chunk_mut(&mut chunks, chunk_len, piece_len_min, |chunk, slots| slots.fill(chunk));
    ensure(chunks.iter().enumerate().all(|(i, &c)| c == i / chunk_len), || {
        format!("for_each_chunk_mut of {len} by {chunk_len}")
    })?;
    let mut sums = items.to_vec();
    let others: Vec<u64> = values(prng, len);
    let mut copy = others.clone();
    parallel::for_each_pair_mut(&mut sums, &mut copy, piece_len_min, |a, b| {
        a.iter_mut().zip(b.iter_mut()).for_each(|(x, y)| {
            *x ^= *y;
            *y = 0;
        });
    });
    let paired = sums.iter().zip(items).zip(&others).all(|((&s, &x), &y)| s == x ^ y);
    ensure(paired && copy.iter().all(|&y| y == 0), || format!("for_each_pair_mut of {len} misaligns"))
}

fn searches(prng: &mut Prng, len: usize, piece_len_min: usize) -> Result<(), String> {
    let start = prng.range(0, 1000);
    let density = prng.pick(&[0usize, 1, 10, 500, 1000]);
    let marked: Vec<bool> = (0..len).map(|_| prng.below(1000) < density).collect();
    let calls = AtomicUsize::new(0);
    let found = parallel::find_first(start..start + len, piece_len_min, |i| {
        calls.fetch_add(1, Ordering::Relaxed);
        marked[i - start]
    });
    let expected = marked.iter().position(|&m| m).map(|i| start + i);
    ensure(found == expected, || {
        format!("find_first in {len} from {start} gives {found:?}, not {expected:?}")
    })?;
    ensure(calls.load(Ordering::Relaxed) <= len, || "find_first evaluates an index twice".into())
}

const SPIN_ROUNDS: usize = 200_000;

fn spin(rounds: usize) -> u64 {
    let mut state = rounds as u64;
    for _ in 0..rounds {
        state = std::hint::black_box(scramble(state));
    }
    state
}

fn racing_search(len: usize) -> Result<(), String> {
    let len = len.clamp(64, 2000);
    let start = 7;
    let found = parallel::find_first(start..start + len, 1, |i| {
        let rounds = if i == start { SPIN_ROUNDS } else { 2 * SPIN_ROUNDS };
        spin(rounds) != 0 || i >= start
    });
    ensure(found == Some(start), || format!("find_first with a slow first hit in {len} gives {found:?}"))
}

fn join_sum(items: &[u64], depth: usize) -> u64 {
    if depth == 0 || items.len() < 2 {
        return items.iter().fold(0u64, |a, &v| a.wrapping_add(scramble(v)));
    }
    let (left, right) = items.split_at(items.len() / 2);
    let (a, b) = parallel::join(|| join_sum(left, depth - 1), || join_sum(right, depth - 1));
    a.wrapping_add(b)
}

fn nesting(prng: &mut Prng, items: &[u64]) -> Result<(), String> {
    let depth = prng.range(0, JOIN_DEPTH_MAX);
    let expected = items.iter().fold(0u64, |a, &v| a.wrapping_add(scramble(v)));
    ensure(join_sum(items, depth) == expected, || format!("join recursion of depth {depth} differs"))?;
    let (first, second) = parallel::join(|| items.len(), || items.first().copied());
    ensure((first, second) == (items.len(), items.first().copied()), || "join swaps its results".into())?;
    let outer = prng.range(1, 40);
    let inner = prng.range(0, 200);
    let nested: Vec<Vec<u64>> =
        parallel::map_range(outer, 1, |i| parallel::map_range(inner, 1, |j| scramble((i * 1000 + j) as u64)));
    let flat = nested.iter().enumerate().all(|(i, row)| {
        row.len() == inner && row.iter().enumerate().all(|(j, &v)| v == scramble((i * 1000 + j) as u64))
    });
    ensure(flat, || format!("nested map of {outer} by {inner} differs"))
}

fn panics_propagate(len: usize) -> Result<(), String> {
    let poisoned = len.max(2) - 1;
    let outcome =
        guarded(|| {
            let mapped = parallel::map_range(len.max(2), 1, |i| {
                if i == poisoned { panic!("sim-injected panic") } else { i }
            });
            Ok(mapped.len())
        });
    ensure(outcome.is_err_and(|e| e.contains("sim-injected panic")), || {
        "a panic in map_range is lost".into()
    })?;
    let after = parallel::map_range(64, 1, |i| i * 2);
    ensure(after.iter().enumerate().all(|(i, &v)| v == 2 * i), || "the pool fails after a panic".into())
}

pub fn primitives(prng: &mut Prng) -> Result<(), String> {
    let threads = prng.pick(&THREAD_CHOICES);
    let _guard = ThreadsGuard::set(threads);
    let len = if prng.chance(20) { prng.range(0, 8) } else { prng.range(0, LEN_MAX) };
    let piece_len_min = prng.pick(&[1usize, 2, 7, 64, 1000]);
    let items = values(prng, len);
    maps(prng, &items, piece_len_min).map_err(|e| format!("{threads} threads: {e}"))?;
    mutations(prng, &items, piece_len_min).map_err(|e| format!("{threads} threads: {e}"))?;
    searches(prng, len, piece_len_min).map_err(|e| format!("{threads} threads: {e}"))?;
    racing_search(len).map_err(|e| format!("{threads} threads: {e}"))?;
    nesting(prng, &items).map_err(|e| format!("{threads} threads: {e}"))?;
    if prng.chance(10) {
        if cfg!(panic = "abort") {
            skip("threads_panics_propagate");
        } else {
            panics_propagate(len).map_err(|e| format!("{threads} threads: {e}"))?;
        }
    }
    ensure(parallel::threads() >= 1, || "no threads".into())
}

pub fn scenario(ctx: &mut Ctx) -> Result<(), Failure> {
    ctx.check("parallel_matches_sequential", primitives)
}
