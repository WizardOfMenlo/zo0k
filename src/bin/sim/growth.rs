use crate::report::ensure;
use std::sync::Barrier;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use zo0k::growth;

const THREADS: usize = 16;
const ROUNDS: usize = 150;
const BLOCK_BYTES_MIN: usize = 48 << 10;
const BLOCK_BYTES_SPREAD: usize = 96 << 10;
const SOURCE_BYTES: usize = BLOCK_BYTES_MIN + BLOCK_BYTES_SPREAD;
const SOURCE_MODULUS: usize = 251;

fn block_len_bytes(thread: usize, round: usize) -> usize {
    assert!(thread < THREADS && round < ROUNDS);
    let len_bytes = BLOCK_BYTES_MIN + (round * 4099 + thread * 977) % BLOCK_BYTES_SPREAD;
    assert!((BLOCK_BYTES_MIN..SOURCE_BYTES).contains(&len_bytes));
    len_bytes
}

fn fill_blocks(thread: usize, source: &[u8], uncovered: &AtomicUsize, corrupt: &AtomicUsize) -> usize {
    assert!(source.len() == SOURCE_BYTES);
    let mut kept: Vec<Vec<u8>> = Vec::with_capacity(ROUNDS.div_ceil(2));
    let mut copied_bytes = 0;
    for round in 0..ROUNDS {
        let len_bytes = block_len_bytes(thread, round);
        let mut block: Vec<u8> = Vec::with_capacity(len_bytes);
        if !growth::covers(block.as_ptr() as usize, len_bytes) {
            uncovered.fetch_add(1, Ordering::Relaxed);
            growth::observe(block.as_ptr() as usize, len_bytes);
        }
        block.extend_from_slice(&source[..len_bytes]);
        if block.len() != len_bytes || block[len_bytes - 1] != source[len_bytes - 1] || block[0] != source[0]
        {
            corrupt.fetch_add(1, Ordering::Relaxed);
        }
        copied_bytes += block.len();
        if round % 2 == 0 {
            kept.push(block);
        }
    }
    assert!(kept.len() == ROUNDS.div_ceil(2));
    copied_bytes
}

pub fn stress() -> Result<String, String> {
    let threads = THREADS.min(zo0k::parallel::threads_limit());
    assert!(threads >= 1);
    let source: Vec<u8> = (0..SOURCE_BYTES).map(|index| (index % SOURCE_MODULUS) as u8).collect();
    let (uncovered, corrupt, copied) = (AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0));
    let start = Barrier::new(threads);
    thread::scope(|scope| {
        for thread in 0..threads {
            let (source, uncovered, corrupt, copied, start) =
                (&source, &uncovered, &corrupt, &copied, &start);
            let body = move || {
                start.wait();
                copied.fetch_add(fill_blocks(thread, source, uncovered, corrupt), Ordering::Relaxed);
            };
            if thread + 1 < threads {
                scope.spawn(body);
            } else {
                body();
            }
        }
    });
    let (uncovered, corrupt, copied) = (uncovered.into_inner(), corrupt.into_inner(), copied.into_inner());
    assert!(copied >= threads * ROUNDS * BLOCK_BYTES_MIN);
    ensure(uncovered == 0 && corrupt == 0, || {
        format!(
            "{uncovered} fresh blocks of {threads} threads lie beyond the memory size their thread knows, \
             {corrupt} blocks differ from their source"
        )
    })?;
    Ok(format!("{threads} threads copy {copied} bytes into fresh blocks, memory of {} pages", pages_shown()))
}

fn pages_shown() -> String {
    if growth::TRACKED { growth::view_pages().to_string() } else { "untracked".to_string() }
}

pub fn fresh_blocks_are_covered() -> Result<(), String> {
    stress().map(|_| ())
}

pub fn run() -> usize {
    match stress() {
        Ok(summary) => {
            println!("sim PASS: growth, {summary}");
            0
        }
        Err(detail) => {
            println!("FAIL growth: {detail}");
            1
        }
    }
}
