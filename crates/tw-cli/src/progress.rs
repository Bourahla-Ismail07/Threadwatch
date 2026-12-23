//! Read-only view of `runs/<id>/progress.bin`: int64 counters, thread t at index t*8 (64-byte stride).
use std::fs::File;
use std::path::Path;
use std::time::{Duration, Instant};

use memmap2::Mmap;
use serde::Deserialize;

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Meta {
    pub label: String,
    pub windows: u64,
    pub slots: u64,
    pub ranks: u64,
    pub threads: u64,
}

pub struct Progress {
    map: Mmap,
    slots: usize,
}

impl Progress {
    pub fn open(path: &Path) -> std::io::Result<Progress> {
        let file = File::open(path)?;
        if file.metadata()?.len() < 64 {
            return Err(std::io::Error::new(std::io::ErrorKind::NotFound, "progress file not sized yet"));
        }
        // SAFETY: read-only mapping of a file another process writes; counters are informational.
        let map = unsafe { Mmap::map(&file)? };
        Ok(Progress { slots: map.len() / 64, map })
    }

    pub fn slots(&self) -> usize {
        self.slots
    }

    pub fn done(&self, slot: usize) -> i64 {
        if slot >= self.slots {
            return 0;
        }
        let p = self.map.as_ptr() as *const i64;
        // SAFETY: slot * 8 * 8 bytes is inside the mapping; aligned 8-byte reads cannot tear on x86-64.
        unsafe { std::ptr::read_volatile(p.add(slot * 8)) }
    }

    pub fn total(&self) -> i64 {
        (0..self.slots).map(|t| self.done(t)).sum()
    }

    pub fn all(&self) -> Vec<i64> {
        (0..self.slots).map(|t| self.done(t)).collect()
    }
}

pub fn read_meta(path: &Path) -> Option<Meta> {
    serde_json::from_slice(&std::fs::read(path).ok()?).ok()
}

/// Wait for meta.json and progress.bin (the runner writes them after any reference run).
/// `alive` is polled so a runner that died stops the wait.
pub fn wait_for_files(dir: &Path, timeout: Duration, mut alive: impl FnMut() -> bool) -> Option<(Meta, Progress)> {
    let start = Instant::now();
    loop {
        if let Some(meta) = read_meta(&dir.join("meta.json"))
            && let Ok(p) = Progress::open(&dir.join("progress.bin")) {
                return Some((meta, p));
            }
        if start.elapsed() > timeout || !alive() {
            return None;
        }
        std::thread::sleep(Duration::from_millis(25));
    }
}
