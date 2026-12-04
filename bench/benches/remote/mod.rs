//! Simulated remote storage and best-of-N timing shared by the `pruning`
//! and `pushdown` benchmarks.

use std::hint::black_box;
use std::io;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

use bytes::Bytes;
use par1::arrow::reader::{IoHints, ReadAt};

/// Snapshot of the I/O counters of a [`CountingRemoteSource`].
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct IoCounters {
    /// Physical bytes delivered by `read_at` / `read_ranges`.
    pub(crate) bytes_read: u64,
    /// Number of individual range reads executed.
    pub(crate) read_calls: u64,
    /// Number of batched read rounds (`read_ranges` / `read_at` calls).
    pub(crate) read_rounds: u64,
}

/// Zero-copy in-memory [`ReadAt`] advertising [`IoHints::REMOTE`]. A batch
/// of ranges requested by a decoder counts as one round, and each range
/// within it as one call.
#[derive(Debug)]
pub(crate) struct CountingRemoteSource {
    file: Bytes,
    bytes_read: AtomicU64,
    read_calls: AtomicU64,
    read_rounds: AtomicU64,
}

impl CountingRemoteSource {
    /// Wraps `file` with zeroed I/O counters.
    pub(crate) fn new(file: Bytes) -> Self {
        Self {
            file,
            bytes_read: AtomicU64::new(0),
            read_calls: AtomicU64::new(0),
            read_rounds: AtomicU64::new(0),
        }
    }

    /// Returns a point-in-time snapshot of the counters.
    pub(crate) fn snapshot(&self) -> IoCounters {
        IoCounters {
            bytes_read: self.bytes_read.load(Relaxed),
            read_calls: self.read_calls.load(Relaxed),
            read_rounds: self.read_rounds.load(Relaxed),
        }
    }

    fn record_round(&self, calls: usize, bytes: usize) {
        self.bytes_read.fetch_add(bytes as u64, Relaxed);
        self.read_calls.fetch_add(calls as u64, Relaxed);
        self.read_rounds.fetch_add(1, Relaxed);
    }
}

impl ReadAt for CountingRemoteSource {
    fn size(&self) -> io::Result<u64> {
        ReadAt::size(&self.file)
    }

    fn read_at(&self, range: Range<u64>) -> io::Result<Bytes> {
        let bytes = self.file.read_at(range)?;
        self.record_round(1, bytes.len());
        Ok(bytes)
    }

    fn read_ranges(&self, ranges: &[Range<u64>]) -> io::Result<Vec<Bytes>> {
        let chunks = self.file.read_ranges(ranges)?;
        if !ranges.is_empty() {
            self.record_round(ranges.len(), chunks.iter().map(Bytes::len).sum());
        }
        Ok(chunks)
    }

    fn hints(&self) -> IoHints {
        IoHints::REMOTE
    }
}

/// Runs `run` `reps` times (at least once) and returns the fastest wall
/// time in milliseconds with that run's output.
pub(crate) fn best_ms<T>(reps: usize, mut run: impl FnMut() -> T) -> (f64, T) {
    (0..reps.max(1))
        .map(|_| {
            let start = Instant::now();
            let output = black_box(run());
            (start.elapsed().as_secs_f64() * 1e3, output)
        })
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .expect("at least one rep")
}
