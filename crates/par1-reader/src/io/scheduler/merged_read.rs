//! Split dispatch and reassembly state for coalesced reads ([`MergedReads`]
//! and [`MergedRead`]).
//!
//! Once coalescing decides a contiguous byte range and its waiting requests,
//! [`MergedRead`] owns the remaining lifecycle: issuing one split at a time
//! from [`Extent`], retaining multi-split [`CompletedSplit`] buffers until all
//! covering [`Waiter`]s finish, slicing or assembling bytes back to each
//! [`RequestId`], and releasing buffers promptly on failure.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::ops::Range;

use bytes::Bytes;

use super::{
    ByteOffset, DispatchKey, IoClass, IoIntent, IoPrio, MergedId, RequestId, SortKey, SplitIndex,
};

/// Coalesced reads awaiting split dispatch or multi-split assembly, keeping
/// `ready` dispatch order and exact `held_bytes` synchronized with `entries`.
#[derive(Debug, Default)]
pub(super) struct MergedReads {
    pub(super) entries: HashMap<MergedId, MergedRead>,
    /// Lazy min-heap of merged reads with splits not yet dispatched.
    pub(super) ready: BinaryHeap<Reverse<DispatchKey>>,
    /// Exact sum of `read.held` across `entries`.
    held_bytes: u128,
    pub(super) next_id: u64,
}

impl MergedReads {
    pub(super) fn insert(
        &mut self,
        class: IoClass,
        prio: IoPrio,
        extent: Extent,
        entries: Vec<(SortKey, IoIntent)>,
    ) {
        let id = MergedId(self.next_id);
        self.next_id += 1;
        let read = MergedRead::new(id, class, prio, extent, entries);
        self.held_bytes += u128::from(read.held);
        self.ready.push(Reverse(read.dispatch_key));
        self.entries.insert(id, read);
    }

    fn is_live_ready(&self, key: DispatchKey) -> bool {
        self.entries
            .get(&key.merged)
            .is_some_and(MergedRead::has_more_splits)
    }

    pub(super) fn next_ready(&mut self) -> Option<DispatchKey> {
        while let Some(&Reverse(key)) = self.ready.peek() {
            if self.is_live_ready(key) {
                return Some(key);
            }
            self.ready.pop();
        }
        None
    }

    #[cfg(test)]
    pub(super) fn ready_keys(&self) -> impl Iterator<Item = DispatchKey> + '_ {
        self.ready
            .iter()
            .map(|r| r.0)
            .filter(|&k| self.is_live_ready(k))
    }

    pub(super) fn held_bytes(&self) -> u128 {
        self.held_bytes
    }

    /// Runs `f` on merged read `id`, keeping `held_bytes`, `ready`, and
    /// empty-read removal synchronized with the resulting state.
    pub(super) fn mutate<T>(
        &mut self,
        id: MergedId,
        f: impl FnOnce(&mut MergedRead) -> T,
    ) -> Option<T> {
        let read = self.entries.get_mut(&id)?;
        let before = u128::from(read.held);
        let result = f(read);
        let empty = read.undelivered == 0;
        if empty {
            self.held_bytes -= before;
            self.entries.remove(&id);
        } else {
            self.held_bytes = self.held_bytes - before + u128::from(read.held);
        }
        if self.entries.is_empty() {
            self.ready.clear();
        } else if self.ready.len() > self.entries.len() * 2 + 64 {
            self.ready = self
                .entries
                .values()
                .filter(|r| r.has_more_splits())
                .map(|r| Reverse(r.dispatch_key))
                .collect();
        }
        Some(result)
    }

    #[cfg(test)]
    pub(super) fn assert_invariants(&self, expected_live: &mut HashSet<RequestId>) {
        let mut held: u128 = 0;
        let live_ready: HashSet<DispatchKey> = self.ready_keys().collect();
        for (&id, read) in &self.entries {
            assert_eq!(read.dispatch_key.merged, id);
            let mut completed_bytes = 0u64;
            for (index, split) in &read.completed {
                let expected_len = read.extent.split_bytes(*index);
                assert_eq!(split.bytes.len() as u64, expected_len, "merged {id:?}");
                let expected_rem = read
                    .waiters
                    .iter()
                    .filter(|w| !w.done && w.covers(*index))
                    .count();
                assert!(
                    split.remaining > 0,
                    "merged {id:?} split {index:?} unreferenced"
                );
                assert_eq!(
                    split.remaining, expected_rem,
                    "merged {id:?} split {index:?}"
                );
                completed_bytes += expected_len;
            }
            assert_eq!(
                read.held,
                read.extent.bytes_from(read.next_split) + completed_bytes,
                "merged {id:?}"
            );
            held += u128::from(read.held);
            let open = read.waiters.iter().filter(|w| !w.done).count();
            assert_eq!(read.undelivered, open);
            assert!(open > 0, "a merged read with no undone waiters is dropped");
            for w in read.waiters.iter().filter(|w| !w.done) {
                assert!(expected_live.insert(w.id));
            }
            assert_eq!(
                live_ready.contains(&read.dispatch_key),
                read.has_more_splits(),
                "merged {id:?}"
            );
        }
        assert_eq!(self.held_bytes, held);
        assert_eq!(
            live_ready.len(),
            self.entries
                .values()
                .filter(|r| r.has_more_splits())
                .count()
        );
    }

    #[cfg(test)]
    pub(super) fn assert_split_in_flight(&self, merged: MergedId, index: SplitIndex) {
        if let Some(read) = self.entries.get(&merged) {
            assert!(
                index < read.next_split
                    && read
                        .completed
                        .binary_search_by_key(&index, |(k, _)| *k)
                        .is_err()
            );
        }
    }
}

/// Fixed byte-range geometry of a [`MergedRead`], divided into splits of at
/// most `split_len` bytes, each dispatched as one
/// [`IoFetch`](super::IoFetch).
#[derive(Debug, Clone, Copy)]
pub(super) struct Extent {
    pub(super) start: ByteOffset,
    pub(super) end: ByteOffset,
    split_len: u64,
    /// At least 1, so that an empty range is fetched (as zero bytes).
    num_splits: u64,
}

impl Extent {
    pub(super) fn new(start: ByteOffset, end: ByteOffset, split_len: u64) -> Self {
        Self {
            start,
            end,
            split_len,
            num_splits: start.distance_to(end).div_ceil(split_len).max(1),
        }
    }

    pub(super) fn len(&self) -> u64 {
        self.start.distance_to(self.end)
    }

    fn has_split(&self, index: SplitIndex) -> bool {
        index.0 < self.num_splits
    }

    fn split_range(&self, index: SplitIndex) -> Range<u64> {
        // `index.0 < num_splits`, so `index.0 * split_len < end - start`.
        let start = self
            .start
            .0
            .saturating_add(index.0.saturating_mul(self.split_len));
        start..start.saturating_add(self.split_len).min(self.end.0)
    }

    fn split_bytes(&self, index: SplitIndex) -> u64 {
        let r = self.split_range(index);
        r.end - r.start
    }

    /// The bytes of the splits from `index` on.
    #[cfg(test)]
    fn bytes_from(&self, index: SplitIndex) -> u64 {
        if !self.has_split(index) {
            return 0;
        }
        self.end.0 - self.split_range(index).start
    }

    /// The split holding offset `at` (at least `start`) of this extent.
    fn split_of(&self, at: ByteOffset) -> SplitIndex {
        SplitIndex(((at.0 - self.start.0) / self.split_len).min(self.num_splits - 1))
    }
}

/// A completed split retained until every undone [`Waiter`] covering it
/// completes or fails.
#[derive(Debug)]
pub(super) struct CompletedSplit {
    bytes: Bytes,
    /// Number of undone waiters that still need this split (`>= 1`).
    remaining: usize,
}

/// One or more [`IoRequest`](super::IoRequest)s coalesced into a single
/// contiguous [`Extent`].
#[derive(Debug)]
pub(super) struct MergedRead {
    pub(super) extent: Extent,
    /// The next split to dispatch.
    next_split: SplitIndex,
    /// Completed splits still needed by at least one undone waiter, sorted by
    /// `SplitIndex`.
    pub(super) completed: Vec<(SplitIndex, CompletedSplit)>,
    /// Exact sum of undispatched split lengths and retained `completed` bytes.
    /// Always bounded by `extent.len() <= u64::MAX`.
    held: u64,
    pub(super) waiters: Vec<Waiter>,
    undelivered: usize,
    prio: IoPrio,
    pub(super) dispatch_key: DispatchKey,
}

impl MergedRead {
    fn new(
        id: MergedId,
        class: IoClass,
        prio: IoPrio,
        extent: Extent,
        entries: Vec<(SortKey, IoIntent)>,
    ) -> Self {
        let waiters: Vec<Waiter> = entries
            .into_iter()
            .map(|(sort, intent)| {
                let first = extent.split_of(sort.start);
                let last = if sort.end > sort.start {
                    extent.split_of(ByteOffset(sort.end.0 - 1))
                } else {
                    first
                };
                Waiter {
                    id: sort.id,
                    intent,
                    start: sort.start,
                    end: sort.end,
                    first,
                    last,
                    missing: last.0 - first.0 + 1,
                    done: false,
                }
            })
            .collect();
        let dispatch_key = DispatchKey {
            class,
            prio,
            start: extent.start,
            merged: id,
        };
        Self {
            held: extent.len(),
            extent,
            next_split: SplitIndex::ZERO,
            completed: Vec::new(),
            undelivered: waiters.len(),
            waiters,
            prio,
            dispatch_key,
        }
    }

    pub(super) fn prio(&self) -> IoPrio {
        self.prio
    }

    pub(super) fn has_more_splits(&self) -> bool {
        self.extent.has_split(self.next_split)
    }

    /// Length of the next undispatched split. Caller checks
    /// [`Self::has_more_splits`] first.
    pub(super) fn next_split_bytes(&self) -> u64 {
        self.extent.split_bytes(self.next_split)
    }

    /// Advances `next_split` past splits whose covering waiters all failed.
    pub(super) fn skip_unneeded(&mut self) {
        while self.has_more_splits() && !needed(&self.waiters, self.next_split) {
            self.held -= self.extent.split_bytes(self.next_split);
            self.next_split = self.next_split.next();
        }
    }

    /// Claims the next undispatched split and moves its bytes out of `held`.
    pub(super) fn take_next_split(&mut self) -> (SplitIndex, Range<u64>) {
        let index = self.next_split;
        let range = self.extent.split_range(index);
        self.next_split = index.next();
        self.held -= range.end - range.start;
        (index, range)
    }

    /// Applies completed split `index`, delivering any waiters whose last split
    /// arrived and retaining `data` only if at least one undone waiter still
    /// needs it. Returns the number of waiters scanned (for step counting).
    pub(super) fn complete_split(
        &mut self,
        index: SplitIndex,
        data: Bytes,
        live: &mut HashSet<RequestId>,
        out: &mut Vec<(RequestId, Bytes)>,
    ) -> u64 {
        let visited = self.waiters.len() as u64;
        let mut remaining = 0usize;
        for w in &mut self.waiters {
            if w.done || !w.covers(index) {
                continue;
            }
            w.missing -= 1;
            if w.missing == 0 {
                out.push((
                    w.id,
                    assemble(&self.extent, &self.completed, (index, &data), w),
                ));
                w.done = true;
                self.undelivered -= 1;
                live.remove(&w.id);
                if w.first != w.last {
                    release_splits(
                        &mut self.completed,
                        &mut self.held,
                        w.first,
                        w.last,
                        Some(index),
                    );
                }
            } else {
                remaining += 1;
            }
        }
        if remaining > 0 {
            self.held += data.len() as u64;
            let entry = CompletedSplit {
                bytes: data,
                remaining,
            };
            if self.completed.last().is_none_or(|(k, _)| *k < index) {
                self.completed.push((index, entry));
            } else {
                match self.completed.binary_search_by_key(&index, |(k, _)| *k) {
                    Ok(pos) => self.completed[pos].1 = entry,
                    Err(pos) => self.completed.insert(pos, (index, entry)),
                }
            }
        }
        visited
    }

    /// Fails every undone waiter covering `index` and releases any buffered
    /// splits that no remaining waiter needs.
    pub(super) fn fail_split(
        &mut self,
        index: SplitIndex,
        live: &mut HashSet<RequestId>,
        out: &mut Vec<(RequestId, IoIntent)>,
    ) {
        for w in &mut self.waiters {
            if w.done || !w.covers(index) {
                continue;
            }
            out.push((w.id, w.intent));
            w.done = true;
            self.undelivered -= 1;
            live.remove(&w.id);
            if w.first != w.last {
                release_splits(&mut self.completed, &mut self.held, w.first, w.last, None);
            }
        }
    }
}

/// Decrements the refcount of every buffered split in `first..=last` (except
/// `exclude`) and drops those no remaining waiter needs.
fn release_splits(
    completed: &mut Vec<(SplitIndex, CompletedSplit)>,
    held: &mut u64,
    first: SplitIndex,
    last: SplitIndex,
    exclude: Option<SplitIndex>,
) {
    let lo = completed.partition_point(|(k, _)| *k < first);
    let mut read = lo;
    let mut write = lo;
    let len = completed.len();
    while read < len {
        let index = completed[read].0;
        let keep = if index <= last && Some(index) != exclude {
            completed[read].1.remaining -= 1;
            if completed[read].1.remaining == 0 {
                *held -= completed[read].1.bytes.len() as u64;
                false
            } else {
                true
            }
        } else {
            true
        };
        if keep {
            if write != read {
                completed.swap(write, read);
            }
            write += 1;
        }
        read += 1;
    }
    completed.truncate(write);
}

/// One original [`IoRequest`](super::IoRequest) waiting inside a
/// [`MergedRead`].
#[derive(Debug)]
pub(super) struct Waiter {
    id: RequestId,
    pub(super) intent: IoIntent,
    pub(super) start: ByteOffset,
    pub(super) end: ByteOffset,
    /// The splits covering `start..end`.
    first: SplitIndex,
    last: SplitIndex,
    /// The splits of `first..=last` not completed yet.
    missing: u64,
    /// Delivered or failed.
    done: bool,
}

impl Waiter {
    fn covers(&self, split: SplitIndex) -> bool {
        (self.first..=self.last).contains(&split)
    }

    #[cfg(test)]
    pub(super) fn range(&self) -> Range<u64> {
        self.start.0..self.end.0
    }
}

/// Whether any undone waiter still needs split `index`.
fn needed(waiters: &[Waiter], index: SplitIndex) -> bool {
    waiters.iter().any(|w| !w.done && w.covers(index))
}

/// Assembles the bytes of a waiter whose last missing split `current` just
/// arrived.
fn assemble(
    extent: &Extent,
    completed: &[(SplitIndex, CompletedSplit)],
    current: (SplitIndex, &Bytes),
    waiter: &Waiter,
) -> Bytes {
    if waiter.first == waiter.last {
        debug_assert_eq!(waiter.first, current.0);
        let range = extent.split_range(current.0);
        // The waiter lies inside this split, and `bytes.len()` matches the
        // split length (checked in `complete`).
        let from = (waiter.start.0 - range.start) as usize;
        let to = (waiter.end.0 - range.start) as usize;
        return current.1.slice(from..to);
    }
    // Every split of the waiter is in memory, so its length fits.
    let mut out = Vec::with_capacity(waiter.start.distance_to(waiter.end) as usize);
    for raw in waiter.first.0..=waiter.last.0 {
        let index = SplitIndex(raw);
        let range = extent.split_range(index);
        let bytes = if index == current.0 {
            current.1
        } else {
            let pos = completed
                .binary_search_by_key(&index, |(k, _)| *k)
                .expect("a waiter is assembled once all its splits are complete");
            &completed[pos].1.bytes
        };
        let from = (waiter.start.0.max(range.start) - range.start) as usize;
        let to = (waiter.end.0.min(range.end) - range.start) as usize;
        out.extend_from_slice(&bytes[from..to]);
    }
    Bytes::from(out)
}
