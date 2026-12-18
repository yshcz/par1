//! Read scheduler that maps logical [`IoRequest`]s (identified by
//! [`RequestId`]) to storage [`IoFetch`]es (identified by [`FetchId`]),
//! without performing I/O itself.
//!
//! Depending on [`IoHints`] and [`IoBudget`], requests and fetches are not
//! always 1:1:
//!
//! - 1 : 0 (declined): a `Prefetch` exceeds
//!   [`IoBudget::max_buffered_bytes`] and is dropped without fetching.
//! - 1 : 1 (direct): a standalone request, or every request in
//!   `Mode::Bypass` when [`IoHints::in_memory`] is set.
//! - N : 1 (coalesced): nearby requests merge into one `MergedRead` and
//!   one [`IoFetch`]; each request receives a zero-copy [`Bytes::slice`].
//! - 1 : N (split): a request larger than [`IoHints::max_fetch`] is split
//!   into multiple [`IoFetch`]es (dispatched concurrently within budget) and
//!   copied into one buffer once all pieces arrive.
//! - N : M (coalesced + split): requests contained inside an oversized
//!   request join its `MergedRead` and share its split fetches; each request
//!   completes as soon as the splits it overlaps have arrived.
//!
//! # Boundary & ID Flow (`Mode::Coalescing`)
//!
//! The dispatcher (outside the box) calls every public method on
//! [`IoScheduler`] and performs the actual reads against
//! [`ReadAt`](super::ReadAt) / [`AsyncReadAt`](super::AsyncReadAt). Internally
//! the scheduler assigns `MergedId` and [`FetchId`], and translates every
//! outcome back to the caller's [`RequestId`]s.
//!
//! ```text
//! Dispatcher               ┌─────────────────────── IoScheduler ───────────────────────┐
//! (calls every method)     │                                                           │
//!                          │            ┌──────────────┐                               │
//!   enqueue(IoRequest)    ─┼─RequestId─▶│ PendingQueue │                               │
//!                          │            │ (req / pref) │                               │
//!                          │            └─┬──────────┬─┘                               │
//!                          │ over budget  │          │ merge_around()                  │
//!                          │ (Prefetch)   ▼          │ assigns internal MergedId       │
//!   drain_declined()      ◀┼─RequestId── declined    │                                 │
//!                          │                         ▼                                 │
//!                          │                  ┌─────────────┐                          │
//!                          │                  │ MergedReads │  [MergedId]              │
//!                          │                  │ (+ waiters) │  tracks RequestId spans  │
//!                          │                  └─┬─────────▲─┘                          │
//!                          │   take_next_split()│         │ update waiter by           │
//!                          │   assigns FetchId  ▼         │ (MergedId, SplitIndex)     │
//!                          │            ┌─────────────────┴─┐                          │
//!   next_fetches()        ◀┼── IoFetch ─┤  InFlightFetches  │  [FetchId]               │
//!       │                  │  {FetchId} └─────────▲─────────┘                          │
//!       │ (reads source)   │                      │                                    │
//!       ▼                  │                      │                                    │
//!   complete(FetchId,data)─┼── FetchId ───────────┘                                    │
//!    or fail(FetchId)      │     complete ─▶ out: (RequestId, Bytes)                   │
//!                          │     fail     ─▶ out: (RequestId, IoIntent)                │
//!                          └───────────────────────────────────────────────────────────┘
//! ```
//!
//! # Key Design Invariants
//!
//! - Two modes: [`IoHints::in_memory`] selects `Mode::Bypass`, skipping
//!   merging, splitting, and byte budgets to emit one [`IoFetch`] per request.
//!   All other sources use `Mode::Coalescing` (shown above).
//! - Failure isolation: `Required` requests always precede `Prefetch` and
//!   may absorb prefetches *contained* inside their span, but a prefetch never
//!   extends a required span, so an error outside the required range cannot
//!   fail a required request.
//! - On-demand splitting: an oversized request (up to `u64::MAX` bytes)
//!   would allocate billions of entries if expanded upfront. Instead,
//!   `MergedRead` stores only its byte `Extent` and a `next_split` cursor,
//!   producing one split [`IoFetch`] per free concurrency slot in
//!   `next_fetches()`.
//! - Zero-copy single splits: a request covered by a single split slices
//!   straight from the incoming [`Bytes`] without storing it. Only a request
//!   spanning multiple splits retains a `CompletedSplit` (dropped as soon as
//!   its `remaining` waiter count hits zero) and copies those pieces into one
//!   contiguous buffer once all arrive.
//! - Byte accounting (`committed_bytes = in_flight_bytes + held_bytes`):
//!   internal sums use `u128` so large overlapping ranges never overflow.
//!   Prefetch admission checks `buffered_bytes + committed_bytes` against
//!   [`IoBudget::max_buffered_bytes`], so undispatched or partially assembled
//!   splits cannot be double-spent on additional prefetches:
//!
//!   ```text
//!   PendingQueue (untracked)
//!     ── merge_around() ──▶ held_bytes (undispatched splits)
//!     ── next_fetches() ──▶ in_flight_bytes
//!     ── complete()*    ──▶ held_bytes (multi-split pieces awaiting peers)
//!     ── deliver        ──▶ decoder.buffered_bytes()   (fail/drop releases)
//!   ```
//!
//!   `(*)` only when a waiter spans multiple splits.
//! - Incremental planning: `PendingQueue` (`by_offset` + `by_prio`) and
//!   `ready` keep total scheduling cost `O(N log N)` across calls instead of
//!   rescanning all pending or merged work.

mod bypass;
mod coalescing;
mod merged_read;

use std::collections::{HashMap, HashSet};
use std::ops::Range;

use bytes::Bytes;
use par1_format::errors::{ParquetError, Result};

use self::bypass::BypassState;
use self::coalescing::CoalescingState;
#[cfg(test)]
use self::merged_read::{MergedRead, Waiter};
use super::{IoHints, IoIntent, IoRequest, RequestId};

/// The identifier of one [`IoFetch`] handed out by an [`IoScheduler`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct FetchId(pub u64);

/// One storage fetch for the source to perform: a coalesced or split byte
/// range produced from one or more [`IoRequest`]s.
///
/// Only an [`IoScheduler`] makes them.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct IoFetch {
    /// The identifier to pass to [`IoScheduler::complete`] with the bytes, or
    /// to [`IoScheduler::fail`].
    pub id: FetchId,
    /// The byte range to fetch.
    pub range: Range<u64>,
    /// The priority of the request the fetch was scheduled around: the
    /// smallest of the requests of its intent that it serves (lower is
    /// needed sooner).
    pub priority: u64,
}

/// The memory and concurrency limits of an [`IoScheduler`].
///
/// Start from [`Self::new`] (or [`Default::default`]) and override limits:
///
/// ```
/// # use par1_reader::io::IoBudget;
/// let budget = IoBudget::new().with_max_buffered_bytes(0); // never prefetch
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IoBudget {
    max_in_flight_bytes: u64,
    max_buffered_bytes: u64,
    max_concurrency: usize,
}

impl IoBudget {
    /// 128 MiB in flight, 192 MiB buffered, and the concurrency of the hints.
    pub const fn new() -> Self {
        Self {
            max_in_flight_bytes: 128 * 1024 * 1024,
            max_buffered_bytes: 192 * 1024 * 1024,
            max_concurrency: usize::MAX,
        }
    }

    /// Sets the byte limit across all fetches in flight at once. A fetch larger
    /// than this is still handed out when nothing else is in flight, so that
    /// reading cannot stall; 0 thus means one fetch at a time. Coalescing never
    /// builds a merged read larger than this.
    pub const fn with_max_in_flight_bytes(self, max_in_flight_bytes: u64) -> Self {
        Self {
            max_in_flight_bytes,
            ..self
        }
    }

    /// Sets the limit on bytes the decoder holds plus bytes the scheduler has
    /// committed to (see [`IoScheduler::committed_bytes`]) before a prefetch is
    /// declined instead of fetched; 0 declines every prefetch.
    pub const fn with_max_buffered_bytes(self, max_buffered_bytes: u64) -> Self {
        Self {
            max_buffered_bytes,
            ..self
        }
    }

    /// Sets the maximum number of fetches in flight at once. The scheduler uses
    /// the smaller of this and [`IoHints::concurrency`]; 0 counts as 1.
    pub const fn with_max_concurrency(self, max_concurrency: usize) -> Self {
        Self {
            max_concurrency,
            ..self
        }
    }

    /// Byte limit across all fetches in flight at once.
    pub const fn max_in_flight_bytes(&self) -> u64 {
        self.max_in_flight_bytes
    }

    /// Limit on decoder-held plus scheduler-committed bytes before prefetches
    /// are declined.
    pub const fn max_buffered_bytes(&self) -> u64 {
        self.max_buffered_bytes
    }

    /// Maximum fetches in flight at once (bounded by [`IoHints::concurrency`]).
    pub const fn max_concurrency(&self) -> usize {
        self.max_concurrency
    }
}

/// 128 MiB in flight, 192 MiB buffered, and the concurrency of the hints.
impl Default for IoBudget {
    fn default() -> Self {
        Self::new()
    }
}

/// Turns the [`IoRequest`]s of a decoder into coalesced and split
/// [`IoFetch`]es, and delivers the completed bytes back to each [`RequestId`].
///
/// The scheduler handles planning and budgeting only, leaving actual storage
/// I/O to the caller. A driver loops:
///
/// 1. [`enqueue`](Self::enqueue) the requests a decoder drained;
/// 2. [`next_fetches`](Self::next_fetches) to get the fetches to issue now;
/// 3. [`complete`](Self::complete) each fetch with its bytes, which yields
///    `(RequestId, Bytes)` pairs for [`ParquetScan::complete`](crate::ParquetScan::complete),
///    or [`fail`](Self::fail) it, which yields the requests it served;
/// 4. [`drain_declined`](Self::drain_declined) the prefetches the scheduler
///    will not fetch, passing them to [`ParquetScan::decline`](crate::ParquetScan::decline).
///
/// Requests are merged around one initial request at a time, in order of
/// intent (a [`Required`](IoIntent::Required) request first), then priority,
/// then offset: the next request in that order merges with its neighbors of
/// the same intent at most [`IoHints::coalesce_gap`] bytes away, while the
/// merged span stays within [`IoHints::max_fetch`],
/// [`IoBudget::max_in_flight_bytes`], and
/// [`IoHints::max_coalesce_overread_percent`] (a range inside the span so far
/// always joins it). A required read also serves prefetches contained in its
/// byte range. A prefetch never extends a required read, so an error outside
/// that range cannot fail its required requests. A read larger than
/// `max_fetch` is split into fetches of at most that many bytes, each created
/// only when dispatched. Fetches go out while the [`IoBudget`] allows; a fetch
/// that does not fit stops dispatching, so that a later read never overtakes
/// an earlier one. With [`IoHints::in_memory`] the scheduler runs in bypass
/// mode, handing out one fetch per request at once.
///
/// Scheduling is incremental: each request is merged once, so `N` requests
/// cost about `N log N` in all, however many calls they take.
///
/// Overlapping and identical ranges are fine: each request gets exactly its
/// own bytes, once. A request served by one fetch gets a zero-copy
/// [`Bytes::slice`] of it; a caller that keeps such a slice in a long-lived
/// cache should copy it, or it keeps the whole fetch buffer alive. A request
/// split over several fetches gets a new buffer copied from its splits.
///
/// # Example
///
/// ```
/// use bytes::Bytes;
/// use par1_reader::io::{
///     IoBudget, IoHints, IoIntent, IoRequest, IoScheduler, RangeKind, RequestId,
/// };
///
/// # fn main() -> par1_reader::Result<()> {
/// let backing = Bytes::from_static(b"0123456789abcdef");
/// let hints = IoHints::LOCAL.with_coalesce_gap(4);
/// let budget = IoBudget::new().with_max_buffered_bytes(10);
/// let mut scheduler = IoScheduler::new(hints, budget);
///
/// let req1 = RequestId::fresh();
/// let req2 = RequestId::fresh();
/// let pref = RequestId::fresh();
/// scheduler.enqueue([
///     IoRequest {
///         id: req1,
///         range: 0..4,
///         intent: IoIntent::Required,
///         priority: 0,
///         kind: RangeKind::DataPage,
///         row_group: Some(0),
///         column: Some(0),
///         page: Some(0),
///     },
///     IoRequest {
///         id: req2,
///         range: 6..10,
///         intent: IoIntent::Required,
///         priority: 1,
///         kind: RangeKind::DataPage,
///         row_group: Some(0),
///         column: Some(0),
///         page: Some(1),
///     },
///     IoRequest {
///         id: pref,
///         range: 12..16,
///         intent: IoIntent::Prefetch,
///         priority: 2,
///         kind: RangeKind::DataPage,
///         row_group: Some(0),
///         column: Some(1),
///         page: Some(0),
///     },
/// ])?;
///
/// // `req1` and `req2` are 2 bytes apart (within the 4-byte coalesce gap) and
/// // merge into one 0..10 fetch. That 10-byte fetch fills the buffer budget,
/// // so the separate 4-byte prefetch 12..16 is declined.
/// let mut fetches = Vec::new();
/// scheduler.next_fetches(0, &mut fetches);
/// assert_eq!(fetches.len(), 1);
/// assert_eq!(fetches[0].range, 0..10);
///
/// let mut declined = Vec::new();
/// scheduler.drain_declined(&mut declined);
/// assert_eq!(declined, vec![pref]);
///
/// let fetch = fetches.pop().unwrap();
/// let data = backing.slice(fetch.range.start as usize..fetch.range.end as usize);
/// let mut delivered = Vec::new();
/// scheduler.complete(fetch.id, data, &mut delivered)?;
/// delivered.sort_by_key(|(id, _)| *id);
/// assert_eq!(
///     delivered,
///     vec![
///         (req1, Bytes::from_static(b"0123")),
///         (req2, Bytes::from_static(b"6789")),
///     ]
/// );
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct IoScheduler {
    mode: Mode,
}

#[derive(Debug)]
enum Mode {
    Coalescing(Box<CoalescingState>),
    Bypass(BypassState),
}

impl IoScheduler {
    /// A scheduler for a source with `hints`, within `budget`.
    pub fn new(hints: IoHints, budget: IoBudget) -> Self {
        let mode = if hints.in_memory() {
            Mode::Bypass(BypassState::default())
        } else {
            Mode::Coalescing(Box::new(CoalescingState::new(hints, budget)))
        };
        Self { mode }
    }

    /// Registers logical requests, to be dispatched by the next
    /// [`Self::next_fetches`].
    ///
    /// Fails, and registers none of them, if a range's start is after its
    /// end, or an id is already registered and not yet delivered, declined,
    /// or failed (in this call or an earlier one).
    pub fn enqueue(&mut self, requests: impl IntoIterator<Item = IoRequest>) -> Result<()> {
        let requests: Vec<IoRequest> = requests.into_iter().collect();
        if requests.is_empty() {
            return Ok(());
        }
        match &mut self.mode {
            Mode::Coalescing(state) => state.enqueue(&requests),
            Mode::Bypass(state) => state.enqueue(&requests),
        }
    }

    /// Appends to `out` the [`IoFetch`]es to issue now.
    ///
    /// `buffered_bytes` is what the decoder holds already
    /// ([`ParquetScan::memory_usage`](crate::ParquetScan::memory_usage)'s
    /// [`MemoryUsage::buffered_compressed_bytes`](crate::MemoryUsage::buffered_compressed_bytes)).
    /// A fetch is dispatched while fewer than the concurrency limit are in
    /// flight and its bytes fit [`IoBudget::max_in_flight_bytes`] (or nothing
    /// is in flight). A prefetch is merged only once no required request waits,
    /// and is declined (see [`Self::drain_declined`]) instead of fetched if its
    /// bytes, [`Self::committed_bytes`], and `buffered_bytes` exceed
    /// [`IoBudget::max_buffered_bytes`], or its bytes alone exceed
    /// `max_in_flight_bytes`; prefetches coalesce only as far as the read
    /// still fits both.
    pub fn next_fetches(&mut self, buffered_bytes: u64, out: &mut Vec<IoFetch>) {
        match &mut self.mode {
            Mode::Coalescing(state) => state.next_fetches(buffered_bytes, out),
            Mode::Bypass(state) => state.next_fetches(out),
        }
    }

    /// Completes the fetch `id` with its bytes, and appends to `out` every
    /// [`IoRequest`] that now has all its bytes, each exactly once.
    ///
    /// Fails, and changes nothing, if `id` is not a fetch in flight, or
    /// `data` is shorter than its range ([`ParquetErrorKind::EOF`](par1_format::errors::ParquetErrorKind::EOF)) or longer
    /// ([`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput)); the fetch can then be completed
    /// again, or failed.
    pub fn complete(
        &mut self,
        id: FetchId,
        data: Bytes,
        out: &mut Vec<(RequestId, Bytes)>,
    ) -> Result<()> {
        match &mut self.mode {
            Mode::Coalescing(state) => state.complete(id, data, out),
            Mode::Bypass(state) => state.complete(id, data, out),
        }
    }

    /// Reports that the fetch `id` failed, and appends to `out` every
    /// [`IoRequest`] it served, with its intent; the fetch's concurrency slot
    /// and bytes are free again. Those requests are done for the scheduler
    /// (their ids may be enqueued again); the caller answers each one with
    /// [`ParquetScan::fail`](crate::ParquetScan::fail) (or
    /// [`ParquetScan::decline`](crate::ParquetScan::decline), for a prefetch).
    /// Requests of the same merged read that other fetches serve are not
    /// affected.
    ///
    /// Fails, and changes nothing, if `id` is not a fetch in flight.
    pub fn fail(&mut self, id: FetchId, out: &mut Vec<(RequestId, IoIntent)>) -> Result<()> {
        match &mut self.mode {
            Mode::Coalescing(state) => state.fail(id, out),
            Mode::Bypass(state) => state.fail(id, out),
        }
    }

    /// Appends to `out` the prefetch requests the scheduler declined since the
    /// last call; forward them to
    /// [`ParquetScan::decline`](crate::ParquetScan::decline). Their ids may be
    /// enqueued again.
    pub fn drain_declined(&mut self, out: &mut Vec<RequestId>) {
        if let Mode::Coalescing(state) = &mut self.mode {
            out.append(&mut state.declined);
        }
    }

    /// The bytes of the fetches in flight, saturating at `u64::MAX` while
    /// internal accounting remains exact.
    pub fn in_flight_bytes(&self) -> u64 {
        let bytes = match &self.mode {
            Mode::Coalescing(state) => state.in_flight.bytes(),
            Mode::Bypass(state) => state.in_flight.bytes(),
        };
        saturate_u64(bytes)
    }

    /// The number of fetches in flight.
    pub fn in_flight_count(&self) -> usize {
        match &self.mode {
            Mode::Coalescing(state) => state.in_flight.len(),
            Mode::Bypass(state) => state.in_flight.len(),
        }
    }

    /// The bytes the scheduler has committed to: the fetches in flight, the
    /// undispatched splits of merged reads, and the completed splits retained
    /// for requests spanning multiple fetches. Saturates at `u64::MAX` while
    /// internal accounting remains exact.
    pub fn committed_bytes(&self) -> u64 {
        let bytes = match &self.mode {
            Mode::Coalescing(state) => state.in_flight.bytes() + state.merged.held_bytes(),
            Mode::Bypass(state) => state.in_flight.bytes(),
        };
        saturate_u64(bytes)
    }

    /// Verifies every internal accounting and container consistency invariant.
    #[cfg(test)]
    pub(crate) fn assert_invariants(&self) {
        match &self.mode {
            Mode::Bypass(state) => state.assert_invariants(),
            Mode::Coalescing(state) => state.assert_invariants(),
        }
    }
}

/// Ordering tier of a request or merged read: required work always precedes
/// prefetch work.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum IoClass {
    Required,
    Prefetch,
}

impl IoClass {
    fn from_intent(intent: IoIntent) -> Self {
        match intent {
            IoIntent::Required => Self::Required,
            IoIntent::Prefetch => Self::Prefetch,
        }
    }

    fn into_intent(self) -> IoIntent {
        match self {
            Self::Required => IoIntent::Required,
            Self::Prefetch => IoIntent::Prefetch,
        }
    }
}

/// Caller-assigned scheduling priority (lower is needed sooner).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct IoPrio(u64);

/// Byte offset from the start of the source.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct ByteOffset(u64);

impl ByteOffset {
    fn saturating_add(self, delta: u64) -> Self {
        Self(self.0.saturating_add(delta))
    }

    fn saturating_sub(self, other: Self) -> u64 {
        self.0.saturating_sub(other.0)
    }

    fn distance_to(self, end: Self) -> u64 {
        end.0 - self.0
    }
}

/// Identifier of a coalesced `MergedRead` inside one [`IoScheduler`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct MergedId(u64);

/// Zero-based index of a split fetch within a `MergedRead`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct SplitIndex(u64);

impl SplitIndex {
    const ZERO: Self = Self(0);

    fn next(self) -> Self {
        Self(self.0 + 1)
    }
}

/// Order in which ready `MergedRead`s dispatch their next split: required
/// before prefetch, then lowest priority, start offset, and merged identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct DispatchKey {
    class: IoClass,
    prio: IoPrio,
    start: ByteOffset,
    merged: MergedId,
}

/// Order of pending requests by byte range, disambiguated by request identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct SortKey {
    start: ByteOffset,
    end: ByteOffset,
    id: RequestId,
}

impl SortKey {
    fn from_request(request: &IoRequest) -> Self {
        Self {
            start: ByteOffset(request.range.start),
            end: ByteOffset(request.range.end),
            id: request.id,
        }
    }

    fn lower_bound(start: ByteOffset) -> Self {
        Self {
            start,
            end: ByteOffset(u64::MIN),
            id: RequestId(u64::MIN),
        }
    }

    fn len(self) -> u64 {
        self.start.distance_to(self.end)
    }

    fn range(self) -> Range<u64> {
        self.start.0..self.end.0
    }
}

/// Order of pending requests by priority first, then [`SortKey`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct PrioKey {
    prio: IoPrio,
    sort: SortKey,
}

#[derive(Debug, Clone, Copy)]
struct InFlightEntry<T> {
    value: T,
    len: u64,
}

/// Dispatched fetches indexed by [`FetchId`], keeping monotonic id allocation
/// and exact `u128` byte accounting synchronized with `entries`.
#[derive(Debug)]
struct InFlightFetches<T> {
    entries: HashMap<FetchId, InFlightEntry<T>>,
    bytes: u128,
    next_id: u64,
}

impl<T> Default for InFlightFetches<T> {
    fn default() -> Self {
        Self {
            entries: HashMap::new(),
            bytes: 0,
            next_id: 0,
        }
    }
}

impl<T: Copy> InFlightFetches<T> {
    fn insert(&mut self, len: u64, value: T) -> FetchId {
        let id = FetchId(self.next_id);
        self.next_id += 1;
        self.bytes += u128::from(len);
        self.entries.insert(id, InFlightEntry { value, len });
        id
    }

    /// Validates that `actual_len` matches the fetch's expected length before
    /// removing and returning its entry.
    fn take_checked(&mut self, id: FetchId, actual_len: u64) -> Result<T> {
        let Some(&entry) = self.entries.get(&id) else {
            return Err(not_in_flight(id));
        };
        validate_fetch_len(id, entry.len, actual_len)?;
        self.entries.remove(&id);
        self.bytes -= u128::from(entry.len);
        Ok(entry.value)
    }

    fn remove(&mut self, id: FetchId) -> Result<T> {
        let Some(entry) = self.entries.remove(&id) else {
            return Err(not_in_flight(id));
        };
        self.bytes -= u128::from(entry.len);
        Ok(entry.value)
    }

    fn len(&self) -> usize {
        self.entries.len()
    }

    fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn bytes(&self) -> u128 {
        self.bytes
    }

    #[cfg(test)]
    fn assert_invariants(&self) {
        let sum: u128 = self.entries.values().map(|e| u128::from(e.len)).sum();
        assert_eq!(self.bytes, sum);
    }
}

/// Validates every request range and atomically registers every id in `live`,
/// rolling back prior insertions if any request is reversed or duplicated.
fn validate_and_register_live(live: &mut HashSet<RequestId>, requests: &[IoRequest]) -> Result<()> {
    for (idx, r) in requests.iter().enumerate() {
        if r.range.start > r.range.end {
            for prev in &requests[..idx] {
                live.remove(&prev.id);
            }
            return Err(ParquetError::invalid_input_fmt(format_args!(
                "I/O request {:?} has the reversed range {:?}",
                r.id, r.range
            )));
        }
        if !live.insert(r.id) {
            for prev in &requests[..idx] {
                live.remove(&prev.id);
            }
            return Err(ParquetError::invalid_input_fmt(format_args!(
                "I/O request {:?} is registered twice",
                r.id
            )));
        }
    }
    Ok(())
}

fn validate_fetch_len(id: FetchId, expected: u64, got: u64) -> Result<()> {
    if got < expected {
        return Err(ParquetError::eof_fmt(format_args!(
            "{id:?} returned {got} bytes, its range has {expected}"
        )));
    }
    if got > expected {
        return Err(ParquetError::invalid_input_fmt(format_args!(
            "{id:?} returned {got} bytes, more than the {expected} of its range"
        )));
    }
    Ok(())
}

fn not_in_flight(id: FetchId) -> ParquetError {
    ParquetError::invalid_input_fmt(format_args!("{id:?} is not a fetch in flight"))
}

fn saturate_u64(bytes: u128) -> u64 {
    u64::try_from(bytes).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests;
