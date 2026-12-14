//! Coalescing and budgeting mode (`CoalescingState`): orders queued requests,
//! declines prefetches over budget, coalesces nearby ranges around each
//! initial request, and hands resulting extents to [`MergedReads`].

use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, HashSet};
use std::ops::Bound::{Excluded, Unbounded};
use std::ops::Range;

use bytes::Bytes;
use par1_format::errors::Result;

use super::merged_read::{Extent, MergedReads};
use super::{
    ByteOffset, FetchId, InFlightFetches, IoBudget, IoClass, IoFetch, IoHints, IoIntent, IoPrio,
    IoRequest, MergedId, PrioKey, RequestId, SortKey, SplitIndex, saturate_u64,
    validate_and_register_live,
};

/// The most prefetches that one required read looks at and leaves out
/// while absorbing contained prefetches, so that a long prefetch is not
/// visited again by every required read near its start.
const MAX_PREFETCH_SKIPS: usize = 16;

/// Immutable coalescing, splitting, and budget parameters derived from
/// [`IoHints`] and [`IoBudget`].
#[derive(Debug, Clone, Copy)]
struct CoalescingPolicy {
    coalesce_gap: u64,
    max_overread_percent: Option<u8>,
    /// The maximum byte length of one split fetch; `u64::MAX` for no limit.
    split_len: u64,
    concurrency: usize,
    max_in_flight_bytes: u64,
    max_buffered_bytes: u64,
}

impl CoalescingPolicy {
    fn new(hints: IoHints, budget: IoBudget) -> Self {
        let split_len = match hints.max_fetch() {
            0 => u64::MAX,
            n => n,
        };
        Self {
            coalesce_gap: hints.coalesce_gap(),
            max_overread_percent: hints.max_coalesce_overread_percent(),
            split_len,
            concurrency: budget.max_concurrency().min(hints.concurrency()).max(1),
            max_in_flight_bytes: budget.max_in_flight_bytes(),
            max_buffered_bytes: budget.max_buffered_bytes(),
        }
    }

    /// The largest span coalescing builds into one `MergedRead`.
    fn coalesce_limit(self) -> u64 {
        self.split_len.min(self.max_in_flight_bytes)
    }

    /// Whether a fetch of `len` bytes fits the in-flight byte budget now.
    /// Always permits one fetch when nothing is in flight so reading cannot
    /// stall.
    fn fits_in_flight<T: Copy>(self, in_flight: &InFlightFetches<T>, len: u64) -> bool {
        in_flight.is_empty()
            || in_flight.bytes() + u128::from(len) <= u128::from(self.max_in_flight_bytes)
    }

    /// Remaining byte room available to admit and coalesce a prefetch.
    fn prefetch_room(self, committed: u128) -> u64 {
        saturate_u64(u128::from(self.max_buffered_bytes).saturating_sub(committed))
            .min(self.max_in_flight_bytes)
    }
}

/// Pending requests of one [`IoClass`], indexed by offset for front/back
/// merging and by a lazy min-heap on priority for picking the initial request.
#[derive(Debug, Default)]
pub(super) struct PendingQueue {
    pub(super) by_offset: BTreeMap<SortKey, IoPrio>,
    by_prio: BinaryHeap<Reverse<PrioKey>>,
}

impl PendingQueue {
    fn insert(&mut self, sort: SortKey, prio: IoPrio) {
        self.by_offset.insert(sort, prio);
        self.by_prio.push(Reverse(PrioKey { prio, sort }));
    }

    fn remove(&mut self, sort: SortKey) -> Option<IoPrio> {
        let prio = self.by_offset.remove(&sort)?;
        if self.by_offset.is_empty() {
            self.by_prio.clear();
        } else if self.by_prio.len() > self.by_offset.len() * 2 + 64 {
            self.by_prio = self
                .by_offset
                .iter()
                .map(|(&sort, &prio)| Reverse(PrioKey { prio, sort }))
                .collect();
        }
        Some(prio)
    }

    /// The request selected next: smallest priority, then offset.
    fn first(&mut self) -> Option<PrioKey> {
        while let Some(&Reverse(key)) = self.by_prio.peek() {
            if self.by_offset.get(&key.sort) == Some(&key.prio) {
                return Some(key);
            }
            self.by_prio.pop();
        }
        None
    }
}

/// One split currently in flight for a `MergedRead`.
#[derive(Debug, Clone, Copy)]
pub(super) struct InFlightSplit {
    pub(super) merged: MergedId,
    index: SplitIndex,
}

/// Coalescing and splitting mode enforcing [`IoHints`] and [`IoBudget`].
#[derive(Debug)]
pub(super) struct CoalescingState {
    policy: CoalescingPolicy,
    /// Required requests not yet merged into a `MergedRead`.
    pub(super) required: PendingQueue,
    /// Prefetch requests not yet merged into a `MergedRead`.
    prefetch: PendingQueue,
    /// The ids of every request enqueued and not yet delivered, declined, or
    /// failed.
    pub(super) live: HashSet<RequestId>,
    pub(super) merged: MergedReads,
    pub(super) in_flight: InFlightFetches<InFlightSplit>,
    pub(super) declined: Vec<RequestId>,
    /// Units of planning work done, for incremental scaling tests.
    #[cfg(test)]
    pub(super) steps: u64,
}

impl CoalescingState {
    pub(super) fn new(hints: IoHints, budget: IoBudget) -> Self {
        Self {
            policy: CoalescingPolicy::new(hints, budget),
            required: PendingQueue::default(),
            prefetch: PendingQueue::default(),
            live: HashSet::new(),
            merged: MergedReads::default(),
            in_flight: InFlightFetches::default(),
            declined: Vec::new(),
            #[cfg(test)]
            steps: 0,
        }
    }

    fn queue_mut(&mut self, class: IoClass) -> &mut PendingQueue {
        match class {
            IoClass::Required => &mut self.required,
            IoClass::Prefetch => &mut self.prefetch,
        }
    }

    pub(super) fn enqueue(&mut self, requests: &[IoRequest]) -> Result<()> {
        validate_and_register_live(&mut self.live, requests)?;
        for r in requests {
            let class = IoClass::from_intent(r.intent);
            self.queue_mut(class)
                .insert(SortKey::from_request(r), IoPrio(r.priority));
        }
        Ok(())
    }

    pub(super) fn next_fetches(&mut self, buffered_bytes: u64, out: &mut Vec<IoFetch>) {
        loop {
            self.count_steps(1);
            if self.in_flight.len() >= self.policy.concurrency {
                break;
            }

            let ready = self.merged.next_ready();
            let initial = match self.required.first() {
                Some(r) => Some((IoClass::Required, r)),
                None => self.prefetch.first().map(|r| (IoClass::Prefetch, r)),
            };

            let (class, initial) = match (ready, initial) {
                (None, None) => break,
                (Some(r), None) => {
                    if self.dispatch_next(r.merged, out) {
                        continue;
                    }
                    break;
                }
                (Some(r), Some((class, i)))
                    if (r.class, r.prio, r.start) <= (class, i.prio, i.sort.start) =>
                {
                    if self.dispatch_next(r.merged, out) {
                        continue;
                    }
                    break;
                }
                (_, Some(initial)) => initial,
            };

            let len = initial.sort.len();
            let first_split = len.min(self.policy.split_len);
            match class {
                IoClass::Prefetch => {
                    let committed = u128::from(buffered_bytes)
                        + self.in_flight.bytes()
                        + self.merged.held_bytes();
                    let room = self.policy.prefetch_room(committed);
                    if len > room {
                        if self.prefetch.remove(initial.sort).is_some() {
                            self.live.remove(&initial.sort.id);
                            self.declined.push(initial.sort.id);
                        }
                        continue;
                    }
                    if !self.policy.fits_in_flight(&self.in_flight, first_split) {
                        break;
                    }
                    let limit = self.policy.coalesce_limit().min(room);
                    self.merge_around(class, initial.prio, initial.sort, limit);
                }
                IoClass::Required => {
                    if !self.policy.fits_in_flight(&self.in_flight, first_split) {
                        break;
                    }
                    // Coalesce up to the full `coalesce_limit` rather than shrinking
                    // to the remaining in-flight headroom; if the resulting merged
                    // read exceeds current headroom, the next iteration stops in
                    // `dispatch_next` and waits for in-flight fetches to drain.
                    self.merge_around(
                        class,
                        initial.prio,
                        initial.sort,
                        self.policy.coalesce_limit(),
                    );
                }
            }
        }
    }

    #[cfg(test)]
    fn count_steps(&mut self, n: u64) {
        self.steps += n;
    }

    #[cfg(not(test))]
    fn count_steps(&self, _n: u64) {}

    /// Builds a `MergedRead` around `initial` using back-merge (right) and
    /// front-merge (left) within `limit` and the configured gap/density rules.
    /// A required read also absorbs prefetches contained inside its span.
    fn merge_around(&mut self, class: IoClass, prio: IoPrio, initial: SortKey, limit: u64) {
        let policy = self.policy;
        let intent = class.into_intent();
        let queue = self.queue_mut(class);
        if queue.remove(initial).is_none() {
            return;
        }
        let mut entries = vec![(initial, intent)];
        let mut span = MergeSpan::new(initial.start, initial.end);
        let mut steps = 0;

        steps += back_merge(
            queue,
            initial,
            intent,
            policy,
            limit,
            &mut span,
            &mut entries,
        );
        steps += front_merge(
            queue,
            initial,
            intent,
            policy,
            limit,
            &mut span,
            &mut entries,
        );

        if class == IoClass::Required {
            steps +=
                absorb_contained_prefetches(&mut self.prefetch, span.start, span.end, &mut entries);
        }
        self.count_steps(steps);

        self.merged.insert(
            class,
            prio,
            Extent::new(span.start, span.end, policy.split_len),
            entries,
        );
    }

    /// Dispatches the next needed split of merged read `id`, if it fits.
    /// Returns `false` if a split remains that does not fit.
    fn dispatch_next(&mut self, id: MergedId, out: &mut Vec<IoFetch>) -> bool {
        enum Choice {
            Exhausted,
            Blocked,
            Taken {
                index: SplitIndex,
                range: Range<u64>,
                prio: IoPrio,
            },
        }

        let policy = self.policy;
        let in_flight = &self.in_flight;
        let Some(choice) = self.merged.mutate(id, |read| {
            // Skip splits whose covering waiters all failed.
            read.skip_unneeded();
            if !read.has_more_splits() {
                return Choice::Exhausted;
            }
            if !policy.fits_in_flight(in_flight, read.next_split_bytes()) {
                return Choice::Blocked;
            }
            let (index, range) = read.take_next_split();
            Choice::Taken {
                index,
                range,
                prio: read.prio(),
            }
        }) else {
            return true;
        };

        match choice {
            Choice::Exhausted => true,
            Choice::Blocked => false,
            Choice::Taken { index, range, prio } => {
                let len = range.end - range.start;
                let fetch_id = self
                    .in_flight
                    .insert(len, InFlightSplit { merged: id, index });
                out.push(IoFetch {
                    id: fetch_id,
                    range,
                    priority: prio.0,
                });
                true
            }
        }
    }

    pub(super) fn complete(
        &mut self,
        id: FetchId,
        data: Bytes,
        out: &mut Vec<(RequestId, Bytes)>,
    ) -> Result<()> {
        let split = self.in_flight.take_checked(id, data.len() as u64)?;
        if let Some(visited) = self.merged.mutate(split.merged, |read| {
            read.complete_split(split.index, data, &mut self.live, out)
        }) {
            self.count_steps(visited);
        }
        Ok(())
    }

    pub(super) fn fail(&mut self, id: FetchId, out: &mut Vec<(RequestId, IoIntent)>) -> Result<()> {
        let split = self.in_flight.remove(id)?;
        self.merged.mutate(split.merged, |read| {
            read.fail_split(split.index, &mut self.live, out);
        });
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn assert_invariants(&self) {
        self.in_flight.assert_invariants();
        let mut expected_live = HashSet::new();
        self.merged.assert_invariants(&mut expected_live);
        for entry in self.in_flight.entries.values() {
            let split = entry.value;
            self.merged
                .assert_split_in_flight(split.merged, split.index);
        }
        for q in [&self.required, &self.prefetch] {
            let live_in_heap: HashSet<PrioKey> = q
                .by_prio
                .iter()
                .map(|r| r.0)
                .filter(|k| q.by_offset.get(&k.sort) == Some(&k.prio))
                .collect();
            assert_eq!(q.by_offset.len(), live_in_heap.len());
            for (&sort, &prio) in &q.by_offset {
                assert!(live_in_heap.contains(&PrioKey { prio, sort }));
                assert!(expected_live.insert(sort.id));
            }
        }
        assert_eq!(self.live, expected_live);
    }
}

/// The growing hull of a merge candidate and a conservative count of bytes in
/// its gaps. Filling an interior gap does not credit it back, so adding any
/// kind of overlap never double-counts useful bytes.
struct MergeSpan {
    start: ByteOffset,
    end: ByteOffset,
    gap_bytes: u64,
}

impl MergeSpan {
    fn new(start: ByteOffset, end: ByteOffset) -> Self {
        Self {
            start,
            end,
            gap_bytes: 0,
        }
    }

    /// Includes `start..end` if the extended span fits the size and density
    /// limits. The caller checks the absolute gap first.
    fn try_extend(
        &mut self,
        start: ByteOffset,
        end: ByteOffset,
        limit: u64,
        percent: Option<u8>,
    ) -> bool {
        if start >= self.start && end <= self.end {
            return true;
        }
        let low = start.min(self.start);
        let high = end.max(self.end);
        let len = low.distance_to(high);
        if len > limit {
            return false;
        }
        if let Some(percent) = percent {
            let new_gap = self.start.saturating_sub(end) + start.saturating_sub(self.end);
            if new_gap != 0 {
                // The new gap is outside the old hull. Their gap byte counts
                // sum to at most the new hull length, including for empty ranges.
                let gaps = self.gap_bytes + new_gap;
                let useful = len - gaps;
                if u128::from(gaps) * 100 > u128::from(useful) * u128::from(percent) {
                    return false;
                }
                self.gap_bytes = gaps;
            }
        }
        self.start = low;
        self.end = high;
        true
    }
}

/// Extends `span` toward higher offsets by merging adjacent pending requests.
fn back_merge(
    queue: &mut PendingQueue,
    initial: SortKey,
    intent: IoIntent,
    policy: CoalescingPolicy,
    limit: u64,
    span: &mut MergeSpan,
    entries: &mut Vec<(SortKey, IoIntent)>,
) -> u64 {
    let mut steps = 0;
    let mut cursor = initial;
    loop {
        steps += 1;
        let Some((&key, _)) = queue.by_offset.range((Excluded(cursor), Unbounded)).next() else {
            break;
        };
        if key.start > span.end.saturating_add(policy.coalesce_gap)
            || !span.try_extend(key.start, key.end, limit, policy.max_overread_percent)
        {
            break;
        }
        if queue.remove(key).is_none() {
            break;
        }
        entries.push((key, intent));
        cursor = key;
    }
    steps
}

/// Extends `span` toward lower offsets by merging adjacent pending requests.
///
/// Because `by_offset` orders by start offset, a shorter range that does not
/// reach `span.start` stops the scan even if an earlier-starting range
/// overlaps `span`.
fn front_merge(
    queue: &mut PendingQueue,
    initial: SortKey,
    intent: IoIntent,
    policy: CoalescingPolicy,
    limit: u64,
    span: &mut MergeSpan,
    entries: &mut Vec<(SortKey, IoIntent)>,
) -> u64 {
    let mut steps = 0;
    let mut cursor = initial;
    loop {
        steps += 1;
        let Some((&key, _)) = queue.by_offset.range(..cursor).next_back() else {
            break;
        };
        if key.end.saturating_add(policy.coalesce_gap) < span.start
            || !span.try_extend(key.start, key.end, limit, policy.max_overread_percent)
        {
            break;
        }
        if queue.remove(key).is_none() {
            break;
        }
        entries.push((key, intent));
        cursor = key;
    }
    steps
}

/// Piggybacks pending prefetches fully contained inside `start..end` onto a
/// required read without widening its span.
fn absorb_contained_prefetches(
    prefetch: &mut PendingQueue,
    start: ByteOffset,
    end: ByteOffset,
    entries: &mut Vec<(SortKey, IoIntent)>,
) -> u64 {
    let mut steps = 0;
    let mut taken = Vec::new();
    let mut skipped = 0;
    for (&key, _) in prefetch.by_offset.range(SortKey::lower_bound(start)..) {
        steps += 1;
        if key.start > end {
            break;
        }
        if key.end <= end {
            taken.push(key);
        } else {
            skipped += 1;
            if skipped > MAX_PREFETCH_SKIPS {
                break;
            }
        }
    }
    for key in taken {
        if prefetch.remove(key).is_some() {
            entries.push((key, IoIntent::Prefetch));
        }
    }
    steps
}
