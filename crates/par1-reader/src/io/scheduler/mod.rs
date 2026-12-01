//! Request scheduling ([`IoScheduler`], [`IoBudget`], [`PhysicalRead`]):
//! orders logical [`IoRequest`]s by intent and priority, coalesces nearby
//! ranges, splits oversized ranges, enforces concurrency and memory budgets,
//! and maps completed physical reads back to each [`RequestId`].

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::ops::Bound::{Excluded, Unbounded};
use std::ops::{Range, RangeInclusive};

use bytes::Bytes;
use par1_format::errors::{ParquetError, Result};

use super::{IoHints, IoIntent, IoRequest, RequestId};

/// The most prefetches that one required read looks at and leaves out
/// while it gathers the prefetches it can serve, so that a long prefetch is
/// not looked at again by every required read near its start.
const MAX_PREFETCH_SKIPS: usize = 16;

/// The identifier of one physical read handed out by an [`IoScheduler`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PhysicalReadId(pub u64);

/// One read for the source to perform: a coalesced or split byte range.
///
/// Only an [`IoScheduler`] makes them.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct PhysicalRead {
    /// The identifier to pass to [`IoScheduler::complete`] with the bytes, or
    /// to [`IoScheduler::fail`].
    pub id: PhysicalReadId,
    /// The byte range to read.
    pub range: Range<u64>,
    /// The priority of the request the read was scheduled around: the
    /// smallest of the requests of its intent that it serves (lower is
    /// needed sooner).
    pub priority: u64,
}

/// The memory and concurrency limits of an [`IoScheduler`].
///
/// Start from the default and change fields:
///
/// ```
/// # use par1_reader::io::IoBudget;
/// let mut budget = IoBudget::default();
/// budget.max_buffered_bytes = 0; // never prefetch
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct IoBudget {
    /// The bytes of all physical reads in flight at once. A read larger
    /// than this is still handed out when nothing else is in flight, so that
    /// the read cannot stall; 0 thus means one read at a time. Coalescing
    /// never builds a read larger than this.
    pub max_in_flight_bytes: u64,
    /// The bytes the decoder holds plus the bytes the scheduler has committed
    /// to (see [`IoScheduler::committed_bytes`]) before a prefetch is declined
    /// instead of read; 0 declines every prefetch.
    pub max_buffered_bytes: u64,
    /// The physical reads in flight at once. The scheduler uses the smaller of
    /// this and [`IoHints::concurrency`]; 0 counts as 1.
    pub max_concurrency: usize,
}

/// 64 MiB in flight, 64 MiB buffered, and the concurrency of the hints.
impl Default for IoBudget {
    fn default() -> Self {
        Self {
            max_in_flight_bytes: 64 * 1024 * 1024,
            max_buffered_bytes: 64 * 1024 * 1024,
            max_concurrency: usize::MAX,
        }
    }
}

/// Turns the logical [`IoRequest`]s of a decoder into coalesced and split
/// physical reads, and delivers the completed bytes back to each logical
/// request.
///
/// The scheduler handles planning and budgeting only, leaving actual storage
/// I/O to the caller. A driver loops:
///
/// 1. [`enqueue`](Self::enqueue) the requests a decoder drained;
/// 2. [`next_reads`](Self::next_reads) to get the reads to perform now;
/// 3. [`complete`](Self::complete) each read with its bytes, which yields
///    `(RequestId, Bytes)` pairs for the decoder, or [`fail`](Self::fail) it,
///    which yields the requests it served;
/// 4. [`drain_declined`](Self::drain_declined) the prefetches the scheduler
///    will not read, for the decoder's `decline`.
///
/// Reads are scheduled one at a time, in order of intent (a
/// [`Required`](IoIntent::Required) request first), then priority, then
/// offset: the next request in that order is read together with its
/// neighbours of the same intent at most [`IoHints::coalesce_gap`] bytes
/// away, while the read stays within [`IoHints::max_request`],
/// [`IoBudget::max_in_flight_bytes`], and [`IoHints::max_coalesce_overread_percent`]
/// (a range inside the read so far always joins it). A required read also
/// serves prefetches that lie inside it or can extend it within the same
/// limits and end at most `coalesce_gap` bytes past its last required byte. A
/// required request inside a large prefetch is read on its own. A read
/// larger than `max_request` is handed out in pieces of at most that many
/// bytes, each created only when it is handed out. Reads go out while the
/// [`IoBudget`] allows; a read that does not fit stops the handing out, so
/// that a later read never overtakes an earlier one. With
/// [`IoHints::in_memory`] every request is one read, handed out at once.
///
/// Scheduling is incremental: each request is scheduled once, so `N` requests
/// cost about `N log N` in all, however many calls they take.
///
/// Overlapping and identical ranges are fine: each request gets exactly its
/// own bytes, once. A request served by one read gets a zero-copy
/// [`Bytes::slice`] of it; a caller that keeps such a slice in a long-lived
/// cache should copy it, or it keeps the whole read alive. A request split
/// over several reads gets a new buffer, a copy of its pieces.
#[derive(Debug)]
pub struct IoScheduler {
    in_memory: bool,
    coalesce_gap: u64,
    max_overread_percent: Option<u8>,
    /// The length of the pieces of a split read; `u64::MAX` for no limit.
    piece_len: u64,
    /// The largest read coalescing builds.
    coalesce_limit: u64,
    concurrency: usize,
    budget: IoBudget,
    /// Required requests not yet planned into a read.
    required: Queue,
    /// Prefetch requests not yet planned into a read.
    prefetch: Queue,
    /// The ids of every request enqueued and not yet delivered, declined or
    /// failed.
    live: HashSet<RequestId>,
    groups: HashMap<u64, Group>,
    /// The groups with pieces not yet handed out, in the order they go out.
    ready: BTreeSet<ReadyKey>,
    /// Reads handed out and not yet completed or failed.
    in_flight: HashMap<PhysicalReadId, Piece>,
    in_flight_bytes: u64,
    /// The sum of [`Group::held`].
    held_bytes: u64,
    declined: Vec<RequestId>,
    next_read: u64,
    next_group: u64,
    /// The units of planning work done, for the tests of its cost.
    #[cfg(test)]
    steps: u64,
}

/// The order groups go out in: `(prefetch, priority, start, group)`.
type ReadyKey = (bool, u64, u64, u64);

/// The order of pending requests by offset: `(start, end, id)`.
type OffsetKey = (u64, u64, RequestId);

/// The requests of one intent class that wait to be planned.
#[derive(Debug, Default)]
struct Queue {
    by_offset: BTreeMap<OffsetKey, Pending>,
    by_priority: BTreeSet<(u64, OffsetKey)>,
}

#[derive(Debug, Clone, Copy)]
struct Pending {
    priority: u64,
    intent: IoIntent,
}

impl Queue {
    fn insert(&mut self, r: &IoRequest) {
        let key = (r.range.start, r.range.end, r.id);
        self.by_offset.insert(
            key,
            Pending {
                priority: r.priority,
                intent: r.intent,
            },
        );
        self.by_priority.insert((r.priority, key));
    }

    fn remove(&mut self, key: OffsetKey) -> Option<Pending> {
        let p = self.by_offset.remove(&key)?;
        self.by_priority.remove(&(p.priority, key));
        Some(p)
    }

    /// The request planned next: the smallest priority, then offset.
    fn first(&self) -> Option<(u64, OffsetKey)> {
        self.by_priority.first().copied()
    }
}

/// The hull of the requests selected so far and a conservative count of
/// bytes in its gaps. Filling an interior gap does not credit it back, so
/// adding any kind of overlap never double-counts useful bytes.
struct CoalescingRange {
    start: u64,
    end: u64,
    gap_bytes: u64,
}

impl CoalescingRange {
    fn new(start: u64, end: u64) -> Self {
        Self {
            start,
            end,
            gap_bytes: 0,
        }
    }

    /// Includes `start..end` if the extended range fits the size and density
    /// limits. The caller checks the absolute gap (or prefetch reach) first.
    fn try_extend(&mut self, start: u64, end: u64, limit: u64, percent: Option<u8>) -> bool {
        if start >= self.start && end <= self.end {
            return true;
        }
        let low = start.min(self.start);
        let high = end.max(self.end);
        let len = high - low;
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

/// The geometry of a group: one contiguous range, cut into pieces of at
/// most `piece_len` bytes, each one physical read.
#[derive(Debug, Clone, Copy)]
struct Span {
    start: u64,
    end: u64,
    piece_len: u64,
    /// At least 1, so that an empty range is read (as nothing).
    num_pieces: u64,
}

impl Span {
    fn new(start: u64, end: u64, piece_len: u64) -> Self {
        Self {
            start,
            end,
            piece_len,
            num_pieces: (end - start).div_ceil(piece_len).max(1),
        }
    }

    fn piece_range(&self, index: u64) -> Range<u64> {
        // `index < num_pieces`, so `index * piece_len < end - start`.
        let start = self
            .start
            .saturating_add(index.saturating_mul(self.piece_len));
        start..start.saturating_add(self.piece_len).min(self.end)
    }

    fn piece_bytes(&self, index: u64) -> u64 {
        let r = self.piece_range(index);
        r.end - r.start
    }

    /// The bytes of the pieces from `index` on.
    #[cfg(test)]
    fn bytes_from(&self, index: u64) -> u64 {
        if index >= self.num_pieces {
            return 0;
        }
        self.end - self.piece_range(index).start
    }

    /// The piece that holds offset `at` (at least `start`) of the group.
    fn piece_of(&self, at: u64) -> u64 {
        ((at - self.start) / self.piece_len).min(self.num_pieces - 1)
    }
}

/// Requests read together.
#[derive(Debug)]
struct Group {
    span: Span,
    /// The next piece to hand out.
    next_piece: u64,
    /// The bytes of each completed piece a member still needs.
    pieces: BTreeMap<u64, Bytes>,
    /// The bytes of the pieces not handed out yet, and of the completed
    /// pieces held in `pieces`.
    held: u64,
    members: Vec<Member>,
    undelivered: usize,
    priority: u64,
    ready: ReadyKey,
}

#[derive(Debug)]
struct Member {
    id: RequestId,
    intent: IoIntent,
    range: Range<u64>,
    /// The pieces that hold the range.
    first: u64,
    last: u64,
    /// The pieces of `first..=last` not completed yet.
    missing: u64,
    /// Delivered or failed.
    done: bool,
}

impl Member {
    fn covers(&self, piece: u64) -> bool {
        (self.first..=self.last).contains(&piece)
    }
}

/// Whether a member not yet done needs piece `index`.
fn needed(members: &[Member], index: u64) -> bool {
    members.iter().any(|m| !m.done && m.covers(index))
}

/// The bytes of a member whose pieces are all complete.
fn assemble(span: &Span, pieces: &BTreeMap<u64, Bytes>, member: &Member) -> Bytes {
    let piece = |index: u64| -> (Range<u64>, &Bytes) {
        let bytes = pieces
            .get(&index)
            .expect("a member is assembled once all its pieces are complete");
        (span.piece_range(index), bytes)
    };
    if member.first == member.last {
        let (range, bytes) = piece(member.first);
        // The member lies inside the piece, and `bytes.len()` is the
        // piece's length (checked in `complete`).
        let from = (member.range.start - range.start) as usize;
        let to = (member.range.end - range.start) as usize;
        return bytes.slice(from..to);
    }
    // Every piece of the member is in memory, so its length fits.
    let mut out = Vec::with_capacity((member.range.end - member.range.start) as usize);
    for index in member.first..=member.last {
        let (range, bytes) = piece(index);
        let from = (member.range.start.max(range.start) - range.start) as usize;
        let to = (member.range.end.min(range.end) - range.start) as usize;
        out.extend_from_slice(&bytes[from..to]);
    }
    Bytes::from(out)
}

/// A physical read of the piece `index` of group `group`.
#[derive(Debug, Clone, Copy)]
struct Piece {
    group: u64,
    index: u64,
    len: u64,
}

impl IoScheduler {
    /// A scheduler for a source with `hints`, within `budget`.
    pub fn new(hints: IoHints, budget: IoBudget) -> Self {
        let piece_len = match hints.max_request {
            0 => u64::MAX,
            n => n,
        };
        Self {
            in_memory: hints.in_memory,
            coalesce_gap: hints.coalesce_gap,
            max_overread_percent: hints.max_coalesce_overread_percent,
            piece_len,
            coalesce_limit: piece_len.min(budget.max_in_flight_bytes),
            concurrency: budget.max_concurrency.min(hints.concurrency).max(1),
            budget,
            required: Queue::default(),
            prefetch: Queue::default(),
            live: HashSet::new(),
            groups: HashMap::new(),
            ready: BTreeSet::new(),
            in_flight: HashMap::new(),
            in_flight_bytes: 0,
            held_bytes: 0,
            declined: Vec::new(),
            next_read: 0,
            next_group: 0,
            #[cfg(test)]
            steps: 0,
        }
    }

    /// Registers logical requests, to be planned by the next
    /// [`Self::next_reads`].
    ///
    /// Fails, and registers none of them, if a range's start is after its
    /// end, or an id is already registered and not yet delivered, declined
    /// or failed (in this call or an earlier one).
    pub fn enqueue(&mut self, requests: impl IntoIterator<Item = IoRequest>) -> Result<()> {
        let requests: Vec<IoRequest> = requests.into_iter().collect();
        let mut ids = HashSet::with_capacity(requests.len());
        for r in &requests {
            if r.range.start > r.range.end {
                return Err(ParquetError::InvalidInput(format!(
                    "I/O request {:?} has the reversed range {:?}",
                    r.id, r.range
                )));
            }
            if self.live.contains(&r.id) || !ids.insert(r.id) {
                return Err(ParquetError::InvalidInput(format!(
                    "I/O request {:?} is registered twice",
                    r.id
                )));
            }
        }
        self.live.extend(ids);
        for r in &requests {
            if r.intent == IoIntent::Required {
                self.required.insert(r);
            } else {
                self.prefetch.insert(r);
            }
        }
        Ok(())
    }

    /// Appends to `out` the physical reads to perform now.
    ///
    /// `buffered_bytes` is what the decoder holds already (its
    /// `memory_usage().buffered_compressed_bytes`). A read is handed out
    /// while fewer than the concurrency limit are in flight and its bytes
    /// fit [`IoBudget::max_in_flight_bytes`] (or nothing is in flight).
    /// A prefetch is planned only once no required request waits, and is
    /// declined (see [`Self::drain_declined`]) instead of read if its bytes,
    /// [`Self::committed_bytes`] and `buffered_bytes` exceed
    /// [`IoBudget::max_buffered_bytes`], or its bytes alone exceed
    /// `max_in_flight_bytes`; prefetches coalesce only as far as the read
    /// still fits both.
    pub fn next_reads(&mut self, buffered_bytes: u64, out: &mut Vec<PhysicalRead>) {
        if self.in_memory {
            self.next_reads_in_memory(out);
            return;
        }
        loop {
            self.count_steps(1);
            if self.in_flight.len() >= self.concurrency {
                break;
            }
            let ready = self.ready.first().copied();
            let seed = match self.required.first() {
                Some(s) => Some((false, s)),
                None => self.prefetch.first().map(|s| (true, s)),
            };
            let (prefetch, (priority, key)) = match (ready, seed) {
                (None, None) => break,
                (Some(r), None) => {
                    if self.hand_out_next(r.3, true, out) {
                        continue;
                    }
                    break;
                }
                (Some(r), Some((p, (priority, key))))
                    if (r.0, r.1, r.2) <= (p, priority, key.0) =>
                {
                    if self.hand_out_next(r.3, true, out) {
                        continue;
                    }
                    break;
                }
                (_, Some(seed)) => seed,
            };
            let len = key.1 - key.0;
            if prefetch {
                let committed = buffered_bytes
                    .saturating_add(self.in_flight_bytes)
                    .saturating_add(self.held_bytes);
                let room = self
                    .budget
                    .max_buffered_bytes
                    .saturating_sub(committed)
                    .min(self.budget.max_in_flight_bytes);
                if len > room {
                    if self.prefetch.remove(key).is_some() {
                        self.live.remove(&key.2);
                        self.declined.push(key.2);
                    }
                    continue;
                }
                if !self.fits(len.min(self.piece_len)) {
                    break;
                }
                self.form_group(true, priority, key, self.coalesce_limit.min(room));
            } else {
                if !self.fits(len.min(self.piece_len)) {
                    break;
                }
                self.form_group(false, priority, key, self.coalesce_limit);
            }
        }
    }

    /// Hands out one read per pending request.
    fn next_reads_in_memory(&mut self, out: &mut Vec<PhysicalRead>) {
        for prefetch in [false, true] {
            loop {
                let queue = if prefetch {
                    &mut self.prefetch
                } else {
                    &mut self.required
                };
                let Some((_, key)) = queue.first() else {
                    break;
                };
                let Some(p) = queue.remove(key) else {
                    break;
                };
                let id = self.add_group(
                    prefetch,
                    p.priority,
                    Span::new(key.0, key.1, u64::MAX),
                    vec![(key, p)],
                );
                self.hand_out_next(id, false, out);
            }
        }
    }

    #[cfg(test)]
    fn count_steps(&mut self, n: u64) {
        self.steps += n;
    }

    #[cfg(not(test))]
    fn count_steps(&self, _n: u64) {}

    /// Takes the request `seed` and its neighbours out of the queue of their
    /// class into a new group, ready to be handed out; a required group also
    /// takes the prefetches within reach. Any extension must satisfy the
    /// density limit and keep the group at most `limit` bytes long.
    fn form_group(&mut self, prefetch: bool, priority: u64, seed: OffsetKey, limit: u64) {
        let gap = self.coalesce_gap;
        let percent = self.max_overread_percent;
        let mut steps = 0;
        let queue = if prefetch {
            &mut self.prefetch
        } else {
            &mut self.required
        };
        let Some(p) = queue.remove(seed) else {
            return;
        };
        let mut members = vec![(seed, p)];
        let mut range = CoalescingRange::new(seed.0, seed.1);

        // To the right: starts at least `range.start`, in order.
        let mut cursor = seed;
        loop {
            steps += 1;
            let Some((&key, _)) = queue.by_offset.range((Excluded(cursor), Unbounded)).next()
            else {
                break;
            };
            let (s, e, _) = key;
            if s > range.end.saturating_add(gap) || !range.try_extend(s, e, limit, percent) {
                break;
            }
            let Some(p) = queue.remove(key) else {
                break;
            };
            members.push((key, p));
            cursor = key;
        }

        // To the left: starts at most `range.start`, in reverse order.
        cursor = seed;
        loop {
            steps += 1;
            let Some((&key, _)) = queue.by_offset.range(..cursor).next_back() else {
                break;
            };
            let (s, e, _) = key;
            if e.saturating_add(gap) < range.start || !range.try_extend(s, e, limit, percent) {
                break;
            }
            let Some(p) = queue.remove(key) else {
                break;
            };
            members.push((key, p));
            cursor = key;
        }

        if !prefetch {
            // The prefetches inside the read, or past it by at most a gap.
            let reach = range.end.saturating_add(gap);
            let mut taken = Vec::new();
            let mut skipped = 0;
            for (&key, _) in self
                .prefetch
                .by_offset
                .range((range.start, u64::MIN, RequestId(u64::MIN))..)
            {
                steps += 1;
                let (s, e, _) = key;
                if s > reach {
                    break;
                }
                if e <= reach && range.try_extend(s, e, limit, percent) {
                    taken.push(key);
                } else {
                    skipped += 1;
                    if skipped > MAX_PREFETCH_SKIPS {
                        break;
                    }
                }
            }
            for key in taken {
                if let Some(p) = self.prefetch.remove(key) {
                    members.push((key, p));
                }
            }
        }
        self.count_steps(steps);

        self.add_group(
            prefetch,
            priority,
            Span::new(range.start, range.end, self.piece_len),
            members,
        );
    }

    /// Creates a group of `members` over `span`, ready to be handed out.
    fn add_group(
        &mut self,
        prefetch: bool,
        priority: u64,
        span: Span,
        members: Vec<(OffsetKey, Pending)>,
    ) -> u64 {
        let id = self.next_group;
        self.next_group += 1;
        let members: Vec<Member> = members
            .into_iter()
            .map(|((s, e, rid), p)| {
                let first = span.piece_of(s);
                let last = if e > s { span.piece_of(e - 1) } else { first };
                Member {
                    id: rid,
                    intent: p.intent,
                    range: s..e,
                    first,
                    last,
                    missing: last - first + 1,
                    done: false,
                }
            })
            .collect();
        let held = span.end - span.start;
        self.held_bytes += held;
        let ready = (prefetch, priority, span.start, id);
        self.ready.insert(ready);
        self.groups.insert(
            id,
            Group {
                span,
                next_piece: 0,
                pieces: BTreeMap::new(),
                held,
                undelivered: members.len(),
                members,
                priority,
                ready,
            },
        );
        id
    }

    /// Whether a read of `len` bytes fits the in-flight byte budget now.
    fn fits(&self, len: u64) -> bool {
        self.in_flight.is_empty()
            || self
                .in_flight_bytes
                .checked_add(len)
                .is_some_and(|total| total <= self.budget.max_in_flight_bytes)
    }

    /// Hands out the next needed piece of group `id`, if it fits (or
    /// `check` is false). Returns false if a piece is left that does not fit.
    fn hand_out_next(&mut self, id: u64, check: bool, out: &mut Vec<PhysicalRead>) -> bool {
        let Some(group) = self.groups.get_mut(&id) else {
            return true;
        };
        // The pieces whose members all failed are not read.
        while group.next_piece < group.span.num_pieces && !needed(&group.members, group.next_piece)
        {
            let len = group.span.piece_bytes(group.next_piece);
            group.held -= len;
            self.held_bytes -= len;
            group.next_piece += 1;
        }
        if group.next_piece == group.span.num_pieces {
            self.ready.remove(&group.ready);
            return true;
        }
        let index = group.next_piece;
        let range = group.span.piece_range(index);
        let len = range.end - range.start;
        let fits = self.in_flight.is_empty()
            || self
                .in_flight_bytes
                .checked_add(len)
                .is_some_and(|total| total <= self.budget.max_in_flight_bytes);
        if check && !fits {
            return false;
        }
        group.next_piece += 1;
        group.held -= len;
        self.held_bytes -= len;
        if group.next_piece == group.span.num_pieces {
            self.ready.remove(&group.ready);
        }
        let read_id = PhysicalReadId(self.next_read);
        self.next_read += 1;
        self.in_flight_bytes = self.in_flight_bytes.saturating_add(len);
        self.in_flight.insert(
            read_id,
            Piece {
                group: id,
                index,
                len,
            },
        );
        out.push(PhysicalRead {
            id: read_id,
            range,
            priority: group.priority,
        });
        true
    }

    /// Completes the physical read `id` with its bytes, and appends to `out`
    /// every logical request that now has all its bytes, each exactly once.
    ///
    /// Fails, and changes nothing, if `id` is not a read in flight, or
    /// `data` is shorter than its range ([`ParquetError::EOF`]) or longer
    /// ([`ParquetError::InvalidInput`]); the read can then be completed
    /// again, or failed.
    pub fn complete(
        &mut self,
        id: PhysicalReadId,
        data: Bytes,
        out: &mut Vec<(RequestId, Bytes)>,
    ) -> Result<()> {
        let Some(&piece) = self.in_flight.get(&id) else {
            return Err(ParquetError::InvalidInput(format!(
                "{id:?} is not a physical read in flight"
            )));
        };
        let got = data.len() as u64;
        if got < piece.len {
            return Err(ParquetError::EOF(format!(
                "{id:?} returned {got} bytes, its range has {}",
                piece.len
            )));
        }
        if got > piece.len {
            return Err(ParquetError::InvalidInput(format!(
                "{id:?} returned {got} bytes, more than the {} of its range",
                piece.len
            )));
        }
        self.in_flight.remove(&id);
        self.in_flight_bytes -= piece.len;
        let Some(group) = self.groups.get_mut(&piece.group) else {
            // Every request of the read failed while it was in flight.
            return Ok(());
        };
        group.pieces.insert(piece.index, data);
        group.held += piece.len;
        self.held_bytes += piece.len;
        let (mut lo, mut hi) = (piece.index, piece.index);
        let visited = group.members.len() as u64;
        for m in &mut group.members {
            if m.done || !m.covers(piece.index) {
                continue;
            }
            m.missing -= 1;
            if m.missing == 0 {
                out.push((m.id, assemble(&group.span, &group.pieces, m)));
                m.done = true;
                group.undelivered -= 1;
                self.live.remove(&m.id);
                lo = lo.min(m.first);
                hi = hi.max(m.last);
            }
        }
        self.release(piece.group, lo..=hi);
        self.count_steps(visited);
        Ok(())
    }

    /// Reports that the physical read `id` failed, and appends to `out`
    /// every logical request it served, with its intent; the read's
    /// concurrency slot and bytes are free again. Those requests are done
    /// for the scheduler (their ids may be enqueued again); the caller answers
    /// each one with its decoder's `fail` (or `decline`, for a prefetch).
    /// Requests of the same coalesced read that other reads serve are not
    /// affected.
    ///
    /// Fails, and changes nothing, if `id` is not a read in flight.
    pub fn fail(&mut self, id: PhysicalReadId, out: &mut Vec<(RequestId, IoIntent)>) -> Result<()> {
        let Some(piece) = self.in_flight.remove(&id) else {
            return Err(ParquetError::InvalidInput(format!(
                "{id:?} is not a physical read in flight"
            )));
        };
        self.in_flight_bytes -= piece.len;
        let Some(group) = self.groups.get_mut(&piece.group) else {
            return Ok(());
        };
        let (mut lo, mut hi) = (piece.index, piece.index);
        for m in &mut group.members {
            if m.done || !m.covers(piece.index) {
                continue;
            }
            out.push((m.id, m.intent));
            m.done = true;
            group.undelivered -= 1;
            self.live.remove(&m.id);
            lo = lo.min(m.first);
            hi = hi.max(m.last);
        }
        self.release(piece.group, lo..=hi);
        Ok(())
    }

    /// Drops the completed pieces of group `id` in `pieces` that no member
    /// needs any more, and the group once every member is done.
    fn release(&mut self, id: u64, pieces: RangeInclusive<u64>) {
        let Some(group) = self.groups.get_mut(&id) else {
            return;
        };
        if group.undelivered == 0 {
            self.held_bytes -= group.held;
            self.ready.remove(&group.ready);
            self.groups.remove(&id);
            return;
        }
        let unneeded: Vec<u64> = group
            .pieces
            .range(pieces)
            .map(|(&i, _)| i)
            .filter(|&i| !needed(&group.members, i))
            .collect();
        for i in unneeded {
            group.pieces.remove(&i);
            let len = group.span.piece_bytes(i);
            group.held -= len;
            self.held_bytes -= len;
        }
    }

    /// Appends to `out` the prefetch requests the scheduler declined since the
    /// last call; the decoder learns of them through its `decline`. Their
    /// ids may be enqueued again.
    pub fn drain_declined(&mut self, out: &mut Vec<RequestId>) {
        out.append(&mut self.declined);
    }

    /// The bytes of the physical reads in flight.
    pub fn in_flight_bytes(&self) -> u64 {
        self.in_flight_bytes
    }

    /// The number of physical reads in flight.
    pub fn in_flight_count(&self) -> usize {
        self.in_flight.len()
    }

    /// The bytes the scheduler has committed to: the reads in flight, the
    /// pieces of planned reads not yet handed out, and the completed pieces
    /// it holds for a request split over several reads.
    pub fn committed_bytes(&self) -> u64 {
        self.in_flight_bytes.saturating_add(self.held_bytes)
    }
}

#[cfg(test)]
mod tests;
