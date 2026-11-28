//! [`IoPlanner`]: logical requests in, coalesced and split physical reads
//! out, and the bytes of each logical request back.

use std::collections::{HashMap, HashSet};
use std::ops::Range;

use bytes::Bytes;
use par1_format::errors::{ParquetError, Result};

use super::IoHints;
use crate::decoder::{IoIntent, IoRequest, RequestId};

/// The identifier of one physical read handed out by an [`IoPlanner`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PhysicalReadId(pub u64);

/// One read for the source to perform: a coalesced or split byte range.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PhysicalRead {
    /// The identifier to pass to [`IoPlanner::complete`] with the bytes.
    pub id: PhysicalReadId,
    /// The byte range to read.
    pub range: Range<u64>,
    /// The smallest priority of the logical requests this read serves
    /// (lower is needed sooner).
    pub priority: u64,
}

/// The memory and concurrency limits of an [`IoPlanner`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IoBudget {
    /// The bytes of all physical reads in flight at once. A required read
    /// larger than this is still handed out when nothing else is in flight,
    /// so that the read cannot stall.
    pub max_in_flight_bytes: u64,
    /// The bytes the decoder may hold plus the bytes in flight before a
    /// prefetch is declined instead of read.
    pub max_buffered_bytes: u64,
    /// The physical reads in flight at once. The planner uses the smaller of
    /// this and [`IoHints::concurrency`], and at least 1.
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

/// Turns the logical [`IoRequest`]s of a decoder into physical reads, and
/// the bytes of those reads back into the bytes of each logical request.
///
/// The planner does no I/O. Its caller loops:
///
/// 1. [`enqueue`](Self::enqueue) the requests a decoder drained;
/// 2. [`next_reads`](Self::next_reads) to get the reads to perform now;
/// 3. [`complete`](Self::complete) each read with its bytes, which yields
///    `(RequestId, Bytes)` pairs for the decoder;
/// 4. [`drain_declined`](Self::drain_declined) the prefetches the planner
///    will not read, for the decoder's `decline`.
///
/// Planning: requests whose ranges are at most
/// [`IoHints::coalesce_gap`] apart are read together while the read stays
/// within [`IoHints::max_request`] (a range inside the read so far always
/// joins it); a single range larger than that is split into reads of at most
/// `max_request` bytes. Reads are handed out in order of intent (a read that
/// serves a [`Required`](IoIntent::Required) request first), then priority,
/// then offset, while the [`IoBudget`] allows; a read that does not fit
/// stops the handing out, so that a later read never overtakes an earlier
/// one. With [`IoHints::in_memory`] every request is one read, handed out
/// at once.
///
/// Overlapping and identical ranges are fine: each request gets exactly its
/// own bytes, once. A request served by one read gets a zero-copy
/// [`Bytes::slice`] of it; a caller that keeps such a slice in a long-lived
/// cache should copy it, or it keeps the whole read alive. A request split
/// over several reads gets a new buffer.
#[derive(Debug)]
pub struct IoPlanner {
    in_memory: bool,
    coalesce_gap: u64,
    max_request: u64,
    concurrency: usize,
    budget: IoBudget,
    /// Requests not yet planned into a read.
    pending: Vec<IoRequest>,
    /// The ids of every request enqueued and not yet delivered or declined.
    live: HashSet<RequestId>,
    /// Reads planned and not yet handed out (the rest of a split request).
    queued: Vec<Queued>,
    /// Reads handed out and not yet completed.
    in_flight: HashMap<PhysicalReadId, Piece>,
    in_flight_bytes: u64,
    groups: HashMap<u64, Group>,
    declined: Vec<RequestId>,
    next_read: u64,
    next_group: u64,
}

/// Requests read together: one contiguous range, cut into pieces of at
/// most `piece_len` bytes, each one physical read.
#[derive(Debug)]
struct Group {
    start: u64,
    end: u64,
    piece_len: u64,
    /// The bytes of each completed piece, while a member still needs them.
    pieces: Vec<Option<Bytes>>,
    members: Vec<Member>,
    undelivered: usize,
}

#[derive(Debug)]
struct Member {
    id: RequestId,
    range: Range<u64>,
    /// The pieces that hold the range.
    first: usize,
    last: usize,
    /// The pieces of `first..=last` not completed yet; 0 once delivered.
    missing: usize,
}

/// A physical read of the piece `index` of group `group`.
#[derive(Debug, Clone, Copy)]
struct Piece {
    group: u64,
    index: usize,
    len: u64,
}

#[derive(Debug)]
struct Queued {
    read: PhysicalRead,
    piece: Piece,
    required: bool,
}

/// A group planned in [`IoPlanner::next_reads`], not yet created.
#[derive(Debug)]
struct Candidate {
    start: u64,
    end: u64,
    required: bool,
    priority: u64,
    members: Vec<usize>,
}

impl Group {
    fn num_pieces(&self) -> usize {
        self.pieces.len()
    }

    fn piece_range(&self, index: usize) -> Range<u64> {
        // `index < num_pieces`, so `index * piece_len < end - start`.
        let start = self.start + index as u64 * self.piece_len;
        start..start.saturating_add(self.piece_len).min(self.end)
    }

    /// The piece that holds offset `at` of the group.
    fn piece_of(&self, at: u64) -> usize {
        let last = self.num_pieces() - 1;
        let index = (at - self.start) / self.piece_len;
        usize::try_from(index).map_or(last, |i| i.min(last))
    }

    /// The bytes of a member whose pieces are all complete.
    fn assemble(&self, member: &Member) -> Bytes {
        let piece_bytes = |index: usize| -> (Range<u64>, &Bytes) {
            let bytes = self.pieces[index]
                .as_ref()
                .expect("a member is assembled once all its pieces are complete");
            (self.piece_range(index), bytes)
        };
        if member.first == member.last {
            let (piece, bytes) = piece_bytes(member.first);
            // The member lies inside the piece, and `bytes.len()` is the
            // piece's length (checked in `complete`).
            let from = (member.range.start - piece.start) as usize;
            let to = (member.range.end - piece.start) as usize;
            return bytes.slice(from..to);
        }
        let mut out = Vec::with_capacity((member.range.end - member.range.start) as usize);
        for index in member.first..=member.last {
            let (piece, bytes) = piece_bytes(index);
            let from = (member.range.start.max(piece.start) - piece.start) as usize;
            let to = (member.range.end.min(piece.end) - piece.start) as usize;
            out.extend_from_slice(&bytes[from..to]);
        }
        Bytes::from(out)
    }
}

impl IoPlanner {
    /// A planner for a source with `hints`, within `budget`.
    pub fn new(hints: IoHints, budget: IoBudget) -> Self {
        Self {
            in_memory: hints.in_memory,
            coalesce_gap: hints.coalesce_gap,
            max_request: hints.max_request.max(1),
            concurrency: budget.max_concurrency.min(hints.concurrency).max(1),
            budget,
            pending: Vec::new(),
            live: HashSet::new(),
            queued: Vec::new(),
            in_flight: HashMap::new(),
            in_flight_bytes: 0,
            groups: HashMap::new(),
            declined: Vec::new(),
            next_read: 0,
            next_group: 0,
        }
    }

    /// Registers logical requests, to be planned by the next
    /// [`Self::next_reads`].
    ///
    /// Fails, and registers none of them, if a range's start is after its
    /// end, or an id is already registered and not yet delivered or declined
    /// (in this call or an earlier one).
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
        self.pending.extend(requests);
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
    /// the bytes in flight and `buffered_bytes` exceed
    /// [`IoBudget::max_buffered_bytes`], or its bytes alone exceed
    /// `max_in_flight_bytes`.
    pub fn next_reads(&mut self, buffered_bytes: u64, out: &mut Vec<PhysicalRead>) {
        if self.in_memory {
            self.next_reads_in_memory(out);
            return;
        }
        let candidates = self.plan();

        // The queued reads and the new groups, in the order they go out.
        enum Next {
            Queued(usize),
            Group(usize),
        }
        let mut order: Vec<(bool, u64, u64, Next)> = self
            .queued
            .iter()
            .enumerate()
            .map(|(i, q)| {
                (
                    q.required,
                    q.read.priority,
                    q.read.range.start,
                    Next::Queued(i),
                )
            })
            .chain(
                candidates
                    .iter()
                    .enumerate()
                    .map(|(i, c)| (c.required, c.priority, c.start, Next::Group(i))),
            )
            .collect();
        order.sort_by_key(|&(required, priority, start, _)| (!required, priority, start));

        let mut issued_queued = vec![false; self.queued.len()];
        let mut planned = vec![false; candidates.len()];
        for (_, _, _, next) in order {
            match next {
                Next::Queued(i) => {
                    let len = self.queued[i].piece.len;
                    if !self.fits(len) {
                        break;
                    }
                    issued_queued[i] = true;
                    let q = &self.queued[i];
                    let (read, piece) = (q.read.clone(), q.piece);
                    self.hand_out(read, piece, out);
                }
                Next::Group(i) => {
                    let c = &candidates[i];
                    let len = c.end - c.start;
                    if !c.required {
                        let memory = buffered_bytes
                            .saturating_add(self.in_flight_bytes)
                            .saturating_add(len);
                        if len > self.budget.max_in_flight_bytes
                            || memory > self.budget.max_buffered_bytes
                        {
                            planned[i] = true;
                            self.declined
                                .extend(c.members.iter().map(|&m| self.pending[m].id));
                            for &m in &c.members {
                                self.live.remove(&self.pending[m].id);
                            }
                            continue;
                        }
                    }
                    if !self.fits(len.min(self.max_request)) {
                        break;
                    }
                    planned[i] = true;
                    if !self.create_group(c, out) {
                        break;
                    }
                }
            }
        }

        let mut keep = issued_queued.into_iter().map(|issued| !issued);
        self.queued.retain(|_| keep.next().unwrap_or(true));
        let mut taken = vec![false; self.pending.len()];
        for (c, _) in candidates.iter().zip(&planned).filter(|(_, p)| **p) {
            for &m in &c.members {
                taken[m] = true;
            }
        }
        let mut keep = taken.into_iter().map(|t| !t);
        self.pending.retain(|_| keep.next().unwrap_or(true));
    }

    /// Hands out one read per pending request.
    fn next_reads_in_memory(&mut self, out: &mut Vec<PhysicalRead>) {
        let mut pending = std::mem::take(&mut self.pending);
        pending.sort_by_key(|r| (r.intent != IoIntent::Required, r.priority, r.range.start));
        for r in pending {
            let id = self.new_group(r.range.start, r.range.end, u64::MAX, &[&r]);
            let piece = Piece {
                group: id,
                index: 0,
                len: r.range.end - r.range.start,
            };
            let read = self.new_read(r.range.clone(), r.priority);
            self.hand_out(read, piece, out);
        }
    }

    /// The groups the pending requests coalesce into, in offset order.
    fn plan(&mut self) -> Vec<Candidate> {
        self.pending
            .sort_by_key(|r| (r.range.start, r.range.end, r.id));
        let mut out: Vec<Candidate> = Vec::new();
        for (i, r) in self.pending.iter().enumerate() {
            let required = r.intent == IoIntent::Required;
            if let Some(c) = out.last_mut() {
                // Sorted by start, so `r.range.start >= c.start`.
                let joins = r.range.end <= c.end
                    || (r.range.start <= c.end.saturating_add(self.coalesce_gap)
                        && r.range.end.max(c.end) - c.start <= self.max_request);
                if joins {
                    c.end = c.end.max(r.range.end);
                    c.required |= required;
                    c.priority = c.priority.min(r.priority);
                    c.members.push(i);
                    continue;
                }
            }
            out.push(Candidate {
                start: r.range.start,
                end: r.range.end,
                required,
                priority: r.priority,
                members: vec![i],
            });
        }
        out
    }

    /// Whether a read of `len` bytes may be handed out now.
    fn fits(&self, len: u64) -> bool {
        if self.in_flight.len() >= self.concurrency {
            return false;
        }
        self.in_flight.is_empty()
            || self
                .in_flight_bytes
                .checked_add(len)
                .is_some_and(|total| total <= self.budget.max_in_flight_bytes)
    }

    /// Creates the group of `c` and hands out as many of its pieces as fit;
    /// the rest wait in `queued`. Returns whether all were handed out.
    fn create_group(&mut self, c: &Candidate, out: &mut Vec<PhysicalRead>) -> bool {
        let members: Vec<IoRequest> = c.members.iter().map(|&m| self.pending[m].clone()).collect();
        let refs: Vec<&IoRequest> = members.iter().collect();
        let id = self.new_group(c.start, c.end, self.max_request, &refs);
        let ranges: Vec<Range<u64>> = {
            let group = &self.groups[&id];
            (0..group.num_pieces())
                .map(|i| group.piece_range(i))
                .collect()
        };
        let mut blocked = false;
        for (index, range) in ranges.into_iter().enumerate() {
            let piece = Piece {
                group: id,
                index,
                len: range.end - range.start,
            };
            let read = self.new_read(range, c.priority);
            if !blocked && self.fits(piece.len) {
                self.hand_out(read, piece, out);
            } else {
                blocked = true;
                self.queued.push(Queued {
                    read,
                    piece,
                    required: c.required,
                });
            }
        }
        !blocked
    }

    fn new_group(&mut self, start: u64, end: u64, piece_len: u64, members: &[&IoRequest]) -> u64 {
        let piece_len = piece_len.max(1);
        let span = end - start;
        // At least one piece, so that an empty range is read (as nothing).
        let num_pieces = usize::try_from(span.div_ceil(piece_len).max(1)).unwrap_or(usize::MAX);
        let mut group = Group {
            start,
            end,
            piece_len,
            pieces: vec![None; num_pieces],
            members: Vec::with_capacity(members.len()),
            undelivered: members.len(),
        };
        for r in members {
            let first = group.piece_of(r.range.start);
            let last = if r.range.end > r.range.start {
                group.piece_of(r.range.end - 1)
            } else {
                first
            };
            group.members.push(Member {
                id: r.id,
                range: r.range.clone(),
                first,
                last,
                missing: last - first + 1,
            });
        }
        let id = self.next_group;
        self.next_group += 1;
        self.groups.insert(id, group);
        id
    }

    fn new_read(&mut self, range: Range<u64>, priority: u64) -> PhysicalRead {
        let id = PhysicalReadId(self.next_read);
        self.next_read += 1;
        PhysicalRead {
            id,
            range,
            priority,
        }
    }

    fn hand_out(&mut self, read: PhysicalRead, piece: Piece, out: &mut Vec<PhysicalRead>) {
        self.in_flight_bytes = self.in_flight_bytes.saturating_add(piece.len);
        self.in_flight.insert(read.id, piece);
        out.push(read);
    }

    /// Completes the physical read `id` with its bytes, and appends to `out`
    /// every logical request that now has all its bytes, each exactly once.
    ///
    /// Fails, and changes nothing, if `id` is not a read in flight or `data`
    /// is not as long as its range; the read can then be completed again.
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
        if data.len() as u64 != piece.len {
            return Err(ParquetError::EOF(format!(
                "{id:?} returned {} bytes, its range has {}",
                data.len(),
                piece.len
            )));
        }
        self.in_flight.remove(&id);
        self.in_flight_bytes -= piece.len;
        let Some(group) = self.groups.get_mut(&piece.group) else {
            return Ok(());
        };
        group.pieces[piece.index] = Some(data);
        let mut still_needed = false;
        for m in 0..group.members.len() {
            let member = &group.members[m];
            if member.missing == 0 || !(member.first..=member.last).contains(&piece.index) {
                continue;
            }
            group.members[m].missing -= 1;
            let member = &group.members[m];
            if member.missing == 0 {
                out.push((member.id, group.assemble(member)));
                self.live.remove(&member.id);
                group.undelivered -= 1;
            } else {
                still_needed = true;
            }
        }
        if group.undelivered == 0 {
            self.groups.remove(&piece.group);
        } else if !still_needed {
            group.pieces[piece.index] = None;
        }
        Ok(())
    }

    /// Appends to `out` the prefetch requests the planner declined since the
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
}

#[cfg(test)]
mod tests;
