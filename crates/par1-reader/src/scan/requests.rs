//! Logical I/O request tracking ([`RequestTracker`]), ownership keys
//! ([`ReqKey`], [`LeafSlot`], [`SlotKind`]), and byte-budget totals.

use std::collections::HashMap;
use std::ops::Range;

use crate::io::{IoIntent, IoRequest, RangeKind, RequestId};

/// Which portion of a leaf column chunk a [`LeafSlot`] identifies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum SlotKind {
    /// Full column chunk (`Pages::new`).
    Contiguous,
    /// Dictionary prefix `[chunk_start, first_page.offset)` for a sparse leaf.
    DictPrefix,
    /// Single data page identified by its ordinal in `LeafFetchPlan::validated_oi`.
    Page(usize),
}

impl SlotKind {
    #[inline]
    pub(super) fn range_kind_and_page(self) -> (RangeKind, Option<u32>) {
        match self {
            Self::Contiguous => (RangeKind::ColumnChunk, None),
            Self::DictPrefix => (RangeKind::DictionaryPage, None),
            Self::Page(ordinal) => (RangeKind::DataPage, u32::try_from(ordinal).ok()),
        }
    }
}

/// Identifies one logical byte-range slot inside a [`RowGroupInput`](super::input::RowGroupInput).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct LeafSlot {
    pub(super) leaf_idx: usize,
    pub(super) kind: SlotKind,
}

/// Typed owner and target key for one [`IoRequest`] tracked by [`RequestTracker`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ReqKey {
    Bloom { plan_idx: usize },
    PageIndex { plan_idx: usize },
    Leaf { plan_idx: usize, slot: LeafSlot },
}

impl ReqKey {
    #[inline]
    pub(super) fn plan_idx(self) -> usize {
        match self {
            Self::Bloom { plan_idx }
            | Self::PageIndex { plan_idx }
            | Self::Leaf { plan_idx, .. } => plan_idx,
        }
    }
}

/// Metadata recorded for an active request awaiting completion in [`RequestTracker`].
#[derive(Debug, Clone, Copy)]
pub(super) struct LedgerEntry<K> {
    pub(super) key: K,
    pub(super) intent: IoIntent,
    pub(super) len: u64,
    drained: bool,
}

/// Tracks queued, drained in-flight, and abandoned byte-range requests with
/// O(1) `pending_bytes` and `in_flight_bytes` totals.
#[derive(Debug)]
pub(super) struct RequestTracker<K> {
    pending: Vec<IoRequest>,
    outstanding: HashMap<RequestId, LedgerEntry<K>>,
    abandoned: HashMap<RequestId, u64>,
    pending_bytes: u64,
    in_flight_bytes: u64,
    next_priority: u64,
}

impl<K: Copy> RequestTracker<K> {
    pub(super) fn new() -> Self {
        Self {
            pending: Vec::new(),
            outstanding: HashMap::new(),
            abandoned: HashMap::new(),
            pending_bytes: 0,
            in_flight_bytes: 0,
            next_priority: 0,
        }
    }

    #[inline]
    pub(super) fn pending_len(&self) -> usize {
        self.pending.len()
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn pending_bytes(&self) -> u64 {
        self.pending_bytes
    }

    #[inline]
    pub(super) fn in_flight_bytes(&self) -> u64 {
        self.in_flight_bytes
    }

    #[inline]
    pub(super) fn total_committed_bytes(&self) -> u64 {
        self.pending_bytes.saturating_add(self.in_flight_bytes)
    }

    /// Whether any active request has already been drained to an external
    /// caller and has not yet been completed, declined, or failed.
    ///
    /// Drivers check this when attaching to a [`ParquetReader`](super::ParquetReader)
    /// so they fail cleanly instead of waiting indefinitely for responses no
    /// driver owns.
    #[inline]
    pub(super) fn has_external_in_flight(&self) -> bool {
        self.outstanding.values().any(|entry| entry.drained)
    }

    fn push_existing(&mut self, key: K, intent: IoIntent, mut req: IoRequest) {
        let len = req.range.end - req.range.start;
        req.priority = self.next_priority;
        self.next_priority += 1;
        self.pending_bytes += len;
        self.outstanding.insert(
            req.id,
            LedgerEntry {
                key,
                intent,
                len,
                drained: false,
            },
        );
        self.pending.push(req);
    }

    pub(super) fn push_forwarded(&mut self, key: K, reqs: Vec<IoRequest>) {
        for req in reqs {
            self.push_existing(key, IoIntent::Required, req);
        }
    }

    pub(super) fn push_forwarded_with_intent(
        &mut self,
        key: K,
        reqs: Vec<IoRequest>,
        mut intent_of: impl FnMut(&IoRequest) -> IoIntent,
    ) {
        for mut req in reqs {
            let intent = intent_of(&req);
            req.intent = intent;
            self.push_existing(key, intent, req);
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal helper registering one fresh logical byte-range request"
    )]
    pub(super) fn issue(
        &mut self,
        key: K,
        range: Range<u64>,
        intent: IoIntent,
        kind: RangeKind,
        row_group: usize,
        leaf: usize,
        page: Option<u32>,
    ) -> RequestId {
        let id = RequestId::fresh();
        self.push_existing(
            key,
            intent,
            IoRequest {
                id,
                range,
                intent,
                priority: 0,
                kind,
                row_group: u32::try_from(row_group).ok(),
                column: u32::try_from(leaf).ok(),
                page,
            },
        );
        id
    }

    pub(super) fn drain(&mut self, out: &mut Vec<IoRequest>) {
        for request in self.pending.drain(..) {
            if let Some(entry) = self.outstanding.get_mut(&request.id) {
                entry.drained = true;
                self.pending_bytes -= entry.len;
                self.in_flight_bytes += entry.len;
            }
            out.push(request);
        }
    }

    pub(super) fn get(&self, id: RequestId) -> Option<&LedgerEntry<K>> {
        self.outstanding.get(&id)
    }

    pub(super) fn take_abandoned(&mut self, id: RequestId) -> bool {
        if let Some(len) = self.abandoned.remove(&id) {
            self.in_flight_bytes -= len;
            true
        } else {
            false
        }
    }

    pub(super) fn complete(&mut self, id: RequestId) -> Option<LedgerEntry<K>> {
        let entry = self.outstanding.remove(&id)?;
        if entry.drained {
            self.in_flight_bytes -= entry.len;
        } else {
            self.pending_bytes -= entry.len;
            self.pending.retain(|r| r.id != id);
        }
        Some(entry)
    }

    pub(super) fn has_matching(&self, pred: impl Fn(&K) -> bool) -> bool {
        self.outstanding.values().any(|entry| pred(&entry.key))
    }

    pub(super) fn abandon_where(&mut self, drop_key: impl Fn(&K) -> bool) {
        self.pending.retain(|r| {
            self.outstanding
                .get(&r.id)
                .is_none_or(|entry| !drop_key(&entry.key))
        });
        let abandoned = &mut self.abandoned;
        let pending_bytes = &mut self.pending_bytes;
        self.outstanding.retain(|&id, entry| {
            if drop_key(&entry.key) {
                if entry.drained {
                    abandoned.insert(id, entry.len);
                } else {
                    *pending_bytes -= entry.len;
                }
                false
            } else {
                true
            }
        });
    }

    pub(super) fn abandon_all(&mut self) {
        self.pending.clear();
        self.pending_bytes = 0;
        for (id, entry) in self.outstanding.drain() {
            if entry.drained {
                self.abandoned.insert(id, entry.len);
            }
        }
    }

    pub(super) fn clear_abandoned(&mut self) {
        debug_assert!(
            self.outstanding.is_empty() && self.pending.is_empty() && self.pending_bytes == 0
        );
        self.abandoned.clear();
        self.in_flight_bytes = 0;
    }
}
