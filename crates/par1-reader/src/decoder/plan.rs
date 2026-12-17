//! Row-group fetch-stage planning, unified [`LeafFetchStore`] slot tracking,
//! and active lifecycle states (`Bloom` -> `PageIndex` -> `RowGroup`) used by
//! [`FileDecoder`](super::FileDecoder).

use std::collections::{HashMap, HashSet};
use std::ops::Range;

use bytes::Bytes;
use par1_format::errors::{ParquetError, Result};
use par1_format::metadata::RowGroupMetaData;
use par1_ir::buffer::BufPool;

use super::adaptive::AdaptiveFeedback;
use super::ranges::{
    chunk_range, dict_prefix_range, pad_range, page_byte_range, pages_for_row_range,
    pages_for_selection,
};
use super::row_group::window_state::ResidencySource;
use super::row_group::{
    BoundColumn, ChunkBytes, ColumnUsage, FilterRuntime, LeafChunk, LeafDemand,
    PROJECTION_NONE_FILTER_WINDOW, Resident, RowBudget, RowGroupState, RowGroupStep,
    RowGroupStepper,
};
use crate::filter::compile::FilterProg;
use crate::io::{IoHints, IoIntent, IoRequest, RangeKind, RequestId};
use crate::metadata::validate::{ValidatedOffsetIndex, validate_offset_index};
use crate::metadata::{BloomFilterLoader, PageIndexLoader, PageIndexProvider, PreparedMetadata};
use crate::page::SparsePage;
use crate::selection::RowSelection;
use crate::settings::FetchPolicy;
use crate::value::ChunkMeta;

/// Compact sorted-vector map of pending page ordinals to [`SlotState`].
/// Avoids instantiating `BTreeMap<usize, SlotState>` for small active page windows.
#[derive(Debug, Default)]
pub(crate) struct PageIo(Vec<(usize, SlotState)>);

impl PageIo {
    #[inline(never)]
    pub(crate) fn get(&self, key: usize) -> Option<&SlotState> {
        let idx = self.0.binary_search_by_key(&key, |(k, _)| *k).ok()?;
        Some(&self.0[idx].1)
    }

    #[inline(never)]
    pub(crate) fn insert(&mut self, key: usize, value: SlotState) {
        if self.0.last().is_none_or(|(k, _)| *k < key) {
            self.0.push((key, value));
            return;
        }
        match self.0.binary_search_by_key(&key, |(k, _)| *k) {
            Ok(idx) => self.0[idx].1 = value,
            Err(idx) => self.0.insert(idx, (key, value)),
        }
    }

    #[inline(never)]
    pub(crate) fn remove(&mut self, key: usize) -> Option<SlotState> {
        let idx = self.0.binary_search_by_key(&key, |(k, _)| *k).ok()?;
        Some(self.0.remove(idx).1)
    }
}

/// Resolved fetch schedule for an active row group.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FetchStrategy {
    /// Pre-issue every required byte range covering `0..rg_rows` in 1 RTT.
    RowGroup,
    /// Demand-drive filter and output leaf fetches per window with optional
    /// next-window and payload-tail lookahead prefetching.
    FilterFirst,
}

/// Fetch and delivery lifecycle state of one byte-range slot.
#[derive(Debug, Default)]
pub(crate) enum SlotState {
    /// Not yet requested.
    #[default]
    Missing,
    /// Request issued and awaiting an answer.
    InFlight { id: RequestId, intent: IoIntent },
    /// A declinable prefetch was declined or failed; upgraded once to
    /// [`IoIntent::Required`] when needed to make progress.
    Declined,
    /// Bytes received and buffered, awaiting delivery into [`RowGroupState`].
    Ready(Bytes),
    /// Bytes already delivered into [`RowGroupState`].
    Delivered,
}

/// Which portion of a leaf column chunk a [`LeafSlot`] identifies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SlotKind {
    /// Full column chunk (`Pages::new`).
    Contiguous,
    /// Dictionary prefix `[chunk_start, first_page.offset)` for a sparse leaf.
    DictPrefix,
    /// Single data page identified by its ordinal in `LeafFetchPlan::validated_oi`.
    Page(usize),
}

impl SlotKind {
    #[inline]
    pub(crate) fn range_kind_and_page(self) -> (RangeKind, Option<u32>) {
        match self {
            Self::Contiguous => (RangeKind::ColumnChunk, None),
            Self::DictPrefix => (RangeKind::DictionaryPage, None),
            Self::Page(ordinal) => (RangeKind::DataPage, u32::try_from(ordinal).ok()),
        }
    }
}

/// Identifies one logical byte-range slot inside a [`LeafFetchStore`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LeafSlot {
    pub(crate) leaf_idx: usize,
    pub(crate) kind: SlotKind,
}

/// Typed owner and target key for one [`IoRequest`] tracked by [`RequestLedger`].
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

/// Metadata recorded for an active request awaiting completion in [`RequestLedger`].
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
pub(super) struct RequestLedger<K> {
    pending: Vec<IoRequest>,
    outstanding: HashMap<RequestId, LedgerEntry<K>>,
    abandoned: HashMap<RequestId, u64>,
    pending_bytes: u64,
    in_flight_bytes: u64,
    next_priority: u64,
}

impl<K: Copy> RequestLedger<K> {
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

/// Validated per-leaf fetch plan (usage, chunk metadata, byte ranges, and
/// optional `OffsetIndex`) for one row group.
#[derive(Debug, Clone)]
pub(crate) struct LeafFetchPlan {
    pub(crate) leaf: usize,
    pub(crate) usage: ColumnUsage,
    pub(crate) meta: ChunkMeta,
    pub(crate) uncompressed_size: u64,
    pub(crate) chunk_range: Range<u64>,
    pub(crate) padded_range: Range<u64>,
    pub(crate) validated_oi: Option<ValidatedOffsetIndex>,
    pub(crate) dict_prefix_range: Option<Range<u64>>,
}

/// Active bloom filter loading stage for the front row group.
#[derive(Debug)]
pub(crate) struct BloomStage {
    pub(crate) plan_idx: usize,
    pub(crate) row_group: usize,
    pub(crate) base_selection: RowSelection,
    pub(crate) filters: FilterRuntime,
    pub(crate) for_batch: bool,
    pub(crate) loader: BloomFilterLoader,
}

/// Active lazy `PageIndexLoader` stage for the front row group.
#[derive(Debug)]
pub(crate) struct PageIndexStage {
    pub(crate) plan_idx: usize,
    pub(crate) row_group: usize,
    pub(crate) base_selection: RowSelection,
    pub(crate) filters: Option<FilterRuntime>,
    pub(crate) for_batch: bool,
    pub(crate) loader: PageIndexLoader,
    pub(crate) run_ci_pruning: bool,
}

/// Layout-specific slot state owned by one [`FetchingLeaf`].
#[derive(Debug)]
pub(crate) enum LeafLayout {
    /// Full padded column chunk.
    Contiguous { chunk: SlotState },
    /// Optional dictionary prefix plus selected data pages indexed by ordinal.
    Sparse {
        dict: SlotState,
        pages: PageIo,
        /// Sorted ascending page ordinals overlapping the initial selection
        /// when [`FetchStrategy::RowGroup`] fetches a strict subset of pages;
        /// `None` permits any page overlapping the requested row range.
        allowed_pages: Option<Vec<usize>>,
        /// Highest page ordinal already delivered into `RowGroupState`.
        highest_delivered_ordinal: Option<usize>,
        /// Total distinct page ordinals delivered into `RowGroupState`.
        delivered_page_count: usize,
    },
}

/// Per-leaf fetch and delivery tracker inside [`LeafFetchStore`].
#[derive(Debug)]
pub(crate) struct FetchingLeaf {
    pub(crate) plan: LeafFetchPlan,
    pub(crate) layout: LeafLayout,
}

#[inline]
fn dict_needed(dict_prefix_range: Option<&Range<u64>>, allowed_pages: Option<&[usize]>) -> bool {
    dict_prefix_range.is_some() && !allowed_pages.is_some_and(<[usize]>::is_empty)
}

enum SparseOrdinals<'a> {
    Range(Range<usize>),
    Slice(&'a [usize]),
}

impl SparseOrdinals<'_> {
    fn iter(&self) -> impl Iterator<Item = usize> + '_ {
        let (range, slice) = match self {
            Self::Range(r) => (r.clone(), &[][..]),
            Self::Slice(s) => (0..0, *s),
        };
        range.chain(slice.iter().copied())
    }
}

fn sparse_ordinals<'a>(
    oi: &ValidatedOffsetIndex,
    allowed_pages: Option<&'a [usize]>,
    row_range: Range<usize>,
) -> SparseOrdinals<'a> {
    let needed = pages_for_row_range(oi, row_range);
    match allowed_pages {
        Some(ords) => {
            let lo = ords.partition_point(|&o| o < needed.start);
            let hi = ords.partition_point(|&o| o < needed.end);
            SparseOrdinals::Slice(&ords[lo..hi])
        }
        None => SparseOrdinals::Range(needed),
    }
}

#[inline]
fn slot_needs_request(state: &SlotState, intent: IoIntent, missing: &mut bool) -> bool {
    match state {
        SlotState::Ready(_) | SlotState::Delivered => false,
        SlotState::InFlight { .. } => {
            *missing = true;
            false
        }
        SlotState::Declined => {
            *missing = true;
            intent == IoIntent::Required
        }
        SlotState::Missing => {
            *missing = true;
            true
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal helper issuing one leaf byte-range slot into RequestLedger"
)]
fn issue_slot(
    ledger: &mut RequestLedger<ReqKey>,
    plan_idx: usize,
    row_group: usize,
    leaf: usize,
    slot: LeafSlot,
    range: Range<u64>,
    intent: IoIntent,
    prefetch_budget: u64,
    projected_bytes: &mut u64,
) -> Option<SlotState> {
    let len = range.end - range.start;
    if intent != IoIntent::Required && projected_bytes.saturating_add(len) > prefetch_budget {
        return None;
    }
    *projected_bytes = projected_bytes.saturating_add(len);
    let (kind, page) = slot.kind.range_kind_and_page();
    let id = ledger.issue(
        ReqKey::Leaf { plan_idx, slot },
        range,
        intent,
        kind,
        row_group,
        leaf,
        page,
    );
    Some(SlotState::InFlight { id, intent })
}

impl FetchingLeaf {
    fn contiguous(plan: LeafFetchPlan) -> Self {
        Self {
            plan,
            layout: LeafLayout::Contiguous {
                chunk: SlotState::Missing,
            },
        }
    }

    fn sparse(plan: LeafFetchPlan, allowed_pages: Option<Vec<usize>>) -> Self {
        debug_assert!(plan.validated_oi.is_some());
        Self {
            plan,
            layout: LeafLayout::Sparse {
                dict: SlotState::Missing,
                pages: PageIo::default(),
                allowed_pages,
                highest_delivered_ordinal: None,
                delivered_page_count: 0,
            },
        }
    }

    fn for_row_group(plan: LeafFetchPlan, selection: &RowSelection) -> Self {
        if let Some(oi) = &plan.validated_oi {
            let ords = pages_for_selection(oi, selection);
            if ords.len() < oi.pages.len() {
                return Self::sparse(plan, Some(ords));
            }
        }
        Self::contiguous(plan)
    }

    fn for_filter_first(plan: LeafFetchPlan) -> Self {
        if plan.validated_oi.is_some() {
            Self::sparse(plan, None)
        } else {
            Self::contiguous(plan)
        }
    }

    fn slot_state(&self, kind: SlotKind) -> &SlotState {
        match (&self.layout, kind) {
            (LeafLayout::Contiguous { chunk }, SlotKind::Contiguous) => chunk,
            (LeafLayout::Sparse { dict, .. }, SlotKind::DictPrefix) => dict,
            (
                LeafLayout::Sparse {
                    pages,
                    highest_delivered_ordinal,
                    ..
                },
                SlotKind::Page(ordinal),
            ) => {
                if highest_delivered_ordinal.is_some_and(|delivered| ordinal <= delivered) {
                    &SlotState::Delivered
                } else {
                    pages.get(ordinal).unwrap_or(&SlotState::Missing)
                }
            }
            _ => unreachable!("slot kind matches leaf layout"),
        }
    }

    fn set_slot_state(&mut self, kind: SlotKind, state: SlotState) {
        match (&mut self.layout, kind) {
            (LeafLayout::Contiguous { chunk }, SlotKind::Contiguous) => *chunk = state,
            (LeafLayout::Sparse { dict, .. }, SlotKind::DictPrefix) => *dict = state,
            (LeafLayout::Sparse { pages, .. }, SlotKind::Page(ordinal)) => {
                pages.insert(ordinal, state);
            }
            _ => unreachable!("slot kind matches leaf layout"),
        }
    }

    fn dict_prefix_start(&self) -> u64 {
        self.plan
            .dict_prefix_range
            .as_ref()
            .map_or(self.plan.chunk_range.start, |r| r.start)
    }

    /// Whether every required byte covering `row_range` is ready or delivered.
    fn is_range_ready(&self, row_range: Range<usize>) -> bool {
        match &self.layout {
            LeafLayout::Contiguous { chunk } => {
                matches!(chunk, SlotState::Ready(_) | SlotState::Delivered)
            }
            LeafLayout::Sparse {
                dict,
                pages,
                allowed_pages,
                highest_delivered_ordinal,
                ..
            } => {
                let oi = self
                    .plan
                    .validated_oi
                    .as_ref()
                    .expect("sparse leaf carries validated OffsetIndex");
                if dict_needed(
                    self.plan.dict_prefix_range.as_ref(),
                    allowed_pages.as_deref(),
                ) && !matches!(dict, SlotState::Ready(_) | SlotState::Delivered)
                {
                    return false;
                }
                for ord in sparse_ordinals(oi, allowed_pages.as_deref(), row_range).iter() {
                    if highest_delivered_ordinal.is_some_and(|delivered| ord <= delivered) {
                        continue;
                    }
                    if !matches!(pages.get(ord), Some(SlotState::Ready(_))) {
                        return false;
                    }
                }
                true
            }
        }
    }

    /// Delivers ready bytes covering `row_range` into `state`, preserving strict
    /// ascending page ordinal order and never re-delivering boundary pages.
    /// Returns bytes drained from buffered ready storage.
    fn flush_range_into(&mut self, row_range: Range<usize>, state: &mut RowGroupState) -> u64 {
        let mut released: u64 = 0;
        let dict_start = self.dict_prefix_start();
        match &mut self.layout {
            LeafLayout::Sparse {
                dict,
                pages,
                allowed_pages,
                highest_delivered_ordinal,
                delivered_page_count,
            } => {
                let oi = self
                    .plan
                    .validated_oi
                    .as_ref()
                    .expect("sparse leaf carries validated OffsetIndex");
                let dict_prefix = if dict_needed(
                    self.plan.dict_prefix_range.as_ref(),
                    allowed_pages.as_deref(),
                ) {
                    take_ready_as_delivered(dict).map(|bytes| {
                        released = released.saturating_add(bytes.len() as u64);
                        (bytes, dict_start)
                    })
                } else {
                    None
                };
                let mut to_deliver = Vec::new();
                for ord in sparse_ordinals(oi, allowed_pages.as_deref(), row_range).iter() {
                    if highest_delivered_ordinal.is_some_and(|last| ord <= last) {
                        continue;
                    }
                    if let Some(SlotState::Ready(bytes)) = pages.remove(ord) {
                        let p = &oi.pages[ord];
                        released = released.saturating_add(bytes.len() as u64);
                        to_deliver.push(SparsePage {
                            page_ordinal: u32::try_from(ord).unwrap_or(u32::MAX),
                            file_offset: p.offset,
                            first_row_index: p.first_row_index as u64,
                            row_count: p.row_count as u64,
                            bytes,
                        });
                        *highest_delivered_ordinal = Some(ord);
                        *delivered_page_count += 1;
                    }
                }
                if dict_prefix.is_some() || !to_deliver.is_empty() {
                    state.deliver_leaf_sparse(
                        self.plan.leaf,
                        dict_prefix,
                        to_deliver,
                        self.plan.meta.clone(),
                        self.plan.uncompressed_size,
                    );
                }
            }
            LeafLayout::Contiguous { chunk } => {
                if let Some(bytes) = take_ready_as_delivered(chunk) {
                    released = released.saturating_add(bytes.len() as u64);
                    state.deliver_leaf_contiguous(
                        self.plan.leaf,
                        LeafChunk {
                            bytes: ChunkBytes::Contiguous(bytes),
                            meta: self.plan.meta.clone(),
                            uncompressed_size: self.plan.uncompressed_size,
                        },
                    );
                }
            }
        }
        released
    }
}

fn take_ready_as_delivered(slot: &mut SlotState) -> Option<Bytes> {
    if !matches!(slot, SlotState::Ready(_)) {
        return None;
    }
    let SlotState::Ready(bytes) = std::mem::replace(slot, SlotState::Delivered) else {
        unreachable!();
    };
    Some(bytes)
}

/// Per-row-group leaf slot table and buffered compressed byte counter shared by
/// [`FetchStrategy::RowGroup`] and [`FetchStrategy::FilterFirst`].
#[derive(Debug)]
pub(crate) struct LeafFetchStore {
    leaves: Vec<FetchingLeaf>,
    buffered: u64,
}

impl LeafFetchStore {
    pub(crate) fn empty() -> Self {
        Self {
            leaves: Vec::new(),
            buffered: 0,
        }
    }

    pub(crate) fn for_strategy(
        strategy: FetchStrategy,
        plans: Vec<LeafFetchPlan>,
        selection: &RowSelection,
    ) -> Self {
        let leaves = plans
            .into_iter()
            .map(|plan| match strategy {
                FetchStrategy::RowGroup => FetchingLeaf::for_row_group(plan, selection),
                FetchStrategy::FilterFirst => FetchingLeaf::for_filter_first(plan),
            })
            .collect();
        Self {
            leaves,
            buffered: 0,
        }
    }

    #[inline]
    pub(crate) fn buffered_bytes(&self) -> u64 {
        self.buffered
    }

    /// Issues missing (or, for [`IoIntent::Required`], previously declined)
    /// byte-range requests matching `usage` covering `row_range` into `ledger`,
    /// enforcing `prefetch_budget` on non-required requests via
    /// `projected_bytes`. Returns whether any matching slot is still not ready
    /// or delivered.
    #[expect(
        clippy::too_many_arguments,
        reason = "single slot-issuance entry point servicing RowGroup, FilterFirst, and prefetch"
    )]
    pub(crate) fn request_range(
        &mut self,
        ledger: &mut RequestLedger<ReqKey>,
        plan_idx: usize,
        row_group: usize,
        usage: ColumnUsage,
        row_range: Range<usize>,
        intent: IoIntent,
        prefetch_budget: u64,
        projected_bytes: &mut u64,
    ) -> bool {
        let mut missing = false;
        for (leaf_idx, leaf) in self.leaves.iter_mut().enumerate() {
            if !leaf.plan.usage.intersects(usage) {
                continue;
            }
            let leaf_id = leaf.plan.leaf;
            match &mut leaf.layout {
                LeafLayout::Sparse {
                    dict,
                    pages,
                    allowed_pages,
                    highest_delivered_ordinal,
                    ..
                } => {
                    let oi = leaf
                        .plan
                        .validated_oi
                        .as_ref()
                        .expect("sparse leaf carries validated OffsetIndex");
                    if dict_needed(
                        leaf.plan.dict_prefix_range.as_ref(),
                        allowed_pages.as_deref(),
                    ) && let Some(dict_range) = &leaf.plan.dict_prefix_range
                        && slot_needs_request(dict, intent, &mut missing)
                        && let Some(next) = issue_slot(
                            ledger,
                            plan_idx,
                            row_group,
                            leaf_id,
                            LeafSlot {
                                leaf_idx,
                                kind: SlotKind::DictPrefix,
                            },
                            dict_range.clone(),
                            intent,
                            prefetch_budget,
                            projected_bytes,
                        )
                    {
                        *dict = next;
                    }
                    for ordinal in
                        sparse_ordinals(oi, allowed_pages.as_deref(), row_range.clone()).iter()
                    {
                        if highest_delivered_ordinal.is_some_and(|delivered| ordinal <= delivered) {
                            continue;
                        }
                        let state = pages.get(ordinal).unwrap_or(&SlotState::Missing);
                        if slot_needs_request(state, intent, &mut missing)
                            && let Some(next) = issue_slot(
                                ledger,
                                plan_idx,
                                row_group,
                                leaf_id,
                                LeafSlot {
                                    leaf_idx,
                                    kind: SlotKind::Page(ordinal),
                                },
                                page_byte_range(&oi.pages[ordinal]),
                                intent,
                                prefetch_budget,
                                projected_bytes,
                            )
                        {
                            pages.insert(ordinal, next);
                        }
                    }
                }
                LeafLayout::Contiguous { chunk } => {
                    if slot_needs_request(chunk, intent, &mut missing)
                        && let Some(next) = issue_slot(
                            ledger,
                            plan_idx,
                            row_group,
                            leaf_id,
                            LeafSlot {
                                leaf_idx,
                                kind: SlotKind::Contiguous,
                            },
                            leaf.plan.padded_range.clone(),
                            intent,
                            prefetch_budget,
                            projected_bytes,
                        )
                    {
                        *chunk = next;
                    }
                }
            }
        }
        missing
    }

    /// Adds declinable payload page prefetches for surviving rows in the
    /// suspended payload window's already-evaluated tail without delivering
    /// ahead of the required head.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal payload-tail lookahead writing directly into RequestLedger"
    )]
    pub(crate) fn prefetch_payload_tail(
        &mut self,
        stepper: &RowGroupStepper,
        ledger: &mut RequestLedger<ReqKey>,
        plan_idx: usize,
        row_group: usize,
        budget: RowBudget,
        prefetch_budget: u64,
        projected_bytes: &mut u64,
        in_memory: bool,
    ) {
        // Bound bitmap scanning and newly queued tail pages independently so
        // scattered single-row survivors sharing already-queued pages do not
        // exhaust the budget before reaching later pages in the window.
        const SCAN_ROWS: usize = 64 * 1024;
        const WORK: usize = 4096;
        if in_memory
            || prefetch_budget == 0
            || ledger.pending_len() > WORK
            || *projected_bytes >= prefetch_budget
        {
            return;
        }
        self.prefetch_payload_tail_runs(
            ledger,
            (plan_idx, row_group),
            prefetch_budget,
            projected_bytes,
            WORK,
            |visit| stepper.visit_filtered_payload_tail(budget, SCAN_ROWS, visit),
        );
    }

    fn prefetch_payload_tail_runs(
        &mut self,
        ledger: &mut RequestLedger<ReqKey>,
        (plan_idx, row_group): (usize, usize),
        prefetch_budget: u64,
        projected_bytes: &mut u64,
        work_limit: usize,
        visit_runs: impl FnOnce(&mut dyn FnMut(Range<usize>) -> bool),
    ) {
        struct TailLeafCursor {
            leaf_idx: usize,
            next_ord: usize,
            covered_end: usize,
        }

        let leaves = &mut self.leaves;
        let mut eligible = Vec::with_capacity(leaves.len());
        for (leaf_idx, leaf) in leaves.iter().enumerate() {
            if !leaf.plan.usage.is_output_only() {
                continue;
            }
            let LeafLayout::Sparse {
                dict,
                highest_delivered_ordinal,
                ..
            } = &leaf.layout
            else {
                continue;
            };
            // The head requests each payload leaf's dictionary prefix first; a
            // declined prefix is never retried by lookahead.
            if leaf.plan.dict_prefix_range.is_some()
                && !matches!(
                    dict,
                    SlotState::Delivered | SlotState::Ready(_) | SlotState::InFlight { .. }
                )
            {
                continue;
            }
            let oi = leaf
                .plan
                .validated_oi
                .as_ref()
                .expect("sparse leaf carries validated OffsetIndex");
            let next_ord = highest_delivered_ordinal.map_or(0, |n| n.saturating_add(1));
            let Some(first_page) = oi.pages.get(next_ord) else {
                continue;
            };
            eligible.push(TailLeafCursor {
                leaf_idx,
                next_ord,
                covered_end: first_page.first_row_index,
            });
        }
        if eligible.is_empty() {
            return;
        }

        let mut min_covered_end = eligible
            .iter()
            .map(|c| c.covered_end)
            .min()
            .unwrap_or(usize::MAX);
        let mut work = work_limit;
        let mut visit_fn = |rows: Range<usize>| -> bool {
            if rows.is_empty() || rows.end <= min_covered_end {
                return true;
            }
            let mut next_min = usize::MAX;
            for cursor in &mut eligible {
                if cursor.covered_end < rows.end {
                    let leaf = &mut leaves[cursor.leaf_idx];
                    let oi = leaf
                        .plan
                        .validated_oi
                        .as_ref()
                        .expect("sparse leaf carries validated OffsetIndex");
                    let LeafLayout::Sparse { pages, .. } = &mut leaf.layout else {
                        unreachable!("eligible cursor references sparse leaf");
                    };
                    let rel = oi.pages[cursor.next_ord..].partition_point(|p| {
                        p.first_row_index < rows.start
                            && p.first_row_index.saturating_add(p.row_count) <= rows.start
                    });
                    let mut ord = cursor.next_ord + rel;
                    while let Some(page) = oi.pages.get(ord) {
                        if page.first_row_index >= rows.end {
                            break;
                        }
                        if pages.get(ord).is_none() {
                            if work == 0 {
                                return false;
                            }
                            work -= 1;
                            if let Some(next) = issue_slot(
                                ledger,
                                plan_idx,
                                row_group,
                                leaf.plan.leaf,
                                LeafSlot {
                                    leaf_idx: cursor.leaf_idx,
                                    kind: SlotKind::Page(ord),
                                },
                                page_byte_range(page),
                                IoIntent::Prefetch,
                                prefetch_budget,
                                projected_bytes,
                            ) {
                                pages.insert(ord, next);
                                if *projected_bytes >= prefetch_budget {
                                    return false;
                                }
                            }
                        }
                        ord += 1;
                    }
                    cursor.next_ord = ord;
                    cursor.covered_end =
                        oi.pages.get(ord).map_or(usize::MAX, |p| p.first_row_index);
                }
                next_min = next_min.min(cursor.covered_end);
            }
            min_covered_end = next_min;
            min_covered_end != usize::MAX
        };
        visit_runs(&mut visit_fn);
    }

    /// Transitions `slot` from matching `InFlight { id, .. }` to `Ready(data)`
    /// and accounts its buffered byte count. Returns whether `slot` matched.
    pub(crate) fn complete(&mut self, slot: LeafSlot, id: RequestId, data: Bytes) -> bool {
        let Some(leaf) = self.leaves.get_mut(slot.leaf_idx) else {
            return false;
        };
        if !matches!(leaf.slot_state(slot.kind), SlotState::InFlight { id: active, .. } if *active == id)
        {
            return false;
        }
        self.buffered = self.buffered.saturating_add(data.len() as u64);
        leaf.set_slot_state(slot.kind, SlotState::Ready(data));
        true
    }

    /// Marks `slot` as [`SlotState::Declined`] if `id` is still its active
    /// prefetch request.
    pub(crate) fn mark_prefetch_declined(&mut self, slot: LeafSlot, id: RequestId) {
        if let Some(leaf) = self.leaves.get_mut(slot.leaf_idx)
            && matches!(
                leaf.slot_state(slot.kind),
                SlotState::InFlight {
                    id: active,
                    intent: IoIntent::Prefetch,
                } if *active == id
            )
        {
            leaf.set_slot_state(slot.kind, SlotState::Declined);
        }
    }

    /// Flushes ready bytes covering `row_range` for every leaf matching `usage`
    /// into `state`, returning `false` without delivering anything when any
    /// matching slot is not yet ready.
    pub(crate) fn flush_range_into(
        &mut self,
        row_range: Range<usize>,
        usage: ColumnUsage,
        state: &mut RowGroupState,
    ) -> bool {
        if !self
            .leaves
            .iter()
            .filter(|leaf| leaf.plan.usage.intersects(usage))
            .all(|leaf| leaf.is_range_ready(row_range.clone()))
        {
            return false;
        }
        let mut released: u64 = 0;
        for leaf in &mut self.leaves {
            if leaf.plan.usage.intersects(usage) {
                released = released.saturating_add(leaf.flush_range_into(row_range.clone(), state));
            }
        }
        self.buffered = self.buffered.saturating_sub(released);
        true
    }

    /// Flushes every required leaf slot covering the stepper's remaining row
    /// span (`0..rg_rows` before stepping starts, otherwise
    /// `stepper.orig_rg_cursor()..rg_rows`), minting a compile-time
    /// [`Resident`] marker only once all required bytes are delivered.
    pub(crate) fn flush_all_resident(
        &mut self,
        rg_rows: usize,
        stepper: &mut RowGroupStepper,
    ) -> Option<Resident> {
        let row_range = resident_row_range(stepper, rg_rows);
        self.flush_range_into(row_range, ColumnUsage::ALL, stepper.state_mut())
            .then(Resident::from_flushed_store)
    }

    /// Returns whether skipping `gap` omits at least one complete output-only
    /// data page.
    pub(crate) fn gap_skips_payload_page(&self, gap: Range<usize>) -> bool {
        self.leaves
            .iter()
            .filter(|l| l.plan.usage.is_output_only())
            .filter_map(|l| l.plan.validated_oi.as_ref())
            .any(|oi| oi.has_page_within(&gap))
    }

    /// Total omitted pages across all sparse leaves (recorded once on completion
    /// or transition to resident decoding).
    pub(crate) fn total_omitted_pages(&self) -> u64 {
        self.leaves
            .iter()
            .filter_map(|leaf| match &leaf.layout {
                LeafLayout::Sparse {
                    delivered_page_count,
                    ..
                } => leaf
                    .plan
                    .validated_oi
                    .as_ref()
                    .map(|oi| oi.pages.len().saturating_sub(*delivered_page_count) as u64),
                LeafLayout::Contiguous { .. } => None,
            })
            .sum()
    }
}

/// Computes the row-group-local span whose remaining required leaf bytes must
/// be delivered before `stepper` may transition to resident decoding.
#[inline]
pub(crate) fn resident_row_range(stepper: &RowGroupStepper, rg_rows: usize) -> Range<usize> {
    let start = if stepper.is_started() {
        stepper.orig_rg_cursor().min(rg_rows)
    } else {
        debug_assert_eq!(stepper.orig_rg_cursor(), 0);
        0
    };
    start..rg_rows
}

/// On-demand [`ResidencySource`] backed by a row group's [`LeafFetchStore`].
struct OnDemandSource<'a> {
    store: &'a mut LeafFetchStore,
}

impl ResidencySource for OnDemandSource<'_> {
    type Missing = LeafDemand;

    fn ensure(
        &mut self,
        state: &mut RowGroupState,
        usage: ColumnUsage,
        rows: Range<usize>,
    ) -> std::result::Result<(), LeafDemand> {
        if self.store.flush_range_into(rows.clone(), usage, state) {
            Ok(())
        } else {
            Err(LeafDemand { usage, rows })
        }
    }

    fn is_on_demand(&self) -> bool {
        true
    }

    fn gap_skips_payload_page(&self, gap: Range<usize>) -> bool {
        self.store.gap_skips_payload_page(gap)
    }
}

/// Advances an on-demand row group, pulling resident bytes from `store` and
/// yielding [`RowGroupStep::NeedLeaves`] whenever required filter or output
/// leaves are not yet available.
pub(super) fn step_on_demand(
    stepper: &mut RowGroupStepper,
    store: &mut LeafFetchStore,
    budget: &mut RowBudget,
    pool: Option<&mut BufPool>,
) -> Result<RowGroupStep> {
    let mut source = OnDemandSource { store };
    stepper.step_with_source(&mut source, budget, pool)
}

/// Mutually exclusive fetch and decode phase for an [`ActiveRowGroupDecode`].
#[derive(Debug)]
pub(crate) enum DecodePhase {
    /// Awaiting initial bulk fetch for an unfiltered (or statically matched)
    /// row group whose `offset` and `limit` were reserved upfront.
    LoadingStatic {
        offset_taken: usize,
        limit_taken: usize,
        /// Unstarted static selection kept so `tighten_limit` trims even
        /// discontinuous `row_range()` bounds before decoding begins.
        pending_selection: RowSelection,
    },
    /// Awaiting initial bulk fetch for a dynamically filtered row group.
    LoadingDynamic,
    /// Demand-driven per-window fetching (`FetchStrategy::FilterFirst`) for a
    /// dynamically filtered row group governed by `FileDecoder::budget`.
    OnDemand {
        /// Whether a row-group hand-off has requested flushing the remaining
        /// span (`resident_row_range`) before continuing.
        handoff_requested: bool,
        /// Whether `poll_batch` has begun driving this row group.
        had_batch_poll: bool,
    },
    /// Every remaining required byte range has been flushed into `stepper`.
    Resident {
        resident: Resident,
        /// Isolated budget owned by a static row group; `None` for dynamic row
        /// groups, which are governed by `FileDecoder::budget`.
        static_budget: Option<RowBudget>,
        /// Whether `poll_batch` has begun driving this row group.
        had_batch_poll: bool,
        /// Whether this row group transitioned into resident decoding from
        /// [`DecodePhase::OnDemand`].
        from_on_demand: bool,
    },
}

/// Active data-fetch and decode state unified across
/// [`FetchStrategy::RowGroup`] and [`FetchStrategy::FilterFirst`].
#[derive(Debug)]
pub(crate) struct ActiveRowGroupDecode {
    pub(crate) plan_idx: usize,
    pub(crate) row_group: usize,
    pub(crate) rg_rows: usize,
    /// Whether the matching entry at the front of `FileDecoder::plan` has
    /// already been popped.
    pub(crate) plan_popped: bool,
    pub(crate) phase: DecodePhase,
    pub(crate) stepper: RowGroupStepper,
    pub(crate) store: LeafFetchStore,
}

impl ActiveRowGroupDecode {
    pub(crate) fn from_resident(
        plan_idx: usize,
        row_group: usize,
        rg_rows: usize,
        stepper: RowGroupStepper,
        resident: Resident,
    ) -> Self {
        let static_budget = (!stepper.is_dynamic()).then(RowBudget::default);
        Self {
            plan_idx,
            row_group,
            rg_rows,
            plan_popped: true,
            phase: DecodePhase::Resident {
                resident,
                static_budget,
                had_batch_poll: false,
                from_on_demand: false,
            },
            stepper,
            store: LeafFetchStore::empty(),
        }
    }

    #[inline]
    pub(crate) fn is_resident(&self) -> bool {
        matches!(self.phase, DecodePhase::Resident { .. })
    }

    #[inline]
    pub(crate) fn has_live_stepper(&self) -> bool {
        matches!(
            self.phase,
            DecodePhase::Resident { .. } | DecodePhase::OnDemand { .. }
        )
    }

    /// Returns the active [`RowBudget`] governing this row group: its isolated
    /// static budget when resident and static (unbounded before stepping begins
    /// because static offset/limit are already applied to the selection), or
    /// `file_budget` when dynamic.
    #[inline]
    pub(crate) fn effective_budget(&self, file_budget: RowBudget) -> RowBudget {
        match &self.phase {
            DecodePhase::LoadingStatic { .. } => RowBudget::default(),
            DecodePhase::LoadingDynamic | DecodePhase::OnDemand { .. } => file_budget,
            DecodePhase::Resident { static_budget, .. } => static_budget.unwrap_or(file_budget),
        }
    }

    /// Requeues any suspended window and flushes all remaining required leaf
    /// bytes covering [`resident_row_range`], transitioning `self.phase` to
    /// [`DecodePhase::Resident`] and recording omitted sparse pages once.
    ///
    /// Returns the existing witness untouched when already resident.
    pub(crate) fn try_promote_resident(&mut self) -> Option<Resident> {
        if let DecodePhase::Resident { resident, .. } = &self.phase {
            return Some(*resident);
        }
        self.stepper.requeue_active_window();
        let resident = self
            .store
            .flush_all_resident(self.rg_rows, &mut self.stepper)?;
        self.stepper
            .record_sparse_skipped_pages(self.store.total_omitted_pages());
        let (static_budget, had_batch_poll, from_on_demand) = match &self.phase {
            DecodePhase::LoadingStatic { .. } => (Some(RowBudget::default()), false, false),
            DecodePhase::LoadingDynamic => (None, false, false),
            DecodePhase::OnDemand { had_batch_poll, .. } => (None, *had_batch_poll, true),
            DecodePhase::Resident { .. } => unreachable!(),
        };
        debug_assert_eq!(static_budget.is_none(), self.stepper.is_dynamic());
        self.phase = DecodePhase::Resident {
            resident,
            static_budget,
            had_batch_poll,
            from_on_demand,
        };
        Some(resident)
    }
}

/// Single active row-group lifecycle owned by [`FileDecoder`](super::FileDecoder).
#[derive(Debug)]
pub(crate) enum ActiveRowGroup {
    Idle,
    Bloom(BloomStage),
    PageIndex(PageIndexStage),
    RowGroup(Box<ActiveRowGroupDecode>),
    Failed(Option<ParquetError>),
}

impl ActiveRowGroup {
    pub(crate) fn plan_idx(&self) -> Option<usize> {
        match self {
            Self::Bloom(s) => Some(s.plan_idx),
            Self::PageIndex(s) => Some(s.plan_idx),
            Self::RowGroup(s) if !s.is_resident() => Some(s.plan_idx),
            Self::Idle | Self::RowGroup(_) | Self::Failed(_) => None,
        }
    }

    pub(crate) fn active_stepper(&self) -> Option<&RowGroupStepper> {
        match self {
            Self::RowGroup(s) if s.has_live_stepper() => Some(&s.stepper),
            Self::Idle
            | Self::Bloom(_)
            | Self::PageIndex(_)
            | Self::RowGroup(_)
            | Self::Failed(_) => None,
        }
    }

    /// Whether this stage still sits unemitted at the front of `FileDecoder::plan`
    /// with `plan_idx` and may be cancelled by a plan change.
    pub(crate) fn is_unemitted_plan_entry(&self, plan_idx: usize) -> bool {
        match self {
            Self::Bloom(s) => s.plan_idx == plan_idx,
            Self::PageIndex(s) => s.plan_idx == plan_idx,
            Self::RowGroup(s) => {
                s.plan_idx == plan_idx && !s.plan_popped && s.stepper.total_emitted_ever() == 0
            }
            Self::Idle | Self::Failed(_) => false,
        }
    }
}

/// Resolves whether to use [`FetchStrategy::FilterFirst`] or
/// [`FetchStrategy::RowGroup`] for a row group.
#[expect(
    clippy::too_many_arguments,
    reason = "single fetch-strategy decision point incorporating optional partial-page mask"
)]
pub(crate) fn resolve_fetch_strategy(
    policy: FetchPolicy,
    for_batch: bool,
    has_active_filters: bool,
    hints: IoHints,
    leaves: &[LeafFetchPlan],
    selection: &RowSelection,
    partial_selection: Option<&RowSelection>,
    feedback: &AdaptiveFeedback,
) -> FetchStrategy {
    if !for_batch || !has_active_filters {
        return FetchStrategy::RowGroup;
    }
    let has_output_only = leaves.iter().any(|l| l.usage.is_output_only());
    let has_indexed_filter = leaves
        .iter()
        .any(|l| l.usage.has_filter() && l.validated_oi.is_some());

    match policy {
        FetchPolicy::RowGroup => FetchStrategy::RowGroup,
        FetchPolicy::FilterFirst => {
            if has_output_only || has_indexed_filter {
                FetchStrategy::FilterFirst
            } else {
                FetchStrategy::RowGroup
            }
        }
        FetchPolicy::Adaptive => {
            if hints.in_memory() || !has_output_only {
                return FetchStrategy::RowGroup;
            }
            let (filter_bytes, payload_bytes) = estimate_selected_bytes(leaves, selection);
            let total_bytes = filter_bytes.saturating_add(payload_bytes);
            if total_bytes == 0 {
                return FetchStrategy::RowGroup;
            }
            let has_guaranteed_rows = partial_selection
                .is_some_and(|partial| partial.selected_rows() < selection.selected_rows());
            let target = partial_selection.unwrap_or(selection);
            let (indexed_page_bytes, whole_rg_bytes) =
                estimate_skippable_payload_bytes(leaves, target, has_guaranteed_rows);
            if indexed_page_bytes == 0 && whole_rg_bytes == 0 {
                return FetchStrategy::RowGroup;
            }
            let filter_share_small = filter_bytes.saturating_mul(4) <= total_bytes;
            let indexed_saved = match feedback.survival_ratio() {
                Some(ratio) if ratio >= 0.5 => {
                    if feedback.row_group_hit_rate().is_none() {
                        return FetchStrategy::RowGroup;
                    }
                    0
                }
                Some(ratio) => (indexed_page_bytes as f64 * (1.0 - ratio)) as u64,
                None => indexed_page_bytes,
            };
            let whole_rg_saved = match feedback.row_group_hit_rate() {
                Some(hit_rate) => (whole_rg_bytes as f64 * (1.0 - hit_rate)) as u64,
                None => whole_rg_bytes,
            };
            let est_saved = indexed_saved.saturating_add(whole_rg_saved);
            if filter_share_small && est_saved > hints.coalesce_gap() {
                FetchStrategy::FilterFirst
            } else {
                FetchStrategy::RowGroup
            }
        }
    }
}

/// Estimates compressed bytes of filter leaves vs output-only payload leaves
/// overlapping `selection`.
fn estimate_selected_bytes(leaves: &[LeafFetchPlan], selection: &RowSelection) -> (u64, u64) {
    let mut filter_bytes: u64 = 0;
    let mut payload_bytes: u64 = 0;
    for l in leaves {
        let bytes: u64 = if let Some(oi) = &l.validated_oi {
            let ords = pages_for_selection(oi, selection);
            let page_sum: u64 = ords
                .into_iter()
                .map(|o| oi.pages[o].compressed_page_size)
                .sum();
            let dict = l.dict_prefix_range.as_ref().map_or(0, |r| r.end - r.start);
            page_sum.saturating_add(dict)
        } else {
            l.chunk_range.end.saturating_sub(l.chunk_range.start)
        };
        if l.usage.has_filter() {
            filter_bytes = filter_bytes.saturating_add(bytes);
        } else if l.usage.has_output() {
            payload_bytes = payload_bytes.saturating_add(bytes);
        }
    }
    (filter_bytes, payload_bytes)
}

/// Splits potentially skippable compressed bytes of output-only payload leaves
/// into `(indexed_page_bytes, whole_rg_bytes)`:
/// - `indexed_page_bytes`: data pages overlapping `target` that can be omitted
///   individually via page-level filtering.
/// - `whole_rg_bytes`: dictionary prefixes of overlapping indexed leaves and
///   full ranges of unindexed leaves, which can only be skipped when an entire
///   row group yields zero surviving rows (`!has_guaranteed_rows`).
fn estimate_skippable_payload_bytes(
    leaves: &[LeafFetchPlan],
    target: &RowSelection,
    has_guaranteed_rows: bool,
) -> (u64, u64) {
    if target.selects_none() {
        return (0, 0);
    }
    let mut indexed_page_bytes: u64 = 0;
    let mut whole_rg_bytes: u64 = 0;
    for l in leaves {
        if !l.usage.is_output_only() {
            continue;
        }
        if let Some(oi) = &l.validated_oi {
            let partial_ords = pages_for_selection(oi, target);
            if !partial_ords.is_empty() {
                let page_sum: u64 = partial_ords
                    .into_iter()
                    .map(|o| oi.pages[o].compressed_page_size)
                    .fold(0, u64::saturating_add);
                indexed_page_bytes = indexed_page_bytes.saturating_add(page_sum);
                if !has_guaranteed_rows {
                    let dict = l
                        .dict_prefix_range
                        .as_ref()
                        .map_or(0, |r| r.end.saturating_sub(r.start));
                    whole_rg_bytes = whole_rg_bytes.saturating_add(dict);
                }
            }
        } else if !has_guaranteed_rows {
            whole_rg_bytes = whole_rg_bytes
                .saturating_add(l.chunk_range.end.saturating_sub(l.chunk_range.start));
        }
    }
    (indexed_page_bytes, whole_rg_bytes)
}

/// Validates chunk ranges and optional `OffsetIndex` for every unique leaf
/// needed by `active_cols` in `row_group`, reusing any entries in
/// `prevalidated_offset_indexes` (sorted strictly ascending by leaf index) that
/// were already checked during page-index pruning.
#[expect(
    clippy::too_many_arguments,
    reason = "internal helper reusing offset indexes validated during page-index pruning"
)]
pub(crate) fn prepare_leaf_plans(
    metadata: &PreparedMetadata,
    row_group: usize,
    columns: &[BoundColumn],
    output_columns: usize,
    dynamic: bool,
    pad_chunks: bool,
    page_index: Option<&dyn PageIndexProvider>,
    mut prevalidated_offset_indexes: Vec<(usize, ValidatedOffsetIndex)>,
) -> Result<Vec<LeafFetchPlan>> {
    debug_assert!(
        prevalidated_offset_indexes
            .windows(2)
            .all(|w| w[0].0 < w[1].0),
        "prevalidated_offset_indexes must be sorted and unique by leaf index"
    );
    let parquet = metadata.parquet_metadata();
    let Some(rg) = parquet.row_groups().get(row_group) else {
        return Err(ParquetError::general_fmt(format_args!(
            "The file has no row group {row_group}"
        )));
    };
    let file_size = metadata.file_size();
    let active_cols = if dynamic {
        columns
    } else {
        &columns[..output_columns]
    };

    // Combine per-leaf usage flags across all active columns referencing each leaf.
    let mut leaf_usages: HashMap<usize, ColumnUsage> = HashMap::new();
    for col in active_cols {
        for l in &col.leaves {
            leaf_usages
                .entry(l.leaf)
                .and_modify(|u| *u = u.union(col.usage))
                .or_insert(col.usage);
        }
    }

    let mut seen = HashSet::new();
    let mut total: u64 = 0;
    let mut prepared = Vec::with_capacity(leaf_usages.len());

    for column in active_cols.iter().flat_map(|c| &c.leaves) {
        if !seen.insert(column.leaf) {
            continue;
        }
        let Some(chunk) = rg.get_column(column.leaf) else {
            return Err(ParquetError::general_fmt(format_args!(
                "Row group {row_group} has {} column chunks, the schema {} leaves",
                rg.num_columns(),
                metadata.parquet_schema().num_columns()
            )));
        };
        let name = || column.descriptor.path().parts().join(".");
        let repeated = column.descriptor.max_rep_level() > 0;
        if chunk.num_values() != rg.num_rows() && !(repeated && chunk.num_values() > rg.num_rows())
        {
            return Err(ParquetError::general_fmt(format_args!(
                "The column chunk of {} in row group {row_group} has {} values, its row group \
                 {} rows",
                name(),
                chunk.num_values(),
                rg.num_rows()
            )));
        }
        let range = chunk_range(chunk, file_size).map_err(|e| {
            if let par1_format::errors::ParquetErrorKind::General(m) = e.kind() {
                ParquetError::general_fmt(format_args!(
                    "The column chunk of {} in row group {row_group}: {m}",
                    name()
                ))
            } else {
                e
            }
        })?;
        total = total
            .checked_add(range.end - range.start)
            .filter(|&total| total <= file_size)
            .ok_or_else(|| {
                ParquetError::general_fmt(format_args!(
                    "The projected column chunks of row group {row_group} claim more bytes \
                     than the {file_size}-byte file holds"
                ))
            })?;
        let uncompressed_size = u64::try_from(chunk.total_uncompressed_size()).unwrap_or(0);
        let meta = ChunkMeta::from_metadata(chunk, range.start)?.with_rows(rg.num_rows())?;
        let padded_range = if pad_chunks {
            pad_range(range.clone(), file_size)
        } else {
            range.clone()
        };

        let validated_oi = match prevalidated_offset_indexes
            .binary_search_by_key(&column.leaf, |(leaf, _)| *leaf)
        {
            Ok(idx) => Some(std::mem::replace(
                &mut prevalidated_offset_indexes[idx].1,
                ValidatedOffsetIndex {
                    pages: Vec::new(),
                    rg_num_rows: 0,
                },
            )),
            Err(_) => page_index
                .and_then(|pi| pi.offset_index(row_group, column.leaf))
                .and_then(|oi| validate_offset_index(&oi, padded_range.clone(), rg.num_rows())),
        };
        let dict_prefix_range = validated_oi
            .as_ref()
            .and_then(|oi| dict_prefix_range(range.start, oi));

        let usage = leaf_usages
            .get(&column.leaf)
            .copied()
            .unwrap_or(ColumnUsage::OUTPUT);
        prepared.push(LeafFetchPlan {
            leaf: column.leaf,
            usage,
            meta,
            uncompressed_size,
            chunk_range: range,
            padded_range,
            validated_oi,
            dict_prefix_range,
        });
    }

    Ok(prepared)
}

/// Estimates uncompressed bytes per row across unique Parquet leaves of
/// `columns` selected by `include`, returning `0` when `rg` is empty or has no
/// selected column chunks.
fn estimate_footer_row_bytes(
    rg: &RowGroupMetaData,
    columns: &[BoundColumn],
    include: impl Fn(usize, &BoundColumn) -> bool,
) -> u64 {
    let rg_rows = u64::try_from(rg.num_rows()).unwrap_or(0);
    if rg_rows == 0 {
        return 0;
    }
    let mut est_row_bytes: u64 = 0;
    let mut seen = HashSet::new();
    for (idx, col) in columns.iter().enumerate() {
        if !include(idx, col) {
            continue;
        }
        for l in &col.leaves {
            if !seen.insert(l.leaf) {
                continue;
            }
            if let Some(chunk) = rg.get_column(l.leaf) {
                let bytes = chunk
                    .unencoded_byte_array_data_bytes()
                    .and_then(|b| u64::try_from(b).ok())
                    .filter(|&b| b > 0)
                    .unwrap_or_else(|| u64::try_from(chunk.total_uncompressed_size()).unwrap_or(0));
                let per_row = bytes.div_ceil(rg_rows).max(1);
                est_row_bytes = est_row_bytes.saturating_add(per_row);
            }
        }
    }
    est_row_bytes
}

/// Computes `RowWindow` row span from `window_bytes` and `batch_size`, using
/// footer byte estimates across relevant columns (clamped to `[1, batch_size]`).
pub(crate) fn compute_window_rows(
    rg: &RowGroupMetaData,
    columns: &[BoundColumn],
    output_columns: usize,
    filter_only_estimate: bool,
    window_bytes: usize,
    batch_size: usize,
) -> usize {
    if rg.num_rows() <= 0 {
        return batch_size.max(1);
    }
    let est_row_bytes = estimate_footer_row_bytes(rg, columns, |idx, col| {
        if filter_only_estimate {
            !col.usage.is_output_only()
        } else {
            idx < output_columns || !col.usage.is_output_only()
        }
    });
    let upper = if output_columns == 0 {
        PROJECTION_NONE_FILTER_WINDOW
    } else {
        batch_size.max(1)
    };
    if est_row_bytes == 0 {
        return upper;
    }
    let by_bytes = usize::try_from((window_bytes as u64) / est_row_bytes).unwrap_or(usize::MAX);
    by_bytes.clamp(1, upper)
}

/// Computes effective output batch row cap from `batch_size` and `batch_bytes`
/// using footer byte estimates across output leaves.
pub(crate) fn compute_footer_batch_rows(
    rg: &RowGroupMetaData,
    columns: &[BoundColumn],
    output_columns: usize,
    batch_size: usize,
    batch_bytes: usize,
) -> usize {
    if output_columns == 0 {
        return usize::MAX;
    }
    let est_row_bytes = estimate_footer_row_bytes(rg, columns, |idx, _| idx < output_columns);
    if est_row_bytes == 0 {
        return batch_size.max(1);
    }
    let by_bytes = usize::try_from((batch_bytes as u64) / est_row_bytes).unwrap_or(usize::MAX);
    batch_size.min(by_bytes.max(1)).max(1)
}

/// Collects Parquet leaf indices targeted by active single-column filters (for
/// lazy `ColumnIndex` loading).
pub(crate) fn active_column_index_leaves(filters: &FilterRuntime) -> Vec<usize> {
    let chain = &filters.chain;
    let mut leaves = Vec::new();
    for prog in chain.plan.filters() {
        if chain.skip_filter.get(prog.id()).copied().unwrap_or(false) {
            continue;
        }
        match prog {
            FilterProg::Pred { pred, .. } => leaves.push(pred.target.leaf),
            FilterProg::Dynamic { target, .. } => leaves.push(target.leaf),
            FilterProg::Column { .. } | FilterProg::Batch { .. } => {}
        }
    }
    par1_ir::sort::sort_usize(&mut leaves);
    leaves.dedup();
    leaves
}

/// Collects unique Parquet leaf indices needed by `columns` (`0..output_columns`
/// for static RGs, all `columns` for dynamic RGs).
pub(crate) fn active_rg_leaves(
    columns: &[BoundColumn],
    output_columns: usize,
    dynamic: bool,
) -> Vec<usize> {
    let slice = if dynamic {
        columns
    } else {
        &columns[..output_columns]
    };
    let mut leaves: Vec<usize> = slice
        .iter()
        .flat_map(|c| c.leaves.iter().map(|l| l.leaf))
        .collect();
    par1_ir::sort::sort_usize(&mut leaves);
    leaves.dedup();
    leaves
}

#[cfg(test)]
mod tests {
    use par1_format::types::CompressionCodec;

    use super::*;
    use crate::metadata::validate::ValidatedPage;

    #[test]
    fn empty_selection_skips_all_sparse_pages_and_dictionary_prefix() {
        let leaf = LeafFetchPlan {
            leaf: 0,
            usage: ColumnUsage::OUTPUT,
            meta: ChunkMeta {
                codec: CompressionCodec::UNCOMPRESSED,
                num_values: 20,
                num_rows: 20,
                file_offset: 100,
            },
            uncompressed_size: 70,
            chunk_range: 100..170,
            padded_range: 100..170,
            validated_oi: Some(ValidatedOffsetIndex {
                pages: vec![
                    ValidatedPage {
                        offset: 110,
                        compressed_page_size: 30,
                        first_row_index: 0,
                        row_count: 10,
                    },
                    ValidatedPage {
                        offset: 140,
                        compressed_page_size: 30,
                        first_row_index: 10,
                        row_count: 10,
                    },
                ],
                rg_num_rows: 20,
            }),
            dict_prefix_range: Some(100..110),
        };

        let mut store = LeafFetchStore::for_strategy(
            FetchStrategy::RowGroup,
            vec![leaf],
            &RowSelection::from_ranges(20, []),
        );
        let mut ledger = RequestLedger::new();
        let mut projected = 0;
        let missing = store.request_range(
            &mut ledger,
            0,
            0,
            ColumnUsage::ALL,
            0..20,
            IoIntent::Required,
            u64::MAX,
            &mut projected,
        );
        assert!(!missing);
        assert_eq!(ledger.pending_len(), 0);
        assert_eq!(store.total_omitted_pages(), 2);
    }

    #[test]
    fn prefetch_payload_tail_skips_covered_runs_and_keeps_spanning_pages() {
        let leaf = LeafFetchPlan {
            leaf: 0,
            usage: ColumnUsage::OUTPUT,
            meta: ChunkMeta {
                codec: CompressionCodec::UNCOMPRESSED,
                num_values: 300,
                num_rows: 300,
                file_offset: 100,
            },
            uncompressed_size: 80,
            chunk_range: 100..180,
            padded_range: 100..180,
            validated_oi: Some(ValidatedOffsetIndex {
                pages: vec![
                    ValidatedPage {
                        offset: 100,
                        compressed_page_size: 20,
                        first_row_index: 0,
                        row_count: 100,
                    },
                    ValidatedPage {
                        offset: 120,
                        compressed_page_size: 20,
                        first_row_index: 100,
                        row_count: 0,
                    },
                    ValidatedPage {
                        offset: 140,
                        compressed_page_size: 20,
                        first_row_index: 100,
                        row_count: 100,
                    },
                    ValidatedPage {
                        offset: 160,
                        compressed_page_size: 20,
                        first_row_index: 200,
                        row_count: 100,
                    },
                ],
                rg_num_rows: 300,
            }),
            dict_prefix_range: None,
        };

        let mut store = LeafFetchStore::for_strategy(
            FetchStrategy::FilterFirst,
            vec![leaf],
            &RowSelection::all(300),
        );
        let mut ledger = RequestLedger::new();
        let mut projected = 0;
        assert!(store.request_range(
            &mut ledger,
            0,
            0,
            ColumnUsage::OUTPUT,
            0..1,
            IoIntent::Required,
            u64::MAX,
            &mut projected,
        ));
        assert_eq!(ledger.pending_len(), 1);

        store.prefetch_payload_tail_runs(
            &mut ledger,
            (0, 0),
            u64::MAX,
            &mut projected,
            3,
            |visit| {
                for row in 1..100 {
                    if !visit(row..row + 1) {
                        return;
                    }
                }
                if !visit(100..101) {
                    return;
                }
                let _ = visit(250..251);
            },
        );
        assert_eq!(ledger.pending_len(), 4);
        assert_eq!(projected, 80);
    }

    #[test]
    fn adaptive_fetch_bounds_estimated_savings_to_partial_pages() {
        let make_leaf = |leaf: usize, usage: ColumnUsage, page_size: u64, dict_size: u64| {
            let data_start = 100 + dict_size;
            LeafFetchPlan {
                leaf,
                usage,
                meta: ChunkMeta {
                    codec: CompressionCodec::UNCOMPRESSED,
                    num_values: 1000,
                    num_rows: 1000,
                    file_offset: 100,
                },
                uncompressed_size: dict_size + page_size * 2,
                chunk_range: 100..data_start + page_size * 2,
                padded_range: 100..data_start + page_size * 2,
                validated_oi: Some(ValidatedOffsetIndex {
                    pages: vec![
                        ValidatedPage {
                            offset: data_start,
                            compressed_page_size: page_size,
                            first_row_index: 0,
                            row_count: 500,
                        },
                        ValidatedPage {
                            offset: data_start + page_size,
                            compressed_page_size: page_size,
                            first_row_index: 500,
                            row_count: 500,
                        },
                    ],
                    rg_num_rows: 1000,
                }),
                dict_prefix_range: (dict_size > 0).then_some(100..data_start),
            }
        };
        // Payload is > 2 MiB (above REMOTE 1 MiB coalesce_gap), with a 1.5 MiB
        // dictionary prefix and two 600 KiB pages.
        let leaves = vec![
            make_leaf(0, ColumnUsage::FILTER, 4 * 1024, 0),
            make_leaf(1, ColumnUsage::OUTPUT, 600 * 1024, 1500 * 1024),
        ];
        let full = RowSelection::all(1000);
        let boundary_only = RowSelection::from_ranges(1000, std::iter::once(500..1000));
        let feedback = AdaptiveFeedback::default();

        // Without partial bounds, full payload (2.7 MiB) triggers FilterFirst.
        assert_eq!(
            resolve_fetch_strategy(
                FetchPolicy::Adaptive,
                true,
                true,
                IoHints::REMOTE,
                &leaves,
                &full,
                None,
                &feedback,
            ),
            FetchStrategy::FilterFirst
        );
        // When page 0 is statically proven AllMatched, neither page 0 nor the
        // dictionary prefix can be skipped, leaving only 600 KiB <= 1 MiB.
        assert_eq!(
            resolve_fetch_strategy(
                FetchPolicy::Adaptive,
                true,
                true,
                IoHints::REMOTE,
                &leaves,
                &full,
                Some(&boundary_only),
                &feedback,
            ),
            FetchStrategy::RowGroup
        );
        // If every surviving row is partial, both pages and dict prefix count.
        assert_eq!(
            resolve_fetch_strategy(
                FetchPolicy::Adaptive,
                true,
                true,
                IoHints::REMOTE,
                &leaves,
                &full,
                Some(&full),
                &feedback,
            ),
            FetchStrategy::FilterFirst
        );
        // When prior row groups consistently hit, the 1.5 MiB dictionary prefix
        // is not skippable; only 60% of 1.2 MiB data pages (720 KiB <= 1 MiB)
        // can be saved, so Adaptive switches to RowGroup.
        let mut hitting = AdaptiveFeedback::default();
        hitting.record_survival_ratio(0.4);
        hitting.record_row_group_hit(true);
        assert_eq!(
            resolve_fetch_strategy(
                FetchPolicy::Adaptive,
                true,
                true,
                IoHints::REMOTE,
                &leaves,
                &full,
                None,
                &hitting,
            ),
            FetchStrategy::RowGroup
        );
        // When prior row groups matched zero rows, the dictionary prefix stays
        // skippable so Adaptive remains on FilterFirst.
        let mut empty = AdaptiveFeedback::default();
        empty.record_survival_ratio(0.0);
        empty.record_row_group_hit(false);
        assert_eq!(
            resolve_fetch_strategy(
                FetchPolicy::Adaptive,
                true,
                true,
                IoHints::REMOTE,
                &leaves,
                &full,
                None,
                &empty,
            ),
            FetchStrategy::FilterFirst
        );
        // Unindexed payload with guaranteed surviving rows stays RowGroup.
        let mut unindexed = leaves;
        unindexed[1].validated_oi = None;
        assert_eq!(
            resolve_fetch_strategy(
                FetchPolicy::Adaptive,
                true,
                true,
                IoHints::REMOTE,
                &unindexed,
                &full,
                Some(&boundary_only),
                &feedback,
            ),
            FetchStrategy::RowGroup
        );
        // Mixed indexed (100 KiB pages) + unindexed (2 MiB chunk) scales the
        // unindexed chunk by row-group hit rate rather than page survival.
        let mut unindexed_leaf = make_leaf(2, ColumnUsage::OUTPUT, 1024 * 1024, 0);
        unindexed_leaf.validated_oi = None;
        let mixed = vec![
            make_leaf(0, ColumnUsage::FILTER, 4 * 1024, 0),
            make_leaf(1, ColumnUsage::OUTPUT, 50 * 1024, 0),
            unindexed_leaf,
        ];
        assert_eq!(
            resolve_fetch_strategy(
                FetchPolicy::Adaptive,
                true,
                true,
                IoHints::REMOTE,
                &mixed,
                &full,
                None,
                &hitting,
            ),
            FetchStrategy::RowGroup
        );
        assert_eq!(
            resolve_fetch_strategy(
                FetchPolicy::Adaptive,
                true,
                true,
                IoHints::REMOTE,
                &mixed,
                &full,
                None,
                &empty,
            ),
            FetchStrategy::FilterFirst
        );
    }
}
