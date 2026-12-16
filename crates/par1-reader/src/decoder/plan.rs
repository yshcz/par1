//! Row-group fetch-stage planning and state machine (`Bloom` -> `PageIndex` ->
//! `FetchAll` / `FilterFirst`) used by [`FileDecoder`](super::FileDecoder).

use std::collections::{HashMap, HashSet};
use std::ops::Range;

use bytes::Bytes;
use par1_format::errors::{ParquetError, Result};
use par1_format::metadata::RowGroupMetaData;

use super::adaptive::AdaptiveFeedback;
use super::ranges::{
    chunk_range, dict_prefix_range, pad_range, page_byte_range, pages_for_row_range,
    pages_for_selection,
};
use super::row_group::{
    BoundColumn, ChunkBytes, ColumnUsage, FilterRuntime, LeafChunk, PROJECTION_NONE_FILTER_WINDOW,
    RowGroupDecoder, RowWindow,
};
use crate::filter::compile::FilterProg;
use crate::io::{IoHints, IoIntent, RangeKind, RequestId};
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

    pub(crate) fn into_inner(self) -> Vec<(usize, SlotState)> {
        self.0
    }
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
    /// Bytes received and buffered, awaiting delivery into [`RowGroupDecoder`].
    Ready(Bytes),
    /// Bytes already delivered into [`RowGroupDecoder`].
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

/// 1-RTT bulk fetch stage (`FetchPolicy::RowGroup`, unfiltered, fully matched,
/// `in_memory`, or `poll_row_group()`). Every request is `IoIntent::Required`.
#[derive(Debug)]
pub(crate) struct FetchAllStage {
    pub(crate) plan_idx: usize,
    pub(crate) selection: RowSelection,
    pub(crate) filters: Option<FilterRuntime>,
    pub(crate) offset_taken: usize,
    pub(crate) limit_taken: usize,
    pub(crate) leaf_skipped_pages: HashMap<usize, u64>,
    pub(crate) store: LeafFetchStore,
    pub(crate) missing: usize,
    pub(crate) effective_batch_rows: usize,
    pub(crate) window_rows: usize,
}

impl FetchAllStage {
    #[inline]
    pub(crate) fn is_dynamic(&self) -> bool {
        self.filters.is_some()
    }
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
        /// Highest page ordinal already delivered into `RowGroupDecoder`.
        highest_delivered_ordinal: Option<usize>,
        /// Total distinct page ordinals delivered into `RowGroupDecoder`.
        delivered_page_count: usize,
    },
}

/// Per-leaf fetch and delivery tracker inside [`LeafFetchStore`].
#[derive(Debug)]
pub(crate) struct FetchingLeaf {
    pub(crate) plan: LeafFetchPlan,
    pub(crate) layout: LeafLayout,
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

    fn sparse(plan: LeafFetchPlan) -> Self {
        debug_assert!(plan.validated_oi.is_some());
        Self {
            plan,
            layout: LeafLayout::Sparse {
                dict: SlotState::Missing,
                pages: PageIo::default(),
                highest_delivered_ordinal: None,
                delivered_page_count: 0,
            },
        }
    }

    fn for_filter_first(plan: LeafFetchPlan) -> Self {
        if plan.validated_oi.is_some() {
            Self::sparse(plan)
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

    /// Whether every byte needed for `row_range` is already delivered or ready.
    fn is_range_ready(&self, row_range: Range<usize>) -> bool {
        match &self.layout {
            LeafLayout::Contiguous { chunk } => {
                matches!(chunk, SlotState::Ready(_) | SlotState::Delivered)
            }
            LeafLayout::Sparse {
                dict,
                pages,
                highest_delivered_ordinal,
                ..
            } => {
                let oi = self
                    .plan
                    .validated_oi
                    .as_ref()
                    .expect("sparse leaf carries validated OffsetIndex");
                if self.plan.dict_prefix_range.is_some()
                    && !matches!(dict, SlotState::Ready(_) | SlotState::Delivered)
                {
                    return false;
                }
                for ord in pages_for_row_range(oi, row_range) {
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

    /// Delivers ready bytes covering `row_range` into `rg`, preserving strict
    /// ascending page ordinal order and never re-delivering boundary pages.
    /// Returns bytes drained from buffered ready storage.
    fn flush_range_into(&mut self, row_range: Range<usize>, rg: &mut RowGroupDecoder) -> u64 {
        let mut released: u64 = 0;
        let dict_start = self.dict_prefix_start();
        match &mut self.layout {
            LeafLayout::Sparse {
                dict,
                pages,
                highest_delivered_ordinal,
                delivered_page_count,
            } => {
                let oi = self
                    .plan
                    .validated_oi
                    .as_ref()
                    .expect("sparse leaf carries validated OffsetIndex");
                let dict_prefix = take_ready_as_delivered(dict).map(|bytes| {
                    released = released.saturating_add(bytes.len() as u64);
                    (bytes, dict_start)
                });
                let needed = pages_for_row_range(oi, row_range);
                let start = highest_delivered_ordinal.map_or(needed.start, |last| {
                    needed.start.max(last.saturating_add(1))
                });
                let mut to_deliver = Vec::new();
                for (ord, p) in oi.pages.iter().enumerate().take(needed.end).skip(start) {
                    if let Some(SlotState::Ready(bytes)) = pages.remove(ord) {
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
                    rg.deliver_leaf_sparse(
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
                    rg.deliver_leaf_contiguous(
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
/// [`FetchAllStage`] and [`FilterFirstStage`].
#[derive(Debug)]
pub(crate) struct LeafFetchStore {
    leaves: Vec<FetchingLeaf>,
    buffered: u64,
}

impl LeafFetchStore {
    pub(crate) fn for_filter_first(plans: Vec<LeafFetchPlan>) -> Self {
        Self {
            leaves: plans
                .into_iter()
                .map(FetchingLeaf::for_filter_first)
                .collect(),
            buffered: 0,
        }
    }

    pub(crate) fn for_fetch_all(
        plans: Vec<LeafFetchPlan>,
        selection: &RowSelection,
    ) -> (Self, Vec<PlannedExtent>, HashMap<usize, u64>) {
        let (extents, skipped) = plan_fetch_all_extents(&plans, selection);
        let leaves = plans
            .into_iter()
            .map(|plan| {
                if skipped.contains_key(&plan.leaf) {
                    FetchingLeaf::sparse(plan)
                } else {
                    FetchingLeaf::contiguous(plan)
                }
            })
            .collect();
        (
            Self {
                leaves,
                buffered: 0,
            },
            extents,
            skipped,
        )
    }

    #[inline]
    pub(crate) fn leaves(&self) -> &[FetchingLeaf] {
        &self.leaves
    }

    #[inline]
    pub(crate) fn leaves_mut(&mut self) -> &mut [FetchingLeaf] {
        &mut self.leaves
    }

    #[inline]
    pub(crate) fn buffered_bytes(&self) -> u64 {
        self.buffered
    }

    pub(crate) fn set_in_flight(&mut self, slot: LeafSlot, id: RequestId, intent: IoIntent) {
        self.leaves[slot.leaf_idx].set_slot_state(slot.kind, SlotState::InFlight { id, intent });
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

    /// Flushes ready bytes covering `row_range` for every leaf matching
    /// `select` into `rg`, returning `false` without delivering anything when
    /// any selected slot is not yet ready.
    pub(crate) fn flush_range_into(
        &mut self,
        row_range: Range<usize>,
        select: impl Fn(&FetchingLeaf) -> bool,
        rg: &mut RowGroupDecoder,
    ) -> bool {
        if !self
            .leaves
            .iter()
            .filter(|leaf| select(leaf))
            .all(|leaf| leaf.is_range_ready(row_range.clone()))
        {
            return false;
        }
        let mut released: u64 = 0;
        for leaf in &mut self.leaves {
            if select(leaf) {
                released = released.saturating_add(leaf.flush_range_into(row_range.clone(), rg));
            }
        }
        self.buffered = self.buffered.saturating_sub(released);
        true
    }

    /// Total omitted pages across all sparse leaves (recorded once on completion).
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

    /// Assembles completed slots of a [`FetchAllStage`] into per-leaf
    /// [`LeafChunk`]s (sparse page queues are already sorted ascending by
    /// ordinal inside [`PageIo`]).
    pub(crate) fn into_chunks(
        self,
        leaf_skipped_pages: &HashMap<usize, u64>,
    ) -> HashMap<usize, LeafChunk> {
        let mut chunks = HashMap::with_capacity(self.leaves.len());
        for leaf in self.leaves {
            let dict_start = leaf.dict_prefix_start();
            let leaf_id = leaf.plan.leaf;
            let bytes = match leaf.layout {
                LeafLayout::Contiguous { chunk } => {
                    let bytes = match chunk {
                        SlotState::Ready(b) => b,
                        _ => Bytes::new(),
                    };
                    ChunkBytes::Contiguous(bytes)
                }
                LeafLayout::Sparse { dict, pages, .. } => {
                    let oi = leaf
                        .plan
                        .validated_oi
                        .as_ref()
                        .expect("sparse leaf carries validated OffsetIndex");
                    let dict_prefix = match dict {
                        SlotState::Ready(b) => Some((b, dict_start)),
                        _ => None,
                    };
                    let sparse_pages = pages
                        .into_inner()
                        .into_iter()
                        .filter_map(|(ordinal, state)| {
                            let SlotState::Ready(bytes) = state else {
                                return None;
                            };
                            let p = &oi.pages[ordinal];
                            Some(SparsePage {
                                page_ordinal: u32::try_from(ordinal).unwrap_or(u32::MAX),
                                file_offset: p.offset,
                                first_row_index: p.first_row_index as u64,
                                row_count: p.row_count as u64,
                                bytes,
                            })
                        })
                        .collect();
                    let skipped_pages = leaf_skipped_pages.get(&leaf_id).copied().unwrap_or(0);
                    ChunkBytes::Sparse {
                        dict_prefix,
                        pages: sparse_pages,
                        skipped_pages,
                    }
                }
            };
            chunks.insert(
                leaf_id,
                LeafChunk {
                    bytes,
                    meta: leaf.plan.meta,
                    uncompressed_size: leaf.plan.uncompressed_size,
                },
            );
        }
        chunks
    }
}

/// Active phase of [`FilterFirstStage`].
#[derive(Debug)]
pub(crate) enum FilterFirstPhase {
    /// Ready to pull the next window from `rg` or finish the RG.
    Idle,
    /// Waiting for required filter-leaf bytes covering `win`.
    WaitingFilter { win: RowWindow },
    /// Waiting for required payload-leaf bytes covering `win` (`row_range`).
    WaitingPayload {
        win: RowWindow,
        row_range: Range<usize>,
    },
    /// Caller switched mid-RG to `poll_row_group()`: waiting for all remaining
    /// bytes of `[rg.orig_rg_cursor(), rg_rows)` before handing `rg` off.
    WaitingHandoff { row_range: Range<usize> },
}

/// Incremental `FilterFirst` late-materialization state for one row group
/// running inside `FileDecoder::poll_batch()`.
#[derive(Debug)]
pub(crate) struct FilterFirstStage {
    pub(crate) plan_idx: usize,
    pub(crate) row_group: usize,
    pub(crate) rg_rows: usize,
    pub(crate) rg: RowGroupDecoder,
    pub(crate) store: LeafFetchStore,
    pub(crate) phase: FilterFirstPhase,
}

/// Single active row-group lifecycle owned by [`FileDecoder`](super::FileDecoder).
#[derive(Debug)]
pub(crate) enum ActiveRowGroup {
    Idle,
    Bloom(BloomStage),
    PageIndex(PageIndexStage),
    FetchAll(FetchAllStage),
    FilterFirst(Box<FilterFirstStage>),
    Streaming(Box<RowGroupDecoder>),
    Failed(Option<ParquetError>),
}

impl ActiveRowGroup {
    pub(crate) fn plan_idx(&self) -> Option<usize> {
        match self {
            Self::Bloom(s) => Some(s.plan_idx),
            Self::PageIndex(s) => Some(s.plan_idx),
            Self::FetchAll(s) => Some(s.plan_idx),
            Self::FilterFirst(s) => Some(s.plan_idx),
            Self::Idle | Self::Streaming(_) | Self::Failed(_) => None,
        }
    }

    pub(crate) fn active_rg(&self) -> Option<&RowGroupDecoder> {
        match self {
            Self::FilterFirst(s) => Some(&s.rg),
            Self::Streaming(rg) => Some(rg),
            Self::Idle
            | Self::Bloom(_)
            | Self::PageIndex(_)
            | Self::FetchAll(_)
            | Self::Failed(_) => None,
        }
    }

    /// Whether this stage still sits unemitted at the front of `FileDecoder::plan`
    /// with `plan_idx` and may be cancelled by a plan change.
    pub(crate) fn is_unemitted_plan_entry(&self, plan_idx: usize) -> bool {
        match self {
            Self::Bloom(s) => s.plan_idx == plan_idx,
            Self::PageIndex(s) => s.plan_idx == plan_idx,
            Self::FetchAll(s) => s.plan_idx == plan_idx,
            Self::FilterFirst(s) => s.plan_idx == plan_idx && s.rg.total_emitted_ever() == 0,
            Self::Idle | Self::Streaming(_) | Self::Failed(_) => false,
        }
    }
}

/// Resolves whether to use [`FetchPolicy::FilterFirst`] or [`FetchPolicy::RowGroup`]
/// for a filtered row group in `poll_batch()`.
pub(crate) fn resolve_fetch_policy(
    policy: FetchPolicy,
    for_batch: bool,
    has_active_filters: bool,
    hints: IoHints,
    leaves: &[LeafFetchPlan],
    selection: &RowSelection,
    feedback: &AdaptiveFeedback,
) -> FetchPolicy {
    if !for_batch || !has_active_filters {
        return FetchPolicy::RowGroup;
    }
    let has_output_only = leaves.iter().any(|l| l.usage.is_output_only());
    let has_indexed_filter = leaves
        .iter()
        .any(|l| l.usage.has_filter() && l.validated_oi.is_some());

    match policy {
        FetchPolicy::RowGroup => FetchPolicy::RowGroup,
        FetchPolicy::FilterFirst => {
            if has_output_only || has_indexed_filter {
                FetchPolicy::FilterFirst
            } else {
                FetchPolicy::RowGroup
            }
        }
        FetchPolicy::Adaptive => {
            if hints.in_memory() || !has_output_only {
                return FetchPolicy::RowGroup;
            }
            let (filter_bytes, payload_bytes) = estimate_selected_bytes(leaves, selection);
            let total_bytes = filter_bytes.saturating_add(payload_bytes);
            if total_bytes == 0 {
                return FetchPolicy::RowGroup;
            }
            let filter_share_small = filter_bytes.saturating_mul(4) <= total_bytes;
            let has_indexed_payload = leaves
                .iter()
                .any(|l| l.usage.is_output_only() && l.validated_oi.is_some());
            let est_saved = if has_indexed_payload {
                match feedback.survival_ratio() {
                    Some(ratio) if ratio >= 0.5 => return FetchPolicy::RowGroup,
                    Some(ratio) => (payload_bytes as f64 * (1.0 - ratio)) as u64,
                    None => payload_bytes,
                }
            } else {
                // Without an index, even one surviving row needs the entire
                // payload chunk. Only row groups with no survivors save I/O.
                match feedback.row_group_hit_rate() {
                    Some(hit_rate) => (payload_bytes as f64 * (1.0 - hit_rate)) as u64,
                    None => payload_bytes,
                }
            };
            if filter_share_small && est_saved > hints.coalesce_gap() {
                FetchPolicy::FilterFirst
            } else {
                FetchPolicy::RowGroup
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

/// One planned byte extent emitted by [`plan_fetch_all_extents`].
pub(crate) struct PlannedExtent {
    pub(crate) slot: LeafSlot,
    pub(crate) leaf: usize,
    pub(crate) range: Range<u64>,
}

/// Builds the byte-extent requests needed for `FetchAllStage`, using sparse
/// `dict_prefix` + selected pages when a leaf has a valid `OffsetIndex` and a
/// strict subset of its pages overlaps `selection`, or a single full chunk
/// request otherwise.
pub(crate) fn plan_fetch_all_extents(
    leaves: &[LeafFetchPlan],
    selection: &RowSelection,
) -> (Vec<PlannedExtent>, HashMap<usize, u64>) {
    let mut planned = Vec::new();
    let mut skipped_by_leaf = HashMap::new();

    for (leaf_idx, leaf) in leaves.iter().enumerate() {
        if let Some(oi) = &leaf.validated_oi {
            let ords = pages_for_selection(oi, selection);
            if ords.len() < oi.pages.len() {
                let skipped = (oi.pages.len() - ords.len()) as u64;
                skipped_by_leaf.insert(leaf.leaf, skipped);
                if !ords.is_empty() {
                    if let Some(dict_range) = &leaf.dict_prefix_range {
                        planned.push(PlannedExtent {
                            slot: LeafSlot {
                                leaf_idx,
                                kind: SlotKind::DictPrefix,
                            },
                            leaf: leaf.leaf,
                            range: dict_range.clone(),
                        });
                    }
                    for ord in ords {
                        planned.push(PlannedExtent {
                            slot: LeafSlot {
                                leaf_idx,
                                kind: SlotKind::Page(ord),
                            },
                            leaf: leaf.leaf,
                            range: page_byte_range(&oi.pages[ord]),
                        });
                    }
                }
                continue;
            }
        }
        planned.push(PlannedExtent {
            slot: LeafSlot {
                leaf_idx,
                kind: SlotKind::Contiguous,
            },
            leaf: leaf.leaf,
            range: leaf.padded_range.clone(),
        });
    }

    (planned, skipped_by_leaf)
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

        let (extents, skipped) =
            plan_fetch_all_extents(&[leaf], &RowSelection::from_ranges(20, []));
        assert!(extents.is_empty());
        assert_eq!(skipped, HashMap::from([(0, 2)]));
    }
}
