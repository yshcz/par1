//! Per-row-group leaf slot table ([`RowGroupInput`]), byte-range request
//! states ([`SlotState`], [`LeafFetchLayout`]), and on-demand [`ResidencySource`]
//! adapter ([`step_on_demand`]).

use std::ops::Range;

use bytes::Bytes;
use par1_format::errors::Result;
use par1_ir::buffer::BufPool;

use super::plan::{FetchStrategy, LeafFetchPlan};
use super::ranges::{page_byte_range, pages_for_row_range, pages_for_selection};
use super::requests::{LeafSlot, ReqKey, RequestTracker, SlotKind};
use crate::decode::{
    ChunkBytes, ChunkInput, ColumnUsage, DecodeState, DecodeStep, LeafDemand, ResidencySource,
    Resident, RowBudget, RowGroupDecoder,
};
use crate::file::validate::ValidatedOffsetIndex;
use crate::io::{IoIntent, RequestId};
use crate::page::SparsePage;
use crate::selection::RowSelection;

/// Compact sorted-vector map of pending page ordinals to [`SlotState`].
/// Avoids instantiating `BTreeMap<usize, SlotState>` for small active page windows.
#[derive(Debug, Default)]
pub(super) struct PageIo(Vec<(usize, SlotState)>);

impl PageIo {
    #[inline(never)]
    pub(super) fn get(&self, key: usize) -> Option<&SlotState> {
        let idx = self.0.binary_search_by_key(&key, |(k, _)| *k).ok()?;
        Some(&self.0[idx].1)
    }

    #[inline(never)]
    pub(super) fn insert(&mut self, key: usize, value: SlotState) {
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
    pub(super) fn remove(&mut self, key: usize) -> Option<SlotState> {
        let idx = self.0.binary_search_by_key(&key, |(k, _)| *k).ok()?;
        Some(self.0.remove(idx).1)
    }
}

/// Fetch and delivery lifecycle state of one byte-range slot.
#[derive(Debug, Default)]
pub(super) enum SlotState {
    /// Not yet requested.
    #[default]
    Missing,
    /// Request issued and awaiting an answer.
    InFlight { id: RequestId, intent: IoIntent },
    /// A declinable prefetch was declined or failed; upgraded once to
    /// [`IoIntent::Required`] when needed to make progress.
    Declined,
    /// Bytes received and buffered, awaiting delivery into [`DecodeState`].
    Ready(Bytes),
    /// Bytes already delivered into [`DecodeState`].
    Delivered,
}

/// Layout-specific slot state owned by one [`FetchingLeaf`].
#[derive(Debug)]
pub(super) enum LeafFetchLayout {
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
        /// Highest page ordinal already delivered into `DecodeState`.
        highest_delivered_ordinal: Option<usize>,
        /// Total distinct page ordinals delivered into `DecodeState`.
        delivered_page_count: usize,
    },
}

/// Per-leaf fetch and delivery tracker inside [`RowGroupInput`].
#[derive(Debug)]
pub(super) struct FetchingLeaf {
    pub(super) plan: LeafFetchPlan,
    pub(super) layout: LeafFetchLayout,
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
    #[inline]
    fn is_empty(&self) -> bool {
        match self {
            Self::Range(r) => r.is_empty(),
            Self::Slice(s) => s.is_empty(),
        }
    }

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
    reason = "internal helper issuing one leaf byte-range slot into RequestTracker"
)]
pub(super) fn issue_slot(
    tracker: &mut RequestTracker<ReqKey>,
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
    let id = tracker.issue(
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
            layout: LeafFetchLayout::Contiguous {
                chunk: SlotState::Missing,
            },
        }
    }

    fn sparse(plan: LeafFetchPlan, allowed_pages: Option<Vec<usize>>) -> Self {
        debug_assert!(plan.validated_oi.is_some());
        Self {
            plan,
            layout: LeafFetchLayout::Sparse {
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
            let leaf_sel = plan.filter_selection.as_ref().unwrap_or(selection);
            let ords = pages_for_selection(oi, leaf_sel);
            if ords.len() < oi.pages.len() {
                return Self::sparse(plan, Some(ords));
            }
        }
        Self::contiguous(plan)
    }

    fn for_filter_first(plan: LeafFetchPlan) -> Self {
        if let Some(oi) = &plan.validated_oi {
            let allowed = plan.filter_selection.as_ref().and_then(|leaf_sel| {
                let ords = pages_for_selection(oi, leaf_sel);
                (ords.len() < oi.pages.len()).then_some(ords)
            });
            Self::sparse(plan, allowed)
        } else {
            Self::contiguous(plan)
        }
    }

    fn slot_state(&self, kind: SlotKind) -> &SlotState {
        match (&self.layout, kind) {
            (LeafFetchLayout::Contiguous { chunk }, SlotKind::Contiguous) => chunk,
            (LeafFetchLayout::Sparse { dict, .. }, SlotKind::DictPrefix) => dict,
            (
                LeafFetchLayout::Sparse {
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
            (LeafFetchLayout::Contiguous { chunk }, SlotKind::Contiguous) => *chunk = state,
            (LeafFetchLayout::Sparse { dict, .. }, SlotKind::DictPrefix) => *dict = state,
            (LeafFetchLayout::Sparse { pages, .. }, SlotKind::Page(ordinal)) => {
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
            LeafFetchLayout::Contiguous { chunk } => {
                matches!(chunk, SlotState::Ready(_) | SlotState::Delivered)
            }
            LeafFetchLayout::Sparse {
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
                let ords = sparse_ordinals(oi, allowed_pages.as_deref(), row_range);
                if ords.is_empty() {
                    return true;
                }
                if dict_needed(
                    self.plan.dict_prefix_range.as_ref(),
                    allowed_pages.as_deref(),
                ) && !matches!(dict, SlotState::Ready(_) | SlotState::Delivered)
                {
                    return false;
                }
                for ord in ords.iter() {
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
    fn flush_range_into(&mut self, row_range: Range<usize>, state: &mut DecodeState) -> u64 {
        let mut released: u64 = 0;
        let dict_start = self.dict_prefix_start();
        match &mut self.layout {
            LeafFetchLayout::Sparse {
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
                let ords = sparse_ordinals(oi, allowed_pages.as_deref(), row_range);
                if ords.is_empty() {
                    return 0;
                }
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
                for ord in ords.iter() {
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
            LeafFetchLayout::Contiguous { chunk } => {
                if let Some(bytes) = take_ready_as_delivered(chunk) {
                    released = released.saturating_add(bytes.len() as u64);
                    state.deliver_leaf_contiguous(
                        self.plan.leaf,
                        ChunkInput {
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
pub(super) struct RowGroupInput {
    pub(super) leaves: Vec<FetchingLeaf>,
    buffered: u64,
}

impl RowGroupInput {
    pub(super) fn empty() -> Self {
        Self {
            leaves: Vec::new(),
            buffered: 0,
        }
    }

    pub(super) fn for_strategy(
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
    pub(super) fn buffered_bytes(&self) -> u64 {
        self.buffered
    }

    /// Issues missing (or, for [`IoIntent::Required`], previously declined)
    /// byte-range requests matching `usage` covering `row_range` into
    /// `tracker`, enforcing `prefetch_budget` on non-required requests via
    /// `projected_bytes`. Returns whether any matching slot is still not ready
    /// or delivered.
    #[expect(
        clippy::too_many_arguments,
        reason = "single slot-issuance entry point servicing RowGroup, FilterFirst, and prefetch"
    )]
    pub(super) fn request_range(
        &mut self,
        tracker: &mut RequestTracker<ReqKey>,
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
                LeafFetchLayout::Sparse {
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
                    let ords = sparse_ordinals(oi, allowed_pages.as_deref(), row_range.clone());
                    if ords.is_empty() {
                        continue;
                    }
                    if dict_needed(
                        leaf.plan.dict_prefix_range.as_ref(),
                        allowed_pages.as_deref(),
                    ) && let Some(dict_range) = &leaf.plan.dict_prefix_range
                        && slot_needs_request(dict, intent, &mut missing)
                        && let Some(next) = issue_slot(
                            tracker,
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
                    for ordinal in ords.iter() {
                        if highest_delivered_ordinal.is_some_and(|delivered| ordinal <= delivered) {
                            continue;
                        }
                        let state = pages.get(ordinal).unwrap_or(&SlotState::Missing);
                        if slot_needs_request(state, intent, &mut missing)
                            && let Some(next) = issue_slot(
                                tracker,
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
                LeafFetchLayout::Contiguous { chunk } => {
                    if slot_needs_request(chunk, intent, &mut missing)
                        && let Some(next) = issue_slot(
                            tracker,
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

    /// Transitions `slot` from matching `InFlight { id, .. }` to `Ready(data)`
    /// and accounts its buffered byte count. Returns whether `slot` matched.
    pub(super) fn complete(&mut self, slot: LeafSlot, id: RequestId, data: Bytes) -> bool {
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
    pub(super) fn mark_prefetch_declined(&mut self, slot: LeafSlot, id: RequestId) {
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
    pub(super) fn flush_range_into(
        &mut self,
        row_range: Range<usize>,
        usage: ColumnUsage,
        state: &mut DecodeState,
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

    /// Flushes every required leaf slot covering `0..rg_rows`, minting a
    /// compile-time [`Resident`] marker only once all required bytes are
    /// delivered.
    pub(super) fn flush_all_resident(
        &mut self,
        rg_rows: usize,
        decoder: &mut RowGroupDecoder,
    ) -> Option<Resident> {
        self.flush_range_into(0..rg_rows, ColumnUsage::ALL, decoder.state_mut())
            .then(Resident::from_flushed_store)
    }

    /// Returns whether skipping `gap` omits at least one complete output-only
    /// data page.
    pub(super) fn gap_skips_payload_page(&self, gap: Range<usize>) -> bool {
        self.leaves
            .iter()
            .filter(|l| l.plan.usage.is_output_only())
            .filter_map(|l| l.plan.validated_oi.as_ref())
            .any(|oi| oi.has_page_within(&gap))
    }

    /// Total omitted pages across all sparse leaves (recorded once on completion
    /// or transition to resident decoding).
    pub(super) fn total_omitted_pages(&self) -> u64 {
        self.leaves
            .iter()
            .filter_map(|leaf| match &leaf.layout {
                LeafFetchLayout::Sparse {
                    delivered_page_count,
                    ..
                } => leaf
                    .plan
                    .validated_oi
                    .as_ref()
                    .map(|oi| oi.pages.len().saturating_sub(*delivered_page_count) as u64),
                LeafFetchLayout::Contiguous { .. } => None,
            })
            .sum()
    }
}

/// On-demand [`ResidencySource`] backed by a row group's [`RowGroupInput`].
struct OnDemandSource<'a> {
    input: &'a mut RowGroupInput,
}

impl ResidencySource for OnDemandSource<'_> {
    type Missing = LeafDemand;

    fn ensure(
        &mut self,
        state: &mut DecodeState,
        usage: ColumnUsage,
        rows: Range<usize>,
    ) -> std::result::Result<(), LeafDemand> {
        if self.input.flush_range_into(rows.clone(), usage, state) {
            Ok(())
        } else {
            Err(LeafDemand { usage, rows })
        }
    }

    fn is_on_demand(&self) -> bool {
        true
    }

    fn gap_skips_payload_page(&self, gap: Range<usize>) -> bool {
        self.input.gap_skips_payload_page(gap)
    }
}

/// Advances an on-demand row group, pulling resident bytes from `input` and
/// yielding [`DecodeStep::NeedLeaves`] whenever required filter or output
/// leaves are not yet available.
pub(super) fn step_on_demand(
    decoder: &mut RowGroupDecoder,
    input: &mut RowGroupInput,
    budget: &mut RowBudget,
    pool: Option<&mut BufPool>,
) -> Result<DecodeStep> {
    let mut source = OnDemandSource { input };
    decoder.step_with_source(&mut source, budget, pool)
}

#[cfg(test)]
mod tests {
    use par1_format::types::CompressionCodec;

    use super::*;
    use crate::file::validate::ValidatedPage;
    use crate::value::ChunkDecodeInfo;

    #[test]
    fn empty_selection_skips_all_sparse_pages_and_dictionary_prefix() {
        let leaf = LeafFetchPlan {
            leaf: 0,
            usage: ColumnUsage::OUTPUT,
            meta: ChunkDecodeInfo {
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
            filter_selection: None,
        };

        let mut input = RowGroupInput::for_strategy(
            FetchStrategy::RowGroup,
            vec![leaf],
            &RowSelection::from_ranges(20, []),
        );
        let mut tracker = RequestTracker::new();
        let mut projected = 0;
        let missing = input.request_range(
            &mut tracker,
            0,
            0,
            ColumnUsage::ALL,
            0..20,
            IoIntent::Required,
            u64::MAX,
            &mut projected,
        );
        assert!(!missing);
        assert_eq!(tracker.pending_len(), 0);
        assert_eq!(input.total_omitted_pages(), 2);
    }
}
