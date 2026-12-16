//! Late-materialization (`FetchPolicy::FilterFirst`) request scheduling,
//! window stepping, payload tail lookahead, and row-group handoff on
//! [`FileDecoder`].

use std::ops::Range;

use par1_format::errors::{ParquetError, Result};
use par1_ir::IrBatch;
use par1_ir::buffer::BufPool;

use crate::io::{IoIntent, RangeKind};

use super::plan::{
    ActiveRowGroup, FetchingLeaf, FilterFirstPhase, FilterFirstStage, LeafLayout, LeafSlot,
    SlotKind, SlotState,
};
use super::ranges::{page_byte_range, pages_for_row_range};
use super::row_group::{RowBudget, RowWindow, WindowFilterStep};
use super::{FileDecoder, PollDecode, ReqKey, RequestLedger, RowGroupDecoder, SkipReason};

/// Internal step result of advancing an active [`FilterFirstStage`] inside
/// [`FileDecoder::poll_batch`].
pub(super) enum FilterFirstBatchStep {
    Ready(IrBatch),
    RowGroupSkipped {
        row_group: usize,
        reason: SkipReason,
    },
    NeedIo,
    Done,
}

fn committed_bytes(
    ff: &FilterFirstStage,
    ledger: &RequestLedger<ReqKey>,
    budget: RowBudget,
) -> u64 {
    ledger
        .total_committed_bytes()
        .saturating_add(ff.store.buffered_bytes())
        .saturating_add(ff.rg.buffered_bytes_with(budget))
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
    reason = "internal helper issuing one FilterFirst slot directly into RequestLedger"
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
        ReqKey::FilterFirst { plan_idx, slot },
        range,
        intent,
        kind,
        row_group,
        leaf,
        page,
    );
    Some(SlotState::InFlight { id, intent })
}

/// Issues any missing or declined requests for leaves matching `select_leaf`
/// covering `row_range`. Returns whether any selected bytes are still missing
/// (including in-flight requests).
fn ensure_requests(
    ff: &mut FilterFirstStage,
    ledger: &mut RequestLedger<ReqKey>,
    budget: RowBudget,
    prefetch_budget: u64,
    row_range: Range<usize>,
    select_leaf: impl Fn(&FetchingLeaf) -> bool,
    intent: IoIntent,
) -> bool {
    let (plan_idx, row_group) = (ff.plan_idx, ff.row_group);
    let mut projected_bytes = committed_bytes(ff, ledger, budget);
    let mut missing = false;

    for (leaf_idx, leaf) in ff.store.leaves_mut().iter_mut().enumerate() {
        if !select_leaf(leaf) {
            continue;
        }
        let leaf_id = leaf.plan.leaf;
        match &mut leaf.layout {
            LeafLayout::Sparse {
                dict,
                pages,
                highest_delivered_ordinal,
                ..
            } => {
                let oi = leaf
                    .plan
                    .validated_oi
                    .as_ref()
                    .expect("sparse leaf carries validated OffsetIndex");
                if let Some(dict_range) = &leaf.plan.dict_prefix_range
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
                        &mut projected_bytes,
                    )
                {
                    *dict = next;
                }
                for ordinal in pages_for_row_range(oi, row_range.clone()) {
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
                            &mut projected_bytes,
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
                        &mut projected_bytes,
                    )
                {
                    *chunk = next;
                }
            }
        }
    }
    missing
}

/// Flushes ready bytes matching `select` into `ff.rg`, or queues required
/// requests (upgrading declined prefetches) and returns `false`.
fn ensure_and_flush(
    ff: &mut FilterFirstStage,
    ledger: &mut RequestLedger<ReqKey>,
    budget: RowBudget,
    prefetch_budget: u64,
    row_range: Range<usize>,
    select: impl Fn(&FetchingLeaf) -> bool,
) -> bool {
    if ff
        .store
        .flush_range_into(row_range.clone(), &select, &mut ff.rg)
    {
        return true;
    }
    ensure_requests(
        ff,
        ledger,
        budget,
        prefetch_budget,
        row_range,
        select,
        IoIntent::Required,
    );
    false
}

/// Adds declinable payload requests for survivors in the current window's
/// evaluated tail without delivering ahead of the required head.
fn prefetch_payload_tail(
    ff: &mut FilterFirstStage,
    ledger: &mut RequestLedger<ReqKey>,
    budget: RowBudget,
    prefetch_budget: u64,
    in_memory: bool,
) {
    // Bound bitmap scanning separately from leaf/page visits: a single
    // bitmap run can cross many rejected rows before finding a candidate.
    const SCAN_ROWS: usize = 64 * 1024;
    const WORK: usize = 512;
    if in_memory || prefetch_budget == 0 || ledger.pending_len() > WORK {
        return;
    }
    let FilterFirstPhase::WaitingPayload { win, .. } = &ff.phase else {
        return;
    };
    let mut room = prefetch_budget.saturating_sub(committed_bytes(ff, ledger, budget));
    if room == 0 {
        return;
    }
    let (plan_idx, row_group) = (ff.plan_idx, ff.row_group);
    let store = &mut ff.store;
    let mut work = WORK;
    ff.rg
        .visit_filtered_payload_tail(win, budget, SCAN_ROWS, |rows| {
            for (leaf_idx, leaf) in store.leaves_mut().iter_mut().enumerate() {
                if work == 0 {
                    return false;
                }
                work -= 1;
                if !leaf.plan.usage.is_output_only() {
                    continue;
                }
                let LeafLayout::Sparse {
                    dict,
                    pages,
                    highest_delivered_ordinal,
                    ..
                } = &mut leaf.layout
                else {
                    continue;
                };
                let oi = leaf
                    .plan
                    .validated_oi
                    .as_ref()
                    .expect("sparse leaf carries validated OffsetIndex");
                // The head asks every payload leaf for its dictionary prefix
                // first. A declined prefix is never retried by lookahead.
                if leaf.plan.dict_prefix_range.is_some()
                    && !matches!(
                        dict,
                        SlotState::Delivered | SlotState::Ready(_) | SlotState::InFlight { .. }
                    )
                {
                    continue;
                }
                let start = oi.pages.partition_point(|p| {
                    p.first_row_index.saturating_add(p.row_count) <= rows.start
                });
                for (ordinal, page) in oi.pages.iter().enumerate().skip(start) {
                    if work == 0 {
                        return false;
                    }
                    work -= 1;
                    if page.first_row_index >= rows.end {
                        break;
                    }
                    if highest_delivered_ordinal.is_some_and(|n| ordinal <= n)
                        || pages.get(ordinal).is_some()
                    {
                        continue;
                    }
                    let range = page_byte_range(page);
                    let len = range.end - range.start;
                    if len <= room {
                        room -= len;
                        let intent = IoIntent::Prefetch;
                        let slot = LeafSlot {
                            leaf_idx,
                            kind: SlotKind::Page(ordinal),
                        };
                        let id = ledger.issue(
                            ReqKey::FilterFirst { plan_idx, slot },
                            range,
                            intent,
                            RangeKind::DataPage,
                            row_group,
                            leaf.plan.leaf,
                            u32::try_from(ordinal).ok(),
                        );
                        pages.insert(ordinal, SlotState::InFlight { id, intent });
                        if room == 0 {
                            return false;
                        }
                    }
                }
            }
            true
        });
}

/// Runs [`RowGroupDecoder::run_filter_step`] on `win`, updates `ff.phase`, and
/// issues any required payload I/O plus tail lookahead prefetch.
fn finish_filter_step(
    ff: &mut FilterFirstStage,
    ledger: &mut RequestLedger<ReqKey>,
    budget: &mut RowBudget,
    pool: Option<&mut BufPool>,
    prefetch_budget: u64,
    in_memory: bool,
    mut win: RowWindow,
) -> Result<()> {
    let leaves = ff.store.leaves();
    let step = ff.rg.run_filter_step(&mut win, budget, pool, |gap| {
        leaves
            .iter()
            .filter(|l| l.plan.usage.is_output_only())
            .filter_map(|l| l.plan.validated_oi.as_ref())
            .any(|oi| oi.has_page_within(&gap))
    })?;
    match step {
        WindowFilterStep::Eliminated => {
            ff.phase = FilterFirstPhase::Idle;
        }
        WindowFilterStep::NeedsPayload { row_range } => {
            ff.phase = FilterFirstPhase::WaitingPayload {
                win,
                row_range: row_range.clone(),
            };
            if ensure_requests(
                ff,
                ledger,
                *budget,
                prefetch_budget,
                row_range,
                |l| l.plan.usage.is_output_only(),
                IoIntent::Required,
            ) {
                prefetch_payload_tail(ff, ledger, *budget, prefetch_budget, in_memory);
            }
        }
    }
    Ok(())
}

impl FileDecoder {
    /// Pops the front plan entry the first time a `FilterFirst` row group emits
    /// a batch so `next_row_group()` matches `ActiveRowGroup::Streaming`.
    fn on_filter_first_emit(
        &mut self,
        was_unemitted: bool,
        batch: IrBatch,
    ) -> FilterFirstBatchStep {
        if was_unemitted && batch.num_rows() > 0 {
            self.pop_planned_row_group();
        }
        FilterFirstBatchStep::Ready(batch)
    }

    /// Advances an active [`ActiveRowGroup::FilterFirst`] stage inside
    /// [`Self::poll_batch`].
    pub(super) fn step_filter_first_batch(&mut self, pooled: bool) -> Result<FilterFirstBatchStep> {
        let prefetch_budget = self.settings.prefetch_bytes;
        let in_memory = self.effective_io_hints().in_memory();
        let ActiveRowGroup::FilterFirst(ff) = &mut self.active else {
            return Ok(FilterFirstBatchStep::Done);
        };
        let was_unemitted = ff.rg.total_emitted_ever() == 0;
        let ledger = &mut self.ledger;
        let budget = &mut self.budget;
        let mut pool = pooled.then_some(&mut self.pool);

        loop {
            if let Some(batch) = ff.rg.pop_ready_batch() {
                return Ok(self.on_filter_first_emit(was_unemitted, batch));
            }
            let phase = std::mem::replace(&mut ff.phase, FilterFirstPhase::Idle);
            match phase {
                FilterFirstPhase::Idle => {
                    let Some(win) = ff.rg.take_next_filter_window(*budget) else {
                        if let Some(batch) = ff.rg.finalize_projection_none()? {
                            self.finalize_filter_first_stage(was_unemitted);
                            return Ok(FilterFirstBatchStep::Ready(batch));
                        }
                        let (row_group, emitted_ever, survivors) = (
                            ff.row_group,
                            ff.rg.total_emitted_ever(),
                            ff.rg.total_survivors(),
                        );
                        self.finalize_filter_first_stage(was_unemitted);
                        if emitted_ever == 0 {
                            let reason = if survivors > 0 {
                                SkipReason::OffsetSkipped
                            } else {
                                SkipReason::FilteredOut
                            };
                            return Ok(FilterFirstBatchStep::RowGroupSkipped { row_group, reason });
                        }
                        return Ok(FilterFirstBatchStep::Done);
                    };

                    if win.filters_done() {
                        finish_filter_step(
                            ff,
                            ledger,
                            budget,
                            pool.as_deref_mut(),
                            prefetch_budget,
                            in_memory,
                            win,
                        )?;
                    } else {
                        let win_range = win.row_range();
                        let next_prefetch_range = ff.rg.peek_next_filter_window_range(*budget);
                        ff.phase = FilterFirstPhase::WaitingFilter { win };
                        ensure_requests(
                            ff,
                            ledger,
                            *budget,
                            prefetch_budget,
                            win_range,
                            |l| l.plan.usage.has_filter(),
                            IoIntent::Required,
                        );
                        // Pipeline the next selected filter window as declinable prefetches,
                        // skipping Page Index / RowSelection gaps.
                        if !in_memory
                            && prefetch_budget > 0
                            && let Some(next_range) = next_prefetch_range
                            && !next_range.is_empty()
                        {
                            ensure_requests(
                                ff,
                                ledger,
                                *budget,
                                prefetch_budget,
                                next_range,
                                |l| l.plan.usage.has_filter(),
                                IoIntent::Prefetch,
                            );
                        }
                    }
                }
                FilterFirstPhase::WaitingFilter { win } => {
                    if !ensure_and_flush(
                        ff,
                        ledger,
                        *budget,
                        prefetch_budget,
                        win.row_range(),
                        |l| l.plan.usage.has_filter(),
                    ) {
                        ff.phase = FilterFirstPhase::WaitingFilter { win };
                        return Ok(FilterFirstBatchStep::NeedIo);
                    }
                    finish_filter_step(
                        ff,
                        ledger,
                        budget,
                        pool.as_deref_mut(),
                        prefetch_budget,
                        in_memory,
                        win,
                    )?;
                }
                FilterFirstPhase::WaitingPayload { win, row_range } => {
                    if !ensure_and_flush(
                        ff,
                        ledger,
                        *budget,
                        prefetch_budget,
                        row_range.clone(),
                        |l| l.plan.usage.is_output_only(),
                    ) {
                        ff.phase = FilterFirstPhase::WaitingPayload { win, row_range };
                        return Ok(FilterFirstBatchStep::NeedIo);
                    }
                    let batch =
                        ff.rg
                            .materialize_window_payload(win, budget, pool.as_deref_mut())?;
                    ff.phase = FilterFirstPhase::Idle;
                    if let Some(batch) = batch {
                        return Ok(self.on_filter_first_emit(was_unemitted, batch));
                    }
                }
                FilterFirstPhase::WaitingHandoff { row_range } => {
                    if !ensure_and_flush(
                        ff,
                        ledger,
                        *budget,
                        prefetch_budget,
                        row_range.clone(),
                        |_| true,
                    ) {
                        ff.phase = FilterFirstPhase::WaitingHandoff { row_range };
                        return Ok(FilterFirstBatchStep::NeedIo);
                    }
                }
            }
        }
    }

    /// Finalizes a finished [`ActiveRowGroup::FilterFirst`] stage: records
    /// omitted sparse pages, updates adaptive feedback, merges metrics,
    /// abandons any leftover prefetches, and pops the plan entry if it has not
    /// already been popped on first batch emission.
    fn finalize_filter_first_stage(&mut self, was_unemitted: bool) {
        let prev = std::mem::replace(&mut self.active, ActiveRowGroup::Idle);
        if let ActiveRowGroup::FilterFirst(mut ff) = prev {
            ff.rg
                .record_sparse_skipped_pages(ff.store.total_omitted_pages());
            let metrics = ff.rg.metrics();
            self.record_rg_feedback(&ff.rg);
            self.metrics.add(&metrics);
            self.abandon_plan_requests(ff.plan_idx);
            if was_unemitted {
                self.pop_planned_row_group();
            }
        }
    }

    /// Transitions an active [`ActiveRowGroup::FilterFirst`] stage to a
    /// self-contained [`RowGroupDecoder`] for [`Self::poll_row_group`] by
    /// fetching any remaining bytes for `[rg.orig_rg_cursor(), rg_rows)`.
    pub(super) fn step_filter_first_handoff(&mut self) -> Result<PollDecode<RowGroupDecoder>> {
        let prefetch_budget = self.settings.prefetch_bytes;
        let ActiveRowGroup::FilterFirst(ff) = &mut self.active else {
            return Err(ParquetError::general(
                "Missing FilterFirst stage for handoff",
            ));
        };
        let row_range = match std::mem::replace(&mut ff.phase, FilterFirstPhase::Idle) {
            FilterFirstPhase::WaitingHandoff { row_range } => row_range,
            FilterFirstPhase::WaitingFilter { win }
            | FilterFirstPhase::WaitingPayload { win, .. } => {
                ff.rg.push_front_pending_window(win);
                ff.rg.orig_rg_cursor()..ff.rg_rows
            }
            FilterFirstPhase::Idle => ff.rg.orig_rg_cursor()..ff.rg_rows,
        };
        if !ensure_and_flush(
            ff,
            &mut self.ledger,
            self.budget,
            prefetch_budget,
            row_range.clone(),
            |_| true,
        ) {
            ff.phase = FilterFirstPhase::WaitingHandoff { row_range };
            return Ok(PollDecode::NeedIo);
        }
        let ActiveRowGroup::FilterFirst(mut ff) =
            std::mem::replace(&mut self.active, ActiveRowGroup::Idle)
        else {
            unreachable!("FilterFirst stage matched above");
        };
        ff.rg
            .record_sparse_skipped_pages(ff.store.total_omitted_pages());
        let was_unemitted = ff.rg.total_emitted_ever() == 0;
        let done = ff.rg.hand_off();
        self.record_handoff_stats(done);
        self.abandon_plan_requests(ff.plan_idx);
        if was_unemitted {
            self.pop_planned_row_group();
        }
        Ok(PollDecode::Ready(ff.rg))
    }
}
