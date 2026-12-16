//! Late-materialization (`FetchPolicy::FilterFirst`) request scheduling,
//! window stepping, payload tail lookahead, and row-group handoff on
//! [`FileDecoder`].

use std::collections::HashSet;
use std::ops::Range;

use par1_format::errors::{ParquetError, Result};
use par1_ir::IrBatch;

use crate::io::{IoIntent, IoRequest, RangeKind, RequestId};

use super::plan::{
    FetchingLeaf, FilterFirstPhase, FilterFirstReqTarget, IoState, LoadingRowGroup, RequestStage,
};
use super::ranges::{page_byte_range, pages_for_row_range};
use super::row_group::{RowWindow, WindowFilterStep};
use super::{FileDecoder, Outstanding, PollDecode, RowGroupDecoder, SkipReason};

/// Internal step result of advancing an active [`FilterFirstStage`](super::plan::FilterFirstStage)
/// inside [`FileDecoder::poll_batch`].
pub(super) enum FilterFirstBatchStep {
    Ready(IrBatch),
    RowGroupSkipped {
        row_group: usize,
        reason: SkipReason,
    },
    NeedIo,
    Done,
}

impl FileDecoder {
    #[expect(
        clippy::too_many_arguments,
        reason = "internal helper issuing one FilterFirst logical byte-range request"
    )]
    pub(super) fn issue_filter_first_request(
        &mut self,
        plan_idx: usize,
        row_group: usize,
        leaf: usize,
        range: Range<u64>,
        range_kind: RangeKind,
        page: Option<u32>,
        intent: IoIntent,
    ) -> RequestId {
        let id = RequestId::fresh();
        let len = range.end - range.start;
        self.outstanding.insert(
            id,
            Outstanding {
                plan_idx,
                stage: RequestStage::FilterFirst,
                intent,
                extent: 0,
                len,
                drained: false,
            },
        );
        self.requests.push(IoRequest {
            id,
            range,
            intent,
            priority: self.next_priority,
            kind: range_kind,
            row_group: u32::try_from(row_group).ok(),
            column: u32::try_from(leaf).ok(),
            page,
        });
        self.next_priority += 1;
        id
    }

    /// Issues any missing or declined requests for leaves matching `select_leaf`
    /// covering `row_range` inside `LoadingRowGroup::FilterFirst`. Returns
    /// whether any of the selected bytes are still missing, including
    /// in-flight reads.
    pub(super) fn ensure_filter_first_requests(
        &mut self,
        row_range: Range<usize>,
        select_leaf: impl Fn(&FetchingLeaf) -> bool,
        intent: IoIntent,
    ) -> bool {
        let Some(LoadingRowGroup::FilterFirst(ff)) = &self.head else {
            return false;
        };
        let (plan_idx, row_group) = (ff.plan_idx, ff.row_group);
        let prefetch_budget = self.settings.prefetch_bytes;
        let mut projected_bytes = self.in_flight_bytes.saturating_add(ff.buffered);
        let mut missing = false;

        struct PendingReq {
            leaf_idx: usize,
            leaf: usize,
            range: Range<u64>,
            range_kind: RangeKind,
            page: Option<u32>,
            target: FilterFirstReqTarget,
        }

        // Collect requests to emit first to avoid overlapping borrows of `self`.
        let mut to_issue: Vec<PendingReq> = Vec::new();

        for (leaf_idx, leaf) in ff.leaves.iter().enumerate() {
            if !select_leaf(leaf) {
                continue;
            }
            if let Some(oi) = &leaf.plan.validated_oi {
                if let Some(dict_range) = &leaf.plan.dict_prefix_range
                    && !leaf.dict_delivered
                {
                    let should_request = match &leaf.dict_io {
                        None => true,
                        Some(IoState::Declined) => intent == IoIntent::Required,
                        Some(IoState::InFlight { .. } | IoState::Ready(_)) => false,
                    };
                    missing |= !matches!(leaf.dict_io, Some(IoState::Ready(_)));
                    if should_request {
                        let len = dict_range.end - dict_range.start;
                        if intent == IoIntent::Required
                            || projected_bytes.saturating_add(len) <= prefetch_budget
                        {
                            projected_bytes = projected_bytes.saturating_add(len);
                            to_issue.push(PendingReq {
                                leaf_idx,
                                leaf: leaf.plan.leaf,
                                range: dict_range.clone(),
                                range_kind: RangeKind::DictionaryPage,
                                page: None,
                                target: FilterFirstReqTarget::DictPrefix { leaf_idx },
                            });
                        }
                    }
                }
                for ord in pages_for_row_range(oi, row_range.clone()) {
                    if leaf
                        .highest_delivered_ordinal
                        .is_some_and(|delivered| ord <= delivered)
                    {
                        continue;
                    }
                    let state = leaf.page_io.get(&ord);
                    missing |= !matches!(state, Some(IoState::Ready(_)));
                    let should_request = match state {
                        None => true,
                        Some(IoState::Declined) => intent == IoIntent::Required,
                        Some(IoState::InFlight { .. } | IoState::Ready(_)) => false,
                    };
                    if should_request {
                        let pr = page_byte_range(&oi.pages[ord]);
                        let len = pr.end - pr.start;
                        if intent == IoIntent::Required
                            || projected_bytes.saturating_add(len) <= prefetch_budget
                        {
                            projected_bytes = projected_bytes.saturating_add(len);
                            to_issue.push(PendingReq {
                                leaf_idx,
                                leaf: leaf.plan.leaf,
                                range: pr,
                                range_kind: RangeKind::DataPage,
                                page: u32::try_from(ord).ok(),
                                target: FilterFirstReqTarget::Page {
                                    leaf_idx,
                                    ordinal: ord,
                                },
                            });
                        }
                    }
                }
            } else if !leaf.contiguous_delivered {
                missing |= !matches!(leaf.contiguous_io, Some(IoState::Ready(_)));
                let should_request = match &leaf.contiguous_io {
                    None => true,
                    Some(IoState::Declined) => intent == IoIntent::Required,
                    Some(IoState::InFlight { .. } | IoState::Ready(_)) => false,
                };
                if should_request {
                    let cr = leaf.plan.padded_range.clone();
                    let len = cr.end - cr.start;
                    if intent == IoIntent::Required
                        || projected_bytes.saturating_add(len) <= prefetch_budget
                    {
                        projected_bytes = projected_bytes.saturating_add(len);
                        to_issue.push(PendingReq {
                            leaf_idx,
                            leaf: leaf.plan.leaf,
                            range: cr,
                            range_kind: RangeKind::ColumnChunk,
                            page: None,
                            target: FilterFirstReqTarget::Contiguous { leaf_idx },
                        });
                    }
                }
            }
        }

        for req in to_issue {
            let id = self.issue_filter_first_request(
                plan_idx,
                row_group,
                req.leaf,
                req.range,
                req.range_kind,
                req.page,
                intent,
            );
            if let Some(LoadingRowGroup::FilterFirst(ff)) = &mut self.head
                && ff.plan_idx == plan_idx
            {
                ff.req_targets.insert(id, req.target);
                let leaf = &mut ff.leaves[req.leaf_idx];
                match req.target {
                    FilterFirstReqTarget::DictPrefix { .. } => {
                        leaf.dict_io = Some(IoState::InFlight { id, intent });
                    }
                    FilterFirstReqTarget::Page { ordinal, .. } => {
                        leaf.page_io
                            .insert(ordinal, IoState::InFlight { id, intent });
                    }
                    FilterFirstReqTarget::Contiguous { .. } => {
                        leaf.contiguous_io = Some(IoState::InFlight { id, intent });
                    }
                }
            }
        }
        missing
    }

    /// Adds declinable payload requests for survivors in the current window's
    /// evaluated tail. Do not deliver ahead of the required head.
    pub(super) fn prefetch_filtered_payload_tail(&mut self) {
        // Bound bitmap scanning separately from leaf/page visits: a single
        // bitmap run can cross many rejected rows before finding a candidate.
        const SCAN_ROWS: usize = 64 * 1024;
        const WORK: usize = 512;
        if self.effective_io_hints().in_memory()
            || self.settings.prefetch_bytes == 0
            || self.requests.len() > WORK
        {
            return;
        }
        let Some(LoadingRowGroup::FilterFirst(ff)) = &self.head else {
            return;
        };
        let FilterFirstPhase::WaitingPayload { win, .. } = &ff.phase else {
            return;
        };
        let mut room = self
            .settings
            .prefetch_bytes
            .saturating_sub(self.in_flight_bytes)
            .saturating_sub(ff.buffered)
            .saturating_sub(ff.rg.buffered_bytes());
        for req in &self.requests {
            room = room.saturating_sub(req.range.end - req.range.start);
        }
        if room == 0 {
            return;
        }

        let mut work = WORK;
        let mut staged = Vec::new();
        let mut seen = HashSet::new();
        ff.rg.visit_filtered_payload_tail(win, SCAN_ROWS, |rows| {
            for (leaf_idx, leaf) in ff.leaves.iter().enumerate() {
                if work == 0 {
                    return false;
                }
                work -= 1;
                if !leaf.plan.usage.is_output_only() {
                    continue;
                }
                let Some(oi) = &leaf.plan.validated_oi else {
                    continue;
                };
                // The head asks every payload leaf for its dictionary prefix
                // first. A declined prefix is never retried by lookahead.
                if leaf.plan.dict_prefix_range.is_some()
                    && !leaf.dict_delivered
                    && !matches!(
                        leaf.dict_io,
                        Some(IoState::Ready(_) | IoState::InFlight { .. })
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
                    if leaf.highest_delivered_ordinal.is_some_and(|n| ordinal <= n)
                        || leaf.page_io.contains_key(&ordinal)
                        || !seen.insert((leaf_idx, ordinal))
                    {
                        continue;
                    }
                    let range = page_byte_range(page);
                    let len = range.end - range.start;
                    if len <= room {
                        room -= len;
                        staged.push((leaf_idx, leaf.plan.leaf, ordinal, range));
                        if room == 0 {
                            return false;
                        }
                    }
                }
            }
            true
        });

        let (plan_idx, row_group) = (ff.plan_idx, ff.row_group);
        for (leaf_idx, leaf, ordinal, range) in staged {
            let intent = IoIntent::Prefetch;
            let id = self.issue_filter_first_request(
                plan_idx,
                row_group,
                leaf,
                range,
                RangeKind::DataPage,
                u32::try_from(ordinal).ok(),
                intent,
            );
            if let Some(LoadingRowGroup::FilterFirst(ff)) = &mut self.head {
                ff.req_targets
                    .insert(id, FilterFirstReqTarget::Page { leaf_idx, ordinal });
                ff.leaves[leaf_idx]
                    .page_io
                    .insert(ordinal, IoState::InFlight { id, intent });
            }
        }
    }

    /// Advances an active [`LoadingRowGroup::FilterFirst`] stage inside
    /// [`Self::poll_batch`].
    pub(super) fn step_filter_first_batch(&mut self, pooled: bool) -> Result<FilterFirstBatchStep> {
        loop {
            let Some(LoadingRowGroup::FilterFirst(ff)) = &mut self.head else {
                return Ok(FilterFirstBatchStep::Done);
            };
            ff.rg.sync_budget(self.offset_left, self.limit_left);

            if let Some(batch) = ff.rg.pop_ready_batch() {
                self.offset_left = ff.rg.offset_remaining();
                self.limit_left = ff.rg.limit_remaining();
                return Ok(FilterFirstBatchStep::Ready(batch));
            }

            let phase = std::mem::replace(&mut ff.phase, FilterFirstPhase::Idle);
            match phase {
                FilterFirstPhase::Idle => {
                    let next_win = ff.rg.take_next_filter_window();
                    let Some(win) = next_win else {
                        // Row group finished (or limit reached).
                        if ff.proj_none_rows > 0 {
                            let rows = ff.proj_none_rows;
                            let rg_end = ff.proj_none_rg_end;
                            ff.proj_none_rows = 0;
                            if let Some(batch) = ff.rg.finalize_projection_none(rows, rg_end)? {
                                self.offset_left = ff.rg.offset_remaining();
                                self.limit_left = ff.rg.limit_remaining();
                                self.finalize_filter_first_stage();
                                return Ok(FilterFirstBatchStep::Ready(batch));
                            }
                        }
                        let (row_group, emitted_ever, survivors) = (
                            ff.row_group,
                            ff.rg.total_emitted_ever(),
                            ff.rg.total_survivors(),
                        );
                        self.offset_left = ff.rg.offset_remaining();
                        self.limit_left = ff.rg.limit_remaining();
                        self.finalize_filter_first_stage();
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

                    let win_range = win.rg_start..win.rg_start + win.sel.len();
                    let next_prefetch_range = ff.rg.peek_next_filter_window_range();
                    let filters_already_done = self
                        .filter_plan
                        .as_ref()
                        .is_none_or(|plan| win.next_filter_pos >= plan.filters().len());

                    if filters_already_done {
                        self.finish_filter_first_step(win, pooled)?;
                    } else {
                        ff.phase = FilterFirstPhase::WaitingFilter { win };
                        self.ensure_filter_first_requests(
                            win_range,
                            |l| l.plan.usage.has_filter(),
                            IoIntent::Required,
                        );
                        // Pipeline the next selected filter window as declinable prefetches,
                        // skipping Page Index / RowSelection gaps.
                        let hints = self.effective_io_hints();
                        if !hints.in_memory()
                            && self.settings.prefetch_bytes > 0
                            && let Some(next_range) = next_prefetch_range
                            && !next_range.is_empty()
                        {
                            self.ensure_filter_first_requests(
                                next_range,
                                |l| l.plan.usage.has_filter(),
                                IoIntent::Prefetch,
                            );
                        }
                    }
                }
                FilterFirstPhase::WaitingFilter { win } => {
                    let win_range = win.rg_start..win.rg_start + win.sel.len();
                    let ready = ff
                        .leaves
                        .iter()
                        .filter(|l| l.plan.usage.has_filter())
                        .all(|l| l.is_range_ready(win_range.clone()));
                    if !ready {
                        ff.phase = FilterFirstPhase::WaitingFilter { win };
                        // Upgrade any declined prefetches for this window.
                        self.ensure_filter_first_requests(
                            win_range,
                            |l| l.plan.usage.has_filter(),
                            IoIntent::Required,
                        );
                        return Ok(FilterFirstBatchStep::NeedIo);
                    }
                    // Flush ready filter-leaf bytes into persistent decoders.
                    let mut released: u64 = 0;
                    for leaf in &mut ff.leaves {
                        if leaf.plan.usage.has_filter() {
                            released = released.saturating_add(
                                leaf.flush_range_into(win_range.clone(), &mut ff.rg),
                            );
                        }
                    }
                    ff.buffered = ff.buffered.saturating_sub(released);
                    self.finish_filter_first_step(win, pooled)?;
                }
                FilterFirstPhase::WaitingPayload { win, row_range } => {
                    let ready = ff
                        .leaves
                        .iter()
                        .filter(|l| l.plan.usage.is_output_only())
                        .all(|l| l.is_range_ready(row_range.clone()));
                    if !ready {
                        ff.phase = FilterFirstPhase::WaitingPayload {
                            win,
                            row_range: row_range.clone(),
                        };
                        self.ensure_filter_first_requests(
                            row_range,
                            |l| l.plan.usage.is_output_only(),
                            IoIntent::Required,
                        );
                        return Ok(FilterFirstBatchStep::NeedIo);
                    }
                    let mut released: u64 = 0;
                    for leaf in &mut ff.leaves {
                        if leaf.plan.usage.is_output_only() {
                            released = released.saturating_add(
                                leaf.flush_range_into(row_range.clone(), &mut ff.rg),
                            );
                        }
                    }
                    ff.buffered = ff.buffered.saturating_sub(released);

                    let batch = ff.rg.with_pool(pooled.then_some(&mut self.pool), |rg| {
                        rg.materialize_window_payload(win)
                    })?;
                    self.offset_left = ff.rg.offset_remaining();
                    self.limit_left = ff.rg.limit_remaining();
                    ff.phase = FilterFirstPhase::Idle;
                    if let Some(batch) = batch {
                        return Ok(FilterFirstBatchStep::Ready(batch));
                    }
                }
                FilterFirstPhase::WaitingHandoff { row_range } => {
                    let ready = ff
                        .leaves
                        .iter()
                        .all(|l| l.is_range_ready(row_range.clone()));
                    if !ready {
                        ff.phase = FilterFirstPhase::WaitingHandoff {
                            row_range: row_range.clone(),
                        };
                        self.ensure_filter_first_requests(row_range, |_| true, IoIntent::Required);
                        return Ok(FilterFirstBatchStep::NeedIo);
                    }
                    let mut released: u64 = 0;
                    for leaf in &mut ff.leaves {
                        released = released
                            .saturating_add(leaf.flush_range_into(row_range.clone(), &mut ff.rg));
                    }
                    ff.buffered = ff.buffered.saturating_sub(released);
                    ff.phase = FilterFirstPhase::Idle;
                }
            }
        }
    }

    /// Runs [`RowGroupDecoder::run_filter_step`] on `win` (either evaluating
    /// remaining filters or trimming/splitting an already-filtered tail) and
    /// transitions `ff.phase`, issuing any needed payload I/O requests.
    fn finish_filter_first_step(&mut self, mut win: RowWindow, pooled: bool) -> Result<()> {
        let Some(LoadingRowGroup::FilterFirst(ff)) = &mut self.head else {
            return Ok(());
        };
        let leaves = &ff.leaves;
        let step = ff.rg.with_pool(pooled.then_some(&mut self.pool), |rg| {
            rg.run_filter_step(&mut win, |gap| {
                leaves
                    .iter()
                    .filter(|l| l.plan.usage.is_output_only())
                    .filter_map(|l| l.plan.validated_oi.as_ref())
                    .any(|oi| oi.has_page_within(&gap))
            })
        })?;
        self.offset_left = ff.rg.offset_remaining();
        self.limit_left = ff.rg.limit_remaining();

        match step {
            WindowFilterStep::Eliminated => {
                ff.phase = FilterFirstPhase::Idle;
            }
            WindowFilterStep::ProjectionNone { rows, rg_end } => {
                ff.proj_none_rows += rows;
                ff.proj_none_rg_end = ff.proj_none_rg_end.max(rg_end);
                ff.phase = FilterFirstPhase::Idle;
            }
            WindowFilterStep::NeedsPayload { row_range } => {
                ff.phase = FilterFirstPhase::WaitingPayload {
                    win,
                    row_range: row_range.clone(),
                };
                if self.ensure_filter_first_requests(
                    row_range,
                    |l| l.plan.usage.is_output_only(),
                    IoIntent::Required,
                ) {
                    self.prefetch_filtered_payload_tail();
                }
            }
        }
        Ok(())
    }

    /// Finalizes a finished [`LoadingRowGroup::FilterFirst`] stage: records
    /// omitted sparse pages, updates adaptive feedback, merges metrics,
    /// abandons any leftover prefetches, and pops the front planned row group.
    fn finalize_filter_first_stage(&mut self) {
        if let Some(LoadingRowGroup::FilterFirst(mut ff)) = self.head.take() {
            let omitted = ff.total_omitted_pages();
            ff.rg.record_sparse_skipped_pages(omitted);
            let metrics = ff.rg.metrics();
            self.record_rg_feedback(&ff.rg);
            self.metrics.add(&metrics);
            self.abandon_plan_requests(ff.plan_idx);
            self.pop_planned_row_group();
        }
    }

    /// Transitions an active [`LoadingRowGroup::FilterFirst`] stage to a
    /// self-contained [`RowGroupDecoder`] for [`Self::poll_row_group`] by
    /// fetching any remaining bytes for `[rg.orig_rg_cursor(), rg_rows)`.
    pub(super) fn step_filter_first_handoff(&mut self) -> Result<PollDecode<RowGroupDecoder>> {
        let row_range = {
            let Some(LoadingRowGroup::FilterFirst(ff)) = &mut self.head else {
                return Err(ParquetError::general(
                    "Missing FilterFirst stage for handoff",
                ));
            };
            match std::mem::replace(&mut ff.phase, FilterFirstPhase::Idle) {
                FilterFirstPhase::WaitingHandoff { row_range } => row_range,
                FilterFirstPhase::WaitingFilter { win }
                | FilterFirstPhase::WaitingPayload { win, .. } => {
                    ff.rg.push_front_pending_window(win);
                    ff.rg.orig_rg_cursor()..ff.rg_rows
                }
                FilterFirstPhase::Idle => ff.rg.orig_rg_cursor()..ff.rg_rows,
            }
        };

        let ready = {
            let Some(LoadingRowGroup::FilterFirst(ff)) = &self.head else {
                return Err(ParquetError::general(
                    "Missing FilterFirst stage for handoff",
                ));
            };
            ff.leaves
                .iter()
                .all(|l| l.is_range_ready(row_range.clone()))
        };

        if !ready {
            if let Some(LoadingRowGroup::FilterFirst(ff)) = &mut self.head {
                ff.phase = FilterFirstPhase::WaitingHandoff {
                    row_range: row_range.clone(),
                };
            }
            self.ensure_filter_first_requests(row_range, |_| true, IoIntent::Required);
            return Ok(PollDecode::NeedIo);
        }

        let Some(LoadingRowGroup::FilterFirst(mut ff)) = self.head.take() else {
            return Err(ParquetError::general(
                "Missing FilterFirst stage for handoff",
            ));
        };
        for leaf in &mut ff.leaves {
            let _ = leaf.flush_range_into(row_range.clone(), &mut ff.rg);
        }
        let omitted = ff.total_omitted_pages();
        ff.rg.record_sparse_skipped_pages(omitted);
        if ff.proj_none_rows > 0 {
            ff.rg
                .carry_projection_none(ff.proj_none_rows, ff.proj_none_rg_end);
            ff.proj_none_rows = 0;
        }
        let done = ff.rg.hand_off();
        self.record_handoff_stats(done);
        self.abandon_plan_requests(ff.plan_idx);
        self.pop_planned_row_group();
        Ok(PollDecode::Ready(ff.rg))
    }
}
