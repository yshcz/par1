//! Advances a scan until it can return a batch, report a skipped group,
//! request more bytes, or finish.
//!
//! A group can be ruled out from row positions and footer statistics
//! before the scan requests Bloom filters, page indexes, or column data.
//! Polling resumes the current stage once the requested bytes arrive.

use std::collections::HashMap;

use par1_format::errors::Result;
use par1_ir::IrBatch;

use super::fetch::FetchStartOutcome;
use super::metrics::SkipReason;
use super::pruning::{
    BloomFinish, BloomStartOutcome, PageIndexLoadOutcome, PagePruneStep, RowGroupPruneOutcome,
};
use super::requests::ReqKey;
use super::row_group::{BloomStage, PageIndexStage, ScanPhase};
use super::{ParquetScan, ScanPoll, bloom_request_intent};
use crate::decode::FilterRuntime;
use crate::selection::{RowSelection, SelectionRepr};

/// Internal step result of [`ParquetScan::advance`].
enum AdvanceStep {
    EnteredRowGroup,
    RowGroupSkipped {
        row_group: usize,
        reason: SkipReason,
    },
    NeedIo,
    Finished,
}

impl ParquetScan {
    /// Advances the read and decodes the next batch in place.
    pub fn poll_batch(&mut self) -> Result<ScanPoll<IrBatch>> {
        self.poll_batch_inner(false)
    }

    /// Recycles any uniquely owned allocations held by `*slot` into this
    /// reader's internal buffer pool (kept warm across row groups) and
    /// advances the read.
    ///
    /// `*slot` is always taken and recycled before polling. On
    /// [`ScanPoll::Ready`], the next batch is written into `*slot`. On
    /// [`ScanPoll::RowGroupSkipped`] or [`ScanPoll::NeedIo`], `*slot` is
    /// left as `None` while the pool stays warm for the next poll. On
    /// [`ScanPoll::Finished`] or an error, `*slot` is left as `None` and the
    /// pool is cleared.
    pub fn poll_batch_into(&mut self, slot: &mut Option<IrBatch>) -> Result<ScanPoll<()>> {
        if let Some(prev) = slot.take() {
            self.recycle_batch(prev);
        }
        match self.poll_batch_inner(true) {
            Ok(ScanPoll::Ready(batch)) => {
                *slot = Some(batch);
                Ok(ScanPoll::Ready(()))
            }
            Ok(ScanPoll::RowGroupSkipped { row_group, reason }) => {
                Ok(ScanPoll::RowGroupSkipped { row_group, reason })
            }
            Ok(ScanPoll::NeedIo) => Ok(ScanPoll::NeedIo),
            Ok(ScanPoll::Finished) => {
                self.pool.clear();
                Ok(ScanPoll::Finished)
            }
            Err(err) => {
                self.pool.clear();
                Err(err)
            }
        }
    }

    fn poll_batch_inner(&mut self, pooled: bool) -> Result<ScanPoll<IrBatch>> {
        loop {
            match std::mem::replace(&mut self.active, ScanPhase::Idle) {
                state @ ScanPhase::Failed(_) => {
                    self.active = state;
                    self.check_failed()?;
                }
                ScanPhase::Reading(active) => {
                    let step = self.step_active_batch(active, pooled);
                    if let Some(poll) = self.guard(step)? {
                        return Ok(poll);
                    }
                }
                state @ (ScanPhase::Idle | ScanPhase::Bloom(_) | ScanPhase::PageIndex(_)) => {
                    self.active = state;
                    let step = self.advance();
                    match self.guard(step)? {
                        AdvanceStep::EnteredRowGroup => {}
                        AdvanceStep::RowGroupSkipped { row_group, reason } => {
                            return Ok(ScanPoll::RowGroupSkipped { row_group, reason });
                        }
                        AdvanceStep::NeedIo => return Ok(ScanPoll::NeedIo),
                        AdvanceStep::Finished => return Ok(ScanPoll::Finished),
                    }
                }
            }
        }
    }

    /// Advances the front row group through `Bloom` -> `PageIndex` -> `Reading`.
    fn advance(&mut self) -> Result<AdvanceStep> {
        match &mut self.active {
            ScanPhase::Bloom(stage) => {
                let mut reqs = Vec::new();
                stage.loader.drain_requests(&mut reqs);
                if !reqs.is_empty() {
                    let plan_idx = stage.plan_idx;
                    let front_rg = stage.row_group;
                    self.tracker.push_forwarded_with_intent(
                        ReqKey::Bloom { plan_idx },
                        reqs,
                        |req| bloom_request_intent(front_rg, req),
                    );
                }
                if self
                    .tracker
                    .has_matching(|key| key.plan_idx() == stage.plan_idx)
                {
                    return Ok(AdvanceStep::NeedIo);
                }
            }
            ScanPhase::PageIndex(stage) => {
                let mut reqs = Vec::new();
                stage.loader.drain_requests(&mut reqs);
                if !reqs.is_empty() {
                    let plan_idx = stage.plan_idx;
                    self.tracker
                        .push_forwarded(ReqKey::PageIndex { plan_idx }, reqs);
                }
                if self
                    .tracker
                    .has_matching(|key| key.plan_idx() == stage.plan_idx)
                {
                    return Ok(AdvanceStep::NeedIo);
                }
            }
            _ => {}
        }
        match std::mem::replace(&mut self.active, ScanPhase::Idle) {
            ScanPhase::Bloom(mut stage) => {
                let Some(loaded) = stage.loader.poll_filters()? else {
                    self.active = ScanPhase::Bloom(stage);
                    return Ok(AdvanceStep::NeedIo);
                };
                let BloomStage {
                    plan_idx,
                    row_group,
                    base_selection,
                    mut filters,
                    ..
                } = stage;
                let mut by_leaf = HashMap::new();
                for ((rg, leaf), sbbf) in loaded {
                    if rg == row_group {
                        by_leaf.insert(leaf, sbbf);
                    } else {
                        self.bloom_cache.entry(rg).or_default().insert(leaf, sbbf);
                    }
                }
                self.take_cached_blooms_for_rg(row_group, &mut by_leaf);
                let filters = match self.finish_bloom_probe(row_group, &mut filters, &by_leaf)? {
                    BloomFinish::Skip(reason) => {
                        self.plan.pop_front();
                        return Ok(self.skipped(row_group, reason));
                    }
                    BloomFinish::Keep { all_matched } => (!all_matched).then_some(filters),
                };
                return self.enter_page_index_and_fetch(
                    plan_idx,
                    row_group,
                    base_selection,
                    filters,
                );
            }
            ScanPhase::PageIndex(mut stage) => {
                let Some(loaded_pi) = stage.loader.poll_indexes()? else {
                    self.active = ScanPhase::PageIndex(stage);
                    return Ok(AdvanceStep::NeedIo);
                };
                let PageIndexStage {
                    plan_idx,
                    row_group,
                    base_selection,
                    filters,
                    targets,
                    run_ci_pruning,
                    ..
                } = stage;
                self.lazy_page_index.merge_from(loaded_pi);
                self.lazy_page_index.record_attempted(targets);
                return self.finish_page_index_and_fetch(
                    plan_idx,
                    row_group,
                    base_selection,
                    filters,
                    run_ci_pruning,
                );
            }
            ScanPhase::Reading(active) => {
                self.active = ScanPhase::Reading(active);
                return Ok(AdvanceStep::EnteredRowGroup);
            }
            ScanPhase::Failed(err) => {
                self.active = ScanPhase::Failed(err);
                self.check_failed()?;
            }
            ScanPhase::Idle => {}
        }

        let Some(planned) = self.plan.entries.front().cloned() else {
            self.plan.clear();
            self.clear_transient_caches();
            self.tracker.clear_abandoned();
            return Ok(AdvanceStep::Finished);
        };
        let row_group = planned.row_group;
        if let Some(reason) = self.plan.skip_of(&planned) {
            self.plan.pop_front();
            return Ok(self.skipped(row_group, reason));
        }

        let rg_rows = self.row_count(row_group)?;
        if rg_rows == 0 || matches!(planned.selection.repr(), SelectionRepr::None(_)) {
            self.plan.pop_front();
            return Ok(self.skipped(row_group, SkipReason::Empty));
        }
        if self.plan.budget.limit == Some(0) {
            self.plan.pop_front();
            return Ok(self.skipped(row_group, SkipReason::LimitReached));
        }

        if let Some(plan) = &self.filter_plan {
            self.adaptive.sync_dynamic_generations(plan);
        }

        // Row-group virtual and statistics pruning (0 I/O) runs before
        // `verify_bitmap()` so excluded row groups skip full bitmap popcounting.
        self.active_static_selection = None;
        let (filters, static_virtual_selection, dynamic_virtual_selection) =
            match self.prune_rg_filters(&planned, rg_rows)? {
                RowGroupPruneOutcome::Keep {
                    filters,
                    static_virtual_selection,
                    dynamic_virtual_selection,
                } => (filters, static_virtual_selection, dynamic_virtual_selection),
                RowGroupPruneOutcome::Skip(reason) => {
                    self.plan.pop_front();
                    return Ok(self.skipped(row_group, reason));
                }
            };

        #[cfg(test)]
        if planned.selection.is_unverified_bitmap() {
            self.total_bitmap_verifications += 1;
        }
        let base_selection = planned.selection.clone().verify_bitmap();
        if base_selection.selects_none() {
            self.plan.pop_front();
            return Ok(self.skipped(row_group, SkipReason::Empty));
        }
        if let Some(front) = self.plan.entries.front_mut() {
            front.selection = base_selection.clone();
        }
        let static_base_selection = match static_virtual_selection {
            Some(svs) => base_selection.intersect(&svs),
            None => base_selection,
        };
        let (base_selection, static_base_selection) = match dynamic_virtual_selection {
            Some(dvs) => {
                let narrowed = static_base_selection.intersect(&dvs);
                (narrowed, Some(static_base_selection))
            }
            None => (static_base_selection, None),
        };
        self.active_static_selection = static_base_selection;

        // Whole-SBBF bloom filter pruning (when enabled and eligible).
        match self.try_start_bloom_stage(planned.plan_idx, row_group, base_selection, filters)? {
            BloomStartOutcome::NeedIo => Ok(AdvanceStep::NeedIo),
            BloomStartOutcome::Skip(reason) => {
                self.plan.pop_front();
                Ok(self.skipped(row_group, reason))
            }
            BloomStartOutcome::Continue {
                base_selection,
                filters,
            } => self.enter_page_index_and_fetch(
                planned.plan_idx,
                row_group,
                base_selection,
                filters,
            ),
        }
    }

    /// Loads any needed lazy page indexes for `row_group`, then runs page
    /// pruning and enters the data-fetch stage.
    fn enter_page_index_and_fetch(
        &mut self,
        plan_idx: usize,
        row_group: usize,
        base_selection: RowSelection,
        filters: Option<FilterRuntime>,
    ) -> Result<AdvanceStep> {
        match self.try_start_page_index_stage(plan_idx, row_group, base_selection, filters)? {
            PageIndexLoadOutcome::NeedIo => Ok(AdvanceStep::NeedIo),
            PageIndexLoadOutcome::Ready {
                base_selection,
                filters,
                run_ci_pruning,
            } => self.finish_page_index_and_fetch(
                plan_idx,
                row_group,
                base_selection,
                filters,
                run_ci_pruning,
            ),
        }
    }

    /// Applies page-index pruning (when enabled) and transitions `row_group`
    /// into data fetch.
    fn finish_page_index_and_fetch(
        &mut self,
        plan_idx: usize,
        row_group: usize,
        selection: RowSelection,
        filters: Option<FilterRuntime>,
        run_ci_pruning: bool,
    ) -> Result<AdvanceStep> {
        let static_selection = self.active_static_selection.take();
        let (selection, filters, prevalidated_offset_indexes, partial_selection) = match self
            .prune_row_group_pages(
                row_group,
                selection,
                static_selection.as_ref(),
                filters,
                run_ci_pruning,
            )? {
            PagePruneStep::Skip(reason) => {
                self.plan.pop_front();
                return Ok(self.skipped(row_group, reason));
            }
            PagePruneStep::Keep {
                selection,
                filters,
                prevalidated_offset_indexes,
                partial_selection,
            } => (
                selection,
                filters,
                prevalidated_offset_indexes,
                partial_selection,
            ),
        };
        match self.start_row_group_fetch(
            (plan_idx, row_group),
            selection,
            filters,
            prevalidated_offset_indexes,
            partial_selection,
        )? {
            FetchStartOutcome::EnteredRowGroup => Ok(AdvanceStep::EnteredRowGroup),
            FetchStartOutcome::NeedIo => Ok(AdvanceStep::NeedIo),
            FetchStartOutcome::Skipped(reason) => {
                self.plan.pop_front();
                Ok(self.skipped(row_group, reason))
            }
        }
    }

    /// Reports `row_group` as skipped (without decoding any page).
    fn skipped(&mut self, row_group: usize, reason: SkipReason) -> AdvanceStep {
        self.active_static_selection = None;
        self.release_finished_row_group_caches(row_group);
        self.metrics.row_groups_pruned += 1;
        AdvanceStep::RowGroupSkipped { row_group, reason }
    }
}
