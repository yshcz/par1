//! Narrows the rows a scan needs to read.
//!
//! First check positions in the file and any available row group
//! statistics. These checks need only the footer, so they can also
//! bound [`ParquetScan::planned_row_range`] without issuing requests.
//!
//! During polling, Bloom filters can rule out additional groups and page
//! indexes can narrow the selection within each surviving group.

use std::borrow::Cow;
use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};

use super::metrics::SkipReason;
use super::plan::{PlannedRowGroup, active_column_index_leaves, active_rg_leaves};
use super::requests::ReqKey;
use super::row_group::{BloomStage, FetchPhase, PageIndexStage, ScanPhase};
use super::{ParquetScan, bloom_request_intent};
use crate::decode::FilterRuntime;
use crate::file::footer::RowGroupChunkCache;
use crate::file::page_index::MergedPageIndex;
use crate::file::validate::ValidatedOffsetIndex;
use crate::file::{PageIndexKind, PageIndexProvider};
use crate::filter::compile::ScanFilterPlan;
use crate::metadata::{BloomFilterLoader, PageIndexLoader};
use crate::pruning::StatisticsTrustPolicy;
use crate::pruning::page_index::{PagePruneDecision, prune_pages_with_static_selection};
use crate::pruning::row_group::{
    BloomPruneOutcome, StatsPruneDecision, bloom_probe_targets_with_exprs, probe_bloom_with_exprs,
    prune_row_group_with_context,
};
use crate::pruning::virtual_cols::{VirtualPruneOutcome, prune_virtual_row_group};
use crate::selection::RowSelection;
use crate::settings::{FetchPolicy, IndexErrorPolicy};

/// Maximum `(row_group, leaf)` bloom-filter targets loaded together in one
/// remote round when prefetching ahead of the front row group.
const MAX_BATCHED_BLOOM_TARGETS: usize = 64;

/// Maximum aggregate compressed bloom-filter bytes batched across upcoming row
/// groups in one remote round (further capped by `ExecSettings::prefetch_bytes`).
const MAX_BATCHED_BLOOM_BYTES: u64 = 4 * 1024 * 1024;

/// Maximum upcoming plan entries inspected per bloom lookahead pass (including
/// skipped, duplicate, unfiltered, stats-pruned, or length-less entries) so
/// scanning stays O(N * K) in the worst case.
pub(super) const MAX_BLOOM_LOOKAHEAD_ROW_GROUPS: usize = MAX_BATCHED_BLOOM_TARGETS;

/// Outcome of zero-I/O virtual-column selection on one row group against its
/// planned [`RowSelection`].
#[expect(
    clippy::large_enum_variant,
    reason = "transient stack return value never stored in collections"
)]
enum VirtualSelectionStep {
    Skip(SkipReason),
    Keep {
        file_row_offset: i64,
        static_selection: Option<RowSelection>,
        dynamic_selection: Option<RowSelection>,
    },
}

/// Outcome of row-group virtual and statistics pruning before entering bloom /
/// page-index stages.
#[expect(
    clippy::large_enum_variant,
    reason = "transient stack return value never stored in collections"
)]
pub(super) enum RowGroupPruneOutcome {
    Keep {
        filters: Option<FilterRuntime>,
        /// Optional exact RG-local selection from static virtual predicates,
        /// intersected into the local working `base_selection` after
        /// `front.selection` is saved so `set_row_group_filter_enabled`
        /// retains the unfiltered `Rows` selection intact.
        static_virtual_selection: Option<RowSelection>,
        /// Optional exact RG-local selection from dynamic virtual snapshots,
        /// kept separate from `static_virtual_selection` so page-index pruning
        /// can distinguish [`SkipReason::DynamicFilterPruned`] from
        /// [`SkipReason::PageIndexPruned`].
        dynamic_virtual_selection: Option<RowSelection>,
    },
    Skip(SkipReason),
}

/// Outcome of [`ParquetScan::try_start_bloom_stage`].
#[expect(
    clippy::large_enum_variant,
    reason = "transient stack return value never stored in collections"
)]
pub(super) enum BloomStartOutcome {
    /// Bloom filter requests were queued and `self.active` entered
    /// [`ScanPhase::Bloom`].
    NeedIo,
    /// Cached bloom filters proved no row in the front row group can match.
    Skip(SkipReason),
    /// Row group survived (or bloom pruning did not apply); proceed to the
    /// page-index stage.
    Continue {
        base_selection: RowSelection,
        filters: Option<FilterRuntime>,
    },
}

/// Outcome of [`ParquetScan::finish_bloom_probe`].
pub(super) enum BloomFinish {
    /// Bloom filters proved zero rows can match in this row group.
    Skip(SkipReason),
    /// Row group survives; `all_matched` is `true` if Bloom specialization
    /// proved every remaining filter matches all rows.
    Keep { all_matched: bool },
}

/// Outcome of [`ParquetScan::try_start_page_index_stage`].
#[expect(
    clippy::large_enum_variant,
    reason = "transient stack return value never stored in collections"
)]
pub(super) enum PageIndexLoadOutcome {
    /// Lazy page-index requests were queued and `self.active` entered
    /// [`ScanPhase::PageIndex`].
    NeedIo,
    /// All eligible page indexes are already available or settled; proceed to
    /// page-index pruning and data fetch.
    Ready {
        base_selection: RowSelection,
        filters: Option<FilterRuntime>,
        run_ci_pruning: bool,
    },
}

/// Outcome of [`ParquetScan::prune_row_group_pages`].
#[expect(
    clippy::large_enum_variant,
    reason = "transient stack return value never stored in collections"
)]
pub(super) enum PagePruneStep {
    /// Page-index pruning proved zero rows survive in this row group.
    Skip(SkipReason),
    /// Surviving selection, remaining residual filters, validated filter
    /// `OffsetIndex`es, and optional partial-page mask for fetch planning.
    Keep {
        selection: RowSelection,
        filters: Option<FilterRuntime>,
        prevalidated_offset_indexes: Vec<(usize, ValidatedOffsetIndex)>,
        partial_selection: Option<RowSelection>,
    },
}

impl ParquetScan {
    /// Returns the range of file row numbers still covered by the scan plan,
    /// or `None` if the plan has no candidate rows.
    ///
    /// Call this before polling to bound the rows the scan might return.
    /// For example, selecting rows `2` and `9` gives `2..10`, including the gap.
    /// The bounds use the same zero-based positions as [`Rows::range`](crate::Rows::range),
    /// even if a virtual row number has an offset. Filters, the scan offset,
    /// and the limit can further reduce the result.
    ///
    /// During a scan, a row group waiting for I/O may still be in the plan.
    /// Once a group leaves the plan, its buffered rows no longer contribute
    /// to the range. Use [`Self::poll_batch`] to tell when the scan is done.
    ///
    /// This method performs no storage I/O. It uses row selections and
    /// virtual predicates even when physical statistics are disabled.
    /// With [`PruningOptions::row_group_stats`](crate::PruningOptions::row_group_stats) enabled,
    /// a lazy footer may also decode metadata for physical filter columns.
    /// If that fails, the group stays in the range. Polling reports the
    /// error if the scan reaches that group.
    ///
    /// # Errors
    ///
    /// Returns an error if the scan has failed, a required row count is
    /// invalid, or a row position or virtual value cannot be represented.
    pub fn planned_row_range(&self) -> Result<Option<Range<u64>>> {
        if matches!(self.active, ScanPhase::Failed(_)) {
            return Err(ParquetError::general("The read failed already"));
        }
        if self.plan.entries.is_empty() {
            return Ok(None);
        }

        // Handle active unpopped front row groups: `LoadingStatic` already
        // reserved its offset/limit budget, and `OnDemand` has already entered
        // window execution (potentially holding filter-evaluated windows
        // suspended on filter/payload I/O or buffered `ready_rows`), so it
        // must not be re-pruned against a later dynamic filter snapshot.
        let mut loading_static_front: Option<(usize, &RowSelection)> = None;
        let mut active_ondemand_front = false;
        let mut start_entry_idx = 0usize;
        let mut max_entries = self.plan.entries.len();

        match &self.active {
            ScanPhase::Reading(active) if !active.plan_popped => match &active.phase {
                FetchPhase::LoadingStatic {
                    limit_taken,
                    pending_selection,
                    ..
                } => {
                    if *limit_taken > 0 {
                        loading_static_front = Some((active.row_group, pending_selection));
                    }
                    start_entry_idx = 1;
                    if self.plan.budget.limit == Some(0) {
                        max_entries = 1;
                    }
                }
                FetchPhase::OnDemand => {
                    active_ondemand_front = true;
                    if self.plan.budget.limit == Some(0) {
                        if active.decoder.ready_rows() > 0 {
                            max_entries = 1;
                        } else {
                            return Ok(None);
                        }
                    }
                }
                _ => {
                    if self.plan.budget.limit == Some(0) {
                        return Ok(None);
                    }
                }
            },
            _ => {
                if self.plan.budget.limit == Some(0) {
                    return Ok(None);
                }
            }
        }

        let footer = self.file.footer_view();
        let cached_offsets = self.file.footer().row_index_offsets().ok();
        let mut fallback_offsets: Vec<u64> = Vec::new();
        let mut fallback_acc = 0u64;
        let mut fallback_prev_rows: Option<u64> = None;

        let mut file_offset_u64 = |rg: usize| -> Result<u64> {
            if let Some(cached) = cached_offsets {
                return Ok(cached[rg] as u64);
            }
            while fallback_offsets.len() <= rg {
                let rg_idx = fallback_offsets.len();
                if let Some(prev_rows) = fallback_prev_rows {
                    fallback_acc = fallback_acc.checked_add(prev_rows).ok_or_else(|| {
                        ParquetError::general_fmt(format_args!(
                            "Row group {rg_idx} cumulative row count overflows u64"
                        ))
                    })?;
                }
                let Some(rg_meta) = footer.get_row_group(rg_idx) else {
                    return Err(ParquetError::general_fmt(format_args!(
                        "The file has {} row groups, no row group {rg_idx}",
                        footer.num_row_groups()
                    )));
                };
                let raw_rows = rg_meta.num_rows();
                let rows_u64 = u64::try_from(raw_rows).map_err(|_| {
                    ParquetError::general_fmt(format_args!(
                        "Row group {rg_idx} has negative row count {raw_rows}"
                    ))
                })?;
                fallback_offsets.push(fallback_acc);
                fallback_prev_rows = Some(rows_u64);
            }
            Ok(fallback_offsets[rg])
        };

        let mut min_start: Option<u64> = None;
        let mut max_end = 0u64;
        let mut fold_bounds = |file_offset: u64, local: Range<usize>| -> Result<()> {
            let start = file_offset
                .checked_add(local.start as u64)
                .ok_or_else(|| ParquetError::general("Planned row range start overflows u64"))?;
            let end = file_offset
                .checked_add(local.end as u64)
                .ok_or_else(|| ParquetError::general("Planned row range end overflows u64"))?;
            min_start = Some(min_start.map_or(start, |cur| cur.min(start)));
            max_end = max_end.max(end);
            Ok(())
        };

        if let Some((rg, pending_sel)) = loading_static_front
            && let Some(local_bounds) = pending_sel.selected_bounds()
        {
            fold_bounds(file_offset_u64(rg)?, local_bounds)?;
        }

        let mut pre_matched = match &self.filter_plan {
            Some(plan) if plan.has_virtual_filters() => vec![false; plan.filters().len()],
            _ => Vec::new(),
        };

        for (entry_idx, entry) in self
            .plan
            .entries
            .iter()
            .take(max_entries)
            .enumerate()
            .skip(start_entry_idx)
        {
            if self.plan.skip_of(entry).is_some() {
                continue;
            }
            let rg = entry.row_group;
            let raw_rows = footer.row_group(rg).num_rows();
            let rg_rows = usize::try_from(raw_rows).map_err(|_| {
                ParquetError::general_fmt(format_args!("Row group {rg} has {raw_rows} rows"))
            })?;
            if rg_rows == 0 || entry.selection.selects_none() {
                continue;
            }

            let mut sel: Cow<'_, RowSelection> = Cow::Borrowed(&entry.selection);
            if !(entry_idx == 0 && active_ondemand_front)
                && entry.apply_filters
                && let Some(plan) = &self.filter_plan
            {
                let file_row_offset = match self.evaluate_virtual_rg_selection(
                    plan,
                    rg,
                    rg_rows,
                    &entry.selection,
                    &mut pre_matched,
                )? {
                    VirtualSelectionStep::Skip(_) => continue,
                    VirtualSelectionStep::Keep {
                        file_row_offset,
                        static_selection,
                        dynamic_selection,
                    } => {
                        if let Some(vs) =
                            intersect_opt_selection(static_selection, dynamic_selection)
                        {
                            sel = Cow::Owned(sel.intersect(&vs));
                        }
                        file_row_offset
                    }
                };

                let run_stats =
                    self.exec.pruning.row_group_stats && plan.has_physical_stats_filters();
                let run_expr_virtual = plan.has_compiled_exprs() && plan.has_virtual_filters();
                if run_stats || run_expr_virtual {
                    let mut local_chunks = RowGroupChunkCache::new();
                    if let Ok(pruned) = prune_row_group_with_context(
                        footer,
                        rg,
                        &mut local_chunks,
                        plan,
                        StatisticsTrustPolicy::SpecCompliant,
                        &pre_matched,
                        self.exec.pruning.row_group_stats,
                        Some((file_row_offset, rg_rows)),
                    ) && matches!(
                        pruned.outcome,
                        StatsPruneDecision::Excluded | StatsPruneDecision::DynamicExcluded
                    ) {
                        continue;
                    }
                }
            }

            let Some(local_bounds) = sel.selected_bounds() else {
                continue;
            };
            fold_bounds(file_offset_u64(rg)?, local_bounds)?;
        }

        Ok(min_start.map(|start| start..max_end))
    }

    /// Validates virtual filter coordinates for `rg` and evaluates zero-I/O
    /// static and dynamic virtual predicates against `base_selection`.
    ///
    /// When `plan.has_virtual_filters()` is true, resets `pre_matched` and
    /// marks every static `VirtualPred` folded into `static_selection`.
    /// Propagates coordinate validation errors so callers that need fatal
    /// validation (`planned_row_range`, `prune_rg_filters`) can use `?` while
    /// speculative lookahead (`append_future_bloom_targets`) can skip on `Err`.
    fn evaluate_virtual_rg_selection(
        &self,
        plan: &ScanFilterPlan,
        rg: usize,
        rg_rows: usize,
        base_selection: &RowSelection,
        pre_matched: &mut [bool],
    ) -> Result<VirtualSelectionStep> {
        let file_row_offset = self.validated_filter_row_coordinates(rg, base_selection)?;
        if plan.is_statically_false() {
            return Ok(VirtualSelectionStep::Skip(SkipReason::StatsPruned));
        }
        if !plan.has_virtual_filters() {
            return Ok(VirtualSelectionStep::Keep {
                file_row_offset,
                static_selection: None,
                dynamic_selection: None,
            });
        }
        pre_matched.fill(false);
        match prune_virtual_row_group(plan, rg, file_row_offset, rg_rows, pre_matched) {
            VirtualPruneOutcome::Excluded => {
                Ok(VirtualSelectionStep::Skip(SkipReason::StatsPruned))
            }
            VirtualPruneOutcome::DynamicExcluded => {
                Ok(VirtualSelectionStep::Skip(SkipReason::DynamicFilterPruned))
            }
            VirtualPruneOutcome::Keep {
                static_selection,
                dynamic_selection,
            } => {
                if let Some(s) = &static_selection
                    && !base_selection.intersects(s)
                {
                    return Ok(VirtualSelectionStep::Skip(SkipReason::StatsPruned));
                }
                if let Some(d) = &dynamic_selection {
                    let intersects = match &static_selection {
                        Some(s) => base_selection.intersects(&s.intersect(d)),
                        None => base_selection.intersects(d),
                    };
                    if !intersects {
                        return Ok(VirtualSelectionStep::Skip(SkipReason::DynamicFilterPruned));
                    }
                }
                Ok(VirtualSelectionStep::Keep {
                    file_row_offset,
                    static_selection,
                    dynamic_selection,
                })
            }
        }
    }

    /// Runs zero-I/O virtual selection and (when enabled) physical row-group
    /// statistics pruning for `planned`: returns [`RowGroupPruneOutcome::Keep`] when
    /// the row group survives or [`RowGroupPruneOutcome::Skip`] when pruned.
    pub(super) fn prune_rg_filters(
        &mut self,
        planned: &PlannedRowGroup,
        rg_rows: usize,
    ) -> Result<RowGroupPruneOutcome> {
        if !planned.apply_filters {
            return Ok(RowGroupPruneOutcome::Keep {
                filters: None,
                static_virtual_selection: None,
                dynamic_virtual_selection: None,
            });
        }
        let Some(plan) = &self.filter_plan else {
            return Ok(RowGroupPruneOutcome::Keep {
                filters: None,
                static_virtual_selection: None,
                dynamic_virtual_selection: None,
            });
        };
        let parquet = self.file.footer_view();
        let rg = planned.row_group;
        let mut pre_matched = if plan.has_virtual_filters() {
            vec![false; plan.filters().len()]
        } else {
            Vec::new()
        };
        let (file_row_offset, static_virtual_selection, dynamic_virtual_selection) = match self
            .evaluate_virtual_rg_selection(
                plan,
                rg,
                rg_rows,
                &planned.selection,
                &mut pre_matched,
            )? {
            VirtualSelectionStep::Skip(reason) => return Ok(RowGroupPruneOutcome::Skip(reason)),
            VirtualSelectionStep::Keep {
                file_row_offset,
                static_selection,
                dynamic_selection,
            } => (file_row_offset, static_selection, dynamic_selection),
        };
        let pruned = prune_row_group_with_context(
            parquet,
            rg,
            &mut self.rg_chunks,
            plan,
            StatisticsTrustPolicy::SpecCompliant,
            &pre_matched,
            self.exec.pruning.row_group_stats,
            Some((file_row_offset, rg_rows)),
        )?;
        match pruned.outcome {
            StatsPruneDecision::Excluded => Ok(RowGroupPruneOutcome::Skip(SkipReason::StatsPruned)),
            StatsPruneDecision::DynamicExcluded => {
                Ok(RowGroupPruneOutcome::Skip(SkipReason::DynamicFilterPruned))
            }
            StatsPruneDecision::AllMatched => Ok(RowGroupPruneOutcome::Keep {
                filters: None,
                static_virtual_selection,
                dynamic_virtual_selection,
            }),
            StatsPruneDecision::Partial => {
                let rt = FilterRuntime::new_with_exprs(
                    Arc::clone(plan),
                    pruned.matched_filters,
                    pruned.residual_exprs,
                    Arc::clone(&self.filter_bindings),
                    &self.columns,
                    parquet,
                    rg,
                    file_row_offset,
                    &mut self.rg_chunks,
                    &self.adaptive,
                )?;
                Ok(RowGroupPruneOutcome::Keep {
                    filters: Some(rt),
                    static_virtual_selection,
                    dynamic_virtual_selection,
                })
            }
        }
    }

    /// Moves any previously prefetched bloom filters for `row_group` out of
    /// `self.bloom_cache` into `by_leaf` without overwriting freshly read ones.
    pub(super) fn take_cached_blooms_for_rg(
        &mut self,
        row_group: usize,
        by_leaf: &mut HashMap<usize, par1_format::bloom_filter::Sbbf>,
    ) {
        let Some(cached) = self.bloom_cache.remove(&row_group) else {
            return;
        };
        for (leaf, sbbf) in cached {
            by_leaf.entry(leaf).or_insert(sbbf);
        }
        if self.bloom_cache.is_empty() && self.bloom_cache.capacity() > 0 {
            self.bloom_cache = HashMap::new();
        }
    }

    /// Appends single-round (`bloom_filter_length > 0`) bloom targets from
    /// upcoming surviving row groups when reading remotely without an active
    /// row limit, bounded by lookahead entry count, target count, and prefetch
    /// memory budget. Returns the number of upcoming plan entries inspected.
    fn append_future_bloom_targets(
        &self,
        front_rg: usize,
        plan: &ScanFilterPlan,
        targets: &mut Vec<(usize, usize)>,
    ) -> usize {
        let hints = self.effective_io_hints();
        let target_limit = hints.concurrency().min(MAX_BATCHED_BLOOM_TARGETS);
        if hints.in_memory()
            || target_limit <= 1
            || targets.len() >= target_limit
            || self.plan.budget.limit.is_some()
            || self.exec.prefetch_bytes == 0
            || plan.is_statically_false()
        {
            return 0;
        }
        let parquet = self.file.footer_view();
        let bloom_budget = self.exec.prefetch_bytes.min(MAX_BATCHED_BLOOM_BYTES);
        let mut est_bytes: u64 = targets
            .iter()
            .filter_map(|&(rg, leaf)| {
                self.rg_chunks
                    .get_cached(rg, leaf)
                    .or_else(|| parquet.try_column(rg, leaf).ok())?
                    .bloom_filter_length()
            })
            .filter_map(|len| u64::try_from(len).ok())
            .fold(0, u64::saturating_add);
        let mut pre_matched = vec![false; plan.filters().len()];
        let mut inspected = 0usize;
        for future in self
            .plan
            .entries
            .iter()
            .skip(1)
            .take(MAX_BLOOM_LOOKAHEAD_ROW_GROUPS)
        {
            if targets.len() >= target_limit {
                break;
            }
            inspected += 1;
            let rg = future.row_group;
            if rg == front_rg
                || !future.apply_filters
                || self.plan.skip_of(future).is_some()
                || future.selection.selects_none()
            {
                continue;
            }
            let Some(rg_meta) = parquet.get_row_group(rg) else {
                continue;
            };
            let rg_rows = usize::try_from(rg_meta.num_rows()).unwrap_or(0);
            if rg_rows == 0 {
                continue;
            }
            let Ok(VirtualSelectionStep::Keep {
                file_row_offset, ..
            }) = self.evaluate_virtual_rg_selection(
                plan,
                rg,
                rg_rows,
                &future.selection,
                &mut pre_matched,
            )
            else {
                continue;
            };
            let mut future_chunks = RowGroupChunkCache::new();
            let Ok(pruned) = prune_row_group_with_context(
                parquet,
                rg,
                &mut future_chunks,
                plan,
                StatisticsTrustPolicy::SpecCompliant,
                &pre_matched,
                self.exec.pruning.row_group_stats,
                Some((file_row_offset, rg_rows)),
            ) else {
                continue;
            };
            if pruned.outcome != StatsPruneDecision::Partial {
                continue;
            }
            let Ok(leaves) = bloom_probe_targets_with_exprs(
                parquet,
                rg,
                &mut future_chunks,
                plan,
                &pruned.matched_filters,
                &pruned.residual_exprs,
                StatisticsTrustPolicy::SpecCompliant,
                self.exec.pruning.row_group_stats,
            ) else {
                continue;
            };
            for leaf in leaves {
                if self
                    .bloom_cache
                    .get(&rg)
                    .is_some_and(|m| m.contains_key(&leaf))
                    || targets.contains(&(rg, leaf))
                {
                    continue;
                }
                // Only batch future bloom filters with an explicit length so
                // two-round legacy probes cannot delay advancing `front_rg`.
                let Some(len) = future_chunks
                    .get_or_decode(parquet, rg, leaf)
                    .ok()
                    .and_then(|c| c.bloom_filter_length())
                    .and_then(|l| u64::try_from(l).ok())
                    .filter(|&l| l > 0)
                else {
                    continue;
                };
                if targets.len() >= target_limit || est_bytes.saturating_add(len) > bloom_budget {
                    return inspected;
                }
                est_bytes = est_bytes.saturating_add(len);
                targets.push((rg, leaf));
            }
        }
        inspected
    }

    /// Runs whole-SBBF bloom pruning from cache when all targets are already
    /// cached, or queues a batched [`BloomFilterLoader`] stage when remote or
    /// local reads are needed.
    pub(super) fn try_start_bloom_stage(
        &mut self,
        plan_idx: usize,
        row_group: usize,
        base_selection: RowSelection,
        mut filters: Option<FilterRuntime>,
    ) -> Result<BloomStartOutcome> {
        if self.exec.pruning.bloom_filters
            && let Some(rt) = &filters
        {
            let parquet = self.file.footer_view();
            let bloom_leaves = bloom_probe_targets_with_exprs(
                parquet,
                row_group,
                &mut self.rg_chunks,
                &rt.plan.scan_plan,
                &rt.plan.skip_filter,
                &rt.plan.residual_exprs,
                StatisticsTrustPolicy::SpecCompliant,
                self.exec.pruning.row_group_stats,
            )?;
            if !bloom_leaves.is_empty() {
                let mut targets: Vec<(usize, usize)> = bloom_leaves
                    .into_iter()
                    .filter(|leaf| {
                        !self
                            .bloom_cache
                            .get(&row_group)
                            .is_some_and(|m| m.contains_key(leaf))
                    })
                    .map(|leaf| (row_group, leaf))
                    .collect();
                if targets.is_empty() {
                    let mut filters = filters.take().expect("bloom targets come from filters");
                    let mut by_leaf = HashMap::new();
                    self.take_cached_blooms_for_rg(row_group, &mut by_leaf);
                    return Ok(
                        match self.finish_bloom_probe(row_group, &mut filters, &by_leaf)? {
                            BloomFinish::Skip(reason) => BloomStartOutcome::Skip(reason),
                            BloomFinish::Keep { all_matched } => BloomStartOutcome::Continue {
                                base_selection,
                                filters: (!all_matched).then_some(filters),
                            },
                        },
                    );
                }
                let inspected =
                    self.append_future_bloom_targets(row_group, &rt.plan.scan_plan, &mut targets);
                #[cfg(test)]
                {
                    self.last_bloom_lookahead_inspected = inspected;
                    self.total_bloom_lookahead_inspected += inspected;
                }
                #[cfg(not(test))]
                let _ = inspected;
                let mut loader =
                    BloomFilterLoader::new_with_cache(&self.file, &targets, Some(&self.rg_chunks))?;
                let mut reqs = Vec::new();
                loader.drain_requests(&mut reqs);
                if !reqs.is_empty() {
                    let filters = filters.take().expect("bloom targets come from filters");
                    self.tracker.push_forwarded_with_intent(
                        ReqKey::Bloom { plan_idx },
                        reqs,
                        |req| bloom_request_intent(row_group, req),
                    );
                    self.active = ScanPhase::Bloom(BloomStage {
                        plan_idx,
                        row_group,
                        base_selection,
                        filters,
                        loader,
                    });
                    return Ok(BloomStartOutcome::NeedIo);
                }
            }
        }
        Ok(BloomStartOutcome::Continue {
            base_selection,
            filters,
        })
    }

    /// Evaluates loaded bloom filters for `row_group`, updating per-RG
    /// specialized expression plans when Bloom misses narrow or prove active
    /// `FilterExpr` branches.
    pub(super) fn finish_bloom_probe(
        &mut self,
        row_group: usize,
        filters: &mut FilterRuntime,
        by_leaf: &HashMap<usize, par1_format::bloom_filter::Sbbf>,
    ) -> Result<BloomFinish> {
        let rg_rows = self.row_count(row_group)?;
        let parquet = self.file.footer_view();
        match probe_bloom_with_exprs(
            parquet,
            row_group,
            &mut self.rg_chunks,
            &filters.plan.scan_plan,
            &filters.plan.skip_filter,
            &filters.plan.residual_exprs,
            by_leaf,
            StatisticsTrustPolicy::SpecCompliant,
            self.exec.pruning.row_group_stats,
            Some((filters.file_row_offset(), rg_rows)),
        )? {
            BloomPruneOutcome::Excluded => Ok(BloomFinish::Skip(SkipReason::BloomPruned)),
            BloomPruneOutcome::DynamicExcluded => {
                Ok(BloomFinish::Skip(SkipReason::DynamicFilterPruned))
            }
            BloomPruneOutcome::Keep {
                matched_ids,
                updated_residuals,
            } => {
                let all_matched = if !matched_ids.is_empty() || !updated_residuals.is_empty() {
                    filters.apply_bloom_updates(
                        &matched_ids,
                        updated_residuals,
                        &self.columns,
                        parquet,
                        row_group,
                        &mut self.rg_chunks,
                        &self.adaptive,
                    )?
                } else {
                    false
                };
                Ok(BloomFinish::Keep { all_matched })
            }
        }
    }

    /// Consults already-loaded page indexes on
    /// [`ParquetFile::page_index`](crate::ParquetFile::page_index) and
    /// `self.lazy_page_index` per `(row_group, leaf, PageIndexKind)` key,
    /// requesting only missing keys that the footer records and this reader
    /// has not already settled.
    pub(super) fn try_start_page_index_stage(
        &mut self,
        plan_idx: usize,
        row_group: usize,
        base_selection: RowSelection,
        filters: Option<FilterRuntime>,
    ) -> Result<PageIndexLoadOutcome> {
        let run_ci_pruning = self.exec.pruning.page_index && filters.is_some();
        let has_residual_filters = filters.is_some();
        let output_columns = self.output_plan.physical_columns();
        let all_leaves = active_rg_leaves(&self.columns, output_columns, filters.as_ref());
        let ci_leaves = if run_ci_pruning {
            filters
                .as_ref()
                .map_or_else(Vec::new, active_column_index_leaves)
        } else {
            Vec::new()
        };

        let hints = self.effective_io_hints();
        let partial_selection = !base_selection.selects_all();
        let wants_filter_first_oi = has_residual_filters
            && match self.exec.fetch_policy {
                FetchPolicy::FilterFirst => true,
                FetchPolicy::Adaptive => !hints.in_memory(),
                FetchPolicy::Eager => false,
            };
        let need_oi = !ci_leaves.is_empty() || partial_selection || wants_filter_first_oi;

        let attached = self.file.page_index();
        let footer = self.file.footer();
        let has_rg = row_group < footer.num_row_groups();
        let mut targets = Vec::new();
        if has_rg {
            for leaf in ci_leaves {
                let loaded = attached.is_some_and(|p| p.column_index(row_group, leaf).is_some())
                    || self
                        .lazy_page_index
                        .has_entry(row_group, leaf, PageIndexKind::Column);
                if !loaded
                    && !self
                        .lazy_page_index
                        .has_attempted(row_group, leaf, PageIndexKind::Column)
                {
                    targets.push((row_group, leaf, PageIndexKind::Column));
                }
            }
            if need_oi {
                for leaf in all_leaves {
                    let loaded = attached
                        .is_some_and(|p| p.offset_index(row_group, leaf).is_some())
                        || self
                            .lazy_page_index
                            .has_entry(row_group, leaf, PageIndexKind::Offset);
                    if !loaded
                        && !self.lazy_page_index.has_attempted(
                            row_group,
                            leaf,
                            PageIndexKind::Offset,
                        )
                    {
                        targets.push((row_group, leaf, PageIndexKind::Offset));
                    }
                }
            }
        }

        if !targets.is_empty() {
            let mut loader = PageIndexLoader::new_with_cache(
                &self.file,
                &targets,
                IndexErrorPolicy::SkipInvalid,
                Some(&self.rg_chunks),
                true,
            )?;
            #[cfg(test)]
            {
                self.total_page_index_location_scans += loader.location_scans();
            }
            if loader.has_pending() {
                let mut reqs = Vec::new();
                loader.drain_requests(&mut reqs);
                if !reqs.is_empty() {
                    self.tracker
                        .push_forwarded(ReqKey::PageIndex { plan_idx }, reqs);
                    self.active = ScanPhase::PageIndex(PageIndexStage {
                        plan_idx,
                        row_group,
                        base_selection,
                        filters,
                        loader,
                        targets,
                        run_ci_pruning,
                    });
                    return Ok(PageIndexLoadOutcome::NeedIo);
                }
            }
            // No pending I/O (all candidate indexes were absent or skipped as
            // invalid): mark them attempted now so repeated row groups or
            // cancel/resume do not re-scan them.
            self.lazy_page_index.record_attempted(targets);
        }

        Ok(PageIndexLoadOutcome::Ready {
            base_selection,
            filters,
            run_ci_pruning,
        })
    }

    /// Evaluates loaded column and offset page indexes against active filters
    /// for `row_group`, returning [`PagePruneStep::Skip`] if every row is
    /// excluded or [`PagePruneStep::Keep`] with the refined selection and
    /// validated `OffsetIndex`es.
    pub(super) fn prune_row_group_pages(
        &mut self,
        row_group: usize,
        mut selection: RowSelection,
        static_selection: Option<&RowSelection>,
        mut filters: Option<FilterRuntime>,
        run_ci_pruning: bool,
    ) -> Result<PagePruneStep> {
        let (prevalidated_offset_indexes, partial_selection) =
            if run_ci_pruning && let Some(rt) = &filters {
                let merged = MergedPageIndex::new(
                    self.file.page_index().map(Arc::as_ref),
                    self.lazy_page_index
                        .has_any_index()
                        .then_some(&self.lazy_page_index as &dyn PageIndexProvider),
                );
                if merged.is_empty() {
                    (Vec::new(), None)
                } else {
                    let rg_rows = self.row_count(row_group)?;
                    let pruned = prune_pages_with_static_selection(
                        &self.file,
                        &merged,
                        row_group,
                        &mut self.rg_chunks,
                        &rt.plan.scan_plan,
                        &rt.plan.skip_filter,
                        &rt.plan.residual_exprs,
                        Some(&selection),
                        static_selection,
                        Some((rt.file_row_offset(), rg_rows)),
                        self.pad_chunks,
                    )?;
                    match pruned.outcome {
                        PagePruneDecision::Unchanged => {}
                        PagePruneDecision::AllExcluded { by_dynamic } => {
                            self.metrics.pages_skipped = self
                                .metrics
                                .pages_skipped
                                .saturating_add(pruned.validated_page_count());
                            self.metrics.page_index_pages_pruned = self
                                .metrics
                                .page_index_pages_pruned
                                .saturating_add(pruned.pages_evaluated);
                            let reason = if by_dynamic {
                                SkipReason::DynamicFilterPruned
                            } else {
                                SkipReason::PageIndexPruned
                            };
                            return Ok(PagePruneStep::Skip(reason));
                        }
                        PagePruneDecision::Selection {
                            selection: pruned_sel,
                            ..
                        } => {
                            self.metrics.page_index_pages_pruned = self
                                .metrics
                                .page_index_pages_pruned
                                .saturating_add(pruned.pages_pruned);
                            self.metrics.page_index_pages_matched =
                                self.metrics.page_index_pages_matched.saturating_add(
                                    pruned.pages_evaluated.saturating_sub(pruned.pages_pruned),
                                );
                            selection = pruned_sel;
                            if pruned
                                .partial_selection
                                .as_ref()
                                .is_some_and(RowSelection::selects_none)
                            {
                                filters = None;
                            } else if (!pruned.matched_expr_ids.is_empty()
                                || !pruned.interval_residuals.is_empty())
                                && let Some(rt) = filters.as_mut()
                                && rt.apply_page_index_updates(
                                    &pruned.matched_expr_ids,
                                    pruned.interval_residuals,
                                    &self.columns,
                                    self.file.footer_view(),
                                    row_group,
                                    &mut self.rg_chunks,
                                    &self.adaptive,
                                )?
                            {
                                filters = None;
                            }
                        }
                    }
                    (pruned.validated_offset_indexes, pruned.partial_selection)
                }
            } else {
                (Vec::new(), None)
            };

        Ok(PagePruneStep::Keep {
            selection,
            filters,
            prevalidated_offset_indexes,
            partial_selection,
        })
    }
}

fn intersect_opt_selection(
    a: Option<RowSelection>,
    b: Option<RowSelection>,
) -> Option<RowSelection> {
    match (a, b) {
        (None, other) | (other, None) => other,
        (Some(a), Some(b)) => Some(a.intersect(&b)),
    }
}
