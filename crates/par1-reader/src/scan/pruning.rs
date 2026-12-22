//! Zero-I/O virtual-column pruning, row-group statistics pruning, Split Block
//! Bloom Filter lookahead and probing, lazy page-index loading, and page-level
//! pruning for [`ParquetScan`].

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
use crate::filter::compile::FilterPlan;
use crate::metadata::{BloomFilterLoader, PageIndexLoader};
use crate::pruning::StatisticsTrustPolicy;
use crate::pruning::bloom::{BloomPruningResult, bloom_probe_targets, probe_bloom};
use crate::pruning::page_index::{PageIndexPruning, prune_pages_with_static_selection};
use crate::pruning::stats::{RowGroupStatsOutcome, prune_row_group_with_matched};
use crate::pruning::virtual_cols::{VirtualRgOutcome, prune_virtual_row_group};
use crate::selection::{RowSelection, SelectionRepr};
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
pub(super) enum RgFilterPrune {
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
pub(super) enum PagePruneOutcome {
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
    /// Returns a conservative zero-I/O bounding span `[min_start, max_end)` in
    /// 0-based file-global row coordinates covering all remaining unstarted row
    /// groups in the scan plan that survive [`Rows`](crate::Rows) selection,
    /// zero-I/O virtual-column pruning, and (when
    /// [`PruningOptions::row_group_stats`](crate::PruningOptions::row_group_stats)
    /// is enabled) physical row-group statistics pruning, or `Ok(None)` when
    /// zero remaining rows can be emitted.
    ///
    /// Coordinates are always 0-based file-global row indices (`0..file_rows`)
    /// matching [`Rows::range`](crate::Rows::range), unaffected by any
    /// [`VirtualColumn::RowNumber`](crate::VirtualColumn::RowNumber) offset.
    /// The returned range is a single contiguous envelope spanning the earliest
    /// surviving planned row to one past the latest surviving planned row
    /// across remaining unstarted row groups (so gaps between surviving row
    /// groups or sparse selections are included within `[min_start, max_end)`).
    ///
    /// Zero-I/O virtual-column pruning (static virtual predicates and dynamic
    /// virtual snapshots) and static contradiction folding apply regardless of
    /// [`PruningOptions::row_group_stats`](crate::PruningOptions::row_group_stats),
    /// while physical column-chunk statistics pruning requires
    /// `row_group_stats == true`.
    ///
    /// Performs strictly zero storage I/O. Under
    /// [`FooterMode::Lazy`](crate::FooterMode::Lazy), scans with no physical
    /// statistics filters (for example [`Rows`](crate::Rows) and/or virtual
    /// filters only) or with `row_group_stats == false` decode zero column
    /// chunks while still narrowing the span via virtual-column predicates;
    /// physical statistics filters decode only filter-column chunks for entries
    /// surviving virtual pruning. If decoding a physical column chunk fails
    /// while evaluating a later row group, that row group is conservatively
    /// treated as surviving so limited scans do not fail prematurely;
    /// [`Self::poll_batch`] surfaces the error if that row group is reached.
    ///
    /// The returned span is a sound superset of all remaining unstarted planned
    /// rows: non-zero `OFFSET`/`LIMIT`, Bloom filters, page indexes, and
    /// row-level filters may further narrow emitted rows. Fails with
    /// [`ParquetErrorKind::General`](par1_format::errors::ParquetErrorKind::General)
    /// if the scan has already failed, if a planned row group has a negative
    /// row count, if cumulative row counts overflow `u64`, or if active
    /// virtual-column filter coordinates cannot be resolved or overflow `i64`.
    pub fn planned_row_range(&self) -> Result<Option<Range<u64>>> {
        if matches!(self.active, ScanPhase::Failed(_)) {
            return Err(ParquetError::general("The read failed already"));
        }
        if self.plan.entries.is_empty() {
            return Ok(None);
        }

        // Handle unemitted active front row groups whose `budget.limit` was
        // already decremented while `entries.front()` is still unpopped.
        let mut loading_static_front: Option<(usize, &RowSelection)> = None;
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
                FetchPhase::OnDemand if self.plan.budget.limit == Some(0) => {
                    if active.decoder.ready_rows() > 0 {
                        max_entries = 1;
                    } else {
                        return Ok(None);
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

        let mut max_rg: Option<usize> = loading_static_front.map(|(rg, _)| rg);
        for entry in self
            .plan
            .entries
            .iter()
            .take(max_entries)
            .skip(start_entry_idx)
        {
            if self.plan.skip_of(entry).is_some() {
                continue;
            }
            max_rg = Some(max_rg.map_or(entry.row_group, |cur| cur.max(entry.row_group)));
        }
        let Some(max_rg) = max_rg else {
            return Ok(None);
        };

        let footer = self.file.footer_view();
        let cached_offsets = self.file.footer().row_index_offsets().ok();
        let fallback_offsets = if cached_offsets.is_none() {
            let mut offsets = Vec::with_capacity(max_rg + 1);
            let mut acc = 0u64;
            for rg_idx in 0..=max_rg {
                let Some(rg) = footer.get_row_group(rg_idx) else {
                    return Err(ParquetError::general_fmt(format_args!(
                        "The file has {} row groups, no row group {rg_idx}",
                        footer.num_row_groups()
                    )));
                };
                let raw_rows = rg.num_rows();
                let rows_u64 = u64::try_from(raw_rows).map_err(|_| {
                    ParquetError::general_fmt(format_args!(
                        "Row group {rg_idx} has negative row count {raw_rows}"
                    ))
                })?;
                offsets.push(acc);
                acc = acc.checked_add(rows_u64).ok_or_else(|| {
                    ParquetError::general_fmt(format_args!(
                        "Row group {rg_idx} cumulative row count overflows u64"
                    ))
                })?;
            }
            Some(offsets)
        } else {
            None
        };

        let file_offset_u64 = |rg: usize| -> u64 {
            if let Some(cached) = cached_offsets {
                cached[rg] as u64
            } else {
                fallback_offsets.as_ref().expect("fallback offsets built")[rg]
            }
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
            fold_bounds(file_offset_u64(rg), local_bounds)?;
        }

        let mut pre_matched = match &self.filter_plan {
            Some(plan) if plan.has_virtual_filters() => vec![false; plan.filters().len()],
            _ => Vec::new(),
        };

        for entry in self
            .plan
            .entries
            .iter()
            .take(max_entries)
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
            if entry.apply_filters
                && let Some(plan) = &self.filter_plan
            {
                match self.evaluate_virtual_rg_selection(
                    plan,
                    rg,
                    rg_rows,
                    &entry.selection,
                    &mut pre_matched,
                )? {
                    VirtualSelectionStep::Skip(_) => continue,
                    VirtualSelectionStep::Keep {
                        static_selection,
                        dynamic_selection,
                        ..
                    } => {
                        if let Some(vs) =
                            intersect_opt_selection(static_selection, dynamic_selection)
                        {
                            let narrowed = sel.intersect(&vs);
                            if narrowed.selects_none() {
                                continue;
                            }
                            sel = Cow::Owned(narrowed);
                        }
                    }
                }

                if self.exec.pruning.row_group_stats && plan.has_physical_stats_filters() {
                    let mut local_chunks = RowGroupChunkCache::new();
                    if let Ok(pruned) = prune_row_group_with_matched(
                        footer,
                        rg,
                        &mut local_chunks,
                        plan,
                        StatisticsTrustPolicy::SpecCompliant,
                        &pre_matched,
                    ) && matches!(
                        pruned.outcome,
                        RowGroupStatsOutcome::Excluded | RowGroupStatsOutcome::DynamicExcluded
                    ) {
                        continue;
                    }
                }
            }

            let Some(local_bounds) = sel.selected_bounds() else {
                continue;
            };
            fold_bounds(file_offset_u64(rg), local_bounds)?;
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
        plan: &FilterPlan,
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
            VirtualRgOutcome::Excluded => Ok(VirtualSelectionStep::Skip(SkipReason::StatsPruned)),
            VirtualRgOutcome::DynamicExcluded => {
                Ok(VirtualSelectionStep::Skip(SkipReason::DynamicFilterPruned))
            }
            VirtualRgOutcome::Keep {
                static_selection,
                dynamic_selection,
            } => {
                if let Some(s) = &static_selection
                    && !base_selection.intersects(s)
                {
                    if is_empty_unverified_bitmap(base_selection) {
                        return Ok(VirtualSelectionStep::Skip(SkipReason::Empty));
                    }
                    return Ok(VirtualSelectionStep::Skip(SkipReason::StatsPruned));
                }
                if let Some(d) = &dynamic_selection {
                    let intersects = match &static_selection {
                        Some(s) => base_selection.intersects(&s.intersect(d)),
                        None => base_selection.intersects(d),
                    };
                    if !intersects {
                        if is_empty_unverified_bitmap(base_selection) {
                            return Ok(VirtualSelectionStep::Skip(SkipReason::Empty));
                        }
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
    /// statistics pruning for `planned`: returns [`RgFilterPrune::Keep`] when
    /// the row group survives or [`RgFilterPrune::Skip`] when pruned.
    pub(super) fn prune_rg_filters(
        &mut self,
        planned: &PlannedRowGroup,
        rg_rows: usize,
    ) -> Result<RgFilterPrune> {
        if !planned.apply_filters {
            return Ok(RgFilterPrune::Keep {
                filters: None,
                static_virtual_selection: None,
                dynamic_virtual_selection: None,
            });
        }
        let Some(plan) = &self.filter_plan else {
            return Ok(RgFilterPrune::Keep {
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
            VirtualSelectionStep::Skip(reason) => return Ok(RgFilterPrune::Skip(reason)),
            VirtualSelectionStep::Keep {
                file_row_offset,
                static_selection,
                dynamic_selection,
            } => (file_row_offset, static_selection, dynamic_selection),
        };
        if !self.exec.pruning.row_group_stats {
            if pre_matched.len() == plan.filters().len() && pre_matched.iter().all(|&m| m) {
                return Ok(RgFilterPrune::Keep {
                    filters: None,
                    static_virtual_selection,
                    dynamic_virtual_selection,
                });
            }
            let skip_filter = if pre_matched.len() == plan.filters().len() {
                pre_matched
            } else {
                vec![false; plan.filters().len()]
            };
            let rt = FilterRuntime::new(
                Arc::clone(plan),
                skip_filter,
                Arc::clone(&self.filter_bindings),
                parquet,
                rg,
                file_row_offset,
                &mut self.rg_chunks,
                &self.adaptive,
            )?;
            return Ok(RgFilterPrune::Keep {
                filters: Some(rt),
                static_virtual_selection,
                dynamic_virtual_selection,
            });
        }

        let pruned = prune_row_group_with_matched(
            parquet,
            rg,
            &mut self.rg_chunks,
            plan,
            StatisticsTrustPolicy::SpecCompliant,
            &pre_matched,
        )?;
        match pruned.outcome {
            RowGroupStatsOutcome::Excluded => Ok(RgFilterPrune::Skip(SkipReason::StatsPruned)),
            RowGroupStatsOutcome::DynamicExcluded => {
                Ok(RgFilterPrune::Skip(SkipReason::DynamicFilterPruned))
            }
            RowGroupStatsOutcome::AllMatched => Ok(RgFilterPrune::Keep {
                filters: None,
                static_virtual_selection,
                dynamic_virtual_selection,
            }),
            RowGroupStatsOutcome::Partial => {
                let rt = FilterRuntime::new(
                    Arc::clone(plan),
                    pruned.matched_filters,
                    Arc::clone(&self.filter_bindings),
                    parquet,
                    rg,
                    file_row_offset,
                    &mut self.rg_chunks,
                    &self.adaptive,
                )?;
                Ok(RgFilterPrune::Keep {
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
        plan: &FilterPlan,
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
            let Ok(VirtualSelectionStep::Keep { .. }) = self.evaluate_virtual_rg_selection(
                plan,
                rg,
                rg_rows,
                &future.selection,
                &mut pre_matched,
            ) else {
                continue;
            };
            let mut future_chunks = RowGroupChunkCache::new();
            let matched_storage;
            let skip_filter: &[bool] = if self.exec.pruning.row_group_stats {
                let Ok(pruned) = prune_row_group_with_matched(
                    parquet,
                    rg,
                    &mut future_chunks,
                    plan,
                    StatisticsTrustPolicy::SpecCompliant,
                    &pre_matched,
                ) else {
                    continue;
                };
                if pruned.outcome != RowGroupStatsOutcome::Partial {
                    continue;
                }
                matched_storage = pruned.matched_filters;
                &matched_storage
            } else {
                &pre_matched
            };
            let Ok(leaves) = bloom_probe_targets(
                parquet,
                rg,
                &mut future_chunks,
                plan,
                skip_filter,
                StatisticsTrustPolicy::SpecCompliant,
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
            let bloom_leaves = bloom_probe_targets(
                parquet,
                row_group,
                &mut self.rg_chunks,
                &rt.chain.plan,
                &rt.chain.skip_filter,
                StatisticsTrustPolicy::SpecCompliant,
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
                    let filters = filters.take().expect("bloom targets come from filters");
                    let mut by_leaf = HashMap::new();
                    self.take_cached_blooms_for_rg(row_group, &mut by_leaf);
                    return Ok(
                        match self.finish_bloom_probe(row_group, &filters, &by_leaf)? {
                            Some(reason) => BloomStartOutcome::Skip(reason),
                            None => BloomStartOutcome::Continue {
                                base_selection,
                                filters: Some(filters),
                            },
                        },
                    );
                }
                let inspected =
                    self.append_future_bloom_targets(row_group, &rt.chain.plan, &mut targets);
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

    /// Evaluates loaded bloom filters for `row_group`, returning `Some(reason)`
    /// when pruned or `None` when the row group survives.
    pub(super) fn finish_bloom_probe(
        &mut self,
        row_group: usize,
        filters: &FilterRuntime,
        by_leaf: &HashMap<usize, par1_format::bloom_filter::Sbbf>,
    ) -> Result<Option<SkipReason>> {
        let parquet = self.file.footer_view();
        match probe_bloom(
            parquet,
            row_group,
            &mut self.rg_chunks,
            &filters.chain.plan,
            &filters.chain.skip_filter,
            by_leaf,
            StatisticsTrustPolicy::SpecCompliant,
        )? {
            BloomPruningResult::Excluded => Ok(Some(SkipReason::BloomPruned)),
            BloomPruningResult::DynamicExcluded => Ok(Some(SkipReason::DynamicFilterPruned)),
            BloomPruningResult::Keep => Ok(None),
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
        let all_leaves = active_rg_leaves(&self.columns, output_columns, has_residual_filters);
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
                FetchPolicy::RowGroup => false,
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
    /// for `row_group`, returning [`PagePruneOutcome::Skip`] if every row is
    /// excluded or [`PagePruneOutcome::Keep`] with the refined selection and
    /// validated `OffsetIndex`es.
    pub(super) fn prune_row_group_pages(
        &mut self,
        row_group: usize,
        mut selection: RowSelection,
        static_selection: Option<&RowSelection>,
        mut filters: Option<FilterRuntime>,
        run_ci_pruning: bool,
    ) -> Result<PagePruneOutcome> {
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
                    let pruned = prune_pages_with_static_selection(
                        &self.file,
                        &merged,
                        row_group,
                        &mut self.rg_chunks,
                        &rt.chain.plan,
                        &rt.chain.skip_filter,
                        Some(&selection),
                        static_selection,
                        self.pad_chunks,
                    )?;
                    match pruned.outcome {
                        PageIndexPruning::Unchanged => {}
                        PageIndexPruning::AllExcluded { by_dynamic } => {
                            self.metrics.pages_skipped = self
                                .metrics
                                .pages_skipped
                                .saturating_add(pruned.validated_page_count());
                            let reason = if by_dynamic {
                                SkipReason::DynamicFilterPruned
                            } else {
                                SkipReason::PageIndexPruned
                            };
                            return Ok(PagePruneOutcome::Skip(reason));
                        }
                        PageIndexPruning::Selection {
                            selection: pruned_sel,
                            ..
                        } => {
                            selection = pruned_sel;
                            if pruned
                                .partial_selection
                                .as_ref()
                                .is_some_and(RowSelection::selects_none)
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

        Ok(PagePruneOutcome::Keep {
            selection,
            filters,
            prevalidated_offset_indexes,
            partial_selection,
        })
    }
}

fn is_empty_unverified_bitmap(selection: &RowSelection) -> bool {
    matches!(
        selection.repr(),
        SelectionRepr::Bitmap(bits) if bits.known_set_count().is_none()
    ) && selection.selects_none()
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
