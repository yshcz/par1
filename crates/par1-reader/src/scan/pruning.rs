//! Row-group statistics pruning, Split Block Bloom Filter lookahead and
//! probing, lazy page-index loading, and page-level pruning for
//! [`ParquetScan`].

use std::collections::HashMap;
use std::sync::Arc;

use par1_format::errors::Result;

use super::metrics::SkipReason;
use super::plan::{PlannedRowGroup, active_column_index_leaves, active_rg_leaves};
use super::requests::ReqKey;
use super::row_group::{BloomStage, PageIndexStage, ScanPhase};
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
use crate::pruning::page_index::{PageIndexPruning, prune_pages};
use crate::pruning::stats::{RowGroupStatsOutcome, prune_row_group};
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

/// Outcome of row-group statistics pruning before entering bloom / page-index
/// stages.
#[expect(
    clippy::large_enum_variant,
    reason = "transient stack return value never stored in collections"
)]
pub(super) enum RgFilterPrune {
    Keep(Option<FilterRuntime>),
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
    /// Runs row-group statistics pruning for `planned`: returns
    /// [`RgFilterPrune::Keep`] when the row group survives or
    /// [`RgFilterPrune::Skip`] when pruned.
    pub(super) fn prune_rg_filters(&mut self, planned: &PlannedRowGroup) -> Result<RgFilterPrune> {
        if !planned.apply_filters {
            return Ok(RgFilterPrune::Keep(None));
        }
        let Some(plan) = &self.filter_plan else {
            return Ok(RgFilterPrune::Keep(None));
        };
        if plan.is_statically_false() {
            return Ok(RgFilterPrune::Skip(SkipReason::StatsPruned));
        }
        let parquet = self.file.footer_view();
        let rg = planned.row_group;
        if !self.exec.pruning.row_group_stats {
            let rt = FilterRuntime::new(
                Arc::clone(plan),
                vec![false; plan.filters().len()],
                Arc::clone(&self.filter_bindings),
                parquet,
                rg,
                &mut self.rg_chunks,
                &self.adaptive,
            )?;
            return Ok(RgFilterPrune::Keep(Some(rt)));
        }
        let pruned = prune_row_group(
            parquet,
            rg,
            &mut self.rg_chunks,
            plan,
            StatisticsTrustPolicy::SpecCompliant,
        )?;
        match pruned.outcome {
            RowGroupStatsOutcome::Excluded => Ok(RgFilterPrune::Skip(SkipReason::StatsPruned)),
            RowGroupStatsOutcome::DynamicExcluded => {
                Ok(RgFilterPrune::Skip(SkipReason::DynamicFilterPruned))
            }
            RowGroupStatsOutcome::AllMatched => Ok(RgFilterPrune::Keep(None)),
            RowGroupStatsOutcome::Partial => {
                let rt = FilterRuntime::new(
                    Arc::clone(plan),
                    pruned.matched_filters,
                    Arc::clone(&self.filter_bindings),
                    parquet,
                    rg,
                    &mut self.rg_chunks,
                    &self.adaptive,
                )?;
                Ok(RgFilterPrune::Keep(Some(rt)))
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
    /// upcoming stats-surviving row groups when reading remotely without an
    /// active row limit, bounded by lookahead entry count, target count, and
    /// prefetch memory budget. Returns the number of upcoming plan entries
    /// inspected.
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
        let no_skips = vec![false; plan.filters().len()];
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
            if rg_meta.num_rows() <= 0 {
                continue;
            }
            let mut future_chunks = RowGroupChunkCache::new();
            let matched_storage;
            let skip_filter: &[bool] = if self.exec.pruning.row_group_stats {
                let Ok(pruned) = prune_row_group(
                    parquet,
                    rg,
                    &mut future_chunks,
                    plan,
                    StatisticsTrustPolicy::SpecCompliant,
                ) else {
                    continue;
                };
                if pruned.outcome != RowGroupStatsOutcome::Partial {
                    continue;
                }
                matched_storage = pruned.matched_filters;
                &matched_storage
            } else {
                &no_skips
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
                    let pruned = prune_pages(
                        &self.file,
                        &merged,
                        row_group,
                        &mut self.rg_chunks,
                        &rt.chain.plan,
                        &rt.chain.skip_filter,
                        Some(&selection),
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
