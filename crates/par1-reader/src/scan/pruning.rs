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
use crate::filter::compile::FilterPlan;
use crate::metadata::validate::ValidatedOffsetIndex;
use crate::metadata::{BloomFilterLoader, PageIndexLoader, PageIndexProvider};
use crate::pruning::StatisticsTrustPolicy;
use crate::pruning::bloom::{BloomPruningResult, bloom_probe_targets, probe_bloom};
use crate::pruning::page_index::{PageIndexPruning, prune_pages};
use crate::pruning::stats::{RowGroupStatsOutcome, prune_row_group};
use crate::selection::RowSelection;
use crate::settings::FetchPolicy;

/// Maximum `(row_group, leaf)` bloom-filter targets loaded together in one
/// remote round when prefetching ahead of the front row group.
const MAX_BATCHED_BLOOM_TARGETS: usize = 64;

/// Maximum aggregate compressed bloom-filter bytes batched across upcoming row
/// groups in one remote round (further capped by `ExecSettings::prefetch_bytes`).
const MAX_BATCHED_BLOOM_BYTES: u64 = 4 * 1024 * 1024;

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
    /// No lazy page-index I/O was queued; proceed directly to data fetch.
    Ready {
        base_selection: RowSelection,
        filters: Option<FilterRuntime>,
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
    pub(super) fn prune_rg_filters(&self, planned: &PlannedRowGroup) -> RgFilterPrune {
        if !planned.apply_filters {
            return RgFilterPrune::Keep(None);
        }
        let Some(plan) = &self.filter_plan else {
            return RgFilterPrune::Keep(None);
        };
        if plan.is_statically_false() {
            return RgFilterPrune::Skip(SkipReason::StatsPruned);
        }
        let parquet = self.metadata.parquet_metadata();
        let rg_meta = parquet.row_group(planned.row_group);
        let schema_descr = parquet.schema();
        if !self.exec.pruning.row_group_stats {
            let rt = FilterRuntime::new(
                Arc::clone(plan),
                vec![false; plan.filters().len()],
                Arc::clone(&self.filter_bindings),
                rg_meta,
                schema_descr,
                &self.adaptive,
            );
            return RgFilterPrune::Keep(Some(rt));
        }
        let pruned = prune_row_group(
            parquet.properties(),
            schema_descr,
            rg_meta,
            plan,
            StatisticsTrustPolicy::SpecCompliant,
        );
        match pruned.outcome {
            RowGroupStatsOutcome::Excluded => RgFilterPrune::Skip(SkipReason::StatsPruned),
            RowGroupStatsOutcome::DynamicExcluded => {
                RgFilterPrune::Skip(SkipReason::DynamicFilterPruned)
            }
            RowGroupStatsOutcome::AllMatched => RgFilterPrune::Keep(None),
            RowGroupStatsOutcome::Partial => {
                let rt = FilterRuntime::new(
                    Arc::clone(plan),
                    pruned.matched_filters,
                    Arc::clone(&self.filter_bindings),
                    rg_meta,
                    schema_descr,
                    &self.adaptive,
                );
                RgFilterPrune::Keep(Some(rt))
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
        if self.bloom_cache.is_empty() {
            return;
        }
        let cached_leaves: Vec<usize> = self
            .bloom_cache
            .keys()
            .filter_map(|&(rg, leaf)| (rg == row_group).then_some(leaf))
            .collect();
        for leaf in cached_leaves {
            if let Some(sbbf) = self.bloom_cache.remove(&(row_group, leaf)) {
                by_leaf.entry(leaf).or_insert(sbbf);
            }
        }
    }

    /// Appends single-round (`bloom_filter_length > 0`) bloom targets from
    /// upcoming stats-surviving row groups when reading remotely without an
    /// active row limit, bounded by target count and prefetch memory budget.
    fn append_future_bloom_targets(
        &self,
        front_rg: usize,
        plan: &FilterPlan,
        targets: &mut Vec<(usize, usize)>,
    ) {
        let hints = self.effective_io_hints();
        let target_limit = hints.concurrency().min(MAX_BATCHED_BLOOM_TARGETS);
        if hints.in_memory()
            || target_limit <= 1
            || self.plan.budget.limit.is_some()
            || self.exec.prefetch_bytes == 0
            || plan.is_statically_false()
        {
            return;
        }
        let parquet = self.metadata.parquet_metadata();
        let props = parquet.properties();
        let schema = parquet.schema();
        let bloom_budget = self.exec.prefetch_bytes.min(MAX_BATCHED_BLOOM_BYTES);
        let mut est_bytes: u64 = targets
            .iter()
            .filter_map(|&(rg, leaf)| {
                parquet
                    .row_group(rg)
                    .get_column(leaf)?
                    .bloom_filter_length()
            })
            .filter_map(|len| u64::try_from(len).ok())
            .fold(0, u64::saturating_add);
        let no_skips = vec![false; plan.filters().len()];
        for future in self.plan.entries.iter().skip(1) {
            if targets.len() >= target_limit {
                break;
            }
            let rg = future.row_group;
            if rg == front_rg
                || !future.apply_filters
                || self.plan.skip_of(future).is_some()
                || future.selection.selects_none()
            {
                continue;
            }
            let Some(rg_meta) = parquet.row_groups().get(rg) else {
                continue;
            };
            if rg_meta.num_rows() <= 0 {
                continue;
            }
            let matched_storage;
            let skip_filter: &[bool] = if self.exec.pruning.row_group_stats {
                let pruned = prune_row_group(
                    props,
                    schema,
                    rg_meta,
                    plan,
                    StatisticsTrustPolicy::SpecCompliant,
                );
                if pruned.outcome != RowGroupStatsOutcome::Partial {
                    continue;
                }
                matched_storage = pruned.matched_filters;
                &matched_storage
            } else {
                &no_skips
            };
            let leaves = bloom_probe_targets(
                props,
                schema,
                rg_meta,
                plan,
                skip_filter,
                StatisticsTrustPolicy::SpecCompliant,
            );
            for leaf in leaves {
                if self.bloom_cache.contains_key(&(rg, leaf)) || targets.contains(&(rg, leaf)) {
                    continue;
                }
                // Only batch future bloom filters with an explicit length so
                // two-round legacy probes cannot delay advancing `front_rg`.
                let Some(len) = rg_meta
                    .get_column(leaf)
                    .and_then(|c| c.bloom_filter_length())
                    .and_then(|l| u64::try_from(l).ok())
                    .filter(|&l| l > 0)
                else {
                    continue;
                };
                if targets.len() >= target_limit || est_bytes.saturating_add(len) > bloom_budget {
                    return;
                }
                est_bytes = est_bytes.saturating_add(len);
                targets.push((rg, leaf));
            }
        }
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
            let parquet = self.metadata.parquet_metadata();
            let rg_meta = parquet.row_group(row_group);
            let bloom_leaves = bloom_probe_targets(
                parquet.properties(),
                parquet.schema(),
                rg_meta,
                &rt.chain.plan,
                &rt.chain.skip_filter,
                StatisticsTrustPolicy::SpecCompliant,
            );
            if !bloom_leaves.is_empty() {
                let mut targets: Vec<(usize, usize)> = bloom_leaves
                    .into_iter()
                    .filter(|leaf| !self.bloom_cache.contains_key(&(row_group, *leaf)))
                    .map(|leaf| (row_group, leaf))
                    .collect();
                if targets.is_empty() {
                    let filters = filters.take().expect("bloom targets come from filters");
                    let mut by_leaf = HashMap::new();
                    self.take_cached_blooms_for_rg(row_group, &mut by_leaf);
                    return Ok(
                        match self.finish_bloom_probe(row_group, &filters, &by_leaf) {
                            Some(reason) => BloomStartOutcome::Skip(reason),
                            None => BloomStartOutcome::Continue {
                                base_selection,
                                filters: Some(filters),
                            },
                        },
                    );
                }
                self.append_future_bloom_targets(row_group, &rt.chain.plan, &mut targets);
                let mut loader = BloomFilterLoader::new(&self.metadata, &targets)?;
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
        &self,
        row_group: usize,
        filters: &FilterRuntime,
        by_leaf: &HashMap<usize, par1_format::bloom_filter::Sbbf>,
    ) -> Option<SkipReason> {
        let parquet = self.metadata.parquet_metadata();
        let rg_meta = parquet.row_group(row_group);
        match probe_bloom(
            parquet.properties(),
            parquet.schema(),
            rg_meta,
            &filters.chain.plan,
            &filters.chain.skip_filter,
            by_leaf,
            StatisticsTrustPolicy::SpecCompliant,
        ) {
            BloomPruningResult::Excluded => Some(SkipReason::BloomPruned),
            BloomPruningResult::DynamicExcluded => Some(SkipReason::DynamicFilterPruned),
            BloomPruningResult::Keep => None,
        }
    }

    /// Lazily runs [`PageIndexLoader`] when no page index is attached and
    /// page-level pruning or sparse page fetching is worthwhile.
    pub(super) fn try_start_page_index_stage(
        &mut self,
        plan_idx: usize,
        row_group: usize,
        base_selection: RowSelection,
        filters: Option<FilterRuntime>,
    ) -> PageIndexLoadOutcome {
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

        if need_oi {
            let mut loader =
                PageIndexLoader::for_rg_leaves(&self.metadata, row_group, &ci_leaves, &all_leaves);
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
                        run_ci_pruning,
                    });
                    return PageIndexLoadOutcome::NeedIo;
                }
            }
        }

        PageIndexLoadOutcome::Ready {
            base_selection,
            filters,
        }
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
        provider: Option<&dyn PageIndexProvider>,
        run_ci_pruning: bool,
    ) -> PagePruneOutcome {
        let (prevalidated_offset_indexes, partial_selection) =
            if run_ci_pruning && let (Some(prov), Some(rt)) = (provider, &filters) {
                let pruned = prune_pages(
                    &self.metadata,
                    prov,
                    row_group,
                    &rt.chain.plan,
                    &rt.chain.skip_filter,
                    Some(&selection),
                    self.pad_chunks,
                );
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
                        return PagePruneOutcome::Skip(reason);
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
            } else {
                (Vec::new(), None)
            };

        PagePruneOutcome::Keep {
            selection,
            filters,
            prevalidated_offset_indexes,
            partial_selection,
        }
    }
}
