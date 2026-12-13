//! Cold-start filter ordering and runtime feedback for adaptive decoding.

use std::cmp::Ordering;

use par1_format::metadata::{ColumnChunkRef, RowGroupMetaData};
use par1_format::schema::SchemaDescriptor;
use par1_format::types::{Encoding, PageType, Type as PhysicalType};

use super::FilterMetrics;
use crate::filter::compile::{FilterPlan, FilterProg, TypedPred};

/// Minimum input rows a filter must observe before adaptive filter ordering
/// overrides its cold-start static ordering with runtime cost-per-drop stats.
const MIN_ADAPTIVE_SAMPLES: f64 = 64.0;

/// Cold-start static ordering key for one compiled filter within a row group.
///
/// Ordered lexicographically by `(tier, compressed_bytes, id)`:
/// - tier 0: `IsNull` / `IsNotNull` (or constant-folded) single-column predicate
/// - tier 1: dictionary-encoded single-column predicate
/// - tier 2: fixed-width single-column predicate
/// - tier 3: variable-width (`BYTE_ARRAY`) single-column predicate
/// - tier 4: `Filter::Column` (`ColumnFilter` callback)
/// - tier 5: `Filter::Batch` (`BatchFilter` callback)
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct ColdFilterKey {
    pub(super) tier: u8,
    pub(super) compressed_bytes: u64,
    pub(super) id: usize,
}

/// Returns whether a column chunk's data pages are dictionary-encoded.
fn is_chunk_dictionary_encoded(chunk: ColumnChunkRef<'_>) -> bool {
    if let Some(stats) = chunk.encoding_stats()
        && !stats.is_empty()
    {
        let mut has_dict_data = false;
        let mut has_non_dict_data = false;
        for stat in stats {
            if stat.count() <= 0 {
                continue;
            }
            if matches!(
                stat.page_type(),
                PageType::DATA_PAGE | PageType::DATA_PAGE_V2
            ) {
                if matches!(
                    stat.encoding(),
                    Encoding::RLE_DICTIONARY | Encoding::PLAIN_DICTIONARY
                ) {
                    has_dict_data = true;
                } else {
                    has_non_dict_data = true;
                }
            }
        }
        if has_dict_data || has_non_dict_data {
            return has_dict_data && !has_non_dict_data;
        }
    }
    let encodings = chunk.encodings_mask();
    chunk.dictionary_page_offset().is_some()
        || encodings.is_set(Encoding::RLE_DICTIONARY)
        || encodings.is_set(Encoding::PLAIN_DICTIONARY)
}

/// Computes cold-start static sort keys for every filter in `plan` against
/// `rg_meta` and `schema_descr`, indexed by registration order (`0..n`).
pub(super) fn cold_filter_keys(
    plan: &FilterPlan,
    rg_meta: &RowGroupMetaData,
    schema_descr: &SchemaDescriptor,
) -> Vec<ColdFilterKey> {
    let leaf_compressed = |leaf: usize| -> u64 {
        rg_meta
            .get_column(leaf)
            .and_then(|c| u64::try_from(c.total_compressed_size()).ok())
            .unwrap_or(u64::MAX)
    };
    let single_col_tier = |leaf: usize| -> u8 {
        if rg_meta
            .get_column(leaf)
            .is_some_and(is_chunk_dictionary_encoded)
        {
            1
        } else if schema_descr
            .columns()
            .get(leaf)
            .is_some_and(|col| col.physical_type() == PhysicalType::BYTE_ARRAY)
        {
            3
        } else {
            2
        }
    };

    plan.filters()
        .iter()
        .map(|prog| match prog {
            FilterProg::Pred { id, pred: compiled } => {
                let leaf = compiled.target.leaf;
                let tier = if matches!(
                    compiled.pred,
                    TypedPred::IsNull
                        | TypedPred::IsNotNull
                        | TypedPred::AlwaysTrue
                        | TypedPred::AlwaysFalse
                ) {
                    0
                } else {
                    single_col_tier(leaf)
                };
                ColdFilterKey {
                    tier,
                    compressed_bytes: leaf_compressed(leaf),
                    id: *id,
                }
            }
            FilterProg::Dynamic { id, target, .. } => ColdFilterKey {
                tier: single_col_tier(target.leaf),
                compressed_bytes: leaf_compressed(target.leaf),
                id: *id,
            },
            FilterProg::Column { id, target, .. } => ColdFilterKey {
                tier: 4,
                compressed_bytes: leaf_compressed(target.leaf),
                id: *id,
            },
            FilterProg::Batch { id, projection, .. } => {
                let bytes = projection
                    .leaves
                    .iter()
                    .fold(0u64, |acc, &leaf| acc.saturating_add(leaf_compressed(leaf)));
                ColdFilterKey {
                    tier: 5,
                    compressed_bytes: bytes,
                    id: *id,
                }
            }
        })
        .collect()
}

/// Decayed or cumulative runtime filter sample used by adaptive filter ranking.
#[derive(Debug, Default, Clone, Copy)]
pub(super) struct FilterFeedback {
    rows_in: f64,
    rows_dropped: f64,
    rows_scanned: f64,
    run_nanos: f64,
}

impl FilterFeedback {
    /// Accumulates one observed window sample directly (intra-row-group).
    pub(super) fn add_window(
        &mut self,
        rows_in: u64,
        rows_out: u64,
        rows_scanned: u64,
        run_nanos: u64,
    ) {
        self.rows_in += rows_in as f64;
        self.rows_dropped += rows_in.saturating_sub(rows_out) as f64;
        self.rows_scanned += rows_scanned.max(rows_in) as f64;
        self.run_nanos += run_nanos as f64;
    }

    /// Merges one row group's filter metrics with exponential decay (`0.5`) so
    /// cross-row-group feedback adapts to shifting distributions and stays
    /// bounded even if reports are duplicated.
    fn merge_row_group(&mut self, metrics: &FilterMetrics, scanned_rows: u64) {
        if metrics.rows_in == 0 {
            return;
        }
        const DECAY: f64 = 0.5;
        const MAX_ACCUM: f64 = 1e15;
        let scanned = scanned_rows.max(metrics.rows_in) as f64;
        self.rows_in = (self.rows_in * DECAY + metrics.rows_in as f64).min(MAX_ACCUM);
        self.rows_dropped =
            (self.rows_dropped * DECAY + metrics.rows_dropped() as f64).min(MAX_ACCUM);
        self.rows_scanned = (self.rows_scanned * DECAY + scanned).min(MAX_ACCUM);
        self.run_nanos = (self.run_nanos * DECAY + metrics.run_nanos as f64).min(MAX_ACCUM);
    }

    /// Returns whether this filter has accumulated enough input rows for
    /// runtime cost-per-drop ordering.
    #[inline]
    pub(super) fn has_min_samples(&self) -> bool {
        self.rows_in >= MIN_ADAPTIVE_SAMPLES
    }

    /// The fraction of input rows that passed, once any row was observed.
    pub(super) fn pass_ratio(&self) -> Option<f64> {
        (self.rows_in > 0.0).then(|| 1.0 - self.rows_dropped / self.rows_in)
    }
}

/// Ranks filter indices (`0..cold_keys.len()`) for adaptive ordering:
///
/// - Bucket 0: observed (`rows_in >= MIN_ADAPTIVE_SAMPLES`) and dropping rows
///   (`rows_dropped > 0`), ordered by ascending `cost_per_drop`
///   (`per_row_cost / drop_rate`).
/// - Bucket 1: insufficient runtime observations (`rows_in < MIN_ADAPTIVE_SAMPLES`),
///   ordered by `cold_keys`.
/// - Bucket 2: observed and dropping zero rows (`rows_dropped == 0`), ordered
///   by ascending per-row cost.
///
/// Ties within every bucket break deterministically by `cold_keys` (ending with
/// original registration index).
pub(super) fn rank_adaptive_filters(
    cold_keys: &[ColdFilterKey],
    stats: &[FilterFeedback],
) -> Vec<usize> {
    let mut order: Vec<usize> = (0..cold_keys.len()).collect();
    par1_ir::sort::sort_by(&mut order, |&a, &b| {
        cmp_filter_rank(a, b, cold_keys, stats)
            .then_with(|| a.cmp(&b))
            .is_lt()
    });
    order
}

fn filter_rank_key(id: usize, stats: &[FilterFeedback]) -> (u8, f64) {
    let Some(fb) = stats.get(id) else {
        return (1, 0.0);
    };
    if !fb.has_min_samples() || !fb.rows_in.is_finite() || !fb.run_nanos.is_finite() {
        return (1, 0.0);
    }
    let rows_scanned = fb.rows_scanned.max(fb.rows_in).max(1.0);
    // Small floor ensures distinct drop rates still separate when a coarse
    // wall clock reports 0 ns on short windows.
    let effective_nanos = fb.run_nanos.max(rows_scanned * 0.01).max(1.0);
    let per_row_cost = effective_nanos / rows_scanned;
    if fb.rows_dropped > 0.0 {
        let drop_rate = (fb.rows_dropped / fb.rows_in).clamp(f64::MIN_POSITIVE, 1.0);
        (0, per_row_cost / drop_rate)
    } else {
        (2, per_row_cost)
    }
}

fn cmp_filter_rank(
    a: usize,
    b: usize,
    cold_keys: &[ColdFilterKey],
    stats: &[FilterFeedback],
) -> Ordering {
    let (bucket_a, score_a) = filter_rank_key(a, stats);
    let (bucket_b, score_b) = filter_rank_key(b, stats);
    bucket_a
        .cmp(&bucket_b)
        .then_with(|| match bucket_a {
            1 => Ordering::Equal,
            _ => score_a.total_cmp(&score_b),
        })
        .then_with(|| cold_keys[a].cmp(&cold_keys[b]))
}

/// Runtime feedback aggregated by [`FileDecoder`](super::FileDecoder)
/// across completed and reported row groups for adaptive fetching and ordering.
#[derive(Debug, Default, Clone)]
pub(super) struct AdaptiveFeedback {
    /// EWMA of observed payload page (or row) survival ratios in `0.0..=1.0`.
    survival_ratio: Option<f64>,
    /// EWMA of whether complete row groups had at least one surviving row.
    row_group_hit_rate: Option<f64>,
    /// Per-filter decayed runtime feedback indexed by registration order.
    filters: Vec<FilterFeedback>,
    /// Last observed generation per filter for [`FilterProg::Dynamic`],
    /// so tightening a dynamic filter invalidates stale cross-RG feedback.
    dynamic_generations: Vec<Option<u64>>,
}

impl AdaptiveFeedback {
    /// Clears stale cross-RG feedback for any [`FilterProg::Dynamic`]
    /// whose generation changed since the previous row group.
    pub(super) fn sync_dynamic_generations(&mut self, plan: &FilterPlan) {
        let filters = plan.filters();
        if self.dynamic_generations.len() < filters.len() {
            self.dynamic_generations.resize(filters.len(), None);
        }
        for prog in filters {
            if let FilterProg::Dynamic { id, source, .. } = prog {
                let generation = source.generation();
                if let Some(prev) = self.dynamic_generations[*id]
                    && prev != generation
                    && let Some(slot) = self.filters.get_mut(*id)
                {
                    *slot = FilterFeedback::default();
                }
                self.dynamic_generations[*id] = Some(generation);
            }
        }
    }
    /// Records one row group's observed survival ratio (`0.0..=1.0`), ignoring
    /// non-finite values.
    pub(super) fn record_survival_ratio(&mut self, ratio: f64) {
        if !ratio.is_finite() {
            return;
        }
        ewma(&mut self.survival_ratio, ratio.clamp(0.0, 1.0));
    }

    /// Observed survival ratio for adaptive fetching, if any.
    pub(super) fn survival_ratio(&self) -> Option<f64> {
        self.survival_ratio
    }

    /// Records whether a complete filtered row group had any survivors.
    pub(super) fn record_row_group_hit(&mut self, hit: bool) {
        ewma(&mut self.row_group_hit_rate, f64::from(u8::from(hit)));
    }

    pub(super) fn row_group_hit_rate(&self) -> Option<f64> {
        self.row_group_hit_rate
    }

    /// Merges per-filter measurements from a finished or reported row group.
    pub(super) fn record_filter_metrics(&mut self, metrics: &[FilterMetrics], eval_rows: &[u64]) {
        if metrics.is_empty() {
            return;
        }
        if self.filters.len() < metrics.len() {
            self.filters
                .resize(metrics.len(), FilterFeedback::default());
        }
        for (idx, m) in metrics.iter().enumerate() {
            let evaluated = eval_rows.get(idx).copied().unwrap_or(m.rows_in);
            self.filters[idx].merge_row_group(m, evaluated);
        }
    }

    /// Per-filter cross-row-group feedback slice.
    pub(super) fn filters(&self) -> &[FilterFeedback] {
        &self.filters
    }

    /// Computes the initial adaptive filter order for a new row group using
    /// cross-row-group feedback and `cold_keys`.
    pub(super) fn rank_filters(&self, cold_keys: &[ColdFilterKey]) -> Vec<usize> {
        rank_adaptive_filters(cold_keys, &self.filters)
    }
}

/// Folds `sample` into the exponentially weighted average `avg` with
/// weight one half, starting from the first sample.
fn ewma(avg: &mut Option<f64>, sample: f64) {
    *avg = Some(avg.map_or(sample, |prev| 0.5 * prev + 0.5 * sample));
}
