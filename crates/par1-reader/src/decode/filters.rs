//! Applies filters to a window of rows and tracks which rows survive.
//!
//! Filters on virtual columns alone can run before the reader requests
//! stored values. A filter that needs both kinds of columns receives
//! them together for the same selected rows.
//!
//! With adaptive ordering, the decoder uses the cost and number of rows
//! removed by earlier checks to decide which filters to try first.

use std::cmp::Ordering;
use std::sync::Arc;
use std::time::Instant;

use par1_format::errors::{ParquetError, Result};
use par1_format::metadata::{ColumnChunk, FooterView};
use par1_format::types::{Encoding, PageType, PhysicalType};
use par1_ir::bit::{BitChunks, low_bits};
use par1_ir::bitmap::BitBuilder;
use par1_ir::buffer::BufPool;
use par1_ir::schema::{BinaryLayout, IrType};
use par1_ir::{BitBuf, BitSlice, IrBatch, IrColumn, Validity};

use super::state::{DecodeState, FilterBinding, FilterMetrics, chunk_ended};
use super::virtual_columns::{
    checked_row_group_index, checked_window_row_base, materialize_virtual_column,
};
use super::window::{MAX_FILTER_WINDOW_ROWS, RowWindow, WindowColumn};
use crate::file::footer::RowGroupChunkCache;
use crate::filter::FilterOrder;
use crate::filter::compile::{CompiledFilter, ScanFilterPlan};
use crate::filter::eval::materialized::{
    filter_column, run_batch_filter, run_column_filter, struct_leaf,
};
use crate::filter::predicate::{
    OrdPredicate, PhysicalPredicate, PhysicalPredicateKind, VirtualPredicate, VirtualPredicateKind,
};
use crate::leaf::FlatLeafDecoder;
use crate::page_filter::{
    DictCacheKey, DictFilterCtl, DictFilterMode, FilterStep, PredFilterCtl, filter_dict_hook,
    filter_pred,
};
use crate::selection::{SelectionView, WindowSelection};
use crate::settings::VirtualColumnKind;
use crate::transform::{
    compact_column, compact_column_view, compact_shared_column, compact_sparse_view_column,
    compact_validity, gather_u16_indices,
};

#[inline]
fn is_view_ir_type(ty: &IrType) -> bool {
    matches!(ty, IrType::Utf8View) || ty.binary_layout() == Some(BinaryLayout::BinaryView)
}

/// Minimum input rows a filter must observe before adaptive filter ordering
/// overrides its cold-start static ordering with runtime cost-per-drop stats.
const MIN_ADAPTIVE_SAMPLES: f64 = 64.0;

/// Exponential decay factor applied when folding row-group or cross-file
/// feedback into existing accumulators.
const DECAY: f64 = 0.5;

/// Upper bound on accumulated runtime counters so repeated merges stay finite.
const MAX_ACCUM: f64 = 1e15;

/// Cold-start static ordering key for one compiled filter within a row group.
///
/// Ordered lexicographically by `(tier, compressed_bytes, id)`:
/// - tier 0: structured virtual predicate (`VirtualPred`, `VirtualDynamic`)
/// - tier 1: opaque virtual callback (`VirtualColumn`, pure-virtual `Batch`)
/// - tier 2: `IsNull` / `IsNotNull` (or constant-folded) single-column predicate
/// - tier 3: dictionary-encoded single-column predicate
/// - tier 4: fixed-width single-column predicate
/// - tier 5: variable-width (`BYTE_ARRAY`) single-column predicate
/// - tier 6: `ScanFilter::Column` (`ColumnFilter` callback)
/// - tier 7: physical or mixed `ScanFilter::Batch` (`BatchFilter` callback)
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct ColdFilterKey {
    pub(crate) tier: u8,
    pub(crate) compressed_bytes: u64,
    pub(crate) id: usize,
}

/// Returns whether a column chunk's data pages are dictionary-encoded.
fn is_chunk_dictionary_encoded(chunk: &ColumnChunk<'_>) -> bool {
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
/// `footer`'s `row_group`, indexed by registration order (`0..n`).
pub(crate) fn cold_filter_keys(
    plan: &ScanFilterPlan,
    footer: FooterView<'_>,
    row_group: usize,
    rg_chunks: &mut RowGroupChunkCache,
) -> Result<Vec<ColdFilterKey>> {
    let schema_descr = footer.schema();
    let num_cols = footer.row_group(row_group).num_columns();
    let mut leaf_info = |leaf: usize| -> Result<(u64, u8)> {
        if leaf >= num_cols {
            let tier = if schema_descr
                .columns()
                .get(leaf)
                .is_some_and(|col| col.physical_type() == PhysicalType::BYTE_ARRAY)
            {
                5
            } else {
                4
            };
            return Ok((u64::MAX, tier));
        }
        let chunk = rg_chunks.get_or_decode(footer, row_group, leaf)?;
        let bytes = u64::try_from(chunk.total_compressed_size()).unwrap_or(u64::MAX);
        let tier = if is_chunk_dictionary_encoded(&chunk) {
            3
        } else if schema_descr
            .columns()
            .get(leaf)
            .is_some_and(|col| col.physical_type() == PhysicalType::BYTE_ARRAY)
        {
            5
        } else {
            4
        };
        Ok((bytes, tier))
    };

    let mut keys = Vec::with_capacity(plan.filters().len());
    for prog in plan.filters() {
        let key = match prog {
            CompiledFilter::VirtualPredicate { id, .. }
            | CompiledFilter::VirtualDynamic { id, .. } => ColdFilterKey {
                tier: 0,
                compressed_bytes: 0,
                id: *id,
            },
            CompiledFilter::VirtualColumn { id, .. } => ColdFilterKey {
                tier: 1,
                compressed_bytes: 0,
                id: *id,
            },
            CompiledFilter::Predicate { id, pred: compiled } => {
                let (compressed_bytes, single_tier) = leaf_info(compiled.target.leaf)?;
                let tier = if compiled.is_terminal() {
                    2
                } else {
                    single_tier
                };
                ColdFilterKey {
                    tier,
                    compressed_bytes,
                    id: *id,
                }
            }
            CompiledFilter::Dynamic { id, target, .. } => {
                let (compressed_bytes, tier) = leaf_info(target.leaf)?;
                ColdFilterKey {
                    tier,
                    compressed_bytes,
                    id: *id,
                }
            }
            CompiledFilter::Column { id, target, .. } => {
                let (compressed_bytes, _) = leaf_info(target.leaf)?;
                ColdFilterKey {
                    tier: 6,
                    compressed_bytes,
                    id: *id,
                }
            }
            CompiledFilter::Batch { id, columns, .. } => {
                let leaves = columns.leaves();
                if leaves.is_empty() && !columns.virtual_cols.is_empty() {
                    ColdFilterKey {
                        tier: 1,
                        compressed_bytes: 0,
                        id: *id,
                    }
                } else {
                    let mut bytes = 0u64;
                    for &leaf in leaves {
                        let (leaf_bytes, _) = leaf_info(leaf)?;
                        bytes = bytes.saturating_add(leaf_bytes);
                    }
                    ColdFilterKey {
                        tier: 7,
                        compressed_bytes: bytes,
                        id: *id,
                    }
                }
            }
        };
        keys.push(key);
    }
    Ok(keys)
}

/// Decayed or cumulative runtime filter sample used by adaptive filter ranking.
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct FilterFeedback {
    rows_in: f64,
    rows_dropped: f64,
    rows_scanned: f64,
    run_nanos: f64,
}

impl FilterFeedback {
    /// Returns whether no valid input rows have been observed yet.
    #[inline]
    fn is_empty(&self) -> bool {
        let fields = [
            self.rows_in,
            self.rows_dropped,
            self.rows_scanned,
            self.run_nanos,
        ];
        self.rows_in <= 0.0 || fields.iter().any(|x| !x.is_finite() || *x < 0.0)
    }

    /// Returns a sanitized copy with finite, non-negative, bounded fields
    /// (`0.0 <= rows_dropped <= rows_in <= rows_scanned <= MAX_ACCUM` and
    /// `0.0 <= run_nanos <= MAX_ACCUM`), or [`Self::default`] if any field is
    /// non-finite or negative, or if `rows_in == 0.0`.
    fn sanitized(self) -> Self {
        if self.is_empty() {
            return Self::default();
        }
        let mut out = Self {
            rows_in: self.rows_in,
            rows_dropped: self.rows_dropped.min(self.rows_in),
            rows_scanned: self.rows_scanned.max(self.rows_in),
            run_nanos: self.run_nanos,
        };
        out.bound_accum();
        if out.rows_in <= 0.0 {
            return Self::default();
        }
        out
    }

    /// Scales all four accumulators proportionally if any exceeds [`MAX_ACCUM`]
    /// so drop rate and per-row cost ratios stay invariant.
    fn bound_accum(&mut self) {
        let peak = self.rows_in.max(self.rows_scanned).max(self.run_nanos);
        if peak > MAX_ACCUM {
            let scale = MAX_ACCUM / peak;
            self.rows_in *= scale;
            self.rows_dropped = (self.rows_dropped * scale).min(self.rows_in);
            self.rows_scanned = (self.rows_scanned * scale).max(self.rows_in);
            self.run_nanos *= scale;
        }
    }

    /// Accumulates one observed window sample directly (intra-row-group).
    fn add_window(&mut self, rows_in: u64, rows_out: u64, rows_scanned: u64, run_nanos: u64) {
        self.rows_in += rows_in as f64;
        self.rows_dropped += rows_in.saturating_sub(rows_out) as f64;
        self.rows_scanned += rows_scanned.max(rows_in) as f64;
        self.run_nanos += run_nanos as f64;
        self.bound_accum();
    }

    /// Folds `other` into `self` with exponential decay ([`DECAY`]), ignoring
    /// empty or invalid inputs and keeping all accumulators bounded.
    fn merge_decayed(&mut self, other: Self) {
        let other = other.sanitized();
        if other.is_empty() {
            return;
        }
        let cur = self.sanitized();
        if cur.is_empty() {
            *self = other;
            return;
        }
        self.rows_in = cur.rows_in * DECAY + other.rows_in;
        self.rows_dropped = (cur.rows_dropped * DECAY + other.rows_dropped).min(self.rows_in);
        self.rows_scanned = (cur.rows_scanned * DECAY + other.rows_scanned).max(self.rows_in);
        self.run_nanos = cur.run_nanos * DECAY + other.run_nanos;
        self.bound_accum();
    }

    /// Merges one row group's filter metrics with exponential decay (`0.5`) so
    /// cross-row-group feedback adapts to shifting distributions and stays
    /// bounded even if reports are duplicated.
    fn merge_row_group(&mut self, metrics: &FilterMetrics, scanned_rows: u64) {
        if metrics.rows_in == 0 {
            return;
        }
        let sample = Self {
            rows_in: metrics.rows_in as f64,
            rows_dropped: metrics.rows_dropped() as f64,
            rows_scanned: scanned_rows.max(metrics.rows_in) as f64,
            run_nanos: metrics.run_nanos as f64,
        };
        self.merge_decayed(sample);
    }

    /// Returns whether this filter has accumulated enough input rows for
    /// runtime cost-per-drop ordering.
    #[inline]
    fn has_min_samples(&self) -> bool {
        self.rows_in.is_finite() && self.rows_in >= MIN_ADAPTIVE_SAMPLES
    }

    /// The fraction of input rows that passed, once any row was observed.
    fn pass_ratio(&self) -> Option<f64> {
        let fb = self.sanitized();
        (!fb.is_empty()).then(|| (1.0 - fb.rows_dropped / fb.rows_in).clamp(0.0, 1.0))
    }
}

/// Ranks filter indices (`0..cold_keys.len()`) for adaptive ordering:
///
/// Tier 0 structured virtual predicates (`VirtualPred`, `VirtualDynamic`)
/// perform zero I/O and O(1) range arithmetic, so they always partition ahead
/// of opaque virtual callbacks (tier 1) and physical filters (tiers 2–7).
/// Within each partition (tier 0 vs. tier >= 1), filters are ordered into:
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
pub(crate) fn rank_adaptive_filters(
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
    let Some(fb) = stats.get(id).copied().map(FilterFeedback::sanitized) else {
        return (1, 0.0);
    };
    if !fb.has_min_samples() {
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
    let non_tier0_a = cold_keys[a].tier != 0;
    let non_tier0_b = cold_keys[b].tier != 0;
    let (bucket_a, score_a) = filter_rank_key(a, stats);
    let (bucket_b, score_b) = filter_rank_key(b, stats);
    non_tier0_a
        .cmp(&non_tier0_b)
        .then_with(|| bucket_a.cmp(&bucket_b))
        .then_with(|| match bucket_a {
            1 => Ordering::Equal,
            _ => score_a.total_cmp(&score_b),
        })
        .then_with(|| cold_keys[a].cmp(&cold_keys[b]))
}

/// Runtime feedback gathered by a [`ParquetScan`](crate::ParquetScan) across
/// completed row groups, reusable across files in a multi-file scan.
///
/// Captures exponentially weighted estimates of:
/// - payload page/byte survival ratio (`0.0..=1.0`),
/// - row-group hit rate (`0.0..=1.0`), and
/// - per-filter cost and selectivity in filter registration order, paired with
///   each [`DynamicPredicateSource`](crate::DynamicPredicateSource)'s last observed generation.
///
/// Extract a snapshot with
/// [`ParquetScan::adaptive_feedback`](crate::ParquetScan::adaptive_feedback),
/// seed a later file via
/// [`ScanOptions::with_adaptive_feedback`](crate::ScanOptions::with_adaptive_feedback),
/// or combine snapshots from concurrent file scans with [`Self::merge`].
///
/// Reusing feedback across files with different filter counts or tightened
/// dynamic filters degrades safely without panicking or misindexing:
/// mismatched filter counts discard per-filter ordering stats and fall back to
/// cold-start order, while advancing a dynamic filter's generation resets only
/// that filter's entry without disturbing sibling filters or file-level rates.
///
/// ```
/// use par1_reader::{AdaptiveFeedback, ScanOptions};
///
/// let mut shared = AdaptiveFeedback::new();
/// assert!(shared.is_empty());
///
/// let per_file = AdaptiveFeedback::default();
/// shared.merge(&per_file);
///
/// let _opts = ScanOptions::new().with_adaptive_feedback(shared.clone());
/// ```
#[derive(Debug, Default, Clone)]
pub struct AdaptiveFeedback {
    /// EWMA of observed payload page (or row) survival ratios in `0.0..=1.0`.
    survival_ratio: Option<f64>,
    /// EWMA of whether complete row groups had at least one surviving row.
    row_group_hit_rate: Option<f64>,
    /// Per-filter decayed runtime feedback indexed by registration order.
    filters: Vec<FilterFeedback>,
    /// Last observed generation per filter for [`CompiledFilter::Dynamic`] and
    /// [`CompiledFilter::VirtualDynamic`], so tightening a dynamic filter
    /// invalidates stale cross-RG/cross-file feedback.
    dynamic_generations: Vec<Option<u64>>,
}

impl AdaptiveFeedback {
    /// Empty feedback carrying no runtime observations.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether no survival ratio, row-group hit rate, or per-filter runtime
    /// observation has been recorded yet.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.survival_ratio().is_none()
            && self.row_group_hit_rate().is_none()
            && self.filter_count() == 0
    }

    /// Number of filters currently carrying per-filter runtime feedback, or
    /// `0` when no per-filter observations are retained.
    #[must_use]
    pub fn filter_count(&self) -> usize {
        if self.filters.iter().any(|f| !f.is_empty()) {
            self.filters.len()
        } else {
            0
        }
    }

    /// EWMA of observed payload page (or row) survival ratio in `0.0..=1.0`,
    /// if any filtered row group has been observed.
    #[must_use]
    pub fn survival_ratio(&self) -> Option<f64> {
        sanitize_ratio(self.survival_ratio)
    }

    /// EWMA of whether complete filtered row groups had at least one surviving
    /// row (`0.0..=1.0`), if any complete row group has been observed.
    #[must_use]
    pub fn row_group_hit_rate(&self) -> Option<f64> {
        sanitize_ratio(self.row_group_hit_rate)
    }

    /// Combines runtime feedback from another scan (for example a concurrent
    /// file scan over the same filter chain) into `self`.
    ///
    /// Non-finite or negative internal samples are ignored and accumulators
    /// stay bounded. When both snapshots carry per-filter samples with
    /// different filter counts, per-filter stats are cleared rather than
    /// misindexed. When a [`DynamicPredicateSource`](crate::DynamicPredicateSource) slot has a
    /// newer generation on one side, the newer generation's stats replace the
    /// older side's entry while sibling filters and file-level rates merge
    /// normally.
    pub fn merge(&mut self, other: &Self) {
        self.sanitize();
        if let Some(ratio) = other.survival_ratio {
            ewma(&mut self.survival_ratio, ratio);
        }
        if let Some(hit_rate) = other.row_group_hit_rate {
            ewma(&mut self.row_group_hit_rate, hit_rate);
        }

        let self_has_samples = !self.filters.is_empty();
        let other_has_samples = other.filters.iter().any(|f| !f.sanitized().is_empty());
        let self_slots = self.slot_count();
        let other_slots = other.slot_count();

        match (self_has_samples, other_has_samples) {
            (false, false) => {
                if other_slots == 0 {
                    return;
                }
                if self_slots == 0 {
                    self.dynamic_generations
                        .clone_from(&other.dynamic_generations);
                } else if self_slots == other_slots {
                    self.dynamic_generations.resize(self_slots, None);
                    for (i, sg) in self.dynamic_generations.iter_mut().enumerate() {
                        *sg = match (*sg, other.dynamic_gen(i)) {
                            (Some(a), Some(b)) => Some(a.max(b)),
                            _ => None,
                        };
                    }
                } else {
                    self.dynamic_generations.clear();
                }
            }
            (true, false) => {
                if self_slots == other_slots {
                    self.dynamic_generations.resize(self_slots, None);
                    self.invalidate_older_generations(&other.dynamic_generations);
                }
            }
            (false, true) => {
                let prev_gens = std::mem::take(&mut self.dynamic_generations);
                self.filters = (0..other_slots)
                    .map(|i| other.sanitized_filter(i))
                    .collect();
                self.dynamic_generations
                    .clone_from(&other.dynamic_generations);
                self.dynamic_generations.resize(other_slots, None);
                if self_slots == other_slots {
                    self.invalidate_older_generations(&prev_gens);
                }
            }
            (true, true) => {
                if self_slots != other_slots {
                    self.clear_filters();
                    return;
                }
                self.filters.resize(self_slots, FilterFeedback::default());
                self.dynamic_generations.resize(self_slots, None);
                for i in 0..self_slots {
                    let o_fb = other.sanitized_filter(i);
                    match (self.dynamic_generations[i], other.dynamic_gen(i)) {
                        (None, None) => self.filters[i].merge_decayed(o_fb),
                        (Some(a), Some(b)) if a == b => self.filters[i].merge_decayed(o_fb),
                        (Some(a), Some(b)) if b > a => {
                            self.filters[i] = o_fb;
                            self.dynamic_generations[i] = Some(b);
                        }
                        (Some(_), Some(_)) => {}
                        (Some(_), None) | (None, Some(_)) => {
                            self.filters[i] = FilterFeedback::default();
                            self.dynamic_generations[i] = None;
                        }
                    }
                }
                self.drop_empty_filters();
            }
        }
    }

    fn slot_count(&self) -> usize {
        self.filters.len().max(self.dynamic_generations.len())
    }

    fn clear_filters(&mut self) {
        self.filters.clear();
        self.dynamic_generations.clear();
    }

    fn dynamic_gen(&self, idx: usize) -> Option<u64> {
        self.dynamic_generations.get(idx).copied().flatten()
    }

    fn sanitized_filter(&self, idx: usize) -> FilterFeedback {
        self.filters
            .get(idx)
            .copied()
            .unwrap_or_default()
            .sanitized()
    }

    /// Resets any dynamic filter slot whose recorded generation is older than
    /// `other_gens`, advancing that slot to the newer generation.
    fn invalidate_older_generations(&mut self, other_gens: &[Option<u64>]) {
        for (i, sg) in self.dynamic_generations.iter_mut().enumerate() {
            if let (Some(cur), Some(newer)) = (*sg, other_gens.get(i).copied().flatten())
                && newer > cur
            {
                if let Some(slot) = self.filters.get_mut(i) {
                    *slot = FilterFeedback::default();
                }
                *sg = Some(newer);
            }
        }
        self.drop_empty_filters();
    }

    /// Sanitizes all fields in place so invalid or out-of-range values never
    /// propagate into fetch or ordering decisions.
    fn sanitize(&mut self) {
        self.survival_ratio = sanitize_ratio(self.survival_ratio);
        self.row_group_hit_rate = sanitize_ratio(self.row_group_hit_rate);
        for fb in &mut self.filters {
            *fb = fb.sanitized();
        }
        self.drop_empty_filters();
    }

    fn drop_empty_filters(&mut self) {
        if self.filters.iter().all(FilterFeedback::is_empty) {
            self.filters.clear();
        }
    }

    /// Aligns seeded feedback with `plan` when constructing a
    /// [`ParquetScan`](crate::ParquetScan): sanitizes all values, discards
    /// per-filter stats when filter counts differ, and resets any filter slot
    /// whose kind changed or whose dynamic generation moved.
    pub(crate) fn prepare_for_plan(&mut self, plan: Option<&ScanFilterPlan>) {
        self.sanitize();
        let Some(plan) = plan else {
            self.clear_filters();
            return;
        };
        let n = plan.filters().len();
        let seeded_slots = self.slot_count();
        if seeded_slots > 0 && seeded_slots != n {
            self.clear_filters();
        }
        if !self.filters.is_empty() {
            self.filters.resize(n, FilterFeedback::default());
        }
        self.dynamic_generations.resize(n, None);
        self.align_generations(plan.filters());
    }

    /// Clears stale cross-RG feedback for any [`CompiledFilter::Dynamic`] or
    /// [`CompiledFilter::VirtualDynamic`] whose generation changed since the
    /// previous row group.
    pub(crate) fn sync_dynamic_generations(&mut self, plan: &ScanFilterPlan) {
        if self.dynamic_generations.len() != plan.filters().len() {
            self.prepare_for_plan(Some(plan));
            return;
        }
        self.align_generations(plan.filters());
    }

    /// Aligns `dynamic_generations` with `filters` (same length), clearing
    /// per-filter stats for any slot whose dynamic generation or kind changed.
    fn align_generations(&mut self, filters: &[CompiledFilter]) {
        for prog in filters {
            let id = prog.id();
            let current = prog.dynamic_generation();
            if self.dynamic_generations[id] != current {
                if let Some(slot) = self.filters.get_mut(id) {
                    *slot = FilterFeedback::default();
                }
                self.dynamic_generations[id] = current;
            }
        }
        self.drop_empty_filters();
    }

    /// Records one row group's observed survival ratio (`0.0..=1.0`), ignoring
    /// non-finite values.
    pub(crate) fn record_survival_ratio(&mut self, ratio: f64) {
        ewma(&mut self.survival_ratio, ratio);
    }

    /// Records whether a complete filtered row group had any survivors.
    pub(crate) fn record_row_group_hit(&mut self, hit: bool) {
        ewma(&mut self.row_group_hit_rate, f64::from(u8::from(hit)));
    }

    /// Merges per-filter measurements from a finished or reported row group.
    pub(crate) fn record_filter_metrics(&mut self, metrics: &[FilterMetrics], input_rows: &[u64]) {
        if metrics.is_empty() {
            return;
        }
        if self.filters.len() != metrics.len() {
            self.filters.clear();
            self.filters
                .resize(metrics.len(), FilterFeedback::default());
        }
        for (idx, m) in metrics.iter().enumerate() {
            let input = input_rows.get(idx).copied().unwrap_or(m.rows_in);
            self.filters[idx].merge_row_group(m, input);
        }
        self.drop_empty_filters();
    }

    /// Per-filter cross-row-group feedback slice.
    fn filters(&self) -> &[FilterFeedback] {
        &self.filters
    }

    /// Computes the initial adaptive filter order for a new row group using
    /// cross-row-group feedback and `cold_keys`.
    pub(crate) fn rank_filters(&self, cold_keys: &[ColdFilterKey]) -> Vec<usize> {
        if !self.filters.is_empty() && self.filters.len() != cold_keys.len() {
            return rank_adaptive_filters(cold_keys, &[]);
        }
        rank_adaptive_filters(cold_keys, &self.filters)
    }
}

/// Clamps finite ratios into `0.0..=1.0`, discarding non-finite values.
fn sanitize_ratio(v: Option<f64>) -> Option<f64> {
    v.filter(|x| x.is_finite()).map(|x| x.clamp(0.0, 1.0))
}

/// Folds finite `sample` (clamped to `0.0..=1.0`) into the exponentially
/// weighted average `avg` with weight one half, starting from the first
/// sample.
fn ewma(avg: &mut Option<f64>, sample: f64) {
    if !sample.is_finite() {
        return;
    }
    let sample = sample.clamp(0.0, 1.0);
    let prev = sanitize_ratio(*avg);
    *avg = Some(prev.map_or(sample, |p| 0.5 * p + 0.5 * sample));
}

#[cfg(test)]
impl AdaptiveFeedback {
    /// Constructs a raw snapshot (including potentially invalid floats) for
    /// unit-testing sanitization and merge invariants.
    pub(crate) fn from_raw_parts_for_test(
        survival_ratio: Option<f64>,
        row_group_hit_rate: Option<f64>,
        filters: Vec<(f64, f64, f64, f64)>,
        dynamic_generations: Vec<Option<u64>>,
    ) -> Self {
        Self {
            survival_ratio,
            row_group_hit_rate,
            filters: filters
                .into_iter()
                .map(
                    |(rows_in, rows_dropped, rows_scanned, run_nanos)| FilterFeedback {
                        rows_in,
                        rows_dropped,
                        rows_scanned,
                        run_nanos,
                    },
                )
                .collect(),
            dynamic_generations,
        }
    }
}

/// Ordered chain of filters active on one [`RowGroupDecoder`](super::RowGroupDecoder).
#[derive(Debug, Clone)]
pub(crate) struct FilterChain {
    pub(crate) plan: Arc<ScanFilterPlan>,
    /// Indexed by [`CompiledFilter::id`]: `true` when row-group statistics already
    /// proved this static filter `AllMatched` on this row group.
    pub(crate) skip_filter: Vec<bool>,
    /// Indexed by [`CompiledFilter::id`]: `BoundColumn` binding for each filter.
    pub(crate) bindings: Arc<[FilterBinding]>,
    /// Cold-start static ordering keys indexed by registration order (`0..n`);
    /// populated only under [`FilterOrder::Adaptive`].
    cold_keys: Vec<ColdFilterKey>,
    /// Cross-row-group feedback prior indexed by registration order (`0..n`);
    /// populated only under [`FilterOrder::Adaptive`].
    prior_feedback: Vec<FilterFeedback>,
    /// Filter indices (`0..plan.filters().len()`) in execution order
    /// (strictly `0..n` for [`FilterOrder::Fixed`]).
    pub(crate) run_order: Vec<usize>,
}

impl FilterChain {
    /// The column and struct path filter `id` reads, which must be a
    /// single-column filter.
    fn single_binding(&self, id: usize) -> Result<(usize, &[usize])> {
        match &self.bindings[id] {
            FilterBinding::Single {
                col_idx,
                struct_path,
            } => Ok((*col_idx, struct_path)),
            FilterBinding::Virtual | FilterBinding::Batch { .. } => Err(ParquetError::general_fmt(
                format_args!("Filter {id} reads one physical column but has a non-single binding"),
            )),
        }
    }
}

/// Mutable per-filter counters kept separate from [`FilterChain`] so filter
/// execution can borrow the plan immutably while recording samples.
#[derive(Debug)]
pub(super) struct FilterStats {
    /// Per-filter runtime counters for this row group, indexed by registration
    /// order (`0..num_filters`), merged into adaptive feedback on row-group
    /// completion.
    pub(super) metrics: Vec<FilterMetrics>,
    /// Per-filter scanned row counts aligned with `metrics`.
    pub(super) input_rows: Vec<u64>,
    /// Intra-RG cumulative adaptive stats per filter (reset per filter when a
    /// `DynamicPredicateSource` generation changes).
    rg_adaptive: Vec<FilterFeedback>,
}

/// Active filter chain together with its per-row-group counters, adaptive
/// feedback, and dynamic-filter generation snapshots.
#[derive(Debug)]
pub(crate) struct FilterRuntime {
    pub(crate) chain: FilterChain,
    pub(super) stats: FilterStats,
    /// File-global 0-based starting row index of this row group (`0` when no
    /// row-number filter is active).
    file_row_offset: i64,
    /// Last observed `DynamicPredicateSource::generation()` per filter index, captured
    /// alongside `prior_feedback` before chunk I/O so later generation bumps
    /// invalidate stale priors before the first window runs.
    dynamic_generations: Vec<Option<u64>>,
    /// Number of filtered windows processed in this row group (controls
    /// periodic reordering cadence under [`FilterOrder::Adaptive`]).
    windows_filtered: u64,
    /// Whether at least one active zero-I/O virtual filter can run before
    /// fetching physical filter leaves under on-demand (`FilterFirst`) reads.
    has_active_zero_io_virtual: bool,
    /// Whether a dynamic filter generation advanced during a pre-I/O virtual
    /// pass on a window that continues through physical filters, so adaptive
    /// reranking runs once the window completes.
    pending_rerank: bool,
}

/// Returns whether `prog` evaluates solely over synthesized virtual columns
/// without reading any physical Parquet leaf.
#[inline]
fn is_zero_io_virtual_prog(prog: &CompiledFilter, binding: &FilterBinding) -> bool {
    match prog {
        CompiledFilter::VirtualPredicate { .. }
        | CompiledFilter::VirtualDynamic { .. }
        | CompiledFilter::VirtualColumn { .. } => true,
        CompiledFilter::Batch { columns, .. } => {
            columns.leaves().is_empty()
                && !columns.virtual_cols.is_empty()
                && matches!(
                    binding,
                    FilterBinding::Batch { col_indices, .. } if col_indices.is_empty()
                )
        }
        CompiledFilter::Predicate { .. }
        | CompiledFilter::Dynamic { .. }
        | CompiledFilter::Column { .. } => false,
    }
}

impl FilterRuntime {
    #[expect(
        clippy::too_many_arguments,
        reason = "internal constructor taking per-RG scan context and chunk cache"
    )]
    pub(crate) fn new(
        plan: Arc<ScanFilterPlan>,
        skip_filter: Vec<bool>,
        bindings: Arc<[FilterBinding]>,
        footer: FooterView<'_>,
        row_group: usize,
        file_row_offset: i64,
        rg_chunks: &mut RowGroupChunkCache,
        adaptive: &AdaptiveFeedback,
    ) -> Result<Self> {
        let n = plan.filters().len();
        let dynamic_generations: Vec<Option<u64>> = plan
            .filters()
            .iter()
            .map(CompiledFilter::dynamic_generation)
            .collect();
        let (cold_keys, prior_feedback, run_order) = if plan.order() == FilterOrder::Adaptive {
            let cold_keys = cold_filter_keys(&plan, footer, row_group, rg_chunks)?;
            let run_order = adaptive.rank_filters(&cold_keys);
            let prior = if adaptive.filters().len() == n {
                adaptive.filters().to_vec()
            } else {
                vec![FilterFeedback::default(); n]
            };
            (cold_keys, prior, run_order)
        } else {
            (Vec::new(), Vec::new(), (0..n).collect())
        };
        let has_active_zero_io_virtual = if plan.order() == FilterOrder::Adaptive {
            plan.filters().iter().any(|prog| {
                !skip_filter[prog.id()] && is_zero_io_virtual_prog(prog, &bindings[prog.id()])
            })
        } else {
            run_order
                .iter()
                .map(|&idx| &plan.filters()[idx])
                .find(|prog| !skip_filter[prog.id()])
                .is_some_and(|prog| is_zero_io_virtual_prog(prog, &bindings[prog.id()]))
        };
        Ok(Self {
            chain: FilterChain {
                plan,
                skip_filter,
                bindings,
                cold_keys,
                prior_feedback,
                run_order,
            },
            stats: FilterStats {
                metrics: vec![FilterMetrics::default(); n],
                input_rows: vec![0; n],
                rg_adaptive: vec![FilterFeedback::default(); n],
            },
            file_row_offset,
            dynamic_generations,
            windows_filtered: 0,
            has_active_zero_io_virtual,
            pending_rerank: false,
        })
    }

    /// Whether the active execution order holds at least one filter.
    #[inline]
    pub(super) fn has_filters(&self) -> bool {
        !self.chain.run_order.is_empty()
    }

    /// Whether any active zero-I/O virtual filter is eligible to run before
    /// fetching physical filter leaves under on-demand (`FilterFirst`) reads.
    #[inline]
    pub(super) fn has_active_zero_io_virtual_filters(&self) -> bool {
        self.has_active_zero_io_virtual
    }
}

/// Configuration governing offload and selective decode for one single-column
/// filter evaluation.
struct SingleColFilter<'a> {
    filter_id: usize,
    /// Generation keying this filter's cached dictionary masks (`0` unless
    /// the filter is dynamic).
    dict_generation: u64,
    col_idx: usize,
    struct_path: &'a [usize],
    try_offload: bool,
    allow_dict: bool,
    exclusive_skip_denom: usize,
    select_denom: usize,
}

/// Runs eligible zero-I/O virtual filters on `win` before requesting physical
/// filter leaves under on-demand (`FilterFirst`) reads.
///
/// Under [`FilterOrder::Adaptive`], partitions active zero-I/O virtual filters
/// ahead of physical filters at clean window start so all active zero-I/O
/// virtual filters run before physical filter I/O. Under [`FilterOrder::Fixed`],
/// runs only the leading active zero-I/O virtual prefix up to the first active
/// physical filter so callback invocation order is preserved.
///
/// Advances `win.filter_progress` as each virtual filter completes, so a later
/// `NeedLeaves` suspend/resume or physical short-read split never re-runs
/// completed virtual filters. When this pass finishes filtering `win` (either
/// by eliminating all rows or because no active physical filter remains),
/// records payload-page survival and pre-LIMIT filter metrics once.
pub(super) fn run_zero_io_virtual_filters_on_window(
    state: &mut DecodeState,
    filters: Option<&mut FilterRuntime>,
    win: &mut RowWindow,
) -> Result<()> {
    let Some(filters) = filters else {
        return Ok(());
    };
    if !win.filters_done() && filters.has_active_zero_io_virtual_filters() {
        filters.run_zero_io_virtual_prepass(state, win)?;
    }
    if win.filters_done() {
        state.record_payload_pages_for_window(win);
        state.record_filtered_window_metrics(win);
    }
    Ok(())
}

/// Runs active filters on `win` if any remain, borrowing `filters` and `state`
/// disjointly, records pre/post-filter payload page survival and pre-LIMIT
/// filter metrics once filters finish, and updates [`FilterOrder::Adaptive`]
/// order at clean window boundaries.
pub(super) fn run_active_filters_on_window(
    state: &mut DecodeState,
    filters: Option<&mut FilterRuntime>,
    win: &mut RowWindow,
    pool: Option<&mut BufPool>,
) -> Result<()> {
    let Some(filters) = filters else {
        return Ok(());
    };
    if !win.filters_done() {
        filters.run_window(state, win, pool)?;
    }
    if win.filters_done() {
        state.record_payload_pages_for_window(win);
        state.record_filtered_window_metrics(win);
    }
    Ok(())
}

/// Records the current generation of dynamic filter `id`, resetting its
/// feedback if the generation advanced since it was last seen.
/// Returns whether it advanced.
fn refresh_dynamic_generation(
    dynamic_generations: &mut [Option<u64>],
    rg_adaptive: &mut [FilterFeedback],
    prior_feedback: &mut [FilterFeedback],
    id: usize,
    generation: u64,
) -> bool {
    let advanced = dynamic_generations[id].is_some_and(|prev| prev != generation);
    if advanced {
        rg_adaptive[id] = FilterFeedback::default();
        if let Some(prior) = prior_feedback.get_mut(id) {
            *prior = FilterFeedback::default();
        }
    }
    dynamic_generations[id] = Some(generation);
    advanced
}

impl FilterStats {
    /// Records one filter runtime measurement for both cross-RG and intra-RG
    /// [`FilterOrder::Adaptive`] ranking.
    fn record_sample(
        &mut self,
        id: usize,
        rows_in: u64,
        rows_out: u64,
        rows_scanned: u64,
        run_nanos: u64,
    ) {
        if let Some(m) = self.metrics.get_mut(id) {
            m.rows_in = m.rows_in.saturating_add(rows_in);
            m.rows_out = m.rows_out.saturating_add(rows_out);
            m.run_nanos = m.run_nanos.saturating_add(run_nanos);
        }
        if let Some(ev) = self.input_rows.get_mut(id) {
            *ev = ev.saturating_add(rows_scanned.max(rows_in));
        }
        if let Some(stat) = self.rg_adaptive.get_mut(id) {
            stat.add_window(rows_in, rows_out, rows_scanned, run_nanos);
        }
    }

    /// Commits a page-level [`FilterStep`] onto `win`, splitting any short-read
    /// tail, narrowing `win.sel`, updating `win.columns[spec.col_idx]` and
    /// view-sharing flags, and recording filter metrics. Returns `Ok(false)` on
    /// [`FilterStep::Fallback`].
    fn apply_filter_step(
        &mut self,
        state: &mut DecodeState,
        win: &mut RowWindow,
        spec: &SingleColFilter<'_>,
        step: FilterStep,
        rows_scanned_all: bool,
        start: Instant,
    ) -> Result<bool> {
        let col_idx = spec.col_idx;
        let want = win.sel.len();
        let (mask, values, peeked) = match step {
            FilterStep::Fallback => return Ok(false),
            FilterStep::Consumed(mask) => (mask, None, false),
            FilterStep::Peeked(mask) => (mask, None, true),
            FilterStep::Selected { mask, values } => (mask, Some(*values), false),
        };
        if mask.is_empty() {
            return Err(chunk_ended(&state.columns[col_idx], state.row_group));
        }
        if mask.len() < want {
            state.split_open_window(win, mask.len());
        }
        let rows_in = win.sel.selected_count() as u64;
        let rows_scanned = if rows_scanned_all {
            win.sel.len() as u64
        } else {
            rows_in
        };
        state.apply_window_mask(win, mask.mask())?;
        if peeked {
            win.peeked = true;
        } else {
            win.columns[col_idx] = match values {
                Some(values) if !win.sel.is_empty() => {
                    debug_assert_eq!(values.len(), win.sel.selected_count());
                    WindowColumn::Selected {
                        col: values,
                        rel_pos: None,
                    }
                }
                _ => WindowColumn::Consumed,
            };
        }
        if col_idx < state.output_columns()
            && is_view_ir_type(&state.columns[col_idx].ir_type)
            && win.columns[col_idx].is_undecoded()
            && !win.shared_view_columns.contains(&col_idx)
        {
            win.shared_view_columns.push(col_idx);
        }
        self.record_window_sample(win, spec.filter_id, rows_in, rows_scanned, start);
        Ok(true)
    }

    /// Runs a single-column filter (compiled predicate or opaque hook) on
    /// `win`, attempting `offload` when the column is flat and undecoded and
    /// falling back to [`DecodeState::prepare_filter_columns`] plus
    /// `match_selected` / `match_dense`.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal helper sharing offload and fallback dispatch for single-column filters"
    )]
    fn run_single_column_filter(
        &mut self,
        chain: &FilterChain,
        state: &mut DecodeState,
        win: &mut RowWindow,
        spec: SingleColFilter<'_>,
        pool: Option<&mut BufPool>,
        offload: impl FnOnce(
            &mut FlatLeafDecoder,
            &IrType,
            &WindowSelection,
            Option<DictFilterCtl<'_>>,
            bool,
        ) -> Result<(FilterStep, bool)>,
        match_selected: impl FnOnce(&IrColumn) -> Result<BitBuf>,
        match_dense: impl FnOnce(&IrColumn, &WindowSelection) -> Result<(BitBuf, bool, u64)>,
    ) -> Result<()> {
        let cur_pos = win
            .next_filter_pos()
            .expect("running filter has active position");
        let exclusive_filter_only = state.is_exclusive_filter_only(spec.col_idx, chain, cur_pos);
        let flat_undecoded = spec.struct_path.is_empty()
            && win.columns[spec.col_idx].is_undecoded()
            && state.columns[spec.col_idx].nested.is_none();

        if flat_undecoded && spec.try_offload {
            state.open_and_flush_column(spec.col_idx)?;
            let col_ty = &state.columns[spec.col_idx].ir_type;
            let dict_key = spec.allow_dict.then(|| DictCacheKey {
                filter_id: spec.filter_id,
                target_type: col_ty.clone(),
                generation: spec.dict_generation,
            });
            let dict = dict_key.as_ref().map(|key| DictFilterCtl {
                mode: self.choose_dict_filter_mode(
                    chain,
                    col_ty,
                    win,
                    &spec,
                    exclusive_filter_only,
                ),
                key,
                budget_bytes: state.dict_filter_budget,
            });
            let start = Instant::now();
            let decoder = state.stage.flat_decoder_mut(spec.col_idx)?;
            let (step, rows_scanned_all) =
                offload(decoder, col_ty, &win.sel, dict, exclusive_filter_only)?;
            if self.apply_filter_step(state, win, &spec, step, rows_scanned_all, start)? {
                return Ok(());
            }
        }

        if !state.prepare_filter_columns(
            chain,
            win,
            &[spec.col_idx],
            flat_undecoded,
            spec.select_denom,
            pool,
        )? {
            return Ok(());
        }
        let rows_in = win.sel.selected_count() as u64;
        let start = Instant::now();
        let rows_scanned = match &win.columns[spec.col_idx] {
            WindowColumn::Selected { col: arr, rel_pos } => {
                debug_assert!(rel_pos.is_none());
                debug_assert!(spec.struct_path.is_empty());
                debug_assert_eq!(arr.len(), win.sel.selected_count());
                let rel_mask = match_selected(arr)?;
                if exclusive_filter_only {
                    win.columns[spec.col_idx] = WindowColumn::Consumed;
                }
                state.apply_relative_mask(win, rel_mask.mask())?;
                rows_in
            }
            WindowColumn::Dense(arr) => {
                let (mask, is_relative, rows_scanned) = match_dense(arr, &win.sel)?;
                if is_relative {
                    state.apply_relative_mask(win, mask.mask())?;
                } else {
                    state.apply_window_mask(win, mask.mask())?;
                }
                rows_scanned
            }
            WindowColumn::Undecoded | WindowColumn::Consumed => {
                unreachable!("filter column decoded")
            }
        };
        self.record_window_sample(win, spec.filter_id, rows_in, rows_scanned, start);
        Ok(())
    }

    /// Runs a compiled single-column predicate (static or dynamic snapshot) on
    /// `win`, offloading onto the flat leaf's page stream when possible and
    /// falling back to selective or dense decode plus [`filter_column`]
    /// otherwise. `dict_generation` keys cached dictionary masks: `0` for a
    /// static predicate, the snapshot generation for a dynamic one.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal helper sharing Pred and Dynamic filter execution"
    )]
    fn run_compiled_pred_filter(
        &mut self,
        chain: &FilterChain,
        state: &mut DecodeState,
        win: &mut RowWindow,
        filter_id: usize,
        dict_generation: u64,
        col_idx: usize,
        struct_path: &[usize],
        compiled: &PhysicalPredicate,
        pool: Option<&mut BufPool>,
    ) -> Result<()> {
        let keeps_all = matches!(compiled.kind, PhysicalPredicateKind::AlwaysTrue);
        if keeps_all || matches!(compiled.kind, PhysicalPredicateKind::AlwaysFalse) {
            let rows_in = win.sel.selected_count() as u64;
            let rows_scanned = win.sel.len() as u64;
            let rows_out = if keeps_all {
                rows_in
            } else {
                win.sel = WindowSelection::None(win.sel.len());
                drop_selected_columns(win);
                0
            };
            self.record_sample(filter_id, rows_in, rows_out, rows_scanned, 0);
            return Ok(());
        }

        let is_null_only = matches!(
            compiled.kind,
            PhysicalPredicateKind::IsNull | PhysicalPredicateKind::IsNotNull
        );
        let is_var_bytes = state.columns[col_idx].ir_type.is_utf8()
            || state.columns[col_idx].ir_type.binary_layout().is_some();
        let spec = SingleColFilter {
            filter_id,
            dict_generation,
            col_idx,
            struct_path,
            try_offload: true,
            allow_dict: state.dictionary_pruning && !is_null_only,
            exclusive_skip_denom: 0,
            select_denom: if is_var_bytes { 2 } else { 8 },
        };
        self.run_single_column_filter(
            chain,
            state,
            win,
            spec,
            pool,
            // Try page-level offload (Null -> Dict -> PLAIN bytes -> PLAIN fixed)
            // before decoding values into a window column.
            |decoder, _col_ty, sel, dict, exclusive_filter_only| {
                let ctl = PredFilterCtl {
                    sel,
                    pred: &compiled.kind,
                    exclusive_filter_only,
                    dict,
                };
                let step = filter_pred(decoder, &ctl, &mut |dict_col| {
                    filter_column(dict_col, None, compiled)
                })?;
                let rows_scanned_all =
                    matches!(step, FilterStep::Consumed(_) | FilterStep::Peeked(_));
                Ok((step, rows_scanned_all))
            },
            |arr| filter_column(arr, None, compiled),
            |arr, sel| {
                let mask = if struct_path.is_empty() {
                    filter_column(arr, None, compiled)?
                } else {
                    struct_leaf(arr, struct_path)?.filter(compiled)?
                };
                Ok((mask, false, sel.len() as u64))
            },
        )
    }

    /// Whether peeking the dictionary keys of the view column that filter
    /// `filter_id` reads pays off: when most rows fail the filter, so the
    /// gather of the few survivors costs less than gathering every row and
    /// comparing views. Unknown until the filter ran on a window, in this row
    /// group or (with adaptive order) an earlier one.
    fn view_peek_pays(&self, chain: &FilterChain, filter_id: usize) -> bool {
        /// Above this pass ratio the second walk over the keys costs more
        /// than the views it saves.
        const MAX_PASS_RATIO: f64 = 0.5;
        let ratio = match self.metrics.get(filter_id) {
            Some(m) if m.rows_in > 0 => Some(m.rows_out as f64 / m.rows_in as f64),
            _ => chain
                .prior_feedback
                .get(filter_id)
                .and_then(FilterFeedback::pass_ratio),
        };
        ratio.is_some_and(|r| r < MAX_PASS_RATIO)
    }

    /// Chooses the [`DictFilterMode`] for running `spec` against a
    /// dictionary-encoded column across both built-in predicates and user
    /// [`ColumnFilter`](crate::filter::ColumnFilter) hooks.
    fn choose_dict_filter_mode(
        &self,
        chain: &FilterChain,
        col_ty: &IrType,
        win: &RowWindow,
        spec: &SingleColFilter<'_>,
        exclusive_filter_only: bool,
    ) -> DictFilterMode {
        let is_view = is_view_ir_type(col_ty);
        if exclusive_filter_only {
            if spec.exclusive_skip_denom > 0
                && !win.sel.is_all()
                && win
                    .sel
                    .selected_count()
                    .saturating_mul(spec.exclusive_skip_denom)
                    <= win.sel.len()
            {
                DictFilterMode::PruneOnly
            } else {
                DictFilterMode::Consume
            }
        } else if matches!(win.sel, WindowSelection::All(_)) {
            DictFilterMode::Select
        } else if win.sel.selected_count().saturating_mul(2) <= win.sel.len()
            || (is_view && !self.view_peek_pays(chain, spec.filter_id))
        {
            DictFilterMode::PruneOnly
        } else {
            DictFilterMode::Peek
        }
    }

    /// Records the sample of filter `filter_id` once its mask is applied to
    /// `win`: `rows_in` rows were selected before it, `rows_scanned` were
    /// examined, and execution started at `start`.
    fn record_window_sample(
        &mut self,
        win: &RowWindow,
        filter_id: usize,
        rows_in: u64,
        rows_scanned: u64,
        start: Instant,
    ) {
        let elapsed = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
        let rows_out = win.sel.selected_count() as u64;
        self.record_sample(filter_id, rows_in, rows_out, rows_scanned, elapsed);
    }

    /// Evaluates a compiled virtual-column predicate on `win` without
    /// materializing a column, using O(1) whole-window keep/drop fast paths
    /// before building a packed mask for partial windows.
    fn run_virtual_pred_filter(
        &mut self,
        state: &DecodeState,
        win: &mut RowWindow,
        filter_id: usize,
        file_row_offset: i64,
        pred: &VirtualPredicate,
    ) -> Result<()> {
        let rows_in = win.sel.selected_count() as u64;
        match &pred.kind {
            VirtualPredicateKind::AlwaysTrue => {
                self.record_sample(filter_id, rows_in, rows_in, rows_in, 0);
                return Ok(());
            }
            VirtualPredicateKind::AlwaysFalse => {
                win.sel = WindowSelection::None(win.sel.len());
                drop_selected_columns(win);
                self.record_sample(filter_id, rows_in, 0, rows_in, 0);
                return Ok(());
            }
            VirtualPredicateKind::Ord(_) => {}
        }

        let start = Instant::now();
        let VirtualPredicateKind::Ord(ord) = &pred.kind else {
            unreachable!("AlwaysTrue/AlwaysFalse returned above");
        };
        match pred.target {
            VirtualColumnKind::RowGroupIndex => {
                let rg_i64 = checked_row_group_index(state.row_group)?;
                if !ord.matches_i64(rg_i64) {
                    win.sel = WindowSelection::None(win.sel.len());
                    drop_selected_columns(win);
                }
            }
            VirtualColumnKind::RowNumber { offset } => {
                eval_row_number_ord_on_window(state, win, file_row_offset, offset, ord)?;
            }
        }
        self.record_window_sample(win, filter_id, rows_in, rows_in, start);
        Ok(())
    }
}

/// Evaluates an `OrdPredicate<i64>` targeting `VirtualColumnKind::RowNumber { offset }`
/// directly against `win.sel` using checked window coordinates.
fn eval_row_number_ord_on_window(
    state: &DecodeState,
    win: &mut RowWindow,
    file_row_offset: i64,
    offset: i64,
    ord: &OrdPredicate<i64>,
) -> Result<()> {
    let view = win.sel.as_view();
    let Some(bounds) = view.selected_bounds() else {
        return Ok(());
    };
    let Some(base) =
        checked_window_row_base(state.row_group, file_row_offset, offset, win.rg_start, view)?
    else {
        return Ok(());
    };
    let min_val = base + bounds.start as i64;
    let max_val = base + (bounds.end - 1) as i64;
    let len = win.sel.len();
    let drop_all = |win: &mut RowWindow| {
        win.sel = WindowSelection::None(len);
        drop_selected_columns(win);
    };

    let keep_match = !ord.is_negated();
    match ord {
        OrdPredicate::Eq(target) | OrdPredicate::NotEq(target) => {
            if *target < min_val || *target > max_val {
                if keep_match {
                    drop_all(win);
                }
                return Ok(());
            }
            let hit = (i128::from(*target) - i128::from(base)) as usize;
            if !win.sel.any_selected_in(hit..hit + 1) {
                if keep_match {
                    drop_all(win);
                }
                return Ok(());
            }
            if win.sel.selected_count() == 1 {
                if !keep_match {
                    drop_all(win);
                }
                return Ok(());
            }
            let mask =
                build_row_number_hits_mask(len, base, std::slice::from_ref(target), keep_match);
            state.apply_window_mask(win, mask.mask())?;
        }
        OrdPredicate::Range { lower, upper } => {
            let lo_val = lower.map_or(min_val, |l| l.max(min_val));
            let hi_val = upper.map_or(max_val, |u| u.min(max_val));
            if lo_val > hi_val {
                drop_all(win);
                return Ok(());
            }
            if lo_val == min_val && hi_val == max_val {
                return Ok(());
            }
            let lo = (i128::from(lo_val) - i128::from(base)) as usize;
            let hi = (i128::from(hi_val) - i128::from(base)) as usize;
            if !win.sel.any_selected_in(lo..hi + 1) {
                drop_all(win);
                return Ok(());
            }
            let mut bb = BitBuilder::new(len);
            bb.append_n(lo, false);
            bb.append_n(hi + 1 - lo, true);
            bb.append_n(len - (hi + 1), false);
            state.apply_window_mask(win, bb.finish_bit_buf().mask())?;
        }
        OrdPredicate::In(sorted) | OrdPredicate::NotIn(sorted) => {
            let lo_pos = sorted.partition_point(|&v| v < min_val);
            let hi_pos = lo_pos + sorted[lo_pos..].partition_point(|&v| v <= max_val);
            let hits = &sorted[lo_pos..hi_pos];
            if hits.is_empty() {
                if keep_match {
                    drop_all(win);
                }
                return Ok(());
            }
            if hits.len() == bounds.end - bounds.start {
                if !keep_match {
                    drop_all(win);
                }
                return Ok(());
            }
            let mask = build_row_number_hits_mask(len, base, hits, keep_match);
            state.apply_window_mask(win, mask.mask())?;
        }
    }
    Ok(())
}

/// Builds a window-length bitmask marking each sorted, unique `v` in `hits`
/// (guaranteed to lie within `base..base + len`) with `match_hit` and all
/// other positions with `!match_hit`.
fn build_row_number_hits_mask(len: usize, base: i64, hits: &[i64], match_hit: bool) -> BitBuf {
    let mut bb = BitBuilder::new(len);
    let mut cursor = 0usize;
    let base_i128 = i128::from(base);
    for &v in hits {
        let idx = (i128::from(v) - base_i128) as usize;
        debug_assert!(idx >= cursor && idx < len);
        bb.append_n(idx - cursor, !match_hit);
        bb.append(match_hit);
        cursor = idx + 1;
    }
    bb.append_n(len - cursor, !match_hit);
    bb.finish_bit_buf()
}

/// Executes one active zero-I/O virtual filter `prog` on `win`, borrowing
/// `FilterRuntime` fields disjointly from `self.chain.plan`.
#[expect(
    clippy::too_many_arguments,
    reason = "borrows FilterRuntime fields disjointly from chain.plan"
)]
fn run_zero_io_virtual_prog(
    stats: &mut FilterStats,
    dynamic_generations: &mut [Option<u64>],
    prior_feedback: &mut [FilterFeedback],
    bindings: &[FilterBinding],
    file_row_offset: i64,
    state: &DecodeState,
    win: &mut RowWindow,
    prog: &CompiledFilter,
    dynamic_gen_changed: &mut bool,
) -> Result<()> {
    match prog {
        CompiledFilter::VirtualPredicate { id, pred } => {
            stats.run_virtual_pred_filter(state, win, *id, file_row_offset, pred)?;
        }
        CompiledFilter::VirtualDynamic { id, source, .. } => {
            let id = *id;
            let snapshot = source.snapshot();
            *dynamic_gen_changed |= refresh_dynamic_generation(
                dynamic_generations,
                &mut stats.rg_adaptive,
                prior_feedback,
                id,
                snapshot.generation,
            );

            // Never cache an empty snapshot across the row group.
            let compiled = prog.compile_virtual_dynamic_snapshot(&snapshot)?;
            if let Some(compiled) = compiled {
                stats.run_virtual_pred_filter(state, win, id, file_row_offset, &compiled)?;
            } else {
                let rows_in = win.sel.selected_count() as u64;
                stats.record_sample(id, rows_in, rows_in, rows_in, 0);
            }
        }
        CompiledFilter::VirtualColumn { id, target, filter } => {
            let rows_in = win.sel.selected_count() as u64;
            let start = Instant::now();
            let col = materialize_virtual_column(
                *target,
                state.row_group,
                file_row_offset,
                win.rg_start,
                win.sel.as_view(),
            )?;
            let mask = run_column_filter(&col, &IrType::Int64, None, filter.as_ref())?;
            state.apply_selected_mask(win, mask.mask())?;
            stats.record_window_sample(win, *id, rows_in, rows_in, start);
        }
        CompiledFilter::Batch {
            id,
            columns,
            filter,
        } => {
            let FilterBinding::Batch {
                schema,
                col_indices,
            } = &bindings[*id]
            else {
                return Err(ParquetError::general("Batch filter binding mismatch"));
            };
            if !col_indices.is_empty() {
                return Err(ParquetError::general(
                    "Zero-I/O virtual batch filter unexpectedly bound physical columns",
                ));
            }
            let rows_in = win.sel.selected_count() as u64;
            let start = Instant::now();
            debug_assert_eq!(columns.virtual_cols.len(), schema.fields().len());
            let mut cols = Vec::with_capacity(columns.virtual_cols.len());
            let view = win.sel.as_view();
            for &kind in &columns.virtual_cols {
                cols.push(materialize_virtual_column(
                    kind,
                    state.row_group,
                    file_row_offset,
                    win.rg_start,
                    view,
                )?);
            }
            let batch = IrBatch::try_new(Arc::clone(schema), cols, win.sel.selected_count())?;
            let mask = run_batch_filter(&batch, filter.as_ref())?;
            state.apply_selected_mask(win, mask.mask())?;
            stats.record_window_sample(win, *id, rows_in, rows_in, start);
        }
        CompiledFilter::Predicate { .. }
        | CompiledFilter::Dynamic { .. }
        | CompiledFilter::Column { .. } => {
            unreachable!("non-virtual filter passed to run_zero_io_virtual_prog");
        }
    }
    Ok(())
}

impl FilterRuntime {
    /// Refreshes generations of all `Dynamic` and `VirtualDynamic` filters in
    /// `self.chain.plan`, invalidating stale feedback for any that advanced.
    fn refresh_all_dynamic_generations(&mut self) -> bool {
        let mut changed = false;
        for prog in self.chain.plan.filters() {
            if let Some(generation) = prog.dynamic_generation() {
                changed |= refresh_dynamic_generation(
                    &mut self.dynamic_generations,
                    &mut self.stats.rg_adaptive,
                    &mut self.chain.prior_feedback,
                    prog.id(),
                    generation,
                );
            }
        }
        changed
    }

    /// Stably partitions active zero-I/O virtual filters ahead of physical
    /// filters in `self.chain.run_order` so on-demand `FilterFirst` runs all
    /// active zero-I/O virtual filters before requesting physical filter
    /// leaves, while preserving adaptive ordering within each group.
    fn partition_zero_io_virtual_first(&mut self) {
        let filters = self.chain.plan.filters();
        let bindings = &self.chain.bindings;
        let skip = &self.chain.skip_filter;
        let mut seen_physical = false;
        let mut needs_partition = false;
        for &idx in &self.chain.run_order {
            let prog = &filters[idx];
            if skip[prog.id()] {
                continue;
            }
            if is_zero_io_virtual_prog(prog, &bindings[prog.id()]) {
                if seen_physical {
                    needs_partition = true;
                    break;
                }
            } else {
                seen_physical = true;
            }
        }
        if !needs_partition {
            return;
        }
        let mut virt = Vec::with_capacity(self.chain.run_order.len());
        let mut phys = Vec::with_capacity(self.chain.run_order.len());
        for &idx in &self.chain.run_order {
            let prog = &filters[idx];
            if !skip[prog.id()] && is_zero_io_virtual_prog(prog, &bindings[prog.id()]) {
                virt.push(idx);
            } else {
                phys.push(idx);
            }
        }
        virt.extend(phys);
        self.chain.run_order = virt;
    }

    /// Records completion of one fully-filtered window and triggers periodic
    /// adaptive reranking when eligible.
    fn finish_filtered_window(&mut self, state: &DecodeState, dynamic_gen_changed: bool) {
        let should_rerank = dynamic_gen_changed || self.pending_rerank;
        self.pending_rerank = false;
        self.windows_filtered = self.windows_filtered.saturating_add(1);
        if should_rerank || self.windows_filtered <= 2 || self.windows_filtered.is_multiple_of(4) {
            self.rerank_filters(state);
        }
    }

    /// Re-ranks `self.chain.run_order` under [`FilterOrder::Adaptive`] from
    /// this row group's feedback, falling back to the prior feedback of filters
    /// without enough samples yet. Does nothing for fixed order, a single
    /// filter, or while a queued window is mid-way through filtering.
    fn rerank_filters(&mut self, state: &DecodeState) {
        let num_filters = self.chain.run_order.len();
        if self.chain.plan.order() != FilterOrder::Adaptive
            || num_filters <= 1
            || !state.can_reorder_filters()
        {
            return;
        }
        let effective: Vec<FilterFeedback> = (0..num_filters)
            .map(|i| {
                if self.stats.rg_adaptive[i].has_min_samples() {
                    self.stats.rg_adaptive[i]
                } else {
                    self.chain
                        .prior_feedback
                        .get(i)
                        .copied()
                        .unwrap_or_default()
                }
            })
            .collect();
        self.chain.run_order = rank_adaptive_filters(&self.chain.cold_keys, &effective);
    }

    /// Runs the leading zero-I/O virtual prefix of `self.chain.run_order` on
    /// `win` before physical filter I/O under on-demand (`FilterFirst`) reads,
    /// stopping at the first active physical filter.
    fn run_zero_io_virtual_prepass(
        &mut self,
        state: &DecodeState,
        win: &mut RowWindow,
    ) -> Result<()> {
        let num_filters = self.chain.run_order.len();
        let mut dynamic_gen_changed = false;

        if win.next_filter_pos() == Some(0) {
            dynamic_gen_changed = self.refresh_all_dynamic_generations();
            if dynamic_gen_changed {
                self.rerank_filters(state);
            }
            if self.chain.plan.order() == FilterOrder::Adaptive && state.can_reorder_filters() {
                self.partition_zero_io_virtual_first();
            }
        }

        while let Some(pos) = win.next_filter_pos() {
            if win.sel.is_empty() {
                win.mark_filters_done();
                break;
            }
            let filter_idx = self.chain.run_order[pos];
            let prog = &self.chain.plan.filters()[filter_idx];
            if self.chain.skip_filter[prog.id()] {
                win.advance_filter(num_filters);
                continue;
            }
            if !is_zero_io_virtual_prog(prog, &self.chain.bindings[prog.id()]) {
                break;
            }
            run_zero_io_virtual_prog(
                &mut self.stats,
                &mut self.dynamic_generations,
                &mut self.chain.prior_feedback,
                &self.chain.bindings,
                self.file_row_offset,
                state,
                win,
                prog,
                &mut dynamic_gen_changed,
            )?;
            win.advance_filter(num_filters);
        }

        if win.filters_done() {
            self.finish_filtered_window(state, dynamic_gen_changed);
        } else if dynamic_gen_changed {
            self.pending_rerank = true;
        }
        Ok(())
    }

    /// Runs active filters on `win` starting at `win.next_filter_pos()`,
    /// preserving `FilterOrder::Fixed` registration order, snapshotting
    /// `DynamicPredicateSource` at window start, sharing decoded columns in
    /// `win.columns`, measuring execution time excluding column decode and
    /// initialization overhead, and periodically reordering under
    /// `FilterOrder::Adaptive`.
    fn run_window(
        &mut self,
        state: &mut DecodeState,
        win: &mut RowWindow,
        mut pool: Option<&mut BufPool>,
    ) -> Result<()> {
        let num_filters = self.chain.run_order.len();
        let mut dynamic_gen_changed = false;

        // Before running window filters from scratch, check if any
        // DynamicPredicateSource generation advanced since setup or the prior window
        // (e.g. during chunk I/O or after hand-off) so stale prior stats are
        // invalidated before selecting window 0's execution order.
        if win.next_filter_pos() == Some(0) {
            dynamic_gen_changed = self.refresh_all_dynamic_generations();
            if dynamic_gen_changed {
                self.rerank_filters(state);
            }
        }

        while let Some(pos) = win.next_filter_pos() {
            if win.sel.is_empty() {
                win.mark_filters_done();
                break;
            }
            let filter_idx = self.chain.run_order[pos];
            let prog = &self.chain.plan.filters()[filter_idx];
            if self.chain.skip_filter[prog.id()] {
                win.advance_filter(num_filters);
                continue;
            }
            match prog {
                CompiledFilter::Predicate { id, pred: compiled } => {
                    let (col_idx, struct_path) = self.chain.single_binding(*id)?;
                    self.stats.run_compiled_pred_filter(
                        &self.chain,
                        state,
                        win,
                        *id,
                        0,
                        col_idx,
                        struct_path,
                        compiled,
                        pool.as_deref_mut(),
                    )?;
                }
                CompiledFilter::Dynamic { id, source, .. } => {
                    let id = *id;
                    // One snapshot per window run: its generation keys the
                    // cached dictionary masks, so it must come from the same
                    // read as the predicate it stands for.
                    let snapshot = source.snapshot();
                    dynamic_gen_changed |= refresh_dynamic_generation(
                        &mut self.dynamic_generations,
                        &mut self.stats.rg_adaptive,
                        &mut self.chain.prior_feedback,
                        id,
                        snapshot.generation,
                    );

                    // Never cache an empty snapshot across the row group.
                    let compiled = prog.compile_dynamic_snapshot(&snapshot)?;
                    if let Some(compiled) = compiled {
                        let (col_idx, struct_path) = self.chain.single_binding(id)?;
                        self.stats.run_compiled_pred_filter(
                            &self.chain,
                            state,
                            win,
                            id,
                            snapshot.generation,
                            col_idx,
                            struct_path,
                            &compiled,
                            pool.as_deref_mut(),
                        )?;
                    } else {
                        let rows_in = win.sel.selected_count() as u64;
                        self.stats.record_sample(id, rows_in, rows_in, rows_in, 0);
                    }
                }
                CompiledFilter::Column { id, filter, target } => {
                    let (col_idx, struct_path) = self.chain.single_binding(*id)?;
                    // Run once on the dictionary page rather than per window.
                    // A hook on Dictionary(K, V) expects the full dictionary
                    // layout, not just the values column.
                    let allow_dict = state.dictionary_pruning
                        && !matches!(state.columns[col_idx].ir_type, IrType::Dict { .. });
                    let spec = SingleColFilter {
                        filter_id: *id,
                        dict_generation: 0,
                        col_idx,
                        struct_path,
                        try_offload: allow_dict,
                        allow_dict,
                        exclusive_skip_denom: 8,
                        select_denom: 2,
                    };
                    self.stats.run_single_column_filter(
                        &self.chain,
                        state,
                        win,
                        spec,
                        pool.as_deref_mut(),
                        |decoder, col_ty, sel, dict, _| {
                            let dict = dict.expect("dictionary offload enabled for column hook");
                            let step = filter_dict_hook(
                                decoder,
                                sel,
                                &dict,
                                filter.passes_null(),
                                &mut |dict_col| {
                                    run_column_filter(dict_col, col_ty, None, filter.as_ref())
                                },
                            )?;
                            Ok((step, false))
                        },
                        |arr| run_column_filter(arr, &target.data_type, None, filter.as_ref()),
                        |arr, sel| {
                            let leaf = struct_leaf(arr, struct_path)?;
                            let rows_in = sel.selected_count() as u64;
                            if sel.is_all() {
                                let mask = run_column_filter(
                                    leaf.column(),
                                    &target.data_type,
                                    leaf.ancestor_mask(),
                                    filter.as_ref(),
                                )?;
                                Ok((mask, false, rows_in))
                            } else {
                                let compact_leaf =
                                    compact_column(leaf.column().clone(), &target.data_type, sel)?;
                                let compact_ancestor = if let Some(mask) = leaf.ancestor_mask() {
                                    match Validity::from_mask(mask)? {
                                        Some(v) => compact_validity(v, sel)?,
                                        None => None,
                                    }
                                } else {
                                    None
                                };
                                let rel_mask = run_column_filter(
                                    &compact_leaf,
                                    &target.data_type,
                                    compact_ancestor.as_ref().map(Validity::mask),
                                    filter.as_ref(),
                                )?;
                                Ok((rel_mask, true, rows_in))
                            }
                        },
                    )?;
                }
                CompiledFilter::VirtualPredicate { .. }
                | CompiledFilter::VirtualDynamic { .. }
                | CompiledFilter::VirtualColumn { .. } => {
                    run_zero_io_virtual_prog(
                        &mut self.stats,
                        &mut self.dynamic_generations,
                        &mut self.chain.prior_feedback,
                        &self.chain.bindings,
                        self.file_row_offset,
                        state,
                        win,
                        prog,
                        &mut dynamic_gen_changed,
                    )?;
                }
                CompiledFilter::Batch {
                    id,
                    columns,
                    filter,
                } => {
                    let FilterBinding::Batch {
                        schema,
                        col_indices,
                    } = &self.chain.bindings[*id]
                    else {
                        return Err(ParquetError::general("Batch filter binding mismatch"));
                    };
                    if !col_indices.is_empty()
                        && !state.prepare_filter_columns(
                            &self.chain,
                            win,
                            col_indices,
                            true,
                            2,
                            pool.as_deref_mut(),
                        )?
                    {
                        win.mark_filters_done();
                        break;
                    }
                    let rows_in = win.sel.selected_count() as u64;
                    let start = Instant::now();
                    debug_assert_eq!(
                        col_indices.len() + columns.virtual_cols.len(),
                        schema.fields().len()
                    );
                    let mut cols = Vec::with_capacity(schema.fields().len());
                    for (&c, field) in col_indices.iter().zip(schema.fields()) {
                        let col = match &win.columns[c] {
                            WindowColumn::Dense(col) => {
                                compact_shared_column(col, field.data_type(), &win.sel)?
                            }
                            WindowColumn::Selected { col, rel_pos } => {
                                debug_assert!(rel_pos.is_none());
                                debug_assert_eq!(col.len(), win.sel.selected_count());
                                col.clone()
                            }
                            WindowColumn::Undecoded | WindowColumn::Consumed => {
                                unreachable!("Batch column decoded")
                            }
                        };
                        cols.push(col);
                    }
                    if !columns.virtual_cols.is_empty() {
                        let view = win.sel.as_view();
                        for &kind in &columns.virtual_cols {
                            cols.push(materialize_virtual_column(
                                kind,
                                state.row_group,
                                self.file_row_offset,
                                win.rg_start,
                                view,
                            )?);
                        }
                    }
                    let batch =
                        IrBatch::try_new(Arc::clone(schema), cols, win.sel.selected_count())?;
                    let mask = run_batch_filter(&batch, filter.as_ref())?;
                    state.apply_selected_mask(win, mask.mask())?;
                    self.stats
                        .record_window_sample(win, *id, rows_in, rows_in, start);
                }
            }
            win.advance_filter(num_filters);
        }

        self.finish_filtered_window(state, dynamic_gen_changed);

        Ok(())
    }
}

/// Drops any `WindowColumn::Selected` entries once `win.sel` becomes empty.
fn drop_selected_columns(win: &mut RowWindow) {
    for col in &mut win.columns {
        if matches!(col, WindowColumn::Selected { .. }) {
            *col = WindowColumn::Consumed;
        }
    }
}

impl DecodeState {
    /// Whether no queued short-read tail is mid-way through filter execution,
    /// so mutating `chain.run_order` cannot skip or duplicate a filter.
    fn can_reorder_filters(&self) -> bool {
        match self.stage.as_open() {
            Some(open) => open
                .pending_windows
                .iter()
                .all(RowWindow::is_filter_boundary),
            None => true,
        }
    }

    /// Whether `col_idx` is a filter-only column not referenced by any later
    /// active filter in `chain.run_order[cur_pos + 1..]`, making
    /// non-materializing page offloads sound.
    fn is_exclusive_filter_only(
        &self,
        col_idx: usize,
        chain: &FilterChain,
        cur_pos: usize,
    ) -> bool {
        if !self.columns[col_idx].usage.is_filter_only() {
            return false;
        }
        for &later_idx in &chain.run_order[cur_pos + 1..] {
            let later_prog = &chain.plan.filters()[later_idx];
            if chain.skip_filter[later_prog.id()] {
                continue;
            }
            match &chain.bindings[later_prog.id()] {
                FilterBinding::Single { col_idx: c, .. } if *c == col_idx => return false,
                FilterBinding::Batch { col_indices, .. } if col_indices.contains(&col_idx) => {
                    return false;
                }
                _ => {}
            }
        }
        true
    }

    /// Decodes (selectively when `allow_selected` holds and survival is at most
    /// `1 / select_denom`, otherwise densely) and materializes `cols` in `win`.
    /// Returns `Ok(false)` when a short-read split leaves `win.sel` empty.
    fn prepare_filter_columns(
        &mut self,
        chain: &FilterChain,
        win: &mut RowWindow,
        cols: &[usize],
        allow_selected: bool,
        select_denom: usize,
        mut pool: Option<&mut BufPool>,
    ) -> Result<bool> {
        if allow_selected && !win.sel.is_all() {
            let dense_threshold_met =
                win.sel.selected_count().saturating_mul(select_denom) <= win.sel.len();
            let cur_pos = win
                .next_filter_pos()
                .expect("running filter has active position");
            for &c in cols {
                if win.columns[c].is_undecoded()
                    && self.columns[c].nested.is_none()
                    && (dense_threshold_met
                        || matches!(self.columns[c].ir_type, IrType::Dict { .. }))
                {
                    let compact_views = !self.is_exclusive_filter_only(c, chain, cur_pos);
                    self.decode_filter_column_selected(win, c, compact_views, pool.as_deref_mut())?;
                    if win.sel.is_empty() {
                        break;
                    }
                }
            }
        }
        if !win.sel.is_empty() && cols.iter().any(|&c| win.columns[c].is_undecoded()) {
            self.ensure_columns_decoded(win, cols, pool)?;
        }
        if win.sel.is_empty() {
            return Ok(false);
        }
        for &c in cols {
            win.columns[c].materialize(&self.columns[c].ir_type)?;
        }
        Ok(true)
    }

    /// Narrows any existing `WindowColumn::Selected` columns in `win` according
    /// to `rel_sel` (whose length equals the prior `selected_count`), deferring
    /// physical gathering via ascending `u16` positions when `col.len() <= 65_536`.
    /// Sparse byte-view columns dropping below 25% cumulative survival are still
    /// compacted eagerly so dead page buffers are released right away.
    fn compact_selected_columns(
        &self,
        win: &mut RowWindow,
        rel_sel: RelativeMask<'_>,
    ) -> Result<()> {
        let rel_len = rel_sel.len();
        let next_len = rel_sel.selected_count();
        if next_len == 0 {
            drop_selected_columns(win);
            return Ok(());
        }
        if next_len == rel_len {
            return Ok(());
        }
        let eager_release_views = next_len.saturating_mul(4) < rel_len;
        let mut owned_rel: Option<WindowSelection> = None;
        for (c, win_col) in win.columns.iter_mut().enumerate() {
            if !matches!(win_col, WindowColumn::Selected { .. }) {
                continue;
            }
            let WindowColumn::Selected { col, rel_pos } =
                std::mem::replace(win_col, WindowColumn::Consumed)
            else {
                unreachable!();
            };
            if col.len() <= MAX_FILTER_WINDOW_ROWS {
                let next_pos = match rel_pos {
                    Some(mut pos) => {
                        debug_assert_eq!(pos.len(), rel_len);
                        compact_u16_in_place(&mut pos, rel_sel);
                        pos
                    }
                    None => {
                        debug_assert_eq!(col.len(), rel_len);
                        collect_u16_positions(next_len, rel_sel)
                    }
                };
                let is_view = is_view_ir_type(&self.columns[c].ir_type);
                if is_view && next_len.saturating_mul(4) < col.len() {
                    let gathered = gather_u16_indices(&col, &self.columns[c].ir_type, &next_pos)?;
                    let compacted = compact_sparse_view_column(gathered, &[], 0, false)?;
                    *win_col = WindowColumn::Selected {
                        col: compacted,
                        rel_pos: None,
                    };
                } else {
                    *win_col = WindowColumn::Selected {
                        col,
                        rel_pos: Some(next_pos),
                    };
                }
            } else {
                let materialized =
                    WindowColumn::materialize_selected(col, &self.columns[c].ir_type, rel_pos)?;
                let rel_view = match rel_sel {
                    RelativeMask::View(view) => view,
                    RelativeMask::Borrowed { mask, .. } => owned_rel
                        .get_or_insert_with(|| WindowSelection::from_mask(mask))
                        .as_view(),
                };
                let mut compacted =
                    compact_column_view(materialized, &self.columns[c].ir_type, rel_view)?;
                if eager_release_views {
                    compacted = compact_sparse_view_column(compacted, &[], 0, false)?;
                }
                *win_col = WindowColumn::Selected {
                    col: compacted,
                    rel_pos: None,
                };
            }
        }
        Ok(())
    }

    /// Intersects `win.sel` with `mask` evaluated over the currently selected
    /// rows of `win` (full-window when `win.sel.is_all()`, relative otherwise).
    fn apply_selected_mask(&self, win: &mut RowWindow, mask: BitSlice<'_>) -> Result<()> {
        if win.sel.is_all() {
            self.apply_window_mask(win, mask)
        } else {
            self.apply_relative_mask(win, mask)
        }
    }

    /// Intersects `win.sel` with full-window `mask` while keeping any existing
    /// `WindowColumn::Selected` columns aligned to `win.sel.selected_count()`.
    fn apply_window_mask(&self, win: &mut RowWindow, mask: BitSlice<'_>) -> Result<()> {
        let has_selected = win
            .columns
            .iter()
            .any(|col| matches!(col, WindowColumn::Selected { .. }));
        if !has_selected {
            win.sel.and_mask(mask);
            return Ok(());
        }
        if matches!(win.sel, WindowSelection::All(_)) {
            assert_eq!(
                mask.len(),
                win.sel.len(),
                "WindowSelection::and_mask_returning_relative length mismatch"
            );
            let selected = mask.valid_count();
            win.sel = WindowSelection::from_mask(mask);
            return self.compact_selected_columns(win, RelativeMask::Borrowed { mask, selected });
        }
        let rel_sel = win.sel.and_mask_returning_relative(mask);
        self.compact_selected_columns(win, RelativeMask::View(rel_sel.as_view()))
    }

    /// Intersects `win.sel` with relative `rel_mask` (length `win.sel.selected_count()`)
    /// while keeping any existing `WindowColumn::Selected` columns aligned.
    fn apply_relative_mask(&self, win: &mut RowWindow, rel_mask: BitSlice<'_>) -> Result<()> {
        let prev_sel = win.sel.selected_count();
        let next_sel = rel_mask.valid_count();
        win.sel.and_relative(rel_mask);
        if next_sel == 0 {
            drop_selected_columns(win);
            return Ok(());
        }
        if next_sel == prev_sel {
            return Ok(());
        }
        self.compact_selected_columns(
            win,
            RelativeMask::Borrowed {
                mask: rel_mask,
                selected: next_sel,
            },
        )
    }
}

/// Borrowed relative narrowing mask for [`DecodeState::compact_selected_columns`],
/// avoiding [`WindowSelection`] allocation when narrowing `u16` index buffers.
#[derive(Clone, Copy)]
enum RelativeMask<'a> {
    View(SelectionView<'a>),
    Borrowed { mask: BitSlice<'a>, selected: usize },
}

impl RelativeMask<'_> {
    #[inline]
    fn len(self) -> usize {
        match self {
            Self::View(view) => view.len(),
            Self::Borrowed { mask, .. } => mask.len(),
        }
    }

    #[inline]
    fn selected_count(self) -> usize {
        match self {
            Self::View(view) => view.selected_count(),
            Self::Borrowed { selected, .. } => selected,
        }
    }

    #[inline]
    fn for_each_word(self, mut f: impl FnMut(usize, u64)) {
        match self {
            Self::View(SelectionView::Empty(_)) => {}
            Self::View(SelectionView::All(len)) => {
                let full = len / 64;
                for wi in 0..full {
                    f(wi * 64, u64::MAX);
                }
                let rem = len % 64;
                if rem > 0 {
                    f(full * 64, low_bits(rem as u32));
                }
            }
            Self::View(SelectionView::Mask(mask)) => {
                if mask.bit_offset() == 0 {
                    let words = mask.words();
                    let full = mask.len() / 64;
                    for (wi, &word) in words[..full].iter().enumerate() {
                        f(wi * 64, word);
                    }
                    let rem = mask.len() % 64;
                    if rem > 0 {
                        f(full * 64, words[full] & low_bits(rem as u32));
                    }
                } else {
                    let mut base = 0usize;
                    while base < mask.len() {
                        let (word, width) = mask.word_at(base);
                        f(base, word);
                        base += width;
                    }
                }
            }
            Self::Borrowed { mask, .. } => {
                let chunks = BitChunks::new(mask.bytes(), mask.offset(), mask.len());
                let full = chunks.chunk_len();
                for (wi, word) in chunks.iter().enumerate() {
                    f(wi * 64, word);
                }
                let rem = chunks.remainder_len();
                if rem > 0 {
                    f(full * 64, chunks.remainder_bits() & low_bits(rem as u32));
                }
            }
        }
    }
}

/// Compacts deferred `u16` row positions in place across set bit words of
/// `rel_sel`, avoiding per-bit run stitching on scattered filter masks.
#[inline]
fn compact_u16_in_place(pos: &mut Vec<u16>, rel_sel: RelativeMask<'_>) {
    let mut write = 0usize;
    rel_sel.for_each_word(|base, mut word| {
        if word == 0 {
            return;
        }
        if word == u64::MAX {
            if write != base {
                pos.copy_within(base..base + 64, write);
            }
            write += 64;
            return;
        }
        while word != 0 {
            let tz = word.trailing_zeros() as usize;
            pos[write] = pos[base + tz];
            write += 1;
            word &= word - 1;
        }
    });
    pos.truncate(write);
}

/// Collects ascending set bit indices (`< 65_536`) of `rel_sel` via a 64-entry
/// stack buffer so each 64-bit word performs one slice extend without per-bit
/// capacity checks.
#[inline]
fn collect_u16_positions(next_len: usize, rel_sel: RelativeMask<'_>) -> Vec<u16> {
    let mut pos = Vec::with_capacity(next_len);
    let mut tmp = [0u16; 64];
    rel_sel.for_each_word(|base, mut word| {
        if word == 0 {
            return;
        }
        let mut n = 0usize;
        while word != 0 {
            tmp[n & 63] = (base + word.trailing_zeros() as usize) as u16;
            n += 1;
            word &= word - 1;
        }
        pos.extend_from_slice(&tmp[..n]);
    });
    debug_assert_eq!(pos.len(), next_len);
    pos
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
    use std::sync::{Arc, Mutex};

    use par1_format::metadata::{
        ColumnChunkMetadata, DecodedFooter, FileProperties, RowGroupMetadata,
    };
    use par1_format::schema::{GroupType, PrimitiveType, SchemaDescriptor};
    use par1_format::types::{PhysicalType, Repetition};
    use par1_ir::bitmap::BitBuilder;
    use par1_ir::buffer::IrBuf;
    use par1_ir::schema::read::{ReadSchemaOptions, parquet_to_schema};
    use par1_ir::schema::{IrField, IrSchema, IrType};
    use par1_ir::{IrColumn, IrData};

    use super::{
        AdaptiveFeedback, ColdFilterKey, FilterFeedback, FilterRuntime, rank_adaptive_filters,
        run_active_filters_on_window, run_zero_io_virtual_filters_on_window,
    };
    use crate::decode::output::OutputPlan;
    use crate::decode::row_group::{RowGroupDecoder, RowGroupInit};
    use crate::decode::state::{BoundColumn, DecodeState, FilterBinding};
    use crate::decode::window::{FilterProgress, RowWindow, WindowColumn};
    use crate::file::ParquetFooter;
    use crate::file::footer::RowGroupChunkCache;
    use crate::filter::compile::ScanFilterPlan;
    use crate::filter::predicate::CompileContext;
    use crate::filter::{
        DynamicPredicateSource, FilterOrder, ScalarValue, ScanFilter, ValuePredicate, col,
        row_group_index, row_number,
    };
    use crate::selection::{RowSelection, WindowSelection};
    use crate::settings::VirtualColumn;
    use crate::value::ChunkOptions;

    fn feedback(rows_in: u64, rows_out: u64, run_nanos: u64) -> FilterFeedback {
        let mut fb = FilterFeedback::default();
        fb.add_window(rows_in, rows_out, rows_in, run_nanos);
        fb
    }

    struct MutableDyn {
        generation: AtomicU64,
        pred: Mutex<Option<ValuePredicate>>,
    }

    impl MutableDyn {
        fn new(pred: Option<ValuePredicate>) -> Arc<Self> {
            Arc::new(Self {
                generation: AtomicU64::new(0),
                pred: Mutex::new(pred),
            })
        }

        fn set(&self, pred: Option<ValuePredicate>) {
            let mut slot = self.pred.lock().unwrap();
            *slot = pred;
            self.generation.fetch_add(1, AtomicOrdering::Release);
        }
    }

    impl DynamicPredicateSource for MutableDyn {
        fn snapshot(&self) -> crate::filter::PredicateSnapshot {
            let pred = self.pred.lock().unwrap();
            crate::filter::PredicateSnapshot::new(
                self.generation.load(AtomicOrdering::Acquire),
                pred.clone(),
            )
        }

        fn generation(&self) -> u64 {
            self.generation.load(AtomicOrdering::Acquire)
        }
    }

    fn test_virtual_fixture(
        row_counts: &[i64],
    ) -> (ParquetFooter, crate::settings::ResolvedColumns) {
        let c0 = PrimitiveType::builder("id", PhysicalType::INT64)
            .with_repetition(Repetition::REQUIRED)
            .build()
            .unwrap()
            .into();
        let root = GroupType::builder("root")
            .with_fields(vec![c0])
            .build()
            .unwrap();
        let schema = Arc::new(SchemaDescriptor::new(root));
        let mapping =
            parquet_to_schema(&schema, None, &ReadSchemaOptions::default(), None).unwrap();
        let rgs: Vec<RowGroupMetadata> = row_counts
            .iter()
            .map(|&n| {
                RowGroupMetadata::from_columns([ColumnChunkMetadata::default()]).with_num_rows(n)
            })
            .collect();
        let total_rows: i64 = row_counts.iter().copied().sum();
        let footer = ParquetFooter::from_decoded(
            Arc::new(DecodedFooter::new(
                FileProperties::new(2, total_rows, None, None, None),
                schema,
                rgs.into(),
            )),
            100,
        );
        let resolved = crate::settings::ResolvedColumns {
            leaves: mapping.leaves(),
            mapping,
        };
        (footer, resolved)
    }

    fn test_decode_state(row_group: usize, rg_rows: usize, with_selected_col: bool) -> DecodeState {
        let (schema, columns) = if with_selected_col {
            let schema = Arc::new(IrSchema::new(vec![IrField::new(
                "id",
                IrType::Int64,
                false,
            )]));
            let col_descr = Arc::new(par1_format::schema::ColumnDescriptor::new(
                Arc::new(
                    PrimitiveType::builder("id", PhysicalType::INT64)
                        .with_repetition(Repetition::REQUIRED)
                        .build()
                        .unwrap(),
                ),
                0,
                0,
                par1_format::schema::ColumnPath::new(vec!["id".to_string()]),
            ));
            let cols: Arc<[BoundColumn]> =
                Arc::from(vec![BoundColumn::flat(0, col_descr, IrType::Int64)]);
            (schema, cols)
        } else {
            (Arc::new(IrSchema::new(vec![])), Arc::from(Vec::new()))
        };
        let phys_count = columns.len();
        RowGroupDecoder::new(RowGroupInit {
            row_group,
            selection: RowSelection::all(rg_rows),
            output_plan: OutputPlan::new(schema, phys_count, None),
            columns,
            batch_size: 1024,
            batch_bytes: usize::MAX,
            window_rows: 1024,
            options: ChunkOptions::default(),
            filters: None,
            leaf_page_indexes: Vec::new(),
            payload_page_indexes: Vec::new(),
            dictionary_pruning: true,
            dict_filter_budget: 0,
        })
        .state
    }

    fn build_virtual_runtime(
        footer: &ParquetFooter,
        resolved: &crate::settings::ResolvedColumns,
        vcols: &[VirtualColumn],
        filters: &[ScanFilter],
        order: FilterOrder,
        row_group: usize,
        file_row_offset: i64,
    ) -> FilterRuntime {
        let view = footer.view();
        let ctl = CompileContext {
            parquet_schema: view.schema(),
            mapping: &resolved.mapping,
            virtual_columns: vcols,
            utf8_replace: false,
            semantics: crate::settings::PredicateSemantics::new(),
        };
        let plan = Arc::new(ScanFilterPlan::compile(&ctl, filters, order).unwrap());
        let skip_filter = vec![false; plan.filters().len()];
        let bindings: Arc<[FilterBinding]> =
            Arc::from(vec![FilterBinding::Virtual; plan.filters().len()]);
        let mut chunks = RowGroupChunkCache::new();
        let adaptive = AdaptiveFeedback::default();
        FilterRuntime::new(
            plan,
            skip_filter,
            bindings,
            view,
            row_group,
            file_row_offset,
            &mut chunks,
            &adaptive,
        )
        .unwrap()
    }

    fn make_window(rg_start: usize, sel: WindowSelection, columns: Vec<WindowColumn>) -> RowWindow {
        RowWindow {
            rg_start,
            sel,
            pre_filter_sel: None,
            columns,
            filter_progress: FilterProgress::At(0),
            peeked: false,
            filter_accounted: false,
            shared_view_columns: Vec::new(),
        }
    }

    fn sparse_window_selection(len: usize, keep: &[usize]) -> WindowSelection {
        let mut bb = BitBuilder::new(len);
        for i in 0..len {
            bb.append(keep.contains(&i));
        }
        WindowSelection::from_mask(bb.finish_bit_buf().mask())
    }

    #[test]
    fn rank_adaptive_filters_keeps_tier0_virtual_ahead_of_physical() {
        // id 0: physical fixed-width filter (tier 4)
        // id 1: structured virtual filter (tier 0: VirtualPred / VirtualDynamic)
        // id 2: opaque virtual callback (tier 1: VirtualColumn / pure-virtual Batch)
        let keys = [
            ColdFilterKey {
                tier: 4,
                compressed_bytes: 512,
                id: 0,
            },
            ColdFilterKey {
                tier: 0,
                compressed_bytes: 0,
                id: 1,
            },
            ColdFilterKey {
                tier: 1,
                compressed_bytes: 0,
                id: 2,
            },
        ];

        // Tier 0 with 0 drops (Bucket 2) still ranks ahead of a dropping
        // physical filter (Bucket 0), while opaque Tier 1 demotes behind it.
        let stats_bucket2 = [
            feedback(1000, 100, 2000),
            feedback(1000, 1000, 100),
            feedback(1000, 1000, 100),
        ];
        assert_eq!(rank_adaptive_filters(&keys, &stats_bucket2), vec![1, 0, 2]);

        // After VirtualDynamic tightening resets its feedback to unobserved
        // (Bucket 1), it still ranks ahead of a dropping physical filter.
        let stats_bucket1 = [
            feedback(1000, 100, 2000),
            FilterFeedback::default(),
            feedback(1000, 1000, 100),
        ];
        assert_eq!(rank_adaptive_filters(&keys, &stats_bucket1), vec![1, 0, 2]);
    }

    #[test]
    fn rank_adaptive_filters_orders_multiple_tier0_by_bucket() {
        let keys = [
            ColdFilterKey {
                tier: 0,
                compressed_bytes: 0,
                id: 0,
            },
            ColdFilterKey {
                tier: 0,
                compressed_bytes: 0,
                id: 1,
            },
            ColdFilterKey {
                tier: 0,
                compressed_bytes: 0,
                id: 2,
            },
            ColdFilterKey {
                tier: 4,
                compressed_bytes: 128,
                id: 3,
            },
        ];
        // id 0: Tier 0 non-dropping (Bucket 2)
        // id 1: Tier 0 unobserved (Bucket 1)
        // id 2: Tier 0 dropping (Bucket 0)
        // id 3: Tier 4 dropping (Bucket 0) -> still behind all Tier 0 filters
        let stats = [
            feedback(1000, 1000, 100),
            FilterFeedback::default(),
            feedback(1000, 200, 100),
            feedback(1000, 50, 100),
        ];
        assert_eq!(rank_adaptive_filters(&keys, &stats), vec![2, 1, 0, 3]);
    }

    #[test]
    fn filter_runtime_evaluates_static_virtual_pred_directly_on_windows() {
        let (footer, resolved) = test_virtual_fixture(&[20, 20]);
        let vcols = [
            VirtualColumn::row_number_with_offset("rn_pos", 1_000),
            VirtualColumn::row_number_with_offset("rn_neg", -50),
            VirtualColumn::row_group_index("rg"),
        ];

        // Window covers RG 1 (`file_row_offset = 20`), `rg_start = 4`, len = 10 ->
        // 0-based file rows 24..34 (`rn_pos`: 1024..1034, `rn_neg`: -26..-16).
        let run_case = |filters: &[ScanFilter],
                        sel: WindowSelection,
                        use_prepass: bool,
                        order: FilterOrder|
         -> Vec<usize> {
            let mut state = test_decode_state(1, 20, false);
            let mut rt = build_virtual_runtime(&footer, &resolved, &vcols, filters, order, 1, 20);
            assert!(rt.has_active_zero_io_virtual_filters());
            let mut win = make_window(4, sel, Vec::new());
            if use_prepass {
                run_zero_io_virtual_filters_on_window(&mut state, Some(&mut rt), &mut win).unwrap();
            } else {
                run_active_filters_on_window(&mut state, Some(&mut rt), &mut win, None).unwrap();
            }
            assert!(win.filters_done());
            win.sel.selected_indices().collect()
        };

        let sparse = sparse_window_selection(10, &[1, 3, 5, 7, 9]);
        let cases: &[(&str, Vec<ScanFilter>, WindowSelection, Vec<usize>)] = &[
            (
                "always_true",
                vec![row_number().is_not_null().into()],
                WindowSelection::All(10),
                (0..10).collect(),
            ),
            (
                "always_false",
                vec![row_number().is_null().into()],
                WindowSelection::All(10),
                vec![],
            ),
            (
                "rg_eq_match",
                vec![col("rg").eq(1_i64).into()],
                sparse.clone(),
                vec![1, 3, 5, 7, 9],
            ),
            (
                "rg_eq_miss",
                vec![row_group_index().eq(0_i64).into()],
                WindowSelection::All(10),
                vec![],
            ),
            (
                "rn_eq_hit",
                vec![row_number().eq(27_i64).into()],
                WindowSelection::All(10),
                vec![3],
            ),
            (
                "rn_eq_miss_out_of_window",
                vec![row_number().eq(50_i64).into()],
                WindowSelection::All(10),
                vec![],
            ),
            (
                "rn_eq_miss_unselected_sparse",
                vec![row_number().eq(26_i64).into()],
                sparse.clone(),
                vec![],
            ),
            (
                "rn_ne_partial",
                vec![row_number().ne(27_i64).into()],
                sparse.clone(),
                vec![1, 5, 7, 9],
            ),
            (
                "rn_ne_single_selected_drop",
                vec![row_number().ne(27_i64).into()],
                sparse_window_selection(10, &[3]),
                vec![],
            ),
            (
                "rn_ne_miss_out_of_window",
                vec![row_number().ne(50_i64).into()],
                sparse.clone(),
                vec![1, 3, 5, 7, 9],
            ),
            (
                "rn_ne_miss_unselected_sparse",
                vec![row_number().ne(26_i64).into()],
                sparse.clone(),
                vec![1, 3, 5, 7, 9],
            ),
            (
                "rn_range_partial",
                vec![row_number().between(26_i64, 30_i64).into()],
                WindowSelection::All(10),
                vec![2, 3, 4, 5, 6],
            ),
            (
                "rn_range_covers_all_sparse",
                vec![row_number().between(25_i64, 33_i64).into()],
                sparse.clone(),
                vec![1, 3, 5, 7, 9],
            ),
            (
                "rn_range_skips_sparse_gap",
                vec![row_number().between(25_i64, 28_i64).into()],
                sparse_window_selection(10, &[0, 5]),
                vec![],
            ),
            (
                "rn_in_covers_all_bounds",
                vec![row_number().is_in([25_i64, 26, 27]).into()],
                sparse_window_selection(10, &[1, 3]),
                vec![1, 3],
            ),
            (
                "rn_pos_in_and_rn_neg_not_in",
                vec![
                    col("rn_pos").is_in([1_025_i64, 1_027, 1_029, 1_033]).into(),
                    col("rn_neg").not_in([-23_i64, -17]).into(),
                ],
                sparse.clone(),
                vec![1, 5],
            ),
            (
                "rn_not_in_drops_all_bounds",
                vec![row_number().not_in([25_i64, 26, 27]).into()],
                sparse_window_selection(10, &[1, 3]),
                vec![],
            ),
        ];

        for (label, filters, sel, want) in cases {
            for order in [FilterOrder::Fixed, FilterOrder::Adaptive] {
                for use_prepass in [false, true] {
                    assert_eq!(
                        run_case(filters, sel.clone(), use_prepass, order),
                        *want,
                        "mismatch for {label} (order={order:?}, prepass={use_prepass})"
                    );
                }
            }
        }

        // Verify `WindowColumn::Selected` compaction and drop when a static
        // `VirtualPred` narrows or empties a window directly in `FilterRuntime`.
        let mut state = test_decode_state(1, 20, true);
        let mut rt = build_virtual_runtime(
            &footer,
            &resolved,
            &vcols,
            &[row_number().between(26_i64, 29_i64).into()],
            FilterOrder::Fixed,
            1,
            20,
        );
        let vals = IrColumn::try_new(
            IrData::from_scalar(IrBuf::from_vec((24_i64..34).collect::<Vec<_>>())),
            0,
            10,
            None,
        )
        .unwrap();
        let mut win = make_window(
            4,
            WindowSelection::All(10),
            vec![WindowColumn::Selected {
                col: vals,
                rel_pos: None,
            }],
        );
        run_active_filters_on_window(&mut state, Some(&mut rt), &mut win, None).unwrap();
        assert_eq!(
            win.sel.selected_indices().collect::<Vec<_>>(),
            vec![2, 3, 4, 5]
        );
        match &mut win.columns[0] {
            WindowColumn::Selected { col, rel_pos } => {
                let gathered = WindowColumn::materialize_selected(
                    col.clone(),
                    &IrType::Int64,
                    rel_pos.clone(),
                )
                .unwrap();
                assert_eq!(
                    gathered.as_scalar_slice::<i64>().unwrap(),
                    &[26_i64, 27, 28, 29]
                );
            }
            other => panic!("expected compacted Selected column, got {other:?}"),
        }

        // Dropping every remaining row turns `WindowColumn::Selected` into `Consumed`.
        let mut rt_empty = build_virtual_runtime(
            &footer,
            &resolved,
            &vcols,
            &[row_number().eq(999_i64).into()],
            FilterOrder::Fixed,
            1,
            20,
        );
        let vals2 = IrColumn::try_new(
            IrData::from_scalar(IrBuf::from_vec((0_i64..10).collect::<Vec<_>>())),
            0,
            10,
            None,
        )
        .unwrap();
        let mut win_empty = make_window(
            4,
            WindowSelection::All(10),
            vec![WindowColumn::Selected {
                col: vals2,
                rel_pos: None,
            }],
        );
        run_active_filters_on_window(&mut state, Some(&mut rt_empty), &mut win_empty, None)
            .unwrap();
        assert!(win_empty.sel.is_empty());
        assert!(matches!(win_empty.columns[0], WindowColumn::Consumed));
    }

    #[test]
    fn filter_runtime_evaluates_virtual_dynamic_and_tightening_directly() {
        let (footer, resolved) = test_virtual_fixture(&[30, 30]);
        let vcols = [VirtualColumn::row_number_with_offset("rn_pos", 100)];

        for order in [FilterOrder::Fixed, FilterOrder::Adaptive] {
            let dyn_rn = MutableDyn::new(None);
            let dyn_rg = MutableDyn::new(Some(ValuePredicate::Eq(ScalarValue::Int64(1))));
            let filters = vec![
                ScanFilter::from(col("rn_pos").ge(132_i64)),
                ScanFilter::dynamic(
                    row_number(),
                    Arc::clone(&dyn_rn) as Arc<dyn DynamicPredicateSource>,
                ),
                ScanFilter::dynamic(
                    row_group_index(),
                    Arc::clone(&dyn_rg) as Arc<dyn DynamicPredicateSource>,
                ),
            ];
            let mut state = test_decode_state(1, 30, false);
            let mut rt = build_virtual_runtime(&footer, &resolved, &vcols, &filters, order, 1, 30);

            // Window 0 (rg_start = 0, file rows 30..40, rn_pos 130..140):
            // static `rn_pos >= 132` keeps 2..10; `dyn_rn` is None; `dyn_rg == 1` matches.
            let mut w0 = make_window(0, WindowSelection::All(10), Vec::new());
            run_active_filters_on_window(&mut state, Some(&mut rt), &mut w0, None).unwrap();
            assert_eq!(
                w0.sel.selected_indices().collect::<Vec<_>>(),
                (2..10).collect::<Vec<_>>()
            );
            assert_eq!(rt.dynamic_generations[1], Some(0));

            // Tighten `dyn_rn` to `row_number() <= 45` before Window 1 (file rows 40..50).
            dyn_rn.set(Some(ValuePredicate::Range {
                lower: None,
                upper: Some((ScalarValue::Int64(45), true)),
            }));
            let mut w1 = make_window(10, WindowSelection::All(10), Vec::new());
            run_zero_io_virtual_filters_on_window(&mut state, Some(&mut rt), &mut w1).unwrap();
            assert!(w1.filters_done());
            assert_eq!(
                w1.sel.selected_indices().collect::<Vec<_>>(),
                vec![0, 1, 2, 3, 4, 5]
            );
            assert_eq!(rt.dynamic_generations[1], Some(1));

            // Tighten `dyn_rg` to `row_group_index() != 1` before Window 2 (file rows 50..60):
            // eliminates entire window cleanly.
            dyn_rg.set(Some(ValuePredicate::NotEq(ScalarValue::Int64(1))));
            let mut w2 = make_window(20, WindowSelection::All(10), Vec::new());
            run_active_filters_on_window(&mut state, Some(&mut rt), &mut w2, None).unwrap();
            assert!(w2.sel.is_empty());
            assert_eq!(rt.dynamic_generations[2], Some(1));

            // Window evaluator directly returns `Err` when `offset + file_row_offset + rg_start + max_rel`
            // overflows `i64`.
            let overflow_filters = vec![ScanFilter::from(col("rn_pos").ge(0_i64))];
            let mut overflow_state = test_decode_state(1, 30, false);
            let mut overflow_rt = build_virtual_runtime(
                &footer,
                &resolved,
                &vcols,
                &overflow_filters,
                order,
                1,
                i64::MAX - 50,
            );
            let mut w_ovf = make_window(0, WindowSelection::All(10), Vec::new());
            let err = run_active_filters_on_window(
                &mut overflow_state,
                Some(&mut overflow_rt),
                &mut w_ovf,
                None,
            )
            .unwrap_err();
            assert!(matches!(
                err.kind(),
                par1_format::errors::ParquetErrorKind::General(_)
            ));
        }
    }
}
