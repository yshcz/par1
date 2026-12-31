//! Cross-row-group and cross-file adaptive feedback ([`AdaptiveFeedback`]).

use super::metrics::FilterMetrics;
use super::ranking::{ColdStartKey, FilterFeedback, rank_adaptive_filters};
use crate::filter::compile::{CompiledFilter, ScanFilterPlan};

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
    pub(crate) fn filters(&self) -> &[FilterFeedback] {
        &self.filters
    }

    /// Computes the initial adaptive filter order for a new row group using
    /// cross-row-group feedback and `cold_keys`.
    pub(crate) fn rank_filters(&self, cold_keys: &[ColdStartKey]) -> Vec<usize> {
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
