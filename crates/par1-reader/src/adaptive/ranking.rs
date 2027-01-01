//! Cold-start filter ordering keys, per-filter runtime statistics, and
//! cost-per-drop adaptive filter ranking.

use std::cmp::Ordering;

use super::metrics::FilterMetrics;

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
/// - tier 0: structured virtual predicate (`VirtualPredicate`, `VirtualDynamic`)
/// - tier 1: opaque virtual callback (`VirtualColumn`, pure-virtual `Batch`)
/// - tier 2: `IsNull` / `IsNotNull` (or constant-folded) single-column predicate
/// - tier 3: dictionary-encoded single-column predicate
/// - tier 4: fixed-width single-column predicate
/// - tier 5: variable-width (`BYTE_ARRAY`) single-column predicate
/// - tier 6: `ScanFilter::Column` (`ColumnFilter` callback)
/// - tier 7: physical or mixed `ScanFilter::Batch` (`BatchFilter` callback)
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct ColdStartKey {
    pub(crate) tier: u8,
    pub(crate) compressed_bytes: u64,
    pub(crate) id: usize,
}

/// Decayed or cumulative runtime filter sample used by adaptive filter ranking.
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct FilterFeedback {
    pub(crate) rows_in: f64,
    pub(crate) rows_dropped: f64,
    pub(crate) rows_scanned: f64,
    pub(crate) run_nanos: f64,
}

impl FilterFeedback {
    /// Returns whether no valid input rows have been observed yet.
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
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
    pub(crate) fn sanitized(self) -> Self {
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
    pub(crate) fn add_window(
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
        self.bound_accum();
    }

    /// Folds incremental drops and elapsed time from a continuation sub-step
    /// of a multi-step expression filter without inflating `rows_in`.
    pub(crate) fn add_continuation(&mut self, rows_dropped: u64, run_nanos: u64) {
        self.rows_dropped = (self.rows_dropped + rows_dropped as f64).min(self.rows_in);
        self.run_nanos += run_nanos as f64;
        self.bound_accum();
    }

    /// Folds `other` into `self` with exponential decay ([`DECAY`]), ignoring
    /// empty or invalid inputs and keeping all accumulators bounded.
    pub(crate) fn merge_decayed(&mut self, other: Self) {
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
    pub(crate) fn merge_row_group(&mut self, metrics: &FilterMetrics, scanned_rows: u64) {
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
    pub(crate) fn has_min_samples(&self) -> bool {
        self.rows_in.is_finite() && self.rows_in >= MIN_ADAPTIVE_SAMPLES
    }

    /// The fraction of input rows that passed, once any row was observed.
    pub(crate) fn pass_ratio(&self) -> Option<f64> {
        let fb = self.sanitized();
        (!fb.is_empty()).then(|| (1.0 - fb.rows_dropped / fb.rows_in).clamp(0.0, 1.0))
    }
}

/// Ranks filter indices (`0..cold_keys.len()`) for adaptive ordering:
///
/// Tier 0 structured virtual predicates (`VirtualPredicate`, `VirtualDynamic`)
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
    cold_keys: &[ColdStartKey],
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
    cold_keys: &[ColdStartKey],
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
