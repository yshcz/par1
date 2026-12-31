//! Per-row-group filter metric counters, intra-row-group adaptive accumulators,
//! and dynamic-filter generation tracking ([`FilterRecorder`]).

use std::time::Instant;

use super::super::window::RowWindow;
use crate::adaptive::{FilterFeedback, FilterMetrics};

/// Mutable per-filter counters kept separate from
/// [`RowGroupFilterPlan`](super::plan::RowGroupFilterPlan) so filter
/// execution can borrow the plan immutably while recording samples.
#[derive(Debug)]
pub(in super::super) struct FilterRecorder {
    /// Per-filter runtime counters for this row group, indexed by registration
    /// order (`0..num_filters`), merged into adaptive feedback on row-group
    /// completion.
    pub(in super::super) metrics: Vec<FilterMetrics>,
    /// Per-filter scanned row counts aligned with `metrics`.
    pub(in super::super) input_rows: Vec<u64>,
    /// Intra-RG cumulative adaptive stats per filter (reset per filter when a
    /// `DynamicPredicateSource` generation changes).
    pub(super) rg_adaptive: Vec<FilterFeedback>,
}

/// Records the current generation of dynamic filter `id`, resetting its
/// feedback if the generation advanced since it was last seen.
/// Returns whether it advanced.
pub(super) fn refresh_dynamic_generation(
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

impl FilterRecorder {
    /// Records one filter runtime measurement for both cross-RG and intra-RG
    /// [`FilterOrder::Adaptive`](crate::FilterOrder::Adaptive) ranking.
    pub(super) fn record_sample(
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

    /// Records the sample of filter `filter_id` once its mask is applied to
    /// `win`: `rows_in` rows were selected before it, `rows_scanned` were
    /// examined, and execution started at `start`.
    pub(super) fn record_window_sample(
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
}
