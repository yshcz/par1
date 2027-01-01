//! Single-column filter execution, dictionary/page offload selection, and
//! selective decode fallback.

use std::time::Instant;

use par1_format::errors::Result;
use par1_ir::buffer::BufPool;
use par1_ir::schema::IrType;
use par1_ir::{BitBuf, IrColumn};

use super::super::state::{DecodeState, chunk_ended};
use super::super::window::{RowWindow, WindowColumn};
use super::is_view_ir_type;
use super::plan::RowGroupFilterPlan;
use super::recorder::{FilterRecorder, SampleMode};
use crate::adaptive::FilterFeedback;
use crate::filter::eval::materialized::{filter_column, struct_leaf};
use crate::filter::predicate::{PhysicalPredicate, PhysicalPredicateKind};
use crate::leaf::FlatLeafDecoder;
use crate::page_filter::{
    DictCacheKey, DictFilterMode, DictFilterOptions, PageFilterOutcome, PageFilterRequest,
    filter_pred,
};
use crate::selection::WindowSelection;

/// Configuration governing offload and selective decode for one single-column
/// filter evaluation.
pub(super) struct ColumnFilterSpec<'a> {
    pub(super) filter_id: usize,
    /// Sub-predicate index keying cached dictionary masks (`0` for standalone
    /// filters; distinct per conjunction term or prefilter within one
    /// `CompiledFilter::Expr`).
    pub(super) dict_sub_id: usize,
    /// Generation keying cached dictionary masks (`0` unless dynamic).
    pub(super) dict_generation: u64,
    pub(super) col_idx: usize,
    pub(super) struct_path: &'a [usize],
    pub(super) try_offload: bool,
    pub(super) allow_dict: bool,
    /// When `false`, forces `exclusive_filter_only = false` so non-materializing
    /// `Consume` offloads never discard column values needed by a later sub-step
    /// inside the same `CompiledFilter::Expr`.
    pub(super) allow_exclusive: bool,
    pub(super) sample_mode: SampleMode,
    pub(super) exclusive_skip_denom: usize,
    pub(super) select_denom: usize,
}

/// Commits a page-level [`PageFilterOutcome`] onto `win`, splitting any short-read
/// tail, narrowing `win.sel`, updating `win.columns[spec.col_idx]` and
/// view-sharing flags, and recording filter metrics. Returns `Ok(None)` on
/// [`PageFilterOutcome::Fallback`] or `Ok(Some((rows_in, rows_out)))` otherwise.
fn apply_filter_step(
    stats: &mut FilterRecorder,
    state: &mut DecodeState,
    win: &mut RowWindow,
    spec: &ColumnFilterSpec<'_>,
    step: PageFilterOutcome,
    rows_scanned_all: bool,
    start: Instant,
) -> Result<Option<(u64, u64)>> {
    let col_idx = spec.col_idx;
    let want = win.sel.len();
    let (mask, values, peeked) = match step {
        PageFilterOutcome::Fallback => return Ok(None),
        PageFilterOutcome::Consumed(mask) => (mask, None, false),
        PageFilterOutcome::Peeked(mask) => (mask, None, true),
        PageFilterOutcome::Selected { mask, values } => (mask, Some(*values), false),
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
    let rows_out = win.sel.selected_count() as u64;
    stats.record_window_sample_with_mode(
        win,
        spec.filter_id,
        rows_in,
        rows_scanned,
        start,
        spec.sample_mode,
    );
    Ok(Some((rows_in, rows_out)))
}

/// Runs a single-column filter (compiled predicate or opaque hook) on
/// `win`, attempting `offload` when the column is flat and undecoded and
/// falling back to [`DecodeState::prepare_filter_columns`] plus
/// `match_selected` / `match_dense`. Returns `(rows_in, rows_out)`.
#[expect(
    clippy::too_many_arguments,
    reason = "internal helper sharing offload and fallback dispatch for single-column filters"
)]
pub(super) fn run_single_column_filter(
    stats: &mut FilterRecorder,
    chain: &RowGroupFilterPlan,
    state: &mut DecodeState,
    win: &mut RowWindow,
    spec: ColumnFilterSpec<'_>,
    pool: Option<&mut BufPool>,
    offload: impl FnOnce(
        &mut FlatLeafDecoder,
        &IrType,
        &WindowSelection,
        Option<DictFilterOptions<'_>>,
        bool,
    ) -> Result<(PageFilterOutcome, bool)>,
    match_selected: impl FnOnce(&IrColumn) -> Result<BitBuf>,
    match_dense: impl FnOnce(&IrColumn, &WindowSelection) -> Result<(BitBuf, bool, u64)>,
) -> Result<(u64, u64)> {
    let cur_pos = win
        .next_filter_pos()
        .expect("running filter has active position");
    let exclusive_filter_only =
        spec.allow_exclusive && state.is_exclusive_filter_only(spec.col_idx, chain, cur_pos);
    let flat_undecoded = spec.struct_path.is_empty()
        && win.columns[spec.col_idx].is_undecoded()
        && state.columns[spec.col_idx].nested.is_none();

    if flat_undecoded && spec.try_offload {
        state.open_and_flush_column(spec.col_idx)?;
        let col_ty = &state.columns[spec.col_idx].ir_type;
        let dict_key = spec.allow_dict.then(|| DictCacheKey {
            filter_id: spec.filter_id,
            sub_id: spec.dict_sub_id,
            target_type: col_ty.clone(),
            generation: spec.dict_generation,
        });
        let dict = dict_key.as_ref().map(|key| DictFilterOptions {
            mode: choose_dict_filter_mode(stats, chain, col_ty, win, &spec, exclusive_filter_only),
            key,
            budget_bytes: state.dict_filter_budget,
        });
        let start = Instant::now();
        let decoder = state.stage.flat_decoder_mut(spec.col_idx)?;
        let (step, rows_scanned_all) =
            offload(decoder, col_ty, &win.sel, dict, exclusive_filter_only)?;
        if let Some(counts) =
            apply_filter_step(stats, state, win, &spec, step, rows_scanned_all, start)?
        {
            return Ok(counts);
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
        return Ok((0, 0));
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
    let rows_out = win.sel.selected_count() as u64;
    stats.record_window_sample_with_mode(
        win,
        spec.filter_id,
        rows_in,
        rows_scanned,
        start,
        spec.sample_mode,
    );
    Ok((rows_in, rows_out))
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
pub(super) fn run_compiled_pred_filter(
    stats: &mut FilterRecorder,
    chain: &RowGroupFilterPlan,
    state: &mut DecodeState,
    win: &mut RowWindow,
    filter_id: usize,
    dict_generation: u64,
    col_idx: usize,
    struct_path: &[usize],
    compiled: &PhysicalPredicate,
    pool: Option<&mut BufPool>,
) -> Result<()> {
    run_compiled_pred_filter_with_mode(
        stats,
        chain,
        state,
        win,
        filter_id,
        0,
        dict_generation,
        col_idx,
        struct_path,
        compiled,
        true,
        SampleMode::Standalone,
        pool,
    )?;
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal helper sharing Pred, Dynamic, Conjunction, and prefilter execution"
)]
pub(super) fn run_compiled_pred_filter_with_mode(
    stats: &mut FilterRecorder,
    chain: &RowGroupFilterPlan,
    state: &mut DecodeState,
    win: &mut RowWindow,
    filter_id: usize,
    dict_sub_id: usize,
    dict_generation: u64,
    col_idx: usize,
    struct_path: &[usize],
    compiled: &PhysicalPredicate,
    allow_exclusive: bool,
    sample_mode: SampleMode,
    pool: Option<&mut BufPool>,
) -> Result<(u64, u64)> {
    let keeps_all = matches!(compiled.kind, PhysicalPredicateKind::AlwaysTrue);
    if keeps_all || matches!(compiled.kind, PhysicalPredicateKind::AlwaysFalse) {
        let rows_in = win.sel.selected_count() as u64;
        let rows_scanned = win.sel.len() as u64;
        let rows_out = if keeps_all {
            rows_in
        } else {
            state.clear_window_selection(win);
            0
        };
        stats.record_sample_with_mode(filter_id, rows_in, rows_out, rows_scanned, 0, sample_mode);
        return Ok((rows_in, rows_out));
    }

    let is_null_only = matches!(
        compiled.kind,
        PhysicalPredicateKind::IsNull | PhysicalPredicateKind::IsNotNull
    );
    let is_var_bytes = state.columns[col_idx].ir_type.is_utf8()
        || state.columns[col_idx].ir_type.binary_layout().is_some();
    let spec = ColumnFilterSpec {
        filter_id,
        dict_sub_id,
        dict_generation,
        col_idx,
        struct_path,
        try_offload: true,
        allow_dict: state.dictionary_pruning && !is_null_only,
        allow_exclusive,
        sample_mode,
        exclusive_skip_denom: 0,
        select_denom: if is_var_bytes { 2 } else { 8 },
    };
    run_single_column_filter(
        stats,
        chain,
        state,
        win,
        spec,
        pool,
        // Try page-level offload (Null -> Dict -> PLAIN bytes -> PLAIN fixed)
        // before decoding values into a window column.
        |decoder, _col_ty, sel, dict, exclusive_filter_only| {
            let ctl = PageFilterRequest {
                sel,
                pred: &compiled.kind,
                exclusive_filter_only,
                dict,
            };
            let step = filter_pred(decoder, &ctl, &mut |dict_col| {
                filter_column(dict_col, None, compiled)
            })?;
            let rows_scanned_all = matches!(
                step,
                PageFilterOutcome::Consumed(_) | PageFilterOutcome::Peeked(_)
            );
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
fn view_peek_pays(stats: &FilterRecorder, chain: &RowGroupFilterPlan, filter_id: usize) -> bool {
    /// Above this pass ratio the second walk over the keys costs more
    /// than the views it saves.
    const MAX_PASS_RATIO: f64 = 0.5;
    let ratio = match stats.metrics.get(filter_id) {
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
    stats: &FilterRecorder,
    chain: &RowGroupFilterPlan,
    col_ty: &IrType,
    win: &RowWindow,
    spec: &ColumnFilterSpec<'_>,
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
        || (is_view && !view_peek_pays(stats, chain, spec.filter_id))
    {
        DictFilterMode::PruneOnly
    } else {
        DictFilterMode::Peek
    }
}
