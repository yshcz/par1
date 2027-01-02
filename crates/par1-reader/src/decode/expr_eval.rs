//! Lazy, short-circuiting window evaluator for compound [`WindowExprPlan`]s.
//!
//! Evaluates declarative three-valued [`WindowExprNode`] trees directly against
//! [`DecodeState`] and [`RowWindow`] without assembling an intermediate
//! `IrBatch`:
//! - Short-circuits `AND` and `OR` once every active row in the window is
//!   decided, leaving unvisited columns `WindowColumn::Undecoded` so their
//!   pages skip in O(1) via `pending_skips`.
//! - Skips three-valued `known` (`IsNotNull`) tracking outside any enclosing
//!   `NOT`, where Kleene `AND`/`OR` cannot distinguish `FALSE` from `UNKNOWN`
//!   for top-level `WHERE` survival.
//! - Offloads exclusive filter-only flat leaves directly to
//!   [`crate::page_filter::filter_pred`] in `Consume` mode over the narrowed
//!   active selection, storing splittable per-leaf [`TruthMask`]s on
//!   [`RowWindow`] so later short-read splits never re-read a consumed column.
//! - Compacts sparse active subsets before invoking expensive predicates
//!   (`LIKE`, `Contains`, `BboxIntersects`, etc.) on already-decoded or shared
//!   columns.
//! - Restarts cleanly on the head slice if a lazy column decode or page offload
//!   triggers `split_open_window`, reusing already-decoded columns and cached
//!   leaf masks without re-decoding.

use std::borrow::Cow;
use std::time::Instant;

use par1_format::errors::{ParquetError, Result};
use par1_ir::bit::BitChunks;
use par1_ir::buffer::BufPool;
use par1_ir::schema::IrType;
use par1_ir::{BitBuf, BitSlice, IrColumn, IrData, Validity};

use super::filters::{RowGroupFilterPlan, is_view_ir_type};
use super::state::{DecodeState, chunk_ended};
use super::window::{RowWindow, WindowColumn};
use crate::filter::FilterOrder;
use crate::filter::eval::eval_virtual_leaf_mask;
use crate::filter::eval::materialized::struct_leaf;
use crate::filter::plan::{WindowExprLeaf, WindowExprNode, WindowExprPlan};
use crate::filter::predicate::PhysicalPredicateKind;
use crate::filter::truth::TruthMask;
use crate::page_filter::{
    DictCacheKey, DictFilterMode, DictFilterOptions, PageFilterOutcome, PageFilterRequest,
    filter_pred,
};
use crate::selection::WindowSelection;
use crate::transform::{compact_shared_column, compact_validity};

/// Reusable per-row-group scratch stacks for [`eval_physical_window_expr`],
/// avoiding fresh `Vec` allocations on every row window.
#[derive(Default)]
pub(super) struct ExprEvalScratch {
    vals: Vec<TruthMask>,
    active_stack: Vec<(BitBuf, usize)>,
}

impl std::fmt::Debug for ExprEvalScratch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExprEvalScratch")
            .field("vals_cap", &self.vals.capacity())
            .field("active_cap", &self.active_stack.capacity())
            .finish()
    }
}

#[expect(
    clippy::large_enum_variant,
    reason = "transient stack return value never stored in collections"
)]
enum LeafEval {
    Mask(TruthMask),
    SplitRestart,
    EmptyHead,
}

/// Evaluates `plan` over `win`'s surviving rows lazily with three-valued
/// short-circuiting.
///
/// Returns `Ok(None)` if a lazy column short-read split leaves `win.sel`
/// empty (with the tail already pushed onto `pending_windows`). Otherwise
/// returns `Ok(Some((mask, eval_nanos)))` where `mask.len() ==
/// win.sel.selected_count()` and `eval_nanos` measures predicate evaluation
/// and truth-mask combining excluding column decoding overhead (zero when
/// top-level adaptive filter ranking is inactive or single-filter).
#[expect(
    clippy::too_many_arguments,
    reason = "internal evaluator threading filter cache keys, decode state, pool, and scratch"
)]
pub(super) fn eval_physical_window_expr(
    filter_id: usize,
    dict_sub_id_base: usize,
    dict_generation: u64,
    plan: &WindowExprPlan,
    chain: &RowGroupFilterPlan,
    state: &mut DecodeState,
    win: &mut RowWindow,
    file_row_offset: i64,
    mut pool: Option<&mut BufPool>,
    scratch: &mut ExprEvalScratch,
) -> Result<Option<(BitBuf, u64)>> {
    let measure_eval =
        chain.scan_plan.order() == FilterOrder::Adaptive && chain.run_order.len() > 1;
    let total_start = measure_eval.then(Instant::now);
    let mut decode_nanos: u64 = 0;

    loop {
        if win.sel.is_empty() {
            win.expr_leaf_masks.clear();
            return Ok(None);
        }
        match eval_window_pass(
            filter_id,
            dict_sub_id_base,
            dict_generation,
            plan,
            chain,
            state,
            win,
            file_row_offset,
            pool.as_deref_mut(),
            scratch,
            measure_eval,
            &mut decode_nanos,
        )? {
            LeafEval::Mask(mask) => {
                win.expr_leaf_masks.clear();
                let eval_nanos =
                    total_start.map_or(0, |t0| elapsed_nanos(t0).saturating_sub(decode_nanos));
                return Ok(Some((mask.into_selection(), eval_nanos)));
            }
            LeafEval::SplitRestart => {}
            LeafEval::EmptyHead => {
                win.expr_leaf_masks.clear();
                return Ok(None);
            }
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal iterative evaluator threading filter keys, decode state, pool, and scratch"
)]
fn eval_window_pass(
    filter_id: usize,
    dict_sub_id_base: usize,
    dict_generation: u64,
    plan: &WindowExprPlan,
    chain: &RowGroupFilterPlan,
    state: &mut DecodeState,
    win: &mut RowWindow,
    file_row_offset: i64,
    mut pool: Option<&mut BufPool>,
    scratch: &mut ExprEvalScratch,
    measure_eval: bool,
    decode_nanos: &mut u64,
) -> Result<LeafEval> {
    enum Frame<'a> {
        Enter {
            node: &'a WindowExprNode,
            top_level_where: bool,
        },
        ApplyNot {
            top_level_where: bool,
        },
        StepAnd {
            children: &'a [WindowExprNode],
            next_idx: usize,
            top_level_where: bool,
            has_pushed_active: bool,
        },
        StepOr {
            children: &'a [WindowExprNode],
            next_idx: usize,
            top_level_where: bool,
            has_pushed_active: bool,
        },
    }

    let n = win.sel.selected_count();
    let mut work = Vec::with_capacity(8);
    work.push(Frame::Enter {
        node: plan.root(),
        top_level_where: true,
    });
    scratch.vals.clear();
    scratch.active_stack.clear();

    while let Some(frame) = work.pop() {
        match frame {
            Frame::Enter {
                node,
                top_level_where,
            } => match node {
                WindowExprNode::Literal(Some(v)) => scratch.vals.push(TruthMask::constant(n, *v)),
                WindowExprNode::Literal(None) => scratch.vals.push(if top_level_where {
                    TruthMask::constant(n, false)
                } else {
                    TruthMask::unknown(n)
                }),
                WindowExprNode::Leaf(leaf) => {
                    let active = scratch
                        .active_stack
                        .last()
                        .map(|(buf, count)| (buf.mask(), *count));
                    match eval_leaf(
                        filter_id,
                        dict_sub_id_base,
                        dict_generation,
                        leaf,
                        plan,
                        chain,
                        state,
                        win,
                        file_row_offset,
                        active,
                        top_level_where,
                        pool.as_deref_mut(),
                        measure_eval,
                        decode_nanos,
                    )? {
                        LeafEval::Mask(m) => scratch.vals.push(m),
                        LeafEval::SplitRestart => {
                            scratch.vals.clear();
                            scratch.active_stack.clear();
                            return Ok(LeafEval::SplitRestart);
                        }
                        LeafEval::EmptyHead => {
                            scratch.vals.clear();
                            scratch.active_stack.clear();
                            return Ok(LeafEval::EmptyHead);
                        }
                    }
                }
                WindowExprNode::Not(inner) => {
                    work.push(Frame::ApplyNot { top_level_where });
                    work.push(Frame::Enter {
                        node: inner,
                        top_level_where: false,
                    });
                }
                WindowExprNode::And(children) => {
                    if children.is_empty() {
                        scratch.vals.push(TruthMask::constant(n, true));
                    } else if children.len() == 1 {
                        work.push(Frame::Enter {
                            node: &children[0],
                            top_level_where,
                        });
                    } else {
                        work.push(Frame::StepAnd {
                            children,
                            next_idx: 1,
                            top_level_where,
                            has_pushed_active: false,
                        });
                        work.push(Frame::Enter {
                            node: &children[0],
                            top_level_where,
                        });
                    }
                }
                WindowExprNode::Or(children) => {
                    if children.is_empty() {
                        scratch.vals.push(TruthMask::constant(n, false));
                    } else if children.len() == 1 {
                        work.push(Frame::Enter {
                            node: &children[0],
                            top_level_where,
                        });
                    } else {
                        work.push(Frame::StepOr {
                            children,
                            next_idx: 1,
                            top_level_where,
                            has_pushed_active: false,
                        });
                        work.push(Frame::Enter {
                            node: &children[0],
                            top_level_where,
                        });
                    }
                }
            },
            Frame::ApplyNot { top_level_where } => {
                let mask = scratch.vals.pop().expect("ApplyNot expects child").not();
                scratch.vals.push(if top_level_where {
                    mask.drop_known()
                } else {
                    mask
                });
            }
            Frame::StepAnd {
                children,
                next_idx,
                top_level_where,
                has_pushed_active,
            } => {
                let child_mask = scratch.vals.pop().expect("StepAnd expects child");
                let acc = if next_idx == 1 {
                    child_mask
                } else {
                    scratch
                        .vals
                        .pop()
                        .expect("StepAnd expects accumulator")
                        .and(&child_mask)
                };
                if next_idx >= children.len() {
                    if has_pushed_active {
                        scratch.active_stack.pop();
                    }
                    scratch.vals.push(acc);
                    continue;
                }
                let prev_act = scratch.active_stack.last().map(|(b, _)| b.mask());
                let Some((next_active, remaining)) =
                    acc.narrow_and_active_opt(prev_act, top_level_where)
                else {
                    if has_pushed_active {
                        scratch.active_stack.pop();
                    }
                    scratch.vals.push(acc);
                    continue;
                };
                if has_pushed_active {
                    *scratch.active_stack.last_mut().expect("pushed active") =
                        (next_active, remaining);
                } else {
                    scratch.active_stack.push((next_active, remaining));
                }
                scratch.vals.push(acc);
                work.push(Frame::StepAnd {
                    children,
                    next_idx: next_idx + 1,
                    top_level_where,
                    has_pushed_active: true,
                });
                work.push(Frame::Enter {
                    node: &children[next_idx],
                    top_level_where,
                });
            }
            Frame::StepOr {
                children,
                next_idx,
                top_level_where,
                has_pushed_active,
            } => {
                let child_mask = scratch.vals.pop().expect("StepOr expects child");
                let acc = if next_idx == 1 {
                    child_mask
                } else {
                    scratch
                        .vals
                        .pop()
                        .expect("StepOr expects accumulator")
                        .or(&child_mask)
                };
                if next_idx >= children.len() {
                    if has_pushed_active {
                        scratch.active_stack.pop();
                    }
                    scratch.vals.push(acc);
                    continue;
                }
                let prev_act = scratch.active_stack.last().map(|(b, _)| b.mask());
                let Some((next_active, remaining)) = acc.narrow_or_active_opt(prev_act) else {
                    if has_pushed_active {
                        scratch.active_stack.pop();
                    }
                    scratch.vals.push(acc);
                    continue;
                };
                if has_pushed_active {
                    *scratch.active_stack.last_mut().expect("pushed active") =
                        (next_active, remaining);
                } else {
                    scratch.active_stack.push((next_active, remaining));
                }
                scratch.vals.push(acc);
                work.push(Frame::StepOr {
                    children,
                    next_idx: next_idx + 1,
                    top_level_where,
                    has_pushed_active: true,
                });
                work.push(Frame::Enter {
                    node: &children[next_idx],
                    top_level_where,
                });
            }
        }
    }

    Ok(LeafEval::Mask(
        scratch.vals.pop().expect("window eval produces root mask"),
    ))
}

fn commit_offload_mask(
    leaf_id: usize,
    col_idx: usize,
    plan: &WindowExprPlan,
    state: &mut DecodeState,
    win: &mut RowWindow,
    mask: BitBuf,
    peeked: bool,
) -> Result<LeafEval> {
    if mask.is_empty() {
        return Err(chunk_ended(&state.columns[col_idx], state.row_group));
    }
    let want = win.sel.len();
    let consumed = mask.len();
    if consumed < want {
        state.split_open_window(win, consumed);
        if peeked {
            win.peeked = true;
        } else {
            win.columns[col_idx] = WindowColumn::Consumed;
        }
        if peeked
            && col_idx < state.output_columns()
            && is_view_ir_type(&state.columns[col_idx].ir_type)
            && !win.shared_view_columns.contains(&col_idx)
        {
            win.shared_view_columns.push(col_idx);
        }
        if win.sel.is_empty() {
            return Ok(LeafEval::EmptyHead);
        }
        let rel_mask = if win.sel.is_all() {
            mask
        } else {
            win.sel.compact_mask(mask.mask())
        };
        let head_mask = TruthMask::new(rel_mask, None);
        win.expr_leaf_masks.push((leaf_id, head_mask));
        return Ok(LeafEval::SplitRestart);
    }
    if peeked {
        win.peeked = true;
        if col_idx < state.output_columns()
            && is_view_ir_type(&state.columns[col_idx].ir_type)
            && !win.shared_view_columns.contains(&col_idx)
        {
            win.shared_view_columns.push(col_idx);
        }
    } else {
        win.columns[col_idx] = WindowColumn::Consumed;
    }
    let rel_mask = if win.sel.is_all() {
        mask
    } else {
        win.sel.compact_mask(mask.mask())
    };
    let truth = TruthMask::new(rel_mask, None);
    if plan
        .col_indices()
        .iter()
        .any(|&c| win.columns[c].is_undecoded())
    {
        win.expr_leaf_masks.push((leaf_id, truth.clone()));
    }
    Ok(LeafEval::Mask(truth))
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal leaf evaluator threading filter keys, window, decode state, and pool"
)]
fn eval_leaf(
    filter_id: usize,
    dict_sub_id_base: usize,
    dict_generation: u64,
    leaf: &WindowExprLeaf,
    plan: &WindowExprPlan,
    chain: &RowGroupFilterPlan,
    state: &mut DecodeState,
    win: &mut RowWindow,
    file_row_offset: i64,
    active: Option<(BitSlice<'_>, usize)>,
    top_level_where: bool,
    pool: Option<&mut BufPool>,
    measure_eval: bool,
    decode_nanos: &mut u64,
) -> Result<LeafEval> {
    match leaf {
        WindowExprLeaf::Virtual { pred } => {
            let mask = eval_virtual_leaf_mask(
                pred,
                state.row_group,
                file_row_offset,
                win.rg_start,
                &win.sel,
            )?;
            Ok(LeafEval::Mask(mask))
        }
        WindowExprLeaf::Group {
            col_idx,
            struct_path,
            condition,
        } => {
            let col_idx = *col_idx;
            let want = win.sel.len();
            let dec_start = measure_eval.then(Instant::now);
            if win.columns[col_idx].is_undecoded() {
                let ok = state.prepare_filter_columns(chain, win, &[col_idx], true, 2, pool)?;
                if let Some(t0) = dec_start {
                    *decode_nanos = decode_nanos.saturating_add(elapsed_nanos(t0));
                }
                if !ok {
                    return Ok(LeafEval::EmptyHead);
                }
                if win.sel.len() != want {
                    return Ok(LeafEval::SplitRestart);
                }
            } else {
                win.columns[col_idx].materialize(&state.columns[col_idx].ir_type)?;
                if let Some(t0) = dec_start {
                    *decode_nanos = decode_nanos.saturating_add(elapsed_nanos(t0));
                }
            }
            let mask = match &win.columns[col_idx] {
                WindowColumn::Selected { col, rel_pos } => {
                    debug_assert!(rel_pos.is_none());
                    eval_group_column(col, struct_path, condition)?
                }
                WindowColumn::Dense(col) => {
                    let full = eval_group_column(col, struct_path, condition)?;
                    if win.sel.is_all() {
                        full
                    } else {
                        TruthMask::new(win.sel.compact_mask(full.into_selection().mask()), None)
                    }
                }
                WindowColumn::Undecoded | WindowColumn::Consumed => {
                    unreachable!("group column decoded before evaluation")
                }
            };
            Ok(LeafEval::Mask(mask))
        }
        WindowExprLeaf::Physical {
            leaf_id,
            col_idx,
            struct_path,
            kind,
            is_two_valued,
            is_expensive,
            unique_col_ref,
        } => {
            if let Some((_, cached)) = win.expr_leaf_masks.iter().find(|(id, _)| id == leaf_id) {
                return Ok(LeafEval::Mask(cached.clone()));
            }

            let col_idx = *col_idx;
            let n = win.sel.selected_count();
            let want = win.sel.len();
            let (active_mask, active_count) = match active {
                Some((m, c)) => (Some(m), c),
                None => (None, n),
            };
            if active_count == 0 {
                return Ok(LeafEval::Mask(TruthMask::constant(n, false)));
            }

            let flat_undecoded = struct_path.is_empty()
                && win.columns[col_idx].is_undecoded()
                && state.columns[col_idx].nested.is_none();
            let is_non_nullable_flat = struct_path.is_empty()
                && state.columns[col_idx].nested.is_none()
                && !matches!(state.columns[col_idx].ir_type, IrType::Null)
                && state.columns[col_idx]
                    .leaves
                    .first()
                    .is_some_and(|l| l.descriptor.max_def_level() == 0);
            let two_valued_ok = *is_two_valued || top_level_where || is_non_nullable_flat;
            if two_valued_ok {
                match kind {
                    PhysicalPredicateKind::AlwaysTrue => {
                        return Ok(LeafEval::Mask(TruthMask::constant(n, true)));
                    }
                    PhysicalPredicateKind::AlwaysFalse => {
                        return Ok(LeafEval::Mask(TruthMask::constant(n, false)));
                    }
                    _ => {}
                }
            }
            let is_var_bytes = state.columns[col_idx].ir_type.is_utf8()
                || state.columns[col_idx].ir_type.binary_layout().is_some();
            let select_denom = if is_var_bytes { 2 } else { 8 };
            let is_exclusive_single_ref = *unique_col_ref
                && win
                    .next_filter_pos()
                    .is_some_and(|cur_pos| state.is_exclusive_filter_only(col_idx, chain, cur_pos));

            // Direct `page_filter` offload for flat undecoded leaves when
            // two-valued evaluation is sound (`!under_not`, `is_two_valued`, or
            // non-nullable physical column):
            // - Exclusive single-ref leaves run in `Consume` mode over the
            //   narrowed active selection (`sub_sel`).
            // - Shared / output / multi-ref leaves run dictionary-only
            //   `PeekPreserve` so the column cursor stays unadvanced and
            //   original values remain intact for sibling branches and output.
            if flat_undecoded && two_valued_ok {
                // Outside `NOT` (or on two-valued/non-nullable columns),
                // inactive rows are already absorbed by enclosing `AND`/`OR`
                // combinators. Keep `win.sel` directly for dense cheap
                // fixed-width predicates (`> 1/8` active) and dense expensive
                // or var-bytes predicates (`> 1/2` active) so `All` windows
                // stay on bulk `Full`/`AllRows` SIMD and dictionary paths
                // without cloning or projecting a dense `sub_sel` mask.
                let narrow_page_filter = if is_var_bytes || *is_expensive {
                    active_count.saturating_mul(2) <= n
                } else {
                    active_count.saturating_mul(8) <= n
                };
                let sub_sel: Cow<'_, WindowSelection> = match active_mask {
                    Some(act) if active_count < n && narrow_page_filter => {
                        let mut s = win.sel.clone();
                        s.and_relative(act);
                        Cow::Owned(s)
                    }
                    _ => Cow::Borrowed(&win.sel),
                };
                if sub_sel.is_empty() {
                    return Ok(LeafEval::Mask(TruthMask::constant(n, false)));
                }
                let is_null_only = matches!(
                    kind,
                    PhysicalPredicateKind::IsNull | PhysicalPredicateKind::IsNotNull
                );
                let dict_key = (state.dictionary_pruning && !is_null_only).then(|| DictCacheKey {
                    filter_id,
                    sub_id: dict_sub_id_base + *leaf_id,
                    target_type: state.columns[col_idx].ir_type.clone(),
                    generation: dict_generation,
                });

                if is_exclusive_single_ref {
                    let open_start = measure_eval.then(Instant::now);
                    state.open_and_flush_column(col_idx)?;
                    if let Some(t0) = open_start {
                        *decode_nanos = decode_nanos.saturating_add(elapsed_nanos(t0));
                    }
                    let dict = dict_key.as_ref().map(|key| DictFilterOptions {
                        mode: DictFilterMode::Consume,
                        key,
                        budget_bytes: state.dict_filter_budget,
                    });
                    let decoder = state.stage.flat_decoder_mut(col_idx)?;
                    let ctl = PageFilterRequest {
                        sel: &sub_sel,
                        pred: kind,
                        exclusive_filter_only: true,
                        dict,
                    };
                    let step = filter_pred(decoder, &ctl, &mut |dict_col| {
                        kind.evaluate_ir(dict_col, None)
                    })?;
                    if let PageFilterOutcome::Consumed(mask) = step {
                        return commit_offload_mask(
                            *leaf_id, col_idx, plan, state, win, mask, false,
                        );
                    }
                }
            }

            // Fallback sparse selective sub-mask decode for an exclusive
            // filter-only flat column referenced once (e.g. DELTA/BSS or
            // nullable column under `NOT`). Variable-length bytes and expensive
            // predicates pay off up to 50% density; cheap fixed-width columns
            // only pay off when ultra-sparse (`<= 1/128`) or when `act` has at
            // least one 1024-row zero span that can skip decompressing a page
            // (`<= 1/8`). Cached on `win.expr_leaf_masks` so any later
            // short-read split preserves evaluated truth masks.
            let worth_sub_select =
                worth_sparse_sub_select(is_var_bytes, *is_expensive, active_mask, active_count, n);
            if let Some(act) = active_mask
                && worth_sub_select
                && flat_undecoded
                && is_exclusive_single_ref
            {
                let dec_start = measure_eval.then(Instant::now);
                let mut sub_sel = win.sel.clone();
                sub_sel.and_relative(act);
                state.open_and_flush_column(col_idx)?;
                let (sub_col, consumed) = state
                    .stage
                    .flat_decoder_mut(col_idx)?
                    .read_selected_ir(&sub_sel, false)?;
                if let Some(t0) = dec_start {
                    *decode_nanos = decode_nanos.saturating_add(elapsed_nanos(t0));
                }
                if consumed == 0 {
                    return Err(chunk_ended(&state.columns[col_idx], state.row_group));
                }
                if consumed < want {
                    state.split_open_window(win, consumed);
                    win.columns[col_idx] = WindowColumn::Consumed;
                    if win.sel.is_empty() {
                        return Ok(LeafEval::EmptyHead);
                    }
                    let head_n = win.sel.selected_count();
                    let head_act = act
                        .window(0, head_n)
                        .map_err(|_| ParquetError::general("Active mask slice out of bounds"))?;
                    let head_mask = if head_act.valid_count() == 0 {
                        TruthMask::constant(head_n, false)
                    } else {
                        eval_pred_truth(&sub_col, None, kind, two_valued_ok)?.scatter(head_act)
                    };
                    win.expr_leaf_masks.push((*leaf_id, head_mask));
                    return Ok(LeafEval::SplitRestart);
                }
                win.columns[col_idx] = WindowColumn::Consumed;
                let full_mask = eval_pred_truth(&sub_col, None, kind, two_valued_ok)?.scatter(act);
                if plan
                    .col_indices()
                    .iter()
                    .any(|&c| win.columns[c].is_undecoded())
                {
                    win.expr_leaf_masks.push((*leaf_id, full_mask.clone()));
                }
                return Ok(LeafEval::Mask(full_mask));
            }

            // Standard lazy decode path: keeps `win.columns[col_idx]` intact
            // across potential short-read splits and subsequent leaf references.
            let dec_start = measure_eval.then(Instant::now);
            if win.columns[col_idx].is_undecoded() {
                let ok = state.prepare_filter_columns(
                    chain,
                    win,
                    &[col_idx],
                    true,
                    select_denom,
                    pool,
                )?;
                if let Some(t0) = dec_start {
                    *decode_nanos = decode_nanos.saturating_add(elapsed_nanos(t0));
                }
                if !ok {
                    return Ok(LeafEval::EmptyHead);
                }
                if win.sel.len() != want {
                    return Ok(LeafEval::SplitRestart);
                }
            } else {
                win.columns[col_idx].materialize(&state.columns[col_idx].ir_type)?;
                if let Some(t0) = dec_start {
                    *decode_nanos = decode_nanos.saturating_add(elapsed_nanos(t0));
                }
            }

            let root_ty = &state.columns[col_idx].ir_type;
            // Compacting an already-decoded fixed-width column plus scattering
            // its result back is slower than running SIMD comparison directly
            // over the contiguous values; only compact for expensive predicates
            // or sparse variable-length byte comparisons.
            let compact_sparse = active_mask.is_some()
                && active_count < n
                && (*is_expensive || (is_var_bytes && active_count.saturating_mul(4) <= n));
            let mask = match &win.columns[col_idx] {
                WindowColumn::Selected { col, rel_pos } => {
                    debug_assert!(rel_pos.is_none());
                    debug_assert_eq!(col.len(), n);
                    eval_selected_physical(
                        col,
                        root_ty,
                        struct_path,
                        kind,
                        two_valued_ok,
                        compact_sparse.then_some(active_mask).flatten(),
                    )?
                }
                WindowColumn::Dense(col) => eval_dense_physical(
                    col,
                    root_ty,
                    struct_path,
                    kind,
                    two_valued_ok,
                    &win.sel,
                    active_mask,
                    compact_sparse,
                )?,
                WindowColumn::Undecoded | WindowColumn::Consumed => {
                    unreachable!("physical filter column decoded before evaluation")
                }
            };
            Ok(LeafEval::Mask(mask))
        }
    }
}

fn eval_group_column(
    col: &IrColumn,
    struct_path: &[usize],
    condition: &PhysicalPredicateKind,
) -> Result<TruthMask> {
    let val = if struct_path.is_empty() {
        condition.evaluate_ir(col, None)?
    } else {
        let leaf = struct_leaf(col, struct_path)?;
        condition.evaluate_ir(leaf.column(), leaf.ancestor_mask())?
    };
    Ok(TruthMask::new(val, None))
}

fn eval_selected_physical(
    col: &IrColumn,
    root_ty: &IrType,
    struct_path: &[usize],
    kind: &PhysicalPredicateKind,
    two_valued_ok: bool,
    sparse_active: Option<BitSlice<'_>>,
) -> Result<TruthMask> {
    if struct_path.is_empty() {
        if let Some(act) = sparse_active {
            let act_sel = WindowSelection::from_mask(act);
            let compacted = compact_shared_column(col, root_ty, &act_sel)?;
            return Ok(eval_pred_truth(&compacted, None, kind, two_valued_ok)?.scatter(act));
        }
        return eval_pred_truth(col, None, kind, two_valued_ok);
    }
    let leaf = struct_leaf(col, struct_path)?;
    if let Some(act) = sparse_active {
        let leaf_ty = struct_field_type(root_ty, struct_path)?;
        let act_sel = WindowSelection::from_mask(act);
        let compacted = compact_shared_column(leaf.column(), leaf_ty, &act_sel)?;
        let compact_ancestor = compact_opt_ancestor(leaf.ancestor_mask(), &act_sel)?;
        return Ok(eval_pred_truth(
            &compacted,
            compact_ancestor.as_ref().map(Validity::mask),
            kind,
            two_valued_ok,
        )?
        .scatter(act));
    }
    eval_pred_truth(leaf.column(), leaf.ancestor_mask(), kind, two_valued_ok)
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal dense-column physical leaf evaluator"
)]
fn eval_dense_physical(
    col: &IrColumn,
    root_ty: &IrType,
    struct_path: &[usize],
    kind: &PhysicalPredicateKind,
    two_valued_ok: bool,
    sel: &WindowSelection,
    active: Option<BitSlice<'_>>,
    compact_sparse: bool,
) -> Result<TruthMask> {
    if sel.is_all() {
        return eval_selected_physical(
            col,
            root_ty,
            struct_path,
            kind,
            two_valued_ok,
            compact_sparse.then_some(active).flatten(),
        );
    }

    if compact_sparse && let Some(act) = active {
        let mut eff_sel = sel.clone();
        eff_sel.and_relative(act);
        if struct_path.is_empty() {
            let compacted = compact_shared_column(col, root_ty, &eff_sel)?;
            return Ok(eval_pred_truth(&compacted, None, kind, two_valued_ok)?.scatter(act));
        }
        let leaf = struct_leaf(col, struct_path)?;
        let leaf_ty = struct_field_type(root_ty, struct_path)?;
        let compacted = compact_shared_column(leaf.column(), leaf_ty, &eff_sel)?;
        let compact_ancestor = compact_opt_ancestor(leaf.ancestor_mask(), &eff_sel)?;
        return Ok(eval_pred_truth(
            &compacted,
            compact_ancestor.as_ref().map(Validity::mask),
            kind,
            two_valued_ok,
        )?
        .scatter(act));
    }

    if struct_path.is_empty() {
        let compacted = compact_shared_column(col, root_ty, sel)?;
        eval_pred_truth(&compacted, None, kind, two_valued_ok)
    } else {
        let leaf = struct_leaf(col, struct_path)?;
        let leaf_ty = struct_field_type(root_ty, struct_path)?;
        let compacted = compact_shared_column(leaf.column(), leaf_ty, sel)?;
        let compact_ancestor = compact_opt_ancestor(leaf.ancestor_mask(), sel)?;
        eval_pred_truth(
            &compacted,
            compact_ancestor.as_ref().map(Validity::mask),
            kind,
            two_valued_ok,
        )
    }
}

fn eval_pred_truth(
    col: &IrColumn,
    ancestor: Option<BitSlice<'_>>,
    kind: &PhysicalPredicateKind,
    two_valued_ok: bool,
) -> Result<TruthMask> {
    let val = kind.evaluate_ir(col, ancestor)?;
    let all_known = two_valued_ok
        || (!matches!(col.data(), IrData::Null | IrData::Dict(_))
            && col.mask().is_none_or(|m| m.null_count() == 0)
            && ancestor.is_none_or(|m| m.null_count() == 0));
    let known = if all_known {
        None
    } else {
        Some(PhysicalPredicateKind::IsNotNull.evaluate_ir(col, ancestor)?)
    };
    Ok(TruthMask::new(val, known))
}

fn compact_opt_ancestor(
    ancestor: Option<BitSlice<'_>>,
    sel: &WindowSelection,
) -> Result<Option<Validity>> {
    let Some(mask) = ancestor else {
        return Ok(None);
    };
    match Validity::from_mask(mask)? {
        Some(v) => Ok(compact_validity(v, sel)?),
        None => Ok(None),
    }
}

fn struct_field_type<'a>(mut ty: &'a IrType, path: &[usize]) -> Result<&'a IrType> {
    for &idx in path {
        let IrType::Struct(fields) = ty else {
            return Err(ParquetError::general(
                "Struct filter path does not match column type",
            ));
        };
        ty = fields
            .get(idx)
            .ok_or_else(|| ParquetError::general("Struct filter child index out of bounds"))?
            .data_type();
    }
    Ok(ty)
}

#[inline]
fn worth_sparse_sub_select(
    is_var_bytes: bool,
    is_expensive: bool,
    active_mask: Option<BitSlice<'_>>,
    active_count: usize,
    n: usize,
) -> bool {
    if is_var_bytes || is_expensive {
        active_count.saturating_mul(2) <= n
    } else {
        active_count.saturating_mul(128) <= n
            || (active_count.saturating_mul(8) <= n && active_mask.is_some_and(has_zero_page_span))
    }
}

#[inline]
fn has_zero_page_span(bits: BitSlice<'_>) -> bool {
    const MIN_ZERO_WORDS: usize = 16; // 1024 consecutive zero rows
    if bits.len() < MIN_ZERO_WORDS * 64 {
        return false;
    }
    let mut run = 0usize;
    for word in BitChunks::new(bits.bytes(), bits.offset(), bits.len()) {
        if word == 0 {
            run += 1;
            if run >= MIN_ZERO_WORDS {
                return true;
            }
        } else {
            run = 0;
        }
    }
    false
}

#[inline]
fn elapsed_nanos(start: Instant) -> u64 {
    u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX)
}
