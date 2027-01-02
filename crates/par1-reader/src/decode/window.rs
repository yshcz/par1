//! Row-window representation ([`RowWindow`], [`SuspendedWindow`],
//! [`WindowColumn`], [`FilterProgress`]) and short-read window splitting.

use std::collections::VecDeque;
use std::ops::Range;

use par1_format::errors::Result;
use par1_ir::IrColumn;
use par1_ir::schema::IrType;

use crate::filter::truth::TruthMask;
use crate::selection::WindowSelection;

/// Maximum source window length when a filter chain is active so deferred
/// per-column survivor positions always fit in `u16`.
pub(super) const MAX_FILTER_WINDOW_ROWS: usize = u16::MAX as usize + 1;

/// Window suspended while awaiting missing filter or output leaf bytes.
#[derive(Debug)]
pub(super) enum SuspendedWindow {
    /// Awaiting [`ColumnUsage::FILTER`](super::ColumnUsage::FILTER) leaves
    /// covering `win.row_range()`.
    Filter(RowWindow),
    /// Filters finished (and trimmed/split across skippable payload page gaps
    /// during on-demand reads); awaiting
    /// [`ColumnUsage::OUTPUT`](super::ColumnUsage::OUTPUT) leaves covering
    /// `win.row_range()`.
    Payload(RowWindow),
}

impl SuspendedWindow {
    #[inline]
    pub(super) fn window(&self) -> &RowWindow {
        match self {
            Self::Filter(win) | Self::Payload(win) => win,
        }
    }
}

/// Per-column decode state within a [`RowWindow`].
#[derive(Debug)]
pub(super) enum WindowColumn {
    /// `columns[c]` (`decoder` + `pending_skips`) is still positioned at `sel` start.
    Undecoded,
    /// `columns[c].decoder` has decoded past `sel` end and holds the dense
    /// column of length `sel.len()`.
    Dense(IrColumn),
    /// `columns[c].decoder` has selectively decoded past `sel` end. When
    /// `rel_pos` is `None`, `col` aligns 1:1 with `sel.selected_count()`. When
    /// `rel_pos` is `Some(pos)`, `pos` stores strictly ascending `u16` indices
    /// into `col` of length `sel.selected_count()`, deferring physical gather
    /// across chained filters.
    Selected {
        col: IrColumn,
        rel_pos: Option<Vec<u16>>,
    },
    /// `columns[c].decoder` has consumed `sel` via a non-materializing filter
    /// offload (`filter_nulls`, dictionary key matching, or `PLAIN` consume);
    /// no column was materialized and `pending_skips` must not be incremented
    /// for `sel`.
    Consumed,
}

impl WindowColumn {
    #[inline]
    pub(super) fn is_undecoded(&self) -> bool {
        matches!(self, Self::Undecoded)
    }

    pub(super) fn materialize_selected(
        col: IrColumn,
        ty: &IrType,
        rel_pos: Option<Vec<u16>>,
    ) -> Result<IrColumn> {
        match rel_pos {
            Some(pos) => crate::transform::gather_u16_indices(&col, ty, &pos),
            None => Ok(col),
        }
    }

    pub(super) fn materialize(&mut self, ty: &IrType) -> Result<()> {
        if matches!(
            self,
            Self::Selected {
                rel_pos: Some(_),
                ..
            }
        ) {
            let Self::Selected { col, rel_pos } = std::mem::replace(self, Self::Consumed) else {
                unreachable!();
            };
            let gathered = Self::materialize_selected(col, ty, rel_pos)?;
            *self = Self::Selected {
                col: gathered,
                rel_pos: None,
            };
        }
        Ok(())
    }
}

/// Filter execution cursor for one [`RowWindow`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum FilterProgress {
    /// Next position to run inside `RowGroupFilterPlan::run_order`, together with the
    /// sub-step index inside multi-step `CompiledFilter::Expr` execution and
    /// whether any sub-step has already recorded `rows_in` for this position.
    At {
        pos: usize,
        sub: usize,
        started: bool,
    },
    /// All active filters have completed (or no active filters apply).
    Done,
}

impl FilterProgress {
    pub(super) const START: Self = Self::At {
        pos: 0,
        sub: 0,
        started: false,
    };
}

/// One row window being evaluated or queued after a short read, payload-gap
/// split, or batch-size truncation.
///
/// Invariant: for every column `c`, either `columns[c]` is
/// [`WindowColumn::Dense`] with `col.len() == sel.len()`,
/// [`WindowColumn::Selected`] whose active length (`rel_pos.len()`, or
/// `col.len()` when `rel_pos` is `None`) equals `sel.selected_count()`,
/// [`WindowColumn::Consumed`] (meaning `columns[c].decoder` has already
/// consumed past `sel` end), or [`WindowColumn::Undecoded`] (meaning
/// `columns[c]` is positioned at `sel` start).
#[derive(Debug)]
pub(crate) struct RowWindow {
    /// Row-group-local starting row coordinate of `sel[0]`.
    pub(crate) rg_start: usize,
    pub(crate) sel: WindowSelection,
    /// Pre-filter selection snapshot for logical filter-candidate accounting
    /// (`FilterRowCounts`, `rows_filtered_out`) and `PayloadPageTracker`
    /// tracking; populated on every filtered window (zero-allocation when the
    /// window starts all-selected) and consumed once when filters finish.
    pub(super) pre_filter_sel: Option<WindowSelection>,
    pub(super) columns: Vec<WindowColumn>,
    pub(super) filter_progress: FilterProgress,
    /// Whether any non-consuming dictionary peek evaluated this window.
    pub(super) peeked: bool,
    /// Whether pre-`OFFSET`/pre-`LIMIT` decoded-row and survivor counters have
    /// already been recorded for this window upon filter completion.
    pub(super) filter_accounted: bool,
    /// Columns whose own filter peeked their dictionary keys instead of
    /// decoding every row of the window. Their selective read keeps view
    /// buffers shared, as the dense read it replaces would have.
    pub(super) shared_view_columns: Vec<usize>,
    /// Per-leaf [`TruthMask`]s (length `sel.selected_count()`) cached across
    /// short-read splits while evaluating a compound `CompiledFilter::Expr`.
    /// Sliced alongside `columns` in [`split_window`] and cleared once the
    /// expression finishes on this window.
    pub(super) expr_leaf_masks: Vec<(usize, TruthMask)>,
}

impl RowWindow {
    /// Row-group-local row span covered by this window.
    #[inline]
    pub(crate) fn row_range(&self) -> Range<usize> {
        self.rg_start..self.rg_start + self.sel.len()
    }

    /// Whether all active filters have finished on this window.
    #[inline]
    pub(crate) fn filters_done(&self) -> bool {
        matches!(self.filter_progress, FilterProgress::Done)
    }

    /// Whether this window is positioned at the very start of filter
    /// evaluation (filter 0, sub-step 0, not yet started, with no cached
    /// mid-expression leaf masks).
    #[inline]
    pub(super) fn is_at_filter_start(&self) -> bool {
        self.expr_leaf_masks.is_empty() && matches!(self.filter_progress, FilterProgress::START)
    }

    /// Whether this window sits before the first filter or after all filters
    /// with no in-progress compound expression masks, so adaptive reordering
    /// cannot skip or duplicate a filter on it.
    #[inline]
    pub(super) fn is_filter_boundary(&self) -> bool {
        self.expr_leaf_masks.is_empty()
            && matches!(
                self.filter_progress,
                FilterProgress::START | FilterProgress::Done
            )
    }

    /// Position in `RowGroupFilterPlan::run_order` to resume from, or `None` once all
    /// active filters have completed.
    #[inline]
    pub(super) fn next_filter_pos(&self) -> Option<usize> {
        match self.filter_progress {
            FilterProgress::At { pos, .. } => Some(pos),
            FilterProgress::Done => None,
        }
    }

    /// Current sub-step index within a multi-step `CompiledFilter::Expr`.
    #[inline]
    pub(super) fn filter_sub_step(&self) -> usize {
        match self.filter_progress {
            FilterProgress::At { sub, .. } => sub,
            FilterProgress::Done => 0,
        }
    }

    /// Whether a sub-step has already executed and recorded `rows_in` for the
    /// current filter position.
    #[inline]
    pub(super) fn filter_started(&self) -> bool {
        match self.filter_progress {
            FilterProgress::At { started, .. } => started,
            FilterProgress::Done => true,
        }
    }

    /// Advances the sub-step cursor within the current filter position.
    #[inline]
    pub(super) fn set_filter_sub_step(&mut self, next_sub: usize, started: bool) {
        if let FilterProgress::At { pos, .. } = self.filter_progress {
            self.filter_progress = FilterProgress::At {
                pos,
                sub: next_sub,
                started,
            };
        }
    }

    /// Advances filter progress by one position within `num_filters`.
    #[inline]
    pub(super) fn advance_filter(&mut self, num_filters: usize) {
        if let FilterProgress::At { pos, .. } = self.filter_progress {
            let next = pos + 1;
            self.filter_progress = if next < num_filters {
                FilterProgress::At {
                    pos: next,
                    sub: 0,
                    started: false,
                }
            } else {
                FilterProgress::Done
            };
        }
    }

    /// Marks filter evaluation finished on this window.
    #[inline]
    pub(super) fn mark_filters_done(&mut self) {
        self.filter_progress = FilterProgress::Done;
    }
}

/// Splits `win` at `keep` (`0 < keep < win.sel.len()`), keeping `0..keep` in
/// `win` and pushing the `keep..` tail onto the front of `pending_windows`.
pub(super) fn split_window(
    win: &mut RowWindow,
    keep: usize,
    pending_windows: &mut VecDeque<RowWindow>,
) {
    let total = win.sel.len();
    debug_assert!(keep > 0 && keep < total);
    let tail_sel = win.sel.slice(keep, total - keep);
    let head_sel = win.sel.slice(0, keep);
    let head_selected = head_sel.selected_count();
    win.sel = head_sel;
    let tail_pre_filter_sel = win.pre_filter_sel.as_mut().map(|pre| {
        let tail_pre = pre.slice(keep, total - keep);
        *pre = pre.slice(0, keep);
        tail_pre
    });
    let mut tail_cols = Vec::with_capacity(win.columns.len());
    for col in &mut win.columns {
        match std::mem::replace(col, WindowColumn::Undecoded) {
            WindowColumn::Dense(arr) => {
                let (head, tail) = split_column(arr, keep);
                *col = WindowColumn::Dense(head);
                tail_cols.push(WindowColumn::Dense(tail));
            }
            WindowColumn::Selected { col: arr, rel_pos } => match rel_pos {
                Some(mut pos) => {
                    debug_assert_eq!(pos.len(), head_selected + tail_sel.selected_count());
                    let tail_pos = pos.split_off(head_selected);
                    match (pos.is_empty(), tail_pos.is_empty()) {
                        (true, true) => {
                            *col = WindowColumn::Consumed;
                            tail_cols.push(WindowColumn::Consumed);
                        }
                        (true, false) => {
                            *col = WindowColumn::Consumed;
                            tail_cols.push(WindowColumn::Selected {
                                col: arr,
                                rel_pos: Some(tail_pos),
                            });
                        }
                        (false, true) => {
                            *col = WindowColumn::Selected {
                                col: arr,
                                rel_pos: Some(pos),
                            };
                            tail_cols.push(WindowColumn::Consumed);
                        }
                        (false, false) => {
                            let tail_arr = arr.clone();
                            *col = WindowColumn::Selected {
                                col: arr,
                                rel_pos: Some(pos),
                            };
                            tail_cols.push(WindowColumn::Selected {
                                col: tail_arr,
                                rel_pos: Some(tail_pos),
                            });
                        }
                    }
                }
                None => {
                    debug_assert_eq!(arr.len(), head_selected + tail_sel.selected_count());
                    let (head, tail) = split_column(arr, head_selected);
                    *col = WindowColumn::Selected {
                        col: head,
                        rel_pos: None,
                    };
                    tail_cols.push(WindowColumn::Selected {
                        col: tail,
                        rel_pos: None,
                    });
                }
            },
            WindowColumn::Undecoded => tail_cols.push(WindowColumn::Undecoded),
            WindowColumn::Consumed => {
                *col = WindowColumn::Consumed;
                tail_cols.push(WindowColumn::Consumed);
            }
        }
    }
    let tail_empty = tail_sel.is_empty();
    let tail_expr_leaf_masks: Vec<(usize, TruthMask)> = if tail_empty {
        Vec::new()
    } else {
        let mut tail_leaf_masks = Vec::with_capacity(win.expr_leaf_masks.len());
        for (_, mask) in &mut win.expr_leaf_masks {
            let (head, tail) = mask.split_at(head_selected);
            *mask = head;
            tail_leaf_masks.push(tail);
        }
        win.expr_leaf_masks
            .iter()
            .map(|(id, _)| *id)
            .zip(tail_leaf_masks)
            .collect()
    };
    let tail_filter_progress = if tail_empty {
        FilterProgress::Done
    } else {
        win.filter_progress
    };
    pending_windows.push_front(RowWindow {
        rg_start: win.rg_start + keep,
        sel: tail_sel,
        pre_filter_sel: tail_pre_filter_sel,
        columns: tail_cols,
        filter_progress: tail_filter_progress,
        peeked: win.peeked,
        filter_accounted: win.filter_accounted,
        shared_view_columns: win.shared_view_columns.clone(),
        expr_leaf_masks: tail_expr_leaf_masks,
    });
}

pub(super) fn split_column(col: IrColumn, at: usize) -> (IrColumn, IrColumn) {
    col.split_at(at).expect("split fits column")
}
