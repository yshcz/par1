//! Window selection narrowing, deferred `u16` index compaction, and
//! filter-column preparation helpers on [`DecodeState`].

use par1_format::errors::Result;
use par1_ir::BitSlice;
use par1_ir::bit::{BitChunks, low_bits};
use par1_ir::buffer::BufPool;
use par1_ir::schema::IrType;

use super::super::binding::FilterBinding;
use super::super::state::DecodeState;
use super::super::window::{MAX_FILTER_WINDOW_ROWS, RowWindow, WindowColumn};
use super::is_view_ir_type;
use super::plan::RowGroupFilterPlan;
use super::runtime::drop_selected_columns;
use crate::selection::{SelectionView, WindowSelection};
use crate::transform::{compact_column_view, compact_sparse_view_column, gather_u16_indices};

impl DecodeState {
    /// Whether no queued short-read tail is mid-way through filter execution,
    /// so mutating `chain.run_order` cannot skip or duplicate a filter.
    pub(super) fn can_reorder_filters(&self) -> bool {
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
    pub(super) fn is_exclusive_filter_only(
        &self,
        col_idx: usize,
        chain: &RowGroupFilterPlan,
        cur_pos: usize,
    ) -> bool {
        if !self.columns[col_idx].usage.is_filter_only() {
            return false;
        }
        for &later_idx in &chain.run_order[cur_pos + 1..] {
            let later_prog = &chain.scan_plan.filters()[later_idx];
            if chain.skip_filter[later_prog.id()] {
                continue;
            }
            match &chain.bindings[later_prog.id()] {
                FilterBinding::Single { col_idx: c, .. } if *c == col_idx => return false,
                FilterBinding::Expr { .. } | FilterBinding::Batch { .. }
                    if chain
                        .active_multi_col_indices(later_prog.id())
                        .is_some_and(|cols| cols.contains(&col_idx)) =>
                {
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
    pub(in super::super) fn prepare_filter_columns(
        &mut self,
        chain: &RowGroupFilterPlan,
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

    /// Clears all remaining selected rows in `win` and drops any selected columns.
    pub(super) fn clear_window_selection(&self, win: &mut RowWindow) {
        win.sel = WindowSelection::None(win.sel.len());
        drop_selected_columns(win);
    }

    /// Intersects `win.sel` with `mask` evaluated over the currently selected
    /// rows of `win` (full-window when `win.sel.is_all()`, relative otherwise).
    pub(super) fn apply_selected_mask(
        &self,
        win: &mut RowWindow,
        mask: BitSlice<'_>,
    ) -> Result<()> {
        if win.sel.is_all() {
            self.apply_window_mask(win, mask)
        } else {
            self.apply_relative_mask(win, mask)
        }
    }

    /// Intersects `win.sel` with full-window `mask` while keeping any existing
    /// `WindowColumn::Selected` columns aligned to `win.sel.selected_count()`.
    pub(super) fn apply_window_mask(&self, win: &mut RowWindow, mask: BitSlice<'_>) -> Result<()> {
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
    pub(super) fn apply_relative_mask(
        &self,
        win: &mut RowWindow,
        rel_mask: BitSlice<'_>,
    ) -> Result<()> {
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
