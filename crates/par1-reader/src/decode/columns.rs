//! Column-decoder lifecycle and window-splitting helpers for [`DecodeState`]:
//! lazy opening from contiguous or sparse chunks, incremental page delivery,
//! deferred skip flushing, dense/selective decoding into [`RowWindow`] slots,
//! and pre-payload truncation/trimming.

use std::collections::{HashMap, VecDeque};
use std::ops::Range;
use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};
use par1_ir::buffer::BufPool;

use super::binding::{BoundColumn, RowBudget};
use super::demand::ResidencySource;
use super::residency::{ChunkBytes, ChunkInput, ColumnDecoder};
use super::state::{DecodeState, chunk_ended};
use super::window::{
    FilterProgress, MAX_FILTER_WINDOW_ROWS, RowWindow, WindowColumn, split_window,
};
use crate::leaf::FlatLeafDecoder;
use crate::nested::leaf::NestedLeafDecoder;
use crate::nested::{BatchBudget, NestedDecoder, plan_rows};
use crate::page::SparsePage;
use crate::value::{ChunkDecodeInfo, ChunkOptions};

#[inline]
fn sparse_page_entry(sp: &SparsePage) -> (usize, u64) {
    let end_row =
        usize::try_from(sp.first_row_index.saturating_add(sp.row_count)).unwrap_or(usize::MAX);
    (end_row, sp.bytes.len() as u64)
}

impl DecodeState {
    /// Returns `ChunkOptions` with this row group's
    /// [`SharedPageCache`](crate::page::SharedPageCache) and/or validated
    /// `OffsetIndex` attached for `leaf`, or `None` when `self.options` can be
    /// used directly with zero overhead.
    fn options_for_leaf(&self, leaf: usize, include_offset_index: bool) -> Option<ChunkOptions> {
        let shared = self
            .shared_pages
            .as_ref()
            .filter(|(_, leaves)| leaves.contains(&leaf))
            .map(|(cache, _)| (Arc::clone(cache), leaf));
        let offset_index = include_offset_index
            .then(|| self.leaf_offset_indexes.get(&leaf).cloned())
            .flatten();
        if shared.is_none() && offset_index.is_none() {
            return None;
        }
        Some(ChunkOptions {
            shared_pages: shared,
            offset_index,
            ..self.options.clone()
        })
    }

    /// Opens the column decoder of `column` from `chunks`.
    fn open_column_decoder(
        &self,
        column: &BoundColumn,
        chunks: &HashMap<usize, ChunkInput>,
        budget: &BatchBudget,
    ) -> Result<ColumnDecoder> {
        let get_chunk = |leaf: usize| -> Result<&ChunkInput> {
            chunks.get(&leaf).ok_or_else(|| {
                ParquetError::general_fmt(format_args!(
                    "The row group decoder has no chunk of {} (leaf {leaf})",
                    column.name()
                ))
            })
        };
        let Some(field) = &column.nested else {
            let Some(leaf) = column.leaves.first() else {
                return Err(ParquetError::general_fmt(format_args!(
                    "{} has no leaf",
                    column.name()
                )));
            };
            let chunk = get_chunk(leaf.leaf)?;
            let shared_opts = self.options_for_leaf(leaf.leaf, false);
            let opts = shared_opts.as_ref().unwrap_or(&self.options);
            let decoder = match &chunk.bytes {
                ChunkBytes::Contiguous(bytes) => FlatLeafDecoder::try_new(
                    bytes.clone(),
                    &leaf.descriptor,
                    &chunk.meta,
                    &column.ir_type,
                    opts,
                )?,
                ChunkBytes::Sparse { dict_prefix, pages } => FlatLeafDecoder::try_new_sparse(
                    dict_prefix.clone(),
                    pages.clone(),
                    &leaf.descriptor,
                    &chunk.meta,
                    &column.ir_type,
                    opts,
                )?,
            };
            debug_assert_eq!(decoder.data_type(), &column.ir_type);
            return Ok(ColumnDecoder::Flat(decoder));
        };
        let mut leaves = Vec::with_capacity(column.leaves.len());
        for (leaf, plan) in column.leaves.iter().zip(&field.leaves) {
            let chunk = get_chunk(leaf.leaf)?;
            let shape = plan.shape_for_chunk(
                chunk.uncompressed_size,
                chunk.meta.num_values,
                self.options.max_page_size,
            );
            let shared_opts = self.options_for_leaf(leaf.leaf, true);
            let opts = shared_opts.as_ref().unwrap_or(&self.options);
            let leaf_decoder = match &chunk.bytes {
                ChunkBytes::Contiguous(bytes) => NestedLeafDecoder::try_new(
                    bytes.clone(),
                    &leaf.descriptor,
                    &chunk.meta,
                    &plan.data_type,
                    opts,
                    shape,
                )?,
                ChunkBytes::Sparse { dict_prefix, pages } => NestedLeafDecoder::try_new_sparse(
                    dict_prefix.clone(),
                    pages.clone(),
                    &leaf.descriptor,
                    &chunk.meta,
                    &plan.data_type,
                    opts,
                    shape,
                )?,
            };
            leaves.push(leaf_decoder);
        }
        Ok(ColumnDecoder::Nested(NestedDecoder::new(
            Arc::clone(field),
            leaves,
            budget,
        )))
    }

    /// Drains page-level counters from every open column decoder into
    /// `self.metrics.decode` without double counting.
    pub(super) fn drain_page_metrics(&mut self) {
        if let Some(open) = self.stage.as_open_mut() {
            let decode = &mut self.metrics.decode;
            for cursor in &mut open.columns {
                if let Some(decoder) = &mut cursor.decoder {
                    let m = decoder.take_page_metrics();
                    decode.pages_decompressed = decode
                        .pages_decompressed
                        .saturating_add(m.pages_decompressed);
                    decode.pages_skipped = decode.pages_skipped.saturating_add(m.pages_skipped);
                }
            }
        }
    }

    /// Subtracts compressed bytes of sparse data pages that every referencing
    /// active column cursor has moved past.
    pub(super) fn reclaim_consumed_sparse_pages(&mut self) {
        let Some(open) = self.stage.as_open_mut() else {
            return;
        };
        if open.live_sparse_pages.is_empty() {
            return;
        }
        let active_cols = &self.columns[..self.active_columns];
        let active_mask = self.active_column_mask.as_deref();
        let col_cursors = &open.columns;
        let orig_rg_cursor = self.orig_rg_cursor;
        let chunk_bytes = &mut self.chunk_bytes;
        open.live_sparse_pages.retain(|&leaf, pages| {
            let Some(min_row) = active_cols
                .iter()
                .enumerate()
                .filter(|(c, col)| {
                    active_mask.is_none_or(|m| m[*c]) && col.leaves.iter().any(|l| l.leaf == leaf)
                })
                .map(|(c, _)| orig_rg_cursor.saturating_sub(col_cursors[c].pending_skips))
                .min()
            else {
                return false;
            };
            while let Some(&(end_row, len)) = pages.front() {
                if end_row <= min_row {
                    pages.pop_front();
                    *chunk_bytes = chunk_bytes.saturating_sub(len);
                } else {
                    break;
                }
            }
            !pages.is_empty()
        });
    }

    /// Updates live compressed-byte metrics and per-leaf memory estimates as
    /// contiguous chunks or sparse page ranges are delivered into this state.
    fn account_delivered_bytes(
        &mut self,
        leaf: usize,
        bytes_added: u64,
        uncompressed_size: u64,
        num_rows: u64,
    ) {
        self.chunk_bytes = self.chunk_bytes.saturating_add(bytes_added);
        self.metrics.decode.compressed_bytes_consumed = self
            .metrics
            .decode
            .compressed_bytes_consumed
            .saturating_add(bytes_added);
        if !self.estimated_leaves.contains(&leaf) {
            self.estimated_leaves.push(leaf);
            let per_row = uncompressed_size / num_rows.max(1);
            let batch_est = usize::try_from(per_row)
                .unwrap_or(usize::MAX)
                .saturating_mul(self.initial_batch_rows);
            self.estimated_decode_state_bytes =
                self.estimated_decode_state_bytes.saturating_add(batch_est);
        }
    }

    /// Delivers a full contiguous chunk for `leaf`.
    pub(crate) fn deliver_leaf_contiguous(&mut self, leaf: usize, chunk: ChunkInput) {
        let len = chunk.bytes.byte_len();
        self.account_delivered_bytes(leaf, len, chunk.uncompressed_size, chunk.meta.num_rows);
        if let Some(open) = self.stage.as_open_mut() {
            open.staged_chunks.insert(leaf, chunk);
        }
    }

    /// Delivers newly fetched sparse pages (and optional `dict_prefix` on first
    /// delivery) for `leaf`, pushing directly into already-open column decoders
    /// so boundary page decoders stay open across windows with zero
    /// re-decompressions.
    pub(crate) fn deliver_leaf_sparse(
        &mut self,
        leaf: usize,
        dict_prefix: Option<(bytes::Bytes, u64)>,
        pages: Vec<SparsePage>,
        meta: ChunkDecodeInfo,
        uncompressed_size: u64,
    ) {
        let bytes_added = dict_prefix
            .as_ref()
            .map_or(0, |(b, _)| b.len() as u64)
            .saturating_add(pages.iter().map(|p| p.bytes.len() as u64).sum::<u64>());
        self.account_delivered_bytes(leaf, bytes_added, uncompressed_size, meta.num_rows);

        let Some(open) = self.stage.as_open_mut() else {
            return;
        };

        let mut any_unopened = false;
        let mut open_targets = Vec::new();
        let active_mask = self.active_column_mask.as_deref();
        for (c, col) in self.columns.iter().take(self.active_columns).enumerate() {
            if active_mask.is_none_or(|m| m[c]) && col.leaves.iter().any(|l| l.leaf == leaf) {
                if open.columns[c].decoder.is_some() {
                    open_targets.push(c);
                } else {
                    any_unopened = true;
                }
            }
        }

        if !pages.is_empty() && (any_unopened || !open_targets.is_empty()) {
            open.live_sparse_pages
                .entry(leaf)
                .or_default()
                .extend(pages.iter().map(sparse_page_entry));
        }

        if any_unopened {
            let entry = open
                .staged_chunks
                .entry(leaf)
                .or_insert_with(|| ChunkInput {
                    bytes: ChunkBytes::Sparse {
                        dict_prefix: dict_prefix.clone(),
                        pages: VecDeque::new(),
                    },
                    meta,
                    uncompressed_size,
                });
            if let ChunkBytes::Sparse {
                dict_prefix: existing_dict,
                pages: staged_pages,
                ..
            } = &mut entry.bytes
            {
                if existing_dict.is_none() && dict_prefix.is_some() {
                    *existing_dict = dict_prefix;
                }
                staged_pages.extend(pages.iter().cloned());
            }
        }

        if open_targets.len() == 1 {
            if let Some(decoder) = &mut open.columns[open_targets[0]].decoder {
                decoder.push_sparse_pages(leaf, pages);
            }
        } else {
            for c in open_targets {
                if let Some(decoder) = &mut open.columns[c].decoder {
                    decoder.push_sparse_pages(leaf, pages.clone());
                }
            }
        }

        self.reclaim_consumed_sparse_pages();
    }

    /// Lazily opens `columns[c].decoder` if it is not yet open, dropping staged
    /// chunk buffers once no remaining unopened column needs them.
    fn ensure_column_open(&mut self, c: usize) -> Result<()> {
        let needs_open = self
            .stage
            .as_open()
            .is_some_and(|open| open.columns[c].decoder.is_none());
        if !needs_open {
            return Ok(());
        }
        let decoder = match self.stage.as_open() {
            Some(open) => {
                let decoder =
                    self.open_column_decoder(&self.columns[c], &open.staged_chunks, &open.budget)?;
                if decoder.rows_left() < self.rg_total_rows {
                    return Err(chunk_ended(&self.columns[c], self.row_group));
                }
                decoder
            }
            None => {
                return Err(ParquetError::general(
                    "The row group decoder has no open columns",
                ));
            }
        };
        let active_mask = self.active_column_mask.as_deref();
        if let Some(open) = self.stage.as_open_mut() {
            open.columns[c].decoder = Some(decoder);
            for leaf in &self.columns[c].leaves {
                let still_needed = self
                    .columns
                    .iter()
                    .take(self.active_columns)
                    .enumerate()
                    .any(|(other, col)| {
                        active_mask.is_none_or(|m| m[other])
                            && open.columns[other].decoder.is_none()
                            && col.leaves.iter().any(|l| l.leaf == leaf.leaf)
                    });
                if !still_needed {
                    open.staged_chunks.remove(&leaf.leaf);
                }
            }
        }
        Ok(())
    }

    /// Ensures `columns[c]` is open and flushes any deferred `pending_skips`.
    pub(super) fn open_and_flush_column(&mut self, c: usize) -> Result<()> {
        self.ensure_column_open(c)?;
        let mut flushed = false;
        {
            let Some(open) = self.stage.as_open_mut() else {
                return Err(ParquetError::general(
                    "The row group decoder has no open columns",
                ));
            };
            let cursor = &mut open.columns[c];
            let skip = cursor.pending_skips;
            if skip > 0 {
                let decoder = cursor.decoder.as_mut().expect("column opened above");
                let skipped = decoder.skip(skip)?;
                if skipped != skip {
                    return Err(chunk_ended(&self.columns[c], self.row_group));
                }
                cursor.pending_skips = 0;
                flushed = true;
            }
        }
        if flushed {
            self.reclaim_consumed_sparse_pages();
        }
        Ok(())
    }

    /// Selectively decodes a flat, undecoded filter column against the current
    /// narrowed `win.sel`, splitting any short-read tail into `pending_windows`.
    pub(super) fn decode_filter_column_selected(
        &mut self,
        win: &mut RowWindow,
        col_idx: usize,
        compact_views: bool,
        pool: Option<&mut BufPool>,
    ) -> Result<()> {
        self.open_and_flush_column(col_idx)?;
        let want = win.sel.len();
        let output_columns = self.output_columns();
        let decoder = self.stage.flat_decoder_mut(col_idx)?;
        let (array, consumed) = match pool {
            Some(pool) if col_idx < output_columns => {
                let mut col_pool = pool.column_mut(col_idx);
                decoder.read_selected_ir_pooled(&win.sel, compact_views, &mut col_pool)?
            }
            _ => decoder.read_selected_ir(&win.sel, compact_views)?,
        };
        if consumed == 0 {
            return Err(chunk_ended(&self.columns[col_idx], self.row_group));
        }
        if consumed < want {
            self.split_open_window(win, consumed);
        }
        debug_assert_eq!(array.len(), win.sel.selected_count());
        win.columns[col_idx] = WindowColumn::Selected {
            col: array,
            rel_pos: None,
        };
        Ok(())
    }

    /// Opens columns in `to_decode`, flushes their deferred `pending_skips`,
    /// and when `plan_nested` is set plans dense nested `BatchBudget` across
    /// them (splitting `win` on a budget short read). Selective nested outputs
    /// skip dense planning here because `NestedDecoder::read_selected_ir` skips
    /// unselected gap pages and plans only surviving runs.
    fn prepare_columns_for_decode(
        &mut self,
        win: &mut RowWindow,
        to_decode: &[usize],
        plan_nested: bool,
    ) -> Result<()> {
        for &c in to_decode {
            self.ensure_column_open(c)?;
        }

        let mut flushed = false;
        {
            let Some(open) = self.stage.as_open_mut() else {
                return Err(ParquetError::general(
                    "The row group decoder has no open columns",
                ));
            };

            for &c in to_decode {
                let cursor = &mut open.columns[c];
                let skip = cursor.pending_skips;
                if skip > 0 {
                    let decoder = cursor.decoder.as_mut().expect("column opened above");
                    let skipped = decoder.skip(skip)?;
                    if skipped != skip {
                        return Err(chunk_ended(&self.columns[c], self.row_group));
                    }
                    cursor.pending_skips = 0;
                    flushed = true;
                }
            }

            if plan_nested && self.has_nested_columns {
                let mut nested: Vec<&mut NestedDecoder> = open
                    .columns
                    .iter_mut()
                    .enumerate()
                    .filter_map(|(idx, cursor)| match cursor.decoder.as_mut() {
                        Some(ColumnDecoder::Nested(d)) if to_decode.contains(&idx) => Some(d),
                        _ => None,
                    })
                    .collect();
                if !nested.is_empty() {
                    let (row, group) = (self.orig_rg_cursor, self.row_group);
                    let name = || format!("Row {row} of row group {group}");
                    let planned = plan_rows(&mut nested, win.sel.len(), &name)?;
                    if planned > 0 && planned < win.sel.len() {
                        split_window(win, planned, &mut open.pending_windows);
                    }
                }
            }
        }
        if flushed {
            self.reclaim_consumed_sparse_pages();
        }
        Ok(())
    }

    /// Prepares and densely decodes every column index in `to_decode` into
    /// `win.columns`.
    fn decode_dense_columns(
        &mut self,
        win: &mut RowWindow,
        to_decode: &[usize],
        mut pool: Option<&mut BufPool>,
    ) -> Result<()> {
        self.prepare_columns_for_decode(win, to_decode, true)?;

        let Some(open) = self.stage.as_open_mut() else {
            return Err(ParquetError::general(
                "The row group decoder has no open columns",
            ));
        };

        let output_columns = self.output_plan.physical_columns();
        for &c in to_decode {
            let want = win.sel.len();
            let decoder = open.columns[c]
                .decoder
                .as_mut()
                .expect("column opened above");
            let array = match (decoder, pool.as_deref_mut()) {
                (ColumnDecoder::Flat(d), Some(pool)) if c < output_columns => {
                    let mut col_pool = pool.column_mut(c);
                    d.read_ir_pooled(want, &mut col_pool)?
                }
                (other, _) => other.read(want)?,
            };
            if array.is_empty() {
                return Err(chunk_ended(&self.columns[c], self.row_group));
            }
            if array.len() < want {
                split_window(win, array.len(), &mut open.pending_windows);
            }
            win.columns[c] = WindowColumn::Dense(array);
        }

        Ok(())
    }

    /// Ensures every column index in `needed` is decoded into `win.columns`
    /// aligned to `win.sel.len()`, flushing `pending_skips`, respecting nested
    /// `BatchBudget`, and splitting any short-read tails into `pending_windows`.
    pub(super) fn ensure_columns_decoded(
        &mut self,
        win: &mut RowWindow,
        needed: &[usize],
        pool: Option<&mut BufPool>,
    ) -> Result<()> {
        let mut to_decode = std::mem::take(&mut self.scratch_to_decode);
        to_decode.clear();
        for &c in needed {
            debug_assert!(
                !matches!(win.columns[c], WindowColumn::Consumed),
                "ensure_columns_decoded called on consumed column {c}"
            );
            if win.columns[c].is_undecoded() && !to_decode.contains(&c) {
                to_decode.push(c);
            }
        }
        let res = if to_decode.is_empty() {
            Ok(())
        } else {
            self.decode_dense_columns(win, &to_decode, pool)
        };
        self.scratch_to_decode = to_decode;
        res
    }

    /// Decodes any still-undecoded output columns (`0..self.output_columns()`)
    /// after all active filters have run on `win`, using selective decoding
    /// (`read_selected`) for flat columns when `win.sel` is a partial mask.
    pub(super) fn ensure_output_columns_decoded(
        &mut self,
        win: &mut RowWindow,
        has_residual_filters: bool,
        mut pool: Option<&mut BufPool>,
    ) -> Result<()> {
        let mut to_decode = std::mem::take(&mut self.scratch_to_decode);
        to_decode.clear();
        let output_columns = self.output_columns();
        for (c, col) in win.columns.iter().enumerate().take(output_columns) {
            debug_assert!(
                !matches!(col, WindowColumn::Consumed),
                "ensure_output_columns_decoded called on consumed column {c}"
            );
            if col.is_undecoded() {
                to_decode.push(c);
            }
        }
        if to_decode.is_empty() {
            self.scratch_to_decode = to_decode;
            return Ok(());
        }

        if win.sel.is_all() && !has_residual_filters {
            let res = self.decode_dense_columns(win, &to_decode, pool);
            self.scratch_to_decode = to_decode;
            return res;
        }

        let res = (|| -> Result<()> {
            self.prepare_columns_for_decode(win, &to_decode, win.sel.is_all())?;

            let Some(open) = self.stage.as_open_mut() else {
                return Err(ParquetError::general(
                    "The row group decoder has no open columns",
                ));
            };

            let output_columns = self.output_plan.physical_columns();
            for &c in &to_decode {
                if win.sel.is_empty() {
                    break;
                }
                let want = win.sel.len();
                let decoder = open.columns[c]
                    .decoder
                    .as_mut()
                    .expect("column opened above");
                match decoder {
                    ColumnDecoder::Flat(d) => {
                        let compact_views = !win.shared_view_columns.contains(&c);
                        let (array, consumed) = match pool.as_deref_mut() {
                            Some(pool) if c < output_columns => {
                                let mut col_pool = pool.column_mut(c);
                                d.read_selected_ir_pooled(&win.sel, compact_views, &mut col_pool)?
                            }
                            _ => d.read_selected_ir(&win.sel, compact_views)?,
                        };
                        if consumed == 0 {
                            return Err(chunk_ended(&self.columns[c], self.row_group));
                        }
                        if consumed < want {
                            split_window(win, consumed, &mut open.pending_windows);
                        }
                        debug_assert_eq!(array.len(), win.sel.selected_count());
                        win.columns[c] = WindowColumn::Selected {
                            col: array,
                            rel_pos: None,
                        };
                    }
                    ColumnDecoder::Nested(d) => {
                        let compact_views = !win.shared_view_columns.contains(&c);
                        let (array, consumed) = d.read_selected_ir(&win.sel, compact_views)?;
                        if consumed == 0 {
                            return Err(chunk_ended(&self.columns[c], self.row_group));
                        }
                        if consumed < want {
                            split_window(win, consumed, &mut open.pending_windows);
                        }
                        debug_assert_eq!(array.len(), win.sel.selected_count());
                        win.columns[c] = WindowColumn::Selected {
                            col: array,
                            rel_pos: None,
                        };
                    }
                }
            }

            Ok(())
        })();
        self.scratch_to_decode = to_decode;
        res
    }

    /// Accounts `pending_skips += cur_len` for every column NOT decoded in
    /// `win`, updates `orig_rg_cursor`, `selected_ordinal`, and `rows_decoded`,
    /// reclaims compressed bytes of sparse pages now behind every active
    /// cursor, and returns whether `rows_decoded` was already accounted for
    /// this window.
    pub(super) fn skip_undecoded_and_advance(
        &mut self,
        win: &RowWindow,
        cur_len: usize,
        survivors: usize,
    ) -> bool {
        if let Some(open) = self.stage.as_open_mut() {
            for (cursor, col) in open.columns.iter_mut().zip(&win.columns) {
                if col.is_undecoded() {
                    cursor.pending_skips += cur_len;
                }
            }
        }
        let accounted = if win.filter_accounted {
            true
        } else {
            let any_decoded = win.peeked || win.columns.iter().any(|c| !c.is_undecoded());
            if any_decoded {
                self.metrics.decode.rows_decoded += cur_len as u64;
            }
            any_decoded
        };
        self.orig_rg_cursor += cur_len;
        self.selected_ordinal += survivors;
        self.reclaim_consumed_sparse_pages();
        accounted
    }

    /// Keeps the supplied bounds, preserving filter progress in any tail.
    pub(super) fn trim_payload_window(&mut self, win: &mut RowWindow, bounds: Range<usize>) {
        let end = bounds.end - bounds.start;
        if bounds.start > 0 {
            self.trim_window_leading(win, bounds.start);
        }
        if end < win.sel.len()
            && let Some(open) = self.stage.as_open_mut()
        {
            split_window(win, end, &mut open.pending_windows);
        }
    }

    /// Trims `lead` leading unselected rows off `win`, advancing decoders
    /// through the same accounting as an eliminated window.
    pub(super) fn trim_window_leading(&mut self, win: &mut RowWindow, lead: usize) {
        debug_assert!(lead > 0 && lead < win.sel.len());
        if !win.filter_accounted && (win.peeked || win.columns.iter().any(|c| !c.is_undecoded())) {
            self.metrics.decode.rows_decoded += lead as u64;
        }
        if let Some(open) = self.stage.as_open_mut() {
            for (cursor, col) in open.columns.iter_mut().zip(&mut win.columns) {
                match col {
                    WindowColumn::Dense(_) => {
                        let WindowColumn::Dense(arr) =
                            std::mem::replace(col, WindowColumn::Undecoded)
                        else {
                            unreachable!()
                        };
                        let len = arr.len();
                        *col = WindowColumn::Dense(
                            arr.into_slice(lead, len - lead).expect("valid window trim"),
                        );
                    }
                    WindowColumn::Undecoded => cursor.pending_skips += lead,
                    WindowColumn::Selected { .. } | WindowColumn::Consumed => {}
                }
            }
        }
        win.sel = win.sel.slice(lead, win.sel.len() - lead);
        if let Some(pre) = win.pre_filter_sel.as_mut() {
            let lead_pre = pre.slice(0, lead);
            for tracker in &mut self.payload_page_trackers {
                tracker.record_candidates(win.rg_start, &lead_pre);
            }
            *pre = pre.slice(lead, pre.len() - lead);
        }
        win.rg_start += lead;
        self.orig_rg_cursor += lead;
        self.reclaim_consumed_sparse_pages();
    }

    /// Splits `win` at `keep` (`0 < keep < win.sel.len()`), queuing the tail on
    /// `pending_windows`.
    pub(super) fn split_open_window(&mut self, win: &mut RowWindow, keep: usize) {
        if let Some(open) = self.stage.as_open_mut() {
            split_window(win, keep, &mut open.pending_windows);
        }
    }

    /// Bounds a payload window to at most `room` emitted rows (and any active
    /// `budget.limit`) after `budget.offset`, before any payload fetch or
    /// decode. Keeping the tail on `pending_windows` ensures `orig_rg_cursor`
    /// advances strictly to the split point without decoding past the needed
    /// rows.
    pub(super) fn truncate_payload_window(
        &mut self,
        win: &mut RowWindow,
        budget: RowBudget,
        room: usize,
    ) {
        let take_cap = budget.limit.map_or(room, |limit| room.min(limit));
        if take_cap == 0 {
            return;
        }
        let needed = budget.offset.saturating_add(take_cap);
        if needed >= win.sel.selected_count() {
            return;
        }
        let prefix = win
            .sel
            .as_mask_slice()
            .map_or(needed, |mask| mask.prefix_for_selected(needed));
        self.split_open_window(win, prefix);
    }

    /// Trims unselected boundary rows and splits before the first unselected
    /// gap spanning a full output-only data page.
    pub(super) fn narrow_on_demand_payload_window<S: ResidencySource>(
        &mut self,
        win: &mut RowWindow,
        source: &S,
    ) {
        if let Some(bounds) = win.sel.selected_bounds() {
            self.trim_payload_window(win, bounds);
        }
        let win_rg_start = win.rg_start;
        if let Some(split_at) = win.sel.find_page_skipping_gap(|g| {
            source.gap_skips_payload_page(win_rg_start + g.start..win_rg_start + g.end)
        }) {
            self.split_open_window(win, split_at);
        }
    }

    /// Bounds newly pulled filter windows to [`MAX_FILTER_WINDOW_ROWS`] so
    /// deferred relative survivor positions fit in `u16`, leaving unfiltered
    /// scans at the caller's configured batch length.
    #[inline]
    pub(super) fn cap_window_len(has_residual_filters: bool, max_len: usize) -> usize {
        if has_residual_filters {
            max_len.min(MAX_FILTER_WINDOW_ROWS)
        } else {
            max_len
        }
    }

    /// Takes the next window of at most `max_len` rows from `self.cursor`,
    /// starting at the row-group-local row `rg_start`, with every column
    /// undecoded and `FilterProgress::At(0)` when filters are non-empty.
    pub(super) fn take_cursor_window(
        &mut self,
        has_filters: bool,
        rg_start: usize,
        max_len: usize,
    ) -> RowWindow {
        let max_len = if self.interval_boundaries.is_empty() {
            max_len
        } else {
            let idx = self.interval_boundaries.partition_point(|&b| b <= rg_start);
            if let Some(&next_b) = self.interval_boundaries.get(idx) {
                max_len.min(next_b - rg_start)
            } else {
                max_len
            }
        };
        let sel = if self.leaf_page_indexes.is_empty() {
            self.cursor.take_window(max_len)
        } else {
            let indexes = &self.leaf_page_indexes;
            self.cursor
                .take_window_stopping_at(max_len, self.min_page_rows, |gap| {
                    indexes.iter().any(|oi| oi.has_page_within(&gap))
                })
        };
        debug_assert_ne!(sel.len(), 0);
        let pre_filter_sel = (!self.payload_page_trackers.is_empty()).then(|| sel.clone());
        let filter_progress = if has_filters {
            FilterProgress::START
        } else {
            FilterProgress::Done
        };
        RowWindow {
            rg_start,
            sel,
            pre_filter_sel,
            columns: (0..self.active_columns)
                .map(|_| WindowColumn::Undecoded)
                .collect(),
            filter_progress,
            peeked: false,
            filter_accounted: false,
            shared_view_columns: Vec::new(),
            expr_leaf_masks: Vec::new(),
        }
    }
}
