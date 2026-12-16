//! Column-decoder lifecycle for [`RowGroupDecoder`]: lazy opening from
//! contiguous or sparse chunks, incremental page delivery, deferred skip
//! flushing, and dense/selective decoding into [`RowWindow`] slots.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};
use par1_ir::buffer::BufPool;

use crate::flat::FlatLeafDecoder;
use crate::nested::leaf::NestedLeafDecoder;
use crate::nested::{BatchBudget, NestedDecoder, plan_rows};
use crate::page::SparsePage;
use crate::value::{ChunkMeta, ChunkOptions};

use super::types::{
    BoundColumn, ChunkBytes, ColumnCursor, ColumnDecoder, LeafChunk, OpenRowGroup, RowGroupStage,
    RowWindow, WindowColumn,
};
use super::window_state::split_window;
use super::{RowGroupDecoder, RowGroupState, chunk_ended};

#[inline]
fn sparse_page_entry(sp: &SparsePage) -> (usize, u64) {
    let end_row =
        usize::try_from(sp.first_row_index.saturating_add(sp.row_count)).unwrap_or(usize::MAX);
    (end_row, sp.bytes.len() as u64)
}

impl RowGroupState {
    /// Returns `ChunkOptions` with this row group's [`SharedPageCache`] and/or
    /// validated `OffsetIndex` attached for `leaf`, or `None` when
    /// `self.options` can be used directly with zero overhead.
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
        chunks: &HashMap<usize, LeafChunk>,
        budget: &BatchBudget,
    ) -> Result<ColumnDecoder> {
        let get_chunk = |leaf: usize| -> Result<&LeafChunk> {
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
                ChunkBytes::Sparse {
                    dict_prefix,
                    pages,
                    skipped_pages,
                } => {
                    let mut d = FlatLeafDecoder::try_new_sparse(
                        dict_prefix.clone(),
                        pages.clone(),
                        &leaf.descriptor,
                        &chunk.meta,
                        &column.ir_type,
                        opts,
                    )?;
                    if *skipped_pages > 0 {
                        d.record_pages_skipped(*skipped_pages);
                    }
                    d
                }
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
                ChunkBytes::Sparse {
                    dict_prefix,
                    pages,
                    skipped_pages,
                } => {
                    let mut d = NestedLeafDecoder::try_new_sparse(
                        dict_prefix.clone(),
                        pages.clone(),
                        &leaf.descriptor,
                        &chunk.meta,
                        &plan.data_type,
                        opts,
                        shape,
                    )?;
                    if *skipped_pages > 0 {
                        d.record_pages_skipped(*skipped_pages);
                    }
                    d
                }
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
    /// `self.metrics.handoff.decode` without double counting.
    pub(super) fn drain_page_metrics(&mut self) {
        if let Some(open) = self.stage.as_open_mut() {
            let decode = &mut self.metrics.handoff.decode;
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
        let col_cursors = &open.columns;
        let orig_rg_cursor = self.orig_rg_cursor;
        let chunk_bytes = &mut self.chunk_bytes;
        open.live_sparse_pages.retain(|&leaf, pages| {
            let Some(min_row) = active_cols
                .iter()
                .enumerate()
                .filter(|(_, col)| col.leaves.iter().any(|l| l.leaf == leaf))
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

    /// Lazily initializes column decoders for `0..self.active_columns`.
    pub(super) fn open(&mut self, chunks: HashMap<usize, LeafChunk>) -> Result<()> {
        let mut columns = Vec::with_capacity(self.active_columns);
        let active_slice = &self.columns[..self.active_columns];
        let weight = active_slice
            .iter()
            .filter_map(|c| c.nested.as_ref())
            .map(|f| f.weight())
            .fold(0, u64::saturating_add);
        let budget =
            BatchBudget::with_batch_bytes(weight, self.batch_bytes, self.options.max_row_bytes);
        let remaining_rg_rows = self.cursor.remaining_rows() as u64;
        for column in active_slice {
            let decoder = self.open_column_decoder(column, &chunks, &budget)?;
            if decoder.rows_left() < remaining_rg_rows {
                return Err(chunk_ended(column, self.row_group));
            }
            columns.push(ColumnCursor::open(decoder));
        }
        let mut live_sparse_pages = HashMap::new();
        for (&leaf, chunk) in &chunks {
            if let ChunkBytes::Sparse { pages, .. } = &chunk.bytes
                && !pages.is_empty()
                && active_slice
                    .iter()
                    .any(|col| col.leaves.iter().any(|l| l.leaf == leaf))
            {
                live_sparse_pages.insert(leaf, pages.iter().map(sparse_page_entry).collect());
            }
        }
        self.metrics.handoff.decode.row_groups_read = 1;
        self.metrics.handoff.decode.compressed_bytes_consumed = self.chunk_bytes;
        self.stage = RowGroupStage::Open(OpenRowGroup {
            columns,
            staged_chunks: HashMap::new(),
            live_sparse_pages,
            budget,
            pending_windows: VecDeque::new(),
        });
        Ok(())
    }

    /// Delivers newly fetched sparse pages (and optional `dict_prefix` on first
    /// delivery) for `leaf` in incremental `FilterFirst` mode, pushing directly
    /// into already-open column decoders so boundary page decoders stay open
    /// across windows with zero re-decompressions.
    fn deliver_leaf_sparse(
        &mut self,
        leaf: usize,
        dict_prefix: Option<(bytes::Bytes, u64)>,
        pages: Vec<SparsePage>,
        meta: ChunkMeta,
        uncompressed_size: u64,
    ) {
        let bytes_added = dict_prefix
            .as_ref()
            .map_or(0, |(b, _)| b.len() as u64)
            .saturating_add(pages.iter().map(|p| p.bytes.len() as u64).sum::<u64>());
        self.chunk_bytes = self.chunk_bytes.saturating_add(bytes_added);
        self.metrics.handoff.decode.compressed_bytes_consumed = self
            .metrics
            .handoff
            .decode
            .compressed_bytes_consumed
            .saturating_add(bytes_added);

        let Some(open) = self.stage.as_open_mut() else {
            return;
        };

        let mut any_unopened = false;
        let mut open_targets = Vec::new();
        for (c, col) in self.columns.iter().take(self.active_columns).enumerate() {
            if col.leaves.iter().any(|l| l.leaf == leaf) {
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
            let entry = open.staged_chunks.entry(leaf).or_insert_with(|| LeafChunk {
                bytes: ChunkBytes::Sparse {
                    dict_prefix: dict_prefix.clone(),
                    pages: VecDeque::new(),
                    skipped_pages: 0,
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
                self.open_column_decoder(&self.columns[c], &open.staged_chunks, &open.budget)?
            }
            None => {
                return Err(ParquetError::general(
                    "The row group decoder has no open columns",
                ));
            }
        };
        if let Some(open) = self.stage.as_open_mut() {
            open.columns[c].decoder = Some(decoder);
            for leaf in &self.columns[c].leaves {
                let still_needed = self
                    .columns
                    .iter()
                    .take(self.active_columns)
                    .enumerate()
                    .any(|(other, col)| {
                        open.columns[other].decoder.is_none()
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
        let output_columns = self.output_columns;
        let decoder = self.stage.flat_decoder_mut(col_idx)?;
        let (array, consumed) = match pool {
            Some(pool) if col_idx < output_columns => {
                let base_slot = par1_ir::buffer::column_pool_slot(col_idx, 0);
                decoder.read_selected_ir_pooled(&win.sel, compact_views, pool, base_slot)?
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

        let output_columns = self.output_columns;
        for &c in to_decode {
            let want = win.sel.len();
            let decoder = open.columns[c]
                .decoder
                .as_mut()
                .expect("column opened above");
            let array = match (decoder, pool.as_deref_mut()) {
                (ColumnDecoder::Flat(d), Some(pool)) if c < output_columns => {
                    let base_slot = par1_ir::buffer::column_pool_slot(c, 0);
                    d.read_ir_pooled(want, pool, base_slot)?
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

    /// Decodes any still-undecoded output columns (`0..self.output_columns`)
    /// after all active filters have run on `win`, using selective decoding
    /// (`read_selected`) for flat columns when `win.sel` is a partial mask.
    pub(super) fn ensure_output_columns_decoded(
        &mut self,
        win: &mut RowWindow,
        has_filter_runtime: bool,
        mut pool: Option<&mut BufPool>,
    ) -> Result<()> {
        let mut to_decode = std::mem::take(&mut self.scratch_to_decode);
        to_decode.clear();
        for (c, col) in win.columns.iter().enumerate().take(self.output_columns) {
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

        if win.sel.is_all() && !has_filter_runtime {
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

            let output_columns = self.output_columns;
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
                                let base_slot = par1_ir::buffer::column_pool_slot(c, 0);
                                d.read_selected_ir_pooled(&win.sel, compact_views, pool, base_slot)?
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
    /// and reclaims compressed bytes of sparse pages now behind every active
    /// cursor.
    pub(super) fn skip_undecoded_and_advance(
        &mut self,
        win: &RowWindow,
        cur_len: usize,
        survivors: usize,
    ) {
        if let Some(open) = self.stage.as_open_mut() {
            for (cursor, col) in open.columns.iter_mut().zip(&win.columns) {
                if col.is_undecoded() {
                    cursor.pending_skips += cur_len;
                }
            }
        }
        let any_decoded = win.peeked || win.columns.iter().any(|c| !c.is_undecoded());
        if any_decoded {
            self.metrics.handoff.decode.rows_decoded += cur_len as u64;
        }
        self.orig_rg_cursor += cur_len;
        self.selected_ordinal += survivors;
        self.reclaim_consumed_sparse_pages();
    }
}

impl RowGroupDecoder {
    /// Records omitted sparse pages directly in this row group's metrics.
    pub(crate) fn record_sparse_skipped_pages(&mut self, skipped: u64) {
        self.state.metrics.handoff.decode.pages_skipped = self
            .state
            .metrics
            .handoff
            .decode
            .pages_skipped
            .saturating_add(skipped);
    }

    /// Current RG-local cursor of the next unfinalized window.
    #[inline]
    pub(crate) fn orig_rg_cursor(&self) -> usize {
        self.state.orig_rg_cursor
    }

    /// Delivers a full contiguous chunk for an unindexed leaf in incremental
    /// `FilterFirst` mode.
    pub(crate) fn deliver_leaf_contiguous(&mut self, leaf: usize, chunk: LeafChunk) {
        let len = chunk.bytes.byte_len();
        self.state.chunk_bytes = self.state.chunk_bytes.saturating_add(len);
        self.state.metrics.handoff.decode.compressed_bytes_consumed = self
            .state
            .metrics
            .handoff
            .decode
            .compressed_bytes_consumed
            .saturating_add(len);
        if let Some(open) = self.state.stage.as_open_mut() {
            open.staged_chunks.insert(leaf, chunk);
        }
    }

    /// Delivers newly fetched sparse pages (and optional `dict_prefix` on first
    /// delivery) for `leaf` in incremental `FilterFirst` mode.
    pub(crate) fn deliver_leaf_sparse(
        &mut self,
        leaf: usize,
        dict_prefix: Option<(bytes::Bytes, u64)>,
        pages: Vec<SparsePage>,
        meta: ChunkMeta,
        uncompressed_size: u64,
    ) {
        self.state
            .deliver_leaf_sparse(leaf, dict_prefix, pages, meta, uncompressed_size);
    }
}
