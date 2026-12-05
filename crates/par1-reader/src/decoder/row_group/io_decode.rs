//! Lazy column-decoder opening, chunk/sparse-page delivery, deferred skip
//! flushing, and dense/selective column decoding for [`RowGroupDecoder`].

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};

use crate::column::{ChunkMeta, FlatLeafDecoder, NestedLeafDecoder, SparsePage};
use crate::nested::{BatchBudget, NestedDecoder, plan_rows};

use super::types::{
    ColumnDecoder, Columns, DecodeColumn, LiveColumn, PendingWindow, RowGroupChunk,
    RowGroupChunkData,
};
use super::window_state::split_window;
use super::{RowGroupDecoder, chunk_ended};

impl RowGroupDecoder {
    /// Makes the column decoder of `column` from `chunks`.
    fn make_reader(
        &self,
        column: &DecodeColumn,
        chunks: &HashMap<usize, RowGroupChunk>,
        budget: &BatchBudget,
    ) -> Result<ColumnDecoder> {
        let get_chunk = |leaf: usize| -> Result<&RowGroupChunk> {
            chunks.get(&leaf).ok_or_else(|| {
                ParquetError::General(format!(
                    "The row group decoder has no chunk of {} (leaf {leaf})",
                    column.name()
                ))
            })
        };
        let Some(field) = &column.nested else {
            let Some(leaf) = column.leaves.first() else {
                return Err(ParquetError::General(format!(
                    "{} has no leaf",
                    column.name()
                )));
            };
            let chunk = get_chunk(leaf.leaf)?;
            let reader = match &chunk.data {
                RowGroupChunkData::Contiguous(bytes) => FlatLeafDecoder::try_new(
                    bytes.clone(),
                    &leaf.descriptor,
                    &chunk.meta,
                    &column.ir_type,
                    &self.options,
                )?,
                RowGroupChunkData::Sparse {
                    dict_prefix,
                    pages,
                    skipped_pages,
                } => {
                    let mut r = FlatLeafDecoder::try_new_sparse(
                        dict_prefix.clone(),
                        pages.clone(),
                        &leaf.descriptor,
                        &chunk.meta,
                        &column.ir_type,
                        &self.options,
                    )?;
                    if *skipped_pages > 0 {
                        r.record_pages_skipped(*skipped_pages);
                    }
                    r
                }
            };
            debug_assert_eq!(reader.data_type(), &column.ir_type);
            return Ok(ColumnDecoder::Flat(reader));
        };
        let mut leaves = Vec::with_capacity(column.leaves.len());
        for (leaf, plan) in column.leaves.iter().zip(&field.leaves) {
            let chunk = get_chunk(leaf.leaf)?;
            let shape = plan.shape_for_chunk(
                chunk.uncompressed_size,
                chunk.meta.num_values,
                self.options.max_page_size,
            );
            let leaf_decoder = match &chunk.data {
                RowGroupChunkData::Contiguous(bytes) => NestedLeafDecoder::try_new(
                    bytes.clone(),
                    &leaf.descriptor,
                    &chunk.meta,
                    &plan.data_type,
                    &self.options,
                    shape,
                )?,
                RowGroupChunkData::Sparse {
                    dict_prefix,
                    pages,
                    skipped_pages,
                } => {
                    let mut r = NestedLeafDecoder::try_new_sparse(
                        dict_prefix.clone(),
                        pages.clone(),
                        &leaf.descriptor,
                        &chunk.meta,
                        &plan.data_type,
                        &self.options,
                        shape,
                    )?;
                    if *skipped_pages > 0 {
                        r.record_pages_skipped(*skipped_pages);
                    }
                    r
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
    /// `self.metrics` without double counting.
    pub(super) fn drain_page_metrics(&mut self) {
        if let Columns::Open { readers, .. } = &mut self.state {
            for reader in readers.iter_mut().flatten() {
                let m = reader.take_page_metrics();
                self.metrics.pages_decompressed = self
                    .metrics
                    .pages_decompressed
                    .saturating_add(m.pages_decompressed);
                self.metrics.pages_skipped =
                    self.metrics.pages_skipped.saturating_add(m.pages_skipped);
            }
        }
    }

    /// Lazily initializes column decoders for `0..self.active_columns`.
    pub(super) fn open(&mut self, chunks: HashMap<usize, RowGroupChunk>) -> Result<()> {
        let mut readers = Vec::with_capacity(self.active_columns);
        let columns = Arc::clone(&self.columns);
        let active_slice = &columns[..self.active_columns];
        let weight = active_slice
            .iter()
            .filter_map(|c| c.nested.as_ref())
            .map(|f| f.weight())
            .fold(0, u64::saturating_add);
        let budget =
            BatchBudget::with_batch_bytes(weight, self.batch_bytes, self.options.max_row_bytes);
        let remaining_rg_rows = self.cursor.remaining_rows() as u64;
        for column in active_slice {
            let reader = self.make_reader(column, &chunks, &budget)?;
            if reader.rows_left() < remaining_rg_rows {
                return Err(chunk_ended(column, self.row_group));
            }
            readers.push(Some(reader));
        }
        self.metrics.row_groups_read = 1;
        self.metrics.compressed_bytes_consumed = self.chunk_bytes;
        self.state = Columns::Open {
            pending_skips: vec![0; readers.len()],
            pending_windows: VecDeque::new(),
            staged_chunks: HashMap::new(),
            budget,
            readers,
        };
        Ok(())
    }

    /// Records omitted sparse pages directly in this row group's metrics.
    pub(crate) fn record_sparse_skipped_pages(&mut self, skipped: u64) {
        self.metrics.pages_skipped = self.metrics.pages_skipped.saturating_add(skipped);
    }

    /// Current RG-local cursor of the next unfinalized window.
    #[inline]
    pub(crate) fn orig_rg_cursor(&self) -> usize {
        self.orig_rg_cursor
    }

    /// Delivers a full contiguous chunk for an unindexed leaf in incremental
    /// `FilterFirst` mode.
    pub(crate) fn deliver_leaf_contiguous(&mut self, leaf: usize, chunk: RowGroupChunk) {
        let len = chunk.data.byte_len();
        self.chunk_bytes = self.chunk_bytes.saturating_add(len);
        self.metrics.compressed_bytes_consumed =
            self.metrics.compressed_bytes_consumed.saturating_add(len);
        if let Columns::Open { staged_chunks, .. } = &mut self.state {
            staged_chunks.insert(leaf, chunk);
        }
    }

    /// Delivers newly fetched sparse pages (and optional `dict_prefix` on first
    /// delivery) for `leaf` in incremental `FilterFirst` mode, pushing directly
    /// into already-open column decoders so boundary page decoders stay open
    /// across windows with zero re-decompressions.
    pub(crate) fn deliver_leaf_sparse(
        &mut self,
        leaf: usize,
        dict_prefix: Option<(bytes::Bytes, u64)>,
        pages: Vec<SparsePage>,
        meta: ChunkMeta,
        uncompressed_size: u64,
    ) {
        let bytes_added: u64 = dict_prefix.as_ref().map_or(0, |(b, _)| b.len() as u64)
            + pages.iter().map(|p| p.bytes.len() as u64).sum::<u64>();
        self.chunk_bytes = self.chunk_bytes.saturating_add(bytes_added);
        self.metrics.compressed_bytes_consumed = self
            .metrics
            .compressed_bytes_consumed
            .saturating_add(bytes_added);

        let Columns::Open {
            readers,
            staged_chunks,
            ..
        } = &mut self.state
        else {
            return;
        };

        let mut any_unopened = false;
        let mut open_targets = Vec::new();
        for (c, col) in self.columns.iter().take(self.active_columns).enumerate() {
            if col.leaves.iter().any(|l| l.leaf == leaf) {
                if readers[c].is_some() {
                    open_targets.push(c);
                } else {
                    any_unopened = true;
                }
            }
        }

        if any_unopened {
            let entry = staged_chunks.entry(leaf).or_insert_with(|| RowGroupChunk {
                data: RowGroupChunkData::Sparse {
                    dict_prefix: dict_prefix.clone(),
                    pages: VecDeque::new(),
                    skipped_pages: 0,
                },
                meta,
                uncompressed_size,
            });
            if let RowGroupChunkData::Sparse {
                dict_prefix: existing_dict,
                pages: staged_pages,
                ..
            } = &mut entry.data
            {
                if existing_dict.is_none() && dict_prefix.is_some() {
                    *existing_dict = dict_prefix;
                }
                staged_pages.extend(pages.iter().cloned());
            }
        }

        if open_targets.len() == 1 {
            if let Some(reader) = &mut readers[open_targets[0]] {
                reader.push_sparse_pages(leaf, pages);
            }
        } else {
            for c in open_targets {
                if let Some(reader) = &mut readers[c] {
                    reader.push_sparse_pages(leaf, pages.clone());
                }
            }
        }
    }

    /// Lazily opens `readers[c]` if it is not yet open, dropping staged chunk
    /// buffers once no remaining unopened column needs them.
    fn ensure_column_open(&mut self, c: usize) -> Result<()> {
        let needs_open = matches!(
            &self.state,
            Columns::Open { readers, .. } if readers[c].is_none()
        );
        if !needs_open {
            return Ok(());
        }
        let reader = match &self.state {
            Columns::Open {
                staged_chunks,
                budget,
                ..
            } => self.make_reader(&self.columns[c], staged_chunks, budget)?,
            _ => {
                return Err(ParquetError::General(
                    "The row group decoder has no open columns".to_string(),
                ));
            }
        };
        if let Columns::Open {
            readers,
            staged_chunks,
            ..
        } = &mut self.state
        {
            readers[c] = Some(reader);
            for leaf in &self.columns[c].leaves {
                let still_needed = self
                    .columns
                    .iter()
                    .take(self.active_columns)
                    .enumerate()
                    .any(|(other, col)| {
                        readers[other].is_none() && col.leaves.iter().any(|l| l.leaf == leaf.leaf)
                    });
                if !still_needed {
                    staged_chunks.remove(&leaf.leaf);
                }
            }
        }
        Ok(())
    }

    /// Ensures `readers[c]` is open and flushes any deferred `pending_skips[c]`.
    pub(super) fn open_and_flush_column(&mut self, c: usize) -> Result<()> {
        self.ensure_column_open(c)?;
        let Columns::Open {
            readers,
            pending_skips,
            ..
        } = &mut self.state
        else {
            return Err(ParquetError::General(
                "The row group decoder has no open columns".to_string(),
            ));
        };
        let skip = pending_skips[c];
        if skip > 0 {
            let reader = readers[c].as_mut().expect("column opened above");
            let skipped = reader.skip(skip)?;
            if skipped != skip {
                return Err(chunk_ended(&self.columns[c], self.row_group));
            }
            pending_skips[c] = 0;
        }
        Ok(())
    }

    /// Mutable access to an already-open flat column chunk decoder.
    pub(super) fn flat_reader_mut(&mut self, c: usize) -> Result<&mut FlatLeafDecoder> {
        let Columns::Open { readers, .. } = &mut self.state else {
            return Err(ParquetError::General(
                "The row group decoder has no open columns".to_string(),
            ));
        };
        match readers[c].as_mut() {
            Some(ColumnDecoder::Flat(r)) => Ok(r),
            _ => Err(ParquetError::General(
                "Expected open flat column decoder".to_string(),
            )),
        }
    }

    /// Selectively decodes a flat, undecoded filter column against the current
    /// narrowed `win.sel`, splitting any short-read tail into `pending_windows`.
    pub(super) fn decode_filter_column_selected(
        &mut self,
        win: &mut PendingWindow,
        col_idx: usize,
        compact_views: bool,
    ) -> Result<()> {
        self.open_and_flush_column(col_idx)?;
        let want = win.sel.len();
        let (array, consumed) = self
            .flat_reader_mut(col_idx)?
            .read_selected_ir(&win.sel, compact_views)?;
        if consumed == 0 {
            return Err(chunk_ended(&self.columns[col_idx], self.row_group));
        }
        if consumed < want {
            self.split_open_window(win, consumed);
        }
        debug_assert_eq!(array.len(), win.sel.selected_count());
        win.live_columns[col_idx] =
            Self::filter_selected_column(&self.columns[col_idx], self.dynamic, array);
        Ok(())
    }

    /// Opens every column in `to_decode`, flushes its deferred `pending_skips`,
    /// and plans any nested `BatchBudget` across them (splitting `win` on a
    /// budget short read).
    fn prepare_columns_for_decode(
        &mut self,
        win: &mut PendingWindow,
        to_decode: &[usize],
    ) -> Result<()> {
        for &c in to_decode {
            self.ensure_column_open(c)?;
        }

        let Columns::Open {
            readers,
            pending_skips,
            pending_windows,
            ..
        } = &mut self.state
        else {
            return Err(ParquetError::General(
                "The row group decoder has no open columns".to_string(),
            ));
        };

        for &c in to_decode {
            let skip = pending_skips[c];
            if skip > 0 {
                let reader = readers[c].as_mut().expect("column opened above");
                let skipped = reader.skip(skip)?;
                if skipped != skip {
                    return Err(chunk_ended(&self.columns[c], self.row_group));
                }
                pending_skips[c] = 0;
            }
        }

        let mut nested: Vec<&mut NestedDecoder> = readers
            .iter_mut()
            .enumerate()
            .filter_map(|(idx, reader)| match reader.as_mut() {
                Some(ColumnDecoder::Nested(r)) if to_decode.contains(&idx) => Some(r),
                _ => None,
            })
            .collect();
        if !nested.is_empty() {
            let (row, group) = (self.orig_rg_cursor, self.row_group);
            let name = || format!("Row {row} of row group {group}");
            let planned = plan_rows(&mut nested, win.sel.len(), &name)?;
            if planned > 0 && planned < win.sel.len() {
                split_window(win, planned, pending_windows);
            }
        }
        Ok(())
    }

    /// Ensures every column index in `needed` is decoded into
    /// `win.live_columns` aligned to `win.sel.len()`, flushing `pending_skips`,
    /// respecting nested `BatchBudget`, and splitting any short-read tails
    /// into `pending_windows`.
    pub(super) fn ensure_columns_decoded(
        &mut self,
        win: &mut PendingWindow,
        needed: &[usize],
    ) -> Result<()> {
        let mut to_decode = Vec::new();
        for &c in needed {
            debug_assert!(
                !matches!(win.live_columns[c], LiveColumn::Consumed),
                "ensure_columns_decoded called on consumed column {c}"
            );
            if win.live_columns[c].is_undecoded() && !to_decode.contains(&c) {
                to_decode.push(c);
            }
        }
        if to_decode.is_empty() {
            return Ok(());
        }

        self.prepare_columns_for_decode(win, &to_decode)?;

        let Columns::Open {
            readers,
            pending_windows,
            ..
        } = &mut self.state
        else {
            return Err(ParquetError::General(
                "The row group decoder has no open columns".to_string(),
            ));
        };

        for &c in &to_decode {
            let want = win.sel.len();
            let reader = readers[c].as_mut().expect("column opened above");
            let array = reader.read(want)?;
            if array.is_empty() {
                return Err(chunk_ended(&self.columns[c], self.row_group));
            }
            if array.len() < want {
                split_window(win, array.len(), pending_windows);
            }
            win.live_columns[c] = Self::filter_column(&self.columns[c], self.dynamic, array);
        }

        Ok(())
    }

    /// Decodes any still-undecoded output columns (`0..self.output_columns`)
    /// after all active filters have run on `win`, using selective decoding
    /// (`read_selected`) for flat columns when `win.sel` is a partial mask.
    pub(super) fn ensure_output_columns_decoded(&mut self, win: &mut PendingWindow) -> Result<()> {
        if win.sel.is_all() && self.active_filters.is_none() {
            let output_cols: Vec<usize> = (0..self.output_columns).collect();
            return self.ensure_columns_decoded(win, &output_cols);
        }

        let mut to_decode = Vec::new();
        for (c, slot) in win
            .live_columns
            .iter()
            .enumerate()
            .take(self.output_columns)
        {
            debug_assert!(
                !matches!(slot, LiveColumn::Consumed),
                "ensure_output_columns_decoded called on consumed column {c}"
            );
            if slot.is_undecoded() {
                to_decode.push(c);
            }
        }
        if to_decode.is_empty() {
            return Ok(());
        }

        self.prepare_columns_for_decode(win, &to_decode)?;

        let Columns::Open {
            readers,
            pending_windows,
            ..
        } = &mut self.state
        else {
            return Err(ParquetError::General(
                "The row group decoder has no open columns".to_string(),
            ));
        };

        for &c in &to_decode {
            if win.sel.is_empty() {
                break;
            }
            let want = win.sel.len();
            let reader = readers[c].as_mut().expect("column opened above");
            match reader {
                ColumnDecoder::Flat(r) => {
                    let compact_views = !win.shared_view_columns.contains(&c);
                    let (array, consumed) = r.read_selected_ir(&win.sel, compact_views)?;
                    if consumed == 0 {
                        return Err(chunk_ended(&self.columns[c], self.row_group));
                    }
                    if consumed < want {
                        split_window(win, consumed, pending_windows);
                    }
                    debug_assert_eq!(array.len(), win.sel.selected_count());
                    win.live_columns[c] = LiveColumn::Selected(array);
                }
                ColumnDecoder::Nested(r) => {
                    let array = r.read_ir(want)?;
                    if array.is_empty() {
                        return Err(chunk_ended(&self.columns[c], self.row_group));
                    }
                    if array.len() < want {
                        split_window(win, array.len(), pending_windows);
                    }
                    win.live_columns[c] = LiveColumn::Materialized(array);
                }
            }
        }

        Ok(())
    }

    /// Accounts `pending_skips += cur_len` for every column NOT decoded in
    /// `win`, updates `orig_rg_cursor`, `selected_ordinal`, and `rows_decoded`.
    pub(super) fn skip_undecoded_and_advance(
        &mut self,
        win: &PendingWindow,
        cur_len: usize,
        survivors: usize,
    ) {
        if let Columns::Open { pending_skips, .. } = &mut self.state {
            for (c, slot) in win.live_columns.iter().enumerate() {
                if slot.is_undecoded() {
                    pending_skips[c] += cur_len;
                }
            }
        }
        let any_decoded = win.peeked || win.live_columns.iter().any(|s| !s.is_undecoded());
        if any_decoded {
            self.metrics.rows_decoded += cur_len as u64;
        }
        self.orig_rg_cursor += cur_len;
        self.selected_ordinal += survivors;
    }
}
