//! Top-level (non-repeated) leaf column reader ([`FlatLeaf`]).
//!
//! Orchestrates the page lifecycle, definition-level decoding, and pushdown
//! dispatch for any flat column, generic over the [`ValueDecoder`] that writes
//! values directly into the output batch's buffers.
//!
//! Each active data page moves lazily through [`PageStage`] (`Parsed` →
//! `Decompressing` | `DictKeysOpened` | `Materialized`), allowing the driver
//! to skip unopened pages, evaluate predicates before full decoding, and route
//! work to specialized submodules:
//! - `dict_eval`: dictionary-level predicate caching and key-stream filtering.
//! - `plain_eval` / `plain_fixed_eval`: raw-buffer predicate evaluation on
//!   `PLAIN` byte-array and fixed-width pages.
//! - `null_eval` / `null_leaf`: definition-level-only `IS [NOT] NULL` scans
//!   and all-null leaf fast paths.
//! - `select`: bitmask-driven selective row materialization.

mod demand;
mod dict_eval;
mod null_eval;
mod null_leaf;
mod page_decoder;
mod plain_eval;
mod plain_fixed_eval;
mod select;
#[cfg(test)]
mod tests;

pub(crate) use dict_eval::{DictEvalMode, DictFilterKey, DictFilterOutcome, RawDictBytesMode};
pub(super) use dict_eval::{DictEvalState, DictLookup, DictSelectCtx, eval_select_dict_rows};
pub(super) use null_leaf::NullFlatLeaf;
pub(crate) use plain_eval::PlainEvalMode;
pub(crate) use plain_fixed_eval::PlainFixedKind;

use par1_format::errors::{ParquetError, Result};
use par1_ir::bit::UnalignedBitChunk;
use par1_ir::bitmap::BitBufferBuilder;
use par1_ir::schema::DataType;
use par1_ir::{Bitmap, IrColumn};
use par1_kernel::levels::LevelDecoder;

use super::bytes::{MAX_BATCH_PINNED_WASTE_BYTES, ViewRetentionBudget};
use super::page::{DataHeader, PageBuffer, PageMetrics, Pages, PinnedPage, SparsePage, v2_levels};
use super::value::{
    Batch, Dictionary, DynValueDecoder, MAX_RESERVE, PageCtx, Slots, ViewPackMode, next_data_page,
    rest,
};
use crate::filter::compile::{BytesPred, TypedPredicate};
use crate::selection::WindowSelection;
use page_decoder::{
    DataDecoders, DataPage, PageDecoder, PageStage, decode_page_levels,
    extract_owned_stream_levels, validate_sparse_location,
};

/// The operations of a top-level flat leaf column reader, whatever its
/// [`ValueDecoder`].
pub(super) trait FlatLeafDecode: Send {
    fn read(&mut self, n: usize) -> Result<IrColumn>;
    /// Selectively reads `sel`, returning the selected rows and consumed prefix.
    /// With `compact_views`, view buffers the selected rows barely use are
    /// compacted; without it they are shared as a dense read shares them.
    fn read_selected(
        &mut self,
        sel: &WindowSelection,
        data_type: &DataType,
        compact_views: bool,
    ) -> Result<(IrColumn, usize)>;
    fn skip(&mut self, n: usize) -> Result<usize>;
    /// Skips up to `n` rows while keeping any partially skipped unopened page
    /// deferred in [`PageStage::Parsed`].
    fn skip_deferred(&mut self, n: usize) -> Result<usize> {
        self.skip(n)
    }
    /// Evaluates `IsNull` (`keep_nulls = true`) or `IsNotNull`
    /// (`keep_nulls = false`) on the next `n` rows without decoding values,
    /// advancing the cursor by the returned mask's length.
    fn eval_nulls(&mut self, n: usize, keep_nulls: bool) -> Result<Bitmap>;
    /// Evaluates a predicate over the chunk's dictionary page on the next
    /// dictionary-encoded rows (up to `n`).
    #[expect(
        clippy::too_many_arguments,
        reason = "internal trait method carrying optional raw byte-predicate fast path"
    )]
    fn eval_dict_filter(
        &mut self,
        sel: &WindowSelection,
        mode: DictEvalMode,
        key: &DictFilterKey,
        null_matches: bool,
        dict_budget_bytes: usize,
        raw_bytes: Option<(&BytesPred, RawDictBytesMode)>,
        eval: &mut dyn FnMut(&IrColumn) -> Result<Bitmap>,
    ) -> Result<DictFilterOutcome>;
    /// Evaluates `pred` on the active rows of `sel` while their pages are
    /// `PLAIN` byte arrays, checking strings for UTF-8 with `utf8`, and
    /// consumes the evaluated prefix; returns `None`, having read no row, if
    /// the next page is not `PLAIN`. With [`PlainEvalMode::Select`], also
    /// returns the view column of the rows that pass.
    fn eval_plain_bytes(
        &mut self,
        sel: &WindowSelection,
        pred: &BytesPred,
        null_allowed: bool,
        utf8: bool,
        mode: PlainEvalMode,
    ) -> Result<Option<(Bitmap, Option<IrColumn>)>>;
    /// Evaluates a primitive `pred` on the active rows of `sel` while their
    /// pages are `PLAIN` fixed-width values of `kind`, consuming the evaluated
    /// prefix; returns `None`, having read no row, if the next page is not
    /// `PLAIN` or the predicate/kind pair is unsupported. With
    /// [`PlainEvalMode::Select`], also returns the compacted column of passing
    /// rows.
    fn eval_plain_fixed(
        &mut self,
        sel: &WindowSelection,
        kind: PlainFixedKind,
        pred: &TypedPredicate,
        null_allowed: bool,
        mode: PlainEvalMode,
    ) -> Result<Option<(Bitmap, Option<IrColumn>)>>;
    fn rows_left(&self) -> u64;
    /// Returns and resets page-level counters accumulated since the last call.
    fn take_page_metrics(&mut self) -> PageMetrics;
    /// Appends additional sparse data pages to an open [`Pages::try_new_sparse`] reader.
    fn push_sparse_pages(&mut self, pages: Vec<SparsePage>);
    /// Records pages omitted before reaching this reader.
    fn record_pages_skipped(&mut self, count: u64);
    /// The address of the body of the data page being read, if any.
    #[cfg(test)]
    fn page_address(&self) -> Option<usize>;
}

/// Estimates `(live_bytes, waste_bytes)` pinned by retaining a `ZeroCopy` slice
/// of `selected_in_page` rows from a `page_bytes`-byte page with `total_rows`
/// rows. When `shared_zero_copy` is already set, the page is already pinned by
/// an earlier slice so `waste_bytes == 0`.
#[inline]
pub(super) fn estimate_pinned_bytes(
    page_bytes: usize,
    selected_in_page: usize,
    total_rows: usize,
    shared_zero_copy: bool,
) -> (usize, usize) {
    let live = ((page_bytes as u128).saturating_mul(selected_in_page as u128)
        / (total_rows.max(1) as u128)) as usize;
    let live = live.min(page_bytes);
    let waste = if shared_zero_copy {
        0
    } else {
        page_bytes.saturating_sub(live)
    };
    (live, waste)
}

/// Chooses how byte-view decoders own long (`> 12B`) string bytes for a data
/// page slice of `consumed_in_page` rows (`selected_in_page` selected) out of
/// `total_rows`, given `page_bytes` and the column's current batch retention
/// `budget`.
///
/// - Unfiltered / shared-view reads (`!compact_views`) use `Default` (zero-copy
///   into `page.buffer`, skipping `compact_sparse_buffers` at batch finish).
/// - Selective reads (`compact_views`) apply a 2-tier model:
///   - Tier 1 (`>= 50%` local density covering a substantial share of the page
///     or continuing `shared_zero_copy`): `ZeroCopy`.
///   - Tier 2 (`>= 16.7%` local density, i.e. `selected * 6 >= consumed`,
///     covering a substantial share of the page): `ZeroCopy` while cumulative
///     pinned-waste bytes in this batch remain within both
///     [`MAX_BATCH_PINNED_WASTE_BYTES`] (`4 MiB`) and `5x` cumulative live bytes.
///   - Otherwise `DirectPack` copies surviving `> 12B` strings straight into a
///     compact pooled arena in one pass without registering `page.buffer`.
#[inline]
pub(super) fn decide_view_pack_mode(
    compact_views: bool,
    selected_in_page: usize,
    consumed_in_page: usize,
    total_rows: usize,
    shared_zero_copy: bool,
    page_bytes: usize,
    budget: ViewRetentionBudget,
) -> ViewPackMode {
    if !compact_views {
        return ViewPackMode::Default;
    }
    if selected_in_page == 0 || consumed_in_page == 0 {
        return ViewPackMode::DirectPack;
    }
    if selected_in_page.saturating_mul(2) >= consumed_in_page
        && (shared_zero_copy
            || consumed_in_page.saturating_mul(2) >= total_rows
            || (consumed_in_page.saturating_mul(4) >= total_rows && selected_in_page >= 1024)
            || selected_in_page >= 4096)
    {
        return ViewPackMode::ZeroCopy;
    }
    if selected_in_page.saturating_mul(6) >= consumed_in_page
        && (shared_zero_copy
            || consumed_in_page.saturating_mul(2) >= total_rows
            || (consumed_in_page.saturating_mul(4) >= total_rows && selected_in_page >= 512)
            || selected_in_page >= 2048)
    {
        let (add_live, add_waste) =
            estimate_pinned_bytes(page_bytes, selected_in_page, total_rows, shared_zero_copy);
        let total_live = budget.pinned_live_bytes.saturating_add(add_live);
        let total_waste = budget.pinned_waste_bytes.saturating_add(add_waste);
        if total_waste <= MAX_BATCH_PINNED_WASTE_BYTES
            && total_waste <= total_live.saturating_mul(5)
        {
            return ViewPackMode::ZeroCopy;
        }
    }
    ViewPackMode::DirectPack
}

/// Reads `want` rows directly from a materialized [`PageDecoder`], returning
/// how many rows were read (fewer only if offsets would overflow or a batch
/// byte cap was reached).
fn read_page_on(
    page: &mut PageDecoder,
    decoder: &mut dyn DynValueDecoder,
    scratch: &mut BitBufferBuilder,
    batch: &mut Batch,
    nullable: bool,
    want: usize,
    pack_mode: ViewPackMode,
) -> Result<usize> {
    let total_rows = page.total_rows;
    let rows_consumed = &mut page.rows_consumed;
    let PageStage::Materialized(data) = &mut page.stage else {
        return Ok(0);
    };
    let (decoders, buffer) = data.pinned.split_mut();
    let mut ctx = PageCtx {
        buffer,
        values_start: data.values_start,
        id: data.id,
        rows_left: total_rows - *rows_consumed,
        pack_mode,
    };

    if !nullable {
        let t = decoder.dense(decoders.values.as_mut(), &ctx, want)?;
        *rows_consumed += t;
        batch.valid(t);
        return Ok(t);
    }

    // Rows in RLE runs of valid levels need no validity: they decode
    // as a page without nulls
    let saved = decoders.levels.clone();
    let m = decoders.levels.skip_max_runs(want)?;
    let mut done = 0;
    if m > 0 {
        let t = decoder.dense(decoders.values.as_mut(), &ctx, m)?;
        *rows_consumed += t;
        batch.valid(t);
        done = t;
        if t < m {
            decoders.levels = saved;
            decoders.levels.skip(t)?;
            return Ok(done);
        }
    }

    let rest = want - m;
    if rest == 0 {
        return Ok(done);
    }

    ctx.rows_left = total_rows - *rows_consumed;
    let saved = decoders.levels.clone();
    scratch.truncate(0);
    let nulls = decoders.levels.decode_validity(rest, scratch)?;
    let valid = rest - nulls;
    let rows = if nulls == 0 {
        decoder.dense(decoders.values.as_mut(), &ctx, rest)?
    } else if valid == 0 {
        decoder.nulls(rest)?;
        rest
    } else {
        let slots = Slots {
            bits: scratch.as_slice(),
            len: rest,
            valid,
        };
        decoder.spaced(decoders.values.as_mut(), &ctx, &slots)?
    };

    if rows < rest {
        decoders.levels = saved;
        decoders.levels.skip(rows)?;
    }
    if nulls == 0 {
        batch.valid(rows);
    } else if valid == 0 {
        batch.null(rows);
    } else {
        let bits = scratch.as_slice();
        let valid = match rows == rest {
            true => valid,
            false => UnalignedBitChunk::new(bits, 0, rows).count_ones(),
        };
        batch.bits(bits, rows, valid);
    }
    *rows_consumed += rows;
    debug_assert!(*rows_consumed <= total_rows);
    Ok(done + rows)
}

/// The reader of a flat (`max_rep == 0`) leaf column chunk whose values `values` decodes.
pub(super) struct FlatLeaf {
    pages: Pages,
    values: Box<dyn DynValueDecoder>,
    /// Maximum definition level of the leaf (`0` when required; `>= 1` when
    /// the leaf or any enclosing `Struct` ancestor is optional).
    max_def: u8,
    /// Decoded when a dictionary-encoded page is first loaded (pages that
    /// are only skipped whole do not need it).
    dictionary: Dictionary,
    /// Per-page decoder holding the currently open data page and its monotonic
    /// late-materialization stage.
    page: Option<PageDecoder>,
    next_id: u64,
    /// The validity of the levels being decoded, reused.
    scratch: BitBufferBuilder,
    /// Scratch buffer for unpacked dictionary indices during key evaluation.
    scratch_keys: Vec<u32>,
    /// Scratch buffer for dense dictionary evaluation results on nullable pages.
    scratch_dense: BitBufferBuilder,
    batch: Batch,
    /// The rows of the chunk not read or skipped yet, per the footer.
    rows_left: u64,
    /// Current row-group-local row cursor (`0..num_rows`), used to jump over
    /// omitted pages when reading from an indexed or sparse [`Pages`] source.
    cursor_row: u64,
    /// Next data page peeked during a sparse gap skip whose `first_row_index`
    /// lies past the skip target.
    stashed: Option<DataHeader>,
}

impl FlatLeaf {
    pub(super) fn from_boxed(
        pages: Pages,
        rows: u64,
        max_def: u8,
        values: Box<dyn DynValueDecoder>,
    ) -> Self {
        Self {
            pages,
            values,
            max_def,
            dictionary: Dictionary::new(),
            page: None,
            next_id: 0,
            scratch: BitBufferBuilder::new(0),
            scratch_keys: Vec::new(),
            scratch_dense: BitBufferBuilder::new(0),
            batch: Batch::default(),
            rows_left: rows,
            cursor_row: 0,
            stashed: None,
        }
    }

    #[cfg(test)]
    pub(super) fn new(pages: Pages, rows: u64, max_def: u8, values: impl DynValueDecoder) -> Self {
        Self::from_boxed(pages, rows, max_def, Box::new(values))
    }

    /// The header of the next data page (returning any stashed header first).
    fn next_data_page(&mut self) -> Result<Option<DataHeader>> {
        if let Some(header) = self.stashed.take() {
            return Ok(Some(header));
        }
        next_data_page(&mut self.pages, &mut self.dictionary)
    }

    /// Retires the open [`PageDecoder`] if all of its rows have been consumed,
    /// returning `Ok(true)` when an exhausted page was retired.
    #[inline]
    pub(super) fn retire_page_if_empty(&mut self) -> Result<bool> {
        if self.page.as_ref().is_some_and(PageDecoder::is_exhausted) {
            self.retire_page_now()?;
            return Ok(true);
        }
        Ok(false)
    }

    /// Immediately retires the open [`PageDecoder`], recording `pages_skipped`
    /// for skipped `Parsed` pages and finishing any `Decompressing` stream that
    /// requires full-stream verification.
    pub(super) fn retire_page_now(&mut self) -> Result<()> {
        if let Some(page) = self.page.take() {
            page.finish(&mut self.pages)?;
        }
        Ok(())
    }

    /// Flushes any non-null value skips deferred by `eval_nulls` on the open
    /// materialized [`DataPage`].
    fn flush_deferred_value_skips(&mut self) -> Result<()> {
        if let Some(data) = self
            .page
            .as_mut()
            .and_then(PageDecoder::as_materialized_mut)
            && data.deferred_value_skips > 0
        {
            let skip = std::mem::take(&mut data.deferred_value_skips);
            self.values.skip(data.values_mut(), skip)?;
        }
        Ok(())
    }

    /// Promotes any non-materialized [`PageStage`] into
    /// [`PageStage::Materialized`] positioned at the exact row cursor, reusing
    /// an already-decompressed `DictKeysOpened` buffer without re-decompressing
    /// it.
    fn materialize_page(&mut self) -> Result<()> {
        if self.page.as_ref().is_none_or(PageDecoder::is_materialized) {
            return Ok(());
        }
        if self.retire_page_if_empty()? {
            return Ok(());
        }
        let page = self.page.take().expect("checked Some above");
        let rows_consumed = page.rows_consumed;
        match page.stage {
            PageStage::Materialized(_) => unreachable!(),
            PageStage::Parsed { header, .. } | PageStage::LevelsOpened { header, .. } => {
                self.load(&header)?;
                if rows_consumed > 0 {
                    let loaded = self.page.as_mut().expect("load sets Materialized");
                    let data = loaded
                        .as_materialized_mut()
                        .expect("load sets Materialized");
                    let dense = if self.max_def > 0 {
                        data.levels_mut().count_max(rows_consumed)?
                    } else {
                        rows_consumed
                    };
                    if dense > 0 {
                        self.values.skip(data.values_mut(), dense)?;
                    }
                    loaded.advance(rows_consumed);
                }
            }
            PageStage::DictKeysOpened {
                header,
                pinned,
                values_consumed,
                values_start,
            } => {
                // SAFETY: `values_of` builds decoders borrowing only from
                // `data` inside `DataDecoders`, never leaking the `'static`
                // slice; `try_map` guarantees `dk` drops before the buffer even
                // if `values_of` or `skip` returns an error.
                let pinned = unsafe {
                    pinned.try_map(|dk, data| {
                        let section = rest(data, values_start);
                        let mut values = self.values.open_values(
                            header.encoding,
                            section,
                            &mut self.dictionary,
                            &mut self.pages,
                        )?;
                        if let Some(val_indices) =
                            self.values.dictionary_indices_mut(values.as_mut())
                        {
                            *val_indices = dk.indices;
                        } else if values_consumed > 0 {
                            self.values.skip(values.as_mut(), values_consumed)?;
                        }
                        Ok::<_, ParquetError>(DataDecoders {
                            levels: dk.levels,
                            values,
                        })
                    })?
                };
                let id = self.next_id;
                self.next_id += 1;
                self.page = Some(PageDecoder::materialized(
                    header.rows,
                    rows_consumed,
                    DataPage {
                        pinned,
                        values_start,
                        id,
                        deferred_value_skips: 0,
                        shared_zero_copy: false,
                    },
                ));
            }
            PageStage::Decompressing {
                header,
                mut stream,
                values_start,
                val_pos,
                deferred_value_skips,
                ..
            } => {
                self.pages.finish_decompressing(&mut stream)?;
                let buffer = stream.into_page_buffer()?;
                self.load_buffer(&header, buffer, header.rows, rows_consumed)?;
                let data = self
                    .page
                    .as_mut()
                    .and_then(PageDecoder::as_materialized_mut)
                    .expect("load_buffer sets Materialized");
                if rows_consumed > 0 && self.max_def > 0 {
                    data.levels_mut().skip(rows_consumed)?;
                }
                if let Some((_, pos)) = self.values.plain_mut(data.values_mut()) {
                    *pos = val_pos - values_start;
                }
                data.deferred_value_skips = deferred_value_skips;
            }
        }
        Ok(())
    }

    /// Opens a compressed `PLAIN` data page in [`PageStage::Decompressing`] so
    /// streaming `DirectPack` reads and predicate evaluation can fill L2-hot
    /// tiles across batches without eager tail decompression.
    pub(super) fn open_plain_stream(&mut self, header: DataHeader) -> Result<bool> {
        debug_assert!(self.page.is_none());
        self.open_plain_stream_at(header, 0)
    }

    /// Opens a compressed `PLAIN` data page in [`PageStage::Decompressing`] at
    /// `rows_consumed` (used both for fresh pages and when promoting a
    /// [`PageStage::Parsed`] / [`PageStage::LevelsOpened`] page after skipped
    /// leading windows), recording skipped leading values in
    /// `deferred_value_skips` without decompressing any value bytes.
    pub(super) fn open_plain_stream_at(
        &mut self,
        header: DataHeader,
        rows_consumed: usize,
    ) -> Result<bool> {
        let Some(mut stream) = self.pages.begin_decompress(&header.body)? else {
            return Ok(false);
        };
        let (mut levels, values_start) =
            extract_owned_stream_levels(&self.pages, &mut stream, &header, self.max_def)?;
        let deferred_value_skips = if rows_consumed > 0 {
            if self.max_def > 0 {
                levels.decoder_mut().count_max(rows_consumed)?
            } else {
                rows_consumed
            }
        } else {
            0
        };
        self.page = Some(PageDecoder::decompressing(
            header,
            stream,
            levels,
            values_start,
            rows_consumed,
            deferred_value_skips,
        ));
        Ok(true)
    }

    /// Loads a Data Page v2's uncompressed definition levels into
    /// [`PageStage::LevelsOpened`] without decompressing its value payload.
    fn load_v2_levels_only(
        &mut self,
        header: DataHeader,
        rep_levels_len: usize,
        def_levels_len: usize,
        rows_consumed: usize,
    ) -> Result<()> {
        debug_assert!(self.page.is_none());
        let buffer = self.pages.v2_raw_body(&header.body)?;
        let max_def = self.max_def;
        // SAFETY: `LevelDecoder` only stores slices borrowed from `data` inside
        // the returned `PinnedPage`, never leaking the `'static` reference.
        let levels = unsafe {
            PinnedPage::try_new(buffer, |data| {
                let (_, def, _) = v2_levels(data, rep_levels_len, def_levels_len)?;
                let mut levels = LevelDecoder::rle(def, max_def)?;
                if rows_consumed > 0 && max_def > 0 {
                    levels.skip(rows_consumed)?;
                }
                Ok::<_, ParquetError>(levels)
            })?
        };
        self.page = Some(PageDecoder::levels_opened(header, levels, rows_consumed));
        Ok(())
    }

    /// Makes the data page `header` the current materialized page.
    fn load(&mut self, header: &DataHeader) -> Result<()> {
        self.page = None;
        let buffer = self.pages.body(&header.body)?;
        self.load_buffer(header, buffer, header.rows, 0)
    }

    /// Installs an already-decompressed (or prefix-decompressed) `buffer` as
    /// the current [`PageStage::Materialized`] page exposing `total_rows` rows
    /// with `rows_consumed` already consumed.
    fn load_buffer(
        &mut self,
        header: &DataHeader,
        buffer: PageBuffer,
        total_rows: usize,
        rows_consumed: usize,
    ) -> Result<()> {
        let id = self.next_id;
        self.next_id += 1;
        self.load_buffer_with_id(header, buffer, total_rows, rows_consumed, id)
    }

    /// Installs `buffer` as the current [`PageStage::Materialized`] page using
    /// an already-allocated page `id`.
    pub(super) fn load_buffer_with_id(
        &mut self,
        header: &DataHeader,
        buffer: PageBuffer,
        total_rows: usize,
        rows_consumed: usize,
        id: u64,
    ) -> Result<()> {
        self.page = None;
        let max_def = self.max_def;
        let mut values_start = 0usize;
        // SAFETY: `decode_page_levels` and `values_of` only store borrows of
        // `data` inside `DataDecoders`, never leaking the `'static` slice.
        let pinned = unsafe {
            PinnedPage::try_new(buffer, |data| {
                let (levels, start) = decode_page_levels(header, data, max_def)?;
                values_start = start;
                let section = rest(data, start);
                let values = self.values.open_values(
                    header.encoding,
                    section,
                    &mut self.dictionary,
                    &mut self.pages,
                )?;
                Ok::<_, ParquetError>(DataDecoders { levels, values })
            })?
        };

        self.page = Some(PageDecoder::materialized(
            total_rows,
            rows_consumed,
            DataPage {
                pinned,
                values_start,
                id,
                deferred_value_skips: 0,
                shared_zero_copy: false,
            },
        ));
        Ok(())
    }

    /// Reads `want` rows, at most those left in the current materialized page,
    /// and returns how many it read: fewer only if offsets would overflow or
    /// the batch reached its cap on value bytes.
    pub(super) fn read_page(&mut self, want: usize, pack_mode: ViewPackMode) -> Result<usize> {
        let Self {
            page,
            values: decoder,
            scratch,
            batch,
            max_def,
            ..
        } = self;
        let Some(page) = page.as_mut() else {
            return Ok(0);
        };
        read_page_on(
            page,
            decoder.as_mut(),
            scratch,
            batch,
            *max_def > 0,
            want,
            pack_mode,
        )
    }

    fn read_rows(&mut self, n: usize) -> Result<IrColumn> {
        self.read_rows_with(n, false)
    }

    fn read_rows_with(&mut self, n: usize, compact_views: bool) -> Result<IrColumn> {
        let n = n
            .min(usize::try_from(self.rows_left).unwrap_or(usize::MAX))
            .min(self.values.max_rows());
        // The rows left are a claim of the footer: beyond a batch of a
        // usual size, the buffers grow with the rows the pages hold
        let reserve = n.min(MAX_RESERVE);
        self.values.reserve(reserve)?;
        self.batch.capacity = reserve;
        let mut done = 0;
        while done < n {
            if self.retire_page_if_empty()? {
                continue;
            }
            if let Some(page) = self.page.as_ref()
                && !page.is_materialized()
            {
                self.materialize_page()?;
                continue;
            }
            self.flush_deferred_value_skips()?;
            if self.page.is_none() {
                match self.next_data_page()? {
                    Some(header) => {
                        validate_sparse_location(&header, self.cursor_row)?;
                        self.load(&header)?;
                    }
                    None => break,
                }
                continue;
            }

            let budget = self
                .values
                .as_views()
                .map_or_else(ViewRetentionBudget::default, |v| v.retention_budget());
            let page = self.page.as_mut().expect("materialized above");
            let want = (n - done).min(page.rows_left());
            let total_rows = page.total_rows;
            let (pack_mode, page_bytes, was_shared) = {
                let data = page.as_materialized_mut().expect("materialized above");
                let page_bytes = data.buffer().len();
                let was_shared = data.shared_zero_copy;
                let mode = decide_view_pack_mode(
                    compact_views,
                    want,
                    want,
                    total_rows,
                    was_shared,
                    page_bytes,
                    budget,
                );
                if !compact_views || mode == ViewPackMode::ZeroCopy {
                    data.shared_zero_copy = true;
                }
                (mode, page_bytes, was_shared)
            };
            let got = self.read_page(want, pack_mode)?;
            if compact_views
                && pack_mode == ViewPackMode::ZeroCopy
                && let Some(views) = self.values.as_views()
            {
                let (live, waste) = estimate_pinned_bytes(page_bytes, got, total_rows, was_shared);
                views.record_pinned_bytes(live, waste);
            }
            done += got;
            self.cursor_row += got as u64;
            if got < want {
                break;
            }
        }

        if done == 0 && n > 0 {
            return Err(ParquetError::General(format!(
                "column chunk read no row of the {} it has left",
                self.rows_left
            )));
        }
        self.rows_left -= done as u64;
        let (len, nulls) = self.batch.take_ir();
        debug_assert_eq!(len, done);
        if compact_views {
            self.values.finish_selected_ir(len, nulls)
        } else {
            self.values.finish_ir(len, nulls)
        }
    }

    fn skip_rows(&mut self, n: usize) -> Result<usize> {
        self.skip_rows_inner(n, false)
    }

    /// Skips `n` rows while keeping partially skipped unopened pages in
    /// [`PageStage::Parsed`] so selective scans across multi-batch pages never
    /// eagerly decompress pages that later windows finish skipping.
    pub(super) fn skip_rows_deferred(&mut self, n: usize) -> Result<usize> {
        self.skip_rows_inner(n, true)
    }

    fn skip_rows_inner(&mut self, n: usize, defer_unopened: bool) -> Result<usize> {
        let n = n.min(usize::try_from(self.rows_left).unwrap_or(usize::MAX));
        let mut done = 0;
        while done < n {
            if self.retire_page_if_empty()? {
                continue;
            }
            if let Some(page) = self.page.as_mut()
                && !page.is_materialized()
            {
                let rows_left = page.rows_left();
                let k = (n - done).min(rows_left);
                match &mut page.stage {
                    PageStage::Parsed { .. } => {}
                    PageStage::LevelsOpened { levels, .. } => {
                        if k < rows_left && self.max_def > 0 {
                            levels.get_mut().skip(k)?;
                        }
                    }
                    PageStage::DictKeysOpened {
                        pinned,
                        values_consumed,
                        ..
                    } => {
                        if k < rows_left {
                            let dk = pinned.get_mut();
                            let dense = if self.max_def > 0 {
                                dk.levels.count_max(k)?
                            } else {
                                k
                            };
                            if dense > 0 {
                                dk.indices.skip(dense)?;
                            }
                            *values_consumed += dense;
                        }
                    }
                    PageStage::Decompressing {
                        levels,
                        deferred_value_skips,
                        ..
                    } => {
                        if k < rows_left {
                            let dense = if self.max_def > 0 {
                                levels.decoder_mut().count_max(k)?
                            } else {
                                k
                            };
                            *deferred_value_skips += dense;
                        }
                    }
                    PageStage::Materialized(_) => unreachable!(),
                }
                page.advance(k);
                self.retire_page_if_empty()?;
                done += k;
                self.cursor_row += k as u64;
                continue;
            }

            if self.page.is_none() {
                let Some(header) = self.next_data_page()? else {
                    if self.pages.is_sparse() {
                        let rem = n - done;
                        done += rem;
                        self.cursor_row += rem as u64;
                    }
                    break;
                };
                if let Some(loc) = header.location
                    && loc.first_row_index > self.cursor_row
                {
                    let gap = usize::try_from(loc.first_row_index - self.cursor_row)
                        .unwrap_or(usize::MAX);
                    let rem = n - done;
                    if gap >= rem {
                        self.stashed = Some(header);
                        done += rem;
                        self.cursor_row += rem as u64;
                        break;
                    }
                    done += gap;
                    self.cursor_row = loc.first_row_index;
                }
                // A page entirely skipped is not decompressed; selective
                // callers also defer partially skipped unopened pages into
                // `PageStage::Parsed` so later skipped windows can retire the
                // page without decompressing it.
                if header.rows <= n - done {
                    done += header.rows;
                    self.cursor_row += header.rows as u64;
                    self.pages.record_page_skipped();
                } else if defer_unopened {
                    let k = n - done;
                    self.page = Some(PageDecoder::parsed(header, k, true));
                    done += k;
                    self.cursor_row += k as u64;
                } else {
                    self.load(&header)?;
                }
                continue;
            }

            let k = (n - done).min(self.page.as_ref().expect("checked").rows_left());
            self.flush_deferred_value_skips()?;
            let Some(page) = self.page.as_mut() else {
                break;
            };
            let Some(data) = page.as_materialized_mut() else {
                break;
            };
            let dense = match self.max_def > 0 {
                true => data.levels_mut().count_max(k)?,
                false => k,
            };
            if dense > 0 {
                self.values.skip(data.values_mut(), dense)?;
            }
            page.advance(k);
            done += k;
            self.cursor_row += k as u64;
            self.retire_page_if_empty()?;
        }

        self.rows_left -= done as u64;
        Ok(done)
    }
}

impl FlatLeafDecode for FlatLeaf {
    fn read(&mut self, n: usize) -> Result<IrColumn> {
        self.read_rows(n)
    }

    fn read_selected(
        &mut self,
        sel: &WindowSelection,
        data_type: &DataType,
        compact_views: bool,
    ) -> Result<(IrColumn, usize)> {
        self.read_selected_rows(sel, data_type, compact_views)
    }

    fn skip(&mut self, n: usize) -> Result<usize> {
        self.skip_rows(n)
    }

    fn skip_deferred(&mut self, n: usize) -> Result<usize> {
        self.skip_rows_deferred(n)
    }

    fn eval_plain_bytes(
        &mut self,
        sel: &WindowSelection,
        pred: &BytesPred,
        null_allowed: bool,
        utf8: bool,
        mode: PlainEvalMode,
    ) -> Result<Option<(Bitmap, Option<IrColumn>)>> {
        self.eval_plain_bytes_rows(sel, pred, null_allowed, utf8, mode)
    }

    fn eval_plain_fixed(
        &mut self,
        sel: &WindowSelection,
        kind: PlainFixedKind,
        pred: &TypedPredicate,
        null_allowed: bool,
        mode: PlainEvalMode,
    ) -> Result<Option<(Bitmap, Option<IrColumn>)>> {
        self.eval_plain_fixed_rows(sel, kind, pred, null_allowed, mode)
    }

    fn eval_nulls(&mut self, n: usize, keep_nulls: bool) -> Result<Bitmap> {
        self.eval_nulls_rows(n, keep_nulls)
    }

    fn eval_dict_filter(
        &mut self,
        sel: &WindowSelection,
        mode: DictEvalMode,
        key: &DictFilterKey,
        null_matches: bool,
        dict_budget_bytes: usize,
        raw_bytes: Option<(&BytesPred, RawDictBytesMode)>,
        eval: &mut dyn FnMut(&IrColumn) -> Result<Bitmap>,
    ) -> Result<DictFilterOutcome> {
        self.eval_dict_filter_rows(
            sel,
            mode,
            key,
            null_matches,
            dict_budget_bytes,
            raw_bytes,
            eval,
        )
    }

    fn rows_left(&self) -> u64 {
        self.rows_left
    }

    fn take_page_metrics(&mut self) -> PageMetrics {
        self.pages.take_metrics()
    }

    fn push_sparse_pages(&mut self, pages: Vec<SparsePage>) {
        self.pages.extend_pages(pages);
    }

    fn record_pages_skipped(&mut self, count: u64) {
        self.pages.record_pages_skipped(count);
    }

    #[cfg(test)]
    fn page_address(&self) -> Option<usize> {
        self.page.as_ref().and_then(PageDecoder::page_address)
    }
}
