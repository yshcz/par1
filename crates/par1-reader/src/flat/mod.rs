//! Top-level (non-repeated) leaf column reader ([`FlatLeafDecoder`] /
//! [`FlatLeaf`]).
//!
//! Orchestrates the page lifecycle, definition-level decoding, and page-level
//! filter offload for any flat column, generic over the [`ValueDecoder`] that
//! writes values straight into the output batch's buffers.
//!
//! Each active data page moves monotonically through [`PageStage`] (`Parsed` →
//! `LevelsOpened` | `Decompressing` | `DictKeysOpened` | `Materialized`),
//! letting the driver skip unopened pages, offload predicates before full value
//! decoding, and route work to specialized submodules:
//! - [`filter_null`]: definition-level-only `IsNull` / `IsNotNull` scans.
//! - [`filter_dict`]: dictionary-page mask caching and key-stream filtering.
//! - [`filter_bytes`] / [`filter_fixed`]: raw-buffer predicate matching on
//!   `PLAIN` byte-array and fixed-width pages.
//! - [`null_leaf`]: zero-decompression fast path for `Null`-typed leaves.
//! - [`select`]: bitmask-driven selective row materialization.

mod filter_bytes;
mod filter_dict;
mod filter_fixed;
mod filter_null;
mod null_leaf;
mod page;
mod select;
#[cfg(test)]
pub(crate) mod tests;

pub(crate) use filter_dict::RawDictBytesMode;
pub(crate) use filter_fixed::PlainFixedKind;

#[cfg(test)]
use arrow_array::ArrayRef;
#[cfg(test)]
use par1_arrow::convert::ArrowColumnConverter;
use par1_format::errors::{ParquetError, Result};
use par1_format::schema::ColumnDescriptor;
use par1_format::types::PhysicalType;
use par1_ir::bit::UnalignedBitChunk;
use par1_ir::bitmap::BitBufferBuilder;
use par1_ir::buffer::BufPool;
use par1_ir::schema::IrType;
use par1_ir::{Bitmap, IrColumn};
use par1_kernel::levels::LevelDecoder;

use crate::filter::compile::{BytesPred, TypedPred};
use crate::page::{DataHeader, PageBuffer, PageMetrics, Pages, PinnedPage, SparsePage, v2_levels};
use crate::selection::WindowSelection;
use crate::value::bytes::ViewRetentionBudget;
use crate::value::dict_filter::DictCacheKey;
use crate::value::extent::{decide_buf_mode, estimate_pinned_bytes};
use crate::value::{
    Batch, BufMode, ChunkMeta, ChunkOptions, Dictionary, DynValueDecoder, MAX_RESERVE, PageCtl,
    Slots, Utf8Mode, build_decoder, next_data_page, open_pages, open_sparse_pages, rest,
};
use null_leaf::NullFlatLeaf;
use page::{
    DataDecoders, DataPage, PageDecoder, PageStage, decode_page_levels,
    extract_owned_stream_levels, validate_sparse_location,
};

/// How a page-level `PLAIN` filter handles passing values (the page cursor
/// always advances across the filtered prefix).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FilterMode {
    /// Emit only the pass bitmap (exclusive filter-only column).
    Consume,
    /// Emit both the pass bitmap and the compacted values of passing rows.
    Select,
}

/// How a dictionary-page filter interacts with value decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DictFilterMode {
    /// Bypass whole zero-match dictionary pages without decompressing; fall
    /// back to row-level decoding if any entry (or NULL) can match.
    PruneOnly,
    /// Match keys directly without materializing values (exclusive filter-only).
    Consume,
    /// Bypass whole zero-match pages; on matching pages match cloned cursors
    /// and return [`FilterStep::Peeked`] without advancing the column cursor.
    Peek,
    /// Bypass whole zero-match pages; on matching pages match keys and gather
    /// only passing values in one pass ([`FilterStep::Selected`]), downgrading
    /// to [`Self::Peek`] when the decoder lacks fused selection.
    Select,
}

/// Outcome of one page-level filter offload attempt on a flat leaf.
///
/// Mirrors [`MaskedStep`](crate::value::MaskedStep): each variant states both
/// the resulting pass mask and how the decoder's cursor moved.
pub(crate) enum FilterStep {
    /// Consumed `mask.len()` rows (cursor advanced) without materializing values.
    Consumed(Bitmap),
    /// Matched `mask.len()` rows without advancing the cursor or building
    /// values; caller leaves the column undecoded for later selective gather.
    Peeked(Bitmap),
    /// Consumed `mask.len()` rows (cursor advanced) and materialized only the
    /// passing rows into `values` in the same pass.
    Selected { mask: Bitmap, values: Box<IrColumn> },
    /// Offload did not apply (zero rows consumed); caller falls back to
    /// decoding and host-side [`crate::filter::run`].
    Fallback,
}

/// Dictionary-cache offload parameters shared by [`PredFilterCtl`] and
/// [`FlatLeafDecoder::filter_dict_hook`].
pub(crate) struct DictFilterCtl<'a> {
    pub(crate) mode: DictFilterMode,
    pub(crate) key: &'a DictCacheKey,
    pub(crate) budget_bytes: usize,
}

/// Control block for offloading a compiled single-column predicate onto a
/// [`FlatLeafDecoder`].
pub(crate) struct PredFilterCtl<'a> {
    /// Active window selection.
    pub(crate) sel: &'a WindowSelection,
    /// Compiled predicate to match.
    pub(crate) pred: &'a TypedPred,
    /// Whether logically NULL rows pass.
    pub(crate) null_allowed: bool,
    /// Whether this column is an exclusive filter-only leaf (no output or later
    /// filter needs its values).
    pub(crate) exclusive_filter_only: bool,
    /// Optional dictionary-cache offload parameters (`None` disables dictionary
    /// offload, e.g. for dynamic filters or when dictionary pruning is off).
    pub(crate) dict: Option<DictFilterCtl<'a>>,
}

/// The operations of a top-level flat leaf column reader, whatever its
/// [`ValueDecoder`].
pub(crate) trait FlatLeafDecode: Send {
    fn read(&mut self, n: usize) -> Result<IrColumn>;
    /// Selectively reads `sel`, returning the selected rows and consumed prefix.
    /// With `compact_views`, view buffers the selected rows barely use are
    /// compacted; without it they are shared as a dense read shares them.
    fn read_selected(
        &mut self,
        sel: &WindowSelection,
        data_type: &IrType,
        compact_views: bool,
    ) -> Result<(IrColumn, usize)>;
    fn skip(&mut self, n: usize) -> Result<usize>;
    /// Skips up to `n` rows while keeping any partially skipped unopened page
    /// deferred in [`PageStage::Parsed`].
    fn skip_deferred(&mut self, n: usize) -> Result<usize> {
        self.skip(n)
    }
    /// Matches `IsNull` (`keep_nulls = true`) or `IsNotNull`
    /// (`keep_nulls = false`) on the next `n` rows without decoding values,
    /// advancing the cursor by the returned mask's length.
    fn filter_nulls(&mut self, n: usize, keep_nulls: bool) -> Result<Bitmap>;
    /// Attempts dictionary-page mask filtering on the next dictionary-encoded
    /// rows of `sel`.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal trait method carrying optional raw byte-predicate fast path"
    )]
    fn filter_dict(
        &mut self,
        sel: &WindowSelection,
        mode: DictFilterMode,
        key: &DictCacheKey,
        passes_null: bool,
        dict_budget_bytes: usize,
        raw_bytes: Option<(&BytesPred, RawDictBytesMode)>,
        match_dict: &mut dyn FnMut(&IrColumn) -> Result<Bitmap>,
    ) -> Result<FilterStep>;
    /// Matches `pred` on the active rows of `sel` directly over `PLAIN`
    /// byte-array pages, checking strings for UTF-8 with `utf8`, and consumes
    /// the matched prefix; returns [`FilterStep::Fallback`] (consuming zero
    /// rows) when the next page is not `PLAIN`.
    fn filter_bytes(
        &mut self,
        sel: &WindowSelection,
        pred: &BytesPred,
        null_allowed: bool,
        utf8: bool,
        mode: FilterMode,
    ) -> Result<FilterStep>;
    /// Matches a primitive `pred` on the active rows of `sel` directly over
    /// `PLAIN` fixed-width pages of `kind`, consuming the matched prefix;
    /// returns [`FilterStep::Fallback`] (consuming zero rows) when the next
    /// page is not `PLAIN` or the predicate/kind pair is unsupported.
    fn filter_fixed(
        &mut self,
        sel: &WindowSelection,
        kind: PlainFixedKind,
        pred: &TypedPred,
        null_allowed: bool,
        mode: FilterMode,
    ) -> Result<FilterStep>;
    fn rows_left(&self) -> u64;
    /// Returns and resets page-level counters accumulated since the last call.
    fn take_page_metrics(&mut self) -> PageMetrics;
    /// Appends additional sparse data pages to an open [`Pages::try_new_sparse`] reader.
    fn push_sparse_pages(&mut self, pages: Vec<SparsePage>);
    /// Records pages omitted before reaching this reader.
    fn record_pages_skipped(&mut self, count: u64);
    /// Leases reusable allocations for the next batch starting at `base_slot`.
    fn prepare_pool(&mut self, _pool: &mut BufPool, _base_slot: usize) {}
    /// Ends pooled mode and returns untouched leased allocations starting at `base_slot`.
    fn release_pool(&mut self, _pool: &mut BufPool, _base_slot: usize) {}
    /// The address of the body of the data page being read, if any.
    #[cfg(test)]
    fn page_address(&self) -> Option<usize>;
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
    buf_mode: BufMode,
) -> Result<usize> {
    let total_rows = page.total_rows;
    let rows_consumed = &mut page.rows_consumed;
    let PageStage::Materialized(data) = &mut page.stage else {
        return Ok(0);
    };
    let (decoders, buffer) = data.pinned.split_mut();
    let mut ctl = PageCtl {
        buffer,
        values_start: data.values_start,
        id: data.id,
        rows_left: total_rows - *rows_consumed,
        buf_mode,
    };

    if !nullable {
        let t = decoder.dense(decoders.values.as_mut(), &ctl, want)?;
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
        let t = decoder.dense(decoders.values.as_mut(), &ctl, m)?;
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

    ctl.rows_left = total_rows - *rows_consumed;
    let saved = decoders.levels.clone();
    scratch.truncate(0);
    let nulls = decoders.levels.decode_validity(rest, scratch)?;
    let valid = rest - nulls;
    let rows = if nulls == 0 {
        decoder.dense(decoders.values.as_mut(), &ctl, rest)?
    } else if valid == 0 {
        decoder.nulls(rest)?;
        rest
    } else {
        let slots = Slots {
            bits: scratch.as_slice(),
            len: rest,
            valid,
        };
        decoder.spaced(decoders.values.as_mut(), &ctl, &slots)?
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
pub(crate) struct FlatLeaf {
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
    pub(super) fn read_page(&mut self, want: usize, pack_mode: BufMode) -> Result<usize> {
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
                let mode = decide_buf_mode(
                    compact_views,
                    want,
                    want,
                    total_rows,
                    was_shared,
                    page_bytes,
                    budget,
                );
                if !compact_views || mode == BufMode::Pin {
                    data.shared_zero_copy = true;
                }
                (mode, page_bytes, was_shared)
            };
            let got = self.read_page(want, pack_mode)?;
            if compact_views
                && pack_mode == BufMode::Pin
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
            return Err(ParquetError::general_fmt(format_args!(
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

    fn prepare_pool(&mut self, pool: &mut BufPool, base_slot: usize) {
        self.values.prepare_pool(pool, base_slot);
        self.batch.prepare_pool(pool, base_slot + 2);
    }

    fn release_pool(&mut self, pool: &mut BufPool, base_slot: usize) {
        self.values.release_pool(pool, base_slot);
        self.batch.release_pool(pool, base_slot + 2);
    }

    fn read_selected(
        &mut self,
        sel: &WindowSelection,
        data_type: &IrType,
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

    fn filter_bytes(
        &mut self,
        sel: &WindowSelection,
        pred: &BytesPred,
        null_allowed: bool,
        utf8: bool,
        mode: FilterMode,
    ) -> Result<FilterStep> {
        self.filter_bytes_rows(sel, pred, null_allowed, utf8, mode)
    }

    fn filter_fixed(
        &mut self,
        sel: &WindowSelection,
        kind: PlainFixedKind,
        pred: &TypedPred,
        null_allowed: bool,
        mode: FilterMode,
    ) -> Result<FilterStep> {
        self.filter_fixed_rows(sel, kind, pred, null_allowed, mode)
    }

    fn filter_nulls(&mut self, n: usize, keep_nulls: bool) -> Result<Bitmap> {
        self.filter_nulls_rows(n, keep_nulls)
    }

    fn filter_dict(
        &mut self,
        sel: &WindowSelection,
        mode: DictFilterMode,
        key: &DictCacheKey,
        passes_null: bool,
        dict_budget_bytes: usize,
        raw_bytes: Option<(&BytesPred, RawDictBytesMode)>,
        match_dict: &mut dyn FnMut(&IrColumn) -> Result<Bitmap>,
    ) -> Result<FilterStep> {
        self.filter_dict_rows(
            sel,
            mode,
            key,
            passes_null,
            dict_budget_bytes,
            raw_bytes,
            match_dict,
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

/// The reader of one flat column chunk, held in memory, into Arrow arrays of
/// one type.
///
/// Reads are batches of rows ([`Self::read_ir`]), mixed freely with skips
/// ([`Self::skip_deferred`]); either crosses page boundaries. Each data page is
/// decoded straight into the buffers of the batch being built, and the
/// batch becomes the array without a copy. A page that a skip passes
/// entirely is neither decompressed nor checksummed, and the dictionary page
/// is decoded only once a dictionary-encoded page is read.
///
/// # Arrays
///
/// The array is of the target type, its validity absent when the batch has
/// no null. For a `Utf8View` or `BinaryView` target, values of more than 12
/// bytes point into the page they come from, which the array keeps alive
/// (an uncompressed page is a slice of the chunk's `Bytes`, so the array
/// keeps the chunk).
///
/// For an Arrow dictionary target, the keys of a batch of dictionary-encoded
/// pages are their indices, and its values the dictionary page's, decoded
/// once and shared by the batches of the chunk; a batch of other pages
/// makes a dictionary of its distinct values (see `crate::value::dict`). A batch
/// holds the rows of one of the two kinds, so it ends where they change.
///
/// Values follow the arrow-rs reader, but for an `INT96` timestamp that
/// the target unit cannot hold in an `i64` (for nanoseconds, outside
/// 1677-2262), which is an error here where arrow-rs wraps it to a wrong
/// value, and for the replacement of invalid UTF-8, which arrow-rs does
/// not do.
///
/// # Conversions
///
/// Every conversion of a stored value to a narrower one is exact for the
/// values a conforming file holds, or checked:
/// - `INT32` as `Int8`, `Int16`, `UInt8`, `UInt16` (the targets of the
///   `INT(8)` and `INT(16)` annotations, which promise values in range)
///   keeps the low bits of a value out of range, as arrow-rs and
///   parquet-cpp do;
/// - `INT64` as `Decimal32` (a `DECIMAL` of at most 9 digits) is an error
///   for a value outside `i32`, naming the column and the value;
/// - `FIXED_LEN_BYTE_ARRAY` and `BYTE_ARRAY` decimals wider than the
///   target are an error unless the extra bytes only extend the sign, and
///   a decimal of more than 64 bytes (twice a `Decimal256`, more than any
///   writer writes) is an error of the file: a `FIXED_LEN_BYTE_ARRAY`
///   column of that length when the reader is made, a `BYTE_ARRAY` value
///   when it is read (a dictionary entry when its page is decoded);
/// - `INT96` timestamps are an error outside the range of the unit (above);
///   in a unit coarser than nanoseconds they drop the nanoseconds below
///   it, truncated toward negative infinity (see `par1_arrow`'s
///   `LossyTarget`): as arrow-rs and Spark read them when the nanoseconds
///   of the day are not negative, as in a conforming file; they truncate
///   toward zero, so for a negative one par1 reads the earlier instant;
/// - `INTERVAL` as `YearMonth` or `DayTime` keeps only some of its parts:
///   a value whose other parts are not zero is an error that names the
///   column, the value and the part, when a read returns it (a value
///   skipped, or a dictionary entry that no row read selects, is no
///   error), and so for an `INT64` decimal read as `Decimal32` (above);
/// - the values of a batch read as an Arrow dictionary whose keys cannot
///   index them all are an error, never wrapped keys.
///
/// The others widen (`INT32` as `Date64` multiplies in `i64`, which holds
/// any product) or reinterpret the bits (`UINT_32`, `UINT_64`).
///
/// # Untrusted input
///
/// Page headers, sizes, counts, levels and indices are claims, checked
/// before anything is allocated or looped on: every error is a
/// [`ParquetError`], never a panic. The data pages must hold at least the
/// values of [`ChunkMeta::num_values`], and are read up to them: values
/// past them are ignored, the end of the bytes before them is an error.
/// After an error, or a panic of a call caught by the caller, the reader is
/// spent: any further call fails.
pub(crate) struct FlatLeafDecoder {
    inner: Box<dyn FlatLeafDecode>,
    data_type: IrType,
    /// For a `BYTE_ARRAY` column read as plain byte arrays (not a
    /// dictionary, nor strings whose invalid UTF-8 is replaced), whether its
    /// values are checked for UTF-8; `None` for any other column.
    plain_bytes: Option<bool>,
    /// For a `BYTE_ARRAY` column read as string/binary (or dictionary of them),
    /// the UTF-8 validation policy for raw-buffer `PLAIN` dictionary filtering.
    raw_dict_bytes: Option<RawDictBytesMode>,
    /// For a fixed-width primitive column (native `INT32`/`INT64`/`FLOAT`/
    /// `DOUBLE` or narrowed `INT32 -> i8/u8/i16/u16`), the raw-buffer `PLAIN`
    /// filter kind; `None` for any other column.
    plain_fixed: Option<PlainFixedKind>,
    #[cfg(test)]
    converter: ArrowColumnConverter,
    /// Set during a call, cleared when it succeeds.
    spent: bool,
}

impl std::fmt::Debug for FlatLeafDecoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FlatLeafDecoder")
            .field("data_type", &self.data_type)
            .field("rows_left", &self.inner.rows_left())
            .finish_non_exhaustive()
    }
}

impl FlatLeafDecoder {
    /// The reader of the chunk whose bytes are `data`, from its first page
    /// (the dictionary page, if any) to at least the end of its last data
    /// page, of the leaf `column`, into arrays of `data_type`.
    ///
    /// `data_type` is one the Parquet type of `column` reads as (see
    /// [`crate::schema`] for the mapping of accepted targets). The reader takes
    /// ownership of a decompressor for the chunk's codec.
    ///
    /// # Errors
    ///
    /// [`ParquetError::NYI`] for a repeated column (maximum repetition level
    /// above 0), a maximum definition level above `u8::MAX`, or a codec that is
    /// disabled or not implemented; [`ParquetError::General`] for a target
    /// the column cannot be read as (a dictionary of values it cannot be
    /// read as, of dictionaries, or of keys that are not integers too), a
    /// `FIXED_LEN_BYTE_ARRAY` without a positive length, or a
    /// `FIXED_LEN_BYTE_ARRAY` decimal of more than 64 bytes.
    pub(crate) fn try_new(
        data: ::bytes::Bytes,
        column: &ColumnDescriptor,
        chunk: &ChunkMeta,
        data_type: &IrType,
        options: &ChunkOptions,
    ) -> Result<Self> {
        let max_def = match (column.max_rep_level(), u8::try_from(column.max_def_level())) {
            (0, Ok(def)) => def,
            (rep, _) => {
                return crate::nyi(format_args!(
                    "Reading column {} with maximum repetition level {rep} and definition level {}",
                    column.path().parts().join("."),
                    column.max_def_level()
                ));
            }
        };
        let pages = open_pages(data, chunk, options)?;
        let pool = pages.pool().cloned();
        let inner: Box<dyn FlatLeafDecode> = match build_decoder(
            column,
            data_type,
            options.utf8,
            options.max_batch_bytes,
            true,
            pool,
        )? {
            Some(values) => Box::new(FlatLeaf::from_boxed(
                pages,
                chunk.num_values,
                max_def,
                values,
            )),
            None => Box::new(NullFlatLeaf::new(pages, chunk.num_values)),
        };
        let mut reader = Self::from_inner(inner, data_type);
        reader.plain_bytes = plain_bytes(column, data_type, options.utf8);
        reader.raw_dict_bytes = raw_dict_bytes(column, data_type, options.utf8);
        reader.plain_fixed = PlainFixedKind::from_column(column.physical_type(), data_type);
        Ok(reader)
    }

    /// Creates a flat column reader backed by [`Pages::try_new_sparse`]. Additional
    /// pages can be pushed across windows via [`Self::push_sparse_pages`]
    /// without recreating the decoder or dropping boundary page state.
    pub(crate) fn try_new_sparse(
        dict_prefix: Option<(::bytes::Bytes, u64)>,
        sparse_pages: std::collections::VecDeque<SparsePage>,
        column: &ColumnDescriptor,
        chunk: &ChunkMeta,
        data_type: &IrType,
        options: &ChunkOptions,
    ) -> Result<Self> {
        let max_def = match (column.max_rep_level(), u8::try_from(column.max_def_level())) {
            (0, Ok(def)) => def,
            (rep, _) => {
                return crate::nyi(format_args!(
                    "Reading column {} with maximum repetition level {rep} and definition level {}",
                    column.path().parts().join("."),
                    column.max_def_level()
                ));
            }
        };
        let pages = open_sparse_pages(dict_prefix, sparse_pages, chunk, options)?;
        let pool = pages.pool().cloned();
        let inner: Box<dyn FlatLeafDecode> = match build_decoder(
            column,
            data_type,
            options.utf8,
            options.max_batch_bytes,
            true,
            pool,
        )? {
            Some(values) => Box::new(FlatLeaf::from_boxed(pages, chunk.num_rows, max_def, values)),
            None => Box::new(NullFlatLeaf::new(pages, chunk.num_rows)),
        };
        let mut reader = Self::from_inner(inner, data_type);
        reader.plain_bytes = plain_bytes(column, data_type, options.utf8);
        reader.raw_dict_bytes = raw_dict_bytes(column, data_type, options.utf8);
        reader.plain_fixed = PlainFixedKind::from_column(column.physical_type(), data_type);
        Ok(reader)
    }

    /// The reader of `inner`, into arrays of `data_type`.
    fn from_inner(inner: Box<dyn FlatLeafDecode>, data_type: &IrType) -> Self {
        Self {
            inner,
            data_type: data_type.clone(),
            plain_bytes: None,
            raw_dict_bytes: None,
            plain_fixed: None,
            #[cfg(test)]
            converter: ArrowColumnConverter::new(
                par1_arrow::convert::type_to_arrow(data_type)
                    .expect("decoder target has an Arrow representation"),
            ),
            spent: false,
        }
    }

    /// Runs `f` on the inner reader, unless the reader is spent: an error
    /// (or a panic) leaves the decoders at unspecified positions.
    fn guard<T>(
        &mut self,
        f: impl FnOnce(&mut dyn FlatLeafDecode, &IrType) -> Result<T>,
    ) -> Result<T> {
        if self.spent {
            return Err(ParquetError::general(
                "column chunk reader used after an error",
            ));
        }
        self.spent = true;
        let r = f(self.inner.as_mut(), &self.data_type)?;
        self.spent = false;
        Ok(r)
    }

    /// Reads the next rows, at most `n`, as an array of the target type.
    #[cfg(test)]
    pub(crate) fn read(&mut self, n: usize) -> Result<ArrayRef> {
        let column = self.read_ir(n)?;
        self.adapt(column)
    }

    pub(crate) fn read_ir(&mut self, n: usize) -> Result<IrColumn> {
        self.guard(|inner, _| inner.read(n))
    }

    pub(crate) fn read_ir_pooled(
        &mut self,
        n: usize,
        pool: &mut BufPool,
        base_slot: usize,
    ) -> Result<IrColumn> {
        self.guard(|inner, _| {
            inner.prepare_pool(pool, base_slot);
            let res = inner.read(n);
            inner.release_pool(pool, base_slot);
            res
        })
    }

    #[cfg(test)]
    fn adapt(&mut self, column: IrColumn) -> Result<ArrayRef> {
        self.spent = true;
        let array = self.converter.convert(column)?;
        self.spent = false;
        Ok(array)
    }

    /// Selectively reads `sel`, returning selected values and consumed rows.
    ///
    /// With `compact_views`, view buffers that the selected rows barely use
    /// are compacted so the array does not pin them; without it the array
    /// keeps the buffers a dense [`Self::read_ir`] of the same rows would.
    pub(crate) fn read_selected_ir(
        &mut self,
        sel: &WindowSelection,
        compact_views: bool,
    ) -> Result<(IrColumn, usize)> {
        self.guard(|inner, data_type| inner.read_selected(sel, data_type, compact_views))
    }

    pub(crate) fn read_selected_ir_pooled(
        &mut self,
        sel: &WindowSelection,
        compact_views: bool,
        pool: &mut BufPool,
        base_slot: usize,
    ) -> Result<(IrColumn, usize)> {
        self.guard(|inner, data_type| {
            inner.prepare_pool(pool, base_slot);
            let res = inner.read_selected(sel, data_type, compact_views);
            inner.release_pool(pool, base_slot);
            res
        })
    }

    /// Offloads a compiled single-column predicate onto the leaf's page stream,
    /// trying nullability, dictionary mask caching, `PLAIN` byte-array, and
    /// `PLAIN` fixed-width paths in order before returning [`FilterStep::Fallback`].
    pub(crate) fn filter_pred(
        &mut self,
        ctl: &PredFilterCtl<'_>,
        match_dict: &mut dyn FnMut(&IrColumn) -> Result<Bitmap>,
    ) -> Result<FilterStep> {
        let plain_bytes = self.plain_bytes;
        let raw_dict_bytes = self.raw_dict_bytes;
        let plain_fixed = self.plain_fixed;
        let is_null_only = matches!(ctl.pred, TypedPred::IsNull | TypedPred::IsNotNull);

        self.guard(|inner, _data_type| {
            if is_null_only && ctl.exclusive_filter_only {
                let keep_nulls = matches!(ctl.pred, TypedPred::IsNull);
                let mask = inner.filter_nulls(ctl.sel.len(), keep_nulls)?;
                return Ok(FilterStep::Consumed(mask));
            }

            if !is_null_only && let Some(dict) = &ctl.dict {
                let raw_bytes = match ctl.pred {
                    TypedPred::Bytes(pred) => raw_dict_bytes.map(|m| (pred, m)),
                    _ => None,
                };
                let step = inner.filter_dict(
                    ctl.sel,
                    dict.mode,
                    dict.key,
                    ctl.null_allowed,
                    dict.budget_bytes,
                    raw_bytes,
                    match_dict,
                )?;
                if !matches!(step, FilterStep::Fallback) {
                    return Ok(step);
                }
            }

            let mode = if ctl.exclusive_filter_only {
                FilterMode::Consume
            } else {
                FilterMode::Select
            };
            if let TypedPred::Bytes(bytes_pred) = ctl.pred {
                if let Some(utf8) = plain_bytes {
                    return inner.filter_bytes(ctl.sel, bytes_pred, ctl.null_allowed, utf8, mode);
                }
            } else if !is_null_only && let Some(kind) = plain_fixed {
                return inner.filter_fixed(ctl.sel, kind, ctl.pred, ctl.null_allowed, mode);
            }

            Ok(FilterStep::Fallback)
        })
    }

    /// Offloads an opaque [`ColumnFilter`](crate::filter::ColumnFilter) hook
    /// onto the chunk's dictionary page when the next pages are dictionary-encoded.
    pub(crate) fn filter_dict_hook(
        &mut self,
        sel: &WindowSelection,
        dict: &DictFilterCtl<'_>,
        passes_null: bool,
        match_dict: &mut dyn FnMut(&IrColumn) -> Result<Bitmap>,
    ) -> Result<FilterStep> {
        self.guard(|inner, _| {
            inner.filter_dict(
                sel,
                dict.mode,
                dict.key,
                passes_null,
                dict.budget_bytes,
                None,
                match_dict,
            )
        })
    }

    /// Skips the next rows, at most `n`, and returns how many it skipped:
    /// fewer than `n` only at the end of the chunk.
    #[cfg(test)]
    pub(crate) fn skip(&mut self, n: usize) -> Result<usize> {
        self.guard(|inner, _| inner.skip(n))
    }

    /// Skips up to `n` rows while keeping any partially skipped unopened page
    /// deferred so selective reads and predicate scans can promote it straight
    /// to tiled streaming decompression without eager whole-page loading.
    pub(crate) fn skip_deferred(&mut self, n: usize) -> Result<usize> {
        self.guard(|inner, _| inner.skip_deferred(n))
    }

    /// The address of the body of the data page being read, if any.
    #[cfg(test)]
    pub(crate) fn page_address(&self) -> Option<usize> {
        self.inner.page_address()
    }

    /// The rows not read or skipped yet, per the footer.
    pub(crate) fn rows_left(&self) -> u64 {
        self.inner.rows_left()
    }

    /// The type of the arrays read.
    pub(crate) fn data_type(&self) -> &IrType {
        &self.data_type
    }

    /// Returns and resets page-level counters accumulated since the last call.
    pub(crate) fn take_page_metrics(&mut self) -> PageMetrics {
        self.inner.take_page_metrics()
    }

    /// Appends additional sparse data pages to an open sparse reader.
    pub(crate) fn push_sparse_pages(&mut self, pages: Vec<SparsePage>) {
        self.inner.push_sparse_pages(pages);
    }

    /// Records pages omitted before reaching this reader.
    pub(crate) fn record_pages_skipped(&mut self, count: u64) {
        self.inner.record_pages_skipped(count);
    }
}

/// Whether `column` read as `target` with `utf8` holds plain byte arrays
/// whose `PLAIN` pages [`FlatLeafDecoder::filter_pred`] can match directly, and
/// if so whether their values are checked for UTF-8. Replaced strings are left
/// out: the decoder is the one to tell what a replaced value becomes.
fn plain_bytes(column: &ColumnDescriptor, target: &IrType, utf8: Utf8Mode) -> Option<bool> {
    if column.physical_type() != PhysicalType::BYTE_ARRAY {
        return None;
    }
    match target {
        IrType::Utf8 | IrType::LargeUtf8 | IrType::Utf8View => {
            (utf8 == Utf8Mode::Strict).then_some(true)
        }
        IrType::Binary | IrType::LargeBinary | IrType::BinaryView => Some(false),
        _ => None,
    }
}

/// Whether `column` read as `target` with `utf8` can evaluate [`BytesPred`]
/// directly over raw `PLAIN` `BYTE_ARRAY` dictionary pages without
/// materializing a dictionary `IrColumn`.
fn raw_dict_bytes(
    column: &ColumnDescriptor,
    target: &IrType,
    utf8: Utf8Mode,
) -> Option<RawDictBytesMode> {
    if column.physical_type() != PhysicalType::BYTE_ARRAY {
        return None;
    }
    let value_type = match target {
        IrType::Dict { value, .. } => value.as_ref(),
        other => other,
    };
    match value_type {
        IrType::Utf8 | IrType::LargeUtf8 | IrType::Utf8View => Some(match utf8 {
            Utf8Mode::Strict => RawDictBytesMode::Utf8Strict,
            Utf8Mode::Replace => RawDictBytesMode::Utf8Replace,
        }),
        IrType::Binary | IrType::LargeBinary | IrType::BinaryView => Some(RawDictBytesMode::Binary),
        _ => None,
    }
}
