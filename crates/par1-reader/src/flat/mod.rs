//! Top-level (non-repeated) leaf column reader ([`FlatLeafDecoder`] /
//! [`FlatLeaf`]).
//!
//! Orchestrates the page lifecycle, definition-level decoding, and page-level
//! filter offload for any flat column over a boxed [`DynValueDecoder`] that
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

use crate::filter::compile::{BytesPred, CompiledPredKind, TypedPred};
use crate::page::{DataHeader, PageBuffer, PageMetrics, Pages, PinnedPage, SparsePage, v2_levels};
use crate::selection::WindowSelection;
use crate::value::bytes::{Utf8Policy, Views};
use crate::value::dict_filter::DictCacheKey;
use crate::value::extent::PageExtent;
use crate::value::{
    Batch, BufMode, ChunkMeta, ChunkOptions, Dictionary, DynValueDecoder, MAX_RESERVE, PageCtl,
    Slots, Utf8Mode, build_decoder, next_data_page, open_pages, open_sparse_pages, rest,
};
use null_leaf::NullFlatLeaf;
use page::{
    ActiveDemand, ChunkRows, DataDecoders, DataPage, DictKeysPage, LevelScratch, LevelsPage,
    PageDecoder, PageStage, ParsedPage, StreamPage, decode_page_levels,
    extract_owned_stream_levels, is_plain, validate_sparse_location,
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
    /// Normalized compiled predicate to match.
    pub(crate) pred: &'a CompiledPredKind,
    /// Whether this column is an exclusive filter-only leaf (no output or later
    /// filter needs its values).
    pub(crate) exclusive_filter_only: bool,
    /// Optional dictionary-cache offload parameters (`None` disables dictionary
    /// offload, e.g. for dynamic filters or when dictionary pruning is off).
    pub(crate) dict: Option<DictFilterCtl<'a>>,
}

/// Concrete backing reader stored inside [`FlatLeafDecoder`].
enum LeafInner {
    Data(Box<FlatLeaf>),
    Null(Box<NullFlatLeaf>),
    #[cfg(test)]
    Panic,
}

impl LeafInner {
    fn read(&mut self, n: usize) -> Result<IrColumn> {
        match self {
            Self::Data(leaf) => leaf.read(n),
            Self::Null(leaf) => leaf.read(n),
            #[cfg(test)]
            Self::Panic => panic!("read"),
        }
    }

    fn read_selected(
        &mut self,
        sel: &WindowSelection,
        data_type: &IrType,
        compact_views: bool,
    ) -> Result<(IrColumn, usize)> {
        match self {
            Self::Data(leaf) => leaf.read_selected(sel, data_type, compact_views),
            Self::Null(leaf) => leaf.read_selected(sel, data_type, compact_views),
            #[cfg(test)]
            Self::Panic => panic!("read_selected"),
        }
    }

    #[cfg(test)]
    fn skip(&mut self, n: usize) -> Result<usize> {
        match self {
            Self::Data(leaf) => leaf.skip(n),
            Self::Null(leaf) => leaf.skip(n),
            Self::Panic => Ok(0),
        }
    }

    fn skip_deferred(&mut self, n: usize) -> Result<usize> {
        match self {
            Self::Data(leaf) => leaf.skip_deferred(n),
            Self::Null(leaf) => leaf.skip(n),
            #[cfg(test)]
            Self::Panic => Ok(0),
        }
    }

    fn filter_nulls(&mut self, n: usize, keep_nulls: bool) -> Result<Bitmap> {
        match self {
            Self::Data(leaf) => leaf.filter_nulls(n, keep_nulls),
            Self::Null(leaf) => leaf.filter_nulls(n, keep_nulls),
            #[cfg(test)]
            Self::Panic => Ok(BitBufferBuilder::new(0).finish_bitmap()),
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal dispatch carrying optional raw byte-predicate fast path"
    )]
    fn filter_dict(
        &mut self,
        sel: &WindowSelection,
        mode: DictFilterMode,
        key: &DictCacheKey,
        passes_null: bool,
        dict_budget_bytes: usize,
        raw_bytes: Option<(&BytesPred, Utf8Policy)>,
        match_dict: &mut dyn FnMut(&IrColumn) -> Result<Bitmap>,
    ) -> Result<FilterStep> {
        match self {
            Self::Data(leaf) => leaf.filter_dict(
                sel,
                mode,
                key,
                passes_null,
                dict_budget_bytes,
                raw_bytes,
                match_dict,
            ),
            Self::Null(_) => Ok(FilterStep::Fallback),
            #[cfg(test)]
            Self::Panic => Ok(FilterStep::Fallback),
        }
    }

    fn filter_bytes(
        &mut self,
        sel: &WindowSelection,
        pred: &BytesPred,
        null_allowed: bool,
        utf8: bool,
        mode: FilterMode,
    ) -> Result<FilterStep> {
        match self {
            Self::Data(leaf) => leaf.filter_bytes(sel, pred, null_allowed, utf8, mode),
            Self::Null(_) => Ok(FilterStep::Fallback),
            #[cfg(test)]
            Self::Panic => Ok(FilterStep::Fallback),
        }
    }

    fn filter_fixed(
        &mut self,
        sel: &WindowSelection,
        kind: PlainFixedKind,
        pred: &TypedPred,
        null_allowed: bool,
        mode: FilterMode,
    ) -> Result<FilterStep> {
        match self {
            Self::Data(leaf) => leaf.filter_fixed(sel, kind, pred, null_allowed, mode),
            Self::Null(_) => Ok(FilterStep::Fallback),
            #[cfg(test)]
            Self::Panic => Ok(FilterStep::Fallback),
        }
    }

    fn rows_left(&self) -> u64 {
        match self {
            Self::Data(leaf) => leaf.rows_left(),
            Self::Null(leaf) => leaf.rows_left(),
            #[cfg(test)]
            Self::Panic => 1,
        }
    }

    fn take_page_metrics(&mut self) -> PageMetrics {
        match self {
            Self::Data(leaf) => leaf.take_page_metrics(),
            Self::Null(leaf) => leaf.take_page_metrics(),
            #[cfg(test)]
            Self::Panic => PageMetrics::default(),
        }
    }

    fn push_sparse_pages(&mut self, pages: Vec<SparsePage>) {
        match self {
            Self::Data(leaf) => leaf.push_sparse_pages(pages),
            Self::Null(leaf) => leaf.push_sparse_pages(pages),
            #[cfg(test)]
            Self::Panic => {}
        }
    }

    fn record_pages_skipped(&mut self, count: u64) {
        match self {
            Self::Data(leaf) => leaf.record_pages_skipped(count),
            Self::Null(leaf) => leaf.record_pages_skipped(count),
            #[cfg(test)]
            Self::Panic => {}
        }
    }

    fn prepare_pool(&mut self, pool: &mut BufPool, base_slot: usize) {
        if let Self::Data(leaf) = self {
            leaf.prepare_pool(pool, base_slot);
        }
    }

    fn release_pool(&mut self, pool: &mut BufPool, base_slot: usize) {
        if let Self::Data(leaf) = self {
            leaf.release_pool(pool, base_slot);
        }
    }

    #[cfg(test)]
    fn page_address(&self) -> Option<usize> {
        match self {
            Self::Data(leaf) => leaf.page_address(),
            Self::Null(_) | Self::Panic => None,
        }
    }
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
    /// the leaf or any enclosing `Struct` ancestor is optional) paired with
    /// the reusable validity bit scratch buffer.
    levels: LevelScratch,
    /// Decoded when a dictionary-encoded page is first loaded (pages that
    /// are only skipped whole do not need it).
    dictionary: Dictionary,
    /// Per-page decoder holding the currently open data page and its monotonic
    /// late-materialization stage.
    page: Option<PageDecoder>,
    next_id: u64,
    /// Last materialized page id retained zero-copy for non-view leaves (such
    /// as zero-copy fixed-width `PLAIN` reads); view columns track page sharing
    /// inside [`Views`].
    pub(super) shared_page: Option<u64>,
    /// Scratch buffer for unpacked dictionary indices during key evaluation.
    scratch_keys: Vec<u32>,
    /// Scratch buffer for dense dictionary evaluation results on nullable pages.
    scratch_dense: BitBufferBuilder,
    batch: Batch,
    /// Row-group-local row cursor (`0..num_rows`) paired with unread chunk
    /// rows remaining per the footer.
    rows: ChunkRows,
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
            levels: LevelScratch::new(max_def),
            dictionary: Dictionary::new(),
            page: None,
            next_id: 0,
            shared_page: None,
            scratch_keys: Vec::new(),
            scratch_dense: BitBufferBuilder::new(0),
            batch: Batch::default(),
            rows: ChunkRows::new(rows),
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

    /// Advances the open page cursor and chunk row counters by `k`, retiring
    /// the page if it is now exhausted.
    #[inline]
    pub(super) fn advance_open_page(&mut self, k: usize) -> Result<()> {
        self.page.as_mut().expect("open page present").advance(k);
        self.rows.advance(k);
        self.retire_page_if_empty()?;
        Ok(())
    }

    /// Drives page-level `PLAIN` predicate filtering across consecutive `PLAIN`
    /// pages of `sel`, returning `Ok(None)` when zero rows were consumed and
    /// `Ok(Some((mask, empty_sel)))` otherwise (where `empty_sel` marks the
    /// fast path taken when `sel.is_empty()`).
    fn filter_plain_rows(
        &mut self,
        sel: &WindowSelection,
        mut filter_page: impl FnMut(&mut Self, ActiveDemand<'_>, &mut BitBufferBuilder) -> Result<bool>,
    ) -> Result<Option<(Bitmap, bool)>> {
        debug_assert_eq!(self.batch.len(), 0, "no read in progress");
        let n = self.rows.clamp(sel.len());
        if n == 0 {
            return Ok(None);
        }
        if sel.is_empty() {
            let skipped = self.skip_rows_deferred(n)?;
            if skipped == 0 {
                return Ok(None);
            }
            let mut out = BitBufferBuilder::new(skipped);
            out.append_n(skipped, false);
            return Ok(Some((out.finish_bitmap(), true)));
        }

        let sel_view = sel.as_view().subslice(0, n);
        let mut out = BitBufferBuilder::new(n);
        let mut done = 0usize;

        while done < n {
            if self.retire_page_if_empty()? {
                continue;
            }
            if self.page.is_none() {
                let Some(header) = self.next_data_page()? else {
                    break;
                };
                if header.rows == 0 {
                    continue;
                }
                // A page of another encoding, or a sparse page after an unread
                // gap, is left to the read paths that handle it.
                let gap = header
                    .location
                    .is_some_and(|loc| loc.first_row_index != self.rows.cursor);
                if gap || !is_plain(&header) {
                    self.stashed = Some(header);
                    break;
                }
                self.page = Some(PageDecoder::parsed(header, 0, true));
            }
            let page = self.page.as_ref().expect("installed above");
            if page.unmaterialized_header().is_some_and(|h| !is_plain(h)) {
                break;
            }
            let page_rows = page.rows_left();
            let span = page_rows.min(n - done);
            let demand = PageExtent::classify(sel_view, done, span, span == page_rows, false, true);
            let is_page_tail = demand.is_page_tail;
            let Some(active) = ActiveDemand::from_extent(demand) else {
                if is_page_tail && page.is_materialized() {
                    self.retire_page_now()?;
                    out.append_n(span, false);
                    done += span;
                    self.rows.advance(span);
                    continue;
                }
                let s = self.skip_rows_deferred(span)?;
                out.append_n(s, false);
                done += s;
                if s < span {
                    break;
                }
                continue;
            };
            if !filter_page(self, active, &mut out)? {
                break;
            }
            self.advance_open_page(span)?;
            done += span;
        }

        if done == 0 {
            return Ok(None);
        }
        let mask = out.finish_bitmap();
        debug_assert_eq!(mask.len(), done);
        Ok(Some((mask, false)))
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

    /// Flushes any non-null value skips deferred by `filter_nulls_rows` on the open
    /// materialized [`DataPage`].
    fn flush_deferred_value_skips(&mut self) -> Result<()> {
        if let Some(data) = self
            .page
            .as_mut()
            .and_then(PageDecoder::as_materialized_mut)
        {
            data.flush_skips(self.values.as_mut())?;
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
            PageStage::Parsed(ParsedPage { header, .. })
            | PageStage::LevelsOpened(LevelsPage { header, .. }) => {
                self.load(&header)?;
                if rows_consumed > 0 {
                    let loaded = self.page.as_mut().expect("load sets Materialized");
                    let data = loaded
                        .as_materialized_mut()
                        .expect("load sets Materialized");
                    let dense = self.levels.count_valid(data.levels_mut(), rows_consumed)?;
                    if dense > 0 {
                        self.values.skip(data.values_mut(), dense)?;
                    }
                    loaded.advance(rows_consumed);
                }
            }
            PageStage::DictKeysOpened(DictKeysPage {
                header,
                pinned,
                values_consumed,
                values_start,
            }) => {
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
                    },
                ));
            }
            PageStage::Decompressing(StreamPage {
                header,
                mut stream,
                values_start,
                val_pos,
                deferred_value_skips,
                ..
            }) => {
                stream.finish()?;
                let buffer = stream.into_page_buffer()?;
                self.load_buffer(&header, buffer, header.rows, rows_consumed)?;
                let data = self
                    .page
                    .as_mut()
                    .and_then(PageDecoder::as_materialized_mut)
                    .expect("load_buffer sets Materialized");
                if rows_consumed > 0 && self.levels.is_nullable() {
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
            extract_owned_stream_levels(&mut stream, &header, self.levels.max_def())?;
        let deferred_value_skips = self
            .levels
            .count_valid(levels.decoder_mut(), rows_consumed)?;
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
        let max_def = self.levels.max_def();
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
        let max_def = self.levels.max_def();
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
            levels,
            batch,
            ..
        } = self;
        let Some(page) = page.as_mut() else {
            return Ok(0);
        };
        let nullable = levels.is_nullable();
        read_page_on(
            page,
            decoder.as_mut(),
            levels.bits_mut(),
            batch,
            nullable,
            want,
            pack_mode,
        )
    }

    fn read_rows(&mut self, n: usize) -> Result<IrColumn> {
        self.read_rows_with(n, false)
    }

    fn read_rows_with(&mut self, n: usize, compact_views: bool) -> Result<IrColumn> {
        let n = self.rows.clamp(n).min(self.values.max_rows());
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
                        validate_sparse_location(&header, self.rows.cursor)?;
                        self.load(&header)?;
                    }
                    None => break,
                }
                continue;
            }

            let (want, total_rows, page_id, page_bytes) = {
                let page = self.page.as_mut().expect("materialized above");
                let want = (n - done).min(page.rows_left());
                let total_rows = page.total_rows;
                let data = page.as_materialized_mut().expect("materialized above");
                (want, total_rows, data.id, data.buffer().len())
            };
            let pack_mode = match self.values.as_views() {
                Some(views) => {
                    let mode = views.page_buf_mode(
                        Some(page_id),
                        compact_views,
                        want,
                        want,
                        total_rows,
                        page_bytes,
                    );
                    if !compact_views {
                        views.mark_page_shared(page_id);
                    }
                    mode
                }
                None => Views::choose_unbudgeted_buf_mode(
                    &mut self.shared_page,
                    page_id,
                    compact_views,
                    want,
                    total_rows,
                    page_bytes,
                ),
            };
            let got = self.read_page(want, pack_mode)?;
            if compact_views
                && pack_mode == BufMode::Pin
                && let Some(views) = self.values.as_views()
            {
                views.record_page_pin(page_id, page_bytes, got, total_rows);
            }
            done += got;
            self.rows.advance(got);
            if got < want {
                break;
            }
        }

        if done == 0 && n > 0 {
            return Err(ParquetError::general_fmt(format_args!(
                "column chunk read no row of the {} it has left",
                self.rows.left
            )));
        }
        let (len, nulls) = self.batch.take_ir();
        debug_assert_eq!(len, done);
        let col = if compact_views {
            self.values.finish_selected_ir(nulls)?
        } else {
            self.values.finish_ir(nulls)?
        };
        debug_assert_eq!(col.len(), len);
        Ok(col)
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
        let n = self.rows.clamp(n);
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
                if k < rows_left {
                    if let PageStage::LevelsOpened(p) = &mut page.stage {
                        if self.levels.is_nullable() {
                            p.levels.get_mut().skip(k)?;
                        }
                    } else if let Some(levels) = page.levels_mut() {
                        let dense = self.levels.count_valid(levels, k)?;
                        page.defer_or_skip_non_nulls(dense, false)?;
                    }
                }
                page.advance(k);
                self.retire_page_if_empty()?;
                done += k;
                self.rows.advance(k);
                continue;
            }

            if self.page.is_none() {
                let Some(header) = self.next_data_page()? else {
                    if self.pages.is_sparse() {
                        let rem = n - done;
                        done += rem;
                        self.rows.advance(rem);
                    }
                    break;
                };
                if let Some(loc) = header.location
                    && loc.first_row_index > self.rows.cursor
                {
                    let gap = usize::try_from(loc.first_row_index - self.rows.cursor)
                        .unwrap_or(usize::MAX);
                    let rem = n - done;
                    if gap >= rem {
                        self.stashed = Some(header);
                        done += rem;
                        self.rows.advance(rem);
                        break;
                    }
                    done += gap;
                    self.rows.advance(gap);
                }
                // A page entirely skipped is not decompressed; selective
                // callers also defer partially skipped unopened pages into
                // `PageStage::Parsed` so later skipped windows can retire the
                // page without decompressing it.
                if header.rows <= n - done {
                    done += header.rows;
                    self.rows.advance(header.rows);
                    self.pages.record_page_skipped();
                } else if defer_unopened {
                    let k = n - done;
                    self.page = Some(PageDecoder::parsed(header, k, true));
                    done += k;
                    self.rows.advance(k);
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
            let dense = self.levels.count_valid(data.levels_mut(), k)?;
            if dense > 0 {
                self.values.skip(data.values_mut(), dense)?;
            }
            page.advance(k);
            done += k;
            self.rows.advance(k);
            self.retire_page_if_empty()?;
        }

        Ok(done)
    }
    pub(super) fn read(&mut self, n: usize) -> Result<IrColumn> {
        self.read_rows(n)
    }

    pub(super) fn prepare_pool(&mut self, pool: &mut BufPool, base_slot: usize) {
        self.values.prepare_pool(pool, base_slot);
        self.batch.prepare_pool(pool, base_slot + 2);
    }

    pub(super) fn release_pool(&mut self, pool: &mut BufPool, base_slot: usize) {
        self.values.release_pool(pool, base_slot);
        self.batch.release_pool(pool, base_slot + 2);
    }

    pub(super) fn read_selected(
        &mut self,
        sel: &WindowSelection,
        data_type: &IrType,
        compact_views: bool,
    ) -> Result<(IrColumn, usize)> {
        self.read_selected_rows(sel, data_type, compact_views)
    }

    #[cfg(test)]
    pub(super) fn skip(&mut self, n: usize) -> Result<usize> {
        self.skip_rows(n)
    }

    pub(super) fn skip_deferred(&mut self, n: usize) -> Result<usize> {
        self.skip_rows_deferred(n)
    }

    pub(super) fn filter_bytes(
        &mut self,
        sel: &WindowSelection,
        pred: &BytesPred,
        null_allowed: bool,
        utf8: bool,
        mode: FilterMode,
    ) -> Result<FilterStep> {
        self.filter_bytes_rows(sel, pred, null_allowed, utf8, mode)
    }

    pub(super) fn filter_fixed(
        &mut self,
        sel: &WindowSelection,
        kind: PlainFixedKind,
        pred: &TypedPred,
        null_allowed: bool,
        mode: FilterMode,
    ) -> Result<FilterStep> {
        self.filter_fixed_rows(sel, kind, pred, null_allowed, mode)
    }

    pub(super) fn filter_nulls(&mut self, n: usize, keep_nulls: bool) -> Result<Bitmap> {
        self.filter_nulls_rows(n, keep_nulls)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal method carrying optional raw byte-predicate fast path"
    )]
    pub(super) fn filter_dict(
        &mut self,
        sel: &WindowSelection,
        mode: DictFilterMode,
        key: &DictCacheKey,
        passes_null: bool,
        dict_budget_bytes: usize,
        raw_bytes: Option<(&BytesPred, Utf8Policy)>,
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

    pub(super) fn rows_left(&self) -> u64 {
        self.rows.left
    }

    pub(super) fn take_page_metrics(&mut self) -> PageMetrics {
        self.pages.take_metrics()
    }

    pub(super) fn push_sparse_pages(&mut self, pages: Vec<SparsePage>) {
        self.pages.extend_pages(pages);
    }

    pub(super) fn record_pages_skipped(&mut self, count: u64) {
        self.pages.record_pages_skipped(count);
    }

    #[cfg(test)]
    pub(super) fn page_address(&self) -> Option<usize> {
        self.page.as_ref().and_then(PageDecoder::page_address)
    }
}

fn flat_max_def(column: &ColumnDescriptor) -> Result<u8> {
    match (column.max_rep_level(), u8::try_from(column.max_def_level())) {
        (0, Ok(def)) => Ok(def),
        (rep, _) => crate::nyi(format_args!(
            "Reading column {} with maximum repetition level {rep} and definition level {}",
            column.path().parts().join("."),
            column.max_def_level()
        )),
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
    inner: LeafInner,
    data_type: IrType,
    /// For a `BYTE_ARRAY` column read as plain byte arrays (not a
    /// dictionary, nor strings whose invalid UTF-8 is replaced), whether its
    /// values are checked for UTF-8; `None` for any other column.
    plain_bytes: Option<bool>,
    /// For a `BYTE_ARRAY` column read as string/binary (or dictionary of them),
    /// the UTF-8 validation policy for raw-buffer `PLAIN` dictionary filtering.
    raw_dict_bytes: Option<Utf8Policy>,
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
        let max_def = flat_max_def(column)?;
        let pages = open_pages(data, chunk, options)?;
        Self::from_pages(pages, chunk.num_values, max_def, column, data_type, options)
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
        let max_def = flat_max_def(column)?;
        let pages = open_sparse_pages(dict_prefix, sparse_pages, chunk, options)?;
        Self::from_pages(pages, chunk.num_rows, max_def, column, data_type, options)
    }

    fn from_pages(
        pages: Pages,
        rows: u64,
        max_def: u8,
        column: &ColumnDescriptor,
        data_type: &IrType,
        options: &ChunkOptions,
    ) -> Result<Self> {
        let pool = pages.pool().cloned();
        let inner = match build_decoder(
            column,
            data_type,
            options.utf8,
            options.max_batch_bytes,
            true,
            pool,
        )? {
            Some(values) => {
                LeafInner::Data(Box::new(FlatLeaf::from_boxed(pages, rows, max_def, values)))
            }
            None => LeafInner::Null(Box::new(NullFlatLeaf::new(pages, rows))),
        };
        let mut reader = Self::from_inner(inner, data_type);
        reader.plain_bytes = plain_bytes(column, data_type, options.utf8);
        reader.raw_dict_bytes = raw_dict_bytes(column, data_type, options.utf8);
        reader.plain_fixed = PlainFixedKind::from_column(column.physical_type(), data_type);
        Ok(reader)
    }

    /// The reader of `inner`, into arrays of `data_type`.
    fn from_inner(inner: LeafInner, data_type: &IrType) -> Self {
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
    fn guard<T>(&mut self, f: impl FnOnce(&mut LeafInner, &IrType) -> Result<T>) -> Result<T> {
        if self.spent {
            return Err(ParquetError::general(
                "column chunk reader used after an error",
            ));
        }
        self.spent = true;
        let r = f(&mut self.inner, &self.data_type)?;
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

        self.guard(|inner, _data_type| {
            let (pred, null_allowed) = match ctl.pred {
                CompiledPredKind::AlwaysTrue | CompiledPredKind::AlwaysFalse => {
                    return Ok(FilterStep::Fallback);
                }
                CompiledPredKind::IsNull | CompiledPredKind::IsNotNull => {
                    if ctl.exclusive_filter_only {
                        let keep_nulls = matches!(ctl.pred, CompiledPredKind::IsNull);
                        let mask = inner.filter_nulls(ctl.sel.len(), keep_nulls)?;
                        return Ok(FilterStep::Consumed(mask));
                    }
                    return Ok(FilterStep::Fallback);
                }
                CompiledPredKind::Value { pred, null_allowed } => (pred, *null_allowed),
            };

            if let Some(dict) = &ctl.dict {
                let raw_bytes = match pred {
                    TypedPred::Bytes(bytes_pred) => raw_dict_bytes.map(|m| (bytes_pred, m)),
                    _ => None,
                };
                let step = inner.filter_dict(
                    ctl.sel,
                    dict.mode,
                    dict.key,
                    null_allowed,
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
            if let TypedPred::Bytes(bytes_pred) = pred {
                if let Some(utf8) = plain_bytes {
                    return inner.filter_bytes(ctl.sel, bytes_pred, null_allowed, utf8, mode);
                }
            } else if let Some(kind) = plain_fixed {
                return inner.filter_fixed(ctl.sel, kind, pred, null_allowed, mode);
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
) -> Option<Utf8Policy> {
    if column.physical_type() != PhysicalType::BYTE_ARRAY {
        return None;
    }
    let value_type = match target {
        IrType::Dict { value, .. } => value.as_ref(),
        other => other,
    };
    match value_type {
        IrType::Utf8 | IrType::LargeUtf8 | IrType::Utf8View => {
            Some(Utf8Policy::from_mode(true, utf8))
        }
        IrType::Binary | IrType::LargeBinary | IrType::BinaryView => Some(Utf8Policy::Binary),
        _ => None,
    }
}
