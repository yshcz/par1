//! Unified per-page decoder ([`PageDecoder`]), monotonic late-materialization
//! stages ([`PageStage`]), and level-extraction helpers for [`FlatLeaf`].

use std::any::Any;

use bytes::Bytes;
use par1_format::errors::{ParquetError, Result};
use par1_format::page_header::EncodingCode;
use par1_format::types::Encoding;
use par1_ir::bitmap::BitBufferBuilder;
use par1_kernel::bitpack::packed_len;
use par1_kernel::levels::{LevelDecoder, level_bit_width};
use par1_kernel::rle::HybridDecoder;

use crate::page::{
    DataHeader, DataKind, DecompressingPage, PageBuffer, PageLocationMeta, Pages, PinnedPage,
    PinnedSlice, v2_levels,
};
use crate::selection::MaskSlice;
use crate::value::bytes::plain_source::{ByteCursor, StreamSource, skip_plain_bytes_streamed};
use crate::value::bytes::{ViewRetentionBudget, page_supply};
use crate::value::extent::{ExtentMask, PageExtent, checked_view_offset, decide_buf_mode};
use crate::value::{BufMode, DynValueDecoder, ErasedValues, known};

/// Row-group-local cursor paired with remaining unread chunk rows so both
/// advance together.
#[derive(Debug, Clone, Copy)]
pub(super) struct ChunkRows {
    pub(super) cursor: u64,
    pub(super) left: u64,
}

impl ChunkRows {
    #[inline]
    pub(super) fn new(total: u64) -> Self {
        Self {
            cursor: 0,
            left: total,
        }
    }

    #[inline]
    pub(super) fn advance(&mut self, rows: usize) {
        let delta = rows as u64;
        self.cursor += delta;
        self.left -= delta;
    }

    #[inline]
    pub(super) fn clamp(&self, requested: usize) -> usize {
        requested.min(usize::try_from(self.left).unwrap_or(usize::MAX))
    }
}

/// Leaf maximum definition level paired with the reusable validity bit buffer.
pub(super) struct LevelScratch {
    max_def: u8,
    bits: BitBufferBuilder,
}

impl LevelScratch {
    #[inline]
    pub(super) fn new(max_def: u8) -> Self {
        Self {
            max_def,
            bits: BitBufferBuilder::new(0),
        }
    }

    #[inline]
    pub(super) fn max_def(&self) -> u8 {
        self.max_def
    }

    #[inline]
    pub(super) fn is_nullable(&self) -> bool {
        self.max_def > 0
    }

    #[inline]
    pub(super) fn bits_mut(&mut self) -> &mut BitBufferBuilder {
        &mut self.bits
    }

    /// Counts non-null values among the next `rows` levels (`rows` verbatim
    /// when required).
    #[inline]
    pub(super) fn count_valid(&self, levels: &mut LevelDecoder<'_>, rows: usize) -> Result<usize> {
        if rows == 0 || !self.is_nullable() {
            return Ok(rows);
        }
        levels.count_max(rows)
    }

    /// Decodes validity bits for the next `rows` levels into the scratch
    /// buffer, returning `None` for required leaves or all-valid spans.
    #[inline]
    pub(super) fn decode(
        &mut self,
        levels: &mut LevelDecoder<'_>,
        rows: usize,
    ) -> Result<Option<&[u8]>> {
        if !self.is_nullable() {
            return Ok(None);
        }
        self.bits.truncate(0);
        let nulls = levels.decode_validity(rows, &mut self.bits)?;
        Ok((nulls > 0).then(|| self.bits.as_slice()))
    }
}

/// Remaining uncompressed byte budget and unread row count of an open page.
#[derive(Clone, Copy)]
pub(super) struct PageByteWindow {
    pub(super) remaining: usize,
    pub(super) rows_left: usize,
}

impl PageByteWindow {
    #[inline]
    pub(super) fn supply(self, rows: usize) -> usize {
        page_supply(self.remaining, rows, self.rows_left)
    }
}

/// Non-empty page extent narrowed to the two masks produced by flat `PLAIN`
/// page filtering (`Hole` already skipped; `Runs` not requested).
#[derive(Clone, Copy)]
pub(super) struct ActiveDemand<'a> {
    pub(super) len: usize,
    pub(super) is_page_tail: bool,
    pub(super) mask: ActiveMask<'a>,
}

/// Selection shape inside an [`ActiveDemand`].
#[derive(Clone, Copy)]
pub(super) enum ActiveMask<'a> {
    Full,
    Masked {
        active: MaskSlice<'a>,
        dead_tail: usize,
    },
}

impl<'a> ActiveDemand<'a> {
    #[inline]
    pub(super) fn from_extent(demand: PageExtent<'a>) -> Option<Self> {
        let mask = match demand.mask {
            ExtentMask::Hole => return None,
            ExtentMask::Full => ActiveMask::Full,
            ExtentMask::Masked { active, dead_tail } => {
                debug_assert_eq!(demand.active_rows(), active.len());
                ActiveMask::Masked { active, dead_tail }
            }
            ExtentMask::Runs { .. } => {
                unreachable!("PageExtent::classify called with want_runs = false")
            }
        };
        Some(Self {
            len: demand.len,
            is_page_tail: demand.is_page_tail,
            mask,
        })
    }

    #[inline]
    pub(super) fn is_full(self) -> bool {
        matches!(self.mask, ActiveMask::Full)
    }

    #[inline]
    pub(super) fn active_rows(self) -> usize {
        match self.mask {
            ActiveMask::Full => self.len,
            ActiveMask::Masked { active, .. } => active.len(),
        }
    }

    #[inline]
    pub(super) fn selected_rows(self) -> usize {
        match self.mask {
            ActiveMask::Full => self.len,
            ActiveMask::Masked { active, .. } => active.selected(),
        }
    }

    #[inline]
    pub(super) fn buf_mode(
        self,
        total_rows: usize,
        shared_zero_copy: bool,
        page_bytes: usize,
        budget: ViewRetentionBudget,
    ) -> BufMode {
        decide_buf_mode(
            true,
            self.selected_rows(),
            self.len,
            total_rows,
            shared_zero_copy,
            page_bytes,
            budget,
        )
    }
}

/// Decoders pinned inside a [`DataPage`], borrowing from its owning
/// [`PageBuffer`] via [`PinnedPage`].
pub(super) struct DataDecoders {
    /// The definition levels (none, at maximum level 0).
    pub(super) levels: LevelDecoder<'static>,
    pub(super) values: ErasedValues,
}

/// A fully materialized data page inside [`PageStage::Materialized`].
///
/// The decoders and backing page buffer are paired inside [`PinnedPage`] so
/// the decoders always drop before the buffer and no bare `'static` slice
/// escapes. Page-level row progress (`total_rows`, `rows_consumed`) lives on
/// the enclosing [`PageDecoder`].
pub(super) struct DataPage {
    pub(super) pinned: PinnedPage<DataDecoders>,
    pub(super) values_start: usize,
    pub(super) id: u64,
    /// Non-null values whose definition levels were consumed by `filter_nulls`
    /// without advancing `values`; flushed before any value read or discarded
    /// for free when the page ends.
    pub(super) deferred_value_skips: usize,
}

impl DataPage {
    #[inline]
    pub(super) fn levels_mut(&mut self) -> &mut LevelDecoder<'static> {
        &mut self.pinned.get_mut().levels
    }

    #[inline]
    pub(super) fn values_mut(&mut self) -> &mut dyn Any {
        self.pinned.get_mut().values.as_mut()
    }

    #[inline]
    pub(super) fn buffer(&self) -> &PageBuffer {
        self.pinned.owner()
    }

    /// Skips any non-null values deferred on this materialized page.
    #[inline]
    pub(super) fn flush_skips(&mut self, values: &mut dyn DynValueDecoder) -> Result<()> {
        if self.deferred_value_skips > 0 {
            let skip = std::mem::take(&mut self.deferred_value_skips);
            values.skip(self.values_mut(), skip)?;
        }
        Ok(())
    }

    /// Whether `values_start..values_start + data_len` stays within
    /// [`MAX_VIEW_OFFSET`](crate::value::extent::MAX_VIEW_OFFSET).
    #[inline]
    pub(super) fn values_fit_view_offset(&self, data_len: usize) -> bool {
        checked_view_offset(self.values_start, data_len).is_some()
    }

    /// Borrows definition levels and dictionary index decoder when this page is dictionary-encoded.
    #[inline]
    pub(super) fn split_dict_indices_mut(
        &mut self,
        decoder: &dyn DynValueDecoder,
    ) -> Option<(&mut LevelDecoder<'static>, &mut HybridDecoder<'static>)> {
        let decoders = self.pinned.get_mut();
        let indices = decoder.dictionary_indices_mut(decoders.values.as_mut())?;
        Some((&mut decoders.levels, indices))
    }
}

/// Definition-level and dictionary-index decoders pinned to a page buffer
/// inside [`PageStage::DictKeysOpened`].
pub(super) struct DictKeysDecoders {
    pub(super) levels: LevelDecoder<'static>,
    pub(super) indices: HybridDecoder<'static>,
}

/// Definition-level decoder paired with its owning immutable [`Bytes`] storage
/// inside [`PageStage::Decompressing`] so drop order is structurally
/// guaranteed and no bare `'static` decoder escapes.
pub(super) struct OwnedLevels(PinnedSlice<LevelDecoder<'static>, Bytes>);

impl OwnedLevels {
    fn empty(num_values: usize) -> Result<Self> {
        // SAFETY: `LevelDecoder` only stores slices borrowed from `raw` and
        // never leaks the `'static` reference outside `Self`.
        let pinned = unsafe {
            PinnedSlice::try_new(Bytes::new(), |raw| {
                let (levels, _) = LevelDecoder::v1(Encoding::RLE, raw, 0, num_values)?;
                Ok::<_, ParquetError>(levels)
            })?
        };
        Ok(Self(pinned))
    }

    fn from_v1(
        bytes: Bytes,
        encoding: Encoding,
        max_def: u8,
        num_values: usize,
    ) -> Result<(Self, usize)> {
        let mut values_start = 0usize;
        // SAFETY: `LevelDecoder` only stores slices borrowed from `raw` and
        // never leaks the `'static` reference outside `Self`.
        let pinned = unsafe {
            PinnedSlice::try_new(bytes, |raw| {
                let (levels, rest) = LevelDecoder::v1(encoding, raw, max_def, num_values)?;
                values_start = raw.len() - rest.len();
                Ok::<_, ParquetError>(levels)
            })?
        };
        Ok((Self(pinned), values_start))
    }

    fn from_v2(
        bytes: Bytes,
        rep_levels_len: usize,
        def_levels_len: usize,
        max_def: u8,
        total_size: usize,
    ) -> Result<(Self, usize)> {
        let mut values_start = 0usize;
        // SAFETY: `LevelDecoder` only stores slices borrowed from `raw` and
        // never leaks the `'static` reference outside `Self`.
        let pinned = unsafe {
            PinnedSlice::try_new(bytes, |raw| {
                let (_, def, end) = v2_levels(raw, rep_levels_len, def_levels_len)?;
                if end > total_size {
                    return Err(ParquetError::eof_fmt(format_args!(
                        "levels of {rep_levels_len} and {def_levels_len} bytes overrun a page of {total_size} bytes"
                    )));
                }
                values_start = end;
                LevelDecoder::rle(def, max_def)
            })?
        };
        Ok((Self(pinned), values_start))
    }

    #[inline]
    pub(super) fn decoder_mut(&mut self) -> &mut LevelDecoder<'static> {
        self.0.get_mut()
    }
}

/// Page header parsed; body has neither been checksummed nor decompressed.
pub(super) struct ParsedPage {
    pub(super) header: DataHeader,
    /// Whether completing this page without decompressing should increment `pages_skipped`.
    pub(super) count_as_skipped: bool,
}

/// Data Page v2 whose uncompressed definition levels were opened without
/// decompressing its value payload.
pub(super) struct LevelsPage {
    pub(super) header: DataHeader,
    pub(super) levels: PinnedPage<LevelDecoder<'static>>,
}

/// Dictionary-encoded page with levels and index stream opened, without
/// decoding the value decoder's dictionary.
pub(super) struct DictKeysPage {
    pub(super) header: DataHeader,
    pub(super) pinned: PinnedPage<DictKeysDecoders>,
    pub(super) values_consumed: usize,
    pub(super) values_start: usize,
}

impl DictKeysPage {
    #[inline]
    pub(super) fn split_mut(
        &mut self,
    ) -> (
        &mut LevelDecoder<'static>,
        &mut HybridDecoder<'static>,
        &mut usize,
    ) {
        let dk = self.pinned.get_mut();
        (&mut dk.levels, &mut dk.indices, &mut self.values_consumed)
    }

    /// Skips `count` dictionary indices and updates `values_consumed` together.
    #[inline]
    pub(super) fn skip_values(&mut self, count: usize) -> Result<()> {
        self.pinned.get_mut().indices.skip(count)?;
        self.values_consumed += count;
        Ok(())
    }
}

/// Compressed `PLAIN` byte-array page being streamed in cache-resident tiles,
/// owning its extracted definition levels independently of `stream`.
pub(super) struct StreamPage {
    pub(super) header: DataHeader,
    pub(super) stream: Box<DecompressingPage>,
    pub(super) levels: OwnedLevels,
    pub(super) values_start: usize,
    pub(super) val_pos: usize,
    pub(super) deferred_value_skips: usize,
}

/// Owned [`StreamSource`] paired with mutable references back into its [`StreamPage`].
pub(super) struct StreamCursor<'a> {
    source: StreamSource<'a>,
    pos: &'a mut usize,
    deferred: &'a mut usize,
}

impl StreamCursor<'_> {
    #[inline(always)]
    pub(super) fn as_byte_cursor(&mut self) -> ByteCursor<'_> {
        ByteCursor::new(&mut self.source, self.pos, self.deferred)
    }
}

impl StreamPage {
    #[inline]
    pub(super) fn filter_tile_step(&self) -> usize {
        (self.stream.preferred_tile_bytes() * 2).clamp(64 << 10, 128 << 10)
    }

    #[inline]
    pub(super) fn read_tile_step(&self) -> usize {
        self.stream.preferred_tile_bytes().max(32 << 10)
    }

    #[inline]
    pub(super) fn uncompressed_size(&self) -> usize {
        self.stream.uncompressed_size()
    }

    #[inline]
    pub(super) fn window(&self, rows_left: usize) -> PageByteWindow {
        PageByteWindow {
            remaining: self.stream.uncompressed_size().saturating_sub(self.val_pos),
            rows_left,
        }
    }

    /// Flushes deferred non-null skips plus any non-null values in the next
    /// `extra_rows` leading rows.
    #[inline]
    pub(super) fn flush_skips(
        &mut self,
        extra_rows: usize,
        levels: &LevelScratch,
        tile_step: usize,
    ) -> Result<()> {
        let lead_vals = levels.count_valid(self.levels.decoder_mut(), extra_rows)?;
        let skip = std::mem::take(&mut self.deferred_value_skips) + lead_vals;
        if skip > 0 {
            skip_plain_bytes_streamed(&mut self.stream, &mut self.val_pos, skip, tile_step)?;
        }
        Ok(())
    }

    /// Consumes `rows` trailing definition levels and records their non-null
    /// values as deferred skips so the tail stays undecompressed.
    #[inline]
    pub(super) fn defer_trailing_rows(&mut self, rows: usize, levels: &LevelScratch) -> Result<()> {
        self.deferred_value_skips += levels.count_valid(self.levels.decoder_mut(), rows)?;
        Ok(())
    }

    #[inline]
    pub(super) fn decode_validity<'a>(
        &mut self,
        rows: usize,
        scratch: &'a mut LevelScratch,
    ) -> Result<Option<&'a [u8]>> {
        scratch.decode(self.levels.decoder_mut(), rows)
    }

    #[inline]
    pub(super) fn cursor(&mut self, tile_step: usize) -> StreamCursor<'_> {
        StreamCursor {
            source: StreamSource::new(&mut self.stream, tile_step),
            pos: &mut self.val_pos,
            deferred: &mut self.deferred_value_skips,
        }
    }

    #[inline]
    pub(super) fn split_for_read(
        &mut self,
        tile_step: usize,
    ) -> (&mut LevelDecoder<'static>, StreamSource<'_>, &mut usize) {
        (
            self.levels.decoder_mut(),
            StreamSource::new(&mut self.stream, tile_step),
            &mut self.val_pos,
        )
    }
}

/// Monotonic late-materialization stage of an open data page inside
/// [`PageDecoder`].
///
/// Stages advance monotonically toward heavier work as a page is touched:
/// `Parsed -> LevelsOpened -> DictKeysOpened -> Materialized` or
/// `Parsed -> Decompressing -> Materialized`.
pub(super) enum PageStage {
    Parsed(ParsedPage),
    LevelsOpened(LevelsPage),
    DictKeysOpened(DictKeysPage),
    Decompressing(StreamPage),
    Materialized(DataPage),
}

/// Per-page decoder owned by [`FlatLeaf`](super::FlatLeaf) as
/// `Option<PageDecoder>`.
///
/// Holds shared page row progress (`total_rows`, `rows_consumed`) once across
/// every [`PageStage`] variant so `rows_left() == total_rows - rows_consumed`
/// holds structurally without per-stage duplication.
pub(super) struct PageDecoder {
    /// Total rows exposed by this page decoder (from `header.rows`, or the
    /// prefix row count for a prefix-truncated fixed-width `PLAIN` buffer).
    pub(super) total_rows: usize,
    /// Rows already consumed from this page (`0..=total_rows`).
    pub(super) rows_consumed: usize,
    /// Current late-materialization stage of this page.
    pub(super) stage: PageStage,
}

impl PageDecoder {
    #[inline]
    pub(super) fn parsed(header: DataHeader, rows_consumed: usize, count_as_skipped: bool) -> Self {
        let total_rows = header.rows;
        debug_assert!(rows_consumed <= total_rows);
        Self {
            total_rows,
            rows_consumed,
            stage: PageStage::Parsed(ParsedPage {
                header,
                count_as_skipped,
            }),
        }
    }

    #[inline]
    pub(super) fn levels_opened(
        header: DataHeader,
        levels: PinnedPage<LevelDecoder<'static>>,
        rows_consumed: usize,
    ) -> Self {
        let total_rows = header.rows;
        debug_assert!(rows_consumed <= total_rows);
        Self {
            total_rows,
            rows_consumed,
            stage: PageStage::LevelsOpened(LevelsPage { header, levels }),
        }
    }

    #[inline]
    pub(super) fn dict_keys_opened(
        header: DataHeader,
        pinned: PinnedPage<DictKeysDecoders>,
        rows_consumed: usize,
        values_consumed: usize,
        values_start: usize,
    ) -> Self {
        let total_rows = header.rows;
        debug_assert!(rows_consumed <= total_rows);
        Self {
            total_rows,
            rows_consumed,
            stage: PageStage::DictKeysOpened(DictKeysPage {
                header,
                pinned,
                values_consumed,
                values_start,
            }),
        }
    }

    #[inline]
    pub(super) fn decompressing(
        header: DataHeader,
        stream: DecompressingPage,
        levels: OwnedLevels,
        values_start: usize,
        rows_consumed: usize,
        deferred_value_skips: usize,
    ) -> Self {
        let total_rows = header.rows;
        debug_assert!(rows_consumed <= total_rows);
        Self {
            total_rows,
            rows_consumed,
            stage: PageStage::Decompressing(StreamPage {
                header,
                stream: Box::new(stream),
                levels,
                values_start,
                val_pos: values_start,
                deferred_value_skips,
            }),
        }
    }

    #[inline]
    pub(super) fn materialized(total_rows: usize, rows_consumed: usize, data: DataPage) -> Self {
        debug_assert!(rows_consumed <= total_rows);
        Self {
            total_rows,
            rows_consumed,
            stage: PageStage::Materialized(data),
        }
    }

    /// Remaining unread rows in this page.
    #[inline]
    pub(super) fn rows_left(&self) -> usize {
        self.total_rows - self.rows_consumed
    }

    /// Whether every row exposed by this page decoder has been consumed.
    #[inline]
    pub(super) fn is_exhausted(&self) -> bool {
        self.rows_consumed >= self.total_rows
    }

    /// Advances the page's consumed row count by `rows`.
    #[inline]
    pub(super) fn advance(&mut self, rows: usize) {
        debug_assert!(rows <= self.rows_left());
        self.rows_consumed += rows;
    }

    #[inline]
    pub(super) fn is_materialized(&self) -> bool {
        matches!(self.stage, PageStage::Materialized(_))
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn is_decompressing(&self) -> bool {
        matches!(self.stage, PageStage::Decompressing(_))
    }

    #[inline]
    pub(super) fn as_materialized_mut(&mut self) -> Option<&mut DataPage> {
        match &mut self.stage {
            PageStage::Materialized(data) => Some(data),
            _ => None,
        }
    }

    /// Mutable definition-level decoder for any stage beyond [`PageStage::Parsed`].
    #[inline]
    pub(super) fn levels_mut(&mut self) -> Option<&mut LevelDecoder<'static>> {
        match &mut self.stage {
            PageStage::Parsed(_) => None,
            PageStage::LevelsOpened(p) => Some(p.levels.get_mut()),
            PageStage::DictKeysOpened(p) => Some(&mut p.pinned.get_mut().levels),
            PageStage::Decompressing(p) => Some(p.levels.decoder_mut()),
            PageStage::Materialized(data) => Some(data.levels_mut()),
        }
    }

    /// Records or skips `valid` consumed non-null values for stages that track
    /// a value or dictionary-index cursor, skipping the work at page end or
    /// when `valid == 0`.
    #[inline]
    pub(super) fn defer_or_skip_non_nulls(
        &mut self,
        valid: usize,
        at_page_end: bool,
    ) -> Result<()> {
        if at_page_end || valid == 0 {
            return Ok(());
        }
        match &mut self.stage {
            PageStage::Parsed(_) | PageStage::LevelsOpened(_) => {}
            PageStage::DictKeysOpened(p) => p.skip_values(valid)?,
            PageStage::Decompressing(p) => p.deferred_value_skips += valid,
            PageStage::Materialized(data) => data.deferred_value_skips += valid,
        }
        Ok(())
    }

    /// Header of a non-materialized page (`None` once [`PageStage::Materialized`]).
    #[inline]
    pub(super) fn unmaterialized_header(&self) -> Option<&DataHeader> {
        match &self.stage {
            PageStage::Parsed(p) => Some(&p.header),
            PageStage::LevelsOpened(p) => Some(&p.header),
            PageStage::DictKeysOpened(p) => Some(&p.header),
            PageStage::Decompressing(p) => Some(&p.header),
            PageStage::Materialized(_) => None,
        }
    }

    /// Finalizes a retiring page, recording `pages_skipped` for skipped
    /// `Parsed` pages and finishing any `Decompressing` stream that requires
    /// full-stream verification (e.g. ZSTD content checksum).
    pub(super) fn finish(self, pages: &mut Pages) -> Result<()> {
        match self.stage {
            PageStage::Parsed(ParsedPage {
                count_as_skipped: true,
                ..
            }) => {
                pages.record_page_skipped();
            }
            PageStage::Decompressing(mut p) => {
                if p.stream.must_finish() {
                    p.stream.finish()?;
                }
            }
            PageStage::Parsed(ParsedPage {
                count_as_skipped: false,
                ..
            })
            | PageStage::LevelsOpened(_)
            | PageStage::DictKeysOpened(_)
            | PageStage::Materialized(_) => {}
        }
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn page_address(&self) -> Option<usize> {
        match &self.stage {
            PageStage::Materialized(p) => Some(p.buffer().as_ptr() as usize),
            PageStage::LevelsOpened(p) => Some(p.levels.owner().as_ptr() as usize),
            PageStage::DictKeysOpened(p) => Some(p.pinned.owner().as_ptr() as usize),
            PageStage::Decompressing(p) => Some(p.stream.avail().as_ptr() as usize),
            PageStage::Parsed(_) => None,
        }
    }
}

/// Whether a data page header declares `PLAIN` value encoding.
#[inline]
pub(super) fn is_plain(header: &DataHeader) -> bool {
    header.encoding.known() == Some(Encoding::PLAIN)
}

/// Builds the standard error for a misaligned sparse data page.
#[cold]
pub(super) fn sparse_page_mismatch(loc: PageLocationMeta, cursor_row: u64) -> ParquetError {
    ParquetError::general_fmt(format_args!(
        "sparse page {} starts at row {}, expected row {cursor_row}",
        loc.page_ordinal, loc.first_row_index
    ))
}

/// Verifies that a sparse data page's `first_row_index` matches `cursor_row`.
#[inline]
pub(super) fn validate_sparse_location(header: &DataHeader, cursor_row: u64) -> Result<()> {
    if let Some(loc) = header.location
        && loc.first_row_index != cursor_row
    {
        return Err(sparse_page_mismatch(loc, cursor_row));
    }
    Ok(())
}

/// Parses definition levels and value-section start offset from a decompressed
/// flat data page body.
pub(super) fn decode_page_levels(
    header: &DataHeader,
    data: &'static [u8],
    max_def: u8,
) -> Result<(LevelDecoder<'static>, usize)> {
    match header.kind {
        DataKind::V1 {
            num_values,
            def_level_encoding,
            ..
        } => {
            let level_encoding = match max_def {
                0 => Encoding::RLE,
                _ => known(def_level_encoding)?,
            };
            let (levels, rest) =
                LevelDecoder::v1(level_encoding, data, max_def, num_values as usize)?;
            Ok((levels, data.len() - rest.len()))
        }
        DataKind::V2 {
            rep_levels_len,
            def_levels_len,
            ..
        } => {
            let (_, def, end) = v2_levels(data, rep_levels_len, def_levels_len)?;
            Ok((LevelDecoder::rle(def, max_def)?, end))
        }
    }
}

/// Fills `stream` just far enough to cover a nullable Data Page v1's
/// definition levels, returning `(level_encoding, level_end)` with
/// `level_end <= stream.avail_len()`.
fn decode_v1_level_bounds(
    stream: &mut DecompressingPage,
    num_values: u32,
    max_def: u8,
    def_level_encoding: EncodingCode,
) -> Result<(Encoding, usize)> {
    let level_encoding = known(def_level_encoding)?;
    let total_size = stream.uncompressed_size();
    let tile_step = stream.preferred_tile_bytes().max(32 << 10);
    let level_end = match level_encoding {
        Encoding::RLE => {
            if stream.avail_len() < 4 {
                if total_size < 4 {
                    return Err(ParquetError::eof(
                        "Data Page v1 RLE levels truncated in length prefix",
                    ));
                }
                stream.fill_to(tile_step.min(total_size))?;
            }
            let avail = stream.avail();
            if avail.len() < 4 {
                return Err(ParquetError::eof(
                    "Data Page v1 RLE levels truncated in length prefix",
                ));
            }
            let rle_len = u32::from_le_bytes([avail[0], avail[1], avail[2], avail[3]]) as usize;
            let end = 4usize
                .checked_add(rle_len)
                .ok_or_else(|| ParquetError::eof("Data Page v1 RLE levels length overflow"))?;
            if end > total_size {
                return Err(ParquetError::eof_fmt(format_args!(
                    "Data Page v1 RLE levels of {rle_len} bytes overrun page of {total_size} bytes"
                )));
            }
            if end > stream.avail_len() {
                stream.fill_to(end.max(tile_step).min(total_size))?;
            }
            if end > stream.avail_len() {
                return Err(ParquetError::eof_fmt(format_args!(
                    "Data Page v1 RLE levels of {rle_len} bytes overrun page of {} bytes",
                    stream.avail_len()
                )));
            }
            end
        }
        #[expect(deprecated, reason = "BIT_PACKED is a valid v1 level encoding")]
        Encoding::BIT_PACKED => {
            let bit_width = level_bit_width(max_def);
            let end = packed_len(num_values as usize, bit_width).ok_or_else(|| {
                ParquetError::eof("Data Page v1 BIT_PACKED levels length overflow")
            })?;
            if end > total_size {
                return Err(ParquetError::eof_fmt(format_args!(
                    "Data Page v1 BIT_PACKED levels of {end} bytes overrun page of {total_size} bytes"
                )));
            }
            if end > stream.avail_len() {
                stream.fill_to(end.max(tile_step).min(total_size))?;
            }
            if end > stream.avail_len() {
                return Err(ParquetError::eof_fmt(format_args!(
                    "Data Page v1 BIT_PACKED levels of {end} bytes overrun page of {} bytes",
                    stream.avail_len()
                )));
            }
            end
        }
        _ => 0,
    };
    Ok((level_encoding, level_end))
}

/// Extracts definition levels of an opened [`DecompressingPage`] into an
/// [`OwnedLevels`] handle disjoint from `stream` so
/// [`PageStage::Decompressing`] can keep filling tiles across windows without
/// aliasing `levels`.
pub(super) fn extract_owned_stream_levels(
    stream: &mut DecompressingPage,
    header: &DataHeader,
    max_def: u8,
) -> Result<(OwnedLevels, usize)> {
    match header.kind {
        DataKind::V2 {
            rep_levels_len,
            def_levels_len,
            ..
        } => OwnedLevels::from_v2(
            header.body.raw_bytes_owned(),
            rep_levels_len,
            def_levels_len,
            max_def,
            stream.uncompressed_size(),
        ),
        DataKind::V1 {
            num_values,
            def_level_encoding,
            ..
        } => {
            if max_def == 0 {
                return Ok((OwnedLevels::empty(num_values as usize)?, 0));
            }
            let (level_encoding, level_end) =
                decode_v1_level_bounds(stream, num_values, max_def, def_level_encoding)?;
            let levels_bytes = Bytes::copy_from_slice(&stream.avail()[..level_end]);
            OwnedLevels::from_v1(levels_bytes, level_encoding, max_def, num_values as usize)
        }
    }
}
