//! Non-generic per-page decoder slot ([`PageSlot`]), monotonic
//! late-materialization stages ([`PageStage`]), level extraction, and shared
//! slot-emission helpers used by both row-aligned and repeated leaf readers.

use std::any::Any;

use bytes::Bytes;
use par1_format::errors::{ParquetError, Result};
use par1_format::page_header::EncodingCode;
use par1_format::types::Encoding;
use par1_ir::bitmap::BitBuilder;
use par1_kernel::bitpack::packed_len;
use par1_kernel::levels::count_eq;
use par1_kernel::levels::nested::{RepDecoder, SlotLevels, count_ge, slot_bits};
use par1_kernel::levels::{LevelDecoder, level_bit_width};
use par1_kernel::rle::HybridDecoder;

use super::header::PageHeaderStream;
use super::mask::project_mask;
use super::sparse_dict::{flush_pending_dict, push_dict_key_slots};
use crate::page::{
    DataHeader, DataKind, DecompressingPage, PageBuffer, Pages, PinnedPage, PinnedSlice, v2_levels,
};
use crate::selection::MaskSlice;
use crate::value::bytes::plain_source::{ByteCursor, StreamSource, skip_plain_bytes_streamed};
use crate::value::bytes::{ViewRetentionBudget, page_supply};
use crate::value::extent::{ExtentMask, PageExtent, checked_view_offset, decide_buf_mode};
use crate::value::{
    Batch, BufMode, DecodeCtl, DynValueDecoder, ErasedValues, MaskedStep, PageCtl,
    PendingSparseDict, Slots, ValueMask, known, rest,
};

/// Leaf maximum definition level paired with the reusable validity bit buffer.
pub(crate) struct LevelScratch {
    max_def: u8,
    bits: BitBuilder,
}

impl LevelScratch {
    #[inline]
    pub(crate) fn new(max_def: u8) -> Self {
        Self {
            max_def,
            bits: BitBuilder::new(0),
        }
    }

    #[inline]
    pub(crate) fn max_def(&self) -> u8 {
        self.max_def
    }

    #[inline]
    pub(crate) fn is_nullable(&self) -> bool {
        self.max_def > 0
    }

    #[inline]
    pub(crate) fn bits_mut(&mut self) -> &mut BitBuilder {
        &mut self.bits
    }

    /// Counts non-null values among the next `rows` levels (`rows` verbatim
    /// when required).
    #[inline]
    pub(crate) fn count_valid(&self, levels: &mut LevelDecoder<'_>, rows: usize) -> Result<usize> {
        if rows == 0 || !self.is_nullable() {
            return Ok(rows);
        }
        levels.count_max(rows)
    }

    /// Decodes validity bits for the next `rows` levels into the scratch
    /// buffer, returning `None` for required leaves or all-valid spans.
    #[inline]
    pub(crate) fn decode(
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
pub(crate) struct PageByteWindow {
    pub(crate) remaining: usize,
    pub(crate) rows_left: usize,
}

impl PageByteWindow {
    #[inline]
    pub(crate) fn supply(self, rows: usize) -> usize {
        page_supply(self.remaining, rows, self.rows_left)
    }
}

/// Non-empty page extent narrowed to the two masks produced by flat `PLAIN`
/// page filtering (`Hole` already skipped; `Runs` not requested).
#[derive(Clone, Copy)]
pub(crate) struct ActiveDemand<'a> {
    pub(crate) len: usize,
    pub(crate) is_page_tail: bool,
    pub(crate) mask: ActiveMask<'a>,
}

/// Selection shape inside an [`ActiveDemand`].
#[derive(Clone, Copy)]
pub(crate) enum ActiveMask<'a> {
    Full,
    Masked {
        active: MaskSlice<'a>,
        dead_tail: usize,
    },
}

impl<'a> ActiveDemand<'a> {
    #[inline]
    pub(crate) fn from_extent(demand: PageExtent<'a>) -> Option<Self> {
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
    pub(crate) fn is_full(self) -> bool {
        matches!(self.mask, ActiveMask::Full)
    }

    #[inline]
    pub(crate) fn active_rows(self) -> usize {
        match self.mask {
            ActiveMask::Full => self.len,
            ActiveMask::Masked { active, .. } => active.len(),
        }
    }

    #[inline]
    pub(crate) fn selected_rows(self) -> usize {
        match self.mask {
            ActiveMask::Full => self.len,
            ActiveMask::Masked { active, .. } => active.selected(),
        }
    }

    #[inline]
    pub(crate) fn buf_mode(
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
///
/// `rep` is boxed so non-repeated (`max_rep == 0`) leaves pay only one null
/// pointer with zero allocation.
pub(crate) struct DataDecoders {
    pub(crate) rep: Option<Box<RepDecoder<'static>>>,
    /// Definition levels (zero decoder when `max_def == 0`).
    pub(crate) levels: LevelDecoder<'static>,
    pub(crate) values: ErasedValues,
}

/// A fully materialized data page inside [`PageStage::Materialized`].
///
/// The decoders and backing page buffer are paired inside [`PinnedPage`] so
/// the decoders always drop before the buffer and no bare `'static` slice
/// escapes. Page-level row progress (`total_rows`, `rows_consumed`) lives on
/// the enclosing [`PageSlot`].
pub(crate) struct DataPage {
    pub(crate) pinned: PinnedPage<DataDecoders>,
    pub(crate) values_start: usize,
    pub(crate) id: u64,
    /// Non-null values whose definition levels were consumed by nullability
    /// filtering without advancing `values`; flushed before any value read or
    /// discarded for free when the page ends.
    pub(crate) deferred_value_skips: usize,
}

impl DataPage {
    #[inline]
    pub(crate) fn levels_mut(&mut self) -> &mut LevelDecoder<'static> {
        &mut self.pinned.get_mut().levels
    }

    #[inline]
    pub(crate) fn values_mut(&mut self) -> &mut dyn Any {
        self.pinned.get_mut().values.as_mut()
    }

    #[inline]
    pub(crate) fn buffer(&self) -> &PageBuffer {
        self.pinned.owner()
    }

    /// Skips any non-null values deferred on this materialized page.
    #[inline]
    pub(crate) fn flush_skips(&mut self, values: &mut dyn DynValueDecoder) -> Result<()> {
        if self.deferred_value_skips > 0 {
            let skip = std::mem::take(&mut self.deferred_value_skips);
            values.skip(self.values_mut(), skip)?;
        }
        Ok(())
    }

    /// Whether `values_start..values_start + data_len` stays within
    /// [`MAX_VIEW_OFFSET`](crate::value::extent::MAX_VIEW_OFFSET).
    #[inline]
    pub(crate) fn values_fit_view_offset(&self, data_len: usize) -> bool {
        checked_view_offset(self.values_start, data_len).is_some()
    }

    /// Borrows definition levels and dictionary index decoder when this page is
    /// dictionary-encoded.
    #[inline]
    pub(crate) fn split_dict_indices_mut(
        &mut self,
        decoder: &dyn DynValueDecoder,
    ) -> Option<(&mut LevelDecoder<'static>, &mut HybridDecoder<'static>)> {
        let decoders = self.pinned.get_mut();
        let indices = decoder.dictionary_indices_mut(decoders.values.as_mut())?;
        Some((&mut decoders.levels, indices))
    }
}

/// Optional repetition-level, definition-level, and dictionary-index decoders
/// pinned to a page buffer inside [`PageStage::DictKeysOpened`].
pub(crate) struct DictKeysDecoders {
    pub(crate) rep: Option<Box<RepDecoder<'static>>>,
    pub(crate) levels: LevelDecoder<'static>,
    pub(crate) indices: HybridDecoder<'static>,
}

/// Definition-level decoder paired with its owning immutable [`Bytes`] storage
/// inside [`PageStage::Decompressing`] so drop order is structurally
/// guaranteed and no bare `'static` decoder escapes.
pub(crate) struct OwnedLevels(PinnedSlice<LevelDecoder<'static>, Bytes>);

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
                let (levels, tail) = LevelDecoder::v1(encoding, raw, max_def, num_values)?;
                values_start = raw.len() - tail.len();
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
    pub(crate) fn decoder_mut(&mut self) -> &mut LevelDecoder<'static> {
        self.0.get_mut()
    }
}

/// Page header parsed; body has neither been checksummed nor decompressed.
pub(crate) struct ParsedPage {
    pub(crate) header: DataHeader,
    /// Whether completing this page without decompressing should increment
    /// `pages_skipped`.
    pub(crate) count_as_skipped: bool,
}

/// Data Page v2 whose uncompressed definition levels were opened without
/// decompressing its value payload.
pub(crate) struct LevelsPage {
    pub(crate) header: DataHeader,
    pub(crate) levels: PinnedPage<LevelDecoder<'static>>,
}

/// Dictionary-encoded page with levels and index stream opened, without
/// decoding the value decoder's dictionary.
pub(crate) struct DictKeysPage {
    pub(crate) header: DataHeader,
    pub(crate) pinned: PinnedPage<DictKeysDecoders>,
    pub(crate) values_consumed: usize,
    pub(crate) values_start: usize,
    pub(crate) dict_len: u32,
}

impl DictKeysPage {
    #[inline]
    pub(crate) fn split_mut(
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
    pub(crate) fn skip_values(&mut self, count: usize) -> Result<()> {
        self.pinned.get_mut().indices.skip(count)?;
        self.values_consumed += count;
        Ok(())
    }
}

/// Compressed `PLAIN` byte-array page being streamed in cache-resident tiles,
/// owning its extracted definition levels independently of `stream`.
pub(crate) struct StreamPage {
    pub(crate) header: DataHeader,
    pub(crate) stream: Box<DecompressingPage>,
    pub(crate) levels: OwnedLevels,
    pub(crate) values_start: usize,
    pub(crate) val_pos: usize,
    pub(crate) deferred_value_skips: usize,
}

/// Owned [`StreamSource`] paired with mutable references back into its
/// [`StreamPage`].
pub(crate) struct StreamCursor<'a> {
    source: StreamSource<'a>,
    pos: &'a mut usize,
    deferred: &'a mut usize,
}

impl StreamCursor<'_> {
    #[inline(always)]
    pub(crate) fn as_byte_cursor(&mut self) -> ByteCursor<'_> {
        ByteCursor::new(&mut self.source, self.pos, self.deferred)
    }
}

impl StreamPage {
    #[inline]
    pub(crate) fn filter_tile_step(&self) -> usize {
        (self.stream.preferred_tile_bytes() * 2).clamp(64 << 10, 128 << 10)
    }

    #[inline]
    pub(crate) fn read_tile_step(&self) -> usize {
        self.stream.preferred_tile_bytes().max(32 << 10)
    }

    #[inline]
    pub(crate) fn uncompressed_size(&self) -> usize {
        self.stream.uncompressed_size()
    }

    #[inline]
    pub(crate) fn window(&self, rows_left: usize) -> PageByteWindow {
        PageByteWindow {
            remaining: self.stream.uncompressed_size().saturating_sub(self.val_pos),
            rows_left,
        }
    }

    /// Flushes deferred non-null skips plus any non-null values in the next
    /// `extra_rows` leading rows.
    #[inline]
    pub(crate) fn flush_skips(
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
    pub(crate) fn defer_trailing_rows(&mut self, rows: usize, levels: &LevelScratch) -> Result<()> {
        self.deferred_value_skips += levels.count_valid(self.levels.decoder_mut(), rows)?;
        Ok(())
    }

    #[inline]
    pub(crate) fn decode_validity<'a>(
        &mut self,
        rows: usize,
        scratch: &'a mut LevelScratch,
    ) -> Result<Option<&'a [u8]>> {
        scratch.decode(self.levels.decoder_mut(), rows)
    }

    #[inline]
    pub(crate) fn cursor(&mut self, tile_step: usize) -> StreamCursor<'_> {
        StreamCursor {
            source: StreamSource::new(&mut self.stream, tile_step),
            pos: &mut self.val_pos,
            deferred: &mut self.deferred_value_skips,
        }
    }

    #[inline]
    pub(crate) fn split_for_read(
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
/// [`PageSlot`].
///
/// Stages advance monotonically toward heavier work as a page is touched:
/// `Parsed -> LevelsOpened -> DictKeysOpened -> Materialized` or
/// `Parsed -> Decompressing -> Materialized`.
pub(crate) enum PageStage {
    Parsed(ParsedPage),
    LevelsOpened(LevelsPage),
    DictKeysOpened(DictKeysPage),
    Decompressing(StreamPage),
    Materialized(DataPage),
}

/// Per-page decoder slot shared between `RowAlignedLeaf` (one active slot) and
/// `crate::nested::page_queue::PageQueue` (a FIFO queue of loaded slots).
///
/// Holds page row/level progress (`total_rows`, `rows_consumed`) once across
/// every [`PageStage`] variant so `rows_left() == total_rows - rows_consumed`
/// holds structurally without per-stage duplication.
pub(crate) struct PageSlot {
    /// Total rows (or levels for repeated leaves) exposed by this slot.
    pub(crate) total_rows: usize,
    /// Rows (or levels) already consumed from this slot (`0..=total_rows`).
    pub(crate) rows_consumed: usize,
    /// Current late-materialization stage of this page.
    pub(crate) stage: PageStage,
}

impl PageSlot {
    #[inline]
    pub(crate) fn parsed(header: DataHeader, rows_consumed: usize, count_as_skipped: bool) -> Self {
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
    pub(crate) fn levels_opened(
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
    pub(crate) fn dict_keys_opened(
        header: DataHeader,
        pinned: PinnedPage<DictKeysDecoders>,
        rows_consumed: usize,
        values_consumed: usize,
        values_start: usize,
        dict_len: u32,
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
                dict_len,
            }),
        }
    }

    #[inline]
    pub(crate) fn decompressing(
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
    pub(crate) fn materialized(total_rows: usize, rows_consumed: usize, data: DataPage) -> Self {
        debug_assert!(rows_consumed <= total_rows);
        Self {
            total_rows,
            rows_consumed,
            stage: PageStage::Materialized(data),
        }
    }

    /// Loads `header` directly into [`PageStage::DictKeysOpened`], returning
    /// the slot and the charged decompressed body size (zero when sliced from
    /// the chunk buffer).
    pub(crate) fn open_dict_keys(
        stream: &mut PageHeaderStream,
        header: DataHeader,
        max_rep: u8,
        max_def: u8,
        rows_consumed: usize,
        dict_len: u32,
        check_row_start: bool,
    ) -> Result<(Self, usize)> {
        let buffer = stream.pages.body(&header.body)?;
        let body_bytes = charged_body_bytes(&stream.pages, &header, &buffer);
        let mut values_start = 0usize;
        let mut values_consumed = 0usize;
        // SAFETY: `decode_rep_def_levels` and `HybridDecoder::dictionary_indices`
        // store only slices borrowed from `data` inside `DictKeysDecoders`,
        // never leaking the `'static` reference.
        let pinned = unsafe {
            PinnedPage::try_new(buffer, |data| {
                let (rep, mut levels, start) =
                    decode_rep_def_levels(&header, data, max_rep, max_def, check_row_start)?;
                values_start = start;
                let mut indices = HybridDecoder::dictionary_indices(rest(data, start))?;
                if rows_consumed > 0 {
                    let dense = if max_def > 0 {
                        levels.count_max(rows_consumed)?
                    } else {
                        rows_consumed
                    };
                    if dense > 0 {
                        indices.skip(dense)?;
                    }
                    values_consumed = dense;
                }
                Ok::<_, ParquetError>(DictKeysDecoders {
                    rep,
                    levels,
                    indices,
                })
            })?
        };
        Ok((
            Self::dict_keys_opened(
                header,
                pinned,
                rows_consumed,
                values_consumed,
                values_start,
                dict_len,
            ),
            body_bytes,
        ))
    }

    /// Loads `header` directly into [`PageStage::Materialized`], returning the
    /// slot and the charged decompressed body size (zero when sliced from the
    /// chunk buffer).
    pub(crate) fn open_materialized(
        stream: &mut PageHeaderStream,
        family: &mut dyn DynValueDecoder,
        header: &DataHeader,
        max_rep: u8,
        max_def: u8,
        id: u64,
        check_row_start: bool,
    ) -> Result<(Self, usize)> {
        let buffer = stream.pages.body(&header.body)?;
        let body_bytes = charged_body_bytes(&stream.pages, header, &buffer);
        let slot = Self::from_buffer(
            stream,
            family,
            header,
            buffer,
            (max_rep, max_def),
            (header.rows, 0, id),
            check_row_start,
        )?;
        Ok((slot, body_bytes))
    }

    /// Pins an already-decompressed `buffer` into [`PageStage::Materialized`].
    pub(crate) fn from_buffer(
        stream: &mut PageHeaderStream,
        family: &mut dyn DynValueDecoder,
        header: &DataHeader,
        buffer: PageBuffer,
        (max_rep, max_def): (u8, u8),
        (total_rows, rows_consumed, id): (usize, usize, u64),
        check_row_start: bool,
    ) -> Result<Self> {
        let mut values_start = 0usize;
        // SAFETY: `decode_rep_def_levels` and `family.open_values` store only
        // borrows of `data` inside `DataDecoders`, never leaking the `'static`
        // slice.
        let pinned = unsafe {
            PinnedPage::try_new(buffer, |data| {
                let (rep, levels, start) =
                    decode_rep_def_levels(header, data, max_rep, max_def, check_row_start)?;
                values_start = start;
                let values = family.open_values(
                    header.encoding,
                    rest(data, start),
                    &mut stream.dictionary,
                    &mut stream.pages,
                )?;
                Ok::<_, ParquetError>(DataDecoders {
                    rep,
                    levels,
                    values,
                })
            })?
        };
        Ok(Self::materialized(
            total_rows,
            rows_consumed,
            DataPage {
                pinned,
                values_start,
                id,
                deferred_value_skips: 0,
            },
        ))
    }

    /// Remaining unread rows (or levels) in this page.
    #[inline]
    pub(crate) fn rows_left(&self) -> usize {
        self.total_rows - self.rows_consumed
    }

    /// Whether every row (or level) exposed by this page slot has been consumed.
    #[inline]
    pub(crate) fn is_exhausted(&self) -> bool {
        self.rows_consumed >= self.total_rows
    }

    /// Advances the slot's consumed count by `rows`.
    #[inline]
    pub(crate) fn advance(&mut self, rows: usize) {
        debug_assert!(rows <= self.rows_left());
        self.rows_consumed += rows;
    }

    #[inline]
    pub(crate) fn is_materialized(&self) -> bool {
        matches!(self.stage, PageStage::Materialized(_))
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn is_decompressing(&self) -> bool {
        matches!(self.stage, PageStage::Decompressing(_))
    }

    #[inline]
    pub(crate) fn as_materialized_mut(&mut self) -> Option<&mut DataPage> {
        match &mut self.stage {
            PageStage::Materialized(data) => Some(data),
            _ => None,
        }
    }

    /// Mutable repetition and definition level decoders for a loaded repeated
    /// slot (`DictKeysOpened` or `Materialized`).
    #[inline]
    pub(crate) fn rep_def_mut(&mut self) -> (&mut RepDecoder<'static>, &mut LevelDecoder<'static>) {
        match &mut self.stage {
            PageStage::Materialized(data) => {
                let d = data.pinned.get_mut();
                (d.rep.as_deref_mut().expect("repeated page"), &mut d.levels)
            }
            PageStage::DictKeysOpened(dk) => {
                let d = dk.pinned.get_mut();
                (d.rep.as_deref_mut().expect("repeated page"), &mut d.levels)
            }
            _ => unreachable!("repeated page slot must be DictKeysOpened or Materialized"),
        }
    }

    /// Mutable definition-level decoder for any stage beyond
    /// [`PageStage::Parsed`].
    #[inline]
    pub(crate) fn levels_mut(&mut self) -> Option<&mut LevelDecoder<'static>> {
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
    pub(crate) fn defer_or_skip_non_nulls(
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

    /// Header of a non-materialized page (`None` once
    /// [`PageStage::Materialized`]).
    #[inline]
    pub(crate) fn unmaterialized_header(&self) -> Option<&DataHeader> {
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
    pub(crate) fn finish(self, pages: &mut Pages) -> Result<()> {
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
    pub(crate) fn page_address(&self) -> Option<usize> {
        match &self.stage {
            PageStage::Materialized(p) => Some(p.buffer().as_ptr() as usize),
            PageStage::LevelsOpened(p) => Some(p.levels.owner().as_ptr() as usize),
            PageStage::DictKeysOpened(p) => Some(p.pinned.owner().as_ptr() as usize),
            PageStage::Decompressing(p) => Some(p.stream.avail().as_ptr() as usize),
            PageStage::Parsed(_) => None,
        }
    }
}

#[inline]
fn charged_body_bytes(pages: &Pages, header: &DataHeader, buffer: &PageBuffer) -> usize {
    if pages.decompresses(&header.body) {
        buffer.capacity().max(buffer.len())
    } else {
        0
    }
}

/// Parses optional repetition levels, definition levels, and the value-section
/// byte offset from a decompressed data page body.
fn decode_rep_def_levels(
    header: &DataHeader,
    data: &'static [u8],
    max_rep: u8,
    max_def: u8,
    check_row_start: bool,
) -> Result<(
    Option<Box<RepDecoder<'static>>>,
    LevelDecoder<'static>,
    usize,
)> {
    if max_rep == 0 {
        let (def, start) = decode_page_levels(header, data, max_def)?;
        return Ok((None, def, start));
    }
    let level_enc = |max: u8, code| match max {
        0 => Ok(Encoding::RLE),
        _ => known(code),
    };
    let (rep, def, start) = match header.kind {
        DataKind::V1 {
            num_values,
            def_level_encoding,
            rep_level_encoding,
        } => {
            let n = num_values as usize;
            let (rep, after) =
                RepDecoder::v1(level_enc(max_rep, rep_level_encoding)?, data, max_rep, n)?;
            let (def, after) =
                LevelDecoder::v1(level_enc(max_def, def_level_encoding)?, after, max_def, n)?;
            (rep, def, data.len() - after.len())
        }
        DataKind::V2 {
            rep_levels_len,
            def_levels_len,
            ..
        } => {
            let (rep, def, end) = v2_levels(data, rep_levels_len, def_levels_len)?;
            (
                RepDecoder::rle(rep, max_rep)?,
                LevelDecoder::rle(def, max_def)?,
                end,
            )
        }
    };
    // Every indexed/sparse or Data Page v2 page of a repeated column must begin
    // at a row boundary (`rep[0] == 0`); reject mid-list continuation pages
    // before corrupting list offsets.
    if check_row_start && header.rows > 0 {
        let mut first = Vec::with_capacity(1);
        rep.clone().decode(1, &mut first)?;
        if let Some(&r) = first.first().filter(|&&r| r != 0) {
            return Err(not_a_row_start(r));
        }
    }
    Ok((Some(Box::new(rep)), def, start))
}

/// Parses definition levels and value-section start offset from a decompressed
/// flat (`max_rep == 0`) data page body.
pub(crate) fn decode_page_levels(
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
            let (levels, tail) =
                LevelDecoder::v1(level_encoding, data, max_def, num_values as usize)?;
            Ok((levels, data.len() - tail.len()))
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
pub(crate) fn extract_owned_stream_levels(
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

/// Reusable scratch buffers for masked page-slice value decoding shared by
/// nested row-aligned (`RawLevels`) and repeated leaf cursors.
pub(crate) struct MaskedScratch {
    value_mask_words: Vec<u64>,
    slot_val_bits: BitBuilder,
    keys: Vec<u32>,
}

impl MaskedScratch {
    pub(crate) fn new() -> Self {
        Self {
            value_mask_words: Vec::new(),
            slot_val_bits: BitBuilder::new(0),
            keys: Vec::new(),
        }
    }
}

/// Output state passed to [`take_slot_values`] and [`decode_masked_slot_slice`]
/// so materialized and deferred dictionary-key slots share one pipeline.
pub(crate) struct SlotValuesSink<'a> {
    pub(crate) family: &'a mut dyn DynValueDecoder,
    pub(crate) stream: &'a mut PageHeaderStream,
    pub(crate) batch: &'a mut Batch,
    pub(crate) scratch: &'a mut BitBuilder,
    pub(crate) pending_dict: &'a mut PendingSparseDict,
    pub(crate) prefer_cached: bool,
    pub(crate) buf_mode: BufMode,
    pub(crate) retain_cursor: bool,
}

/// Skips `count` non-null entries on a loaded (`Materialized` or
/// `DictKeysOpened`) [`PageSlot`].
#[inline]
pub(crate) fn skip_slot_values(
    family: &mut dyn DynValueDecoder,
    slot: &mut PageSlot,
    count: usize,
) -> Result<()> {
    if count == 0 {
        return Ok(());
    }
    match &mut slot.stage {
        PageStage::Materialized(data) => family.skip(data.values_mut(), count),
        PageStage::DictKeysOpened(dk) => dk.skip_values(count),
        _ => unreachable!("slot must be DictKeysOpened or Materialized"),
    }
}

/// Emits `slots` slots (of which `valid` are non-null, with mixed slot validity
/// already populated in `sink.scratch`) from a loaded [`PageSlot`].
pub(crate) fn emit_slot_values(
    slot: &mut PageSlot,
    buffered: usize,
    slots: usize,
    valid: usize,
    sink: &mut SlotValuesSink<'_>,
) -> Result<()> {
    if slots == 0 {
        return Ok(());
    }
    let total = sink
        .batch
        .len()
        .saturating_add(sink.pending_dict.len())
        .saturating_add(slots);
    if total > sink.family.max_rows() {
        return Err(nested_slots_overflow(total));
    }
    let rows_left = buffered + slot.rows_left();
    match &mut slot.stage {
        PageStage::DictKeysOpened(dk) => {
            let dict_len = dk.dict_len;
            let consumed = push_dict_key_slots(
                &mut dk.pinned.get_mut().indices,
                dict_len,
                slots,
                valid,
                sink.scratch.as_slice(),
                sink.pending_dict,
            )?;
            dk.values_consumed += consumed;
        }
        PageStage::Materialized(data) => {
            flush_pending_dict(
                sink.pending_dict,
                sink.family,
                sink.stream,
                sink.batch,
                sink.prefer_cached,
                sink.retain_cursor,
            )?;
            sink.family.reserve(slots)?;
            sink.batch.reserve(slots)?;
            let (decoders, buffer) = data.pinned.split_mut();
            let page_ctl = PageCtl {
                buffer,
                values_start: data.values_start,
                id: data.id,
                rows_left,
                buf_mode: sink.buf_mode,
            };
            if valid == slots {
                let t = sink
                    .family
                    .dense(decoders.values.as_mut(), &page_ctl, slots)?;
                if t < slots {
                    return Err(nested_slots_overflow(total));
                }
                sink.batch.valid(slots);
            } else if valid == 0 {
                sink.family.nulls(slots)?;
                sink.batch.null(slots);
            } else {
                let bits = Slots {
                    bits: sink.scratch.as_slice(),
                    len: slots,
                    valid,
                };
                let t = sink
                    .family
                    .spaced(decoders.values.as_mut(), &page_ctl, &bits)?;
                if t < slots {
                    return Err(nested_slots_overflow(total));
                }
                sink.batch.bits(sink.scratch.as_slice(), slots, valid);
            }
        }
        _ => unreachable!("slot must be DictKeysOpened or Materialized"),
    }
    Ok(())
}

/// Decodes the values of the slots of the next `take` levels of `slot`, whose
/// definition levels are `def` (empty when `max_def == 0`), into `sink`;
/// returns the count of levels at `max_def`.
pub(crate) fn take_slot_values(
    slot: &mut PageSlot,
    buffered: usize,
    take: usize,
    def: &[u8],
    (max_def, slot_def): (u8, u8),
    sink: &mut SlotValuesSink<'_>,
) -> Result<usize> {
    let (slots, valid) = match max_def {
        0 => (take, take),
        m if m == slot_def => {
            let slots = count_ge(def, slot_def);
            (slots, slots)
        }
        _ => {
            sink.scratch.truncate(0);
            let levels = SlotLevels {
                len: take,
                def: Some(def),
                rep: None,
                slot_def,
                slot_rep: 0,
            };
            slot_bits(&levels, max_def, sink.scratch)?
        }
    };
    emit_slot_values(slot, buffered, slots, valid, sink)?;
    Ok(valid)
}

fn dispatch_masked_slot_values(
    slot: &mut PageSlot,
    buffered: usize,
    mask: &ValueMask<'_>,
    scratch_keys: &mut Vec<u32>,
    sink: &mut SlotValuesSink<'_>,
) -> Result<MaskedStep> {
    let total_vals = mask.vals.len();
    let sel_vals = mask.vals.selected();
    let total_slots = mask.slots.as_ref().map_or(sel_vals, |s| s.len);
    if total_slots == 0 {
        debug_assert_eq!(sel_vals, 0);
        skip_slot_values(sink.family, slot, total_vals)?;
        return Ok(MaskedStep::Done(0));
    }
    let total = sink
        .batch
        .len()
        .saturating_add(sink.pending_dict.len())
        .saturating_add(total_slots);
    if total > sink.family.max_rows() {
        return Err(nested_slots_overflow(total));
    }
    let rows_left = buffered + slot.rows_left();
    match &mut slot.stage {
        PageStage::DictKeysOpened(dk) => {
            if sel_vals == 0 {
                if total_vals > 0 {
                    dk.skip_values(total_vals)?;
                }
                sink.pending_dict.push_nulls(total_slots);
            } else {
                let dict_len = dk.dict_len;
                let (_, indices, values_consumed) = dk.split_mut();
                let mut pos = 0usize;
                for run in mask.vals.runs_in(0, total_vals) {
                    if run.start > pos {
                        let gap = run.start - pos;
                        indices.skip(gap)?;
                        *values_consumed += gap;
                    }
                    let run_len = run.end - run.start;
                    indices.decode_checked(run_len, dict_len, &mut sink.pending_dict.keys)?;
                    *values_consumed += run_len;
                    pos = run.end;
                }
                if pos < total_vals {
                    let trail = total_vals - pos;
                    indices.skip(trail)?;
                    *values_consumed += trail;
                }
                match &mask.slots {
                    None => sink.pending_dict.push_valid(total_slots),
                    Some(slots) => sink.pending_dict.push_bits(slots.bits, slots.len),
                }
            }
            Ok(MaskedStep::Done(sel_vals))
        }
        PageStage::Materialized(data) => {
            flush_pending_dict(
                sink.pending_dict,
                sink.family,
                sink.stream,
                sink.batch,
                sink.prefer_cached,
                sink.retain_cursor,
            )?;
            sink.family.reserve(total_slots)?;
            sink.batch.reserve(total_slots)?;
            let (decoders, buffer) = data.pinned.split_mut();
            if sel_vals == 0 {
                if total_vals > 0 {
                    sink.family.skip(decoders.values.as_mut(), total_vals)?;
                }
                sink.family.nulls(total_slots)?;
                sink.batch.null(total_slots);
                return Ok(MaskedStep::Done(0));
            }
            let page_ctl = PageCtl {
                buffer,
                values_start: data.values_start,
                id: data.id,
                rows_left,
                buf_mode: sink.buf_mode,
            };
            if sel_vals == total_vals {
                match &mask.slots {
                    None => {
                        let t =
                            sink.family
                                .dense(decoders.values.as_mut(), &page_ctl, total_slots)?;
                        if t < total_slots {
                            return Err(nested_slots_overflow(total));
                        }
                        sink.batch.valid(total_slots);
                    }
                    Some(slots) => {
                        let t = sink
                            .family
                            .spaced(decoders.values.as_mut(), &page_ctl, slots)?;
                        if t < total_slots {
                            return Err(nested_slots_overflow(total));
                        }
                        sink.batch.bits(slots.bits, slots.len, slots.valid);
                    }
                }
                return Ok(MaskedStep::Done(sel_vals));
            }
            let mut ctl = DecodeCtl {
                page: &page_ctl,
                scratch_keys,
                batch: sink.batch,
            };
            match sink
                .family
                .decode_masked(decoders.values.as_mut(), mask, &mut ctl)?
            {
                MaskedStep::Done(taken) if taken < sel_vals => Err(nested_slots_overflow(total)),
                step => Ok(step),
            }
        }
        _ => unreachable!("slot must be DictKeysOpened or Materialized"),
    }
}

/// Projects `active_mask` (using `def` when levels are not guaranteed all-max)
/// into value coordinates, dispatches masked value decoding, and falls back to
/// per-run skipping and decoding when no masked fast path applies.
pub(crate) fn decode_masked_slot_slice(
    slot: &mut PageSlot,
    buffered: usize,
    active_mask: MaskSlice<'_>,
    def: Option<&[u8]>,
    (max_def, slot_def): (u8, u8),
    scratch: &mut MaskedScratch,
    sink: &mut SlotValuesSink<'_>,
) -> Result<usize> {
    let active_len = active_mask.len();
    let (val_mask, sel_vals) = match def {
        None => (
            ValueMask {
                vals: active_mask,
                slots: None,
            },
            active_mask.selected(),
        ),
        Some(def_slice) => {
            let proj = project_mask(
                def_slice,
                &active_mask,
                max_def,
                slot_def,
                &mut scratch.value_mask_words,
                &mut scratch.slot_val_bits,
            );
            (
                ValueMask {
                    vals: MaskSlice::from_words(&scratch.value_mask_words, proj.total_vals),
                    slots: (!proj.all_slots_valid).then(|| Slots {
                        bits: scratch.slot_val_bits.as_slice(),
                        len: proj.total_slots,
                        valid: proj.sel_vals,
                    }),
                },
                proj.sel_vals,
            )
        }
    };
    let step = dispatch_masked_slot_values(slot, buffered, &val_mask, &mut scratch.keys, sink)?;
    if matches!(step, MaskedStep::Fallback) {
        let mut pos = 0usize;
        for run in active_mask.runs_in(0, active_len) {
            if run.start > pos {
                let skip_vals = match def {
                    None => run.start - pos,
                    Some(def_slice) => count_eq(&def_slice[pos..run.start], max_def),
                };
                skip_slot_values(sink.family, slot, skip_vals)?;
            }
            let run_end = run.end;
            let run_len = run_end - run.start;
            match def {
                None => emit_slot_values(slot, buffered, run_len, run_len, sink)?,
                Some(def_slice) => {
                    take_slot_values(
                        slot,
                        buffered,
                        run_len,
                        &def_slice[run],
                        (max_def, slot_def),
                        sink,
                    )?;
                }
            }
            pos = run_end;
        }
        if pos < active_len {
            let skip_vals = match def {
                None => active_len - pos,
                Some(def_slice) => count_eq(&def_slice[pos..active_len], max_def),
            };
            skip_slot_values(sink.family, slot, skip_vals)?;
        }
    }
    Ok(sel_vals)
}

/// Error for a nested leaf whose decoded batch overflows its array capacity.
#[cold]
fn nested_slots_overflow(slots: usize) -> ParquetError {
    ParquetError::general_fmt(format_args!(
        "the {slots} values of a read of a nested column overflow its array; read with a smaller \
         batch size"
    ))
}

/// Error for a column chunk whose first level continues a row.
#[cold]
pub(crate) fn not_a_row_start(rep: u8) -> ParquetError {
    ParquetError::general_fmt(format_args!(
        "the first level of a column chunk has repetition level {rep}, not 0: it starts no row"
    ))
}
