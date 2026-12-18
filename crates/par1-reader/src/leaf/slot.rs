//! Non-generic per-page decoder slot ([`PageSlot`]), monotonic
//! late-materialization stages ([`PageStage`]), level extraction, and shared
//! slot-emission helpers used by both row-aligned and repeated leaf readers.

use bytes::Bytes;
use par1_format::errors::{ParquetError, Result};
use par1_format::page_header::EncodingCode;
use par1_format::types::Encoding;
use par1_ir::bitmap::BitBuilder;
use par1_kernel::bitpack::packed_len;
use par1_kernel::levels::count_eq;
use par1_kernel::levels::level_bit_width;
use par1_kernel::levels::nested::{RowSkip, SlotLevels, count_ge, slot_bits};

use super::header::PageHeaderStream;
use super::mask::project_mask;
pub(crate) use super::page_handles::{
    DataPage, DictKeysPage, LevelsPage, OwnedLevels, not_a_row_start,
};
use super::sparse_dict::flush_pending_dict;
use crate::page::{DataHeader, DataKind, DecompressingPage, PageBuffer, Pages};
use crate::selection::MaskSlice;
use crate::value::bytes::plain_source::{ByteCursor, StreamSource, skip_plain_bytes_streamed};
use crate::value::bytes::{ViewRetentionBudget, Views, page_supply};
use crate::value::extent::{ExtentMask, PageExtent, decide_buf_mode};
use crate::value::{
    Batch, BufMode, DynValueDecoder, MaskedStep, PendingSparseDict, Slots, ValueMask, known,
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

    /// Decodes validity bits for the next `rows` levels of `data` into the
    /// scratch buffer, returning `None` for required leaves or all-valid spans.
    #[inline]
    pub(crate) fn decode_data_page(
        &mut self,
        data: &mut DataPage,
        rows: usize,
    ) -> Result<Option<&[u8]>> {
        if !self.is_nullable() {
            return Ok(None);
        }
        self.bits.truncate(0);
        let nulls = data.decode_validity(rows, &mut self.bits)?;
        Ok((nulls > 0).then(|| self.bits.as_slice()))
    }

    /// Decodes validity bits for the next `rows` levels of `levels` into the
    /// scratch buffer, returning `None` for required leaves or all-valid spans.
    #[inline]
    pub(crate) fn decode_owned_levels(
        &mut self,
        levels: &mut OwnedLevels,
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

/// Page header parsed; body has neither been checksummed nor decompressed.
pub(crate) struct ParsedPage {
    pub(crate) header: DataHeader,
    /// Whether completing this page without decompressing should increment
    /// `pages_skipped`.
    pub(crate) count_as_skipped: bool,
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
        let lead_vals = self.levels.count_valid(levels.is_nullable(), extra_rows)?;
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
        self.deferred_value_skips += self.levels.count_valid(levels.is_nullable(), rows)?;
        Ok(())
    }

    #[inline]
    pub(crate) fn decode_validity<'a>(
        &mut self,
        rows: usize,
        scratch: &'a mut LevelScratch,
    ) -> Result<Option<&'a [u8]>> {
        scratch.decode_owned_levels(&mut self.levels, rows)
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
    #[expect(
        clippy::too_many_arguments,
        reason = "forwards streaming tile source and owned levels into DirectPack selection"
    )]
    pub(crate) fn select_plain_views_direct_pack(
        &mut self,
        tile_step: usize,
        nullable: bool,
        sel: &MaskSlice<'_>,
        scratch: &mut BitBuilder,
        batch: &mut Batch,
        views: &mut Views,
        est: usize,
    ) -> Result<usize> {
        let mut source = StreamSource::new(&mut self.stream, tile_step);
        self.levels.select_plain_views_direct_pack(
            nullable,
            &mut source,
            &mut self.val_pos,
            sel,
            scratch,
            batch,
            views,
            est,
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

    /// Opens a Data Page v2's uncompressed definition levels into
    /// [`PageStage::LevelsOpened`] without decompressing its value payload.
    pub(crate) fn open_v2_levels(
        header: DataHeader,
        buffer: PageBuffer,
        rep_levels_len: usize,
        def_levels_len: usize,
        max_def: u8,
        rows_consumed: usize,
    ) -> Result<Self> {
        let total_rows = header.rows;
        let page = LevelsPage::open_v2(
            header,
            buffer,
            rep_levels_len,
            def_levels_len,
            max_def,
            rows_consumed,
        )?;
        debug_assert!(rows_consumed <= total_rows);
        Ok(Self {
            total_rows,
            rows_consumed,
            stage: PageStage::LevelsOpened(page),
        })
    }

    /// Transitions a dictionary-keys-only page into a materialized [`PageSlot`]
    /// backed by the same [`PageBuffer`].
    #[inline]
    pub(crate) fn from_dict_keys(
        dict_page: DictKeysPage,
        stream: &mut PageHeaderStream,
        family: &mut dyn DynValueDecoder,
        rows_consumed: usize,
        id: u64,
    ) -> Result<Self> {
        let (total_rows, data) =
            dict_page.into_data_page(&mut stream.dictionary, &mut stream.pages, family, id)?;
        Ok(Self::materialized(total_rows, rows_consumed, data))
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
        let total_rows = header.rows;
        let page = DictKeysPage::from_buffer(
            header,
            buffer,
            max_rep,
            max_def,
            rows_consumed,
            dict_len,
            check_row_start,
        )?;
        debug_assert!(rows_consumed <= total_rows);
        Ok((
            Self {
                total_rows,
                rows_consumed,
                stage: PageStage::DictKeysOpened(page),
            },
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

    /// Materializes an already-decompressed `buffer` into
    /// [`PageStage::Materialized`].
    pub(crate) fn from_buffer(
        stream: &mut PageHeaderStream,
        family: &mut dyn DynValueDecoder,
        header: &DataHeader,
        buffer: PageBuffer,
        (max_rep, max_def): (u8, u8),
        (total_rows, rows_consumed, id): (usize, usize, u64),
        check_row_start: bool,
    ) -> Result<Self> {
        let data = DataPage::from_buffer(
            &mut stream.dictionary,
            &mut stream.pages,
            family,
            header,
            buffer,
            (max_rep, max_def),
            id,
            check_row_start,
        )?;
        Ok(Self::materialized(total_rows, rows_consumed, data))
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

    /// Decodes `count` repetition and definition levels from a loaded repeated
    /// slot (`DictKeysOpened` or `Materialized`).
    #[inline]
    pub(crate) fn decode_rep_def(
        &mut self,
        count: usize,
        rep_out: &mut Vec<u8>,
        def_out: &mut Vec<u8>,
    ) -> Result<()> {
        match &mut self.stage {
            PageStage::Materialized(data) => data.decode_rep_def(count, rep_out, def_out),
            PageStage::DictKeysOpened(dk) => dk.decode_rep_def(count, rep_out, def_out),
            _ => unreachable!("repeated page slot must be DictKeysOpened or Materialized"),
        }
    }

    /// Skips up to `rows` rows (capped at `levels_left` levels) on a loaded
    /// repeated slot, returning `(row_skip, values_to_skip)`.
    #[inline]
    pub(crate) fn skip_rep_rows(
        &mut self,
        rows: usize,
        levels_left: usize,
        check_first: bool,
    ) -> Result<(RowSkip, usize)> {
        match &mut self.stage {
            PageStage::Materialized(data) => data.skip_rep_rows(rows, levels_left, check_first),
            PageStage::DictKeysOpened(dk) => dk.skip_rep_rows(rows, levels_left, check_first),
            _ => unreachable!("repeated page slot must be DictKeysOpened or Materialized"),
        }
    }

    /// Counts non-null values among the next `rows` levels for any stage beyond
    /// [`PageStage::Parsed`], returning `Ok(None)` when still `Parsed`.
    #[inline]
    pub(crate) fn try_count_valid_levels(
        &mut self,
        nullable: bool,
        rows: usize,
    ) -> Result<Option<usize>> {
        if matches!(self.stage, PageStage::Parsed(_)) {
            return Ok(None);
        }
        if rows == 0 || !nullable {
            return Ok(Some(rows));
        }
        let valid = match &mut self.stage {
            PageStage::Parsed(_) => unreachable!(),
            PageStage::LevelsOpened(p) => p.count_max_levels(rows)?,
            PageStage::DictKeysOpened(p) => p.count_max_levels(rows)?,
            PageStage::Decompressing(p) => p.levels.count_max(rows)?,
            PageStage::Materialized(data) => data.count_max_levels(rows)?,
        };
        Ok(Some(valid))
    }

    /// Counts non-null values among the next `rows` levels on a loaded slot.
    #[inline]
    pub(crate) fn count_valid_levels(&mut self, nullable: bool, rows: usize) -> Result<usize> {
        Ok(self
            .try_count_valid_levels(nullable, rows)?
            .expect("loaded page has levels"))
    }

    /// Decodes `rows` raw definition levels on a loaded slot into `out`.
    #[inline]
    pub(crate) fn decode_levels(&mut self, rows: usize, out: &mut Vec<u8>) -> Result<()> {
        match &mut self.stage {
            PageStage::LevelsOpened(p) => p.decode_levels(rows, out),
            PageStage::DictKeysOpened(p) => p.decode_levels(rows, out),
            PageStage::Decompressing(p) => p.levels.decode(rows, out),
            PageStage::Materialized(data) => data.decode_levels(rows, out),
            PageStage::Parsed(_) => unreachable!("loaded slot has levels"),
        }
    }

    /// Decodes `rows` validity bits on a loaded slot into `out`, returning the
    /// number of nulls decoded.
    #[inline]
    pub(crate) fn decode_validity(&mut self, rows: usize, out: &mut BitBuilder) -> Result<usize> {
        match &mut self.stage {
            PageStage::LevelsOpened(p) => p.decode_validity(rows, out),
            PageStage::DictKeysOpened(p) => p.decode_validity(rows, out),
            PageStage::Decompressing(p) => p.levels.decode_validity(rows, out),
            PageStage::Materialized(data) => data.decode_validity(rows, out),
            PageStage::Parsed(_) => unreachable!("loaded slot has levels"),
        }
    }

    /// Skips up to `limit` leading all-max definition-level runs on a loaded
    /// slot, returning how many rows were skipped.
    #[inline]
    pub(crate) fn skip_max_level_runs(&mut self, limit: usize) -> Result<usize> {
        match &mut self.stage {
            PageStage::LevelsOpened(p) => p.skip_max_level_runs(limit),
            PageStage::DictKeysOpened(p) => p.skip_max_level_runs(limit),
            PageStage::Decompressing(p) => p.levels.skip_max_runs(limit),
            PageStage::Materialized(data) => data.skip_max_level_runs(limit),
            PageStage::Parsed(_) => unreachable!("loaded slot has levels"),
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
            PageStage::Materialized(data) => data.add_deferred_value_skips(valid),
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
            PageStage::LevelsOpened(p) => Some(p.buffer_address()),
            PageStage::DictKeysOpened(p) => Some(p.buffer_address()),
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
        PageStage::Materialized(data) => data.skip_values(family, count),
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
            let mask = (valid > 0 && valid < slots).then(|| sink.scratch.as_mask());
            dk.push_key_slots(slots, valid, mask, sink.pending_dict)?;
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
            if valid == 0 {
                sink.family.nulls(slots)?;
                sink.batch.null(slots);
            } else {
                let mask = (valid < slots).then(|| sink.scratch.as_mask());
                let t =
                    data.emit_values(sink.family, rows_left, sink.buf_mode, slots, valid, mask)?;
                if t < slots {
                    return Err(nested_slots_overflow(total));
                }
                if valid == slots {
                    sink.batch.valid(slots);
                } else {
                    sink.batch.mask(sink.scratch.as_mask());
                }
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
    let total_slots = mask.slots.as_ref().map_or(sel_vals, Slots::len);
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
            dk.decode_masked_keys(mask, total_slots, sink.pending_dict)?;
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
            match data.decode_masked_values(
                sink.family,
                rows_left,
                sink.buf_mode,
                mask,
                total_slots,
                scratch_keys,
                sink.batch,
            )? {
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
                    slots: (!proj.all_slots_valid).then(|| {
                        let mask = scratch.slot_val_bits.as_mask();
                        debug_assert_eq!(mask.len(), proj.total_slots);
                        debug_assert_eq!(mask.known_valid_count(), Some(proj.sel_vals));
                        Slots::new(mask)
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
