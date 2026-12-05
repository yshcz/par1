//! Unified per-page decoder ([`PageDecoder`]), monotonic late-materialization
//! stages ([`PageStage`]), and level-extraction helpers for [`FlatLeaf`].

use bytes::Bytes;
use par1_format::errors::{ParquetError, Result};
use par1_format::page_header::EncodingCode;
use par1_format::types::Encoding;
use par1_kernel::levels::LevelDecoder;
use par1_kernel::rle::HybridDecoder;

use super::super::page::{
    DataHeader, DataKind, DecompressingPage, PageLocationMeta, Pages, PinnedPage, PinnedSlice,
    v2_levels,
};
use super::super::value::{ValueDecoder, Values, known};

/// Decoders pinned inside a [`DataPage`], borrowing from its owning
/// [`PageBuffer`](super::super::page::PageBuffer) via [`PinnedPage`].
pub(super) struct DataDecoders<F: ValueDecoder> {
    /// The definition levels (none, at maximum level 0).
    pub(super) levels: LevelDecoder<'static>,
    pub(super) values: Values<'static, F::Encoded<'static>, F::Other<'static>>,
}

/// A fully materialized data page inside [`PageStage::Materialized`].
///
/// The decoders and backing page buffer are paired inside [`PinnedPage`] so
/// the decoders always drop before the buffer and no bare `'static` slice
/// escapes. Page-level row progress (`total_rows`, `rows_consumed`) lives on
/// the enclosing [`PageDecoder`].
pub(super) struct DataPage<F: ValueDecoder> {
    pub(super) pinned: PinnedPage<DataDecoders<F>>,
    pub(super) values_start: usize,
    pub(super) id: u64,
    /// Non-null values whose definition levels were consumed by `eval_nulls`
    /// without advancing `values`; flushed before any value read or discarded
    /// for free when the page ends.
    pub(super) deferred_value_skips: usize,
    /// Whether an earlier batch already retained this page's buffer zero-copy,
    /// so later dense slices of the same page may also keep it zero-copy.
    pub(super) shared_zero_copy: bool,
}

impl<F: ValueDecoder> DataPage<F> {
    #[inline]
    pub(super) fn levels_mut(&mut self) -> &mut LevelDecoder<'static> {
        &mut self.pinned.get_mut().levels
    }

    #[inline]
    pub(super) fn values_mut(
        &mut self,
    ) -> &mut Values<'static, F::Encoded<'static>, F::Other<'static>> {
        &mut self.pinned.get_mut().values
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn buffer(&self) -> &super::super::page::PageBuffer {
        self.pinned.owner()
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

    fn from_v1(bytes: Bytes, encoding: Encoding, num_values: usize) -> Result<(Self, usize)> {
        let mut values_start = 0usize;
        // SAFETY: `LevelDecoder` only stores slices borrowed from `raw` and
        // never leaks the `'static` reference outside `Self`.
        let pinned = unsafe {
            PinnedSlice::try_new(bytes, |raw| {
                let (levels, rest) = LevelDecoder::v1(encoding, raw, 1, num_values)?;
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
                    return Err(ParquetError::EOF(format!(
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

/// Monotonic late-materialization stage of an open data page inside
/// [`PageDecoder`].
///
/// Stages advance monotonically toward heavier work as a page is touched:
/// `Parsed -> LevelsOpened -> DictKeysOpened -> Materialized` or
/// `Parsed -> Decompressing -> Materialized`.
pub(super) enum PageStage<F: ValueDecoder> {
    /// Page header parsed; body has neither been checksummed nor decompressed.
    Parsed {
        header: DataHeader,
        /// Whether completing this page without decompressing should increment
        /// `pages_skipped`.
        count_as_skipped: bool,
    },
    /// Data Page v2 whose raw body was read (and checksummed if configured)
    /// without decompressing the value payload, decoding only its uncompressed
    /// definition levels.
    LevelsOpened {
        header: DataHeader,
        levels: PinnedPage<LevelDecoder<'static>>,
    },
    /// Dictionary-encoded page decompressed into a page buffer with its levels
    /// and index stream ready, without decoding the value decoder's own
    /// dictionary.
    DictKeysOpened {
        header: DataHeader,
        pinned: PinnedPage<DictKeysDecoders>,
        values_consumed: usize,
        values_start: usize,
    },
    /// Compressed `PLAIN` byte-array page being streamed in L2-hot tiles
    /// without retaining a zero-copy page buffer. `levels` owns its backing
    /// level bytes independently of `stream`.
    Decompressing {
        header: DataHeader,
        stream: DecompressingPage,
        levels: OwnedLevels,
        values_start: usize,
        val_pos: usize,
        deferred_value_skips: usize,
    },
    /// Fully decompressed page with definition levels and value decoder
    /// materialized.
    Materialized(DataPage<F>),
}

/// Per-page decoder owned by [`FlatLeaf`](super::FlatLeaf) as
/// `Option<PageDecoder<F>>`.
///
/// Holds shared page row progress (`total_rows`, `rows_consumed`) once across
/// every [`PageStage`] variant so `rows_left() == total_rows - rows_consumed`
/// holds structurally without per-stage duplication.
pub(super) struct PageDecoder<F: ValueDecoder> {
    /// Total rows exposed by this page decoder (from `header.rows`, or the
    /// prefix row count for a prefix-truncated fixed-width `PLAIN` buffer).
    pub(super) total_rows: usize,
    /// Rows already consumed from this page (`0..=total_rows`).
    pub(super) rows_consumed: usize,
    /// Current late-materialization stage of this page.
    pub(super) stage: PageStage<F>,
}

impl<F: ValueDecoder> PageDecoder<F> {
    #[inline]
    pub(super) fn parsed(header: DataHeader, rows_consumed: usize, count_as_skipped: bool) -> Self {
        let total_rows = header.rows;
        debug_assert!(rows_consumed <= total_rows);
        Self {
            total_rows,
            rows_consumed,
            stage: PageStage::Parsed {
                header,
                count_as_skipped,
            },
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
            stage: PageStage::LevelsOpened { header, levels },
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
            stage: PageStage::DictKeysOpened {
                header,
                pinned,
                values_consumed,
                values_start,
            },
        }
    }

    #[inline]
    pub(super) fn decompressing(
        header: DataHeader,
        stream: DecompressingPage,
        levels: OwnedLevels,
        values_start: usize,
    ) -> Self {
        let total_rows = header.rows;
        Self {
            total_rows,
            rows_consumed: 0,
            stage: PageStage::Decompressing {
                header,
                stream,
                levels,
                values_start,
                val_pos: values_start,
                deferred_value_skips: 0,
            },
        }
    }

    #[inline]
    pub(super) fn materialized(total_rows: usize, rows_consumed: usize, data: DataPage<F>) -> Self {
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

    #[inline]
    pub(super) fn is_decompressing(&self) -> bool {
        matches!(self.stage, PageStage::Decompressing { .. })
    }

    #[inline]
    pub(super) fn as_materialized_mut(&mut self) -> Option<&mut DataPage<F>> {
        match &mut self.stage {
            PageStage::Materialized(data) => Some(data),
            _ => None,
        }
    }

    /// Header of a non-materialized page (`None` once [`PageStage::Materialized`]).
    #[inline]
    pub(super) fn unmaterialized_header(&self) -> Option<&DataHeader> {
        match &self.stage {
            PageStage::Parsed { header, .. }
            | PageStage::LevelsOpened { header, .. }
            | PageStage::DictKeysOpened { header, .. }
            | PageStage::Decompressing { header, .. } => Some(header),
            PageStage::Materialized(_) => None,
        }
    }

    /// Finalizes a retiring page, recording `pages_skipped` for skipped
    /// `Parsed` pages and finishing any `Decompressing` stream that requires
    /// full-stream verification (e.g. ZSTD content checksum).
    pub(super) fn finish(self, pages: &mut Pages) -> Result<()> {
        match self.stage {
            PageStage::Parsed {
                count_as_skipped: true,
                ..
            } => {
                pages.record_page_skipped();
            }
            PageStage::Decompressing { mut stream, .. } => {
                if stream.must_finish() {
                    pages.finish_decompressing(&mut stream)?;
                }
            }
            PageStage::Parsed {
                count_as_skipped: false,
                ..
            }
            | PageStage::LevelsOpened { .. }
            | PageStage::DictKeysOpened { .. }
            | PageStage::Materialized(_) => {}
        }
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn page_address(&self) -> Option<usize> {
        match &self.stage {
            PageStage::Materialized(p) => Some(p.buffer().as_ptr() as usize),
            PageStage::LevelsOpened { levels, .. } => Some(levels.owner().as_ptr() as usize),
            PageStage::DictKeysOpened { pinned, .. } => Some(pinned.owner().as_ptr() as usize),
            PageStage::Decompressing { stream, .. } => Some(stream.avail().as_ptr() as usize),
            PageStage::Parsed { .. } => None,
        }
    }
}

/// Builds the standard error for a misaligned sparse data page.
#[cold]
pub(super) fn sparse_page_mismatch(loc: PageLocationMeta, cursor_row: u64) -> ParquetError {
    ParquetError::General(format!(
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
    nullable: bool,
) -> Result<(LevelDecoder<'static>, usize)> {
    let max_def = u8::from(nullable);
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
    pages: &mut Pages,
    stream: &mut DecompressingPage,
    num_values: u32,
    def_level_encoding: EncodingCode,
) -> Result<(Encoding, usize)> {
    let level_encoding = known(def_level_encoding)?;
    let total_size = stream.uncompressed_size();
    let tile_step = stream.preferred_tile_bytes().max(32 << 10);
    let level_end = match level_encoding {
        Encoding::RLE => {
            if stream.avail_len() < 4 {
                if total_size < 4 {
                    return Err(ParquetError::EOF(
                        "Data Page v1 RLE levels truncated in length prefix".to_string(),
                    ));
                }
                pages.fill_decompressing_to(stream, tile_step.min(total_size))?;
            }
            let avail = stream.avail();
            if avail.len() < 4 {
                return Err(ParquetError::EOF(
                    "Data Page v1 RLE levels truncated in length prefix".to_string(),
                ));
            }
            let rle_len = u32::from_le_bytes([avail[0], avail[1], avail[2], avail[3]]) as usize;
            let end = 4usize.checked_add(rle_len).ok_or_else(|| {
                ParquetError::EOF("Data Page v1 RLE levels length overflow".to_string())
            })?;
            if end > total_size {
                return Err(ParquetError::EOF(format!(
                    "Data Page v1 RLE levels of {rle_len} bytes overrun page of {total_size} bytes"
                )));
            }
            if end > stream.avail_len() {
                pages.fill_decompressing_to(stream, end.max(tile_step).min(total_size))?;
            }
            if end > stream.avail_len() {
                return Err(ParquetError::EOF(format!(
                    "Data Page v1 RLE levels of {rle_len} bytes overrun page of {} bytes",
                    stream.avail_len()
                )));
            }
            end
        }
        #[expect(deprecated, reason = "BIT_PACKED is a valid v1 level encoding")]
        Encoding::BIT_PACKED => {
            let end = (num_values as usize).div_ceil(8);
            if end > total_size {
                return Err(ParquetError::EOF(format!(
                    "Data Page v1 BIT_PACKED levels of {end} bytes overrun page of {total_size} bytes"
                )));
            }
            if end > stream.avail_len() {
                pages.fill_decompressing_to(stream, end.max(tile_step).min(total_size))?;
            }
            if end > stream.avail_len() {
                return Err(ParquetError::EOF(format!(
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

/// Decodes definition levels from an opened [`DecompressingPage`], filling only
/// the level prefix bytes for Data Page v1 (Data Page v2 levels are already
/// stored uncompressed at the front of `header.body`).
///
/// Copies Data Page v1 level bytes into `scratch_levels` so the returned
/// [`LevelDecoder`] holds no borrow into `stream`, allowing callers to keep
/// filling `stream` while advancing levels.
pub(super) fn prepare_stream_levels<'a>(
    pages: &mut Pages,
    stream: &mut DecompressingPage,
    header: &'a DataHeader,
    nullable: bool,
    scratch_levels: &'a mut Vec<u8>,
) -> Result<(LevelDecoder<'a>, usize)> {
    let max_def = u8::from(nullable);
    match header.kind {
        DataKind::V2 {
            rep_levels_len,
            def_levels_len,
            ..
        } => {
            let (_, def, end) = v2_levels(header.body.raw_bytes(), rep_levels_len, def_levels_len)?;
            if end > stream.uncompressed_size() {
                return Err(ParquetError::EOF(format!(
                    "levels of {rep_levels_len} and {def_levels_len} bytes overrun a page of {} bytes",
                    stream.uncompressed_size()
                )));
            }
            Ok((LevelDecoder::rle(def, max_def)?, end))
        }
        DataKind::V1 {
            num_values,
            def_level_encoding,
            ..
        } => {
            if !nullable {
                let (levels, _) = LevelDecoder::v1(Encoding::RLE, &[], 0, num_values as usize)?;
                return Ok((levels, 0));
            }
            let (level_encoding, level_end) =
                decode_v1_level_bounds(pages, stream, num_values, def_level_encoding)?;
            scratch_levels.clear();
            scratch_levels.extend_from_slice(&stream.avail()[..level_end]);
            let (levels, rest) =
                LevelDecoder::v1(level_encoding, scratch_levels, 1, num_values as usize)?;
            let values_start = scratch_levels.len() - rest.len();
            Ok((levels, values_start))
        }
    }
}

/// Extracts definition levels of an opened [`DecompressingPage`] into an
/// [`OwnedLevels`] handle disjoint from `stream` so
/// [`PageStage::Decompressing`] can keep filling tiles across windows without
/// aliasing `levels`.
pub(super) fn extract_owned_stream_levels(
    pages: &mut Pages,
    stream: &mut DecompressingPage,
    header: &DataHeader,
    nullable: bool,
) -> Result<(OwnedLevels, usize)> {
    let max_def = u8::from(nullable);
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
            if !nullable {
                return Ok((OwnedLevels::empty(num_values as usize)?, 0));
            }
            let (level_encoding, level_end) =
                decode_v1_level_bounds(pages, stream, num_values, def_level_encoding)?;
            let levels_bytes = Bytes::copy_from_slice(&stream.avail()[..level_end]);
            OwnedLevels::from_v1(levels_bytes, level_encoding, num_values as usize)
        }
    }
}
