//! Top-level flat leaf column driver ([`FlatLeaf`]): pages, definition
//! levels, validity, and filter/selection fast paths, generic over the
//! [`ValueDecoder`] that decodes values straight into the batch's buffers.

mod dict_eval;
mod select;

pub(super) use dict_eval::DictEvalState;
pub(crate) use dict_eval::{DictEvalMode, DictFilterKey, DictFilterOutcome};

use par1_format::errors::{ParquetError, Result};
use par1_format::types::Encoding;
use par1_ir::Bitmap;
use par1_ir::IrColumn;
use par1_ir::bit::{BitChunks, UnalignedBitChunk};
use par1_ir::bitmap::BitBufferBuilder;
use par1_ir::column::ColumnData;
use par1_ir::schema::DataType;
use par1_kernel::bitpack::low_bits;
use par1_kernel::levels::LevelDecoder;
use par1_kernel::rle::HybridDecoder;

use super::page::{
    DataHeader, DataKind, Page, PageBuffer, PageMetrics, Pages, SparsePage, v2_levels,
};
use super::value::{
    Batch, Dictionary, MAX_RESERVE, PageCtx, Slots, ValueDecoder, Values, known, next_data_page,
    rest, values_of,
};
use crate::selection::WindowSelection;

/// The operations of a top-level flat leaf column reader, whatever its
/// [`ValueDecoder`].
pub(super) trait FlatLeafDecode: Send {
    fn read(&mut self, n: usize) -> Result<IrColumn>;
    /// Selectively reads `sel`, returning the selected rows and consumed prefix.
    fn read_selected(
        &mut self,
        sel: &WindowSelection,
        data_type: &DataType,
    ) -> Result<(IrColumn, usize)>;
    fn skip(&mut self, n: usize) -> Result<usize>;
    /// Evaluates `IsNull` (`keep_nulls = true`) or `IsNotNull`
    /// (`keep_nulls = false`) on the next `n` rows without decoding values,
    /// advancing the cursor by the returned mask's length.
    fn eval_nulls(&mut self, n: usize, keep_nulls: bool) -> Result<Bitmap>;
    /// Evaluates a predicate over the chunk's dictionary page on the next
    /// dictionary-encoded rows (up to `n`).
    #[expect(
        clippy::too_many_arguments,
        reason = "internal trait passing filter evaluation context without extra allocation"
    )]
    fn eval_dict_filter(
        &mut self,
        n: usize,
        mode: DictEvalMode,
        key: &DictFilterKey,
        null_matches: bool,
        active_rows: usize,
        dict_budget_bytes: usize,
        eval: &mut dyn FnMut(&IrColumn) -> Result<Bitmap>,
    ) -> Result<DictFilterOutcome>;
    fn rows_left(&self) -> u64;
    /// Returns and resets page-level counters accumulated since the last call.
    fn take_page_metrics(&mut self) -> PageMetrics;
    /// Appends additional sparse data pages to an open [`Pages::new_sparse`] reader.
    fn push_sparse_pages(&mut self, pages: Vec<SparsePage>);
    /// Records pages omitted before reaching this reader.
    fn record_pages_skipped(&mut self, count: u64);
    /// The address of the body of the data page being read, if any.
    #[cfg(test)]
    fn page_address(&self) -> Option<usize>;
}

/// The data page being read.
///
/// The decoders borrow the page body from `buffer`, the last field: the
/// borrow is given the `'static` lifetime, which is sound because
/// - the bytes of a [`PageBuffer`] are immutable, owned by `Bytes`, and
///   never move while it lives; moving the `PageBuffer` (and this
///   struct) does not move them;
/// - `buffer` lives as long as the decoders, which are dropped before it
///   (field order), and are only ever replaced by clones of themselves
///   (taken for this same page) or together with the whole `DataPage`;
/// - no slice of the page leaves this struct: the value decoders decode from
///   it into their own buffers, and their functions are generic over the
///   lifetime of [`Values`], so they cannot keep a borrow either.
struct DataPage<F: ValueDecoder> {
    /// The definition levels (none, at maximum level 0).
    levels: LevelDecoder<'static>,
    values: Values<'static, F::Encoded<'static>, F::Other<'static>>,
    /// The levels (rows: the column is flat) of the page not read yet.
    rows_left: usize,
    values_start: usize,
    id: u64,
    /// Non-null values whose definition levels were consumed by `eval_nulls`
    /// without advancing `values`; flushed before any value read or discarded
    /// for free when the page ends.
    deferred_value_skips: usize,
    buffer: PageBuffer,
}

/// Active page state for non-materializing filter fast paths (`eval_nulls` and
/// `eval_dict_filter`). Mutually exclusive with [`FlatLeaf::page`]; promoted
/// to [`DataPage`] on demand via [`FlatLeaf::materialize_fast_page`] if a
/// caller later reads values from the remainder of the page.
///
/// As in [`DataPage`], every `'static` decoder borrows from the `buffer` field
/// declared last in its variant.
enum FastPage {
    /// Page whose body has neither been checksummed nor decompressed.
    Header {
        header: DataHeader,
        rows_consumed: usize,
        rows_left: usize,
        /// Whether completing this page without decompressing should increment
        /// `pages_skipped`.
        count_as_skipped: bool,
    },
    /// Data Page v2 whose raw body was read (and checksummed if configured)
    /// without decompressing the value payload, decoding only its uncompressed
    /// definition levels.
    V2Levels {
        header: DataHeader,
        levels: LevelDecoder<'static>,
        rows_consumed: usize,
        rows_left: usize,
        #[cfg_attr(
            not(test),
            expect(dead_code, reason = "owns backing page bytes borrowed by levels")
        )]
        buffer: PageBuffer,
    },
    /// Dictionary-encoded page decompressed into `buffer` with its levels and
    /// index stream ready, without decoding the value decoder's own dictionary.
    DictKeys {
        header: DataHeader,
        levels: LevelDecoder<'static>,
        indices: HybridDecoder<'static>,
        rows_consumed: usize,
        rows_left: usize,
        values_consumed: usize,
        values_start: usize,
        buffer: PageBuffer,
    },
}

impl FastPage {
    fn header(&self) -> &DataHeader {
        match self {
            Self::Header { header, .. }
            | Self::V2Levels { header, .. }
            | Self::DictKeys { header, .. } => header,
        }
    }

    fn rows_left(&self) -> usize {
        match self {
            Self::Header { rows_left, .. }
            | Self::V2Levels { rows_left, .. }
            | Self::DictKeys { rows_left, .. } => *rows_left,
        }
    }
}

/// Parses definition levels and value-section start offset from a decompressed
/// flat data page body.
fn decode_page_levels(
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

/// Returns whether a data page has a constant nullability result (`Some(true)`
/// for all-null, `Some(false)` for all-non-null) known from header metadata
/// alone, without reading or decompressing the page body.
fn constant_page_nullability(nullable: bool, header: &DataHeader) -> Option<bool> {
    if !nullable {
        return Some(false);
    }
    match header.kind {
        DataKind::V2 {
            num_nulls: Some(0),
            num_values,
            ..
        } if num_values as usize == header.rows => Some(false),
        DataKind::V2 {
            num_nulls: Some(nn),
            num_values,
            ..
        } if nn == num_values && num_values as usize == header.rows => Some(true),
        _ => None,
    }
}

/// Decodes `n` definition levels and appends `IsNull` (`keep_nulls = true`) or
/// `IsNotNull` (`keep_nulls = false`) bits to `out`, returning the count of
/// non-null (valid) rows consumed.
fn append_null_eval(
    levels: &mut LevelDecoder<'_>,
    n: usize,
    keep_nulls: bool,
    scratch: &mut BitBufferBuilder,
    out: &mut BitBufferBuilder,
) -> Result<usize> {
    scratch.truncate(0);
    let nulls = levels.decode_validity(n, scratch)?;
    let valid = n - nulls;
    if nulls == 0 {
        out.append_n(n, !keep_nulls);
    } else if valid == 0 {
        out.append_n(n, keep_nulls);
    } else if !keep_nulls {
        out.append_packed_range(0..n, scratch.as_slice());
    } else {
        let chunks = BitChunks::new(scratch.as_slice(), 0, n);
        for w in &chunks {
            out.append_word(!w, 64);
        }
        let rem = chunks.remainder_len();
        if rem > 0 {
            out.append_word(!chunks.remainder_bits() & low_bits(rem as u32), rem);
        }
    }
    Ok(valid)
}

/// The reader of a top-level flat leaf column chunk whose values `F` decodes.
pub(super) struct FlatLeaf<F: ValueDecoder> {
    pages: Pages,
    values: F,
    /// Whether the maximum definition level is 1 (else 0).
    nullable: bool,
    /// Decoded when a dictionary-encoded page is first loaded (pages that
    /// are only skipped whole do not need it).
    dictionary: Dictionary<F::Dict>,
    page: Option<DataPage<F>>,
    /// Active non-materialized page state for `eval_nulls` / `eval_dict_filter`.
    /// Mutually exclusive with `page`.
    fast_page: Option<FastPage>,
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

impl<F: ValueDecoder> FlatLeaf<F> {
    pub(super) fn new(pages: Pages, rows: u64, nullable: bool, values: F) -> Self {
        Self {
            pages,
            values,
            nullable,
            dictionary: Dictionary::new(),
            page: None,
            fast_page: None,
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

    /// The header of the next data page (returning any stashed header first).
    fn next_data_page(&mut self) -> Result<Option<DataHeader>> {
        if let Some(header) = self.stashed.take() {
            return Ok(Some(header));
        }
        next_data_page(&mut self.pages, &mut self.dictionary)
    }

    /// Flushes any non-null value skips deferred by `eval_nulls` on the active
    /// [`DataPage`].
    fn flush_deferred_value_skips(&mut self) -> Result<()> {
        if let Some(page) = self.page.as_mut()
            && page.deferred_value_skips > 0
        {
            let skip = std::mem::take(&mut page.deferred_value_skips);
            self.values.skip(&mut page.values, skip)?;
        }
        Ok(())
    }

    /// Promotes any active [`FastPage`] into `self.page` positioned at the
    /// exact row cursor, reusing an already-decompressed `DictKeys` buffer
    /// without re-decompressing it.
    fn materialize_fast_page(&mut self) -> Result<()> {
        let Some(fp) = self.fast_page.take() else {
            return Ok(());
        };
        match fp {
            FastPage::Header {
                header,
                rows_consumed,
                rows_left,
                count_as_skipped,
            } => {
                if rows_left == 0 {
                    if count_as_skipped {
                        self.pages.record_page_skipped();
                    }
                    return Ok(());
                }
                self.load(&header)?;
                if rows_consumed > 0 {
                    let page = self.page.as_mut().expect("load sets page");
                    let dense = if self.nullable {
                        page.levels.count_max(rows_consumed)?
                    } else {
                        rows_consumed
                    };
                    if dense > 0 {
                        self.values.skip(&mut page.values, dense)?;
                    }
                    page.rows_left = rows_left;
                }
            }
            FastPage::V2Levels {
                header,
                rows_consumed,
                rows_left,
                ..
            } => {
                if rows_left == 0 {
                    return Ok(());
                }
                self.load(&header)?;
                if rows_consumed > 0 {
                    let page = self.page.as_mut().expect("load sets page");
                    let dense = if self.nullable {
                        page.levels.count_max(rows_consumed)?
                    } else {
                        rows_consumed
                    };
                    if dense > 0 {
                        self.values.skip(&mut page.values, dense)?;
                    }
                    page.rows_left = rows_left;
                }
            }
            FastPage::DictKeys {
                header,
                levels,
                indices,
                rows_left,
                values_consumed,
                values_start,
                buffer,
                ..
            } => {
                if rows_left == 0 {
                    return Ok(());
                }
                // SAFETY: `buffer` moves directly into `DataPage.buffer` below,
                // keeping its heap bytes pinned for `levels` and `values`.
                let data: &'static [u8] =
                    unsafe { &*std::ptr::from_ref::<[u8]>(buffer.as_slice()) };
                let section = rest(data, values_start);
                let mut values = values_of(
                    &self.values,
                    header.encoding,
                    section,
                    &mut self.dictionary,
                    &mut self.pages,
                )?;
                if let Some(val_indices) = F::dictionary_indices_mut(&mut values) {
                    *val_indices = indices;
                } else if values_consumed > 0 {
                    self.values.skip(&mut values, values_consumed)?;
                }
                let id = self.next_id;
                self.next_id += 1;
                self.page = Some(DataPage {
                    levels,
                    values,
                    rows_left,
                    values_start,
                    id,
                    deferred_value_skips: 0,
                    buffer,
                });
            }
        }
        Ok(())
    }

    /// Loads a Data Page v2's uncompressed definition levels into
    /// [`FastPage::V2Levels`] without decompressing its value payload.
    fn load_v2_levels_only(
        &mut self,
        header: DataHeader,
        rep_levels_len: usize,
        def_levels_len: usize,
        rows_consumed: usize,
    ) -> Result<()> {
        debug_assert!(self.page.is_none() && self.fast_page.is_none());
        let buffer = self.pages.v2_raw_body(&header.body)?;
        // SAFETY: `buffer` moves into `FastPage::V2Levels.buffer` (last
        // field), keeping its heap bytes pinned while `levels` borrows it.
        let data: &'static [u8] = unsafe { &*std::ptr::from_ref::<[u8]>(buffer.as_slice()) };
        let (_, def, _) = v2_levels(data, rep_levels_len, def_levels_len)?;
        let mut levels = LevelDecoder::rle(def, u8::from(self.nullable))?;
        if rows_consumed > 0 && self.nullable {
            levels.skip(rows_consumed)?;
        }
        let rows_left = header.rows.saturating_sub(rows_consumed);
        self.fast_page = Some(FastPage::V2Levels {
            header,
            levels,
            rows_consumed,
            rows_left,
            buffer,
        });
        Ok(())
    }

    /// Makes the data page `header` the current page.
    fn load(&mut self, header: &DataHeader) -> Result<()> {
        self.page = None;
        self.fast_page = None;
        let buffer = self.pages.body(&header.body)?;
        // SAFETY: see `DataPage`: `buffer` moves into the `DataPage` that
        // holds every decoder built from `data`
        let data: &'static [u8] = unsafe { &*std::ptr::from_ref::<[u8]>(buffer.as_slice()) };
        let (levels, values_start) = decode_page_levels(header, data, self.nullable)?;

        let section = rest(data, values_start);
        let values = values_of(
            &self.values,
            header.encoding,
            section,
            &mut self.dictionary,
            &mut self.pages,
        )?;

        let id = self.next_id;
        self.next_id += 1;
        self.page = Some(DataPage {
            levels,
            values,
            rows_left: header.rows,
            values_start,
            id,
            deferred_value_skips: 0,
            buffer,
        });
        Ok(())
    }

    /// Reads `want` rows, at most those left in the current page, and
    /// returns how many it read: fewer only if offsets would overflow or
    /// the batch reached its cap on value bytes.
    fn read_page(&mut self, want: usize) -> Result<usize> {
        let Self {
            page,
            values: decoder,
            scratch,
            batch,
            nullable,
            ..
        } = self;
        let Some(page) = page.as_mut() else {
            return Ok(0);
        };
        let mut ctx = PageCtx {
            buffer: &page.buffer,
            values_start: page.values_start,
            id: page.id,
            rows_left: page.rows_left,
        };

        if !*nullable {
            let t = decoder.dense(&mut page.values, &ctx, want)?;
            page.rows_left -= t;
            batch.valid(t);
            return Ok(t);
        }

        // Rows in RLE runs of valid levels need no validity: they decode
        // as a page without nulls
        let saved = page.levels.clone();
        let m = page.levels.skip_max_runs(want)?;
        let mut done = 0;
        if m > 0 {
            let t = decoder.dense(&mut page.values, &ctx, m)?;
            page.rows_left -= t;
            batch.valid(t);
            done = t;
            if t < m {
                page.levels = saved;
                page.levels.skip(t)?;
                return Ok(done);
            }
        }

        let rest = want - m;
        if rest == 0 {
            return Ok(done);
        }

        ctx.rows_left = page.rows_left;
        let saved = page.levels.clone();
        scratch.truncate(0);
        let nulls = page.levels.decode_validity(rest, scratch)?;
        let valid = rest - nulls;
        let rows = if nulls == 0 {
            decoder.dense(&mut page.values, &ctx, rest)?
        } else if valid == 0 {
            decoder.nulls(rest)?;
            rest
        } else {
            let slots = Slots {
                bits: scratch.as_slice(),
                len: rest,
                valid,
            };
            decoder.spaced(&mut page.values, &ctx, &slots)?
        };

        if rows < rest {
            page.levels = saved;
            page.levels.skip(rows)?;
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
        page.rows_left -= rows;
        Ok(done + rows)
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
            if self.fast_page.is_some() {
                self.materialize_fast_page()?;
            }
            self.flush_deferred_value_skips()?;
            let page_rows = self.page.as_ref().map_or(0, |p| p.rows_left);
            if page_rows == 0 {
                self.page = None;
                match self.next_data_page()? {
                    Some(header) => {
                        if let Some(loc) = header.location
                            && loc.first_row_index != self.cursor_row
                        {
                            return Err(ParquetError::General(format!(
                                "sparse page {} starts at row {}, expected row {}",
                                loc.page_ordinal, loc.first_row_index, self.cursor_row
                            )));
                        }
                        self.load(&header)?;
                    }
                    None => break,
                }
                continue;
            }

            let want = (n - done).min(page_rows);
            let got = self.read_page(want)?;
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
        let n = n.min(usize::try_from(self.rows_left).unwrap_or(usize::MAX));
        let mut done = 0;
        while done < n {
            if let Some(fp) = self.fast_page.as_mut() {
                let left = fp.rows_left();
                if left == 0 {
                    if let Some(FastPage::Header {
                        count_as_skipped: true,
                        ..
                    }) = self.fast_page.take()
                    {
                        self.pages.record_page_skipped();
                    }
                    continue;
                }
                let k = (n - done).min(left);
                match fp {
                    FastPage::Header {
                        rows_consumed,
                        rows_left,
                        count_as_skipped,
                        ..
                    } => {
                        *rows_consumed += k;
                        *rows_left -= k;
                        let finished = *rows_left == 0;
                        let record = *count_as_skipped;
                        if finished {
                            if record {
                                self.pages.record_page_skipped();
                            }
                            self.fast_page = None;
                        }
                    }
                    FastPage::V2Levels {
                        levels,
                        rows_consumed,
                        rows_left,
                        ..
                    } => {
                        if k == *rows_left {
                            self.fast_page = None;
                        } else {
                            if self.nullable {
                                levels.skip(k)?;
                            }
                            *rows_consumed += k;
                            *rows_left -= k;
                        }
                    }
                    FastPage::DictKeys {
                        levels,
                        indices,
                        rows_consumed,
                        rows_left,
                        values_consumed,
                        ..
                    } => {
                        if k == *rows_left {
                            self.fast_page = None;
                        } else {
                            let dense = if self.nullable {
                                levels.count_max(k)?
                            } else {
                                k
                            };
                            if dense > 0 {
                                indices.skip(dense)?;
                            }
                            *rows_consumed += k;
                            *rows_left -= k;
                            *values_consumed += dense;
                        }
                    }
                }
                done += k;
                self.cursor_row += k as u64;
                continue;
            }

            let page_rows = self.page.as_ref().map_or(0, |p| p.rows_left);
            if page_rows == 0 {
                self.page = None;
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
                // A page entirely skipped is not decompressed
                if header.rows <= n - done {
                    done += header.rows;
                    self.cursor_row += header.rows as u64;
                    self.pages.record_page_skipped();
                } else {
                    self.load(&header)?;
                }
                continue;
            }

            let k = (n - done).min(page_rows);
            self.flush_deferred_value_skips()?;
            let Some(page) = self.page.as_mut() else {
                break;
            };
            let dense = match self.nullable {
                true => page.levels.count_max(k)?,
                false => k,
            };
            if dense > 0 {
                self.values.skip(&mut page.values, dense)?;
            }
            page.rows_left -= k;
            done += k;
            self.cursor_row += k as u64;
        }

        self.rows_left -= done as u64;
        Ok(done)
    }

    fn eval_nulls_rows(&mut self, n: usize, keep_nulls: bool) -> Result<Bitmap> {
        let n = n.min(usize::try_from(self.rows_left).unwrap_or(usize::MAX));
        let mut out = BitBufferBuilder::new(n);
        let mut done = 0usize;
        while done < n {
            if let Some(fp) = self.fast_page.as_mut() {
                if fp.rows_left() == 0 {
                    if let Some(FastPage::Header {
                        count_as_skipped: true,
                        ..
                    }) = self.fast_page.take()
                    {
                        self.pages.record_page_skipped();
                    }
                    continue;
                }
                match fp {
                    FastPage::Header {
                        header,
                        rows_consumed,
                        rows_left,
                        count_as_skipped,
                    } => {
                        if let Some(all_null) = constant_page_nullability(self.nullable, header) {
                            let bit = if all_null { keep_nulls } else { !keep_nulls };
                            let k = (n - done).min(*rows_left);
                            out.append_n(k, bit);
                            *rows_consumed += k;
                            *rows_left -= k;
                            done += k;
                            self.cursor_row += k as u64;
                            if *rows_left == 0 {
                                let record = *count_as_skipped;
                                self.fast_page = None;
                                if record {
                                    self.pages.record_page_skipped();
                                }
                            }
                            continue;
                        }
                        // Mixed-null page entered via a prior dict skip: promote
                        // to V2LevelsOnly (no value decompression) or full DataPage.
                        let Some(FastPage::Header {
                            header,
                            rows_consumed,
                            rows_left,
                            ..
                        }) = self.fast_page.take()
                        else {
                            unreachable!()
                        };
                        if let DataKind::V2 {
                            rep_levels_len,
                            def_levels_len,
                            ..
                        } = header.kind
                        {
                            self.load_v2_levels_only(
                                header,
                                rep_levels_len,
                                def_levels_len,
                                rows_consumed,
                            )?;
                        } else {
                            self.fast_page = Some(FastPage::Header {
                                header,
                                rows_consumed,
                                rows_left,
                                count_as_skipped: false,
                            });
                            self.materialize_fast_page()?;
                        }
                        continue;
                    }
                    FastPage::V2Levels {
                        levels,
                        rows_consumed,
                        rows_left,
                        ..
                    } => {
                        let k = (n - done).min(*rows_left);
                        if !self.nullable {
                            out.append_n(k, !keep_nulls);
                        } else {
                            append_null_eval(levels, k, keep_nulls, &mut self.scratch, &mut out)?;
                        }
                        *rows_consumed += k;
                        *rows_left -= k;
                        done += k;
                        self.cursor_row += k as u64;
                        if *rows_left == 0 {
                            self.fast_page = None;
                        }
                        continue;
                    }
                    FastPage::DictKeys {
                        levels,
                        indices,
                        rows_consumed,
                        rows_left,
                        values_consumed,
                        ..
                    } => {
                        let k = (n - done).min(*rows_left);
                        let valid = if !self.nullable {
                            out.append_n(k, !keep_nulls);
                            k
                        } else {
                            append_null_eval(levels, k, keep_nulls, &mut self.scratch, &mut out)?
                        };
                        if k < *rows_left && valid > 0 {
                            indices.skip(valid)?;
                        }
                        *rows_consumed += k;
                        *rows_left -= k;
                        *values_consumed += valid;
                        done += k;
                        self.cursor_row += k as u64;
                        if *rows_left == 0 {
                            self.fast_page = None;
                        }
                        continue;
                    }
                }
            }

            if let Some(page) = self.page.as_mut() {
                if page.rows_left == 0 {
                    self.page = None;
                    continue;
                }
                let k = (n - done).min(page.rows_left);
                let valid = if !self.nullable {
                    out.append_n(k, !keep_nulls);
                    k
                } else {
                    append_null_eval(&mut page.levels, k, keep_nulls, &mut self.scratch, &mut out)?
                };
                page.deferred_value_skips += valid;
                page.rows_left -= k;
                done += k;
                self.cursor_row += k as u64;
                if page.rows_left == 0 {
                    self.page = None;
                }
                continue;
            }

            let Some(header) = self.next_data_page()? else {
                break;
            };
            if let Some(loc) = header.location
                && loc.first_row_index != self.cursor_row
            {
                return Err(ParquetError::General(format!(
                    "sparse page {} starts at row {}, expected row {}",
                    loc.page_ordinal, loc.first_row_index, self.cursor_row
                )));
            }
            if header.rows == 0 {
                continue;
            }
            if let Some(all_null) = constant_page_nullability(self.nullable, &header) {
                let bit = if all_null { keep_nulls } else { !keep_nulls };
                if header.rows <= n - done {
                    out.append_n(header.rows, bit);
                    done += header.rows;
                    self.cursor_row += header.rows as u64;
                    self.pages.record_page_skipped();
                } else {
                    self.fast_page = Some(FastPage::Header {
                        rows_left: header.rows,
                        header,
                        rows_consumed: 0,
                        count_as_skipped: true,
                    });
                }
            } else if let DataKind::V2 {
                rep_levels_len,
                def_levels_len,
                ..
            } = header.kind
            {
                self.load_v2_levels_only(header, rep_levels_len, def_levels_len, 0)?;
            } else {
                self.load(&header)?;
            }
        }

        if done == 0 && n > 0 {
            return Err(ParquetError::General(format!(
                "column chunk read no row of the {} it has left",
                self.rows_left
            )));
        }
        self.rows_left -= done as u64;
        Ok(out.finish_bitmap())
    }
}

impl<F: ValueDecoder> FlatLeafDecode for FlatLeaf<F> {
    fn read(&mut self, n: usize) -> Result<IrColumn> {
        self.read_rows(n)
    }

    fn read_selected(
        &mut self,
        sel: &WindowSelection,
        data_type: &DataType,
    ) -> Result<(IrColumn, usize)> {
        self.read_selected_rows(sel, data_type)
    }

    fn skip(&mut self, n: usize) -> Result<usize> {
        self.skip_rows(n)
    }

    fn eval_nulls(&mut self, n: usize, keep_nulls: bool) -> Result<Bitmap> {
        self.eval_nulls_rows(n, keep_nulls)
    }

    fn eval_dict_filter(
        &mut self,
        n: usize,
        mode: DictEvalMode,
        key: &DictFilterKey,
        null_matches: bool,
        active_rows: usize,
        dict_budget_bytes: usize,
        eval: &mut dyn FnMut(&IrColumn) -> Result<Bitmap>,
    ) -> Result<DictFilterOutcome> {
        self.eval_dict_filter_rows(
            n,
            mode,
            key,
            null_matches,
            active_rows,
            dict_budget_bytes,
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
        if let Some(p) = &self.page {
            return Some(p.buffer.as_ptr() as usize);
        }
        match &self.fast_page {
            Some(FastPage::V2Levels { buffer, .. } | FastPage::DictKeys { buffer, .. }) => {
                Some(buffer.as_ptr() as usize)
            }
            _ => None,
        }
    }
}

/// The reader of a top-level flat leaf read as `Null`: it counts rows, and
/// decompresses and decodes nothing.
pub(super) struct NullFlatLeaf {
    pages: Pages,
    page_rows: usize,
    rows_left: u64,
    cursor_row: u64,
    stashed: Option<DataHeader>,
}

impl NullFlatLeaf {
    pub(super) fn new(pages: Pages, rows: u64) -> Self {
        Self {
            pages,
            page_rows: 0,
            rows_left: rows,
            cursor_row: 0,
            stashed: None,
        }
    }

    fn next_data_page(&mut self) -> Result<Option<DataHeader>> {
        if let Some(header) = self.stashed.take() {
            return Ok(Some(header));
        }
        while let Some(page) = self.pages.next()? {
            if let Page::Data(header) = page {
                return Ok(Some(header));
            }
        }
        Ok(None)
    }

    /// Advances by at most `n` rows. When `skipping` is true, data pages
    /// skipped whole without reading any of their rows are recorded in
    /// `pages_skipped`; normal reads and partial skips are not.
    fn advance(&mut self, n: usize, skipping: bool) -> Result<usize> {
        let n = n.min(usize::try_from(self.rows_left).unwrap_or(usize::MAX));
        let mut done = 0;
        while done < n {
            if self.page_rows == 0 {
                match self.next_data_page()? {
                    Some(header) => {
                        if let Some(loc) = header.location
                            && loc.first_row_index > self.cursor_row
                        {
                            if !skipping {
                                return Err(ParquetError::General(format!(
                                    "sparse page {} starts at row {}, expected row {}",
                                    loc.page_ordinal, loc.first_row_index, self.cursor_row
                                )));
                            }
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
                        if skipping && header.rows <= n - done {
                            done += header.rows;
                            self.cursor_row += header.rows as u64;
                            self.pages.record_page_skipped();
                        } else {
                            self.page_rows = header.rows;
                        }
                    }
                    None => {
                        if skipping && self.pages.is_sparse() {
                            let rem = n - done;
                            done += rem;
                            self.cursor_row += rem as u64;
                        }
                        break;
                    }
                }
                continue;
            }
            let k = (n - done).min(self.page_rows);
            self.page_rows -= k;
            done += k;
            self.cursor_row += k as u64;
        }
        self.rows_left -= done as u64;
        Ok(done)
    }
}

impl FlatLeafDecode for NullFlatLeaf {
    fn read(&mut self, n: usize) -> Result<IrColumn> {
        let rows = self.advance(n, false)?;
        Ok(IrColumn::new(ColumnData::Null, 0, rows, None)?)
    }

    fn read_selected(&mut self, sel: &WindowSelection, _: &DataType) -> Result<(IrColumn, usize)> {
        let consumed = self.advance(sel.len(), sel.is_empty())?;
        let selected = if consumed == sel.len() {
            sel.selected_count()
        } else {
            sel.slice(0, consumed).selected_count()
        };
        Ok((
            IrColumn::new(ColumnData::Null, 0, selected, None)?,
            consumed,
        ))
    }

    fn skip(&mut self, n: usize) -> Result<usize> {
        self.advance(n, true)
    }

    fn eval_nulls(&mut self, n: usize, keep_nulls: bool) -> Result<Bitmap> {
        let rows = self.advance(n, true)?;
        let mut out = BitBufferBuilder::new(rows);
        out.append_n(rows, keep_nulls);
        Ok(out.finish_bitmap())
    }

    fn eval_dict_filter(
        &mut self,
        _n: usize,
        _mode: DictEvalMode,
        _key: &DictFilterKey,
        _null_matches: bool,
        _active_rows: usize,
        _dict_budget_bytes: usize,
        _eval: &mut dyn FnMut(&IrColumn) -> Result<Bitmap>,
    ) -> Result<DictFilterOutcome> {
        Ok(DictFilterOutcome::Fallback)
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
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn null_flat_leaf_counts_only_whole_page_skips() {
        use bytes::Bytes;
        use par1_format::page_header::{DataPageV1Header, write_data_page_v1_header};

        let mut chunk_bytes = Vec::new();
        for _ in 0..3 {
            write_data_page_v1_header(
                &mut chunk_bytes,
                &DataPageV1Header {
                    uncompressed_size: 4,
                    compressed_size: 4,
                    crc: None,
                    num_values: 10,
                    encoding: Encoding::PLAIN,
                    def_level_encoding: Encoding::RLE,
                    rep_level_encoding: Encoding::RLE,
                    statistics: None,
                },
            )
            .unwrap();
            chunk_bytes.extend_from_slice(&[0u8; 4]);
        }
        let make = || {
            let pages = Pages::new(
                Bytes::from(chunk_bytes.clone()),
                4,
                30,
                None,
                1 << 20,
                false,
            );
            NullFlatLeaf::new(pages, 30)
        };

        // Full read: never increments `pages_skipped`.
        let mut full = make();
        assert_eq!(full.read(30).unwrap().len(), 30);
        assert_eq!(full.take_page_metrics(), PageMetrics::default());

        // Partial skip of first page (< 10 rows) then read: still 0 skipped pages.
        let mut partial = make();
        assert_eq!(partial.skip(5).unwrap(), 5);
        assert_eq!(partial.read(25).unwrap().len(), 25);
        assert_eq!(partial.take_page_metrics(), PageMetrics::default());

        // Skip 23 rows: skips pages 0 and 1 whole (2 skipped), partially skips page 2.
        let mut whole = make();
        assert_eq!(whole.skip(23).unwrap(), 23);
        let m = whole.take_page_metrics();
        assert_eq!((m.pages_decompressed, m.pages_skipped), (0, 2));
        assert_eq!(whole.read(7).unwrap().len(), 7);
        assert_eq!(whole.take_page_metrics(), PageMetrics::default());
    }
}
