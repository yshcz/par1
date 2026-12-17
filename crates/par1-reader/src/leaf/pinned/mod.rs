//! Safe page-decoder handles ([`DataPage`], [`DictKeysPage`], [`LevelsPage`],
//! [`OwnedLevels`]) pairing owned page buffers with lifetime-free decoder
//! states bound per batch or extent.

use bytes::Bytes;
use par1_format::errors::{ParquetError, Result};
use par1_format::types::Encoding;
use par1_ir::BitSlice;
use par1_ir::bitmap::BitBuilder;
use par1_kernel::levels::nested::{RepDecoder, RepState, RowSkip};
use par1_kernel::levels::{LevelDecoder, LevelState};
use par1_kernel::rle::HybridState;

use crate::leaf::sparse_dict::push_dict_key_slots;
use crate::page::{DataHeader, DataKind, PageBuffer, Pages, v2_levels};
use crate::selection::{MaskSlice, MaskSliceRuns};
use crate::value::bytes::Views;
use crate::value::bytes::plain_source::PlainSource;
use crate::value::dict_filter::{DictMaskCache, DictSelectCtl};
use crate::value::dict_scan::{DictMatchCtl, match_dict_extent};
use crate::value::extent::{PageExtent, checked_view_offset};
use crate::value::{
    Batch, BufMode, DecodeCtl, Dictionary, DynValueDecoder, ErasedValues, MaskedStep, PageCtl,
    PendingSparseDict, SelectCtl, Slots, ValueMask, known, rest,
};

/// A fully materialized data page inside `PageStage::Materialized`.
///
/// Stores the decompressed [`PageBuffer`] alongside lifetime-free level and
/// value decoder states that bind once per batch or extent call without
/// self-referential borrows. Page-level row progress (`total_rows`,
/// `rows_consumed`) lives on the enclosing `PageSlot`.
pub(crate) struct DataPage {
    buffer: PageBuffer,
    rep: Option<Box<RepState>>,
    /// Definition levels (zero decoder when `max_def == 0`).
    levels: LevelState,
    values: ErasedValues,
    values_start: usize,
    id: u64,
    /// Non-null values whose definition levels were consumed by nullability
    /// filtering without advancing `values`; flushed before any value read or
    /// discarded for free when the page ends.
    deferred_value_skips: usize,
}

impl DataPage {
    /// Materializes level and value decoder states from an already-decompressed
    /// `buffer`.
    #[inline]
    #[expect(
        clippy::too_many_arguments,
        reason = "materializes page decoders from a decompressed page buffer"
    )]
    pub(super) fn from_buffer(
        dictionary: &mut Dictionary,
        pages: &mut Pages,
        family: &mut dyn DynValueDecoder,
        header: &DataHeader,
        buffer: PageBuffer,
        (max_rep, max_def): (u8, u8),
        id: u64,
        check_row_start: bool,
    ) -> Result<Self> {
        let data = buffer.as_slice();
        let (rep, levels, values_start) = decode_rep_def_levels(
            header.kind,
            header.rows,
            data,
            max_rep,
            max_def,
            check_row_start,
        )?;
        let values =
            family.open_values(header.encoding, rest(data, values_start), dictionary, pages)?;
        Ok(Self {
            buffer,
            rep,
            levels,
            values,
            values_start,
            id,
            deferred_value_skips: 0,
        })
    }

    #[inline(always)]
    pub(crate) fn buffer(&self) -> &PageBuffer {
        &self.buffer
    }

    #[inline(always)]
    pub(crate) fn values_start(&self) -> usize {
        self.values_start
    }

    #[inline(always)]
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    #[inline(always)]
    pub(crate) fn deferred_value_skips(&self) -> usize {
        self.deferred_value_skips
    }

    #[inline(always)]
    pub(crate) fn add_deferred_value_skips(&mut self, count: usize) {
        self.deferred_value_skips += count;
    }

    #[inline(always)]
    pub(crate) fn set_deferred_value_skips(&mut self, count: usize) {
        self.deferred_value_skips = count;
    }

    /// Skips any non-null values deferred on this materialized page.
    #[inline]
    pub(crate) fn flush_skips(&mut self, values: &mut dyn DynValueDecoder) -> Result<()> {
        if self.deferred_value_skips > 0 {
            let skip = std::mem::take(&mut self.deferred_value_skips);
            self.skip_values(values, skip)?;
        }
        Ok(())
    }

    /// Whether `values_start..values_start + data_len` stays within
    /// [`MAX_VIEW_OFFSET`](crate::value::extent::MAX_VIEW_OFFSET).
    #[inline(always)]
    pub(crate) fn values_fit_view_offset(&self, data_len: usize) -> bool {
        checked_view_offset(self.values_start, data_len).is_some()
    }

    #[inline(always)]
    pub(crate) fn skip_levels(&mut self, n: usize) -> Result<()> {
        self.levels
            .with_decoder(self.buffer.as_slice(), |dec| dec.skip(n))
    }

    #[inline(always)]
    pub(crate) fn count_max_levels(&mut self, n: usize) -> Result<usize> {
        self.levels
            .with_decoder(self.buffer.as_slice(), |dec| dec.count_max(n))
    }

    #[inline(always)]
    pub(crate) fn decode_levels(&mut self, n: usize, out: &mut Vec<u8>) -> Result<()> {
        self.levels
            .with_decoder(self.buffer.as_slice(), |dec| dec.decode(n, out))
    }

    #[inline(always)]
    pub(crate) fn decode_validity(&mut self, n: usize, out: &mut BitBuilder) -> Result<usize> {
        self.levels
            .with_decoder(self.buffer.as_slice(), |dec| dec.decode_validity(n, out))
    }

    #[inline(always)]
    pub(crate) fn skip_max_level_runs(&mut self, limit: usize) -> Result<usize> {
        self.levels
            .with_decoder(self.buffer.as_slice(), |dec| dec.skip_max_runs(limit))
    }

    #[inline]
    pub(crate) fn skip_values(
        &mut self,
        values: &mut dyn DynValueDecoder,
        count: usize,
    ) -> Result<()> {
        let section = rest(self.buffer.as_slice(), self.values_start);
        values.skip(&mut self.values, section, count)
    }

    /// Advances definition levels by `rows` and skips the corresponding
    /// non-null values on `values`.
    #[inline]
    pub(crate) fn skip_rows(
        &mut self,
        nullable: bool,
        values: &mut dyn DynValueDecoder,
        rows: usize,
    ) -> Result<()> {
        let dense = if rows == 0 || !nullable {
            rows
        } else {
            self.count_max_levels(rows)?
        };
        if dense > 0 {
            self.skip_values(values, dense)?;
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn is_dict_encoded(&self, values: &dyn DynValueDecoder) -> bool {
        values.is_dictionary(&self.values)
    }

    #[inline]
    pub(crate) fn plain_len_and_pos(&self, values: &dyn DynValueDecoder) -> Option<(usize, usize)> {
        let pos = values.plain_pos(&self.values)?;
        Some((self.buffer.len().saturating_sub(self.values_start), pos))
    }

    #[inline]
    pub(crate) fn set_plain_pos(&mut self, values: &dyn DynValueDecoder, new_pos: usize) -> bool {
        values.set_plain_pos(&mut self.values, new_pos)
    }

    #[inline]
    pub(crate) fn decode_rep_def(
        &mut self,
        count: usize,
        rep_out: &mut Vec<u8>,
        def_out: &mut Vec<u8>,
    ) -> Result<()> {
        let buf = self.buffer.as_slice();
        self.rep
            .as_deref_mut()
            .expect("repeated page")
            .with_decoder(buf, |dec| dec.decode(count, rep_out))?;
        self.levels
            .with_decoder(buf, |dec| dec.decode(count, def_out))
    }

    #[inline]
    pub(crate) fn skip_rep_rows(
        &mut self,
        rows: usize,
        levels_left: usize,
        check_first: bool,
    ) -> Result<(RowSkip, usize)> {
        let buf = self.buffer.as_slice();
        let rep = self.rep.as_deref_mut().expect("repeated page");
        let levels = &mut self.levels;
        rep.with_decoder(buf, |rep_dec| {
            levels.with_decoder(buf, |def_dec| {
                skip_rep_def_rows(rep_dec, def_dec, rows, levels_left, check_first)
            })
        })
    }

    /// Reads up to `want` contiguous rows directly from this materialized page,
    /// returning how many rows were read (fewer only on offset overflow or
    /// batch byte cap) and advancing `rows_consumed`.
    #[inline]
    #[expect(
        clippy::too_many_arguments,
        reason = "hot flat-page read reusing caller scratch and batch buffers"
    )]
    pub(crate) fn read_rows(
        &mut self,
        decoder: &mut dyn DynValueDecoder,
        scratch: &mut BitBuilder,
        batch: &mut Batch,
        nullable: bool,
        total_rows: usize,
        rows_consumed: &mut usize,
        want: usize,
        buf_mode: BufMode,
    ) -> Result<usize> {
        let rows_left = total_rows - *rows_consumed;
        if !nullable {
            let ctl = PageCtl::new(
                &self.buffer,
                self.values_start,
                self.id,
                rows_left,
                buf_mode,
            );
            let t = decoder.dense(&mut self.values, &ctl, want)?;
            *rows_consumed += t;
            batch.valid(t);
            return Ok(t);
        }

        let (m, t) = self.read_dense_max_run(decoder, rows_left, buf_mode, want)?;
        let mut done = 0;
        if m > 0 {
            *rows_consumed += t;
            batch.valid(t);
            done = t;
            if t < m {
                return Ok(done);
            }
        }

        let tail = want - m;
        if tail == 0 {
            return Ok(done);
        }

        let (rows, nulls) = self.read_nullable_tail(
            decoder,
            scratch,
            total_rows - *rows_consumed,
            buf_mode,
            tail,
        )?;
        let valid = tail - nulls;
        if nulls == 0 {
            batch.valid(rows);
        } else if valid == 0 {
            batch.null(rows);
        } else {
            batch.mask(scratch.as_mask().window(0, rows)?);
        }
        *rows_consumed += rows;
        debug_assert!(*rows_consumed <= total_rows);
        Ok(done + rows)
    }

    /// Consumes a leading all-valid run up to `want` rows, rolling back
    /// `levels` to the exact short-read count if `decoder.dense` stops early.
    #[inline(always)]
    fn read_dense_max_run(
        &mut self,
        decoder: &mut dyn DynValueDecoder,
        rows_left: usize,
        buf_mode: BufMode,
        want: usize,
    ) -> Result<(usize, usize)> {
        let buf = self.buffer.as_slice();
        let saved = self.levels.clone();
        let m = self
            .levels
            .with_decoder(buf, |dec| dec.skip_max_runs(want))?;
        if m == 0 {
            return Ok((0, 0));
        }
        let ctl = PageCtl::new(
            &self.buffer,
            self.values_start,
            self.id,
            rows_left,
            buf_mode,
        );
        let t = decoder.dense(&mut self.values, &ctl, m)?;
        if t < m {
            self.levels = saved;
            self.levels.with_decoder(buf, |dec| dec.skip(t))?;
        }
        Ok((m, t))
    }

    /// Decodes `tail` nullable rows into `scratch` and `decoder`, rolling back
    /// `levels` on a short read and returning `(rows_emitted, nulls)`.
    #[inline(always)]
    fn read_nullable_tail(
        &mut self,
        decoder: &mut dyn DynValueDecoder,
        scratch: &mut BitBuilder,
        rows_left: usize,
        buf_mode: BufMode,
        tail: usize,
    ) -> Result<(usize, usize)> {
        let buf = self.buffer.as_slice();
        let ctl = PageCtl::new(
            &self.buffer,
            self.values_start,
            self.id,
            rows_left,
            buf_mode,
        );
        let saved = self.levels.clone();
        scratch.truncate(0);
        let nulls = self
            .levels
            .with_decoder(buf, |dec| dec.decode_validity(tail, scratch))?;
        let valid = tail - nulls;
        let rows = if nulls == 0 {
            decoder.dense(&mut self.values, &ctl, tail)?
        } else if valid == 0 {
            decoder.nulls(tail)?;
            tail
        } else {
            let slots = Slots::new(scratch.as_mask());
            decoder.spaced(&mut self.values, &ctl, &slots)?
        };
        if rows < tail {
            self.levels = saved;
            self.levels.with_decoder(buf, |dec| dec.skip(rows))?;
        }
        Ok((rows, nulls))
    }

    /// Runs clustered run decoding when all `span` rows are valid (returning
    /// `Ok(None)` without mutating `levels` when nulls are present).
    #[inline(always)]
    #[expect(
        clippy::too_many_arguments,
        reason = "in-page all-valid clustered decode with level rollback on short read"
    )]
    fn read_clustered_all_valid(
        &mut self,
        decoder: &mut dyn DynValueDecoder,
        batch: &mut Batch,
        nullable: bool,
        total_rows: usize,
        rows_consumed: &mut usize,
        span: usize,
        runs: MaskSliceRuns<'_>,
        pack_mode: BufMode,
    ) -> Result<Option<(usize, bool)>> {
        let buf = self.buffer.as_slice();
        let saved_levels = if !nullable {
            None
        } else {
            let saved = self.levels.clone();
            if self
                .levels
                .with_decoder(buf, |dec| dec.skip_max_runs(span))?
                == span
            {
                Some(saved)
            } else {
                self.levels = saved;
                return Ok(None);
            }
        };
        let section = rest(buf, self.values_start);
        let mut pos = 0usize;
        let mut short_read = false;
        let mut ctx = PageCtl::new(
            &self.buffer,
            self.values_start,
            self.id,
            total_rows - *rows_consumed,
            pack_mode,
        );
        for run in runs {
            if run.start > pos {
                let gap = run.start - pos;
                decoder.skip(&mut self.values, section, gap)?;
                *rows_consumed += gap;
                pos = run.start;
            }
            let run_len = run.end - run.start;
            ctx.set_rows_left(total_rows - *rows_consumed);
            let got = decoder.dense(&mut self.values, &ctx, run_len)?;
            *rows_consumed += got;
            batch.valid(got);
            pos += got;
            if got < run_len {
                short_read = true;
                break;
            }
        }
        if !short_read && pos < span {
            let trail = span - pos;
            if trail < total_rows - *rows_consumed {
                decoder.skip(&mut self.values, section, trail)?;
            }
            *rows_consumed += trail;
            pos = span;
        }
        if short_read && let Some(mut saved) = saved_levels {
            if pos > 0 {
                saved.with_decoder(buf, |dec| dec.skip(pos))?;
            }
            self.levels = saved;
        }
        Ok(Some((pos, short_read)))
    }

    /// Decodes selected clustered runs (`avg_run >= 32`) directly against this
    /// materialized page. Returns `(consumed_in_page, short_read)`.
    #[inline]
    #[expect(
        clippy::too_many_arguments,
        reason = "in-page clustered decode helper reusing caller scratch"
    )]
    pub(crate) fn read_clustered(
        &mut self,
        decoder: &mut dyn DynValueDecoder,
        scratch: &mut BitBuilder,
        batch: &mut Batch,
        nullable: bool,
        total_rows: usize,
        rows_consumed: &mut usize,
        span: usize,
        runs: MaskSliceRuns<'_>,
        pack_mode: BufMode,
    ) -> Result<(usize, bool)> {
        if let Some(res) = self.read_clustered_all_valid(
            decoder,
            batch,
            nullable,
            total_rows,
            rows_consumed,
            span,
            runs.clone(),
            pack_mode,
        )? {
            debug_assert!(*rows_consumed <= total_rows);
            return Ok(res);
        }

        let mut pos = 0usize;
        let mut short_read = false;
        for run in runs {
            if run.start > pos {
                let gap = run.start - pos;
                self.skip_rows(true, decoder, gap)?;
                *rows_consumed += gap;
                pos = run.start;
            }
            let run_len = run.end - run.start;
            let got = self.read_rows(
                decoder,
                scratch,
                batch,
                true,
                total_rows,
                rows_consumed,
                run_len,
                pack_mode,
            )?;
            pos += got;
            if got < run_len {
                short_read = true;
                break;
            }
        }
        if !short_read && pos < span {
            let trail = span - pos;
            if trail < total_rows - *rows_consumed {
                self.skip_rows(true, decoder, trail)?;
            }
            *rows_consumed += trail;
            pos = span;
        }
        Ok((pos, short_read))
    }

    /// Dispatches scattered selective decoding directly against this
    /// materialized page without exposing decoder handles.
    #[inline]
    #[expect(
        clippy::too_many_arguments,
        reason = "forwards caller scratch buffers into DynValueDecoder::select_page"
    )]
    pub(crate) fn select_page(
        &mut self,
        decoder: &mut dyn DynValueDecoder,
        nullable: bool,
        rows_left: usize,
        buf_mode: BufMode,
        sel: &MaskSlice<'_>,
        scratch: &mut BitBuilder,
        scratch_keys: &mut Vec<u32>,
        batch: &mut Batch,
    ) -> Result<MaskedStep> {
        let page_ctx = PageCtl::new(
            &self.buffer,
            self.values_start,
            self.id,
            rows_left,
            buf_mode,
        );
        let values = &mut self.values;
        self.levels.with_decoder(self.buffer.as_slice(), |levels| {
            let mut select_ctx = SelectCtl {
                nullable,
                levels,
                page: &page_ctx,
                sel,
                scratch,
                scratch_keys,
                batch,
            };
            decoder.select_page(values, &mut select_ctx)
        })
    }

    /// Emits `slots` values (`valid > 0`) from this materialized page via
    /// `dense` (when `valid == slots`) or `spaced`, returning slots emitted.
    #[inline]
    pub(crate) fn emit_values(
        &mut self,
        family: &mut dyn DynValueDecoder,
        rows_left: usize,
        buf_mode: BufMode,
        slots: usize,
        valid: usize,
        scratch_mask: Option<BitSlice<'_>>,
    ) -> Result<usize> {
        let ctl = PageCtl::new(
            &self.buffer,
            self.values_start,
            self.id,
            rows_left,
            buf_mode,
        );
        if valid == slots {
            family.dense(&mut self.values, &ctl, slots)
        } else {
            let bits = Slots::new(scratch_mask.expect("mixed slot validity mask"));
            debug_assert_eq!(bits.len(), slots);
            debug_assert_eq!(bits.valid(), valid);
            family.spaced(&mut self.values, &ctl, &bits)
        }
    }

    /// Dispatches masked value decoding on this materialized page, returning
    /// the resulting [`MaskedStep`] (or `Ok(MaskedStep::Done(taken))` when
    /// `sel_vals == total_vals` and short-read occurs, checked by caller).
    #[inline]
    #[expect(
        clippy::too_many_arguments,
        reason = "forwards masked slot slice directly into value decoder"
    )]
    pub(crate) fn decode_masked_values(
        &mut self,
        family: &mut dyn DynValueDecoder,
        rows_left: usize,
        buf_mode: BufMode,
        mask: &ValueMask<'_>,
        total_slots: usize,
        scratch_keys: &mut Vec<u32>,
        batch: &mut Batch,
    ) -> Result<MaskedStep> {
        let total_vals = mask.vals.len();
        let sel_vals = mask.vals.selected();
        if sel_vals == 0 {
            if total_vals > 0 {
                self.skip_values(family, total_vals)?;
            }
            family.nulls(total_slots)?;
            batch.null(total_slots);
            return Ok(MaskedStep::Done(0));
        }
        let page_ctl = PageCtl::new(
            &self.buffer,
            self.values_start,
            self.id,
            rows_left,
            buf_mode,
        );
        if sel_vals == total_vals {
            let taken = match &mask.slots {
                None => {
                    let t = family.dense(&mut self.values, &page_ctl, total_slots)?;
                    if t == total_slots {
                        batch.valid(total_slots);
                    }
                    t
                }
                Some(slots) => {
                    let t = family.spaced(&mut self.values, &page_ctl, slots)?;
                    if t == total_slots {
                        batch.mask(slots.mask());
                    }
                    t
                }
            };
            return Ok(MaskedStep::Done(if taken < total_slots {
                0
            } else {
                sel_vals
            }));
        }
        let mut ctl = DecodeCtl {
            page: &page_ctl,
            scratch_keys,
            batch,
        };
        family.decode_masked(&mut self.values, mask, &mut ctl)
    }

    /// Runs fused dictionary predicate selection on this materialized page,
    /// returning `Ok(false)` when the page is not dictionary-encoded or the
    /// decoder declines fused selection.
    #[inline]
    #[expect(
        clippy::too_many_arguments,
        reason = "forwards caller scratch buffers into fused dictionary predicate selection"
    )]
    pub(crate) fn select_matching_dict_page(
        &mut self,
        values: &mut dyn DynValueDecoder,
        nullable: bool,
        rows: usize,
        cache: &DictMaskCache,
        scratch_validity: &mut BitBuilder,
        scratch_keys: &mut Vec<u32>,
        out_mask: &mut BitBuilder,
        batch: &mut Batch,
    ) -> Result<bool> {
        if !self.is_dict_encoded(values) {
            return Ok(false);
        }
        self.flush_skips(values)?;
        let buf = self.buffer.as_slice();
        let section = rest(buf, self.values_start);
        let page_values = &mut self.values;
        self.levels.with_decoder(buf, |levels| {
            let mut ctx = DictSelectCtl {
                nullable,
                levels,
                rows,
                cache,
                scratch_validity,
                scratch_keys,
                out_mask,
                batch,
            };
            values.select_matching_dict_page(page_values, section, &mut ctx)
        })
    }

    /// Evaluates a dictionary filter extent against this materialized page,
    /// returning `Ok(false)` if this page is not dictionary-encoded.
    #[inline]
    pub(crate) fn match_dict_extent(
        &mut self,
        decoder: &mut dyn DynValueDecoder,
        demand: PageExtent<'_>,
        peek: bool,
        ctl: &mut DictMatchCtl<'_>,
    ) -> Result<bool> {
        if !self.is_dict_encoded(decoder) {
            return Ok(false);
        }
        self.flush_skips(decoder)?;
        let buf = self.buffer.as_slice();
        let section = rest(buf, self.values_start);
        let page_values = &mut self.values;
        let matched = self.levels.with_decoder(buf, |levels| {
            decoder.match_dict_page(page_values, section, levels, demand, peek, ctl)
        })?;
        Ok(matched.is_some())
    }
}

/// Data Page v2 whose uncompressed definition levels were opened without
/// decompressing its value payload.
pub(crate) struct LevelsPage {
    pub(crate) header: DataHeader,
    buffer: PageBuffer,
    levels: LevelState,
}

impl LevelsPage {
    /// Opens a Data Page v2's uncompressed definition levels without
    /// decompressing its value payload.
    #[inline]
    pub(super) fn open_v2(
        header: DataHeader,
        buffer: PageBuffer,
        rep_levels_len: usize,
        def_levels_len: usize,
        max_def: u8,
        rows_consumed: usize,
    ) -> Result<Self> {
        let data = buffer.as_slice();
        let (_, _, end) = v2_levels(data, rep_levels_len, def_levels_len)?;
        let mut levels = LevelState::rle_range(data, rep_levels_len..end, max_def)?;
        if rows_consumed > 0 && max_def > 0 {
            levels.with_decoder(data, |dec| dec.skip(rows_consumed))?;
        }
        Ok(Self {
            header,
            buffer,
            levels,
        })
    }

    #[inline(always)]
    pub(crate) fn skip_levels(&mut self, n: usize) -> Result<()> {
        self.levels
            .with_decoder(self.buffer.as_slice(), |dec| dec.skip(n))
    }

    #[inline(always)]
    pub(crate) fn count_max_levels(&mut self, n: usize) -> Result<usize> {
        self.levels
            .with_decoder(self.buffer.as_slice(), |dec| dec.count_max(n))
    }

    #[inline(always)]
    pub(crate) fn decode_levels(&mut self, n: usize, out: &mut Vec<u8>) -> Result<()> {
        self.levels
            .with_decoder(self.buffer.as_slice(), |dec| dec.decode(n, out))
    }

    #[inline(always)]
    pub(crate) fn decode_validity(&mut self, n: usize, out: &mut BitBuilder) -> Result<usize> {
        self.levels
            .with_decoder(self.buffer.as_slice(), |dec| dec.decode_validity(n, out))
    }

    #[inline(always)]
    pub(crate) fn skip_max_level_runs(&mut self, limit: usize) -> Result<usize> {
        self.levels
            .with_decoder(self.buffer.as_slice(), |dec| dec.skip_max_runs(limit))
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn buffer_address(&self) -> usize {
        self.buffer.as_ptr() as usize
    }
}

/// Dictionary-encoded page with levels and index stream opened, without
/// decoding the value decoder's dictionary.
pub(crate) struct DictKeysPage {
    pub(crate) header: DataHeader,
    buffer: PageBuffer,
    rep: Option<Box<RepState>>,
    levels: LevelState,
    indices: HybridState,
    values_consumed: usize,
    values_start: usize,
    dict_len: u32,
}

impl DictKeysPage {
    /// Opens repetition levels, definition levels, and the dictionary index
    /// stream from `buffer`.
    #[inline]
    pub(super) fn from_buffer(
        header: DataHeader,
        buffer: PageBuffer,
        max_rep: u8,
        max_def: u8,
        rows_consumed: usize,
        dict_len: u32,
        check_row_start: bool,
    ) -> Result<Self> {
        let data = buffer.as_slice();
        let (rep, mut levels, values_start) = decode_rep_def_levels(
            header.kind,
            header.rows,
            data,
            max_rep,
            max_def,
            check_row_start,
        )?;
        let section = rest(data, values_start);
        let mut indices = HybridState::dictionary_indices(section)?;
        let values_consumed = if rows_consumed > 0 {
            let dense = if max_def > 0 {
                levels.with_decoder(data, |dec| dec.count_max(rows_consumed))?
            } else {
                rows_consumed
            };
            if dense > 0 {
                indices.with_decoder(section, |dec| dec.skip(dense))?;
            }
            dense
        } else {
            0
        };
        Ok(Self {
            header,
            buffer,
            rep,
            levels,
            indices,
            values_consumed,
            values_start,
            dict_len,
        })
    }

    /// Transitions a dictionary-keys-only page into `(total_rows, DataPage)`
    /// backed by the same [`PageBuffer`].
    #[inline]
    pub(super) fn into_data_page(
        self,
        dictionary: &mut Dictionary,
        pages: &mut Pages,
        family: &mut dyn DynValueDecoder,
        id: u64,
    ) -> Result<(usize, DataPage)> {
        let Self {
            header,
            buffer,
            rep,
            levels,
            indices,
            values_consumed,
            values_start,
            ..
        } = self;
        let section = rest(buffer.as_slice(), values_start);
        let mut values = family.open_values(header.encoding, section, dictionary, pages)?;
        if !family.replace_dictionary_indices(&mut values, indices) && values_consumed > 0 {
            family.skip(&mut values, section, values_consumed)?;
        }
        Ok((
            header.rows,
            DataPage {
                buffer,
                rep,
                levels,
                values,
                values_start,
                id,
                deferred_value_skips: 0,
            },
        ))
    }

    /// Skips `count` dictionary indices and updates `values_consumed` together.
    #[inline(always)]
    pub(crate) fn skip_values(&mut self, count: usize) -> Result<()> {
        let section = rest(self.buffer.as_slice(), self.values_start);
        self.indices.with_decoder(section, |dec| dec.skip(count))?;
        self.values_consumed += count;
        Ok(())
    }

    #[inline(always)]
    pub(crate) fn count_max_levels(&mut self, n: usize) -> Result<usize> {
        self.levels
            .with_decoder(self.buffer.as_slice(), |dec| dec.count_max(n))
    }

    #[inline(always)]
    pub(crate) fn decode_levels(&mut self, n: usize, out: &mut Vec<u8>) -> Result<()> {
        self.levels
            .with_decoder(self.buffer.as_slice(), |dec| dec.decode(n, out))
    }

    #[inline(always)]
    pub(crate) fn decode_validity(&mut self, n: usize, out: &mut BitBuilder) -> Result<usize> {
        self.levels
            .with_decoder(self.buffer.as_slice(), |dec| dec.decode_validity(n, out))
    }

    #[inline(always)]
    pub(crate) fn skip_max_level_runs(&mut self, limit: usize) -> Result<usize> {
        self.levels
            .with_decoder(self.buffer.as_slice(), |dec| dec.skip_max_runs(limit))
    }

    /// Skips `gap` rows across definition levels and dictionary indices.
    #[inline]
    pub(crate) fn skip_gap(&mut self, gap: usize, nullable: bool) -> Result<()> {
        let dense = if nullable {
            self.count_max_levels(gap)?
        } else {
            gap
        };
        if dense > 0 {
            self.skip_values(dense)?;
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn decode_rep_def(
        &mut self,
        count: usize,
        rep_out: &mut Vec<u8>,
        def_out: &mut Vec<u8>,
    ) -> Result<()> {
        let buf = self.buffer.as_slice();
        self.rep
            .as_deref_mut()
            .expect("repeated page")
            .with_decoder(buf, |dec| dec.decode(count, rep_out))?;
        self.levels
            .with_decoder(buf, |dec| dec.decode(count, def_out))
    }

    #[inline]
    pub(crate) fn skip_rep_rows(
        &mut self,
        rows: usize,
        levels_left: usize,
        check_first: bool,
    ) -> Result<(RowSkip, usize)> {
        let buf = self.buffer.as_slice();
        let rep = self.rep.as_deref_mut().expect("repeated page");
        let levels = &mut self.levels;
        rep.with_decoder(buf, |rep_dec| {
            levels.with_decoder(buf, |def_dec| {
                skip_rep_def_rows(rep_dec, def_dec, rows, levels_left, check_first)
            })
        })
    }

    /// Decodes `valid` checked dictionary indices for `slots` output slots into
    /// `pending` and advances `values_consumed`.
    #[inline]
    pub(crate) fn push_key_slots(
        &mut self,
        slots: usize,
        valid: usize,
        validity_mask: Option<BitSlice<'_>>,
        pending: &mut PendingSparseDict,
    ) -> Result<()> {
        let section = rest(self.buffer.as_slice(), self.values_start);
        let dict_len = self.dict_len;
        let consumed = self.indices.with_decoder(section, |indices| {
            push_dict_key_slots(indices, dict_len, slots, valid, validity_mask, pending)
        })?;
        self.values_consumed += consumed;
        Ok(())
    }

    /// Collects a required contiguous run of `run_len` dictionary keys into
    /// `pending`.
    #[inline]
    pub(crate) fn collect_required_run(
        &mut self,
        run_len: usize,
        bound: u32,
        pending: &mut PendingSparseDict,
    ) -> Result<()> {
        let section = rest(self.buffer.as_slice(), self.values_start);
        let consumed = self.indices.with_decoder(section, |indices| {
            push_dict_key_slots(indices, bound, run_len, run_len, None, pending)
        })?;
        self.values_consumed += consumed;
        Ok(())
    }

    /// Collects a nullable contiguous run of `run_len` dictionary keys into
    /// `pending`, decoding definition levels into `scratch` as needed.
    #[inline]
    pub(crate) fn collect_nullable_run(
        &mut self,
        run_len: usize,
        bound: u32,
        scratch: &mut BitBuilder,
        pending: &mut PendingSparseDict,
    ) -> Result<()> {
        let buf = self.buffer.as_slice();
        let section = rest(buf, self.values_start);
        let (k, rem, nulls) = self.levels.with_decoder(buf, |levels| -> Result<_> {
            let k = levels.skip_max_runs(run_len)?;
            let rem = run_len - k;
            let nulls = if rem > 0 {
                scratch.truncate(0);
                levels.decode_validity(rem, scratch)?
            } else {
                0
            };
            Ok((k, rem, nulls))
        })?;
        let consumed = self
            .indices
            .with_decoder(section, |indices| -> Result<usize> {
                let mut total = 0usize;
                if k > 0 {
                    total += push_dict_key_slots(indices, bound, k, k, None, pending)?;
                }
                if rem > 0 {
                    total += push_dict_key_slots(
                        indices,
                        bound,
                        rem,
                        rem - nulls,
                        (nulls > 0 && nulls < rem).then(|| scratch.as_mask()),
                        pending,
                    )?;
                }
                Ok(total)
            })?;
        self.values_consumed += consumed;
        Ok(())
    }

    /// Decodes selected runs of `mask` from the dictionary index stream into
    /// `pending`, skipping unselected gaps and advancing `values_consumed`.
    #[inline]
    pub(crate) fn decode_masked_keys(
        &mut self,
        mask: &ValueMask<'_>,
        total_slots: usize,
        pending: &mut PendingSparseDict,
    ) -> Result<()> {
        let total_vals = mask.vals.len();
        let sel_vals = mask.vals.selected();
        if sel_vals == 0 {
            if total_vals > 0 {
                self.skip_values(total_vals)?;
            }
            pending.push_nulls(total_slots);
            return Ok(());
        }
        let dict_len = self.dict_len;
        let section = rest(self.buffer.as_slice(), self.values_start);
        let values_consumed = &mut self.values_consumed;
        self.indices
            .with_decoder(section, |indices| -> Result<()> {
                let mut pos = 0usize;
                for run in mask.vals.runs_in(0, total_vals) {
                    if run.start > pos {
                        let gap = run.start - pos;
                        indices.skip(gap)?;
                        *values_consumed += gap;
                    }
                    let run_len = run.end - run.start;
                    indices.decode_checked(run_len, dict_len, &mut pending.keys)?;
                    *values_consumed += run_len;
                    pos = run.end;
                }
                if pos < total_vals {
                    let trail = total_vals - pos;
                    indices.skip(trail)?;
                    *values_consumed += trail;
                }
                Ok(())
            })?;
        match &mask.slots {
            None => pending.push_valid(total_slots),
            Some(slots) => pending.push_mask(slots.mask()),
        }
        Ok(())
    }

    /// Evaluates a dictionary filter extent against this page's levels and
    /// index stream, advancing `values_consumed` when not peeking.
    #[inline]
    pub(crate) fn match_dict_extent(
        &mut self,
        demand: PageExtent<'_>,
        peek: bool,
        ctl: &mut DictMatchCtl<'_>,
    ) -> Result<()> {
        let buf = self.buffer.as_slice();
        let section = rest(buf, self.values_start);
        let levels = &mut self.levels;
        let indices = &mut self.indices;
        let consumed = levels.with_decoder(buf, |level_dec| {
            indices.with_decoder(section, |index_dec| {
                match_dict_extent(level_dec, index_dec, demand, peek, ctl)
            })
        })?;
        self.values_consumed += consumed;
        Ok(())
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn buffer_address(&self) -> usize {
        self.buffer.as_ptr() as usize
    }
}

/// Definition-level state paired with its owning immutable [`Bytes`] storage
/// inside `PageStage::Decompressing`.
pub(crate) struct OwnedLevels {
    bytes: Bytes,
    levels: LevelState,
}

impl OwnedLevels {
    #[inline]
    pub(in crate::leaf) fn empty(num_values: usize) -> Result<Self> {
        let (levels, _) = LevelState::v1(Encoding::RLE, &[], 0, num_values)?;
        Ok(Self {
            bytes: Bytes::new(),
            levels,
        })
    }

    #[inline]
    pub(in crate::leaf) fn from_v1(
        bytes: Bytes,
        encoding: Encoding,
        max_def: u8,
        num_values: usize,
    ) -> Result<(Self, usize)> {
        let (levels, values_start) = LevelState::v1(encoding, &bytes, max_def, num_values)?;
        Ok((Self { bytes, levels }, values_start))
    }

    #[inline]
    pub(in crate::leaf) fn from_v2(
        bytes: Bytes,
        rep_levels_len: usize,
        def_levels_len: usize,
        max_def: u8,
        total_size: usize,
    ) -> Result<(Self, usize)> {
        let (_, _, end) = v2_levels(&bytes, rep_levels_len, def_levels_len)?;
        if end > total_size {
            return Err(ParquetError::eof_fmt(format_args!(
                "levels of {rep_levels_len} and {def_levels_len} bytes overrun a page of {total_size} bytes"
            )));
        }
        let levels = LevelState::rle_range(&bytes, rep_levels_len..end, max_def)?;
        Ok((Self { bytes, levels }, end))
    }

    #[inline(always)]
    pub(crate) fn count_max(&mut self, n: usize) -> Result<usize> {
        self.levels
            .with_decoder(&self.bytes, |dec| dec.count_max(n))
    }

    #[inline(always)]
    pub(crate) fn count_valid(&mut self, nullable: bool, rows: usize) -> Result<usize> {
        if rows == 0 || !nullable {
            return Ok(rows);
        }
        self.count_max(rows)
    }

    #[inline(always)]
    pub(crate) fn decode(&mut self, n: usize, out: &mut Vec<u8>) -> Result<()> {
        self.levels
            .with_decoder(&self.bytes, |dec| dec.decode(n, out))
    }

    #[inline(always)]
    pub(crate) fn decode_validity(&mut self, n: usize, out: &mut BitBuilder) -> Result<usize> {
        self.levels
            .with_decoder(&self.bytes, |dec| dec.decode_validity(n, out))
    }

    #[inline(always)]
    pub(crate) fn skip_max_runs(&mut self, limit: usize) -> Result<usize> {
        self.levels
            .with_decoder(&self.bytes, |dec| dec.skip_max_runs(limit))
    }

    /// Runs `DirectPack` selective decoding against `source` using these
    /// definition levels bound once for the entire selection window.
    #[inline]
    #[expect(
        clippy::too_many_arguments,
        reason = "forwards level decoder into DirectPack streaming selection"
    )]
    pub(crate) fn select_plain_views_direct_pack<S: PlainSource>(
        &mut self,
        nullable: bool,
        source: &mut S,
        pos: &mut usize,
        sel: &MaskSlice<'_>,
        scratch: &mut BitBuilder,
        batch: &mut Batch,
        views: &mut Views,
        est: usize,
    ) -> Result<usize> {
        self.levels.with_decoder(&self.bytes, |levels| {
            views.select_plain_direct_pack_from(
                nullable, levels, source, pos, sel, scratch, batch, est,
            )
        })
    }
}

#[inline]
fn skip_rep_def_rows(
    rep_dec: &mut RepDecoder<'_>,
    def_dec: &mut LevelDecoder<'_>,
    rows: usize,
    levels_left: usize,
    check_first: bool,
) -> Result<(RowSkip, usize)> {
    if check_first {
        let mut first = Vec::new();
        rep_dec.clone().decode(1, &mut first)?;
        if let Some(&r) = first.first().filter(|&&r| r != 0) {
            return Err(not_a_row_start(r));
        }
    }
    let skip = rep_dec.skip_rows(rows, levels_left)?;
    let values_to_skip = if skip.levels < levels_left {
        def_dec.count_max(skip.levels)?
    } else {
        0
    };
    Ok((skip, values_to_skip))
}

/// Parses optional repetition levels, definition levels, and the value-section
/// byte offset from a decompressed data page body.
#[inline(always)]
fn decode_rep_def_levels(
    kind: DataKind,
    rows: usize,
    data: &[u8],
    max_rep: u8,
    max_def: u8,
    check_row_start: bool,
) -> Result<(Option<Box<RepState>>, LevelState, usize)> {
    if max_rep == 0 {
        let (def, start) = decode_page_levels_kind(kind, data, max_def)?;
        return Ok((None, def, start));
    }
    let level_enc = |max: u8, code| match max {
        0 => Ok(Encoding::RLE),
        _ => known(code),
    };
    let (rep, def, start) = match kind {
        DataKind::V1 {
            num_values,
            def_level_encoding,
            rep_level_encoding,
        } => {
            let n = num_values as usize;
            let (rep, rep_end) =
                RepState::v1_at(level_enc(max_rep, rep_level_encoding)?, data, 0, max_rep, n)?;
            let (def, def_end) = LevelState::v1_at(
                level_enc(max_def, def_level_encoding)?,
                data,
                rep_end,
                max_def,
                n,
            )?;
            (rep, def, def_end)
        }
        DataKind::V2 {
            rep_levels_len,
            def_levels_len,
            ..
        } => {
            let (_, _, end) = v2_levels(data, rep_levels_len, def_levels_len)?;
            (
                RepState::rle_range(data, 0..rep_levels_len, max_rep)?,
                LevelState::rle_range(data, rep_levels_len..end, max_def)?,
                end,
            )
        }
    };
    // Every indexed/sparse or Data Page v2 page of a repeated column must begin
    // at a row boundary (`rep[0] == 0`); reject mid-list continuation pages
    // before corrupting list offsets.
    if check_row_start && rows > 0 {
        let mut first = Vec::with_capacity(1);
        rep.bind(data).decode(1, &mut first)?;
        if let Some(&r) = first.first().filter(|&&r| r != 0) {
            return Err(not_a_row_start(r));
        }
    }
    Ok((Some(Box::new(rep)), def, start))
}

#[inline]
fn decode_page_levels_kind(
    kind: DataKind,
    data: &[u8],
    max_def: u8,
) -> Result<(LevelState, usize)> {
    match kind {
        DataKind::V1 {
            num_values,
            def_level_encoding,
            ..
        } => {
            let level_encoding = match max_def {
                0 => Encoding::RLE,
                _ => known(def_level_encoding)?,
            };
            LevelState::v1(level_encoding, data, max_def, num_values as usize)
        }
        DataKind::V2 {
            rep_levels_len,
            def_levels_len,
            ..
        } => {
            let (_, _, end) = v2_levels(data, rep_levels_len, def_levels_len)?;
            Ok((
                LevelState::rle_range(data, rep_levels_len..end, max_def)?,
                end,
            ))
        }
    }
}

/// Error for a column chunk whose first level continues a row.
#[cold]
pub(crate) fn not_a_row_start(rep: u8) -> ParquetError {
    ParquetError::general_fmt(format_args!(
        "the first level of a column chunk has repetition level {rep}, not 0: it starts no row"
    ))
}
