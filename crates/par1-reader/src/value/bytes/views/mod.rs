//! Arrow view-encoded byte-array decoder ([`Views`]) for `Utf8View` and
//! `BinaryView`.
//!
//! [`Views`] sits cleanly above [`ViewBuf`](super::view_buf::ViewBuf), which
//! owns the raw `Vec<u128>` descriptors, backing-buffer table, `DirectPack`
//! arena, and `finish_ir` (`Utf8Views::new_unchecked` /
//! `BinaryViews::new_unchecked`). This module handles dictionary construction,
//! retention policy, compaction policy, `Utf8Policy::Replace` fallback, and
//! scan orchestration using only [`ViewBuf`]'s safe, invariant-preserving
//! methods.

mod compact;
mod empty;
mod retention;

use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};
use par1_format::types::Encoding;
use par1_ir::bitmap::BitBuilder;
use par1_ir::buffer::{ColumnPool, IrBuf};
use par1_ir::{BitSlice, IrColumn, Validity};
use par1_kernel::dict::gather::ViewDictionary;
use par1_kernel::levels::LevelDecoder;
use par1_kernel::plain::decode_bytes::{Taken, each, view_of};

use super::plain_source::PlainSource;
use super::select::{
    select_delta_values, select_plain_bytes_values, select_plain_views_direct_pack_from,
    select_plain_views_direct_pack_values, select_plain_views_zero_copy_values,
};
use super::sparse_dict::SparseViewTarget;
use super::utf8_run::{
    inline_replaced, invalid_utf8, replaced_len, utf8_replace_overflow, write_replaced,
};
use super::view_buf::{DirectPackWriter, PageViewWriter, Utf8StagedSink, ViewBuf};
use super::{
    MAX_BUILT_BYTES, Utf8Policy, ValueSnapshot, each_value, page_supply, rows_taken, skip_values,
    takes_one,
};
use crate::page::{PageBuffer, PagePool};
use crate::selection::MaskSlice;
use crate::value::dict_filter::DictSelectCtl;
use crate::value::extent::{MAX_VIEW_OFFSET, checked_view_offset};
use crate::value::{
    Batch, BoundValues, BufMode, ByteValues, ByteValuesState, DecodeCtl, DictCtl, DictEmit,
    Indices, IndicesState, Lossy, MaskedStep, PageCtl, Slots, ValueDecoder, ValueMask, Values,
    default_dictionary_column, enter_dict_dense_mask, finish_masked_slots, indices, rest,
    skip_empty_masked,
};

pub(crate) use crate::col_ops::retention::ViewRetentionBudget;
use retention::ViewRetention;

/// Byte arrays as views (`Utf8View` / `BinaryView`) under [`Utf8Policy`]:
/// values of more than 12 bytes point into the page buffers, and into the
/// dictionary page. The array keeps a buffer only if a value points into it.
pub(crate) struct Views {
    buf: ViewBuf,
    /// The most bytes of `built` in a batch.
    max_built: usize,
    utf8: Utf8Policy,
    /// The reader's page pool, which the buffers that compaction copies
    /// surviving values into are taken from and returned to.
    pool: Option<Arc<PagePool>>,
    /// Per-column zero-copy retention accounting (batch waste counters reset
    /// at `finish_ir`; `shared_page` survives across batches of one page).
    retention: ViewRetention,
}

impl Views {
    pub(crate) fn new(utf8: Utf8Policy) -> Self {
        Self::with_max_built(utf8, MAX_BUILT_BYTES)
    }

    /// The family whose batches hold at most `max_built` bytes of built
    /// values (and at least one value).
    pub(crate) fn with_max_built(utf8: Utf8Policy, max_built: usize) -> Self {
        Self {
            buf: ViewBuf::new(utf8.is_utf8()),
            max_built,
            utf8,
            pool: None,
            retention: ViewRetention::default(),
        }
    }

    /// Whether this view decoder carries UTF-8 guarantees.
    #[inline]
    pub(crate) fn is_utf8(&self) -> bool {
        self.utf8.is_utf8()
    }

    /// Pre-reserves space for `additional` view slots.
    #[inline]
    pub(crate) fn reserve_views(&mut self, additional: usize) -> Result<()> {
        self.buf.reserve_views(additional)
    }

    /// Appends one null view placeholder (`0`).
    #[inline]
    pub(crate) fn push_null_view(&mut self) -> Result<()> {
        self.buf.push_null()
    }

    /// Borrows `self` as a scoped zero-copy [`PageViewWriter`] tied to `page`.
    #[inline]
    pub(crate) fn page_writer<'a>(
        &'a mut self,
        page: &'a PageCtl<'a>,
    ) -> Result<PageViewWriter<'a>> {
        assert!(
            !self.utf8.is_replace(),
            "page_writer requires non-Replace Views"
        );
        self.buf.page_writer(page)
    }

    /// Borrows `self` as a [`DirectPackWriter`].
    #[inline]
    pub(crate) fn direct_pack_writer(&mut self) -> DirectPackWriter<'_> {
        assert!(
            !self.utf8.is_replace(),
            "direct_pack_writer requires non-Replace Views"
        );
        self.buf.direct_pack_writer(self.pool.as_ref())
    }

    /// Appends a raw binary slice directly into `self`'s `DirectPack` arena.
    #[inline]
    pub(crate) fn push_direct_pack_binary(&mut self, slice: &[u8], est: usize) -> Result<()> {
        self.buf
            .push_binary_direct_pack(slice, self.pool.as_ref(), est)
    }

    /// Opens a scoped bulk-SIMD UTF-8 `DirectPack` writer over `self`.
    ///
    /// # Panics
    ///
    /// Panics unless `self` uses strict UTF-8 validation.
    #[inline]
    pub(crate) fn with_utf8_staged<R>(
        &mut self,
        f: impl FnOnce(&mut Utf8StagedSink<'_>) -> Result<R>,
    ) -> Result<R> {
        assert!(
            self.utf8.is_utf8() && !self.utf8.is_replace(),
            "with_utf8_staged requires strict UTF-8 Views"
        );
        self.buf.with_staged(self.pool.as_ref(), f)
    }

    /// Run-driven `DirectPack` selective decoder over any [`PlainSource`].
    #[inline]
    #[expect(
        clippy::too_many_arguments,
        reason = "run-driven DirectPack PLAIN selective decode reusing caller state"
    )]
    pub(crate) fn select_plain_direct_pack_from<S: PlainSource>(
        &mut self,
        nullable: bool,
        levels: &mut LevelDecoder<'_>,
        source: &mut S,
        pos: &mut usize,
        sel: &MaskSlice<'_>,
        scratch: &mut BitBuilder,
        batch: &mut Batch,
        est: usize,
    ) -> Result<usize> {
        assert!(!self.utf8.is_replace());
        let mut dp = self.buf.direct_pack_writer(self.pool.as_ref());
        select_plain_views_direct_pack_from(
            nullable, levels, source, pos, sel, scratch, batch, &mut dp, est,
        )
    }

    /// Spreads the `taken` views a [`ValueDecoder::spaced`] call appended after
    /// `start` views to the slots of `slots` they fill, and returns how many
    /// those are.
    fn spread(&mut self, start: usize, slots: &Slots<'_>, taken: usize) -> Result<usize> {
        let rows = rows_taken(slots, taken);
        self.buf.spread_in_place(start, &slots.validity(rows)?)?;
        Ok(rows)
    }

    #[cold]
    #[inline(never)]
    fn dictionary_replace(page: &PageBuffer, n: usize) -> Result<ViewDictionary> {
        // Buffer 0 holds repaired values; buffer 1 is the source page if referenced.
        let (mut views, mut repaired, mut in_page) = (Vec::new(), Vec::new(), false);
        let Taken { values: taken, .. } = each(page.as_slice(), n, |at, v| {
            crate::value::reserve(&mut views, 1)?;
            let view = if std::str::from_utf8(v).is_ok() {
                if v.len() <= 12 {
                    view_of(v, 0, 0)
                } else {
                    in_page = true;
                    let offset = checked_view_offset(at, v.len())
                        .ok_or_else(|| utf8_replace_overflow(v.len(), "offsets of views"))?;
                    view_of(v, 1, offset)
                }
            } else {
                let len = replaced_len(v);
                if len <= 12 {
                    inline_replaced(v)
                } else {
                    let start = repaired.len();
                    let offset = checked_view_offset(start, len)
                        .ok_or_else(|| utf8_replace_overflow(len, "offsets of views"))?;
                    write_replaced(v, len, &mut repaired)?;
                    view_of(&repaired[start..], 0, offset)
                }
            };
            views.push(view);
            Ok(true)
        })?;
        debug_assert_eq!(taken, n);
        let mut buffers = vec![IrBuf::from(bytes::Bytes::from(repaired))];
        if in_page {
            buffers.push(IrBuf::from(page.bytes()));
        }
        ViewDictionary::try_new_utf8(views, buffers)
    }

    /// The dictionary of the `n` PLAIN values of `page`, which keeps the
    /// page only if a value points into it.
    fn dictionary(&self, page: &PageBuffer, n: usize) -> Result<ViewDictionary> {
        match ViewDictionary::from_plain_buffer(IrBuf::from(page.bytes()), n, self.utf8.is_utf8()) {
            Ok(dict) => Ok(dict),
            Err(_) if self.utf8.is_replace() => Self::dictionary_replace(page, n),
            Err(err) => Err(err),
        }
    }

    #[cold]
    fn push_replaced_value(
        &mut self,
        page: &PageCtl<'_>,
        at: Option<usize>,
        slice: &[u8],
        max_built: usize,
    ) -> Result<bool> {
        let on_overflow = |n| utf8_replace_overflow(n, "offsets of views");
        if let Ok(valid) = std::str::from_utf8(slice) {
            if valid.len() <= 12 {
                self.buf.push_str_inline(valid)?;
                return Ok(true);
            }
            if let Some(at) = at {
                self.buf.push_page_str(page, at, valid, on_overflow)?;
                return Ok(true);
            }
            return self.buf.push_built_str(valid, max_built, on_overflow);
        }
        let len = replaced_len(slice);
        if len > 12 && len > max_built.saturating_sub(self.buf.built_len()) {
            return Ok(false);
        }
        let mut repaired = String::new();
        repaired.try_reserve(len).map_err(|e| {
            ParquetError::general_fmt(format_args!("cannot allocate {len} bytes of UTF-8: {e}"))
        })?;
        for chunk in slice.utf8_chunks() {
            repaired.push_str(chunk.valid());
            if !chunk.invalid().is_empty() {
                repaired.push('\u{FFFD}');
            }
        }
        if repaired.len() <= 12 {
            self.buf.push_str_inline(&repaired)?;
            return Ok(true);
        }
        self.buf.push_built_str(&repaired, max_built, on_overflow)
    }

    #[cold]
    #[inline(never)]
    fn replace_dense(
        &mut self,
        values: &mut Values<'_, Indices<'_, ViewDictionary>, ByteValues<'_>>,
        page: &PageCtl<'_>,
        n: usize,
        error: ParquetError,
    ) -> Result<usize> {
        let slots = self.buf.len();
        let max_built = self.max_built;
        let Some(taken) = each_value(values, n, |at, v| {
            self.push_replaced_value(page, at, v, max_built)
        }) else {
            // Dictionary values were already replaced when loaded.
            return Err(error);
        };
        let taken = taken?;
        if !takes_one(taken, n, slots) {
            return Ok(taken);
        }
        match each_value(values, 1, |at, v| {
            self.push_replaced_value(page, at, v, MAX_VIEW_OFFSET)
        }) {
            Some(Ok(0)) => Err(utf8_replace_overflow(MAX_VIEW_OFFSET, "offsets of views")),
            Some(r) => r,
            None => Err(error),
        }
    }

    #[cold]
    #[inline(never)]
    fn replace_masked(
        &mut self,
        values: &mut Values<'_, Indices<'_, ViewDictionary>, ByteValues<'_>>,
        page: &PageCtl<'_>,
        vals: &MaskSlice<'_>,
    ) -> Result<usize> {
        let mut push = |at: Option<usize>, slice: &[u8]| -> Result<DictEmit> {
            let limit = if self.buf.is_empty() {
                MAX_VIEW_OFFSET
            } else {
                self.max_built
            };
            if self.push_replaced_value(page, at, slice, limit)? {
                Ok(DictEmit::Continue)
            } else if !self.buf.is_empty() {
                Ok(DictEmit::Stop)
            } else {
                Err(utf8_replace_overflow(
                    replaced_len(slice),
                    "offsets of views",
                ))
            }
        };
        match values {
            Values::Plain { data, pos } => {
                select_plain_bytes_values(false, data, pos, vals, |at, slice| push(Some(at), slice))
            }
            Values::Other(d) => select_delta_values(d, vals, push),
            Values::Encoded(_) => unreachable!(),
        }
    }

    /// Downgrades `BufMode::Pack` to `BufMode::Auto` during the strict attempt
    /// for [`Utf8Policy::Replace`] so failure unwinds cleanly without rolling
    /// back direct-packed arena rollovers.
    #[inline]
    fn strict_page_ctl<'a>(&self, page: &PageCtl<'a>) -> PageCtl<'a> {
        if self.utf8.is_replace() && page.buf_mode() == BufMode::Pack {
            page.with_buf_mode(BufMode::Auto)
        } else {
            *page
        }
    }
}

impl ValueDecoder for Views {
    type Dict = ViewDictionary;
    type Encoded = IndicesState<ViewDictionary>;
    type Other = ByteValuesState;

    fn as_views(&mut self) -> Option<&mut Views> {
        // Raw `PLAIN` filter offload and streaming `DirectPack` enforce strict
        // UTF-8 directly without `U+FFFD` repair, so exclude `Replace`.
        (!self.utf8.is_replace()).then_some(self)
    }

    fn encoded(
        &self,
        encoding: Encoding,
        section: &[u8],
        dictionary: DictCtl<'_>,
    ) -> Option<Result<Self::Encoded>> {
        indices(encoding, section, dictionary, |page, n| {
            self.dictionary(page, n)
        })
    }

    fn other(&self, encoding: Encoding, section: &[u8]) -> Option<Result<ByteValuesState>> {
        ByteValuesState::new(encoding, section)
    }

    fn reserve(&mut self, rows: usize) -> Result<()> {
        self.buf.reserve_views(rows)
    }

    fn dense(
        &mut self,
        values: &mut BoundValues<'_, Self>,
        page: &PageCtl<'_>,
        n: usize,
    ) -> Result<usize> {
        let strict_page = self.strict_page_ctl(page);
        let max_built = self.max_built;
        let pool = self.pool.as_ref();
        let attempt = self.buf.try_transaction(|buf| match values {
            Values::Plain { data, pos } => {
                if strict_page.buf_mode() == BufMode::Pack {
                    let input = rest(data, *pos);
                    let est = page_supply(input.len(), n, strict_page.rows_left());
                    *pos += buf.decode_plain_direct_pack(input, n, pool, est)?;
                } else {
                    *pos += buf.decode_plain_page(&strict_page, *pos, data.len(), n)?;
                }
                Ok(n)
            }
            Values::Encoded(Indices { indices, dict }) => {
                buf.decode_dict_dense(dict, indices, n, strict_page.buf_mode() == BufMode::Pin)?;
                Ok(n)
            }
            Values::Other(ByteValues::Length(d)) => {
                buf.decode_delta_length_page(&strict_page, d, n)?;
                Ok(n)
            }
            Values::Other(ByteValues::Bytes(d)) => buf.decode_delta_bytes(d, n, max_built),
        });
        match attempt {
            Ok(taken) => Ok(taken),
            Err(err) if self.utf8.is_replace() => self.replace_dense(values, page, n, err),
            Err(err) => Err(err),
        }
    }

    fn spaced(
        &mut self,
        values: &mut BoundValues<'_, Self>,
        page: &PageCtl<'_>,
        slots: &Slots<'_>,
    ) -> Result<usize> {
        match values {
            Values::Encoded(Indices { indices, dict }) => {
                let validity = slots.validity(slots.len())?;
                self.buf.decode_dict_spaced(
                    dict,
                    indices,
                    &validity,
                    page.buf_mode() == BufMode::Pin,
                )?;
                Ok(slots.len())
            }
            Values::Plain { .. } | Values::Other(_) => {
                let start = self.buf.len();
                // Fewer only for the bytes of `DELTA_BYTE_ARRAY` values
                let taken = self.dense(values, page, slots.valid())?;
                self.spread(start, slots, taken)
            }
        }
    }

    fn nulls(&mut self, n: usize) -> Result<()> {
        self.buf.push_nulls(n)
    }

    fn skip(&mut self, values: &mut BoundValues<'_, Self>, n: usize) -> Result<()> {
        skip_values(values, n)
    }

    fn prepare_pool(&mut self, pool: &mut ColumnPool<'_>) {
        self.buf.prepare_pool(pool);
    }

    fn release_pool(&mut self, pool: &mut ColumnPool<'_>) {
        self.buf.release_pool(pool);
    }

    fn finish_ir(&mut self, nulls: Option<Validity>) -> Result<IrColumn> {
        self.retention.budget = ViewRetentionBudget::default();
        self.buf.finish_ir(self.pool.as_ref(), nulls)
    }

    fn finish_selected_ir(&mut self, nulls: Option<Validity>) -> Result<IrColumn> {
        self.compact_sparse_buffers()?;
        self.finish_ir(nulls)
    }

    fn supports_sparse_dict(&self) -> bool {
        true
    }

    fn resolve_sparse_dict(
        &mut self,
        pages: &mut crate::page::Pages,
        dict_header: &crate::page::DictionaryHeader,
        keys: &[u32],
        slots: usize,
        slots_validity: Option<BitSlice<'_>>,
        cursor_out: Option<&mut Option<crate::value::SparseDictCursor>>,
    ) -> Result<()> {
        super::sparse_dict::resolve_sparse_dict_views(
            self,
            pages,
            dict_header,
            keys,
            slots,
            slots_validity,
            cursor_out,
        )
    }

    fn gather_sparse_dict_cached(
        &mut self,
        pages: &mut crate::page::Pages,
        dictionary: &mut crate::value::Dictionary,
        keys: &[u32],
        slots: usize,
        slots_validity: Option<BitSlice<'_>>,
    ) -> Result<()> {
        let dict = DictCtl::new(dictionary, pages).get(|page, n| self.dictionary(page, n))?;
        self.buf
            .gather_dict_keys(&dict, keys, slots, slots_validity)
    }

    fn dictionary_column(
        &mut self,
        body: &PageBuffer,
        n: usize,
    ) -> Result<Option<(IrColumn, Option<Lossy>)>> {
        let saved = self.max_built;
        self.max_built = MAX_BUILT_BYTES;
        let res = default_dictionary_column(self, body, n);
        self.max_built = saved;
        res
    }

    fn can_select_masked(&self, _values: &BoundValues<'_, Self>, _sel: &MaskSlice<'_>) -> bool {
        true
    }

    fn decode_masked(
        &mut self,
        values: &mut BoundValues<'_, Self>,
        mask: &ValueMask<'_>,
        ctl: &mut DecodeCtl<'_>,
    ) -> Result<MaskedStep> {
        if mask.vals.selected() == 0 {
            return skip_empty_masked(self, values, mask, ctl);
        }
        self.buf.reserve_views(mask.out_slots())?;
        let start = self.buf.len();
        let page = ctl.page;
        let strict_page = self.strict_page_ctl(page);
        let vals = &mask.vals;
        let taken = if self.utf8.is_replace() && !matches!(values, Values::Encoded(_)) {
            let snap = ValueSnapshot::capture(values);
            let max_built = self.max_built;
            let pool = self.pool.as_ref();
            let attempt = self.buf.try_transaction(|buf| {
                decode_masked_strict_buf(buf, pool, max_built, values, &strict_page, vals)
            });
            match attempt {
                Ok(taken) => taken,
                Err(_) => {
                    snap.restore(values);
                    self.replace_masked(values, page, vals)?
                }
            }
        } else {
            let max_built = self.max_built;
            let pool = self.pool.as_ref();
            match decode_masked_strict_buf(
                &mut self.buf,
                pool,
                max_built,
                values,
                &strict_page,
                vals,
            ) {
                Ok(taken) => taken,
                Err(err) => {
                    self.buf.truncate_to(start);
                    return Err(err);
                }
            }
        };
        finish_masked_slots(mask, ctl, taken, |slots, t| self.spread(start, slots, t))
    }

    fn supports_dict_select(&self) -> bool {
        true
    }

    fn select_matching_dict_page(
        &mut self,
        values: &mut BoundValues<'_, Self>,
        ctx: &mut DictSelectCtl<'_, '_>,
    ) -> Result<bool> {
        let Values::Encoded(Indices { indices, dict }) = values else {
            return Ok(false);
        };
        self.buf.filter_select_dict(dict, indices, ctx)?;
        Ok(true)
    }
}

fn decode_masked_strict_buf(
    buf: &mut ViewBuf,
    pool: Option<&Arc<PagePool>>,
    max_built: usize,
    values: &mut Values<'_, Indices<'_, ViewDictionary>, ByteValues<'_>>,
    page: &PageCtl<'_>,
    vals: &MaskSlice<'_>,
) -> Result<usize> {
    match values {
        Values::Plain { data, pos } => {
            if page.buf_mode() == BufMode::Pack {
                let est = page_supply(rest(data, *pos).len(), vals.selected(), page.rows_left());
                let mut dp = buf.direct_pack_writer(pool);
                select_plain_views_direct_pack_values(data, pos, vals, &mut dp, est)
            } else if page
                .values_start()
                .checked_add(data.len())
                .is_some_and(|end| end <= MAX_VIEW_OFFSET)
            {
                let mut writer = buf.page_writer(page)?;
                select_plain_views_zero_copy_values(data, pos, vals, &mut writer)
            } else {
                buf.with_staged(pool, |staged| {
                    select_plain_bytes_values(false, data, pos, vals, |at, slice| {
                        staged.push_page_or_built(page, Some(at), slice, max_built)
                    })
                })
            }
        }
        Values::Encoded(Indices { indices, dict }) => {
            let Some((mask, tail)) = enter_dict_dense_mask(vals, indices)? else {
                return Ok(0);
            };
            let emitted =
                buf.select_dict_dense_mask(dict, indices, mask, page.buf_mode() == BufMode::Pin)?;
            debug_assert_eq!(emitted, vals.selected());
            if tail > 0 {
                indices.skip(tail)?;
            }
            Ok(emitted)
        }
        Values::Other(d) => {
            let direct_pack = page.buf_mode() == BufMode::Pack;
            let est = if direct_pack {
                page_supply(
                    page.buffer()
                        .as_slice()
                        .len()
                        .saturating_sub(page.values_start()),
                    vals.selected(),
                    page.rows_left(),
                )
            } else {
                0
            };
            buf.with_staged(pool, |staged| {
                select_delta_values(d, vals, |at_opt, slice| {
                    if direct_pack && at_opt.is_some() {
                        staged
                            .push_direct_pack(slice, est.max(slice.len()))
                            .map(|()| DictEmit::Continue)
                    } else {
                        staged.push_page_or_built(page, at_opt, slice, max_built)
                    }
                })
            })
        }
    }
}

impl SparseViewTarget for Views {
    #[inline(always)]
    fn push_null_views(&mut self, n: usize) -> Result<()> {
        self.buf.push_nulls(n)
    }

    #[inline(always)]
    fn views_len(&self) -> usize {
        self.buf.len()
    }

    #[inline(always)]
    fn reserve_and_extend_zero_views(
        &mut self,
        total_slots: usize,
        init_count: usize,
    ) -> Result<()> {
        let _ = self.buf.reserve_and_extend_zeros(total_slots, init_count)?;
        Ok(())
    }

    #[inline(always)]
    fn scatter_sparse_view(
        &mut self,
        slice: &[u8],
        est: usize,
        start_view: usize,
        targets: &[(u32, u32)],
        replaced_scratch: &mut Vec<u8>,
    ) -> Result<()> {
        let pool = self.pool.as_ref();
        if !self.utf8.is_utf8() {
            return self
                .buf
                .scatter_binary(slice, pool, est, start_view, targets);
        }
        if let Ok(valid) = std::str::from_utf8(slice) {
            return self.buf.scatter_str(valid, pool, est, start_view, targets);
        }
        if !self.utf8.is_replace() {
            return Err(invalid_utf8());
        }
        replaced_scratch.clear();
        let rep_len = replaced_len(slice);
        write_replaced(slice, rep_len, replaced_scratch)?;
        let valid =
            std::str::from_utf8(replaced_scratch).expect("write_replaced emits valid UTF-8");
        self.buf.scatter_str(valid, pool, est, start_view, targets)
    }

    #[inline(always)]
    fn spread_views(&mut self, start_view: usize, slots: &Slots<'_>) -> Result<()> {
        self.buf
            .spread_in_place(start_view, &slots.validity(slots.len())?)
    }
}

#[cfg(test)]
pub(crate) use empty::plain_view;

#[cfg(test)]
impl Views {
    pub(super) fn seed_test_page_views(&mut self, views: Vec<u128>, page: Vec<u8>) {
        self.buf.seed_test_page_views(views, page);
    }

    pub(super) fn test_view_values(&self) -> Vec<Vec<u8>> {
        self.buf.test_view_values()
    }

    pub(crate) fn test_views_slice(&self) -> &[u128] {
        self.buf.test_views_slice()
    }

    pub(super) fn test_sealed_bytes_total(&self) -> usize {
        self.buf.test_sealed_bytes_total()
    }

    pub(super) fn test_slot_ptr(&self, index: usize) -> *const u8 {
        self.buf.test_slot_ptr(index)
    }

    pub(super) fn test_drop_buffers(&mut self) {
        self.buf.test_drop_buffers();
    }

    pub(super) fn test_ensure_packed_room(&mut self, need: usize, est: usize) -> Result<u32> {
        self.buf
            .test_ensure_packed_room(self.pool.as_ref(), need, est)
    }

    pub(super) fn test_decode_plain_direct_pack(
        &mut self,
        data: &[u8],
        pos: &mut usize,
        n: usize,
        page: &PageCtl<'_>,
    ) -> Result<()> {
        let input = rest(data, *pos);
        let est = page_supply(input.len(), n, page.rows_left());
        *pos += self
            .buf
            .decode_plain_direct_pack(input, n, self.pool.as_ref(), est)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::arena::{inline_view_slice, outline_view_slice};
    use super::*;

    #[test]
    fn direct_pack_view_and_copy_helpers_match_view_of() {
        let data: Vec<u8> = (0..180u8)
            .map(|i| i.wrapping_mul(37).wrapping_add(13))
            .collect();
        for len in 0..=12 {
            let exact = &data[data.len() - len..];
            assert_eq!(inline_view_slice(exact, len), view_of(exact, 0, 0));
            let padded = &data[..len + 16];
            assert_eq!(
                inline_view_slice(padded, len),
                view_of(&padded[..len], 0, 0)
            );
        }
        for len in 13..=140 {
            let src = &data[data.len() - len..];
            assert_eq!(outline_view_slice(src, 7, 1234), view_of(src, 7, 1234));
        }
    }

    #[test]
    #[should_panic(expected = "raw binary push on UTF-8 Views")]
    fn utf8_views_reject_raw_binary_direct_pack_push() {
        let mut views = Views::new(Utf8Policy::Strict);
        let _ = views.push_direct_pack_binary(b"\xff", 16);
    }

    #[test]
    #[should_panic(expected = "raw binary push on UTF-8 Views")]
    fn utf8_views_reject_raw_binary_page_slice_push() {
        let buf = PageBuffer::from_vec(vec![0u8; 32]);
        let page = PageCtl::new(&buf, 0, 1, 1, BufMode::Auto);
        let mut views = Views::new(Utf8Policy::Strict);
        let mut writer = views.page_writer(&page).unwrap();
        let _ = writer.push_binary_slice(buf.as_slice(), 4, 16);
    }

    #[test]
    #[should_panic(expected = "zero-copy UTF-8 slice does not alias page buffer")]
    fn utf8_views_reject_unaliased_zero_copy_staged_slice() {
        let buf = PageBuffer::from_vec(vec![b'a'; 64]);
        let page = PageCtl::new(&buf, 0, 1, 1, BufMode::Auto);
        let other = vec![b'a'; 64];
        let mut views = Views::new(Utf8Policy::Strict);
        let mut writer = views.page_writer(&page).unwrap();
        let _ = writer.with_staged(|sink| sink.push_page_slice(&other, 4, 16));
    }

    #[test]
    fn utf8_staged_scope_rolls_back_views_on_invalid_utf8() {
        let mut views = Views::new(Utf8Policy::Strict);
        views
            .with_utf8_staged(|sink| sink.push_direct_pack(b"valid-long-string-0123", 64))
            .unwrap();
        assert_eq!(views.buf.len(), 1);
        let err = views
            .with_utf8_staged(|sink| {
                sink.push_direct_pack(b"another-valid-long-string", 64)?;
                sink.push_direct_pack(b"bad-utf8-\xff-long-payload", 64)?;
                Ok(())
            })
            .unwrap_err();
        assert!(err.to_string().contains("UTF-8"));
        assert_eq!(views.buf.len(), 1);
    }

    fn verify_utf8_ir(col: IrColumn, expected: &[&str]) {
        let par1_ir::IrData::Utf8View(leaf) = col.data() else {
            panic!("expected Utf8View");
        };
        let verified = par1_ir::Utf8Views::try_new(
            leaf.views_buffer().clone(),
            leaf.buffers().to_vec().into_boxed_slice(),
            leaf.offset(),
            leaf.len(),
        )
        .expect("finish_ir must always emit structurally and UTF-8 valid Utf8Views");
        let bin = verified.as_binary();
        let got: Vec<&str> = (0..verified.len())
            .map(|i| std::str::from_utf8(bin.value(i)).unwrap())
            .collect();
        assert_eq!(got, expected);
    }

    #[test]
    fn swallowed_intermediate_utf8_error_rolls_back_and_keeps_finish_ir_valid() {
        // 1. Swallowed intermediate StagedUtf8 flush error inside `with_utf8_staged`.
        {
            let mut views = Views::new(Utf8Policy::Strict);
            views
                .with_utf8_staged(|sink| sink.push_direct_pack(b"pre-existing-valid-long-0", 64))
                .unwrap();
            let mut saw_inner_err = false;
            let err = views
                .with_utf8_staged(|sink| {
                    // Push bad inline UTF-8 then enough non-ASCII inline strings to
                    // force an intermediate StagedUtf8 flush mid-scope.
                    let _ = sink.push_direct_pack(b"\xff\xfe\xfd", 64);
                    for _ in 0..600 {
                        if sink.push_direct_pack("éééé".as_bytes(), 64).is_err() {
                            saw_inner_err = true;
                        }
                    }
                    // Swallow all errors, push valid ASCII, and return Ok(()).
                    let _ = sink.push_direct_pack(b"after-err", 64);
                    Ok(())
                })
                .unwrap_err();
            assert!(
                saw_inner_err,
                "expected intermediate StagedUtf8 flush error"
            );
            assert!(err.to_string().contains("UTF-8"));
            assert_eq!(views.buf.len(), 1);
            // Even if caller also ignores the outer Err and calls finish_ir, output is valid.
            verify_utf8_ir(
                views.finish_ir(None).unwrap(),
                &["pre-existing-valid-long-0"],
            );
        }

        // 2. Swallowed intermediate 64 KiB packed-arena flush error inside `with_utf8_staged`.
        {
            let mut views = Views::new(Utf8Policy::Strict);
            views
                .with_utf8_staged(|sink| sink.push_direct_pack(b"pre-existing-packed-ok-01", 64))
                .unwrap();
            let mut saw_inner_err = false;
            let long_ok = vec![b'x'; 2048];
            let err = views
                .with_utf8_staged(|sink| {
                    let _ = sink.push_direct_pack(b"invalid-long-\xff-payload-012345", 64);
                    for _ in 0..40 {
                        if sink.push_direct_pack(&long_ok, 2048).is_err() {
                            saw_inner_err = true;
                        }
                    }
                    let _ = sink.push_direct_pack(b"valid-after-packed-err-01", 64);
                    Ok(())
                })
                .unwrap_err();
            assert!(
                saw_inner_err,
                "expected intermediate 64 KiB packed flush error"
            );
            assert!(err.to_string().contains("UTF-8"));
            assert_eq!(views.buf.len(), 1);
            verify_utf8_ir(
                views.finish_ir(None).unwrap(),
                &["pre-existing-packed-ok-01"],
            );
        }

        // 3. Swallowed intermediate flush error inside `PageViewWriter::with_staged`.
        {
            let mut raw = Vec::new();
            raw.extend_from_slice(b"\xff\xfe\xfd"); // 0..3: invalid inline UTF-8
            let non_ascii_off = raw.len();
            raw.extend_from_slice("éééé".as_bytes()); // 8 bytes
            let valid_off = raw.len();
            raw.extend_from_slice(b"ok-after");
            let page_buf = PageBuffer::from_vec(raw);
            let page = PageCtl::new(&page_buf, 0, 1, 700, BufMode::Auto);

            let mut views = Views::new(Utf8Policy::Strict);
            views
                .with_utf8_staged(|sink| sink.push_direct_pack(b"kept-before-page-scope-01", 64))
                .unwrap();
            let mut saw_inner_err = false;
            let err = {
                let mut writer = views.page_writer(&page).unwrap();
                writer.with_staged(|sink| {
                    let data = page_buf.as_slice();
                    let _ = sink.push_page_slice(data, 0, 3);
                    for _ in 0..600 {
                        if sink.push_page_slice(data, non_ascii_off, 8).is_err() {
                            saw_inner_err = true;
                        }
                    }
                    let _ = sink.push_page_slice(data, valid_off, 8);
                    Ok(())
                })
            }
            .unwrap_err();
            assert!(
                saw_inner_err,
                "expected intermediate PageViewWriter flush error"
            );
            assert!(err.to_string().contains("UTF-8"));
            assert_eq!(views.buf.len(), 1);
            verify_utf8_ir(
                views.finish_ir(None).unwrap(),
                &["kept-before-page-scope-01"],
            );
        }

        // 4. Swallowed intermediate 12 KiB flush error inside `PlainSectionWriter`.
        {
            let mut raw = Vec::new();
            let bad = b"bad-utf8-\xff-entry-0123456";
            raw.extend_from_slice(&(bad.len() as u32).to_le_bytes());
            raw.extend_from_slice(bad);
            let pad = vec![b'a'; 1024];
            for _ in 0..16 {
                raw.extend_from_slice(&(pad.len() as u32).to_le_bytes());
                raw.extend_from_slice(&pad);
            }
            let page_buf = PageBuffer::from_vec(raw);
            let page = PageCtl::new(&page_buf, 0, 2, 17, BufMode::Auto);
            let mut views = Views::new(Utf8Policy::Strict);
            views.reserve_views(17).unwrap();
            let mut saw_inner_err = false;
            let err = {
                let mut writer = views.page_writer(&page).unwrap();
                writer
                    .with_plain_section(page_buf.as_slice(), 0, 17, true, |sec| {
                        for _ in 0..17 {
                            let _ = sec.next_frame()?;
                            sec.emit_current();
                            if sec.maybe_flush_utf8().is_err() {
                                saw_inner_err = true;
                            }
                        }
                        Ok(())
                    })
                    .expect("complete page section eligible")
                    .unwrap_err()
            };
            assert!(
                saw_inner_err,
                "expected intermediate PlainSectionWriter flush error"
            );
            assert!(err.to_string().contains("UTF-8"));
            assert_eq!(views.buf.len(), 0);
            verify_utf8_ir(views.finish_ir(None).unwrap(), &[]);
        }

        // 5. Swallowed intermediate flush error inside `PageViewWriter::with_staged_section`.
        {
            let mut raw = Vec::new();
            raw.extend_from_slice(b"\xff\xfe\xfd"); // 0..3: invalid inline UTF-8
            let non_ascii_off = raw.len();
            raw.extend_from_slice("éééé".as_bytes()); // 8 bytes
            let valid_off = raw.len();
            raw.extend_from_slice(b"ok-after");
            let page_buf = PageBuffer::from_vec(raw);
            let page = PageCtl::new(&page_buf, 0, 3, 700, BufMode::Auto);

            let mut views = Views::new(Utf8Policy::Strict);
            views
                .with_utf8_staged(|sink| sink.push_direct_pack(b"kept-before-section-scope", 64))
                .unwrap();
            let mut saw_inner_err = false;
            let err = {
                let mut writer = views.page_writer(&page).unwrap();
                writer.with_staged_section(page_buf.as_slice(), |sec| {
                    let _ = sec.push_entry(0, 3);
                    for _ in 0..600 {
                        if sec.push_entry(non_ascii_off, 8).is_err() {
                            saw_inner_err = true;
                        }
                    }
                    let _ = sec.push_entry(valid_off, 8);
                    Ok(())
                })
            }
            .unwrap_err();
            assert!(
                saw_inner_err,
                "expected intermediate Utf8PageSectionWriter flush error"
            );
            assert!(err.to_string().contains("UTF-8"));
            assert_eq!(views.buf.len(), 1);
            verify_utf8_ir(
                views.finish_ir(None).unwrap(),
                &["kept-before-section-scope"],
            );
        }
    }

    #[test]
    fn inline_view_length_derived_strictly_from_validated_slice_not_prefix() {
        use super::super::plain_chunk::PlainChunkFrames;

        // Buffer with a bogus 4-byte length prefix (255) directly before valid
        // 3-byte UTF-8 "abc" and non-zero trailing garbage bytes.
        let mut raw = Vec::new();
        raw.extend_from_slice(&255u32.to_le_bytes());
        raw.extend_from_slice(b"abc");
        raw.extend_from_slice(&[0xFF; 16]);
        let page_buf = PageBuffer::from_vec(raw);
        let page = PageCtl::new(&page_buf, 0, 1, 2, BufMode::Auto);

        // Buffer with valid 2-byte UTF-8 "xy" right at offset 0 (no 4-byte prefix).
        let mut raw_zero = b"xy".to_vec();
        raw_zero.extend_from_slice(&[0xFF; 16]);

        let mut views = Views::new(Utf8Policy::Strict);
        {
            let mut writer = views.page_writer(&page).unwrap();
            writer
                .with_staged(|sink| {
                    sink.push_page_slice(page_buf.as_slice(), 4, 3)?;
                    sink.push_page_slice(&raw_zero, 0, 2)?;
                    Ok(())
                })
                .unwrap();
        }
        assert_eq!(
            views.test_views_slice(),
            &[view_of(b"abc", 0, 0), view_of(b"xy", 0, 0)]
        );
        verify_utf8_ir(views.finish_ir(None).unwrap(), &["abc", "xy"]);

        // Binary zero-copy slice push also ignores bogus preceding prefix bytes.
        let mut bin_views = Views::new(Utf8Policy::Binary);
        {
            let mut writer = bin_views.page_writer(&page).unwrap();
            writer.push_binary_slice(page_buf.as_slice(), 4, 3).unwrap();
        }
        assert_eq!(bin_views.test_views_slice(), &[view_of(b"abc", 0, 0)]);

        // Utf8PlainChunk entry emission derives inline length from validated chunk entry.
        use super::super::plain_source::{PlainFrameCursor, SliceSource};
        let mut framed_raw = Vec::new();
        framed_raw.extend_from_slice(&4u32.to_le_bytes());
        framed_raw.extend_from_slice(b"rust");
        let long_str = b"utf8-plain-chunk-long-entry-01234";
        framed_raw.extend_from_slice(&(long_str.len() as u32).to_le_bytes());
        framed_raw.extend_from_slice(long_str);
        let chunk_buf = PageBuffer::from_vec(framed_raw);
        let chunk_page = PageCtl::new(&chunk_buf, 0, 2, 2, BufMode::Auto);
        let mut src = SliceSource::new(chunk_buf.as_slice());
        let src_dyn: &mut dyn PlainSource = &mut src;
        let mut cursor = PlainFrameCursor::new(src_dyn, 0);
        let mut pos = 0usize;
        let mut frames = PlainChunkFrames::new();
        let framed = frames
            .frame_chunk(&mut cursor, &mut pos, 2, false, &[u64::MAX; 4], true, |n| {
                ParquetError::eof_fmt(format_args!("truncated {n}"))
            })
            .unwrap();
        let utf8_chunk = framed.validate_utf8().unwrap();
        let mut chunk_views = Views::new(Utf8Policy::Strict);
        {
            let mut writer = chunk_views.page_writer(&chunk_page).unwrap();
            writer.push_utf8_chunk_entry(&utf8_chunk, 0).unwrap();
            writer.push_utf8_chunk_entry(&utf8_chunk, 1).unwrap();
        }
        verify_utf8_ir(
            chunk_views.finish_ir(None).unwrap(),
            &["rust", "utf8-plain-chunk-long-entry-01234"],
        );
    }

    #[test]
    fn scoped_page_writer_prevents_cross_instance_slot_confusion() {
        let mut raw = Vec::new();
        let s0 = b"scoped-writer-long-payload-alpha-01";
        let s1 = b"scoped-writer-long-payload-beta--02";
        raw.extend_from_slice(s0);
        let off1 = raw.len();
        raw.extend_from_slice(s1);
        let page_buf = PageBuffer::from_vec(raw);
        let page = PageCtl::new(&page_buf, 0, 42, 2, BufMode::Auto);

        // `views_a` already owns slot 0 via DirectPack, so `page` registers at slot 1.
        let mut views_a = Views::new(Utf8Policy::Strict);
        views_a
            .with_utf8_staged(|sink| sink.push_direct_pack(b"views-a-pre-existing-packed-00", 64))
            .unwrap();
        // `views_b` has no prior buffers, so `page` registers at slot 0.
        let mut views_b = Views::new(Utf8Policy::Strict);

        // `PageViewWriter<'a>` exclusively borrows its owning `ViewBuf` and takes no
        // external `Views` reference, preventing cross-instance slot reuse at compile time.
        {
            let mut writer_a = views_a.page_writer(&page).unwrap();
            writer_a
                .with_staged(|sink| sink.push_page_slice(page_buf.as_slice(), 0, s0.len()))
                .unwrap();
        }
        {
            let mut writer_b = views_b.page_writer(&page).unwrap();
            writer_b
                .with_staged(|sink| sink.push_page_slice(page_buf.as_slice(), off1, s1.len()))
                .unwrap();
        }

        assert_eq!((views_a.test_views_slice()[1] >> 64) as u32, 1);
        assert_eq!((views_b.test_views_slice()[0] >> 64) as u32, 0);

        verify_utf8_ir(
            views_a.finish_ir(None).unwrap(),
            &[
                "views-a-pre-existing-packed-00",
                "scoped-writer-long-payload-alpha-01",
            ],
        );
        verify_utf8_ir(
            views_b.finish_ir(None).unwrap(),
            &["scoped-writer-long-payload-beta--02"],
        );
    }
}
