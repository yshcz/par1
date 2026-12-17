//! Arrow view-encoded byte-array decoder ([`Views`]) for `Utf8View` and
//! `BinaryView`.
//!
//! Strings of `<= 12` bytes live inline inside the 16-byte view word; longer
//! strings reference a backing buffer registered once per batch in
//! `Views::buffers`. On selective reads, [`Views`] chooses between two
//! retention strategies per page (bounded by [`ViewRetentionBudget`] and
//! [`MAX_BATCH_PINNED_WASTE_BYTES`](crate::value::extent::MAX_BATCH_PINNED_WASTE_BYTES)):
//!
//! - **Zero-copy pinning**: point views directly into the materialized
//!   [`PageBuffer`] (or dictionary page) when survivor density is high enough
//!   that keeping the page avoids copying without pinning excessive dead bytes.
//! - **`DirectPack` arena**: copy only surviving `> 12`-byte strings into a
//!   compact pooled arena when selection is sparse, releasing the full page
//!   buffer as soon as the page finishes.

use std::mem::MaybeUninit;
use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};
use par1_format::types::Encoding;
use par1_ir::buffer::{ColumnPool, IrBuf};
use par1_ir::{BinaryViews, IrColumn, Utf8Views, Validity};
use par1_kernel::dict::gather::{
    ViewDictionary, decode_dict_views, decode_dict_views_spaced, select_dict_views_dense_mask,
};
use par1_kernel::plain::decode_bytes::{
    Taken, check_truncated_plain_utf8, decode_views_long, each, view_of,
};
use par1_kernel::rle::HybridDecoder;
use par1_kernel::spread::spread_in_place;
use par1_kernel::utf8::{validate_masked_u32, validate_run};

use super::buffer_table::{PooledArena, Retention, ViewBufferTable, packed_overflow};
use super::plain_source::{FrameEof, plain_eof_error, try_read_frame};
use super::select::{
    DirectPackTarget, select_delta_values, select_plain_bytes_values,
    select_plain_views_direct_pack_values, select_plain_views_zero_copy_values,
};
use super::sparse_dict::SparseViewTarget;
use super::utf8_run::{
    INLINE_HIGH_MASK, StagedUtf8, inline_replaced, invalid_utf8, replaced_len,
    utf8_replace_overflow, write_replaced,
};
use super::{
    MAX_BUILT_BYTES, Utf8Policy, ValueSnapshot, any_long, each_value, fit, page_supply, rows_taken,
    skip_values, takes_one,
};
use crate::page::{PageBuffer, PagePool};
use crate::selection::MaskSlice;
use crate::value::dict_filter::{DictLookup, DictSelectCtl, filter_select_dict_rows};
use crate::value::extent::{
    MAX_VIEW_OFFSET, PageExtent, checked_view_offset, choose_nested_buf_mode, decide_buf_mode,
    estimate_pinned_bytes,
};
use crate::value::{
    BufMode, ByteValues, DecodeCtl, DictCtl, DictEmit, Indices, Lossy, MaskedStep, PageCtl, Slots,
    ValueDecoder, ValueMask, Values, check_nulls_len, default_dictionary_column,
    finish_masked_slots, indices, reserve, rest, select_dict_dense_runs, skip_empty_masked,
};

pub(crate) use crate::col_ops::retention::ViewRetentionBudget;

#[derive(Debug, Clone, Copy, Default)]
struct ViewRetention {
    budget: ViewRetentionBudget,
    /// Most recently pinned/shared materialized page id, retained across
    /// `finish_ir` so later batches from the same page incur zero extra waste.
    shared_page: Option<u64>,
}

/// Byte arrays as views (`Utf8View` / `BinaryView`) under [`Utf8Policy`]:
/// values of more than 12 bytes point into the page buffers, and into the
/// dictionary page. The array keeps a buffer only if a value points into it.
pub(crate) struct Views {
    pub(super) views: Vec<u128>,
    pub(super) buffers: ViewBufferTable,
    /// The values of more than 12 bytes of `DELTA_BYTE_ARRAY` (or lossily
    /// replaced) pages, sealed into their open `Built` slot in `buffers` when
    /// the batch finishes or compacts.
    built: Vec<u8>,
    /// Direct-packed long (`> 12B`) string arena for sparse selective scans,
    /// sealed into its open `Packed` slot in `buffers` when the batch finishes
    /// or rolls over at `MAX_VIEW_OFFSET`.
    packed: PooledArena,
    /// The most bytes of `built` in a batch.
    max_built: usize,
    utf8: Utf8Policy,
    /// The reader's page pool, which the buffers that compaction copies
    /// surviving values into are taken from and returned to.
    pub(super) pool: Option<Arc<PagePool>>,
    /// Per-column zero-copy retention accounting (batch waste counters reset
    /// at `finish_ir`; `shared_page` survives across batches of one page).
    retention: ViewRetention,
    views_pooled: bool,
}

impl Views {
    pub(crate) fn new(utf8: Utf8Policy) -> Self {
        Self::with_max_built(utf8, MAX_BUILT_BYTES)
    }

    /// The family whose batches hold at most `max_built` bytes of built
    /// values (and at least one value).
    pub(crate) fn with_max_built(utf8: Utf8Policy, max_built: usize) -> Self {
        Self {
            views: Vec::new(),
            buffers: ViewBufferTable::default(),
            built: Vec::new(),
            packed: PooledArena::default(),
            max_built,
            utf8,
            pool: None,
            retention: ViewRetention::default(),
            views_pooled: false,
        }
    }

    #[inline]
    pub(crate) fn retention_budget(&self) -> ViewRetentionBudget {
        self.retention.budget
    }

    #[inline]
    pub(crate) fn mark_page_shared(&mut self, page_id: u64) {
        self.retention.shared_page = Some(page_id);
    }

    #[inline]
    pub(crate) fn page_buf_mode(
        &self,
        page_id: Option<u64>,
        compact_views: bool,
        selected: usize,
        consumed: usize,
        total_rows: usize,
        page_bytes: usize,
    ) -> BufMode {
        let shared = page_id.is_some_and(|id| self.retention.shared_page == Some(id));
        decide_buf_mode(
            compact_views,
            selected,
            consumed,
            total_rows,
            shared,
            page_bytes,
            self.retention.budget,
        )
    }

    #[inline]
    pub(crate) fn extent_buf_mode(
        &self,
        demand: &PageExtent<'_>,
        page_id: Option<u64>,
        compact_views: bool,
        total_rows: usize,
        page_bytes: usize,
    ) -> BufMode {
        let shared = page_id.is_some_and(|id| self.retention.shared_page == Some(id));
        demand.buf_mode(
            compact_views,
            total_rows,
            shared,
            page_bytes,
            self.retention.budget,
        )
    }

    #[inline]
    pub(crate) fn acquire_extent_buf_mode(
        &mut self,
        demand: &PageExtent<'_>,
        page_id: u64,
        total_rows: usize,
        page_bytes: usize,
    ) -> BufMode {
        let mode = self.extent_buf_mode(demand, Some(page_id), true, total_rows, page_bytes);
        if mode == BufMode::Pin {
            let selected = demand.selected_count().unwrap_or(demand.len);
            self.record_page_pin(page_id, page_bytes, selected, total_rows);
        }
        mode
    }

    #[inline]
    pub(crate) fn record_page_pin(
        &mut self,
        page_id: u64,
        page_bytes: usize,
        kept_rows: usize,
        total_rows: usize,
    ) {
        let was_shared = self.retention.shared_page.replace(page_id) == Some(page_id);
        let (live, waste) = estimate_pinned_bytes(page_bytes, kept_rows, total_rows, was_shared);
        let b = &mut self.retention.budget;
        b.pinned_live_bytes = b.pinned_live_bytes.saturating_add(live);
        b.pinned_waste_bytes = b.pinned_waste_bytes.saturating_add(waste);
    }

    #[inline]
    pub(crate) fn try_keep_not_empty_page(
        &mut self,
        page_id: u64,
        should_keep: impl FnOnce(bool) -> bool,
    ) {
        if should_keep(self.retention.shared_page == Some(page_id))
            && self.buffers.mark_page_kept(page_id)
        {
            self.retention.shared_page = Some(page_id);
        }
    }

    #[inline]
    pub(crate) fn try_keep_filtered_page(
        &mut self,
        page_id: u64,
        passed: usize,
        consumed: usize,
        total_rows: usize,
        page_bytes: usize,
    ) {
        let mode = self.page_buf_mode(
            Some(page_id),
            true,
            passed,
            consumed,
            total_rows,
            page_bytes,
        );
        if mode == BufMode::Pin && self.buffers.mark_page_kept(page_id) {
            self.record_page_pin(page_id, page_bytes, passed, total_rows);
        }
    }

    #[inline]
    pub(crate) fn choose_unbudgeted_buf_mode(
        shared_page: &mut Option<u64>,
        page_id: u64,
        compact_views: bool,
        want: usize,
        total_rows: usize,
        page_bytes: usize,
    ) -> BufMode {
        let was_shared = *shared_page == Some(page_id);
        let mode = decide_buf_mode(
            compact_views,
            want,
            want,
            total_rows,
            was_shared,
            page_bytes,
            ViewRetentionBudget::default(),
        );
        if !compact_views || mode == BufMode::Pin {
            *shared_page = Some(page_id);
        }
        mode
    }

    #[inline]
    pub(crate) fn nested_buf_mode(
        compact_views: bool,
        selected_rows: usize,
        window_rows: usize,
    ) -> BufMode {
        choose_nested_buf_mode(compact_views, selected_rows, window_rows)
    }

    /// The family whose compaction buffers come from, and return to, `pool`.
    pub(crate) fn with_page_pool(mut self, pool: Option<Arc<PagePool>>) -> Self {
        self.pool = pool;
        self
    }

    /// Appends the views that `decode` makes of values of `page`, to which
    /// it gives the index in `buffers` that the views of long values name:
    /// the page's, or the next, which the page then takes if one of them is
    /// long. `decode` returns whether one is, `None` if it does not tell.
    pub(crate) fn page_views(
        &mut self,
        page: &PageCtl<'_>,
        decode: impl FnOnce(&mut Vec<u128>, u32) -> Result<Option<bool>>,
    ) -> Result<()> {
        let retention = Retention::from_keep(page.buf_mode == BufMode::Pin);
        let (index, registered) = self.buffers.page_slot(page.id)?;
        let start = self.views.len();
        let long = decode(&mut self.views, index)?;
        if !registered && long.unwrap_or_else(|| any_long(&self.views[start..])) {
            let pushed =
                self.buffers
                    .register_page(page.id, page.buffer.bytes().into(), retention)?;
            debug_assert_eq!(pushed, index);
        } else if registered && retention == Retention::Keep {
            self.buffers.mark_kept(index);
        }
        Ok(())
    }

    /// Whether this view decoder carries UTF-8 guarantees.
    #[inline]
    pub(super) fn is_utf8(&self) -> bool {
        self.utf8.is_utf8()
    }

    /// Seals `self.built` into its open slot in `self.buffers`, if open.
    pub(super) fn seal_built(&mut self) {
        let built = &mut self.built;
        self.buffers
            .seal_built(|| IrBuf::from_vec(fit(std::mem::take(built))));
    }

    /// Reserves one view slot and appends `view`.
    #[inline]
    pub(super) fn push_view(&mut self, view: u128) -> Result<()> {
        reserve(&mut self.views, 1)?;
        self.views.push(view);
        Ok(())
    }

    /// Appends a long (`> 12B`) view pointing to `section_offset` inside
    /// `page.buffer`, enforcing [`MAX_VIEW_OFFSET`] and registering the page
    /// slot via [`ViewBufferTable`].
    pub(super) fn push_page_view(
        &mut self,
        page: &PageCtl<'_>,
        section_offset: usize,
        slice: &[u8],
        on_overflow: impl FnOnce(usize) -> ParquetError,
    ) -> Result<()> {
        let offset = page
            .values_start
            .checked_add(section_offset)
            .and_then(|o| checked_view_offset(o, slice.len()))
            .ok_or_else(|| on_overflow(slice.len()))?;
        reserve(&mut self.views, 1)?;
        let buf_idx = self.ensure_page_buffer(page)?;
        self.views.push(view_of(slice, buf_idx, offset));
        Ok(())
    }

    /// Writes a `len`-byte payload into `self.built` when it fits within
    /// `max_built` bytes and appends its view descriptor; returns `Ok(false)`
    /// without mutating state when `max_built` would be exceeded.
    pub(super) fn push_built_with(
        &mut self,
        len: usize,
        max_built: usize,
        write: impl FnOnce(&mut Vec<u8>) -> Result<()>,
        on_overflow: impl FnOnce(usize) -> ParquetError,
    ) -> Result<bool> {
        let start = self.built.len();
        if len > max_built.saturating_sub(start) {
            return Ok(false);
        }
        let offset = ViewBufferTable::checked_range(start, len).ok_or_else(|| on_overflow(len))?;
        let _ = self.buffers.built_or_next_index()?;
        reserve(&mut self.views, 1)?;
        write(&mut self.built)?;
        let buf_idx = self.buffers.open_built()?;
        self.views
            .push(view_of(&self.built[start..], buf_idx, offset));
        Ok(true)
    }

    /// Ensures `self.packed` has a kept buffer slot in `self.buffers` and room
    /// for `need` additional bytes, acquiring a pooled arena on first use when
    /// the estimated or requested size is at least 4 KiB.
    pub(super) fn ensure_packed_room(&mut self, need: usize, est: usize) -> Result<u32> {
        self.packed
            .ensure_room(&mut self.buffers, self.pool.as_ref(), need, est)
    }

    /// Copies a `> 12B` value into the batch's direct-pack arena and returns
    /// its final 16-byte view (inline without touching the arena for `<= 12B`).
    #[inline]
    pub(super) fn pack_direct_view(&mut self, slice: &[u8], est: usize) -> Result<u128> {
        if slice.len() <= 12 {
            return Ok(view_of(slice, 0, 0));
        }
        let (buf_idx, offset) =
            self.packed
                .append(&mut self.buffers, self.pool.as_ref(), slice, est)?;
        Ok(view_of(slice, buf_idx, offset))
    }

    /// Current number of emitted view slots in this batch.
    #[inline]
    pub(super) fn views_len(&self) -> usize {
        self.views.len()
    }

    /// Reserves room for `total_slots` additional views and extends `views`
    /// with `init_count` placeholder zeroes.
    #[inline]
    pub(super) fn reserve_and_extend_zero_views(
        &mut self,
        total_slots: usize,
        init_count: usize,
    ) -> Result<()> {
        reserve(&mut self.views, total_slots)?;
        self.views.resize(self.views.len() + init_count, 0);
        Ok(())
    }

    /// Mutable view slice from `start` to the end of `self.views`.
    #[inline]
    pub(super) fn views_tail_mut(&mut self, start: usize) -> &mut [u128] {
        &mut self.views[start..]
    }

    /// Mutable access to the backing `views` vector for in-place spreading.
    #[inline]
    pub(super) fn views_vec_mut(&mut self) -> &mut Vec<u128> {
        &mut self.views
    }

    /// Gathers `keys` (valid indices for `slots` output slots) from a cached
    /// [`ViewDictionary`] into `self.views`, spreading nulls in place when
    /// `slots_validity` is provided.
    fn gather_from_view_dict(
        &mut self,
        dict: &ViewDictionary,
        keys: &[u32],
        slots: usize,
        slots_validity: Option<&[u8]>,
    ) -> Result<()> {
        if keys.is_empty() {
            return self.push_null_views(slots);
        }
        let shift = self.dict_buffers(dict, false)?;
        let shift_hi = u128::from(shift) << 64;
        let entries = dict.views();
        let start = self.views.len();
        reserve(&mut self.views, slots)?;
        for &k in keys {
            let &v = entries.get(k as usize).ok_or_else(|| {
                ParquetError::general_fmt(format_args!(
                    "dictionary index {k} out of range for dictionary of {} entries",
                    entries.len()
                ))
            })?;
            self.views
                .push(if v as u32 > 12 { v + shift_hi } else { v });
        }
        if let Some(bits) = slots_validity {
            let slots_spec = Slots {
                bits,
                len: slots,
                valid: keys.len(),
            };
            spread_in_place(&mut self.views, start, &slots_spec.validity(slots)?)?;
        }
        Ok(())
    }

    /// Copies a `> 12B` value into the batch's direct-pack arena and pushes
    /// its final view.
    #[inline]
    fn push_packed_long(&mut self, slice: &[u8], est: usize) -> Result<()> {
        let (buf_idx, offset) =
            self.packed
                .append(&mut self.buffers, self.pool.as_ref(), slice, est)?;
        self.views.push(view_of(slice, buf_idx, offset));
        Ok(())
    }

    /// Pre-reserves space for `additional` view slots.
    #[inline]
    pub(crate) fn reserve_views(&mut self, additional: usize) -> Result<()> {
        reserve(&mut self.views, additional)
    }

    /// Appends a pre-validated byte slice directly into `self.views` /
    /// `self.packed` without registering a page buffer.
    #[inline]
    pub(crate) fn push_direct_pack_bytes(&mut self, slice: &[u8], est: usize) -> Result<()> {
        if self.views.len() == self.views.capacity() {
            reserve(&mut self.views, 1)?;
        }
        if slice.len() <= 12 {
            self.views.push(view_of(slice, 0, 0));
            return Ok(());
        }
        self.push_packed_long(slice, est)
    }

    /// Current byte length of the active `DirectPack` arena.
    #[inline]
    pub(super) fn packed_len(&self) -> usize {
        self.packed.len()
    }

    /// Validates `self.packed[*mark..]` as strict UTF-8 and advances `*mark`
    /// to `self.packed.len()`.
    #[inline]
    pub(super) fn flush_packed_utf8(&self, mark: &mut usize) -> Result<()> {
        let end = self.packed.len();
        if end > *mark {
            let ok = validate_run(&self.packed.as_slice()[*mark..end]);
            *mark = end;
            if !ok {
                return Err(invalid_utf8());
            }
        }
        Ok(())
    }

    /// Appends a byte slice in `DirectPack` mode using Conditional-NUL Boundary
    /// Isolation so non-ASCII `> 12B` strings accumulate contiguously in
    /// `self.packed` and are validated in bulk via [`Self::flush_packed_utf8`],
    /// while non-ASCII inline (`<= 12B`) strings stage into `staged_inline`.
    #[inline(always)]
    pub(super) fn push_direct_pack_isolated(
        &mut self,
        slice: &[u8],
        est: usize,
        need_utf8: bool,
        packed_mark: &mut usize,
        staged_inline: &mut StagedUtf8,
    ) -> Result<()> {
        let len = slice.len();
        if len <= 12 {
            let view = view_of(slice, 0, 0);
            if self.views.len() == self.views.capacity() {
                reserve(&mut self.views, 1)?;
            }
            self.views.push(view);
            if need_utf8 && (view & INLINE_HIGH_MASK) != 0 {
                staged_inline.push(slice)?;
            }
            return Ok(());
        }
        let need_nul = need_utf8 && slice[len - 1] >= 0x80;
        let alloc_len = len + usize::from(need_nul);
        let start = self.packed.len();
        if let Some(buf_idx) = self.buffers.packed_index()
            && self.packed.capacity() - start >= alloc_len
            && self.views.len() < self.views.capacity()
            && start.saturating_add(alloc_len) <= MAX_VIEW_OFFSET
        {
            // SAFETY: `self.packed` has at least `alloc_len` bytes of spare
            // capacity, `slice` does not alias `self.packed`, `self.views` has
            // spare capacity for at least one `u128`, and
            // `start + alloc_len <= MAX_VIEW_OFFSET`.
            unsafe {
                let dst = self.packed.as_mut_ptr().add(start);
                std::ptr::copy_nonoverlapping(slice.as_ptr(), dst, len);
                if need_nul {
                    *dst.add(len) = 0;
                }
                self.packed.set_len(start + alloc_len);
                let vlen = self.views.len();
                *self.views.as_mut_ptr().add(vlen) = view_of(slice, buf_idx, start as u32);
                self.views.set_len(vlen + 1);
            }
            if !need_utf8 {
                if *packed_mark == start {
                    *packed_mark = start + alloc_len;
                }
            } else if start + alloc_len - *packed_mark >= (64 << 10) {
                staged_inline.flush()?;
                self.flush_packed_utf8(packed_mark)?;
            }
            return Ok(());
        }
        self.push_direct_pack_isolated_slow(slice, est, need_utf8, packed_mark, staged_inline)
    }

    #[cold]
    #[inline(never)]
    fn push_direct_pack_isolated_slow(
        &mut self,
        slice: &[u8],
        est: usize,
        need_utf8: bool,
        packed_mark: &mut usize,
        staged_inline: &mut StagedUtf8,
    ) -> Result<()> {
        if self.views.len() == self.views.capacity() {
            reserve(&mut self.views, 1)?;
        }
        let need_nul = need_utf8 && slice.last().is_some_and(|&b| b >= 0x80);
        let alloc_len = slice.len().checked_add(usize::from(need_nul));
        let will_roll = alloc_len.is_none_or(|n| self.packed.would_overflow(&self.buffers, n));
        if will_roll {
            staged_inline.flush()?;
            self.flush_packed_utf8(packed_mark)?;
            if self.buffers.packed_index().is_some() {
                self.seal_packed();
                *packed_mark = 0;
            }
        }
        let Some(alloc_len) = alloc_len.filter(|&n| n <= MAX_VIEW_OFFSET) else {
            if need_utf8 && !validate_run(slice) {
                return Err(invalid_utf8());
            }
            return Err(packed_overflow(slice.len()));
        };
        let buf_idx = self.ensure_packed_room(alloc_len, est)?;
        let start = self.packed.len();
        let offset = ViewBufferTable::checked_range(start, slice.len())
            .ok_or_else(|| packed_overflow(slice.len()))?;
        let was_clean = !need_utf8 && *packed_mark == start;
        if slice.len() > 12 {
            // SAFETY: `ensure_packed_room(alloc_len, est)` guarantees capacity for
            // `start + slice.len()`, and `slice` cannot alias `self.packed`.
            unsafe {
                copy_long_inline(
                    slice.as_ptr(),
                    self.packed.as_mut_ptr().add(start),
                    slice.len(),
                );
                self.packed.set_len(start + slice.len());
            }
        } else {
            self.packed.extend_from_slice(slice);
        }
        if need_nul {
            self.packed.push(0);
        }
        if was_clean {
            *packed_mark = self.packed.len();
        } else if need_utf8 && self.packed.len() - *packed_mark >= (64 << 10) {
            staged_inline.flush()?;
            self.flush_packed_utf8(packed_mark)?;
        }
        let view = if slice.len() > 12 {
            // SAFETY: `slice.len() > 12` guarantees 4 readable prefix bytes.
            unsafe { outline_view_ptr(slice.as_ptr(), slice.len(), buf_idx, offset) }
        } else {
            // SAFETY: `slice` holds `slice.len()` readable bytes.
            unsafe { inline_view_ptr(slice.as_ptr(), slice.len(), slice.len()) }
        };
        self.views.push(view);
        Ok(())
    }

    /// Appends `n` null view placeholders (`0`).
    #[inline]
    pub(super) fn push_null_views(&mut self, n: usize) -> Result<()> {
        reserve(&mut self.views, n)?;
        self.views.resize(self.views.len() + n, 0);
        Ok(())
    }

    /// Appends one null view placeholder (`0`).
    #[inline]
    pub(crate) fn push_null_view(&mut self) -> Result<()> {
        if self.views.len() == self.views.capacity() {
            reserve(&mut self.views, 1)?;
        }
        self.views.push(0);
        Ok(())
    }

    /// Appends one value in single-pass `DirectPack` mode: inline up to 12B,
    /// otherwise copied straight into the compact pooled arena without
    /// registering `page.buffer`.
    fn push_direct_pack_view(
        &mut self,
        slice: &[u8],
        est: usize,
        check_utf8: bool,
    ) -> Result<DictEmit> {
        if check_utf8 && std::str::from_utf8(slice).is_err() {
            return Err(invalid_utf8());
        }
        reserve(&mut self.views, 1)?;
        if slice.len() <= 12 {
            // SAFETY: `slice` holds `slice.len()` readable bytes.
            self.views
                .push(unsafe { inline_view_ptr(slice.as_ptr(), slice.len(), slice.len()) });
            return Ok(DictEmit::Continue);
        }
        self.push_packed_long(slice, est)?;
        Ok(DictEmit::Continue)
    }

    /// Seals the current `self.packed` arena into its open slot in
    /// `self.buffers`, shrinking oversized allocations and returning warm
    /// oversized buffers to `self.pool` immediately.
    pub(super) fn seal_packed(&mut self) {
        self.packed.seal(&mut self.buffers, self.pool.as_ref());
    }

    /// Decodes `n` consecutive PLAIN values starting at `*pos` of `data` in
    /// L1-hot 256-value chunks, validating UTF-8 via `validate_masked_u32` and
    /// copying `> 12B` strings straight into `self.packed` without registering
    /// the page buffer.
    pub(super) fn decode_plain_direct_pack(
        &mut self,
        data: &[u8],
        pos: &mut usize,
        n: usize,
        page: &PageCtl<'_>,
    ) -> Result<()> {
        let input = rest(data, *pos);
        let est = page_supply(input.len(), n, page.rows_left);
        *pos += self.decode_plain_direct_pack_slice(input, n, est)?;
        Ok(())
    }

    /// Decodes `n` consecutive PLAIN values from the front of `input` directly
    /// into `self.views` / `self.packed`, returning the input bytes consumed.
    #[inline(never)]
    pub(super) fn decode_plain_direct_pack_slice(
        &mut self,
        input: &[u8],
        n: usize,
        est: usize,
    ) -> Result<usize> {
        const CHUNK: usize = 256;
        if n > input.len() / 4 {
            if self.utf8.is_utf8() {
                check_truncated_plain_utf8(input, n).map_err(|_| invalid_utf8())?;
            }
            return Err(ParquetError::eof_fmt(format_args!(
                "PLAIN byte array page ended before {n} values in {} bytes",
                input.len()
            )));
        }
        reserve(&mut self.views, n)?;
        let utf8 = self.utf8.is_utf8();
        let mut cur = 0usize;
        let mut left = n;
        let mut spans = [MaybeUninit::<(usize, usize)>::uninit(); CHUNK];
        let mut masked_prefixes = [MaybeUninit::<usize>::uninit(); CHUNK];
        let in_ptr = input.as_ptr();
        let in_len = input.len();

        while left > 0 {
            let k = left.min(CHUNK);
            let run = cur;
            let mut nm = 0usize;
            let mut chunk_long_bytes = 0usize;
            let mut all_long = true;
            for span in &mut spans[..k] {
                let p = cur;
                let Some(frame) = try_read_frame(input, p) else {
                    // SAFETY: `masked_prefixes[..nm]` was written on earlier loop steps.
                    let prefixes = unsafe {
                        std::slice::from_raw_parts(masked_prefixes.as_ptr().cast::<usize>(), nm)
                    };
                    if utf8 && !validate_masked_u32(&input[run..p], prefixes) {
                        return Err(invalid_utf8());
                    }
                    let kind = if p.checked_add(4).is_none_or(|s| s > input.len()) {
                        FrameEof::Prefix
                    } else {
                        FrameEof::Value
                    };
                    return Err(plain_eof_error(kind));
                };
                let len = frame.len as usize;
                span.write((frame.start, len));
                if len > 12 {
                    chunk_long_bytes = chunk_long_bytes.saturating_add(len);
                } else {
                    all_long = false;
                }
                if utf8 {
                    masked_prefixes[nm].write(p - run);
                    nm += usize::from(frame.len & 0x8080_8080 != 0);
                }
                cur = frame.end;
            }
            // SAFETY: all `k` entries of `spans[..k]` and `nm` entries of
            // `masked_prefixes[..nm]` were initialized in the loop above.
            let (spans_init, prefixes) = unsafe {
                (
                    std::slice::from_raw_parts(spans.as_ptr().cast::<(usize, usize)>(), k),
                    std::slice::from_raw_parts(masked_prefixes.as_ptr().cast::<usize>(), nm),
                )
            };
            if utf8 && !validate_masked_u32(&input[run..cur], prefixes) {
                return Err(invalid_utf8());
            }
            if chunk_long_bytes == 0 {
                let mut vlen = self.views.len();
                debug_assert!(self.views.capacity() - vlen >= k);
                // SAFETY: `reserve(&mut self.views, n)` reserved `k` slots, and
                // every `(start, len)` fits inside `input` with `len <= 12`.
                unsafe {
                    let vbase = self.views.as_mut_ptr();
                    for &(start, len) in spans_init {
                        *vbase.add(vlen) = inline_view_ptr(in_ptr.add(start), len, in_len - start);
                        vlen += 1;
                    }
                    self.views.set_len(vlen);
                }
            } else if self.packed.len().saturating_add(chunk_long_bytes) <= MAX_VIEW_OFFSET {
                let buf_idx = self.ensure_packed_room(chunk_long_bytes, est)?;
                let mut dst_len = self.packed.len();
                let mut vlen = self.views.len();
                debug_assert!(self.packed.capacity() - dst_len >= chunk_long_bytes);
                debug_assert!(self.views.capacity() - vlen >= k);
                // SAFETY: `ensure_packed_room` reserved `chunk_long_bytes` in
                // `self.packed`, `reserve(&mut self.views, n)` reserved `k`
                // slots in `self.views`, every `(start, len)` came from
                // `try_read_frame` within `input`, and `dst_len + chunk_long_bytes <= MAX_VIEW_OFFSET`.
                unsafe {
                    let pbase = self.packed.as_mut_ptr();
                    let vbase = self.views.as_mut_ptr();
                    if all_long {
                        for &(start, len) in spans_init {
                            let sp = in_ptr.add(start);
                            copy_long_inline(sp, pbase.add(dst_len), len);
                            *vbase.add(vlen) = outline_view_ptr(sp, len, buf_idx, dst_len as u32);
                            dst_len += len;
                            vlen += 1;
                        }
                    } else {
                        for &(start, len) in spans_init {
                            let sp = in_ptr.add(start);
                            if len <= 12 {
                                *vbase.add(vlen) = inline_view_ptr(sp, len, in_len - start);
                            } else {
                                copy_long_inline(sp, pbase.add(dst_len), len);
                                *vbase.add(vlen) =
                                    outline_view_ptr(sp, len, buf_idx, dst_len as u32);
                                dst_len += len;
                            }
                            vlen += 1;
                        }
                    }
                    self.packed.set_len(dst_len);
                    self.views.set_len(vlen);
                }
            } else {
                for &(start, len) in spans_init {
                    let slice = &input[start..start + len];
                    if len <= 12 {
                        self.views.push(view_of(slice, 0, 0));
                    } else {
                        self.push_packed_long(slice, est)?;
                    }
                }
            }
            left -= k;
        }
        Ok(cur)
    }

    /// Spreads the `taken` views a [`ValueDecoder::spaced`] call appended after
    /// `start` views to the slots of `slots` they fill, and returns how many
    /// those are.
    pub(super) fn spread(
        &mut self,
        start: usize,
        slots: &Slots<'_>,
        taken: usize,
    ) -> Result<usize> {
        let rows = rows_taken(slots, taken);
        spread_in_place(&mut self.views, start, &slots.validity(rows)?)?;
        Ok(rows)
    }

    /// The index of the first buffer of `dict` in the batch, adding them
    /// first. When `keep` is set (dense `BufMode::Pin` slices),
    /// marks the dictionary's backing buffers so `compact_sparse_buffers`
    /// keeps them zero-copy instead of copying surviving strings per batch.
    fn dict_buffers(&mut self, dict: &ViewDictionary, keep: bool) -> Result<u32> {
        self.buffers
            .ensure_dict(dict.buffers(), Retention::from_keep(keep))
    }

    #[cold]
    #[inline(never)]
    fn dictionary_replace(page: &PageBuffer, n: usize) -> Result<ViewDictionary> {
        // Buffer 0 holds repaired values; buffer 1 is the source page if referenced.
        let (mut views, mut repaired, mut in_page) = (Vec::new(), Vec::new(), false);
        let Taken { values: taken, .. } = each(page.as_slice(), n, |at, v| {
            reserve(&mut views, 1)?;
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
        ViewDictionary::try_new(views, buffers)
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
    fn push_replaced_view(
        &mut self,
        page: &PageCtl<'_>,
        at: Option<usize>,
        slice: &[u8],
        max_built: usize,
    ) -> Result<bool> {
        let valid = std::str::from_utf8(slice).is_ok();
        if valid && slice.len() <= 12 {
            self.push_view(view_of(slice, 0, 0))?;
            return Ok(true);
        }
        if valid && let Some(at) = at {
            self.push_page_view(page, at, slice, |len| {
                utf8_replace_overflow(len, "offsets of views")
            })?;
            return Ok(true);
        }
        let len = if valid {
            slice.len()
        } else {
            replaced_len(slice)
        };
        if !valid && len <= 12 {
            self.push_view(inline_replaced(slice))?;
            return Ok(true);
        }
        self.push_built_with(
            len,
            max_built,
            |built| {
                if valid {
                    reserve(built, len)?;
                    built.extend_from_slice(slice);
                    Ok(())
                } else {
                    write_replaced(slice, len, built)
                }
            },
            |n| utf8_replace_overflow(n, "offsets of views"),
        )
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
        let slots = self.views.len();
        let max_built = self.max_built;
        let Some(taken) = each_value(values, n, |at, v| {
            self.push_replaced_view(page, at, v, max_built)
        }) else {
            // Dictionary values were already replaced when loaded.
            return Err(error);
        };
        let taken = taken?;
        if !takes_one(taken, n, slots) {
            return Ok(taken);
        }
        match each_value(values, 1, |at, v| {
            self.push_replaced_view(page, at, v, MAX_VIEW_OFFSET)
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
            let limit = if self.views.is_empty() {
                MAX_VIEW_OFFSET
            } else {
                self.max_built
            };
            if self.push_replaced_view(page, at, slice, limit)? {
                Ok(DictEmit::Continue)
            } else if !self.views.is_empty() {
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
        if self.utf8.is_replace() && page.buf_mode == BufMode::Pack {
            PageCtl {
                buf_mode: BufMode::Auto,
                ..*page
            }
        } else {
            PageCtl { ..*page }
        }
    }

    fn dense_strict(
        &mut self,
        values: &mut Values<'_, Indices<'_, ViewDictionary>, ByteValues<'_>>,
        page: &PageCtl<'_>,
        n: usize,
    ) -> Result<usize> {
        let utf8 = self.utf8.is_utf8();
        match values {
            Values::Plain { data, pos } => {
                if page.buf_mode == BufMode::Pack {
                    self.decode_plain_direct_pack(data, pos, n, page)?;
                } else {
                    let (base, input) = (page.values_start + *pos, rest(data, *pos));
                    self.page_views(page, |views, index| {
                        let (bytes, long) = decode_views_long(input, n, utf8, index, base, views)?;
                        *pos += bytes;
                        Ok(Some(long))
                    })?;
                }
            }
            Values::Encoded(Indices { indices, dict }) => {
                let shift = self.dict_buffers(dict, page.buf_mode == BufMode::Pin)?;
                decode_dict_views(indices, dict, shift, n, &mut self.views)?;
            }
            Values::Other(ByteValues::Length(d)) => {
                self.page_views(page, |views, index| {
                    d.decode_views(n, utf8, index, page.values_start, views)
                        .map(|()| None)
                })?;
            }
            Values::Other(ByteValues::Bytes(d)) => {
                let index = self.buffers.built_or_next_index()?;
                let had = self.built.len();
                let room = self.max_built.saturating_sub(had);
                let slots = self.views.len();
                let (built, views) = (&mut self.built, &mut self.views);
                let mut taken = d.decode_views(n, utf8, room, index, built, views)?;
                if takes_one(taken, n, slots) {
                    taken = d.decode_views(1, utf8, usize::MAX, index, built, views)?;
                }
                if self.built.len() > had {
                    self.buffers.open_built()?;
                }
                return Ok(taken);
            }
        }
        Ok(n)
    }

    fn decode_masked_strict(
        &mut self,
        values: &mut Values<'_, Indices<'_, ViewDictionary>, ByteValues<'_>>,
        page: &PageCtl<'_>,
        vals: &MaskSlice<'_>,
    ) -> Result<usize> {
        let utf8 = self.utf8.is_utf8();
        match values {
            Values::Plain { data, pos } => {
                if page.buf_mode == BufMode::Pack {
                    let est = page_supply(rest(data, *pos).len(), vals.selected(), page.rows_left);
                    select_plain_views_direct_pack_values(data, pos, vals, self, est)
                } else if page
                    .values_start
                    .checked_add(data.len())
                    .is_some_and(|end| end <= MAX_VIEW_OFFSET)
                {
                    let base = page.values_start;
                    let mut taken = 0usize;
                    self.page_views(page, |views_vec, buf_idx| {
                        let mut any_long = false;
                        taken = select_plain_views_zero_copy_values(
                            utf8,
                            data,
                            pos,
                            vals,
                            buf_idx,
                            base,
                            views_vec,
                            &mut any_long,
                        )?;
                        Ok(Some(any_long))
                    })?;
                    Ok(taken)
                } else {
                    select_plain_bytes_values(utf8, data, pos, vals, |at, slice| {
                        self.push_strict_view(page, Some(at), slice, false)
                            .map_err(|error| {
                                if utf8 && !validate_run(slice) {
                                    invalid_utf8()
                                } else {
                                    error
                                }
                            })
                    })
                }
            }
            Values::Encoded(Indices { indices, dict }) => {
                let shift = self.dict_buffers(dict, page.buf_mode == BufMode::Pin)?;
                select_dict_dense_runs(vals, indices, &mut self.views, |idx, mask, out| {
                    select_dict_views_dense_mask(idx, dict, shift, mask, out)
                })
            }
            Values::Other(d) => {
                let direct_pack = page.buf_mode == BufMode::Pack;
                let est = if direct_pack {
                    page_supply(
                        page.buffer
                            .as_slice()
                            .len()
                            .saturating_sub(page.values_start),
                        vals.selected(),
                        page.rows_left,
                    )
                } else {
                    0
                };
                StagedUtf8::scope(utf8, |staged| {
                    select_delta_values(d, vals, |at_opt, slice| {
                        let emit = if direct_pack && at_opt.is_some() {
                            self.push_direct_pack_view(slice, est, false)
                        } else {
                            self.push_strict_view(page, at_opt, slice, false)
                        }
                        .map_err(|error| {
                            if utf8 && !validate_run(slice) {
                                invalid_utf8()
                            } else {
                                error
                            }
                        })?;
                        if utf8 && matches!(emit, DictEmit::Continue) {
                            staged.push(slice)?;
                        }
                        Ok(emit)
                    })
                })
            }
        }
    }

    /// Ensures `page.buffer` is registered in `self.buffers` and returns its
    /// buffer index.
    pub(crate) fn ensure_page_buffer(&mut self, page: &PageCtl<'_>) -> Result<u32> {
        let retention = Retention::from_keep(page.buf_mode == BufMode::Pin);
        self.buffers
            .ensure_page(page.id, || page.buffer.bytes().into(), retention)
    }

    /// Appends a value (validating UTF-8 when `check_utf8` is set) either
    /// inline, pointing into `page.buffer` (when `section_offset` is `Some`),
    /// or copied into `self.built` (when `section_offset` is `None`).
    fn push_strict_view(
        &mut self,
        page: &PageCtl<'_>,
        section_offset: Option<usize>,
        slice: &[u8],
        check_utf8: bool,
    ) -> Result<DictEmit> {
        if check_utf8 && std::str::from_utf8(slice).is_err() {
            return Err(invalid_utf8());
        }
        if slice.len() <= 12 {
            self.push_view(view_of(slice, 0, 0))?;
            return Ok(DictEmit::Continue);
        }
        if let Some(at) = section_offset {
            self.push_page_view(page, at, slice, |len| {
                ParquetError::general_fmt(format_args!(
                    "view offset overflows i32 for value of {len} bytes"
                ))
            })?;
            return Ok(DictEmit::Continue);
        }
        // `DELTA_BYTE_ARRAY` long value: copy into `self.built` respecting `self.max_built`.
        let len = slice.len();
        let limit = if self.views.is_empty() {
            MAX_VIEW_OFFSET
        } else {
            self.max_built
        };
        let on_overflow = |n| {
            ParquetError::general_fmt(format_args!(
                "built view value of {n} bytes overflows i32 offset"
            ))
        };
        let pushed = self.push_built_with(
            len,
            limit,
            |built| {
                reserve(built, len)?;
                built.extend_from_slice(slice);
                Ok(())
            },
            on_overflow,
        )?;
        if pushed {
            Ok(DictEmit::Continue)
        } else if !self.views.is_empty() {
            Ok(DictEmit::Stop)
        } else {
            Err(on_overflow(len))
        }
    }
}

impl ValueDecoder for Views {
    type Dict = ViewDictionary;
    type Encoded<'a> = Indices<'a, ViewDictionary>;
    type Other<'a> = ByteValues<'a>;

    fn as_views(&mut self) -> Option<&mut Views> {
        // Raw `PLAIN` filter offload and streaming `DirectPack` enforce strict
        // UTF-8 directly without `U+FFFD` repair, so exclude `Replace`.
        (!self.utf8.is_replace()).then_some(self)
    }

    fn encoded<'a>(
        &self,
        encoding: Encoding,
        section: &'a [u8],
        dictionary: DictCtl<'_>,
    ) -> Option<Result<Self::Encoded<'a>>> {
        indices(encoding, section, dictionary, |page, n| {
            self.dictionary(page, n)
        })
    }

    fn other<'a>(&self, encoding: Encoding, section: &'a [u8]) -> Option<Result<ByteValues<'a>>> {
        ByteValues::new(encoding, section)
    }

    fn reserve(&mut self, rows: usize) -> Result<()> {
        reserve(&mut self.views, rows)
    }

    fn dense<'a>(
        &mut self,
        values: &mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
        page: &PageCtl<'_>,
        n: usize,
    ) -> Result<usize> {
        let strict_page = self.strict_page_ctl(page);
        match self.dense_strict(values, &strict_page, n) {
            Ok(taken) => Ok(taken),
            Err(err) if self.utf8.is_replace() => self.replace_dense(values, page, n, err),
            Err(err) => Err(err),
        }
    }

    fn spaced<'a>(
        &mut self,
        values: &mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
        page: &PageCtl<'_>,
        slots: &Slots<'_>,
    ) -> Result<usize> {
        match values {
            Values::Encoded(Indices { indices, dict }) => {
                let validity = slots.validity(slots.len)?;
                let shift = self.dict_buffers(dict, page.buf_mode == BufMode::Pin)?;
                decode_dict_views_spaced(indices, dict, shift, &validity, &mut self.views)?;
                Ok(slots.len)
            }
            Values::Plain { .. } | Values::Other(_) => {
                let start = self.views.len();
                // Fewer only for the bytes of `DELTA_BYTE_ARRAY` values
                let taken = self.dense(values, page, slots.valid)?;
                self.spread(start, slots, taken)
            }
        }
    }

    fn nulls(&mut self, n: usize) -> Result<()> {
        self.push_null_views(n)
    }

    fn skip<'a>(
        &mut self,
        values: &mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
        n: usize,
    ) -> Result<()> {
        skip_values(values, n)
    }

    fn prepare_pool(&mut self, pool: &mut ColumnPool<'_>) {
        self.views_pooled = true;
        if self.views.is_empty() && self.views.capacity() == 0 {
            let views = pool.take_primary::<u128>();
            if views.capacity() > 0 {
                self.views = views;
            }
        }
        self.packed.prepare_pool(pool);
    }

    fn release_pool(&mut self, pool: &mut ColumnPool<'_>) {
        self.views_pooled = false;
        if self.views.is_empty() {
            let _ = pool.put_primary(std::mem::take(&mut self.views));
        }
        self.packed.release_pool(pool);
    }

    fn finish_ir(&mut self, nulls: Option<Validity>) -> Result<IrColumn> {
        let pooled = std::mem::replace(&mut self.views_pooled, false);
        let raw_views = std::mem::take(&mut self.views);
        let views = if pooled { raw_views } else { fit(raw_views) };
        self.seal_packed();
        self.packed.clear_pool_mode();
        self.seal_built();
        let buffers = self.buffers.take_raw_buffers();
        self.retention.budget = ViewRetentionBudget::default();
        let len = views.len();
        check_nulls_len(len, nulls.as_ref())?;
        let views = IrBuf::from_vec(views);
        if self.utf8.is_utf8() {
            // SAFETY: view decoder already validated prefix, bounds, and UTF-8 for
            // every emitted descriptor (and emits zero descriptors for null rows).
            let leaf = unsafe { Utf8Views::new_unchecked(views, buffers, 0, len) };
            Ok(IrColumn::from_utf8_view(leaf, nulls)?)
        } else {
            // SAFETY: view decoder emits in-bounds view descriptors referencing `buffers`.
            let leaf = unsafe { BinaryViews::new_unchecked(views, buffers, 0, len) };
            Ok(IrColumn::from_binary_view(leaf, nulls)?)
        }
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
        slots_validity: Option<&[u8]>,
        cursor_out: Option<&mut Option<crate::value::SparseDictCursor>>,
    ) -> Result<()> {
        let policy = self.utf8;
        super::sparse_dict::resolve_sparse_dict_views(
            self,
            pages,
            dict_header,
            keys,
            slots,
            slots_validity,
            policy,
            cursor_out,
        )
    }

    fn gather_sparse_dict_cached(
        &mut self,
        pages: &mut crate::page::Pages,
        dictionary: &mut crate::value::Dictionary,
        keys: &[u32],
        slots: usize,
        slots_validity: Option<&[u8]>,
    ) -> Result<()> {
        let dict = DictCtl::new(dictionary, pages).get(|page, n| self.dictionary(page, n))?;
        self.gather_from_view_dict(&dict, keys, slots, slots_validity)
    }

    fn dictionary_indices_mut<'a, 'b>(
        values: &'b mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
    ) -> Option<&'b mut HybridDecoder<'a>> {
        match values {
            Values::Encoded(Indices { indices, .. }) => Some(indices),
            _ => None,
        }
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

    fn can_select_masked<'a>(
        &self,
        _values: &Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
        _sel: &MaskSlice<'_>,
    ) -> bool {
        true
    }

    fn decode_masked<'a>(
        &mut self,
        values: &mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
        mask: &ValueMask<'_>,
        ctl: &mut DecodeCtl<'_>,
    ) -> Result<MaskedStep> {
        if mask.vals.selected() == 0 {
            return skip_empty_masked(self, values, mask, ctl);
        }
        reserve(&mut self.views, mask.out_slots())?;
        let start = self.views.len();
        let page = ctl.page;
        let strict_page = self.strict_page_ctl(page);
        let vals = &mask.vals;
        let taken = if self.utf8.is_replace() && !matches!(values, Values::Encoded(_)) {
            let saved_built = self.built.len();
            let saved_table = self.buffers.checkpoint();
            let snap = ValueSnapshot::capture(values);
            match self.decode_masked_strict(values, &strict_page, vals) {
                Ok(taken) => taken,
                Err(_) => {
                    self.views.truncate(start);
                    self.built.truncate(saved_built);
                    self.buffers.rollback(saved_table);
                    snap.restore(values);
                    self.replace_masked(values, page, vals)?
                }
            }
        } else {
            self.decode_masked_strict(values, &strict_page, vals)?
        };
        finish_masked_slots(mask, ctl, taken, |slots, t| self.spread(start, slots, t))
    }

    fn supports_dict_select(&self) -> bool {
        true
    }

    fn select_matching_dict_page<'a>(
        &mut self,
        values: &mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
        ctx: &mut DictSelectCtl<'_, '_>,
    ) -> Result<bool> {
        struct ShiftedViews<'a> {
            views: &'a [u128],
            shift_hi: u128,
        }

        impl DictLookup for ShiftedViews<'_> {
            type Out = u128;

            #[inline(always)]
            fn len(&self) -> usize {
                self.views.len()
            }

            #[inline(always)]
            unsafe fn get_unchecked(&self, k: u32) -> u128 {
                // SAFETY: as the caller guarantees
                let v = *unsafe { self.views.get_unchecked(k as usize) };
                if v as u32 > 12 { v + self.shift_hi } else { v }
            }
        }

        let Values::Encoded(Indices { indices, dict }) = values else {
            return Ok(false);
        };
        let shift = self.dict_buffers(dict, false)?;
        if shift == 0 || dict.buffers().is_empty() {
            filter_select_dict_rows(indices, dict.views(), &mut self.views, ctx)?;
        } else {
            let shifted = ShiftedViews {
                views: dict.views(),
                shift_hi: u128::from(shift) << 64,
            };
            filter_select_dict_rows(indices, &shifted, &mut self.views, ctx)?;
        }
        Ok(true)
    }
}

impl DirectPackTarget for Views {
    #[inline(always)]
    fn is_utf8(&self) -> bool {
        Views::is_utf8(self)
    }

    #[inline(always)]
    fn packed_len(&self) -> usize {
        Views::packed_len(self)
    }

    #[inline(always)]
    fn flush_packed_utf8(&self, mark: &mut usize) -> Result<()> {
        Views::flush_packed_utf8(self, mark)
    }

    #[inline(always)]
    fn decode_plain_direct_pack_slice(
        &mut self,
        input: &[u8],
        n: usize,
        est: usize,
    ) -> Result<usize> {
        Views::decode_plain_direct_pack_slice(self, input, n, est)
    }

    #[inline(always)]
    fn push_direct_pack_isolated(
        &mut self,
        slice: &[u8],
        est: usize,
        need_utf8: bool,
        packed_mark: &mut usize,
        staged_inline: &mut StagedUtf8,
    ) -> Result<()> {
        Views::push_direct_pack_isolated(self, slice, est, need_utf8, packed_mark, staged_inline)
    }

    #[inline(always)]
    fn push_null_views(&mut self, n: usize) -> Result<()> {
        Views::push_null_views(self, n)
    }

    #[inline(always)]
    fn push_null_view(&mut self) -> Result<()> {
        Views::push_null_view(self)
    }
}

impl SparseViewTarget for Views {
    #[inline(always)]
    fn push_null_views(&mut self, n: usize) -> Result<()> {
        Views::push_null_views(self, n)
    }

    #[inline(always)]
    fn views_len(&self) -> usize {
        Views::views_len(self)
    }

    #[inline(always)]
    fn reserve_and_extend_zero_views(
        &mut self,
        total_slots: usize,
        init_count: usize,
    ) -> Result<()> {
        Views::reserve_and_extend_zero_views(self, total_slots, init_count)
    }

    #[inline(always)]
    fn pack_direct_view(&mut self, slice: &[u8], est: usize) -> Result<u128> {
        Views::pack_direct_view(self, slice, est)
    }

    #[inline(always)]
    fn views_tail_mut(&mut self, start: usize) -> &mut [u128] {
        Views::views_tail_mut(self, start)
    }

    #[inline(always)]
    fn views_vec_mut(&mut self) -> &mut Vec<u128> {
        Views::views_vec_mut(self)
    }
}

/// Builds an inline Arrow byte view (`len <= 12`) directly from `sp` without a
/// cross-crate call, using a single masked 16-byte load when `avail >= 16` and
/// exact-span overlapping loads near the buffer end.
///
/// # Safety
///
/// `len <= 12` and `sp` must be readable for `avail >= len` bytes.
#[inline(always)]
unsafe fn inline_view_ptr(sp: *const u8, len: usize, avail: usize) -> u128 {
    debug_assert!(len <= 12 && len <= avail);
    #[cfg(target_endian = "little")]
    {
        if len == 0 {
            return 0;
        }
        // SAFETY: `avail >= 16` guarantees 16 readable bytes at `sp`.
        if avail >= 16 {
            let raw = unsafe { sp.cast::<u128>().read_unaligned() };
            let mask = u128::MAX >> (128 - (len as u32) * 8);
            return ((raw & mask) << 32) | (len as u128);
        }
        // SAFETY: `len <= avail` and each overlapping load pair stays within `0..len`.
        let payload: u128 = unsafe {
            if len <= 3 {
                let b0 = u128::from(*sp);
                let b1 = if len >= 2 {
                    u128::from(*sp.add(1)) << 8
                } else {
                    0
                };
                let b2 = if len == 3 {
                    u128::from(*sp.add(2)) << 16
                } else {
                    0
                };
                b0 | b1 | b2
            } else if len <= 8 {
                let lo = u64::from(sp.cast::<u32>().read_unaligned());
                let hi = u64::from(sp.add(len - 4).cast::<u32>().read_unaligned());
                u128::from(lo | (hi << ((len - 4) * 8)))
            } else {
                let lo = u128::from(sp.cast::<u64>().read_unaligned());
                let hi = u128::from(sp.add(len - 8).cast::<u64>().read_unaligned());
                lo | (hi << ((len - 8) * 8))
            }
        };
        (payload << 32) | (len as u128)
    }
    #[cfg(not(target_endian = "little"))]
    {
        let _ = avail;
        // SAFETY: caller guarantees `sp` is readable for `len` bytes.
        view_of(unsafe { std::slice::from_raw_parts(sp, len) }, 0, 0)
    }
}

/// Builds an outline Arrow byte view (`len > 12`) directly from its 4-byte
/// prefix at `sp`.
///
/// # Safety
///
/// `12 < len <= u32::MAX as usize` and `sp` must be readable for at least 4 bytes.
#[inline(always)]
unsafe fn outline_view_ptr(sp: *const u8, len: usize, buf_idx: u32, offset: u32) -> u128 {
    debug_assert!(len > 12 && u32::try_from(len).is_ok());
    #[cfg(target_endian = "little")]
    {
        // SAFETY: caller guarantees at least 4 readable bytes at `sp`.
        let prefix = unsafe { sp.cast::<u32>().read_unaligned() };
        (len as u32 as u128)
            | (u128::from(prefix) << 32)
            | (u128::from(buf_idx) << 64)
            | (u128::from(offset) << 96)
    }
    #[cfg(not(target_endian = "little"))]
    {
        // SAFETY: caller guarantees `sp` is readable for `len` bytes.
        view_of(
            unsafe { std::slice::from_raw_parts(sp, len) },
            buf_idx,
            offset,
        )
    }
}

/// Copies a long byte-view payload (`len > 12`) from `sp` to non-overlapping
/// `dp` using exact-span overlapping unaligned loads/stores through 64 bytes.
///
/// # Safety
///
/// `len > 12`, `sp` is readable for `len` bytes, `dp` is writable for `len`
/// bytes, and the ranges do not overlap.
#[inline(always)]
unsafe fn copy_long_inline(sp: *const u8, dp: *mut u8, len: usize) {
    debug_assert!(len > 12);
    // SAFETY: every overlapping read/write pair lies strictly within `0..len`.
    unsafe {
        if len <= 16 {
            let a = sp.cast::<u64>().read_unaligned();
            let b = sp.add(len - 8).cast::<u64>().read_unaligned();
            dp.cast::<u64>().write_unaligned(a);
            dp.add(len - 8).cast::<u64>().write_unaligned(b);
        } else if len <= 32 {
            let a = sp.cast::<u128>().read_unaligned();
            let b = sp.add(len - 16).cast::<u128>().read_unaligned();
            dp.cast::<u128>().write_unaligned(a);
            dp.add(len - 16).cast::<u128>().write_unaligned(b);
        } else if len <= 64 {
            let a = sp.cast::<u128>().read_unaligned();
            let b = sp.add(16).cast::<u128>().read_unaligned();
            let c = sp.add(len - 32).cast::<u128>().read_unaligned();
            let d = sp.add(len - 16).cast::<u128>().read_unaligned();
            dp.cast::<u128>().write_unaligned(a);
            dp.add(16).cast::<u128>().write_unaligned(b);
            dp.add(len - 32).cast::<u128>().write_unaligned(c);
            dp.add(len - 16).cast::<u128>().write_unaligned(d);
        } else {
            std::ptr::copy_nonoverlapping(sp, dp, len);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direct_pack_view_and_copy_helpers_match_view_of() {
        let data: Vec<u8> = (0..180u8)
            .map(|i| i.wrapping_mul(37).wrapping_add(13))
            .collect();
        for len in 0..=12 {
            let exact = &data[data.len() - len..];
            // SAFETY: `exact` has `len` readable bytes.
            assert_eq!(
                unsafe { inline_view_ptr(exact.as_ptr(), len, len) },
                view_of(exact, 0, 0)
            );
            let padded = &data[..len + 16];
            // SAFETY: `padded` has `len + 16 >= 16` readable bytes.
            assert_eq!(
                unsafe { inline_view_ptr(padded.as_ptr(), len, padded.len()) },
                view_of(&padded[..len], 0, 0)
            );
        }
        let mut dst = vec![0u8; 180];
        for len in 13..=140 {
            let src = &data[data.len() - len..];
            dst[..len].fill(0xAA);
            // SAFETY: `src` and `dst[..len]` are disjoint and valid for `len` bytes.
            unsafe {
                copy_long_inline(src.as_ptr(), dst.as_mut_ptr(), len);
                assert_eq!(
                    outline_view_ptr(src.as_ptr(), len, 7, 1234),
                    view_of(src, 7, 1234)
                );
            }
            assert_eq!(&dst[..len], src, "len={len}");
        }
    }
}
