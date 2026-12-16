//! Arrow view-encoded byte-array decoder ([`Views`]) for `Utf8View` and
//! `BinaryView`.
//!
//! Strings of `<= 12` bytes live inline inside the 16-byte view word; longer
//! strings reference a backing buffer registered once per batch in
//! `Views::buffers`. On selective reads, [`Views`] chooses between two
//! retention strategies per page (bounded by [`ViewRetentionBudget`] and
//! [`MAX_BATCH_PINNED_WASTE_BYTES`]):
//!
//! - **Zero-copy pinning**: point views directly into the materialized
//!   [`PageBuffer`] (or dictionary page) when survivor density is high enough
//!   that keeping the page avoids copying without pinning excessive dead bytes.
//! - **`DirectPack` arena**: copy only surviving `> 12`-byte strings into a
//!   compact pooled arena when selection is sparse, releasing the full page
//!   buffer as soon as the page finishes.

use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};
use par1_format::types::Encoding;
use par1_ir::buffer::{BufPool, IrBuf, MutRawBuf};
use par1_ir::{BinaryViews, IrColumn, RawBuf, Utf8Views, Validity};
use par1_kernel::dict::gather::{
    ViewDictionary, decode_dict_views, decode_dict_views_spaced, select_dict_views_dense_counted,
};
use par1_kernel::plain::decode_bytes::{check_truncated_plain_utf8, decode_views_long, view_of};
use par1_kernel::rle::HybridDecoder;
use par1_kernel::spread::spread_in_place;
use par1_kernel::utf8::{validate_masked_u32, validate_run};

use super::plain_source::SliceSource;
use super::select::{
    select_delta_bytes, select_plain_bytes_from, select_plain_views_direct_pack_from,
    select_plain_views_zero_copy_from,
};
use super::utf8_run::{INLINE_HIGH_MASK, StagedUtf8, invalid_utf8};
use super::{
    KEPT_ROOM, MAX_BUILT_BYTES, any_long, fit, page_supply, rows_taken, skip_values, takes_one,
};
use crate::page::{PageBuffer, PagePool, pooled_bytes};
use crate::value::dict_filter::{DictLookup, DictSelectCtl, filter_select_dict_rows};
use crate::value::{
    BufMode, ByteValues, DecodeCtl, DictCtl, DictEmit, Indices, Lossy, MaskedStep, PageCtl,
    SelectCtl, Slots, ValueDecoder, ValueMask, Values, indices, reserve, rest, select_dict_runs,
};

/// Maximum cumulative unselected bytes a single column may pin across
/// `ZeroCopy` page buffers within one selective batch (`4 MiB`).
pub(crate) const MAX_BATCH_PINNED_WASTE_BYTES: usize = 4 << 20;

/// Per-column-per-batch zero-copy retention counters used by
/// `decide_view_buf_mode` to bound cumulative pinned waste bytes.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct ViewRetentionBudget {
    pub(crate) pinned_live_bytes: usize,
    pub(crate) pinned_waste_bytes: usize,
}

/// Byte arrays as views (`Utf8View` with `utf8`, `BinaryView`): values of
/// more than 12 bytes point into the page buffers, and into the dictionary
/// page. The array keeps a buffer only if a value points into it.
pub(crate) struct Views {
    pub(super) views: Vec<u128>,
    pub(super) buffers: Vec<IrBuf<u8>>,
    /// Parallel to `buffers` when non-empty: buffers already approved for
    /// zero-copy or direct-pack retention that `compact_sparse_buffers` skips.
    pub(super) keep_buffers: Vec<bool>,
    /// The page whose buffer is in `buffers`, and its index.
    pub(super) page: Option<(u64, u32)>,
    /// The index of the first dictionary buffer in `buffers`, once added, and
    /// how many buffers that dictionary added.
    pub(super) dict_shift: Option<u32>,
    pub(super) dict_buf_count: usize,
    /// The values of more than 12 bytes of `DELTA_BYTE_ARRAY` pages, which
    /// are built rather than in a page, and the index in `buffers` that
    /// their views name, whose buffer is a placeholder until the batch is
    /// finished.
    pub(super) built: Vec<u8>,
    pub(super) built_index: Option<u32>,
    /// Direct-packed long (`> 12B`) string arena for sparse selective scans,
    /// moved into `buffers[packed_index]` when the batch finishes (or on `u32` wrap).
    packed: Vec<u8>,
    packed_index: Option<u32>,
    /// The most bytes of `built` in a batch.
    pub(super) max_built: usize,
    utf8: bool,
    /// The reader's page pool, which the buffers that compaction copies
    /// surviving values into are taken from and returned to.
    pub(super) pool: Option<Arc<PagePool>>,
    /// Per-batch zero-copy retention accounting reset at `finish_ir`.
    retention: ViewRetentionBudget,
    pooled: bool,
    pool_max_slot_bytes: usize,
}

impl Views {
    pub(crate) fn new(utf8: bool) -> Self {
        Self::with_max_built(utf8, MAX_BUILT_BYTES)
    }

    /// The family whose batches hold at most `max_built` bytes of built
    /// values (and at least one value).
    pub(crate) fn with_max_built(utf8: bool, max_built: usize) -> Self {
        Self {
            views: Vec::new(),
            buffers: Vec::new(),
            keep_buffers: Vec::new(),
            page: None,
            dict_shift: None,
            dict_buf_count: 0,
            built: Vec::new(),
            built_index: None,
            packed: Vec::new(),
            packed_index: None,
            max_built,
            utf8,
            pool: None,
            retention: ViewRetentionBudget::default(),
            pooled: false,
            pool_max_slot_bytes: 0,
        }
    }

    /// Snapshot of cumulative zero-copy live and waste bytes pinned by this
    /// column in the current batch.
    #[inline]
    pub(crate) fn retention_budget(&self) -> ViewRetentionBudget {
        self.retention
    }

    /// Records additional estimated `(live_bytes, waste_bytes)` pinned by a
    /// `ZeroCopy` page or slab slice in the current batch.
    #[inline]
    pub(crate) fn record_pinned_bytes(&mut self, live_bytes: usize, waste_bytes: usize) {
        self.retention.pinned_live_bytes =
            self.retention.pinned_live_bytes.saturating_add(live_bytes);
        self.retention.pinned_waste_bytes = self
            .retention
            .pinned_waste_bytes
            .saturating_add(waste_bytes);
    }

    /// The family whose compaction buffers come from, and return to, `pool`.
    pub(crate) fn with_page_pool(mut self, pool: Option<Arc<PagePool>>) -> Self {
        self.pool = pool;
        self
    }

    fn next_buffer(&self) -> Result<u32> {
        i32::try_from(self.buffers.len())
            .map(|idx| idx as u32)
            .map_err(|_| ParquetError::general("too many view buffers"))
    }

    #[inline]
    pub(super) fn is_kept(&self, index: usize) -> bool {
        self.keep_buffers.get(index).copied().unwrap_or(false)
    }

    fn mark_kept(&mut self, index: u32) {
        let i = index as usize;
        if self.keep_buffers.len() <= i {
            self.keep_buffers.resize(i + 1, false);
        }
        self.keep_buffers[i] = true;
    }

    fn push_buffer(&mut self, storage: IrBuf<u8>, keep: bool) -> Result<u32> {
        let idx = self.next_buffer()?;
        if keep {
            if self.keep_buffers.len() < self.buffers.len() {
                self.keep_buffers.resize(self.buffers.len(), false);
            }
            self.keep_buffers.push(true);
        } else if !self.keep_buffers.is_empty() {
            self.keep_buffers.resize(self.buffers.len() + 1, false);
        }
        self.buffers.push(storage);
        Ok(idx)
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
        let keep = page.buf_mode == BufMode::Pin;
        let (index, registered) = match self.page {
            Some((id, index)) if id == page.id => (index, true),
            _ => (self.next_buffer()?, false),
        };
        let start = self.views.len();
        let long = decode(&mut self.views, index)?;
        if !registered && long.unwrap_or_else(|| any_long(&self.views[start..])) {
            let pushed = self.push_buffer(page.buffer.bytes().into(), keep)?;
            debug_assert_eq!(pushed, index);
            self.page = Some((page.id, index));
        } else if registered && keep {
            self.mark_kept(index);
        }
        Ok(())
    }

    /// Whether this view decoder validates UTF-8.
    #[inline]
    pub(super) fn is_utf8(&self) -> bool {
        self.utf8
    }

    /// Marks the currently registered page buffer for `page_id` as kept so
    /// `compact_sparse_buffers` skips scanning and copying it at batch finish.
    /// Returns `true` if `page_id` is registered in this batch's buffers.
    pub(crate) fn mark_page_kept(&mut self, page_id: u64) -> bool {
        if let Some((id, index)) = self.page
            && id == page_id
        {
            self.mark_kept(index);
            true
        } else {
            false
        }
    }

    /// The index in `buffers` of the values built in `built`, which the
    /// batch gets the first time.
    pub(super) fn built_buffer(&mut self) -> Result<u32> {
        if let Some(index) = self.built_index {
            return Ok(index);
        }
        let index = self.push_buffer(IrBuf::from_vec(Vec::new()), false)?;
        self.built_index = Some(index);
        Ok(index)
    }

    /// Ensures `self.packed` has a kept buffer slot in `self.buffers` and room
    /// for `need` additional bytes, acquiring a pooled arena on first use when
    /// the estimated or requested size is at least 4 KiB.
    pub(super) fn ensure_packed_room(&mut self, need: usize, est: usize) -> Result<u32> {
        if u32::try_from(need).is_err() {
            return Err(ParquetError::general_fmt(format_args!(
                "packed view value of {need} bytes overflows u32"
            )));
        }
        if self.packed_index.is_some() && self.packed.len().saturating_add(need) > u32::MAX as usize
        {
            self.seal_packed();
        }
        if let Some(idx) = self.packed_index {
            reserve(&mut self.packed, need)?;
            return Ok(idx);
        }
        let target = need.max(est).min(u32::MAX as usize);
        if self.packed.capacity() == 0
            && target >= 4096
            && let Some(pool) = self.pool.as_ref()
            && let Some(mut vec) = pool.acquire_within(target, target.saturating_mul(4) / 3)
        {
            vec.clear();
            self.packed = vec;
        } else {
            let room = if target >= 4096 && self.pool.is_some() {
                target.saturating_add(target / 8).min(u32::MAX as usize)
            } else {
                target
            };
            reserve(&mut self.packed, room)?;
        }
        let idx = self.push_buffer(IrBuf::from_vec(Vec::new()), true)?;
        self.packed_index = Some(idx);
        Ok(idx)
    }

    /// Copies a `> 12B` value into the batch's direct-pack arena and returns
    /// its final 16-byte view (inline without touching the arena for `<= 12B`).
    #[inline]
    pub(super) fn pack_direct_view(&mut self, slice: &[u8], est: usize) -> Result<u128> {
        let len = slice.len();
        if len <= 12 {
            return Ok(view_of(slice, 0, 0));
        }
        if u32::try_from(len).is_err() {
            return Err(ParquetError::general_fmt(format_args!(
                "packed view value of {len} bytes overflows u32"
            )));
        }
        let buf_idx = self.ensure_packed_room(len, est)?;
        let start = self.packed.len();
        let offset = u32::try_from(start)
            .ok()
            .filter(|_| {
                start
                    .checked_add(len)
                    .is_some_and(|e| u32::try_from(e).is_ok())
            })
            .ok_or_else(|| {
                ParquetError::general_fmt(format_args!(
                    "packed view value of {len} bytes overflows u32"
                ))
            })?;
        self.packed.extend_from_slice(slice);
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

    /// Appends `n` zero (null) view slots.
    #[inline]
    pub(super) fn nulls_raw(&mut self, n: usize) -> Result<()> {
        reserve(&mut self.views, n)?;
        self.views.resize(self.views.len() + n, 0);
        Ok(())
    }

    /// Gathers `keys` (valid indices for `slots` output slots) from a cached
    /// [`ViewDictionary`] into `self.views`, spreading nulls in place when
    /// `slots_validity` is provided.
    pub(super) fn gather_from_view_dict(
        &mut self,
        dict: &ViewDictionary,
        keys: &[u32],
        slots: usize,
        slots_validity: Option<&[u8]>,
    ) -> Result<()> {
        if keys.is_empty() {
            return self.nulls_raw(slots);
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
        let len = slice.len();
        if u32::try_from(len).is_err() {
            return Err(ParquetError::general_fmt(format_args!(
                "packed view value of {len} bytes overflows u32"
            )));
        }
        let buf_idx = self.ensure_packed_room(len, est)?;
        let start = self.packed.len();
        let offset = u32::try_from(start)
            .ok()
            .filter(|_| {
                start
                    .checked_add(len)
                    .is_some_and(|e| u32::try_from(e).is_ok())
            })
            .ok_or_else(|| {
                ParquetError::general_fmt(format_args!(
                    "packed view value of {len} bytes overflows u32"
                ))
            })?;
        self.packed.extend_from_slice(slice);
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
            let ok = validate_run(&self.packed[*mark..end]);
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
        if let Some(buf_idx) = self.packed_index
            && self.packed.capacity() - start >= alloc_len
            && self.views.len() < self.views.capacity()
            && u32::try_from(start.saturating_add(alloc_len)).is_ok()
        {
            // SAFETY: `self.packed` has at least `alloc_len` bytes of spare
            // capacity, `slice` does not alias `self.packed`, and `self.views`
            // has spare capacity for at least one `u128`.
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
        let will_roll = alloc_len.is_none_or(|n| {
            self.packed_index.is_some() && self.packed.len().saturating_add(n) > u32::MAX as usize
        });
        if will_roll {
            staged_inline.flush()?;
            self.flush_packed_utf8(packed_mark)?;
            if self.packed_index.is_some() {
                self.seal_packed();
                *packed_mark = 0;
            }
        }
        let Some(alloc_len) = alloc_len.filter(|&n| u32::try_from(n).is_ok()) else {
            if need_utf8 && !validate_run(slice) {
                return Err(invalid_utf8());
            }
            return Err(ParquetError::general_fmt(format_args!(
                "packed view value of {} bytes overflows u32",
                slice.len()
            )));
        };
        let buf_idx = self.ensure_packed_room(alloc_len, est)?;
        let start = self.packed.len();
        let offset = u32::try_from(start)
            .ok()
            .filter(|_| {
                start
                    .checked_add(slice.len())
                    .is_some_and(|e| u32::try_from(e).is_ok())
            })
            .ok_or_else(|| {
                ParquetError::general_fmt(format_args!(
                    "packed view value of {} bytes overflows u32",
                    slice.len()
                ))
            })?;
        let was_clean = !need_utf8 && *packed_mark == start;
        self.packed.extend_from_slice(slice);
        if need_nul {
            self.packed.push(0);
        }
        if was_clean {
            *packed_mark = self.packed.len();
        } else if need_utf8 && self.packed.len() - *packed_mark >= (64 << 10) {
            staged_inline.flush()?;
            self.flush_packed_utf8(packed_mark)?;
        }
        self.views.push(view_of(slice, buf_idx, offset));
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
            self.views.push(view_of(slice, 0, 0));
            return Ok(DictEmit::Continue);
        }
        self.push_packed_long(slice, est)?;
        Ok(DictEmit::Continue)
    }

    /// Seals the current `self.packed` arena into its reserved slot in
    /// `self.buffers`, shrinking oversized allocations and returning warm
    /// oversized buffers to `self.pool` immediately.
    pub(super) fn seal_packed(&mut self) {
        let Some(index) = self.packed_index.take() else {
            return;
        };
        let mut packed = std::mem::take(&mut self.packed);
        if self.pooled && packed.capacity() <= self.pool_max_slot_bytes {
            if let Some(slot) = self.buffers.get_mut(index as usize) {
                *slot = IrBuf::from_vec(packed);
            }
            return;
        }
        let len = packed.len();
        let cap = packed.capacity();
        if cap.saturating_sub(len) > len.saturating_add(KEPT_ROOM) {
            let max_cap = len.saturating_add(KEPT_ROOM);
            let mut exact = self
                .pool
                .as_ref()
                .and_then(|pool| pool.acquire_within(len, max_cap))
                .unwrap_or_else(|| Vec::with_capacity(len));
            exact.clear();
            exact.extend_from_slice(&packed);
            if let Some(pool) = self.pool.as_ref()
                && cap >= 4096
            {
                pool.release(packed);
            }
            packed = exact;
        }
        let storage = if let Some(pool) = self.pool.as_ref()
            && packed.capacity() >= 4096
        {
            pooled_bytes(packed, pool).into()
        } else {
            IrBuf::from_vec(packed)
        };
        if let Some(slot) = self.buffers.get_mut(index as usize) {
            *slot = storage;
        }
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
            if self.utf8 {
                check_truncated_plain_utf8(input, n).map_err(|_| invalid_utf8())?;
            }
            return Err(ParquetError::eof_fmt(format_args!(
                "PLAIN byte array page ended before {n} values in {} bytes",
                input.len()
            )));
        }
        reserve(&mut self.views, n)?;
        let utf8 = self.utf8;
        let mut cur = 0usize;
        let mut left = n;
        let mut spans = [(0usize, 0usize); CHUNK];
        let mut masked_prefixes = [0usize; CHUNK];

        while left > 0 {
            let k = left.min(CHUNK);
            let run = cur;
            let mut nm = 0usize;
            let mut chunk_long_bytes = 0usize;
            for span in &mut spans[..k] {
                let p = cur;
                let Some(hdr) = input.get(p..p + 4) else {
                    if utf8 && !validate_masked_u32(&input[run..p], &masked_prefixes[..nm]) {
                        return Err(invalid_utf8());
                    }
                    return Err(ParquetError::eof(
                        "PLAIN byte array truncated in length prefix",
                    ));
                };
                let len = u32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]) as usize;
                let start = p + 4;
                let Some(end) = start.checked_add(len).filter(|&e| e <= input.len()) else {
                    if utf8 && !validate_masked_u32(&input[run..p], &masked_prefixes[..nm]) {
                        return Err(invalid_utf8());
                    }
                    return Err(ParquetError::eof(
                        "PLAIN byte array value extends past end of page",
                    ));
                };
                *span = (start, len);
                if len > 12 {
                    chunk_long_bytes = chunk_long_bytes.saturating_add(len);
                }
                if utf8 {
                    masked_prefixes[nm] = p - run;
                    nm += usize::from((len as u32) & 0x8080_8080 != 0);
                }
                cur = end;
            }
            if utf8 && !validate_masked_u32(&input[run..cur], &masked_prefixes[..nm]) {
                return Err(invalid_utf8());
            }
            if chunk_long_bytes > 0
                && u32::try_from(self.packed.len().saturating_add(chunk_long_bytes)).is_ok()
            {
                let buf_idx = self.ensure_packed_room(chunk_long_bytes, est)?;
                let mut dst_len = self.packed.len();
                let mut vlen = self.views.len();
                debug_assert!(self.packed.capacity() - dst_len >= chunk_long_bytes);
                debug_assert!(self.views.capacity() - vlen >= k);
                // SAFETY: `ensure_packed_room` reserved `chunk_long_bytes` in
                // `self.packed`, `reserve(&mut self.views, n)` reserved `k`
                // slots in `self.views`, and `dst_len + chunk_long_bytes <= u32::MAX`.
                unsafe {
                    let pbase = self.packed.as_mut_ptr();
                    let vbase = self.views.as_mut_ptr();
                    for &(start, len) in &spans[..k] {
                        let slice = &input[start..start + len];
                        if len <= 12 {
                            *vbase.add(vlen) = view_of(slice, 0, 0);
                        } else {
                            std::ptr::copy_nonoverlapping(slice.as_ptr(), pbase.add(dst_len), len);
                            *vbase.add(vlen) = view_of(slice, buf_idx, dst_len as u32);
                            dst_len += len;
                        }
                        vlen += 1;
                    }
                    self.packed.set_len(dst_len);
                    self.views.set_len(vlen);
                }
            } else {
                for &(start, len) in &spans[..k] {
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
        if let Some(shift) = self.dict_shift {
            if keep {
                for i in 0..self.dict_buf_count {
                    self.mark_kept(shift + i as u32);
                }
            }
            return Ok(shift);
        }
        let shift = self.next_buffer()?;
        let dict_bufs = dict.buffers();
        for buf in dict_bufs {
            self.push_buffer(buf.clone(), keep)?;
        }
        self.dict_shift = Some(shift);
        self.dict_buf_count = dict_bufs.len();
        Ok(shift)
    }

    /// The dictionary of the `n` PLAIN values of `page`, which keeps the
    /// page only if a value points into it.
    pub(super) fn dictionary(&self, page: &PageBuffer, n: usize) -> Result<ViewDictionary> {
        ViewDictionary::from_plain_buffer(IrBuf::from(page.bytes()), n, self.utf8)
    }

    /// Ensures `page.buffer` is registered in `self.buffers` and returns its
    /// buffer index.
    pub(crate) fn ensure_page_buffer(&mut self, page: &PageCtl<'_>) -> Result<u32> {
        let keep = page.buf_mode == BufMode::Pin;
        if let Some((id, idx)) = self.page
            && id == page.id
        {
            if keep {
                self.mark_kept(idx);
            }
            return Ok(idx);
        }
        let idx = self.push_buffer(page.buffer.bytes().into(), keep)?;
        self.page = Some((page.id, idx));
        Ok(idx)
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
        reserve(&mut self.views, 1)?;
        if slice.len() <= 12 {
            self.views.push(view_of(slice, 0, 0));
            return Ok(DictEmit::Continue);
        }
        if let Some(at) = section_offset {
            let offset = page
                .values_start
                .checked_add(at)
                .and_then(|o| u32::try_from(o).ok())
                .ok_or_else(|| {
                    ParquetError::general_fmt(format_args!(
                        "view offset overflows u32 for value of {} bytes",
                        slice.len()
                    ))
                })?;
            let buf_idx = self.ensure_page_buffer(page)?;
            self.views.push(view_of(slice, buf_idx, offset));
            return Ok(DictEmit::Continue);
        }
        // `DELTA_BYTE_ARRAY` long value: copy into `self.built` respecting `self.max_built`.
        let len = slice.len();
        if len > self.max_built.saturating_sub(self.built.len()) {
            if !self.views.is_empty() {
                return Ok(DictEmit::Stop);
            }
            if len > (u32::MAX as usize).saturating_sub(self.built.len()) {
                return Err(ParquetError::general_fmt(format_args!(
                    "built view value of {len} bytes overflows u32 offset"
                )));
            }
        }
        let start = self.built.len();
        let offset = u32::try_from(start)
            .ok()
            .filter(|_| u32::try_from(start + len).is_ok())
            .ok_or_else(|| {
                ParquetError::general_fmt(format_args!(
                    "built view value of {len} bytes overflows u32"
                ))
            })?;
        reserve(&mut self.built, len)?;
        self.built.extend_from_slice(slice);
        let buf_idx = self.built_buffer()?;
        self.views
            .push(view_of(&self.built[start..], buf_idx, offset));
        Ok(DictEmit::Continue)
    }
}

impl ValueDecoder for Views {
    type Dict = ViewDictionary;
    type Encoded<'a> = Indices<'a, ViewDictionary>;
    type Other<'a> = ByteValues<'a>;

    fn as_views(&mut self) -> Option<&mut Views> {
        Some(self)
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
        let utf8 = self.utf8;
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
                let index = match self.built_index {
                    Some(index) => index,
                    None => self.next_buffer()?,
                };
                let had = self.built.len();
                let room = self.max_built.saturating_sub(had);
                let slots = self.views.len();
                let (built, views) = (&mut self.built, &mut self.views);
                let mut taken = d.decode_views(n, utf8, room, index, built, views)?;
                if takes_one(taken, n, slots) {
                    taken = d.decode_views(1, utf8, usize::MAX, index, built, views)?;
                }
                if self.built.len() > had {
                    self.built_buffer()?;
                }
                return Ok(taken);
            }
        }
        Ok(n)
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
        reserve(&mut self.views, n)?;
        self.views.resize(self.views.len() + n, 0);
        Ok(())
    }

    fn skip<'a>(
        &mut self,
        values: &mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
        n: usize,
    ) -> Result<()> {
        skip_values(values, n)
    }

    fn prepare_pool(&mut self, pool: &mut BufPool, base_slot: usize) {
        self.pooled = true;
        self.pool_max_slot_bytes = pool.max_slot_bytes();
        if self.views.is_empty() && self.views.capacity() == 0 {
            let views = pool.take_vec::<u128>(base_slot);
            if views.capacity() > 0 {
                self.views = views;
            }
        }
        if self.packed.is_empty() && self.packed.capacity() == 0 {
            let packed = pool.take_vec::<u8>(base_slot + 3);
            if packed.capacity() > 0 {
                self.packed = packed;
            }
        }
    }

    fn release_pool(&mut self, pool: &mut BufPool, base_slot: usize) {
        self.pooled = false;
        self.pool_max_slot_bytes = 0;
        if self.views.is_empty()
            && let Some(spare) = MutRawBuf::from_vec(std::mem::take(&mut self.views))
        {
            pool.put(base_slot, spare);
        }
        if self.packed.is_empty()
            && let Some(spare) = MutRawBuf::from_vec(std::mem::take(&mut self.packed))
        {
            pool.put(base_slot + 3, spare);
        }
    }

    fn finish_ir(&mut self, len: usize, nulls: Option<Validity>) -> Result<IrColumn> {
        let pooled = self.pooled;
        let raw_views = std::mem::take(&mut self.views);
        let views = if pooled { raw_views } else { fit(raw_views) };
        self.seal_packed();
        self.pooled = false;
        self.pool_max_slot_bytes = 0;
        if let Some(index) = self.built_index.take() {
            let built = IrBuf::from_vec(fit(std::mem::take(&mut self.built)));
            if let Some(slot) = self.buffers.get_mut(index as usize) {
                *slot = built;
            }
        }
        let buffers: Box<[RawBuf]> = std::mem::take(&mut self.buffers)
            .into_iter()
            .map(IrBuf::into_raw)
            .collect();
        self.keep_buffers.clear();
        self.page = None;
        self.dict_shift = None;
        self.dict_buf_count = 0;
        self.retention = ViewRetentionBudget::default();
        debug_assert_eq!(views.len(), len);
        let views = IrBuf::from_vec(views);
        if self.utf8 {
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

    fn finish_selected_ir(&mut self, len: usize, nulls: Option<Validity>) -> Result<IrColumn> {
        self.compact_sparse_buffers()?;
        self.finish_ir(len, nulls)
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
        let mode = if self.utf8 {
            super::sparse_dict::SparseUtf8Mode::Strict
        } else {
            super::sparse_dict::SparseUtf8Mode::Binary
        };
        super::sparse_dict::resolve_sparse_dict_views(
            self,
            pages,
            dict_header,
            keys,
            slots,
            slots_validity,
            mode,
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
        let res = (|| {
            let mut values = Values::Plain {
                data: body.as_slice(),
                pos: 0,
            };
            let page = PageCtl {
                buffer: body,
                values_start: 0,
                id: u64::MAX,
                rows_left: n,
                buf_mode: BufMode::Auto,
            };
            let taken = self.dense(&mut values, &page, n)?;
            if taken < n {
                let _ = self.finish_ir(taken, None);
                return Ok(None);
            }
            Ok(Some((self.finish_ir(n, None)?, None)))
        })();
        self.max_built = saved;
        res
    }

    fn select_page<'a>(
        &mut self,
        values: &mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
        ctx: &mut SelectCtl<'_, '_>,
    ) -> Result<MaskedStep> {
        reserve(&mut self.views, ctx.sel.selected())?;
        let page = ctx.page;
        let utf8 = self.utf8;
        let consumed_rows = match values {
            Values::Plain { data, pos } => {
                let direct_pack = page.buf_mode == BufMode::Pack;
                let mut source = SliceSource::new(data);
                if direct_pack {
                    let est =
                        page_supply(rest(data, *pos).len(), ctx.sel.selected(), page.rows_left);
                    select_plain_views_direct_pack_from(
                        ctx.nullable,
                        ctx.levels,
                        &mut source,
                        pos,
                        ctx.sel,
                        ctx.scratch,
                        ctx.batch,
                        self,
                        est,
                    )?
                } else if page
                    .values_start
                    .checked_add(data.len())
                    .is_some_and(|end| u32::try_from(end).is_ok())
                {
                    let base = page.values_start;
                    let mut consumed = 0usize;
                    self.page_views(page, |views_vec, buf_idx| {
                        let mut any_long = false;
                        consumed = select_plain_views_zero_copy_from(
                            ctx.nullable,
                            utf8,
                            ctx.levels,
                            &mut source,
                            pos,
                            ctx.sel,
                            ctx.scratch,
                            ctx.batch,
                            buf_idx,
                            |p| base + p,
                            views_vec,
                            &mut any_long,
                        )?;
                        Ok(Some(any_long))
                    })?;
                    consumed
                } else {
                    select_plain_bytes_from(
                        ctx.nullable,
                        utf8,
                        ctx.levels,
                        &mut source,
                        pos,
                        ctx.sel,
                        ctx.scratch,
                        ctx.batch,
                        |row| match row {
                            None => {
                                self.views.push(0);
                                Ok(DictEmit::Continue)
                            }
                            Some((at, slice)) => self
                                .push_strict_view(page, Some(at), slice, false)
                                .map_err(|error| {
                                    if utf8 && !validate_run(slice) {
                                        invalid_utf8()
                                    } else {
                                        error
                                    }
                                }),
                        },
                    )?
                }
            }
            Values::Encoded(Indices { indices, dict }) => {
                let shift = self.dict_buffers(dict, page.buf_mode == BufMode::Pin)?;
                select_dict_runs(
                    ctx,
                    indices,
                    &mut self.views,
                    |idx, words, off, len, known, out| {
                        select_dict_views_dense_counted(
                            idx, dict, shift, words, off, len, known, out,
                        )
                    },
                )?
            }
            Values::Other(d) => {
                let direct_pack = page.buf_mode == BufMode::Pack;
                let est = if direct_pack {
                    page_supply(
                        page.buffer
                            .as_slice()
                            .len()
                            .saturating_sub(page.values_start),
                        ctx.sel.selected(),
                        page.rows_left,
                    )
                } else {
                    0
                };
                let mut staged = StagedUtf8::new();
                let res = select_delta_bytes(
                    ctx.nullable,
                    ctx.levels,
                    d,
                    ctx.sel,
                    ctx.scratch,
                    ctx.batch,
                    |row| match row {
                        None => {
                            self.views.push(0);
                            Ok(DictEmit::Continue)
                        }
                        Some((at_opt, slice)) => {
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
                        }
                    },
                );
                if utf8 {
                    staged.flush()?;
                }
                res?
            }
        };
        Ok(MaskedStep::Done(consumed_rows))
    }

    fn decode_masked<'a>(
        &mut self,
        values: &mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
        mask: &ValueMask<'_>,
        ctl: &mut DecodeCtl<'_>,
    ) -> Result<MaskedStep> {
        let sel_vals = mask.vals.selected();
        if sel_vals == 0 {
            let total_vals = mask.vals.len();
            if total_vals > 0 {
                self.skip(values, total_vals)?;
            }
            if let Some(slots) = mask.slots.as_ref() {
                self.nulls(slots.len)?;
                ctl.batch.null(slots.len);
            }
            return Ok(MaskedStep::Done(0));
        }
        let out_slots = mask.slots.as_ref().map_or(sel_vals, |s| s.len);
        reserve(&mut self.views, out_slots)?;
        let start = self.views.len();
        let mut empty_levels = par1_kernel::levels::LevelDecoder::rle(&[], 0)?;
        let mut tmp_batch = crate::value::Batch::default();
        let outcome = self.select_page(
            values,
            &mut SelectCtl {
                nullable: false,
                levels: &mut empty_levels,
                page: ctl.page,
                sel: &mask.vals,
                scratch: ctl.scratch,
                scratch_keys: ctl.scratch_keys,
                batch: &mut tmp_batch,
            },
        )?;
        let MaskedStep::Done(consumed_rows) = outcome else {
            return Ok(MaskedStep::Fallback);
        };
        if consumed_rows < mask.vals.len() {
            return Err(ParquetError::general(
                "nested byte-view batch exceeded 2 GiB buffer limit during selective decode"
                    .to_string(),
            ));
        }
        if let Some(slots) = mask.slots.as_ref() {
            self.spread(start, slots, sel_vals)?;
            ctl.batch.bits(slots.bits, slots.len, slots.valid);
        } else {
            ctl.batch.valid(sel_vals);
        }
        Ok(MaskedStep::Done(sel_vals))
    }

    fn supports_dict_select(&self) -> bool {
        true
    }

    fn eval_select_dict_page<'a>(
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
