//! Minimal invariant-preserving byte-view buffer core ([`ViewBuf`]).
//!
//! [`ViewBuf`] is the sole owner of the `Vec<u128>` view descriptors,
//! backing-buffer table, `built` delta/repair scratch, `DirectPack` pooled
//! arena, and `finish_ir` (`Utf8Views::new_unchecked` /
//! `BinaryViews::new_unchecked`). Every mutating method and scoped writer
//! ([`PageViewWriter`], [`DirectPackWriter`], [`Utf8StagedSink`],
//! [`Utf8PageViewWriter`], [`PlainSectionWriter`]) preserves descriptor bounds,
//! 4-byte prefixes, and UTF-8 validity across errors and unwinds, and derives
//! inline lengths strictly from validated slices.

use std::mem::MaybeUninit;
use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};
use par1_ir::bit::WordMask;
use par1_ir::buffer::{ColumnPool, IrBuf};
use par1_ir::{BinaryViews, BitSlice, IrColumn, Utf8Views, Validity};
use par1_kernel::delta::{DeltaByteArrayDecoder, DeltaLengthDecoder};
use par1_kernel::dict::gather::{
    ViewDictionary, decode_dict_views, decode_dict_views_spaced, select_dict_views_dense_mask,
};
use par1_kernel::plain::decode_bytes::{decode_views_long, long_view};
use par1_kernel::rle::HybridDecoder;
use par1_kernel::spread::spread_in_place;
use par1_kernel::utf8::{validate_masked_u32, validate_run};

use super::arena::{PooledArena, inline_view_slice, outline_view_slice};
use super::buffer_table::{
    BufferOrigin, Retention, TableCheckpoint, ViewBufferTable, packed_overflow,
    too_many_view_buffers,
};
use super::plain_chunk::Utf8PlainChunk;
use super::plain_source::{plain_eof_prefix, plain_eof_value, try_read_frame};
use super::utf8_run::{INLINE_HIGH_MASK, StagedUtf8, invalid_utf8};
use super::{any_long, fit, takes_one};
use crate::col_ops::views::{AllValidSlots, ViewBufPlan, rewrite_view_buffers};
use crate::page::PagePool;
use crate::value::dict_filter::{DictLookup, DictSelectCtl, filter_select_dict_rows};
use crate::value::extent::{MAX_VIEW_BUF_INDEX, MAX_VIEW_OFFSET, checked_view_offset};
use crate::value::{BufMode, DictEmit, PageCtl, check_nulls_len, reserve};

const EMPTY_MASK_CAP: usize = 64;
const EMPTY_UTF8_FLUSH_BYTES: usize = 12 * 1024;

#[cold]
fn poisoned_error() -> ParquetError {
    ParquetError::general("view buffer poisoned after failed operation")
}

#[cold]
#[inline(never)]
fn reserve_one_view(views: &mut Vec<u128>) -> Result<()> {
    reserve(views, 1)
}

#[cold]
fn view_offset_overflow(len: usize) -> ParquetError {
    ParquetError::general_fmt(format_args!(
        "view offset overflows i32 for value of {len} bytes"
    ))
}

#[cold]
fn built_view_overflow(len: usize) -> ParquetError {
    ParquetError::general_fmt(format_args!(
        "built view value of {len} bytes overflows i32 offset"
    ))
}

/// Compaction action chosen by retention policy for one live backing buffer.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum CompactMode {
    Keep,
    Span,
    Pack,
}

struct TruncateOnDrop<'a> {
    views: &'a mut Vec<u128>,
    start: usize,
    committed: bool,
}

impl Drop for TruncateOnDrop<'_> {
    #[inline]
    fn drop(&mut self) {
        if !self.committed {
            self.views.truncate(self.start);
        }
    }
}

struct TransactionGuard<'a> {
    buf: &'a mut ViewBuf,
    views_len: usize,
    built_len: usize,
    table: TableCheckpoint,
    packed_slot: Option<u32>,
    committed: bool,
}

impl Drop for TransactionGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        if !self.committed {
            self.buf.views.truncate(self.views_len);
            self.buf.built.truncate(self.built_len);
            if self.buf.buffers.packed_index() == self.packed_slot {
                self.buf.buffers.rollback(self.table);
            }
        }
    }
}

/// Minimal descriptor + buffer-table + UTF-8-invariant container for `Utf8View`
/// and `BinaryView` columns.
pub(super) struct ViewBuf {
    views: Vec<u128>,
    buffers: ViewBufferTable,
    built: Vec<u8>,
    packed: PooledArena,
    is_utf8: bool,
    views_pooled: bool,
    poisoned: bool,
}

impl ViewBuf {
    pub(super) fn new(is_utf8: bool) -> Self {
        Self {
            views: Vec::new(),
            buffers: ViewBufferTable::default(),
            built: Vec::new(),
            packed: PooledArena::default(),
            is_utf8,
            views_pooled: false,
            poisoned: false,
        }
    }

    #[inline]
    pub(super) fn built_len(&self) -> usize {
        self.built.len()
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        self.views.len()
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.views.is_empty()
    }

    #[inline]
    pub(super) fn reserve_views(&mut self, additional: usize) -> Result<()> {
        reserve(&mut self.views, additional)
    }

    #[inline]
    pub(super) fn truncate_to(&mut self, len: usize) {
        self.views.truncate(len);
    }

    #[inline]
    pub(super) fn push_null(&mut self) -> Result<()> {
        if self.views.len() == self.views.capacity() {
            reserve(&mut self.views, 1)?;
        }
        self.views.push(0);
        Ok(())
    }

    #[inline]
    pub(super) fn push_nulls(&mut self, n: usize) -> Result<()> {
        reserve(&mut self.views, n)?;
        self.views.resize(self.views.len() + n, 0);
        Ok(())
    }

    #[inline]
    pub(super) fn push_empty(&mut self) -> Result<()> {
        self.push_null()
    }

    #[inline]
    pub(super) fn mark_page_kept(&mut self, page_id: u64) -> bool {
        self.buffers.mark_page_kept(page_id)
    }

    #[inline]
    pub(super) fn prepare_pool(&mut self, pool: &mut ColumnPool<'_>) {
        self.views_pooled = true;
        if self.views.is_empty() && self.views.capacity() == 0 {
            let views = pool.take_primary::<u128>();
            if views.capacity() > 0 {
                self.views = views;
            }
        }
        self.packed.prepare_pool(pool);
    }

    #[inline]
    pub(super) fn release_pool(&mut self, pool: &mut ColumnPool<'_>) {
        self.views_pooled = false;
        if self.views.is_empty() {
            let _ = pool.put_primary(std::mem::take(&mut self.views));
        }
        self.packed.release_pool(pool);
    }

    #[inline]
    fn seal_built(&mut self) {
        let built = &mut self.built;
        self.buffers
            .seal_built(|| IrBuf::from_vec(fit(std::mem::take(built))));
    }

    #[inline]
    fn seal_packed(&mut self, pool: Option<&Arc<PagePool>>) {
        self.packed.seal(&mut self.buffers, pool);
    }

    /// Runs `f` inside an atomic rollback transaction over `views`, `built`,
    /// and `buffers`.
    #[inline]
    pub(super) fn try_transaction<R>(
        &mut self,
        f: impl FnOnce(&mut Self) -> Result<R>,
    ) -> Result<R> {
        let (views_len, built_len) = (self.views.len(), self.built.len());
        let (table, packed_slot) = (self.buffers.checkpoint(), self.buffers.packed_index());
        let mut guard = TransactionGuard {
            buf: self,
            views_len,
            built_len,
            table,
            packed_slot,
            committed: false,
        };
        let res = f(guard.buf);
        if res.is_ok() {
            guard.committed = true;
        }
        res
    }

    /// Consumes accumulated views and backing buffers into an [`IrColumn`],
    /// rejecting any poisoned state.
    pub(super) fn finish_ir(
        &mut self,
        pool: Option<&Arc<PagePool>>,
        nulls: Option<Validity>,
    ) -> Result<IrColumn> {
        if self.poisoned {
            self.poisoned = false;
            self.views.clear();
            self.built.clear();
            self.seal_packed(pool);
            self.packed.clear_pool_mode();
            self.seal_built();
            let _ = self.buffers.take_raw_buffers();
            self.views_pooled = false;
            return Err(poisoned_error());
        }
        let pooled = std::mem::replace(&mut self.views_pooled, false);
        let raw_views = std::mem::take(&mut self.views);
        let views = if pooled { raw_views } else { fit(raw_views) };
        self.seal_packed(pool);
        self.packed.clear_pool_mode();
        self.seal_built();
        let buffers = self.buffers.take_raw_buffers();
        let len = views.len();
        check_nulls_len(len, nulls.as_ref())?;
        let views = IrBuf::from_vec(views);
        if self.is_utf8 {
            // SAFETY: [invariant] every ViewBuf entry point validated descriptor
            // bounds, inline length/padding, 4-byte prefix, and UTF-8 bytes, and
            // rolled back or poisoned any failed operation before finish_ir.
            #[expect(
                unsafe_code,
                reason = "avoids re-validating already verified UTF-8 byte views"
            )]
            let leaf = unsafe { Utf8Views::new_unchecked(views, buffers, 0, len) };
            Ok(IrColumn::from_utf8_view(leaf, nulls)?)
        } else {
            // SAFETY: [invariant] every ViewBuf entry point emitted in-bounds
            // descriptors with matching prefixes for `buffers`.
            #[expect(
                unsafe_code,
                reason = "avoids rescanning already constructed binary view descriptors"
            )]
            let leaf = unsafe { BinaryViews::new_unchecked(views, buffers, 0, len) };
            Ok(IrColumn::from_binary_view(leaf, nulls)?)
        }
    }

    /// Compacts sealed backing buffers according to `decide`, computing exact
    /// per-buffer live byte ranges internally so caller policies cannot drop
    /// live buffers or corrupt view offsets.
    pub(super) fn compact_buffers(
        &mut self,
        pool: Option<&Arc<PagePool>>,
        mut alloc_span: impl FnMut(usize, usize) -> Result<Vec<u8>>,
        mut alloc_pack: impl FnMut(usize) -> Result<Vec<u8>>,
        mut seal_arena: impl FnMut(Vec<u8>) -> IrBuf<u8>,
        mut decide: impl FnMut(BufferOrigin, Retention, usize, usize, usize, usize) -> CompactMode,
    ) -> Result<()> {
        if self.poisoned {
            return Err(poisoned_error());
        }
        self.seal_packed(pool);
        if self.buffers.is_empty() {
            return Ok(());
        }
        if self.buffers.all_kept() {
            self.buffers.clear_retention();
            return Ok(());
        }
        self.seal_built();
        let n_bufs = self.buffers.len();
        let (mut retained, mut min_off, mut max_end) = (
            vec![0usize; n_bufs],
            vec![usize::MAX; n_bufs],
            vec![0usize; n_bufs],
        );
        for &v in &self.views {
            let len = v as u32 as usize;
            if len > 12 {
                let (bi, off) = ((v >> 64) as u32 as usize, (v >> 96) as u32 as usize);
                retained[bi] = retained[bi].saturating_add(len);
                min_off[bi] = min_off[bi].min(off);
                max_end[bi] = max_end[bi].max(off.saturating_add(len));
            }
        }
        let mut modes = Vec::with_capacity(n_bufs);
        let mut any_work = false;
        for (i, (buf, origin, retention)) in self.buffers.iter_sealed().enumerate() {
            let mode = (retained[i] > 0).then(|| {
                decide(
                    origin,
                    retention,
                    buf.len(),
                    retained[i],
                    min_off[i],
                    max_end[i],
                )
            });
            any_work |= mode != Some(CompactMode::Keep);
            modes.push(mode);
        }
        if !any_work {
            self.buffers.clear_retention();
            return Ok(());
        }

        // Pre-allocate Span copies before mutating `self.buffers` or `self.views`.
        let mut span_copies: Vec<Option<(IrBuf<u8>, u32)>> = vec![None; n_bufs];
        for (i, ((buf, _, _), mode)) in self.buffers.iter_sealed().zip(&modes).enumerate() {
            let (lo, hi) = (min_off[i], max_end[i]);
            let span = hi.saturating_sub(lo);
            if *mode == Some(CompactMode::Span)
                && span > 0
                && hi <= buf.len()
                && let Some(base) = checked_view_offset(lo, 0)
            {
                let mut owned = alloc_span(span, retained[i])?;
                owned.extend_from_slice(&buf[lo..hi]);
                span_copies[i] = Some((seal_arena(owned), base));
            }
        }

        let old_slots = self.buffers.take_sealed_for_compaction();
        let mut old_bufs: Vec<Option<(IrBuf<u8>, BufferOrigin)>> = Vec::with_capacity(n_bufs);
        let mut plans = vec![ViewBufPlan::Drop; n_bufs];
        let mut new_buffers: Vec<Option<(IrBuf<u8>, BufferOrigin)>> = Vec::new();
        let mut sparse_total = 0usize;
        for (i, (buf, origin, _)) in old_slots.into_iter().enumerate() {
            match modes[i] {
                None => old_bufs.push(None),
                Some(CompactMode::Keep) => {
                    let Ok(new_idx) = ViewBufferTable::checked_index(new_buffers.len()) else {
                        self.views.clear();
                        self.poisoned = true;
                        return Err(too_many_view_buffers());
                    };
                    plans[i] = ViewBufPlan::Keep(new_idx);
                    new_buffers.push(Some((buf, origin)));
                    old_bufs.push(None);
                }
                Some(CompactMode::Span) if span_copies[i].is_some() => {
                    let Ok(new_idx) = ViewBufferTable::checked_index(new_buffers.len()) else {
                        self.views.clear();
                        self.poisoned = true;
                        return Err(too_many_view_buffers());
                    };
                    let (copied, base) = span_copies[i].take().expect("checked above");
                    new_buffers.push(Some((copied, BufferOrigin::Packed)));
                    plans[i] = ViewBufPlan::Span { new_idx, base };
                    old_bufs.push(None);
                }
                Some(CompactMode::Span | CompactMode::Pack) => {
                    plans[i] = ViewBufPlan::Pack;
                    sparse_total = sparse_total.saturating_add(retained[i]);
                    old_bufs.push(Some((buf, origin)));
                }
            }
        }

        let mut first_pack = true;
        if let Err(err) = rewrite_view_buffers(
            &mut self.views,
            AllValidSlots,
            &old_bufs,
            &plans,
            &mut new_buffers,
            MAX_VIEW_OFFSET,
            MAX_VIEW_BUF_INDEX,
            |slot| slot.as_ref().expect("packed slot retained").0.bytes(),
            || {
                if std::mem::take(&mut first_pack) && sparse_total > 0 {
                    alloc_pack(sparse_total.min(MAX_VIEW_OFFSET))
                } else {
                    Ok(Vec::new())
                }
            },
            |vec| Some((seal_arena(vec), BufferOrigin::Packed)),
            too_many_view_buffers,
        ) {
            self.views.clear();
            self.poisoned = true;
            return Err(err);
        }
        self.buffers.replace_sealed(
            new_buffers
                .into_iter()
                .map(|slot| slot.expect("compacted slot initialized")),
        );
        Ok(())
    }

    #[inline]
    fn with_page_views<R>(
        &mut self,
        page: &PageCtl<'_>,
        f: impl FnOnce(&mut Vec<u128>, bool, u32) -> Result<(R, Option<bool>)>,
    ) -> Result<R> {
        let retention = Retention::from_keep(page.buf_mode() == BufMode::Pin);
        let (index, registered) = self.buffers.page_slot(page.id())?;
        let start = self.views.len();
        let (res, long) = {
            let mut guard = TruncateOnDrop {
                views: &mut self.views,
                start,
                committed: false,
            };
            let out = f(guard.views, self.is_utf8, index)?;
            guard.committed = true;
            out
        };
        if !registered && long.unwrap_or_else(|| any_long(&self.views[start..])) {
            match self
                .buffers
                .register_page(page.id(), page.buffer().bytes().into(), retention)
            {
                Ok(pushed) => debug_assert_eq!(pushed, index),
                Err(err) => {
                    self.views.truncate(start);
                    return Err(err);
                }
            }
        } else if registered && retention == Retention::Keep {
            self.buffers.mark_kept(index);
        }
        Ok(res)
    }

    #[inline]
    fn with_dict_views<R>(
        &mut self,
        dict: &ViewDictionary,
        keep: bool,
        f: impl FnOnce(&mut Vec<u128>, u32) -> Result<R>,
    ) -> Result<R> {
        assert!(
            !self.is_utf8 || dict.is_utf8(),
            "non-UTF-8 ViewDictionary used with UTF-8 ViewBuf"
        );
        let shift = self
            .buffers
            .ensure_dict(dict.buffers(), Retention::from_keep(keep))?;
        let start = self.views.len();
        let mut guard = TruncateOnDrop {
            views: &mut self.views,
            start,
            committed: false,
        };
        let res = f(guard.views, shift)?;
        guard.committed = true;
        Ok(res)
    }

    #[inline]
    fn push_direct_pack_validated(
        &mut self,
        slice: &[u8],
        pool: Option<&Arc<PagePool>>,
        est: usize,
    ) -> Result<()> {
        if self.views.len() == self.views.capacity() {
            reserve(&mut self.views, 1)?;
        }
        if slice.len() <= 12 {
            self.views.push(inline_view_slice(slice, slice.len()));
            return Ok(());
        }
        let (buf_idx, offset) = self.packed.append(&mut self.buffers, pool, slice, est)?;
        self.views.push(outline_view_slice(slice, buf_idx, offset));
        Ok(())
    }

    #[inline]
    pub(super) fn push_binary_direct_pack(
        &mut self,
        slice: &[u8],
        pool: Option<&Arc<PagePool>>,
        est: usize,
    ) -> Result<()> {
        assert!(!self.is_utf8, "raw binary push on UTF-8 Views");
        self.push_direct_pack_validated(slice, pool, est)
    }

    #[inline]
    pub(super) fn push_utf8_chunk_direct_pack(
        &mut self,
        chunk: &Utf8PlainChunk<'_>,
        val_idx: usize,
        pool: Option<&Arc<PagePool>>,
        est: usize,
    ) -> Result<()> {
        let (_, slice) = chunk.validated_entry(val_idx);
        self.push_direct_pack_validated(slice, pool, est.max(slice.len()))
    }

    #[inline]
    fn push_page_long_validated(
        &mut self,
        page: &PageCtl<'_>,
        section_offset: usize,
        slice: &[u8],
        on_overflow: impl FnOnce(usize) -> ParquetError,
    ) -> Result<()> {
        let Some((abs_off, offset)) = page
            .values_start()
            .checked_add(section_offset)
            .and_then(|abs| checked_view_offset(abs, slice.len()).map(|off| (abs, off)))
        else {
            return Err(on_overflow(slice.len()));
        };
        let page_slice = &page.buffer().as_slice()[abs_off..abs_off + slice.len()];
        assert!(
            std::ptr::eq(slice.as_ptr(), page_slice.as_ptr()),
            "zero-copy UTF-8 slice does not alias page buffer"
        );
        reserve(&mut self.views, 1)?;
        let retention = Retention::from_keep(page.buf_mode() == BufMode::Pin);
        let buf_idx =
            self.buffers
                .ensure_page(page.id(), || page.buffer().bytes().into(), retention)?;
        self.views.push(long_view(page_slice, buf_idx, offset));
        Ok(())
    }

    #[inline]
    pub(super) fn push_str_inline(&mut self, s: &str) -> Result<()> {
        assert!(s.len() <= 12, "inline view string exceeds 12 bytes");
        reserve(&mut self.views, 1)?;
        self.views.push(inline_view_slice(s.as_bytes(), s.len()));
        Ok(())
    }

    #[inline]
    pub(super) fn push_page_str(
        &mut self,
        page: &PageCtl<'_>,
        section_offset: usize,
        s: &str,
        on_overflow: fn(usize) -> ParquetError,
    ) -> Result<()> {
        self.push_page_long_validated(page, section_offset, s.as_bytes(), on_overflow)
    }

    #[inline(always)]
    fn push_built_bytes(
        &mut self,
        slice: &[u8],
        max_built: usize,
        on_overflow: fn(usize) -> ParquetError,
    ) -> Result<bool> {
        let (start, len) = (self.built.len(), slice.len());
        if len <= max_built.saturating_sub(start)
            && let Some(buf_idx) = self.buffers.built_index()
            && self.built.capacity() - start >= len
            && self.views.len() < self.views.capacity()
            && start.saturating_add(len) <= MAX_VIEW_OFFSET
        {
            self.built.extend_from_slice(slice);
            self.views
                .push(outline_view_slice(slice, buf_idx, start as u32));
            return Ok(true);
        }
        self.push_built_bytes_slow(slice, max_built, on_overflow)
    }

    #[cold]
    #[inline(never)]
    fn push_built_bytes_slow(
        &mut self,
        slice: &[u8],
        max_built: usize,
        on_overflow: fn(usize) -> ParquetError,
    ) -> Result<bool> {
        assert!(slice.len() > 12, "built view value must exceed 12 bytes");
        let (start, len) = (self.built.len(), slice.len());
        if len > max_built.saturating_sub(start) {
            return Ok(false);
        }
        let offset = ViewBufferTable::checked_range(start, len).ok_or_else(|| on_overflow(len))?;
        let _ = self.buffers.built_or_next_index()?;
        if self.views.len() == self.views.capacity() {
            reserve(&mut self.views, 1)?;
        }
        reserve(&mut self.built, len)?;
        self.built.extend_from_slice(slice);
        let buf_idx = self.buffers.open_built()?;
        self.views.push(outline_view_slice(slice, buf_idx, offset));
        Ok(true)
    }

    #[inline]
    pub(super) fn push_built_str(
        &mut self,
        s: &str,
        max_built: usize,
        on_overflow: fn(usize) -> ParquetError,
    ) -> Result<bool> {
        if s.len() <= 12 {
            self.push_str_inline(s)?;
            return Ok(true);
        }
        self.push_built_bytes(s.as_bytes(), max_built, on_overflow)
    }

    #[inline]
    pub(super) fn reserve_and_extend_zeros(
        &mut self,
        total_slots: usize,
        init_count: usize,
    ) -> Result<usize> {
        let start = self.views.len();
        reserve(&mut self.views, total_slots)?;
        self.views.resize(start + init_count, 0);
        Ok(start)
    }

    #[inline(always)]
    fn scatter_validated(
        &mut self,
        bytes: &[u8],
        pool: Option<&Arc<PagePool>>,
        est: usize,
        start_view: usize,
        targets: &[(u32, u32)],
    ) -> Result<()> {
        let view = if bytes.len() <= 12 {
            inline_view_slice(bytes, bytes.len())
        } else {
            let (buf_idx, offset) = self.packed.append(&mut self.buffers, pool, bytes, est)?;
            outline_view_slice(bytes, buf_idx, offset)
        };
        let dst = &mut self.views[start_view..];
        for &(_, slot) in targets {
            dst[slot as usize] = view;
        }
        Ok(())
    }

    #[inline(always)]
    pub(super) fn scatter_str(
        &mut self,
        s: &str,
        pool: Option<&Arc<PagePool>>,
        est: usize,
        start_view: usize,
        targets: &[(u32, u32)],
    ) -> Result<()> {
        self.scatter_validated(s.as_bytes(), pool, est, start_view, targets)
    }

    #[inline(always)]
    pub(super) fn scatter_binary(
        &mut self,
        bytes: &[u8],
        pool: Option<&Arc<PagePool>>,
        est: usize,
        start_view: usize,
        targets: &[(u32, u32)],
    ) -> Result<()> {
        assert!(!self.is_utf8, "raw binary scatter on UTF-8 Views");
        self.scatter_validated(bytes, pool, est, start_view, targets)
    }

    #[inline(always)]
    pub(super) fn spread_in_place(&mut self, start: usize, validity: &BitSlice<'_>) -> Result<()> {
        spread_in_place(&mut self.views, start, validity)?;
        Ok(())
    }

    #[inline(never)]
    pub(super) fn decode_plain_direct_pack(
        &mut self,
        input: &[u8],
        n: usize,
        pool: Option<&Arc<PagePool>>,
        est: usize,
    ) -> Result<usize> {
        let (start, utf8) = (self.views.len(), self.is_utf8);
        let mut guard = TruncateOnDrop {
            views: &mut self.views,
            start,
            committed: false,
        };
        let consumed = self.packed.decode_plain_direct_pack_slice(
            &mut self.buffers,
            pool,
            guard.views,
            utf8,
            input,
            n,
            est,
        )?;
        guard.committed = true;
        Ok(consumed)
    }

    pub(super) fn decode_plain_page(
        &mut self,
        page: &PageCtl<'_>,
        pos: usize,
        data_len: usize,
        n: usize,
    ) -> Result<usize> {
        let base = page.values_start() + pos;
        let input = page
            .buffer()
            .as_slice()
            .get(base..page.values_start() + data_len)
            .unwrap_or_default();
        self.with_page_views(page, |views, utf8, index| {
            let (bytes, long) = decode_views_long(input, n, utf8, index, base, views)?;
            Ok((bytes, Some(long)))
        })
    }

    pub(super) fn decode_delta_length_page(
        &mut self,
        page: &PageCtl<'_>,
        d: &mut DeltaLengthDecoder<'_>,
        n: usize,
    ) -> Result<()> {
        self.with_page_views(page, |views, utf8, index| {
            d.decode_views(n, utf8, index, page.values_start(), views)?;
            Ok(((), None))
        })
    }

    pub(super) fn decode_delta_bytes(
        &mut self,
        d: &mut DeltaByteArrayDecoder<'_>,
        n: usize,
        max_built: usize,
    ) -> Result<usize> {
        let index = self.buffers.built_or_next_index()?;
        let (had, slots) = (self.built.len(), self.views.len());
        let room = max_built.saturating_sub(had);
        let res = (|| -> Result<usize> {
            let mut taken = d.decode_views(
                n,
                self.is_utf8,
                room,
                index,
                &mut self.built,
                &mut self.views,
            )?;
            if takes_one(taken, n, slots) {
                taken = d.decode_views(
                    1,
                    self.is_utf8,
                    usize::MAX,
                    index,
                    &mut self.built,
                    &mut self.views,
                )?;
            }
            if self.built.len() > had {
                self.buffers.open_built()?;
            }
            Ok(taken)
        })();
        if res.is_err() {
            self.views.truncate(slots);
            self.built.truncate(had);
        }
        res
    }

    pub(super) fn decode_dict_dense(
        &mut self,
        dict: &ViewDictionary,
        indices: &mut HybridDecoder<'_>,
        n: usize,
        keep: bool,
    ) -> Result<()> {
        self.with_dict_views(dict, keep, |views, shift| {
            decode_dict_views(indices, dict, shift, n, views)
        })
    }

    pub(super) fn decode_dict_spaced(
        &mut self,
        dict: &ViewDictionary,
        indices: &mut HybridDecoder<'_>,
        validity: &BitSlice<'_>,
        keep: bool,
    ) -> Result<()> {
        self.with_dict_views(dict, keep, |views, shift| {
            decode_dict_views_spaced(indices, dict, shift, validity, views)
        })
    }

    pub(super) fn select_dict_dense_mask(
        &mut self,
        dict: &ViewDictionary,
        indices: &mut HybridDecoder<'_>,
        mask: WordMask<'_>,
        keep: bool,
    ) -> Result<usize> {
        self.with_dict_views(dict, keep, |views, shift| {
            select_dict_views_dense_mask(indices, dict, shift, mask, views)
        })
    }

    pub(super) fn gather_dict_keys(
        &mut self,
        dict: &ViewDictionary,
        keys: &[u32],
        slots: usize,
        slots_validity: Option<BitSlice<'_>>,
    ) -> Result<()> {
        if keys.is_empty() {
            return self.push_nulls(slots);
        }
        self.with_dict_views(dict, false, |views, shift| {
            let (shift_hi, entries, start) = (u128::from(shift) << 64, dict.views(), views.len());
            reserve(views, slots)?;
            for &k in keys {
                let &v = entries.get(k as usize).ok_or_else(|| {
                    ParquetError::general_fmt(format_args!(
                        "dictionary index {k} out of range for dictionary of {} entries",
                        entries.len()
                    ))
                })?;
                views.push(if v as u32 > 12 { v + shift_hi } else { v });
            }
            if let Some(mask) = slots_validity {
                let mask = mask.verify();
                assert_eq!(mask.len(), slots);
                assert_eq!(mask.valid_count(), keys.len());
                spread_in_place(views, start, &mask)?;
            }
            Ok(())
        })
    }

    pub(super) fn filter_select_dict(
        &mut self,
        dict: &ViewDictionary,
        indices: &mut HybridDecoder<'_>,
        ctx: &mut DictSelectCtl<'_, '_>,
    ) -> Result<()> {
        struct ShiftedViews<'a>(&'a [u128], u128);
        impl DictLookup for ShiftedViews<'_> {
            type Out = u128;
            #[inline(always)]
            fn len(&self) -> usize {
                self.0.len()
            }
            #[inline(always)]
            fn get(&self, k: u32) -> u128 {
                let v = self.0[k as usize];
                if v as u32 > 12 { v + self.1 } else { v }
            }
        }
        self.with_dict_views(dict, false, |views, shift| {
            if shift == 0 || dict.buffers().is_empty() {
                filter_select_dict_rows(indices, dict.views(), views, ctx)
            } else {
                let shifted = ShiftedViews(dict.views(), u128::from(shift) << 64);
                filter_select_dict_rows(indices, &shifted, views, ctx)
            }
        })
    }

    #[inline]
    fn flush_packed_utf8(&self, mark: &mut usize) -> Result<()> {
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

    #[inline(always)]
    fn push_direct_pack_isolated(
        &mut self,
        slice: &[u8],
        pool: Option<&Arc<PagePool>>,
        est: usize,
        packed_mark: &mut usize,
        staged_inline: &mut StagedUtf8,
    ) -> Result<()> {
        let (need_utf8, len) = (self.is_utf8, slice.len());
        if len <= 12 {
            let view = inline_view_slice(slice, len);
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
            self.packed.extend_within_cap(slice, need_nul);
            self.views
                .push(outline_view_slice(slice, buf_idx, start as u32));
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
        self.push_direct_pack_isolated_slow(slice, pool, est, need_utf8, packed_mark, staged_inline)
    }

    #[cold]
    #[inline(never)]
    fn push_direct_pack_isolated_slow(
        &mut self,
        slice: &[u8],
        pool: Option<&Arc<PagePool>>,
        est: usize,
        need_utf8: bool,
        packed_mark: &mut usize,
        staged_inline: &mut StagedUtf8,
    ) -> Result<()> {
        assert!(slice.len() > 12, "slow path expects out-of-line value");
        if self.views.len() == self.views.capacity() {
            reserve(&mut self.views, 1)?;
        }
        let need_nul = need_utf8 && slice[slice.len() - 1] >= 0x80;
        let alloc_len = slice.len().checked_add(usize::from(need_nul));
        if alloc_len.is_none_or(|n| self.packed.would_overflow(&self.buffers, n)) {
            if need_utf8 {
                staged_inline.flush()?;
                self.flush_packed_utf8(packed_mark)?;
            }
            if self.buffers.packed_index().is_some() {
                self.seal_packed(pool);
                *packed_mark = 0;
            }
        }
        let Some(alloc_len) = alloc_len.filter(|&n| n <= MAX_VIEW_OFFSET) else {
            if need_utf8 && !validate_run(slice) {
                return Err(invalid_utf8());
            }
            return Err(packed_overflow(slice.len()));
        };
        let buf_idx = self
            .packed
            .ensure_room(&mut self.buffers, pool, alloc_len, est)?;
        let start = self.packed.len();
        let offset = ViewBufferTable::checked_range(start, slice.len())
            .ok_or_else(|| packed_overflow(slice.len()))?;
        let was_clean = !need_utf8 && *packed_mark == start;
        self.packed.extend_within_cap(slice, need_nul);
        if was_clean {
            *packed_mark = self.packed.len();
        } else if need_utf8 && self.packed.len() - *packed_mark >= (64 << 10) {
            staged_inline.flush()?;
            self.flush_packed_utf8(packed_mark)?;
        }
        self.views.push(outline_view_slice(slice, buf_idx, offset));
        Ok(())
    }

    #[inline]
    pub(super) fn direct_pack_writer<'a>(
        &'a mut self,
        pool: Option<&'a Arc<PagePool>>,
    ) -> DirectPackWriter<'a> {
        DirectPackWriter { buf: self, pool }
    }

    /// Opens a scoped zero-copy page writer borrowing `self` and `page`.
    #[inline]
    pub(super) fn page_writer<'a>(
        &'a mut self,
        page: &'a PageCtl<'a>,
    ) -> Result<PageViewWriter<'a>> {
        let keep = page.buf_mode() == BufMode::Pin;
        let (index, registered) = self.buffers.page_slot(page.id())?;
        if registered && keep {
            self.buffers.mark_kept(index);
        }
        Ok(PageViewWriter {
            buf: self,
            page,
            index,
            registered,
            keep,
            any_long: false,
        })
    }

    /// Opens a scoped bulk-SIMD staged writer over `self`.
    ///
    /// Any validation failure, intermediate error (even if swallowed by `f`),
    /// or unwind rolls back every view and built byte appended inside the scope.
    #[inline]
    pub(super) fn with_staged<R>(
        &mut self,
        pool: Option<&Arc<PagePool>>,
        f: impl FnOnce(&mut Utf8StagedSink<'_>) -> Result<R>,
    ) -> Result<R> {
        let (start_views, start_built, packed_mark) =
            (self.views.len(), self.built.len(), self.packed.len());
        let mut sink = Utf8StagedSink {
            buf: self,
            pool,
            staged: StagedUtf8::new(),
            packed_mark,
            start_views,
            start_built,
            poisoned: false,
            committed: false,
        };
        let res = f(&mut sink);
        let (staged_res, packed_res) = if sink.buf.is_utf8 {
            (
                sink.staged.flush(),
                sink.buf.flush_packed_utf8(&mut sink.packed_mark),
            )
        } else {
            (Ok(()), Ok(()))
        };
        match (staged_res, packed_res, res, sink.poisoned) {
            (Ok(()), Ok(()), Ok(val), false) => {
                sink.committed = true;
                Ok(val)
            }
            (Err(err), _, _, _) | (_, Err(err), _, _) | (_, _, Err(err), _) => {
                sink.buf.views.truncate(start_views);
                sink.buf.built.truncate(start_built);
                sink.committed = true;
                Err(err)
            }
            (Ok(()), Ok(()), Ok(_), true) => {
                sink.buf.views.truncate(start_views);
                sink.buf.built.truncate(start_built);
                sink.committed = true;
                Err(invalid_utf8())
            }
        }
    }
}

/// Borrowed `DirectPack` writer over a [`ViewBuf`] and its optional [`PagePool`].
pub(crate) struct DirectPackWriter<'a> {
    buf: &'a mut ViewBuf,
    pool: Option<&'a Arc<PagePool>>,
}

impl DirectPackWriter<'_> {
    #[inline(always)]
    pub(crate) fn is_utf8(&self) -> bool {
        self.buf.is_utf8
    }

    #[inline(always)]
    pub(super) fn len(&self) -> usize {
        self.buf.len()
    }

    #[inline(always)]
    pub(super) fn truncate_to(&mut self, len: usize) {
        self.buf.truncate_to(len);
    }

    #[inline(always)]
    pub(crate) fn push_null(&mut self) -> Result<()> {
        self.buf.push_null()
    }

    #[inline(always)]
    pub(super) fn push_nulls(&mut self, n: usize) -> Result<()> {
        self.buf.push_nulls(n)
    }

    #[inline(always)]
    pub(crate) fn push_empty(&mut self) -> Result<()> {
        self.buf.push_empty()
    }

    #[inline(always)]
    pub(crate) fn push_binary(&mut self, slice: &[u8], est: usize) -> Result<()> {
        self.buf.push_binary_direct_pack(slice, self.pool, est)
    }

    #[inline(always)]
    pub(crate) fn push_utf8_chunk_entry(
        &mut self,
        chunk: &Utf8PlainChunk<'_>,
        val_idx: usize,
        est: usize,
    ) -> Result<()> {
        self.buf
            .push_utf8_chunk_direct_pack(chunk, val_idx, self.pool, est)
    }

    #[inline]
    pub(super) fn with_staged<R>(
        &mut self,
        f: impl FnOnce(&mut Utf8StagedSink<'_>) -> Result<R>,
    ) -> Result<R> {
        self.buf.with_staged(self.pool, f)
    }
}

/// Scoped bulk-SIMD staged writer over [`ViewBuf`].
///
/// Batches bulk SIMD UTF-8 validation across scattered rows (`StagedUtf8` for
/// rejected, inline, and `DELTA`/overflow values, plus direct `packed` arena
/// validation for `DirectPack` `> 12B` strings). Any intermediate error poisons
/// the scope so even swallowed errors roll back every view appended inside it.
pub(crate) struct Utf8StagedSink<'a> {
    buf: &'a mut ViewBuf,
    pool: Option<&'a Arc<PagePool>>,
    staged: StagedUtf8,
    packed_mark: usize,
    start_views: usize,
    start_built: usize,
    poisoned: bool,
    committed: bool,
}

impl Utf8StagedSink<'_> {
    #[inline(always)]
    fn track<T>(&mut self, res: Result<T>) -> Result<T> {
        if res.is_err() {
            self.poisoned = true;
        }
        res
    }

    #[inline(always)]
    pub(crate) fn stage_rejected(&mut self, slice: &[u8]) -> Result<()> {
        if self.buf.is_utf8 {
            let res = self.staged.push(slice);
            self.track(res)
        } else {
            Ok(())
        }
    }

    #[inline(always)]
    pub(crate) fn push_null(&mut self) -> Result<()> {
        let res = self.buf.push_null();
        self.track(res)
    }

    #[inline(always)]
    pub(super) fn push_nulls(&mut self, n: usize) -> Result<()> {
        let res = self.buf.push_nulls(n);
        self.track(res)
    }

    #[inline(always)]
    pub(crate) fn push_empty(&mut self) -> Result<()> {
        let res = self.buf.push_empty();
        self.track(res)
    }

    #[inline(always)]
    pub(crate) fn push_direct_pack(&mut self, slice: &[u8], est: usize) -> Result<()> {
        let res = self.buf.push_direct_pack_isolated(
            slice,
            self.pool,
            est,
            &mut self.packed_mark,
            &mut self.staged,
        );
        self.track(res)
    }

    #[cold]
    #[inline(never)]
    fn on_staged_error(&mut self, slice: &[u8], err: ParquetError) -> ParquetError {
        self.poisoned = true;
        if self.buf.is_utf8 && !validate_run(slice) {
            invalid_utf8()
        } else {
            err
        }
    }

    /// Appends a `DELTA` or overflow-offset `PLAIN` value (inline, zero-copy
    /// page view, or `built` buffer) and stages it for bulk UTF-8 validation.
    #[inline(always)]
    pub(super) fn push_page_or_built(
        &mut self,
        page: &PageCtl<'_>,
        section_offset: Option<usize>,
        slice: &[u8],
        max_built: usize,
    ) -> Result<DictEmit> {
        let len = slice.len();
        if len <= 12 {
            let view = inline_view_slice(slice, len);
            if self.buf.views.len() == self.buf.views.capacity()
                && let Err(err) = reserve_one_view(&mut self.buf.views)
            {
                return Err(self.on_staged_error(slice, err));
            }
            self.buf.views.push(view);
            if self.buf.is_utf8 && (view & INLINE_HIGH_MASK) != 0 {
                let res = self.staged.push(slice);
                self.track(res)?;
            }
            return Ok(DictEmit::Continue);
        }
        if let Some(at) = section_offset {
            if let Err(err) =
                self.buf
                    .push_page_long_validated(page, at, slice, view_offset_overflow)
            {
                return Err(self.on_staged_error(slice, err));
            }
            if self.buf.is_utf8 {
                let res = self.staged.push(slice);
                self.track(res)?;
            }
            return Ok(DictEmit::Continue);
        }
        let limit = if self.buf.views.is_empty() {
            MAX_VIEW_OFFSET
        } else {
            max_built
        };
        match self.buf.push_built_bytes(slice, limit, built_view_overflow) {
            Ok(true) => {
                if self.buf.is_utf8 {
                    let res = self.staged.push(slice);
                    self.track(res)?;
                }
                Ok(DictEmit::Continue)
            }
            Ok(false) if !self.buf.views.is_empty() => Ok(DictEmit::Stop),
            Ok(false) => Err(self.on_staged_error(slice, built_view_overflow(len))),
            Err(err) => Err(self.on_staged_error(slice, err)),
        }
    }

    #[inline]
    fn flush_pending(&mut self) -> Result<()> {
        if self.poisoned {
            return Err(invalid_utf8());
        }
        if self.buf.is_utf8 {
            if let Err(err) = self.staged.flush() {
                self.poisoned = true;
                return Err(err);
            }
            if let Err(err) = self.buf.flush_packed_utf8(&mut self.packed_mark) {
                self.poisoned = true;
                return Err(err);
            }
        }
        Ok(())
    }

    #[inline]
    pub(super) fn decode_plain_run(&mut self, input: &[u8], n: usize, est: usize) -> Result<usize> {
        self.flush_pending()?;
        let res = self.buf.decode_plain_direct_pack(input, n, self.pool, est);
        self.packed_mark = self.buf.packed.len();
        self.track(res)
    }

    /// Flushes all pending staged and packed UTF-8 bytes and runs `f` against
    /// a borrowed [`DirectPackWriter`].
    #[inline]
    pub(crate) fn with_flushed<R>(
        &mut self,
        f: impl FnOnce(&mut DirectPackWriter<'_>) -> Result<R>,
    ) -> Result<R> {
        self.flush_pending()?;
        let mut dp = DirectPackWriter {
            buf: self.buf,
            pool: self.pool,
        };
        let res = f(&mut dp);
        self.packed_mark = self.buf.packed.len();
        self.track(res)
    }
}

impl Drop for Utf8StagedSink<'_> {
    #[inline]
    fn drop(&mut self) {
        if !self.committed {
            self.buf.views.truncate(self.start_views);
            self.buf.built.truncate(self.start_built);
        }
    }
}

/// Scoped zero-copy page writer borrowing a [`ViewBuf`] and its [`PageCtl`].
///
/// Exclusively borrowing [`ViewBuf`] makes cross-instance slot reuse and
/// concurrent compaction/finalization compile-time borrow-checker errors.
pub(crate) struct PageViewWriter<'a> {
    buf: &'a mut ViewBuf,
    page: &'a PageCtl<'a>,
    index: u32,
    registered: bool,
    keep: bool,
    any_long: bool,
}

impl PageViewWriter<'_> {
    #[inline(always)]
    pub(crate) fn is_utf8(&self) -> bool {
        self.buf.is_utf8
    }

    #[inline(always)]
    pub(crate) fn any_long(&self) -> bool {
        self.any_long
    }

    #[inline(always)]
    pub(super) fn len(&self) -> usize {
        self.buf.len()
    }

    #[inline(always)]
    pub(super) fn truncate_to(&mut self, len: usize) {
        self.buf.truncate_to(len);
    }

    #[inline(always)]
    pub(crate) fn push_null(&mut self) -> Result<()> {
        self.buf.push_null()
    }

    #[inline(always)]
    pub(crate) fn push_empty(&mut self) -> Result<()> {
        self.buf.push_empty()
    }

    #[cold]
    #[inline(never)]
    fn register_page(&mut self) -> Result<()> {
        let retention = Retention::from_keep(self.keep);
        let idx = self.buf.buffers.ensure_page(
            self.page.id(),
            || self.page.buffer().bytes().into(),
            retention,
        )?;
        self.index = idx;
        self.registered = true;
        Ok(())
    }

    #[inline(always)]
    fn push_slice_validated(
        &mut self,
        tail: &[u8],
        start: usize,
        len: usize,
        expected_ptr: Option<*const u8>,
    ) -> Result<()> {
        if self.buf.views.len() == self.buf.views.capacity() {
            reserve_one_view(&mut self.buf.views)?;
        }
        if len <= 12 {
            self.buf.views.push(inline_view_slice(tail, len));
            return Ok(());
        }
        self.any_long = true;
        if !self.registered {
            self.register_page()?;
        }
        let abs_off = self
            .page
            .values_start()
            .checked_add(start)
            .expect("zero-copy view offset overflow");
        let offset =
            checked_view_offset(abs_off, len).expect("zero-copy view offset must fit in i32");
        let slice = &self.page.buffer().as_slice()[abs_off..abs_off + len];
        if let Some(ptr) = expected_ptr {
            assert!(
                std::ptr::eq(ptr, slice.as_ptr()),
                "zero-copy UTF-8 slice does not alias page buffer"
            );
        }
        self.buf.views.push(long_view(slice, self.index, offset));
        Ok(())
    }

    /// Appends a raw binary slice `data[start..start + len]` inside this page.
    #[inline(always)]
    pub(crate) fn push_binary_slice(
        &mut self,
        data: &[u8],
        start: usize,
        len: usize,
    ) -> Result<()> {
        assert!(!self.buf.is_utf8, "raw binary push on UTF-8 Views");
        let tail = &data[start..];
        let _ = &tail[..len];
        self.push_slice_validated(tail, start, len, None)
    }

    /// Appends validated entry `val_idx` of a [`Utf8PlainChunk`] aliasing this
    /// page, deriving inline lengths strictly from the validated chunk slice.
    #[inline(always)]
    pub(crate) fn push_utf8_chunk_entry(
        &mut self,
        chunk: &Utf8PlainChunk<'_>,
        val_idx: usize,
    ) -> Result<()> {
        let (abs_start, tail, len) = chunk.validated_entry_tail(val_idx);
        self.push_slice_validated(tail, abs_start, len, Some(tail.as_ptr()))
    }

    /// Opens a scoped zero-copy section writer after verifying once that
    /// `source_data` aliases `self.page.buffer()` within [`MAX_VIEW_OFFSET`],
    /// hoisting page bounds, alias, and slot-registration checks out of the
    /// per-value loop.
    #[inline]
    pub(super) fn with_staged_section<R>(
        &mut self,
        source_data: &[u8],
        f: impl FnOnce(&mut Utf8PageSectionWriter<'_, '_>) -> Result<R>,
    ) -> Result<R> {
        let base = self.page.values_start();
        let page_bytes = self.page.buffer().as_slice();
        let end_off = base
            .checked_add(source_data.len())
            .filter(|&e| e <= page_bytes.len() && e <= MAX_VIEW_OFFSET)
            .expect("zero-copy PLAIN section exceeds page bounds");
        let page_section = &page_bytes[base..end_off];
        assert!(
            std::ptr::eq(source_data.as_ptr(), page_section.as_ptr()),
            "zero-copy PLAIN section does not alias page buffer"
        );
        let buf_idx = self.index;
        let is_utf8 = self.buf.is_utf8;
        let start_views = self.buf.views.len();
        let (res, staged_res, poisoned, any_long) = {
            let mut sec = Utf8PageSectionWriter {
                views: &mut self.buf.views,
                page_section,
                base,
                buf_idx,
                is_utf8,
                staged: StagedUtf8::new(),
                start_views,
                any_long: false,
                poisoned: false,
                committed: false,
            };
            let res = f(&mut sec);
            let staged_res = if is_utf8 { sec.staged.flush() } else { Ok(()) };
            let (poisoned, any_long) = (sec.poisoned, sec.any_long);
            if staged_res.is_ok() && res.is_ok() && !poisoned {
                sec.committed = true;
            }
            (res, staged_res, poisoned, any_long)
        };
        match (staged_res, res, poisoned) {
            (Ok(()), Ok(val), false) => {
                if any_long {
                    self.any_long = true;
                    if !self.registered {
                        if let Err(err) = self.register_page() {
                            self.buf.views.truncate(start_views);
                            return Err(err);
                        }
                        assert_eq!(self.index, buf_idx);
                    }
                }
                Ok(val)
            }
            (Err(err), _, _) | (_, Err(err), _) => Err(err),
            (Ok(()), Ok(_), true) => Err(invalid_utf8()),
        }
    }

    /// Opens a scoped bulk-SIMD staged writer over this zero-copy page writer.
    #[inline]
    pub(crate) fn with_staged<R>(
        &mut self,
        f: impl FnOnce(&mut Utf8PageViewWriter<'_, '_>) -> Result<R>,
    ) -> Result<R> {
        let start_views = self.buf.views.len();
        let mut staged = Utf8PageViewWriter {
            writer: self,
            staged: StagedUtf8::new(),
            start_views,
            poisoned: false,
            committed: false,
        };
        let res = f(&mut staged);
        let staged_res = if staged.writer.buf.is_utf8 {
            staged.staged.flush()
        } else {
            Ok(())
        };
        match (staged_res, res, staged.poisoned) {
            (Ok(()), Ok(val), false) => {
                staged.committed = true;
                Ok(val)
            }
            (Err(err), _, _) | (_, Err(err), _) => {
                staged.writer.buf.views.truncate(start_views);
                staged.committed = true;
                Err(err)
            }
            (Ok(()), Ok(_), true) => {
                staged.writer.buf.views.truncate(start_views);
                staged.committed = true;
                Err(invalid_utf8())
            }
        }
    }

    /// Runs `f` over a bounded spare-capacity [`PlainSectionWriter`] when
    /// `source_avail` aliases `self.page.buffer()` within [`MAX_VIEW_OFFSET`]
    /// and `rows` spare slots are already reserved.
    #[inline]
    pub(super) fn with_plain_section<R>(
        &mut self,
        source_avail: &[u8],
        pos: usize,
        rows: usize,
        validate_utf8: bool,
        f: impl FnOnce(&mut PlainSectionWriter<'_>) -> Result<R>,
    ) -> Option<Result<R>> {
        if self.buf.views.capacity() - self.buf.views.len() < rows {
            return None;
        }
        let values_start = self.page.values_start();
        let end_off = values_start.checked_add(source_avail.len())?;
        if end_off > self.page.buffer().len() || end_off > MAX_VIEW_OFFSET {
            return None;
        }
        let page_section = &self.page.buffer().as_slice()[values_start..end_off];
        if !std::ptr::eq(source_avail.as_ptr(), page_section.as_ptr())
            || source_avail.len() != page_section.len()
        {
            return None;
        }
        if !self.registered {
            let (index, registered) = match self.buf.buffers.page_slot(self.page.id()) {
                Ok(v) => v,
                Err(err) => return Some(Err(err)),
            };
            self.index = index;
            self.registered = registered;
            if registered && self.keep {
                self.buf.buffers.mark_kept(index);
            }
        }
        let written_index = self.index;
        let validate_utf8 = validate_utf8 || self.buf.is_utf8;
        let start_len = self.buf.views.len();
        let (res, flush_res, poisoned, any_long, written) = {
            let spare = &mut self.buf.views.spare_capacity_mut()[..rows];
            let mut cursor = PlainSectionWriter {
                page_section,
                pos,
                run: pos,
                masked: [0; EMPTY_MASK_CAP],
                masked_len: 0,
                validate_utf8,
                base: values_start,
                index: written_index,
                spare,
                written: 0,
                any_long: false,
                poisoned: false,
                last_frame: None,
            };
            let res = f(&mut cursor);
            let flush_res = cursor.flush_utf8();
            (
                res,
                flush_res,
                cursor.poisoned,
                cursor.any_long,
                cursor.written,
            )
        };
        match (flush_res, res, poisoned) {
            (Ok(()), Ok(val), false) => {
                // SAFETY: [local] `PlainSectionWriter` initialized `spare[..written]` (`written <= rows`).
                #[expect(
                    unsafe_code,
                    reason = "commits validated views written into reserved Vec spare capacity"
                )]
                unsafe {
                    self.buf.views.set_len(start_len + written);
                }
                if any_long {
                    self.any_long = true;
                    if !self.registered {
                        if let Err(err) = self.register_page() {
                            self.buf.views.truncate(start_len);
                            return Some(Err(err));
                        }
                        assert_eq!(self.index, written_index);
                    }
                }
                Some(Ok(val))
            }
            (Err(err), _, _) | (_, Err(err), _) => Some(Err(err)),
            (Ok(()), Ok(_), true) => Some(Err(invalid_utf8())),
        }
    }
}

/// Scoped staged writer over a [`PageViewWriter`] with bulk SIMD UTF-8
/// validation, atomic rollback, and poison-on-error semantics.
pub(crate) struct Utf8PageViewWriter<'w, 'p> {
    writer: &'w mut PageViewWriter<'p>,
    staged: StagedUtf8,
    start_views: usize,
    poisoned: bool,
    committed: bool,
}

impl<'p> Utf8PageViewWriter<'_, 'p> {
    #[inline(always)]
    fn track<T>(&mut self, res: Result<T>) -> Result<T> {
        if res.is_err() {
            self.poisoned = true;
        }
        res
    }

    #[inline(always)]
    pub(crate) fn stage_rejected(&mut self, slice: &[u8]) -> Result<()> {
        if self.writer.buf.is_utf8 {
            let res = self.staged.push(slice);
            self.track(res)
        } else {
            Ok(())
        }
    }

    #[inline(always)]
    pub(crate) fn push_null(&mut self) -> Result<()> {
        let res = self.writer.push_null();
        self.track(res)
    }

    #[inline(always)]
    pub(crate) fn push_empty(&mut self) -> Result<()> {
        let res = self.writer.push_empty();
        self.track(res)
    }

    #[inline(always)]
    pub(crate) fn push_page_slice(&mut self, data: &[u8], start: usize, len: usize) -> Result<()> {
        let tail = &data[start..];
        let slice = &tail[..len];
        if len <= 12 {
            let view = inline_view_slice(tail, len);
            if self.writer.buf.views.len() == self.writer.buf.views.capacity() {
                let res = reserve_one_view(&mut self.writer.buf.views);
                self.track(res)?;
            }
            self.writer.buf.views.push(view);
            if self.writer.buf.is_utf8 && (view & INLINE_HIGH_MASK) != 0 {
                let res = self.staged.push(slice);
                self.track(res)?;
            }
            return Ok(());
        }
        if self.writer.buf.is_utf8
            && let Err(err) = self.staged.push(slice)
        {
            self.poisoned = true;
            return Err(err);
        }
        let expected_ptr = self.writer.buf.is_utf8.then_some(slice.as_ptr());
        let res = self
            .writer
            .push_slice_validated(tail, start, slice.len(), expected_ptr);
        self.track(res)
    }

    #[inline]
    pub(crate) fn with_flushed<R>(
        &mut self,
        f: impl FnOnce(&mut PageViewWriter<'p>) -> Result<R>,
    ) -> Result<R> {
        if self.poisoned {
            return Err(invalid_utf8());
        }
        if self.writer.buf.is_utf8
            && let Err(err) = self.staged.flush()
        {
            self.poisoned = true;
            return Err(err);
        }
        let res = f(self.writer);
        self.track(res)
    }
}

impl Drop for Utf8PageViewWriter<'_, '_> {
    #[inline]
    fn drop(&mut self) {
        if !self.committed {
            self.writer.buf.views.truncate(self.start_views);
        }
    }
}

/// Scoped zero-copy `PLAIN` section writer opened by
/// [`PageViewWriter::with_staged_section`] after verifying page aliasing and
/// [`MAX_VIEW_OFFSET`] bounds once at entry.
pub(super) struct Utf8PageSectionWriter<'w, 's> {
    views: &'w mut Vec<u128>,
    page_section: &'s [u8],
    base: usize,
    buf_idx: u32,
    is_utf8: bool,
    staged: StagedUtf8,
    start_views: usize,
    any_long: bool,
    poisoned: bool,
    committed: bool,
}

impl Utf8PageSectionWriter<'_, '_> {
    #[inline(always)]
    fn track<T>(&mut self, res: Result<T>) -> Result<T> {
        if res.is_err() {
            self.poisoned = true;
        }
        res
    }

    /// Appends one zero-copy or inline view for `self.page_section[start..start + len]`.
    #[inline(always)]
    pub(super) fn push_entry(&mut self, start: usize, len: usize) -> Result<()> {
        let tail = &self.page_section[start..];
        let slice = &tail[..len];
        if self.views.len() == self.views.capacity() {
            let res = reserve_one_view(self.views);
            self.track(res)?;
        }
        if len <= 12 {
            let view = inline_view_slice(tail, len);
            self.views.push(view);
            if self.is_utf8 && (view & INLINE_HIGH_MASK) != 0 {
                let res = self.staged.push(slice);
                self.track(res)?;
            }
            return Ok(());
        }
        self.any_long = true;
        if self.is_utf8 {
            let res = self.staged.push(slice);
            self.track(res)?;
        }
        self.views.push(outline_view_slice(
            slice,
            self.buf_idx,
            (self.base + start) as u32,
        ));
        Ok(())
    }

    /// Flushes staged UTF-8 bytes and bulk-decodes `count` consecutive `PLAIN`
    /// values from `self.page_section[*pos..]`.
    #[inline(never)]
    pub(super) fn decode_plain_run(&mut self, pos: &mut usize, count: usize) -> Result<()> {
        if self.poisoned {
            return Err(invalid_utf8());
        }
        if self.is_utf8 {
            let res = self.staged.flush();
            self.track(res)?;
        }
        let p = *pos;
        let input = self.page_section.get(p..).unwrap_or_default();
        let res = decode_views_long(
            input,
            count,
            self.is_utf8,
            self.buf_idx,
            self.base + p,
            self.views,
        );
        let (bytes, long) = self.track(res)?;
        *pos = p + bytes;
        self.any_long |= long;
        Ok(())
    }
}

impl Drop for Utf8PageSectionWriter<'_, '_> {
    #[inline]
    fn drop(&mut self) {
        if !self.committed {
            self.views.truncate(self.start_views);
        }
    }
}

/// Safe, bounded spare-capacity `PLAIN` zero-copy section scanner owned by
/// [`PageViewWriter::with_plain_section`].
pub(super) struct PlainSectionWriter<'a> {
    page_section: &'a [u8],
    pos: usize,
    run: usize,
    masked: [usize; EMPTY_MASK_CAP],
    masked_len: usize,
    validate_utf8: bool,
    base: usize,
    index: u32,
    spare: &'a mut [MaybeUninit<u128>],
    written: usize,
    any_long: bool,
    poisoned: bool,
    last_frame: Option<(usize, usize)>,
}

impl PlainSectionWriter<'_> {
    #[inline(always)]
    pub(super) fn pos(&self) -> usize {
        self.pos
    }

    #[inline(always)]
    pub(super) fn written(&self) -> usize {
        self.written
    }

    #[inline]
    fn flush_utf8(&mut self) -> Result<()> {
        if self.validate_utf8 && self.pos > self.run {
            let ok = validate_masked_u32(
                &self.page_section[self.run..self.pos],
                &self.masked[..self.masked_len],
            );
            self.run = self.pos;
            self.masked_len = 0;
            if !ok {
                self.poisoned = true;
                return Err(invalid_utf8());
            }
        }
        Ok(())
    }

    #[inline(always)]
    pub(super) fn maybe_flush_utf8(&mut self) -> Result<()> {
        if self.validate_utf8 && self.pos - self.run >= EMPTY_UTF8_FLUSH_BYTES {
            self.flush_utf8()?;
        }
        Ok(())
    }

    #[inline(always)]
    pub(super) fn next_frame(&mut self) -> Result<bool> {
        let Some(frame) = try_read_frame(self.page_section, self.pos) else {
            self.poisoned = true;
            self.flush_utf8()?;
            let err = if self
                .pos
                .checked_add(4)
                .is_none_or(|e| e > self.page_section.len())
            {
                plain_eof_prefix()
            } else {
                plain_eof_value()
            };
            return Err(err);
        };
        if self.validate_utf8 && frame.len() & 0x8080_8080 != 0 {
            if self.masked_len == EMPTY_MASK_CAP {
                self.flush_utf8()?;
                self.run = frame.start();
            } else {
                self.masked[self.masked_len] = self.pos - self.run;
                self.masked_len += 1;
            }
        }
        self.pos = frame.end();
        let len = frame.len() as usize;
        self.last_frame = Some((frame.start(), len));
        Ok(len == 0)
    }

    #[inline(always)]
    pub(super) fn emit_current(&mut self) {
        let (start, len) = self
            .last_frame
            .take()
            .expect("emit_current requires an active frame");
        let view = if len <= 12 {
            inline_view_slice(&self.page_section[start..], len)
        } else {
            self.any_long = true;
            long_view(
                &self.page_section[start..start + len],
                self.index,
                (self.base + start) as u32,
            )
        };
        self.spare[self.written].write(view);
        self.written += 1;
    }

    #[inline(always)]
    pub(super) fn emit_empty(&mut self) {
        self.spare[self.written].write(0);
        self.written += 1;
    }

    #[inline(always)]
    pub(super) fn try_four_empty(&mut self, emit: bool) -> bool {
        let Some(chunk) = self
            .page_section
            .get(self.pos..)
            .and_then(<[u8]>::first_chunk::<16>)
        else {
            return false;
        };
        if u128::from_ne_bytes(*chunk) != 0 {
            return false;
        }
        self.pos += 16;
        if emit {
            self.spare[self.written..self.written + 4].fill(MaybeUninit::new(0));
            self.written += 4;
        }
        true
    }
}

#[cfg(test)]
impl ViewBuf {
    pub(super) fn seed_test_page_views(&mut self, views: Vec<u128>, page: Vec<u8>) {
        self.views = views;
        self.buffers
            .register_page(0, IrBuf::from_vec(page), Retention::Inspect)
            .unwrap();
    }

    pub(super) fn test_view_values(&self) -> Vec<Vec<u8>> {
        self.views
            .iter()
            .map(|&v| {
                let buf = self.buffers.slot_bytes((v >> 64) as u32 as usize).unwrap();
                let at = (v >> 96) as u32 as usize;
                buf[at..at + v as u32 as usize].to_vec()
            })
            .collect()
    }

    pub(super) fn test_views_slice(&self) -> &[u128] {
        &self.views
    }

    pub(super) fn test_sealed_bytes_total(&self) -> usize {
        self.buffers.iter_sealed().map(|(b, _, _)| b.len()).sum()
    }

    pub(super) fn test_slot_ptr(&self, index: usize) -> *const u8 {
        self.buffers.slot_bytes(index).unwrap().as_ptr()
    }

    pub(super) fn test_drop_buffers(&mut self) {
        drop(self.buffers.take_raw_buffers());
    }

    pub(super) fn test_ensure_packed_room(
        &mut self,
        pool: Option<&Arc<PagePool>>,
        need: usize,
        est: usize,
    ) -> Result<u32> {
        self.packed.ensure_room(&mut self.buffers, pool, need, est)
    }
}
