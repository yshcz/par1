//! Scoped byte-view writer adapters layered above [`super::buf`].
//!
//! Owns [`DirectPackWriter`], [`PageViewWriter`], [`PlainSectionWriter`],
//! [`Utf8PageViewWriter`], [`Utf8PageSectionWriter`], [`Utf8StagedSink`],
//! dictionary key gathering, and the `DictSelectSink` dictionary filter bridge
//! in a strict acyclic DAG (`{arena, buffer_table} -> buf -> writers -> select`).

use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};
use par1_ir::BitSlice;
use par1_ir::values::MAX_VIEW_OFFSET;
use par1_kernel::bitpack::low_bits;
use par1_kernel::byte_sink::{
    BoundSliceSpec, SliceRef, Utf8PlainChunk, ViewBatch, ViewDictionary, ViewSink,
    view_offset_overflow, with_pool_slabs,
};
use par1_kernel::plain::decode_bytes::decode_views_into_section;
use par1_kernel::rle::BoundHybrid;

use super::arena::PackedPool;
use super::buf::{DictViewSink, ViewBuf, decode_plain_direct_pack_sink};
use super::buffer_table::{Retention, TableCheckpoint, ViewBufferTable};
use crate::page::PagePool;
use crate::value::DictEmit;
use crate::value::dict_filter::{DictSelectCtl, DictSelectSink, filter_select_dict_rows_with_sink};
use crate::value::extent::{BufMode, PageCtl};

/// L1-resident byte threshold before flushing contiguous section UTF-8 checks.
const SECTION_UTF8_FLUSH_BYTES: usize = 12 * 1024;

struct SplitTableTxGuard<'a> {
    sink: &'a mut ViewSink,
    table: &'a mut ViewBufferTable,
    tcp: TableCheckpoint,
    committed: bool,
}

impl Drop for SplitTableTxGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        if !self.committed {
            if self.sink.slots_len() == 0 {
                self.table.clear();
            } else {
                self.table.rollback(self.tcp);
            }
        }
    }
}

/// Borrowed `DirectPack` writer over a [`ViewBuf`] and its optional [`PagePool`].
pub(crate) struct DirectPackWriter<'a> {
    sink: &'a mut ViewSink,
    table: &'a mut ViewBufferTable,
    pool: PackedPool<'a>,
}

impl<'a> DirectPackWriter<'a> {
    #[inline]
    pub(super) fn new(buf: &'a mut ViewBuf, pool: Option<&'a Arc<PagePool>>) -> Self {
        buf.seal_if_built();
        let pool = buf.packed_pool(pool);
        let (sink, table) = buf.split_mut();
        Self { sink, table, pool }
    }

    #[inline(always)]
    pub(crate) fn is_utf8(&self) -> bool {
        self.sink.is_utf8()
    }

    #[inline(always)]
    pub(crate) fn len(&self) -> usize {
        self.sink.len()
    }

    #[inline(always)]
    pub(crate) fn truncate_to(&mut self, len: usize) {
        self.sink.truncate_to(len);
    }

    #[inline(always)]
    pub(crate) fn push_null(&mut self) -> Result<()> {
        self.sink.push_null()
    }

    #[inline(always)]
    pub(crate) fn push_nulls(&mut self, n: usize) -> Result<()> {
        self.sink.push_nulls(n)
    }

    #[inline(always)]
    pub(crate) fn push_empty(&mut self) -> Result<()> {
        self.sink.push_null()
    }

    #[inline(always)]
    pub(crate) fn push_binary(&mut self, slice: &[u8], est: usize) -> Result<()> {
        assert!(!self.sink.is_utf8(), "raw binary push on UTF-8 ViewSink");
        with_pool_slabs(&self.pool, est, |slabs| {
            self.sink.push_packed_bytes(slice, slabs)
        })?;
        self.table.sync_packed(self.sink.slots_len());
        Ok(())
    }

    #[inline(always)]
    pub(crate) fn push_utf8_chunk_entry(
        &mut self,
        chunk: &Utf8PlainChunk<'_>,
        val_idx: usize,
        est: usize,
    ) -> Result<()> {
        let (_, slice) = chunk.validated_entry(val_idx);
        with_pool_slabs(&self.pool, est, |slabs| {
            self.sink.push_packed_bytes(slice, slabs)
        })?;
        self.table.sync_packed(self.sink.slots_len());
        Ok(())
    }

    #[inline]
    pub(crate) fn try_transaction<R>(
        &mut self,
        f: impl FnOnce(&mut DirectPackWriter<'_>) -> Result<R>,
    ) -> Result<R> {
        let tcp = self.table.checkpoint();
        let pool = self.pool;
        let mut guard = SplitTableTxGuard {
            sink: self.sink,
            table: self.table,
            tcp,
            committed: false,
        };
        let res = guard.sink.try_transaction(|s| {
            let mut dp = DirectPackWriter {
                sink: s,
                table: guard.table,
                pool,
            };
            f(&mut dp)
        });
        if res.is_ok() {
            guard.committed = true;
        }
        res
    }

    #[inline]
    pub(crate) fn with_staged<R>(
        &mut self,
        f: impl FnOnce(&mut Utf8StagedSink<'_, '_>) -> Result<R>,
    ) -> Result<R> {
        let tcp = self.table.checkpoint();
        let pool = self.pool;
        let mut guard = SplitTableTxGuard {
            sink: self.sink,
            table: self.table,
            tcp,
            committed: false,
        };
        let is_utf8 = guard.sink.is_utf8();
        let (val, _) = guard.sink.with_batch(
            None,
            0,
            is_utf8,
            || unreachable!("unbound staged batch never registers a deferred page"),
            |batch| {
                let mut sink = Utf8StagedSink {
                    batch,
                    table: guard.table,
                    pool,
                };
                f(&mut sink)
            },
        )?;
        guard.table.sync_packed(guard.sink.slots_len());
        guard.committed = true;
        Ok(val)
    }
}

/// Runs `f` with a scoped [`Utf8StagedSink`] appending into `buf`'s `Built`
/// arena (sealing any active `Packed` arena first).
#[inline]
pub(super) fn with_staged_built<R>(
    buf: &mut ViewBuf,
    pool: Option<&Arc<PagePool>>,
    f: impl FnOnce(&mut Utf8StagedSink<'_, '_>) -> Result<R>,
) -> Result<R> {
    buf.seal_if_packed(pool);
    let packed_pool = buf.packed_pool(pool);
    let (sink, table) = buf.split_mut();
    let tcp = table.checkpoint();
    let mut guard = SplitTableTxGuard {
        sink,
        table,
        tcp,
        committed: false,
    };
    let is_utf8 = guard.sink.is_utf8();
    let (val, _) = guard.sink.with_batch(
        None,
        0,
        is_utf8,
        || unreachable!("unbound staged batch never registers a deferred page"),
        |batch| {
            let mut sink = Utf8StagedSink {
                batch,
                table: guard.table,
                pool: packed_pool,
            };
            f(&mut sink)
        },
    )?;
    guard.table.sync_built(guard.sink.slots_len());
    guard.committed = true;
    Ok(val)
}

/// Scoped bulk-SIMD staged writer over [`ViewBuf`].
pub(crate) struct Utf8StagedSink<'a, 'b> {
    batch: &'a mut ViewBatch<'b>,
    table: &'a mut ViewBufferTable,
    pool: PackedPool<'a>,
}

impl Utf8StagedSink<'_, '_> {
    #[inline(always)]
    pub(crate) fn stage_rejected(&mut self, slice: &[u8]) -> Result<()> {
        self.batch.stage_rejected(slice)
    }

    #[inline(always)]
    pub(crate) fn push_null(&mut self) -> Result<()> {
        self.batch.push_null()
    }

    #[inline(always)]
    pub(crate) fn push_nulls(&mut self, n: usize) -> Result<()> {
        self.batch.push_nulls(n)
    }

    #[inline(always)]
    pub(crate) fn push_empty(&mut self) -> Result<()> {
        self.batch.push_null()
    }

    #[inline(always)]
    pub(crate) fn push_direct_pack(&mut self, slice: &[u8], est: usize) -> Result<()> {
        with_pool_slabs(&self.pool, est, |slabs| {
            self.batch.push_packed(slice, slabs)
        })
    }

    #[inline(always)]
    pub(super) fn push_page_slice(
        &mut self,
        page: &PageCtl<'_>,
        section_offset: usize,
        slice: &[u8],
    ) -> Result<DictEmit> {
        let len = slice.len();
        if len <= 12 {
            self.batch.push_inline(slice, len)?;
            return Ok(DictEmit::Continue);
        }
        let abs_off = page
            .values_start()
            .checked_add(section_offset)
            .ok_or_else(|| view_offset_overflow(len))?;
        let loc = SliceRef {
            buf: page.buffer().as_slice(),
            slot_hint: self.table.page_hint_raw(page.id()),
            abs_off,
        };
        let idx = self
            .batch
            .push_zero_copy(loc, slice, || page.buffer().bytes().into())?;
        let ret = Retention::from_keep(page.buf_mode() == BufMode::Pin);
        self.table.record_page(page.id(), idx, ret);
        Ok(DictEmit::Continue)
    }

    #[inline(always)]
    pub(super) fn push_built(&mut self, slice: &[u8], max_built: usize) -> Result<DictEmit> {
        let len = slice.len();
        if len <= 12 {
            self.batch.push_inline(slice, len)?;
            return Ok(DictEmit::Continue);
        }
        let emitted = self.batch.push_built(slice, max_built)?;
        Ok(if emitted {
            DictEmit::Continue
        } else {
            DictEmit::Stop
        })
    }

    #[inline]
    pub(super) fn decode_plain_run(&mut self, input: &[u8], n: usize, est: usize) -> Result<usize> {
        let pool = &self.pool;
        let (consumed, slots) = self.batch.with_flushed_sink(|sink| {
            let consumed = decode_plain_direct_pack_sink(sink, input, n, pool, est)?;
            Ok((consumed, sink.slots_len()))
        })?;
        self.table.sync_packed(slots);
        Ok(consumed)
    }
}

/// Scoped zero-copy page writer borrowing a [`ViewBuf`] and its [`PageCtl`].
pub(crate) struct PageViewWriter<'a> {
    sink: &'a mut ViewSink,
    table: &'a mut ViewBufferTable,
    page: &'a PageCtl<'a>,
    index: u32,
    registered: bool,
    keep: bool,
    any_long: bool,
}

impl<'a> PageViewWriter<'a> {
    #[inline]
    pub(super) fn new(buf: &'a mut ViewBuf, page: &'a PageCtl<'a>) -> Result<Self> {
        let keep = page.buf_mode() == BufMode::Pin;
        let (sink, table) = buf.split_mut();
        let (index, registered) = table.page_slot(sink, page.id(), page.buffer().as_slice())?;
        if registered && keep {
            table.mark_kept(index);
        }
        Ok(Self {
            sink,
            table,
            page,
            index,
            registered,
            keep,
            any_long: false,
        })
    }
}

impl PageViewWriter<'_> {
    #[inline(always)]
    pub(crate) fn is_utf8(&self) -> bool {
        self.sink.is_utf8()
    }

    #[inline(always)]
    pub(crate) fn any_long(&self) -> bool {
        self.any_long
    }

    #[inline(always)]
    pub(crate) fn len(&self) -> usize {
        self.sink.len()
    }

    #[inline(always)]
    pub(crate) fn truncate_to(&mut self, len: usize) {
        self.sink.truncate_to(len);
    }

    #[inline(always)]
    pub(crate) fn push_null(&mut self) -> Result<()> {
        self.sink.push_null()
    }

    #[inline(always)]
    pub(crate) fn push_empty(&mut self) -> Result<()> {
        self.sink.push_null()
    }

    #[inline(always)]
    fn record_used_slot(&mut self, idx: u32) {
        self.any_long = true;
        self.index = idx;
        self.registered = true;
        self.table
            .record_page(self.page.id(), idx, Retention::from_keep(self.keep));
    }

    #[inline(always)]
    pub(crate) fn push_binary_slice(
        &mut self,
        data: &[u8],
        start: usize,
        len: usize,
    ) -> Result<()> {
        assert!(!self.sink.is_utf8(), "raw binary push on UTF-8 ViewSink");
        let slice = &data[start..start + len];
        let abs_off = self
            .page
            .values_start()
            .checked_add(start)
            .expect("zero-copy view offset overflow");
        let loc = SliceRef {
            buf: self.page.buffer().as_slice(),
            slot_hint: self.registered.then_some(self.index),
            abs_off,
        };
        if let Some(idx) = self.sink.push_slice_bytes(
            loc,
            slice,
            || self.page.buffer().bytes().into(),
            |_| panic!("zero-copy view offset must fit in i32"),
        )? {
            self.record_used_slot(idx);
        }
        Ok(())
    }

    #[inline(always)]
    pub(crate) fn push_utf8_chunk_entry(
        &mut self,
        chunk: &Utf8PlainChunk<'_>,
        val_idx: usize,
    ) -> Result<()> {
        let (abs_start, slice) = chunk.validated_entry(val_idx);
        let abs_off = self
            .page
            .values_start()
            .checked_add(abs_start)
            .expect("zero-copy view offset overflow");
        let loc = SliceRef {
            buf: self.page.buffer().as_slice(),
            slot_hint: self.registered.then_some(self.index),
            abs_off,
        };
        if let Some(idx) = self.sink.push_slice_bytes(
            loc,
            slice,
            || self.page.buffer().bytes().into(),
            |_| panic!("zero-copy view offset must fit in i32"),
        )? {
            self.record_used_slot(idx);
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn try_transaction<R>(
        &mut self,
        f: impl FnOnce(&mut PageViewWriter<'_>) -> Result<R>,
    ) -> Result<R> {
        struct PageTxGuard<'b> {
            sink: &'b mut ViewSink,
            table: &'b mut ViewBufferTable,
            index: &'b mut u32,
            registered: &'b mut bool,
            any_long: &'b mut bool,
            tcp: TableCheckpoint,
            old_index: u32,
            old_registered: bool,
            old_any_long: bool,
            committed: bool,
        }
        impl Drop for PageTxGuard<'_> {
            #[inline]
            fn drop(&mut self) {
                if !self.committed {
                    *self.index = self.old_index;
                    *self.registered = self.old_registered;
                    *self.any_long = self.old_any_long;
                    if self.sink.slots_len() == 0 {
                        self.table.clear();
                    } else {
                        self.table.rollback(self.tcp);
                    }
                }
            }
        }
        let tcp = self.table.checkpoint();
        let page = self.page;
        let keep = self.keep;
        let mut guard = PageTxGuard {
            old_index: self.index,
            old_registered: self.registered,
            old_any_long: self.any_long,
            sink: self.sink,
            table: self.table,
            index: &mut self.index,
            registered: &mut self.registered,
            any_long: &mut self.any_long,
            tcp,
            committed: false,
        };
        let res = guard.sink.try_transaction(|s| {
            let mut sub = PageViewWriter {
                sink: s,
                table: guard.table,
                page,
                index: *guard.index,
                registered: *guard.registered,
                keep,
                any_long: *guard.any_long,
            };
            let r = f(&mut sub);
            *guard.index = sub.index;
            *guard.registered = sub.registered;
            *guard.any_long = sub.any_long;
            r
        });
        if res.is_ok() {
            guard.committed = true;
        }
        res
    }

    #[inline]
    pub(super) fn with_staged_section<R>(
        &mut self,
        source_data: &[u8],
        f: impl FnOnce(&mut Utf8PageSectionWriter<'_, '_>) -> Result<R>,
    ) -> Result<R> {
        let spec = BoundSliceSpec {
            full_buf: self.page.buffer().as_slice(),
            base: self.page.values_start(),
            slot_hint: self.registered.then_some(self.index),
            section: Some(source_data),
        };
        let is_utf8 = self.sink.is_utf8();
        let (val, used_slot) = self.sink.with_batch(
            Some(spec),
            0,
            is_utf8,
            || self.page.buffer().bytes().into(),
            |batch| {
                let mut w = Utf8PageSectionWriter { batch };
                f(&mut w)
            },
        )?;
        if let Some(idx) = used_slot {
            self.any_long = true;
            self.record_used_slot(idx);
        }
        Ok(val)
    }

    #[inline]
    pub(crate) fn with_staged<R>(
        &mut self,
        f: impl FnOnce(&mut Utf8PageViewWriter<'_, '_>) -> Result<R>,
    ) -> Result<R> {
        let spec = BoundSliceSpec {
            full_buf: self.page.buffer().as_slice(),
            base: self.page.values_start(),
            slot_hint: self.registered.then_some(self.index),
            section: None,
        };
        let is_utf8 = self.sink.is_utf8();
        let (val, used_slot) = self.sink.with_batch(
            Some(spec),
            0,
            is_utf8,
            || self.page.buffer().bytes().into(),
            |batch| {
                let mut w = Utf8PageViewWriter { batch };
                f(&mut w)
            },
        )?;
        if let Some(idx) = used_slot {
            self.any_long = true;
            self.record_used_slot(idx);
        }
        Ok(val)
    }

    #[inline]
    pub(crate) fn with_plain_section<R>(
        &mut self,
        source_avail: &[u8],
        pos: usize,
        rows: usize,
        validate_utf8: bool,
        f: impl FnOnce(&mut PlainSectionWriter<'_, '_>) -> Result<R>,
    ) -> Option<Result<R>> {
        let full_buf = self.page.buffer().as_slice();
        let base = self.page.values_start();
        let end = base.checked_add(source_avail.len())?;
        if end > MAX_VIEW_OFFSET || pos > source_avail.len() {
            return None;
        }
        let expected = full_buf.get(base..end)?;
        if !source_avail.is_empty() && !std::ptr::eq(expected.as_ptr(), source_avail.as_ptr()) {
            return None;
        }
        let spec = BoundSliceSpec {
            full_buf,
            base,
            slot_hint: self.registered.then_some(self.index),
            section: Some(source_avail),
        };
        let outcome = self.sink.with_batch(
            Some(spec),
            pos,
            validate_utf8,
            || self.page.buffer().bytes().into(),
            |batch| {
                batch.reserve(rows)?;
                let mut w = PlainSectionWriter { batch };
                f(&mut w)
            },
        );
        match outcome {
            Ok((val, used_slot)) => {
                if let Some(idx) = used_slot {
                    self.any_long = true;
                    self.record_used_slot(idx);
                }
                Some(Ok(val))
            }
            Err(err) => Some(Err(err)),
        }
    }
}

/// Scoped staged writer over a [`PageViewWriter`].
pub(crate) struct Utf8PageViewWriter<'a, 'b> {
    batch: &'a mut ViewBatch<'b>,
}

impl Utf8PageViewWriter<'_, '_> {
    #[inline(always)]
    pub(crate) fn stage_rejected(&mut self, slice: &[u8]) -> Result<()> {
        self.batch.stage_rejected(slice)
    }

    #[inline(always)]
    pub(crate) fn push_null(&mut self) -> Result<()> {
        self.batch.push_null()
    }

    #[inline(always)]
    pub(crate) fn push_empty(&mut self) -> Result<()> {
        self.batch.push_null()
    }

    #[inline(always)]
    pub(crate) fn push_page_slice(&mut self, data: &[u8], start: usize, len: usize) -> Result<()> {
        self.batch.push_bound_entry(Some(data), start, len)
    }
}

/// Scoped zero-copy `PLAIN` section writer over [`ViewSink`].
pub(super) struct Utf8PageSectionWriter<'a, 'b> {
    batch: &'a mut ViewBatch<'b>,
}

impl Utf8PageSectionWriter<'_, '_> {
    #[inline(always)]
    pub(super) fn push_entry(&mut self, start: usize, len: usize) -> Result<()> {
        self.batch.push_bound_entry(None, start, len)
    }

    #[inline(never)]
    pub(super) fn decode_plain_run(&mut self, pos: &mut usize, count: usize) -> Result<()> {
        self.batch.seek_section(*pos)?;
        let consumed = decode_views_into_section(self.batch, count)?;
        *pos += consumed;
        Ok(())
    }
}

/// Bounded `PLAIN` zero-copy section scanner over [`ViewSink`].
pub(crate) struct PlainSectionWriter<'a, 'b> {
    batch: &'a mut ViewBatch<'b>,
}

impl PlainSectionWriter<'_, '_> {
    #[inline(always)]
    pub(crate) fn pos(&self) -> usize {
        self.batch.pos()
    }

    #[inline(always)]
    pub(crate) fn written(&self) -> usize {
        self.batch.written()
    }

    #[inline(always)]
    pub(crate) fn maybe_flush_utf8(&mut self) -> Result<()> {
        self.batch
            .maybe_flush_section_utf8(SECTION_UTF8_FLUSH_BYTES)
    }

    #[inline(always)]
    pub(crate) fn step_frame<const WANT_EMPTY: bool>(&mut self) -> Result<bool> {
        self.batch.step_plain_frame::<WANT_EMPTY>()
    }

    #[inline(always)]
    pub(crate) fn try_four_empty(&mut self, emit: bool) -> bool {
        self.batch.try_four_empty(emit)
    }
}

#[inline]
fn gather_with_sink(
    sink: &mut DictViewSink<'_>,
    keys: &[u32],
    slots: usize,
    slots_validity: Option<BitSlice<'_>>,
) -> Result<()> {
    sink.reserve(slots)?;
    let dict_len = sink.dict_len();
    for &k in keys {
        if (k as usize) >= dict_len {
            return Err(ParquetError::general_fmt(format_args!(
                "dictionary index {k} out of range for dictionary of {dict_len} entries"
            )));
        }
        sink.push_key_reserved(k);
    }
    if let Some(mask) = slots_validity {
        let mask = mask.verify();
        assert_eq!(mask.len(), slots);
        assert_eq!(mask.valid_count(), keys.len());
        sink.spread_from_start(&mask)?;
    }
    Ok(())
}

/// Gathers `keys` from `dict` into `buf`, optionally spreading them across
/// `slots` according to `slots_validity`.
pub(super) fn gather_dict_keys(
    buf: &mut ViewBuf,
    dict: &ViewDictionary,
    keys: &[u32],
    slots: usize,
    slots_validity: Option<BitSlice<'_>>,
) -> Result<()> {
    if keys.is_empty() {
        return buf.push_nulls(slots);
    }
    buf.with_dict_sink(dict, false, |sink| {
        gather_with_sink(sink, keys, slots, slots_validity)
    })
}

struct DictViewAdapter<'a, 'b>(&'a mut DictViewSink<'b>);

impl DictSelectSink for DictViewAdapter<'_, '_> {
    #[inline]
    fn push_repeated(&mut self, key: u32, count: usize) -> Result<()> {
        self.0.push_repeated(key, count)
    }

    #[inline]
    fn push_nulls(&mut self, count: usize) -> Result<()> {
        self.0.push_nulls(count)
    }

    #[inline]
    fn gather_matched(&mut self, keys: &[u32], words: &[u64], total_hits: usize) -> Result<()> {
        self.0.reserve(total_hits)?;
        let mut base = 0usize;
        let mut rem = keys.len();
        for &raw_w in words {
            let take = rem.min(64);
            let full = low_bits(take as u32);
            let w = raw_w & full;
            let chunk = &keys[base..base + take];
            if w == full {
                for &k in chunk {
                    self.0.push_key_reserved(k);
                }
            } else {
                let mut bits = w;
                while bits != 0 {
                    let i = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    self.0.push_key_reserved(chunk[i]);
                }
            }
            base += take;
            rem -= take;
        }
        Ok(())
    }

    #[inline]
    fn gather_mixed_nullable(
        &mut self,
        keys: &[u32],
        v_word: u64,
        dense_match: u64,
        width: usize,
        total_hits: usize,
    ) -> Result<u64> {
        self.0.reserve(total_hits)?;
        let mut d_idx = 0usize;
        let mut valid_out_word = 0u64;
        let mut out_pos = 0usize;
        for row in 0..width {
            if (v_word >> row) & 1 != 0 {
                if (dense_match >> d_idx) & 1 != 0 {
                    self.0.push_key_reserved(keys[d_idx]);
                    valid_out_word |= 1u64 << out_pos;
                    out_pos += 1;
                }
                d_idx += 1;
            } else {
                self.0.push_null_reserved();
                out_pos += 1;
            }
        }
        debug_assert_eq!(d_idx, keys.len());
        debug_assert_eq!(out_pos, total_hits);
        Ok(valid_out_word)
    }
}

/// Evaluates `ctx.rows` dictionary indices against `ctx.cache` and gathers
/// surviving dictionary entries into `buf` through [`DictViewSink`].
#[inline]
pub(super) fn filter_select_dict(
    buf: &mut ViewBuf,
    dict: &ViewDictionary,
    indices: &mut BoundHybrid<'_>,
    ctx: &mut DictSelectCtl<'_, '_>,
) -> Result<()> {
    buf.with_dict_sink(dict, false, |sink| {
        let mut adapter = DictViewAdapter(sink);
        filter_select_dict_rows_with_sink(indices, dict.len(), &mut adapter, ctx)
    })
}
