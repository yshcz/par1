//! Parquet page, dictionary, retention, and pool coordinator ([`ViewBuf`])
//! layered above [`par1_kernel::byte_sink::ViewSink`].
//!
//! All descriptor bounds (`i32::MAX`), buffer-slot identity checks, UTF-8
//! validation scopes, and `Utf8Views::new_unchecked` / `BinaryViews::new_unchecked`
//! commits live inside `par1_kernel::byte_sink`.

use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};
use par1_ir::BitSlice;
use par1_ir::bit::WordMask;
use par1_ir::buffer::{ColumnPool, DEFAULT_POOL_SLOT_CAP_BYTES, SliceBatch, StackBuf};
use par1_kernel::byte_sink::{
    ArenaPool, ByteInput, CompactAction, PLAIN_CHUNK_CAP, SliceRef, ViewDictionary, ViewSink,
    compact_views, frame_plain_slice_run, packed_overflow, seal_packed_with_pool,
    view_offset_overflow, with_pool_slabs,
};
pub(super) use par1_kernel::byte_sink::{DictViewSink, ViewLeaf};
use par1_kernel::delta::{BoundDeltaByteArray, BoundDeltaLength};
use par1_kernel::dict::gather::{
    decode_dict_views_into, decode_dict_views_spaced_into, select_dict_views_dense_mask_into,
};
use par1_kernel::plain::decode_bytes::{check_truncated_plain_utf8, decode_views_into};
use par1_kernel::rle::BoundHybrid;

use super::super::utf8_replace::invalid_utf8;
use super::arena::{CompactPool, PackedPool};
use super::buffer_table::{BufferOrigin, Retention, TableCheckpoint, ViewBufferTable};
use crate::page::PagePool;
use crate::value::extent::{BufMode, PageCtl};

/// Compaction action chosen by retention policy for one live backing buffer.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum CompactMode {
    Keep,
    Span,
    Pack,
}

struct TableTxGuard<'a> {
    buf: &'a mut ViewBuf,
    tcp: TableCheckpoint,
    pool_cap: Option<usize>,
    committed: bool,
}

impl Drop for TableTxGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        if !self.committed {
            self.buf.pool_max_slot_bytes = self.pool_cap;
            if self.buf.sink.slots_len() == 0 {
                self.buf.table.clear();
            } else {
                self.buf.table.rollback(self.tcp);
            }
        }
    }
}

struct SwapBack<'a> {
    dst_sink: &'a mut ViewSink,
    dst_table: &'a mut ViewBufferTable,
    dst_pool_cap: &'a mut Option<usize>,
    tmp: ViewBuf,
}

impl Drop for SwapBack<'_> {
    #[inline]
    fn drop(&mut self) {
        std::mem::swap(self.dst_sink, &mut self.tmp.sink);
        std::mem::swap(self.dst_table, &mut self.tmp.table);
        *self.dst_pool_cap = self.tmp.pool_max_slot_bytes;
    }
}

struct CompactGuard<'a> {
    sink: &'a mut ViewSink,
    table: &'a mut ViewBufferTable,
    committed: bool,
}

impl Drop for CompactGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        if !self.committed {
            self.sink.clear();
            self.table.clear();
        }
    }
}

/// Parquet-aware view accumulator combining the sealed [`ViewSink`] leaf with
/// [`ViewBufferTable`] page/dictionary retention metadata and `ColumnPool`
/// sizing state.
pub(super) struct ViewBuf {
    sink: ViewSink,
    table: ViewBufferTable,
    pool_max_slot_bytes: Option<usize>,
}

impl ViewBuf {
    pub(super) fn new(is_utf8: bool) -> Self {
        Self {
            sink: ViewSink::new(is_utf8),
            table: ViewBufferTable::default(),
            pool_max_slot_bytes: None,
        }
    }

    #[inline(always)]
    pub(super) fn packed_pool<'a>(&self, pool: Option<&'a Arc<PagePool>>) -> PackedPool<'a> {
        PackedPool::new(pool, self.pool_max_slot_bytes)
    }

    #[inline(always)]
    pub(super) fn split_mut(&mut self) -> (&mut ViewSink, &mut ViewBufferTable) {
        (&mut self.sink, &mut self.table)
    }

    #[inline(always)]
    fn arena_origin(&self) -> Option<BufferOrigin> {
        let idx = self.sink.packed_slot()? as usize;
        self.table.slots().get(idx).map(|m| m.origin)
    }

    #[inline]
    pub(super) fn seal_if_packed(&mut self, pool: Option<&Arc<PagePool>>) {
        if self.arena_origin() == Some(BufferOrigin::Packed) {
            let arena_pool = self.packed_pool(pool);
            let _ = seal_packed_with_pool(&mut self.sink, &arena_pool);
        }
    }

    #[inline]
    pub(super) fn seal_if_built(&mut self) {
        if self.arena_origin() == Some(BufferOrigin::Built) {
            let _ = self.sink.seal_built();
        }
    }

    #[inline(always)]
    pub(super) fn built_len(&self) -> usize {
        if self.arena_origin() == Some(BufferOrigin::Built) {
            self.sink.built_len()
        } else {
            0
        }
    }

    #[inline(always)]
    pub(super) fn len(&self) -> usize {
        self.sink.len()
    }

    #[inline(always)]
    pub(super) fn is_empty(&self) -> bool {
        self.sink.is_empty()
    }

    #[inline]
    pub(super) fn adopt_empty_views(&mut self, make: impl FnOnce() -> Vec<u128>) {
        if self.sink.is_empty() {
            let (cur_views, cur_arena) = self.sink.take_empty_bufs();
            let views = match cur_views {
                Some(v) if v.capacity() > 0 => Some(v),
                _ => Some(make()),
            };
            self.sink.adopt_empty_bufs(views, cur_arena);
        }
    }

    #[inline]
    pub(super) fn take_empty_views(&mut self) -> Option<Vec<u128>> {
        let (views, arena) = self.sink.take_empty_bufs();
        if arena.is_some() {
            self.sink.adopt_empty_bufs(None, arena);
        }
        views.filter(|v| v.capacity() > 0)
    }

    #[inline]
    pub(super) fn prepare_packed_pool(&mut self, pool: &mut ColumnPool<'_>) {
        self.pool_max_slot_bytes = Some(DEFAULT_POOL_SLOT_CAP_BYTES);
        if self.sink.arena_info() == (None, 0, 0) {
            self.sink
                .adopt_empty_bufs(None, Some(pool.take_view_slab()));
        }
    }

    #[inline]
    pub(super) fn release_packed_pool(&mut self, pool: &mut ColumnPool<'_>) {
        self.pool_max_slot_bytes = None;
        let (views, arena) = self.sink.take_empty_bufs();
        if views.is_some() {
            self.sink.adopt_empty_bufs(views, None);
        }
        if let Some(slab) = arena.filter(|v| v.capacity() > 0) {
            let _ = pool.put_view_slab(slab);
        }
    }

    #[inline]
    pub(super) fn reserve_views(&mut self, additional: usize) -> Result<()> {
        self.sink.reserve_views(additional)
    }

    #[inline]
    pub(super) fn truncate_to(&mut self, len: usize) {
        self.sink.truncate_to(len);
    }

    #[inline(always)]
    pub(super) fn push_null(&mut self) -> Result<()> {
        self.sink.push_null()
    }

    #[inline]
    pub(super) fn push_nulls(&mut self, n: usize) -> Result<()> {
        self.sink.push_nulls(n)
    }

    #[inline]
    pub(super) fn mark_page_kept(&mut self, page_id: u64) -> bool {
        self.table.mark_page_kept(page_id)
    }

    /// Runs `f` inside an atomic rollback transaction over views, arenas, and
    /// buffer metadata.
    #[inline]
    pub(super) fn try_transaction<R>(
        &mut self,
        f: impl FnOnce(&mut Self) -> Result<R>,
    ) -> Result<R> {
        let tcp = self.table.checkpoint();
        let pool_cap = self.pool_max_slot_bytes;
        let mut outer = TableTxGuard {
            buf: self,
            tcp,
            pool_cap,
            committed: false,
        };
        let ViewBuf {
            sink,
            table,
            pool_max_slot_bytes,
        } = outer.buf;
        let is_utf8 = sink.is_utf8();
        let res = sink.try_transaction(|s| {
            let mut swap = SwapBack {
                tmp: ViewBuf {
                    sink: std::mem::replace(s, ViewSink::new(is_utf8)),
                    table: std::mem::take(table),
                    pool_max_slot_bytes: *pool_max_slot_bytes,
                },
                dst_sink: s,
                dst_table: table,
                dst_pool_cap: pool_max_slot_bytes,
            };
            f(&mut swap.tmp)
        });
        if res.is_ok() {
            outer.committed = true;
        }
        res
    }

    pub(super) fn finish(
        &mut self,
        pool: Option<&Arc<PagePool>>,
        fit_excess: bool,
    ) -> Result<ViewLeaf> {
        self.seal_if_packed(pool);
        self.pool_max_slot_bytes = None;
        let leaf = self.sink.finish(fit_excess)?;
        self.table.clear();
        Ok(leaf)
    }

    /// Compacts live backing buffers according to `decide` using pooled
    /// span/pack allocators, delegating the verified descriptor/slot rewrite to
    /// [`compact_views`].
    pub(super) fn compact_buffers(
        &mut self,
        pool: Option<&Arc<PagePool>>,
        mut alloc_span: impl FnMut(usize, usize) -> Result<Vec<u8>>,
        alloc_pack: impl FnMut(usize) -> Result<Vec<u8>>,
        mut decide: impl FnMut(BufferOrigin, Retention, usize, usize, usize, usize) -> CompactMode,
    ) -> Result<()> {
        self.seal_if_packed(pool);
        self.pool_max_slot_bytes = None;
        let _ = self.sink.seal_built();

        let slot_count = self.sink.slots_len();
        debug_assert_eq!(self.table.len(), slot_count);
        if slot_count == 0 {
            return Ok(());
        }
        if self.table.all_kept() {
            self.table.clear_retention();
            return Ok(());
        }

        let mut retained = vec![0usize; slot_count];
        let mut lo = vec![usize::MAX; slot_count];
        let mut hi = vec![0usize; slot_count];
        for &v in self.sink.views() {
            let len = v as u32 as usize;
            if len > 12 {
                let idx = (v >> 64) as u32 as usize;
                let off = (v >> 96) as u32 as usize;
                retained[idx] = retained[idx].saturating_add(len);
                lo[idx] = lo[idx].min(off);
                hi[idx] = hi[idx].max(off.saturating_add(len));
            }
        }

        let mut actions = Vec::with_capacity(slot_count);
        let mut needs_work = false;
        let mut pack_need = 0usize;
        for (i, meta) in self.table.slots().iter().enumerate() {
            let r = retained[i];
            if r == 0 {
                actions.push(CompactAction::Drop);
                needs_work = true;
                continue;
            }
            let b_len = self
                .sink
                .slot_bytes(i)
                .expect("sealed slot before compaction")
                .len();
            match decide(meta.origin, meta.retention, b_len, r, lo[i], hi[i]) {
                CompactMode::Keep => actions.push(CompactAction::Keep),
                CompactMode::Span => {
                    actions.push(CompactAction::Span {
                        start: lo[i],
                        end: hi[i],
                    });
                    needs_work = true;
                }
                CompactMode::Pack => {
                    actions.push(CompactAction::Pack);
                    pack_need = pack_need.saturating_add(r);
                    needs_work = true;
                }
            }
        }

        if !needs_work {
            self.table.clear_retention();
            return Ok(());
        }

        let compact_pool = CompactPool(pool);
        let mut guard = CompactGuard {
            sink: &mut self.sink,
            table: &mut self.table,
            committed: false,
        };
        let sources = compact_views(
            guard.sink,
            &actions,
            pack_need,
            &compact_pool,
            |span_len, old_idx| alloc_span(span_len, retained[old_idx]),
            alloc_pack,
        )?;
        guard.table.apply_compaction(&sources);
        guard.table.clear_retention();
        guard.committed = true;
        Ok(())
    }

    #[inline]
    pub(super) fn push_binary_direct_pack(
        &mut self,
        slice: &[u8],
        pool: Option<&Arc<PagePool>>,
        est: usize,
    ) -> Result<()> {
        assert!(!self.sink.is_utf8(), "raw binary push on UTF-8 ViewSink");
        self.seal_if_built();
        let arena_pool = self.packed_pool(pool);
        with_pool_slabs(&arena_pool, est, |slabs| {
            self.sink.push_packed_bytes(slice, slabs)
        })?;
        self.table.sync_packed(self.sink.slots_len());
        Ok(())
    }

    #[inline]
    pub(super) fn push_str_inline(&mut self, s: &str) -> Result<()> {
        assert!(s.len() <= 12, "inline view string exceeds 12 bytes");
        let _ = self
            .sink
            .push_arena(ByteInput::Str(s), None, None, packed_overflow)?;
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
        let Some(abs_off) = page.values_start().checked_add(section_offset) else {
            return Err(on_overflow(s.len()));
        };
        let buf_bytes = page.buffer().as_slice();
        let loc = SliceRef {
            buf: buf_bytes,
            slot_hint: self.table.page_hint(&self.sink, page.id(), buf_bytes),
            abs_off,
        };
        if let Some(idx) =
            self.sink
                .push_slice_str(loc, s, || page.buffer().bytes().into(), on_overflow)?
        {
            let ret = Retention::from_keep(page.buf_mode() == BufMode::Pin);
            self.table.record_page(page.id(), idx, ret);
        }
        Ok(())
    }

    #[inline]
    pub(super) fn push_built_str(
        &mut self,
        pool: Option<&Arc<PagePool>>,
        s: &str,
        max_built: usize,
        on_overflow: fn(usize) -> ParquetError,
    ) -> Result<bool> {
        self.seal_if_packed(pool);
        let ok = self.sink.push_built_str(s, max_built, on_overflow)?;
        self.table.sync_built(self.sink.slots_len());
        Ok(ok)
    }

    #[inline]
    pub(super) fn reserve_and_extend_zeros(
        &mut self,
        total_slots: usize,
        init_count: usize,
    ) -> Result<usize> {
        let start = self.sink.len();
        self.sink.reserve_views(total_slots)?;
        self.sink.push_nulls(init_count)?;
        Ok(start)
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
        self.seal_if_built();
        let arena_pool = self.packed_pool(pool);
        with_pool_slabs(&arena_pool, est, |slabs| {
            self.sink.scatter_str(s, start_view, targets, slabs)
        })?;
        self.table.sync_packed(self.sink.slots_len());
        Ok(())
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
        assert!(!self.sink.is_utf8(), "raw binary push on UTF-8 ViewSink");
        self.seal_if_built();
        let arena_pool = self.packed_pool(pool);
        with_pool_slabs(&arena_pool, est, |slabs| {
            self.sink.scatter_bytes(bytes, start_view, targets, slabs)
        })?;
        self.table.sync_packed(self.sink.slots_len());
        Ok(())
    }

    #[inline(always)]
    pub(super) fn spread_in_place(&mut self, start: usize, validity: &BitSlice<'_>) -> Result<()> {
        self.sink.spread_in_place(start, validity)
    }

    #[inline(never)]
    pub(super) fn decode_plain_direct_pack(
        &mut self,
        input: &[u8],
        n: usize,
        pool: Option<&Arc<PagePool>>,
        est: usize,
    ) -> Result<usize> {
        self.seal_if_built();
        let arena_pool = self.packed_pool(pool);
        let consumed = decode_plain_direct_pack_sink(&mut self.sink, input, n, &arena_pool, est)?;
        self.table.sync_packed(self.sink.slots_len());
        Ok(consumed)
    }

    pub(super) fn decode_plain_page(
        &mut self,
        page: &PageCtl<'_>,
        pos: usize,
        data_len: usize,
        n: usize,
    ) -> Result<usize> {
        let Some(base) = page.values_start().checked_add(pos) else {
            return Err(view_offset_overflow(0));
        };
        let len = data_len.saturating_sub(pos);
        let buf_bytes = page.buffer().as_slice();
        let hint = self.table.page_hint(&self.sink, page.id(), buf_bytes);
        let (bytes, used) = decode_views_into(
            buf_bytes,
            base,
            len,
            n,
            hint,
            || page.buffer().bytes().into(),
            &mut self.sink,
        )?;
        if let Some(idx) = used {
            let ret = Retention::from_keep(page.buf_mode() == BufMode::Pin);
            self.table.record_page(page.id(), idx, ret);
        }
        Ok(bytes)
    }

    pub(super) fn decode_delta_length_page(
        &mut self,
        page: &PageCtl<'_>,
        d: &mut BoundDeltaLength<'_>,
        n: usize,
    ) -> Result<()> {
        let buf_bytes = page.buffer().as_slice();
        let hint = self.table.page_hint(&self.sink, page.id(), buf_bytes);
        let used = d.decode_views_into(
            buf_bytes,
            page.values_start(),
            n,
            hint,
            || page.buffer().bytes().into(),
            &mut self.sink,
        )?;
        if let Some(idx) = used {
            let ret = Retention::from_keep(page.buf_mode() == BufMode::Pin);
            self.table.record_page(page.id(), idx, ret);
        }
        Ok(())
    }

    pub(super) fn decode_delta_bytes(
        &mut self,
        pool: Option<&Arc<PagePool>>,
        d: &mut BoundDeltaByteArray<'_>,
        n: usize,
        max_built: usize,
    ) -> Result<usize> {
        self.seal_if_packed(pool);
        let taken = d.decode_views_into(n, max_built, &mut self.sink)?;
        self.table.sync_built(self.sink.slots_len());
        Ok(taken)
    }

    pub(super) fn decode_dict_dense(
        &mut self,
        dict: &ViewDictionary,
        indices: &mut BoundHybrid<'_>,
        n: usize,
        keep: bool,
    ) -> Result<()> {
        let hint = self.table.dict_hint(dict.buffers().len());
        let base = decode_dict_views_into(indices, dict, n, hint, &mut self.sink)?;
        self.table
            .record_dict(base, dict.buffers().len(), Retention::from_keep(keep));
        Ok(())
    }

    pub(super) fn decode_dict_spaced(
        &mut self,
        dict: &ViewDictionary,
        indices: &mut BoundHybrid<'_>,
        validity: &BitSlice<'_>,
        keep: bool,
    ) -> Result<()> {
        let hint = self.table.dict_hint(dict.buffers().len());
        let base = decode_dict_views_spaced_into(indices, dict, validity, hint, &mut self.sink)?;
        self.table
            .record_dict(base, dict.buffers().len(), Retention::from_keep(keep));
        Ok(())
    }

    pub(super) fn select_dict_dense_mask(
        &mut self,
        dict: &ViewDictionary,
        indices: &mut BoundHybrid<'_>,
        mask: WordMask<'_>,
        keep: bool,
    ) -> Result<usize> {
        let hint = self.table.dict_hint(dict.buffers().len());
        let (emitted, base) =
            select_dict_views_dense_mask_into(indices, dict, mask, hint, &mut self.sink)?;
        self.table
            .record_dict(base, dict.buffers().len(), Retention::from_keep(keep));
        Ok(emitted)
    }

    #[inline]
    pub(super) fn with_dict_sink<R>(
        &mut self,
        dict: &ViewDictionary,
        keep: bool,
        f: impl FnOnce(&mut DictViewSink<'_>) -> Result<R>,
    ) -> Result<R> {
        let hint = self.table.dict_hint(dict.buffers().len());
        let (val, base) = self.sink.with_dict_sink(dict, hint, f)?;
        self.table
            .record_dict(base, dict.buffers().len(), Retention::from_keep(keep));
        Ok(val)
    }
}

#[cfg(test)]
impl ViewBuf {
    pub(super) fn seed_test_page_views(&mut self, views: Vec<u128>, page: Vec<u8>) {
        let buf = par1_ir::buffer::IrBuf::from_vec(page);
        let mut slot = None;
        for v in views {
            let len = v as u32 as usize;
            let at = (v >> 96) as u32 as usize;
            let slice = &buf.bytes()[at..at + len];
            let loc = SliceRef {
                buf: buf.bytes(),
                slot_hint: slot,
                abs_off: at,
            };
            let idx = self
                .sink
                .push_slice_bytes(loc, slice, || buf.clone(), view_offset_overflow)
                .unwrap();
            if let Some(i) = idx {
                slot = Some(i);
            }
        }
        if let Some(i) = slot {
            self.table.record_page(0, i, Retention::Inspect);
        }
    }

    pub(super) fn test_view_values(&self) -> Vec<Vec<u8>> {
        self.sink
            .views()
            .iter()
            .map(|&v| {
                let buf = self.sink.slot_bytes((v >> 64) as u32 as usize).unwrap();
                let at = (v >> 96) as u32 as usize;
                buf[at..at + v as u32 as usize].to_vec()
            })
            .collect()
    }

    pub(super) fn test_views_slice(&self) -> &[u128] {
        self.sink.views()
    }

    pub(super) fn test_sealed_bytes_total(&self) -> usize {
        (0..self.sink.slots_len())
            .filter_map(|i| self.sink.slot_bytes(i).map(<[u8]>::len))
            .sum()
    }

    pub(super) fn test_slot_ptr(&self, index: usize) -> *const u8 {
        self.sink.slot_bytes(index).unwrap().as_ptr()
    }

    pub(super) fn test_drop_buffers(&mut self) {
        self.sink.clear();
        self.table.clear();
    }
}

#[inline(never)]
pub(super) fn decode_plain_direct_pack_sink<P: ArenaPool>(
    sink: &mut ViewSink,
    input: &[u8],
    n: usize,
    pool: &P,
    est: usize,
) -> Result<usize> {
    let utf8 = sink.is_utf8();
    if n > input.len() / 4 {
        if utf8 {
            check_truncated_plain_utf8(input, n).map_err(|_| invalid_utf8())?;
        }
        return Err(ParquetError::eof_fmt(format_args!(
            "PLAIN byte array page ended before {n} values in {} bytes",
            input.len()
        )));
    }
    sink.try_transaction(|s| {
        s.reserve_views(n)?;
        let mut slices = SliceBatch::<12, PLAIN_CHUNK_CAP>::new();
        let mut masked = StackBuf::<usize, PLAIN_CHUNK_CAP>::new();
        let (mut cur, mut left) = (0usize, n);
        with_pool_slabs(pool, est, |slabs| {
            while left > 0 {
                let k = left.min(PLAIN_CHUNK_CAP);
                let (run, consumed) =
                    frame_plain_slice_run(&input[cur..], k, utf8, &mut slices, &mut masked)?;
                s.push_plain_run(run, slabs)?;
                cur += consumed;
                left -= k;
            }
            Ok(cur)
        })
    })
}

#[cfg(test)]
mod tests {
    use par1_ir::Utf8Views;
    use par1_ir::buffer::IrBuf;
    use par1_kernel::byte_sink::{ViewDictionary, check_emitted_view_offsets};
    use par1_kernel::delta::{
        DeltaByteArrayDecoder, DeltaByteArrayEncoder, DeltaLayout, DeltaLengthDecoder,
        DeltaLengthEncoder,
    };
    use par1_kernel::plain::decode_bytes::long_view;
    use par1_kernel::rle::{HybridDecoder, encode_hybrid};

    use super::{CompactMode, ViewBuf, ViewLeaf};
    use crate::page::PageBuffer;
    use crate::value::extent::{BufMode, MAX_VIEW_OFFSET, PageCtl};

    fn encode_delta_length(values: &[&[u8]]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut enc = DeltaLengthEncoder::new(DeltaLayout::default_for::<i32>());
        enc.begin(values.len());
        enc.put_lengths_slices(&mut out, values.iter().copied())
            .unwrap();
        enc.put_bytes_slices(&mut out, values.iter().copied())
            .unwrap();
        enc.finish(&mut out).unwrap();
        out
    }

    fn encode_plain(values: &[&[u8]]) -> Vec<u8> {
        let mut out = Vec::new();
        for v in values {
            out.extend_from_slice(&(v.len() as u32).to_le_bytes());
            out.extend_from_slice(v);
        }
        out
    }

    fn assert_valid_utf8_leaf(leaf: ViewLeaf, expected: &[&str]) {
        let ViewLeaf::Utf8(leaf) = leaf else {
            panic!("expected Utf8View");
        };
        let verified = Utf8Views::try_new(
            leaf.views_buffer().clone(),
            leaf.buffers().to_vec().into_boxed_slice(),
            leaf.offset(),
            leaf.len(),
        )
        .expect("ViewBuf must only emit structurally and UTF-8 valid views");
        let bin = verified.as_binary();
        let got: Vec<&str> = (0..verified.len())
            .map(|i| std::str::from_utf8(bin.value(i)).unwrap())
            .collect();
        assert_eq!(got, expected);
    }

    #[test]
    fn same_page_id_different_buffers_short_then_long_allocates_distinct_slots() {
        let short_val = b"short-page-a-val!";
        let long_pad = b"leading-padding-to-push-offset-past-page-a-end";
        let long_val = b"long-page-b-value-strictly-past-short-page-a-length";

        let raw_a = encode_plain(&[short_val]);
        let raw_b = encode_plain(&[long_pad, long_val]);
        assert!(raw_b.len() > raw_a.len() * 3);

        let page_buf_a = PageBuffer::from_vec(raw_a);
        let page_buf_b = PageBuffer::from_vec(raw_b);
        let page_a = PageCtl::new(&page_buf_a, 0, 7, 1, BufMode::Auto);
        let page_b = PageCtl::new(&page_buf_b, 0, 7, 2, BufMode::Auto);

        let mut buf = ViewBuf::new(true);
        buf.decode_plain_page(&page_a, 0, page_buf_a.len(), 1)
            .unwrap();
        buf.decode_plain_page(&page_b, 0, page_buf_b.len(), 2)
            .unwrap();

        let views = buf.test_views_slice();
        assert_eq!((views[0] >> 64) as u32, 0);
        assert_eq!((views[1] >> 64) as u32, 1);
        assert_eq!((views[2] >> 64) as u32, 1);
        assert!(((views[2] >> 96) as u32 as usize) > page_buf_a.len());

        assert_valid_utf8_leaf(
            buf.finish(None, true).unwrap(),
            &[
                std::str::from_utf8(short_val).unwrap(),
                std::str::from_utf8(long_pad).unwrap(),
                std::str::from_utf8(long_val).unwrap(),
            ],
        );

        let mut writer_buf = ViewBuf::new(true);
        writer_buf.reserve_views(3).unwrap();
        {
            let mut w =
                super::super::writers::PageViewWriter::new(&mut writer_buf, &page_a).unwrap();
            w.with_staged(|s| s.push_page_slice(page_buf_a.as_slice(), 4, short_val.len()))
                .unwrap();
        }
        {
            let mut w =
                super::super::writers::PageViewWriter::new(&mut writer_buf, &page_b).unwrap();
            w.with_plain_section(page_buf_b.as_slice(), 0, 2, true, |sec| {
                for _ in 0..2 {
                    let _ = sec.step_frame::<false>()?;
                }
                Ok(())
            })
            .expect("section eligible")
            .unwrap();
        }
        assert_valid_utf8_leaf(
            writer_buf.finish(None, true).unwrap(),
            &[
                std::str::from_utf8(short_val).unwrap(),
                std::str::from_utf8(long_pad).unwrap(),
                std::str::from_utf8(long_val).unwrap(),
            ],
        );
    }

    #[test]
    fn sequential_different_view_dictionaries_allocate_distinct_slots() {
        let dict_a_raw = encode_plain(&[b"dict-a-first-long-entry"]);
        let dict_b_raw = encode_plain(&[
            b"dict-b-padding-longer-than-dict-a-buffer-overall",
            b"dict-b-second-entry-beyond-dict-a-bounds",
        ]);
        let dict_a =
            ViewDictionary::from_plain_buffer(IrBuf::from_vec(dict_a_raw), 1, true).unwrap();
        let dict_b =
            ViewDictionary::from_plain_buffer(IrBuf::from_vec(dict_b_raw), 2, true).unwrap();

        let mut rle_a = Vec::new();
        encode_hybrid(&[0u32], 1, &mut rle_a).unwrap();
        let mut rle_b = Vec::new();
        encode_hybrid(&[0u32, 1u32], 1, &mut rle_b).unwrap();

        let mut buf = ViewBuf::new(true);
        let mut idx_a = HybridDecoder::new(&rle_a, 1).unwrap();
        buf.decode_dict_dense(&dict_a, &mut idx_a.as_bound(), 1, false)
            .unwrap();
        let mut idx_b = HybridDecoder::new(&rle_b, 1).unwrap();
        buf.decode_dict_dense(&dict_b, &mut idx_b.as_bound(), 2, false)
            .unwrap();

        assert_eq!((buf.test_views_slice()[0] >> 64) as u32, 0);
        assert_eq!((buf.test_views_slice()[1] >> 64) as u32, 1);
        assert_eq!((buf.test_views_slice()[2] >> 64) as u32, 1);

        let dict_c_raw = encode_plain(&[b"dict-c-gathered-long-entry-000"]);
        let dict_c =
            ViewDictionary::from_plain_buffer(IrBuf::from_vec(dict_c_raw), 1, true).unwrap();
        buf.with_dict_sink(&dict_c, false, |sink| {
            sink.reserve(1)?;
            sink.push_key_reserved(0);
            Ok(())
        })
        .unwrap();
        assert_eq!((buf.test_views_slice()[3] >> 64) as u32, 2);

        assert_valid_utf8_leaf(
            buf.finish(None, true).unwrap(),
            &[
                "dict-a-first-long-entry",
                "dict-b-padding-longer-than-dict-a-buffer-overall",
                "dict-b-second-entry-beyond-dict-a-bounds",
                "dict-c-gathered-long-entry-000",
            ],
        );
    }

    #[test]
    fn dict_view_sink_gathers_shifted_entries_and_rolls_back_on_error() {
        let dict_a_raw = encode_plain(&[b"dict-a-anchor-long-entry-000"]);
        let dict_b_raw = encode_plain(&[b"short", b"dict-b-shifted-long-entry-01"]);
        let dict_a =
            ViewDictionary::from_plain_buffer(IrBuf::from_vec(dict_a_raw), 1, true).unwrap();
        let dict_b =
            ViewDictionary::from_plain_buffer(IrBuf::from_vec(dict_b_raw), 2, true).unwrap();

        let mut buf = ViewBuf::new(true);
        buf.with_dict_sink(&dict_a, false, |sink| {
            sink.reserve(1)?;
            sink.push_key_reserved(0);
            Ok(())
        })
        .unwrap();
        buf.with_dict_sink(&dict_b, false, |sink| {
            sink.push_repeated(1, 1)?;
            sink.reserve(4)?;
            for &k in &[0, 1] {
                sink.push_key_reserved(k);
            }
            sink.push_nulls(1)?;
            sink.push_key_reserved(1);
            sink.push_null_reserved();
            Ok(())
        })
        .unwrap();

        let len_before = buf.len();
        let err: par1_format::errors::Result<()> = buf.with_dict_sink(&dict_b, false, |sink| {
            sink.push_repeated(1, 2)?;
            Err(par1_format::errors::ParquetError::general("abort"))
        });
        assert!(err.is_err());
        assert_eq!(buf.len(), len_before);

        assert_valid_utf8_leaf(
            buf.finish(None, true).unwrap(),
            &[
                "dict-a-anchor-long-entry-000",
                "dict-b-shifted-long-entry-01",
                "short",
                "dict-b-shifted-long-entry-01",
                "",
                "dict-b-shifted-long-entry-01",
                "",
            ],
        );
    }

    #[test]
    #[should_panic(expected = "non-UTF-8 ViewDictionary used with UTF-8 ViewSink")]
    fn dict_view_sink_rejects_binary_dictionary_on_utf8_buf() {
        let dict = ViewDictionary::from_plain_buffer(
            IrBuf::from_vec(encode_plain(&[b"\xff\xfe"])),
            1,
            false,
        )
        .unwrap();
        let mut buf = ViewBuf::new(true);
        let _ = buf.with_dict_sink(&dict, false, |_| Ok(()));
    }

    #[test]
    #[should_panic(expected = "BoundDeltaLength does not alias page buffer")]
    fn decode_delta_length_page_rejects_wrong_buffer() {
        let encoded_a = encode_delta_length(&[b"page-a-delta-length-long-value"]);
        let encoded_b = encode_delta_length(&[b"page-b-delta-length-long-value"]);
        let page_buf_a = PageBuffer::from_vec(encoded_a);
        let page_buf_b = PageBuffer::from_vec(encoded_b);
        let page_a = PageCtl::new(&page_buf_a, 0, 1, 1, BufMode::Auto);

        let mut wrong_dec = DeltaLengthDecoder::try_new(page_buf_b.as_slice()).unwrap();
        let mut buf = ViewBuf::new(true);
        let _ = buf.decode_delta_length_page(&page_a, &mut wrong_dec.as_bound(), 1);
    }

    #[test]
    #[should_panic(expected = "BoundDeltaLength does not alias page buffer")]
    fn decode_delta_length_page_rejects_wrong_values_start_offset() {
        let mut raw = vec![0u8; 4];
        let encoded = encode_delta_length(&[b"delta-length-long-value-offset-check"]);
        raw.extend_from_slice(&encoded);
        raw.extend_from_slice(&[0u8; 64]);
        let page_buf = PageBuffer::from_vec(raw);

        let mut misaligned_dec = DeltaLengthDecoder::try_new(&page_buf.as_slice()[4..]).unwrap();
        let wrong_page = PageCtl::new(&page_buf, 8, 1, 1, BufMode::Auto);
        let mut buf = ViewBuf::new(true);
        let _ = buf.decode_delta_length_page(&wrong_page, &mut misaligned_dec.as_bound(), 1);
    }

    #[test]
    #[should_panic(expected = "BoundDeltaLength emitted view outside page buffer")]
    fn decode_delta_length_page_rejects_superset_decoder_past_page_end() {
        let encoded = encode_delta_length(&[
            b"first-entry-inside-prefix-slice".as_slice(),
            b"second-entry-extends-past-prefix-slice".as_slice(),
        ]);
        let full = bytes::Bytes::from_owner(encoded);
        let cut = full.len() - 10;
        let prefix = PageBuffer::borrowed(full.slice(0..cut));
        let page = PageCtl::new(&prefix, 0, 1, 2, BufMode::Auto);
        let mut superset_dec = DeltaLengthDecoder::try_new(&full).unwrap();

        let mut buf = ViewBuf::new(true);
        let _ = buf.decode_delta_length_page(&page, &mut superset_dec.as_bound(), 2);
    }

    #[test]
    fn check_emitted_view_offsets_enforces_i32_max_bounds() {
        let payload = b"0123456789abcdef";
        let at_limit = long_view(payload, 0, (MAX_VIEW_OFFSET - payload.len()) as u32);
        assert!(check_emitted_view_offsets(&[at_limit]).is_ok());

        let past_end = long_view(payload, 0, (MAX_VIEW_OFFSET - payload.len() + 1) as u32);
        assert!(check_emitted_view_offsets(&[past_end]).is_err());

        let past_i32_offset = long_view(payload, 0, (i32::MAX as u32) + 1);
        assert!(check_emitted_view_offsets(&[past_i32_offset]).is_err());

        let huge_len_view = u128::from((i32::MAX as u32) + 1) | (u128::from(0x3332_3130u32) << 32);
        assert!(check_emitted_view_offsets(&[huge_len_view]).is_err());
    }

    #[test]
    fn decode_delta_length_page_accepts_matching_page_with_values_start() {
        let mut raw = vec![0xAAu8; 7];
        let encoded = encode_delta_length(&[
            b"short".as_slice(),
            b"delta-length-valid-long-entry-0001".as_slice(),
        ]);
        raw.extend_from_slice(&encoded);
        let page_buf = PageBuffer::from_vec(raw);
        let page = PageCtl::new(&page_buf, 7, 11, 2, BufMode::Auto);
        let mut dec = DeltaLengthDecoder::try_new(&page_buf.as_slice()[7..]).unwrap();

        let mut buf = ViewBuf::new(true);
        buf.decode_delta_length_page(&page, &mut dec.as_bound(), 2)
            .unwrap();
        assert_valid_utf8_leaf(
            buf.finish(None, true).unwrap(),
            &["short", "delta-length-valid-long-entry-0001"],
        );
    }

    #[test]
    fn decode_delta_bytes_caps_max_built_and_rolls_back_on_error() {
        let mut encoded = Vec::new();
        let mut enc = DeltaByteArrayEncoder::new(DeltaLayout::default_for::<i32>());
        let vals: &[&[u8]] = &[
            b"delta-bytes-prefix-alpha-0001",
            b"delta-bytes-prefix-beta--0002",
        ];
        enc.begin(vals.len());
        enc.put_slices(&mut encoded, vals.iter().copied()).unwrap();
        enc.finish(&mut encoded).unwrap();

        let mut dec = DeltaByteArrayDecoder::try_new(&encoded).unwrap();
        let mut buf = ViewBuf::new(true);
        let taken = buf
            .decode_delta_bytes(None, &mut dec.as_bound(), 2, usize::MAX)
            .unwrap();
        assert_eq!(taken, 2);

        let views_before = buf.len();
        let built_before = buf.built_len();
        let mut bad_encoded = Vec::new();
        let mut bad_enc = DeltaByteArrayEncoder::new(DeltaLayout::default_for::<i32>());
        let bad_vals: &[&[u8]] = &[b"delta-bytes-ok-long-value", b"delta-bytes-bad-\xff-long"];
        bad_enc.begin(bad_vals.len());
        bad_enc
            .put_slices(&mut bad_encoded, bad_vals.iter().copied())
            .unwrap();
        bad_enc.finish(&mut bad_encoded).unwrap();
        let mut bad_dec = DeltaByteArrayDecoder::try_new(&bad_encoded).unwrap();
        assert!(
            buf.decode_delta_bytes(None, &mut bad_dec.as_bound(), 2, usize::MAX)
                .is_err()
        );
        assert_eq!(buf.len(), views_before);
        assert_eq!(buf.built_len(), built_before);

        assert_valid_utf8_leaf(
            buf.finish(None, true).unwrap(),
            &[
                "delta-bytes-prefix-alpha-0001",
                "delta-bytes-prefix-beta--0002",
            ],
        );
    }

    #[test]
    fn packed_and_built_arena_transitions_seal_cleanly() {
        let mut buf = ViewBuf::new(true);
        super::super::writers::DirectPackWriter::new(&mut buf, None)
            .with_staged(|s| s.push_direct_pack(b"packed-long-entry-0001", 64))
            .unwrap();
        assert_eq!(buf.built_len(), 0);
        assert!(
            buf.push_built_str(None, "built-long-entry-0002", usize::MAX, |n| {
                par1_format::errors::ParquetError::general_fmt(format_args!("overflow {n}"))
            })
            .unwrap()
        );
        assert!(buf.built_len() > 0);
        super::super::writers::DirectPackWriter::new(&mut buf, None)
            .with_staged(|s| s.push_direct_pack(b"packed-long-entry-0003", 64))
            .unwrap();
        assert_eq!(buf.built_len(), 0);
        assert_valid_utf8_leaf(
            buf.finish(None, true).unwrap(),
            &[
                "packed-long-entry-0001",
                "built-long-entry-0002",
                "packed-long-entry-0003",
            ],
        );
    }

    #[test]
    fn try_transaction_clears_to_valid_empty_when_truncated_before_error() {
        let mut buf = ViewBuf::new(true);
        buf.push_str_inline("aa").unwrap();
        buf.push_str_inline("bb").unwrap();
        let res: par1_format::errors::Result<()> = buf.try_transaction(|b| {
            b.truncate_to(0);
            assert!(b.push_built_str(
                None,
                "long-built-value-referencing-slot-0",
                usize::MAX,
                |n| {
                    par1_format::errors::ParquetError::general_fmt(format_args!("overflow {n}"))
                }
            )?);
            Err(par1_format::errors::ParquetError::general("abort"))
        });
        assert!(res.is_err());
        assert_eq!(buf.len(), 0);
        assert_eq!(buf.built_len(), 0);
        assert_valid_utf8_leaf(buf.finish(None, true).unwrap(), &[]);
    }

    #[test]
    fn compact_buffers_clears_dirty_allocators_and_resets_on_unwind() {
        let val_a = b"span-compacted-value-alpha-01234";
        let val_b = b"pack-compacted-value-beta--56789";
        let raw_a = encode_plain(&[b"unused-prefix-padding-00000000", val_a]);
        let raw_b = encode_plain(&[b"unused-prefix-padding-11111111", val_b]);
        let page_buf_a = PageBuffer::from_vec(raw_a);
        let page_buf_b = PageBuffer::from_vec(raw_b);
        let page_a = PageCtl::new(&page_buf_a, 0, 1, 2, BufMode::Auto);
        let page_b = PageCtl::new(&page_buf_b, 0, 2, 2, BufMode::Auto);

        let off_a = 4 + b"unused-prefix-padding-00000000".len() + 4;
        let off_b = 4 + b"unused-prefix-padding-11111111".len() + 4;
        let slice_a =
            std::str::from_utf8(&page_buf_a.as_slice()[off_a..off_a + val_a.len()]).unwrap();
        let slice_b =
            std::str::from_utf8(&page_buf_b.as_slice()[off_b..off_b + val_b.len()]).unwrap();

        let mut buf = ViewBuf::new(true);
        buf.push_page_str(&page_a, off_a, slice_a, |_| {
            par1_format::errors::ParquetError::general("overflow")
        })
        .unwrap();
        buf.push_page_str(&page_b, off_b, slice_b, |_| {
            par1_format::errors::ParquetError::general("overflow")
        })
        .unwrap();

        let mut call = 0usize;
        buf.compact_buffers(
            None,
            |_, _| Ok(vec![0xFF; 19]),
            |_| Ok(vec![0xEE; 23]),
            |_, _, _, _, _, _| {
                let mode = if call == 0 {
                    CompactMode::Span
                } else {
                    CompactMode::Pack
                };
                call += 1;
                mode
            },
        )
        .unwrap();
        assert_valid_utf8_leaf(
            buf.finish(None, true).unwrap(),
            &[
                std::str::from_utf8(val_a).unwrap(),
                std::str::from_utf8(val_b).unwrap(),
            ],
        );

        let mut buf2 = ViewBuf::new(true);
        buf2.push_page_str(&page_a, off_a, slice_a, |_| {
            par1_format::errors::ParquetError::general("overflow")
        })
        .unwrap();
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = buf2.compact_buffers(
                None,
                |_, _| Ok(Vec::new()),
                |_| panic!("alloc_pack unwind"),
                |_, _, _, _, _, _| CompactMode::Pack,
            );
        }));
        assert!(caught.is_err());
        assert_eq!(buf2.len(), 0);
        assert_valid_utf8_leaf(buf2.finish(None, true).unwrap(), &[]);
    }
}
