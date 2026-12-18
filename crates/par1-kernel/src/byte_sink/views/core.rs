//! Invariant-preserving byte-view accumulator ([`ViewSink`]) for `par1-ir`
//! `Utf8View` and `BinaryView` leaves.

use par1_format::errors::{ParquetError, Result};
use par1_ir::BitSlice;
use par1_ir::buffer::{IrBuf, RawBuf, SliceBatch, with_spare};
use par1_ir::values::{
    BinaryViews, MAX_VIEW_OFFSET, Utf8Views, checked_view_buf_index, checked_view_offset,
};

use crate::bitpack::BitPackedSlice;
use crate::buffers::InitCursor;
use crate::gather_table::{
    gather_dict_keys, gather_narrow_into, gather_spaced_u128_zero, out_of_range,
};
use crate::spread::{spread_in_place_u128_zero, try_spread_in_place};

use super::super::dict::ViewDictionary;
use super::super::errors::{
    BoundSliceSpec, ByteInput, CompactAction, INLINE_HIGH_MASK, SliceRef, ViewLeaf, adopt_vec,
    check_packed_utf8, checked_buf, checked_bytes, empty_view_leaf, extend_vec, finish_view_parts,
    inline_view_slice, outline_view_parts, outline_view_slice, packed_overflow, prefix_long_view,
    rebase_view, reserve_vec, room_fits, shift_view, shift_views, take_empty_vec,
    too_many_view_buffers, verify_slice, verify_spread_count, view_offset_overflow,
};
use super::super::plain_frame::{PLAIN_CHUNK_CAP, PlainSliceRun};
use super::arena::{
    SlabDrop, SlabOps, alloc_slab, finish_sealed_arena, prepare_compact_slots, remap_kept_view,
    seal_arena_with,
};
use super::batch_state::BatchState;

const PACKED_UTF8_FLUSH_BYTES: usize = 64 * 1024;
const SHIFT_CHUNK: usize = 1024;

enum Slot {
    Sealed(IrBuf<u8>),
    Open,
}

#[inline(always)]
fn into_sealed(slot: Slot) -> IrBuf<u8> {
    match slot {
        Slot::Sealed(b) => b,
        Slot::Open => unreachable!(),
    }
}

struct Rollback<'a> {
    sink: &'a mut ViewSink,
    generation: u64,
    views: usize,
    slots: usize,
    arena_slot: Option<u32>,
    arena_len: usize,
    committed: bool,
}

impl<'a> Rollback<'a> {
    #[inline(always)]
    fn new(sink: &'a mut ViewSink) -> Self {
        Self {
            generation: sink.generation,
            views: sink.views.len(),
            slots: sink.slots.len(),
            arena_slot: sink.arena_slot,
            arena_len: sink.arena.len(),
            committed: false,
            sink,
        }
    }

    #[inline(always)]
    fn commit(mut self) {
        self.committed = true;
    }
}

impl Drop for Rollback<'_> {
    #[inline]
    fn drop(&mut self) {
        if self.committed {
            return;
        }
        let s = &mut *self.sink;
        if s.generation != self.generation
            || s.views.len() < self.views
            || s.slots.len() < self.slots
        {
            s.clear();
            return;
        }
        s.views.truncate(self.views);
        s.slots.truncate(self.slots);
        s.arena_slot = self.arena_slot;
        match self.arena_slot {
            Some(idx) if matches!(s.slots.get(idx as usize), Some(Slot::Sealed(_))) => {
                let b = into_sealed(std::mem::replace(&mut s.slots[idx as usize], Slot::Open));
                s.arena = b.bytes()[..self.arena_len].to_vec();
            }
            Some(_) => s.arena.truncate(self.arena_len),
            None => s.arena.clear(),
        }
    }
}

/// Invariant-preserving accumulator for `par1-ir` 16-byte view leaves
/// ([`Utf8Views`] and [`BinaryViews`]).
///
/// Tracks inline views (`<= 12` bytes), zero-copy slices referencing sealed
/// page or dictionary buffers (`push_slice`, [`Self::with_batch`],
/// [`Self::with_dict_sink`]), and copied payloads staged in an open arena
/// (`push_arena`), enforcing UTF-8 validity when `is_utf8` is `true`. Supports
/// null padding and in-place spreading ([`Self::push_nulls`],
/// [`Self::spread_in_place`]), atomic rollback via [`Self::try_transaction`],
/// buffer-slot compaction via [`Self::compact_slots`], and finishing into a
/// validated [`ViewLeaf`] with [`Self::finish`].
pub struct ViewSink {
    views: Vec<u128>,
    slots: Vec<Slot>,
    arena: Vec<u8>,
    arena_slot: Option<u32>,
    is_utf8: bool,
    generation: u64,
}

impl ViewSink {
    /// Creates an empty view sink (`is_utf8 == true` enforces strict UTF-8).
    pub fn new(is_utf8: bool) -> Self {
        Self {
            views: Vec::new(),
            slots: Vec::new(),
            arena: Vec::new(),
            arena_slot: None,
            is_utf8,
            generation: 0,
        }
    }

    #[inline(always)]
    fn bump(&mut self) {
        self.generation = self.generation.wrapping_add(1);
    }

    /// Resets `self` to an empty, valid state.
    pub fn clear(&mut self) {
        self.views.clear();
        self.slots.clear();
        self.arena.clear();
        self.arena_slot = None;
        self.bump();
    }

    /// Whether strict UTF-8 validation is active.
    #[inline(always)]
    pub fn is_utf8(&self) -> bool {
        self.is_utf8
    }
    /// Number of views accumulated so far.
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.views.len()
    }
    /// Shared slice of accumulated view descriptors.
    #[inline(always)]
    pub fn views(&self) -> &[u128] {
        &self.views
    }
    /// Open arena `(slot, len, capacity)`.
    #[inline(always)]
    pub fn arena_info(&self) -> (Option<u32>, usize, usize) {
        (self.arena_slot, self.arena.len(), self.arena.capacity())
    }
    /// Number of registered backing buffer slots.
    #[inline(always)]
    pub fn slots_len(&self) -> usize {
        self.slots.len()
    }

    /// Backing bytes of slot `index`, if present.
    #[inline(always)]
    pub fn slot_bytes(&self, index: usize) -> Option<&[u8]> {
        match self.slots.get(index)? {
            Slot::Sealed(b) => Some(b.bytes()),
            Slot::Open => Some(&self.arena),
        }
    }

    /// Whether sealed slot `index` aliases `bytes` with identical pointer and length.
    #[inline(always)]
    pub fn slot_matches_slice(&self, index: u32, bytes: &[u8]) -> bool {
        matches!(self.slots.get(index as usize), Some(Slot::Sealed(b))
            if std::ptr::eq(b.bytes().as_ptr(), bytes.as_ptr()) && b.bytes().len() == bytes.len())
    }

    /// Adopts empty pooled `views` and/or `arena` buffers when currently unallocated.
    #[inline]
    pub fn adopt_empty_bufs(&mut self, views: Option<Vec<u128>>, arena: Option<Vec<u8>>) {
        adopt_vec(&mut self.views, views, true);
        adopt_vec(&mut self.arena, arena, self.arena_slot.is_none());
    }

    /// Detaches empty unattached `views` and/or `arena` buffers for pooling.
    #[inline]
    pub fn take_empty_bufs(&mut self) -> (Option<Vec<u128>>, Option<Vec<u8>>) {
        (
            take_empty_vec(&mut self.views, true),
            take_empty_vec(&mut self.arena, self.arena_slot.is_none()),
        )
    }

    /// Reserves room for `n` additional view descriptors.
    #[inline]
    pub fn reserve_views(&mut self, n: usize) -> Result<()> {
        reserve_vec(&mut self.views, n)
    }

    /// Appends `n` empty/null view descriptors (`0`).
    #[inline]
    pub fn push_nulls(&mut self, n: usize) -> Result<()> {
        reserve_vec(&mut self.views, n)?;
        self.views.resize(self.views.len() + n, 0);
        Ok(())
    }

    /// Truncates accumulated views to `len` (`<= self.len()`).
    #[inline]
    pub fn truncate_to(&mut self, len: usize) {
        assert!(len <= self.views.len(), "truncate past views length");
        self.views.truncate(len);
        self.bump();
    }

    #[inline(always)]
    pub(super) fn pop_scatter(&mut self, start_view: usize, targets: &[(u32, u32)]) {
        let view = self.views.pop().expect("scatter requires staged view");
        assert!(start_view <= self.views.len(), "scatter start OOB");
        self.bump();
        let dst = &mut self.views[start_view..];
        for &(_, slot) in targets {
            dst[slot as usize] = view;
        }
    }

    /// Executes `f` with atomic rollback on error or unwind.
    #[inline]
    pub fn try_transaction<R>(&mut self, f: impl FnOnce(&mut Self) -> Result<R>) -> Result<R> {
        let guard = Rollback::new(self);
        let res = f(guard.sink);
        if res.is_ok() {
            guard.commit();
        }
        res
    }

    /// Spreads dense views from `start` back-to-front across `validity`.
    #[inline]
    pub fn spread_in_place(&mut self, start: usize, validity: &BitSlice<'_>) -> Result<()> {
        let validity = verify_spread_count(self.views.len(), start, 0, validity, "values")?;
        self.bump();
        try_spread_in_place(&mut self.views, start, validity.len(), |s| {
            spread_in_place_u128_zero(s, &validity)
        })
    }

    /// Seals the open arena into its slot, optionally copying into `trim` and attaching `hook`.
    #[inline]
    pub fn seal_arena(
        &mut self,
        trim: Option<Vec<u8>>,
        hook: Option<SlabDrop>,
    ) -> Option<(u32, Option<Vec<u8>>)> {
        let idx = self.arena_slot?;
        let (buf, replaced) = finish_sealed_arena(&mut self.arena, trim, hook);
        self.arena_slot = None;
        self.slots[idx as usize] = Slot::Sealed(buf);
        Some((idx, replaced))
    }

    #[inline(always)]
    fn push_view(&mut self, view: u128) -> Result<()> {
        reserve_vec(&mut self.views, 1)?;
        self.views.push(view);
        Ok(())
    }

    #[inline(always)]
    fn seal_with(&mut self, slabs: Option<&mut SlabOps<'_>>) {
        let (len, cap) = (self.arena.len(), self.arena.capacity());
        seal_arena_with(slabs, len, cap, |t, h| self.seal_arena(t, h));
    }

    #[inline]
    fn ensure_arena_slot(
        &mut self,
        need: usize,
        mut slabs: Option<&mut SlabOps<'_>>,
        on_err: fn(usize) -> ParquetError,
    ) -> Result<u32> {
        if self.arena_slot.is_some() && self.arena.len().saturating_add(need) > MAX_VIEW_OFFSET {
            self.seal_with(slabs.as_deref_mut());
        }
        if let Some(i) = self.arena_slot {
            reserve_vec(&mut self.arena, need)?;
            return Ok(i);
        }
        if need > MAX_VIEW_OFFSET {
            return Err(on_err(need));
        }
        let i = checked_view_buf_index(self.slots.len()).ok_or_else(too_many_view_buffers)?;
        reserve_vec(&mut self.slots, 1)?;
        if self.arena.capacity() == 0
            && let Some(s) = slabs
        {
            self.arena = alloc_slab(s, need)?;
        } else {
            reserve_vec(&mut self.arena, need)?;
        }
        self.slots.push(Slot::Open);
        self.arena_slot = Some(i);
        Ok(i)
    }

    #[inline]
    fn append_arena_bytes(
        &mut self,
        slice: &[u8],
        limit: Option<usize>,
        slabs: Option<&mut SlabOps<'_>>,
        on_err: fn(usize) -> ParquetError,
    ) -> Result<Option<(u32, u32)>> {
        let (len, used, empty) = (slice.len(), self.arena.len(), self.views.is_empty());
        if !room_fits(used, MAX_VIEW_OFFSET, limit, len, empty, on_err)? {
            return Ok(None);
        }
        let idx = self.ensure_arena_slot(len, slabs, on_err)?;
        let off = checked_view_offset(self.arena.len(), len).ok_or_else(|| on_err(len))?;
        self.arena.extend_from_slice(slice);
        Ok(Some((idx, off)))
    }

    #[inline]
    fn push_sealed_slot(&mut self, buf: IrBuf<u8>) -> Result<u32> {
        let idx = checked_view_buf_index(self.slots.len()).ok_or_else(too_many_view_buffers)?;
        reserve_vec(&mut self.slots, 1)?;
        self.slots.push(Slot::Sealed(buf));
        Ok(idx)
    }

    /// Appends `input` into inline or open-arena storage (optionally capped by `limit` or backed by `slabs`).
    #[inline(always)]
    pub fn push_arena(
        &mut self,
        input: ByteInput<'_>,
        limit: Option<usize>,
        slabs: Option<&mut SlabOps<'_>>,
        on_err: fn(usize) -> ParquetError,
    ) -> Result<bool> {
        let bytes = checked_bytes(self.is_utf8, input)?;
        if bytes.len() <= 12 {
            self.push_view(inline_view_slice(bytes, bytes.len()))?;
            return Ok(true);
        }
        let Some((idx, off)) = self.append_arena_bytes(bytes, limit, slabs, on_err)? else {
            return Ok(false);
        };
        self.push_view(outline_view_slice(bytes, idx, off))?;
        Ok(true)
    }

    #[inline(always)]
    fn push_batch_inner<const CHECK_UTF8: bool, const MIN_INLINE: usize, const N: usize>(
        &mut self,
        batch: &SliceBatch<'_, MIN_INLINE, N>,
        slabs: &mut SlabOps<'_>,
    ) -> Result<()> {
        const { assert!(MIN_INLINE == 12) };
        let (k, long_bytes) = (batch.len(), batch.long_bytes());
        reserve_vec(&mut self.views, k)?;
        let (mut ascii_or, mut base) = (0u128, 0usize);
        let mut mk_inline = |s: &[u8]| {
            let v = inline_view_slice(s, s.len());
            if CHECK_UTF8 {
                ascii_or |= v;
            }
            v
        };
        if long_bytes == 0 {
            with_spare(&mut self.views, k, |vc| {
                vc.write_mapped(batch.as_slice(), |&s| mk_inline(s));
            });
        } else {
            assert!(self.arena.len().saturating_add(long_bytes) <= MAX_VIEW_OFFSET);
            let idx = self.ensure_arena_slot(long_bytes, Some(slabs), packed_overflow)?;
            base = self.arena.len();
            let Self { views, arena, .. } = self;
            with_spare(arena, long_bytes, |dc| {
                with_spare(views, k, |vc| {
                    dc.pack_slice_batch_into(vc, batch, &mut mk_inline, |s, p4, off| {
                        outline_view_parts(s, p4, idx, (base + off) as u32)
                    });
                });
            });
        }
        if CHECK_UTF8 {
            let tail = (long_bytes > 0).then(|| &self.arena[base..]);
            check_packed_utf8(true, ascii_or, tail, batch.as_slice())?;
        }
        Ok(())
    }

    #[inline(always)]
    pub(super) fn push_packed_batch_fast<const MIN_INLINE: usize, const N: usize>(
        &mut self,
        batch: &SliceBatch<'_, MIN_INLINE, N>,
        slabs: &mut SlabOps<'_>,
    ) -> Result<()> {
        if self.is_utf8 {
            self.try_transaction(|s| s.push_batch_inner::<true, MIN_INLINE, N>(batch, slabs))
        } else {
            self.push_batch_inner::<false, MIN_INLINE, N>(batch, slabs)
        }
    }

    #[inline(always)]
    pub(super) fn push_plain_run_fast(
        &mut self,
        run: PlainSliceRun<'_, '_>,
        slabs: &mut SlabOps<'_>,
    ) -> Result<()> {
        assert!(
            !self.is_utf8 || run.is_utf8(),
            "unvalidated PlainSliceRun pushed into UTF-8 ViewSink"
        );
        self.push_batch_inner::<false, 12, PLAIN_CHUNK_CAP>(run.batch(), slabs)
    }

    #[inline(always)]
    fn push_slice_raw(
        &mut self,
        loc: SliceRef<'_>,
        bytes: &[u8],
        make_buf: impl FnOnce() -> IrBuf<u8>,
        on_err: impl FnOnce(usize) -> ParquetError,
    ) -> Result<Option<u32>> {
        if bytes.len() <= 12 {
            self.push_view(inline_view_slice(bytes, bytes.len()))?;
            return Ok(None);
        }
        let ptr = Some(bytes.as_ptr());
        let (s, off) = verify_slice(loc.buf, loc.abs_off, bytes.len(), ptr, on_err)?;
        let idx = match loc.slot_hint {
            Some(i) if self.slot_matches_slice(i, loc.buf) => i,
            _ => self.push_sealed_slot(checked_buf(loc.buf, make_buf))?,
        };
        self.push_view(outline_view_slice(s, idx, off))?;
        Ok(Some(idx))
    }

    /// Emits a zero-copy view aliasing `loc`.
    #[inline(always)]
    pub fn push_slice(
        &mut self,
        loc: SliceRef<'_>,
        input: ByteInput<'_>,
        make_buf: impl FnOnce() -> IrBuf<u8>,
        on_err: impl FnOnce(usize) -> ParquetError,
    ) -> Result<Option<u32>> {
        let bytes = checked_bytes(self.is_utf8, input)?;
        self.push_slice_raw(loc, bytes, make_buf, on_err)
    }

    /// Compacts sealed buffer slots according to `actions`, returning the number of newly packed slots.
    pub fn compact_slots(
        &mut self,
        actions: &[CompactAction],
        slabs: &mut SlabOps<'_>,
        alloc_span: &mut dyn FnMut(usize, usize) -> Result<(Vec<u8>, Option<SlabDrop>)>,
    ) -> Result<usize> {
        assert!(self.arena_slot.is_none() && actions.len() == self.slots.len());
        self.bump();
        let mut old_views = std::mem::take(&mut self.views);
        let mut old_bufs: Vec<_> = std::mem::take(&mut self.slots)
            .into_iter()
            .map(|s| Some(into_sealed(s)))
            .collect();
        let (kept, remaps) = prepare_compact_slots(&mut old_bufs, actions, alloc_span)?;
        self.slots.extend(kept.into_iter().map(Slot::Sealed));
        let base_slots = self.slots.len();
        for v in &mut old_views {
            let len = *v as u32 as usize;
            if len <= 12 {
                continue;
            }
            let (oi, oo) = ((*v >> 64) as u32 as usize, (*v >> 96) as u32 as usize);
            let (ni, no) = if let Some(pair) = remap_kept_view(oi, oo, len, &remaps, actions) {
                pair
            } else {
                let bytes = &old_bufs[oi].as_ref().unwrap().bytes()[oo..oo + len];
                self.append_arena_bytes(bytes, None, Some(slabs), packed_overflow)?
                    .unwrap()
            };
            *v = rebase_view(*v, ni, no);
        }
        if self.arena_slot.is_some() {
            self.seal_with(Some(slabs));
        }
        self.views = old_views;
        Ok(self.slots.len() - base_slots)
    }

    /// Runs `f` against a scoped [`DictViewSink`] for `dict`.
    #[inline]
    pub fn with_dict_sink<R>(
        &mut self,
        dict: &ViewDictionary,
        cached_base: Option<u32>,
        f: impl FnOnce(&mut DictViewSink<'_>) -> Result<R>,
    ) -> Result<(R, u32)> {
        assert!(
            !self.is_utf8 || dict.is_utf8(),
            "non-UTF-8 ViewDictionary used with UTF-8 ViewSink"
        );
        let (base, shift_hi, append) =
            dict.resolve_base(cached_base, self.slots.len(), |s, b| {
                self.slot_matches_slice(s, b)
            })?;
        if append {
            reserve_vec(&mut self.slots, dict.buffers().len())?;
            self.slots
                .extend(dict.buffers().iter().cloned().map(Slot::Sealed));
        }
        let mut s = DictViewSink {
            guard: Rollback::new(self),
            dict: dict.views(),
            shift_hi,
        };
        let val = f(&mut s)?;
        s.guard.commit();
        Ok((val, base))
    }

    /// Runs `f` against a closure-scoped staged/section [`ViewBatch`] with
    /// atomic rollback on error or unwind.
    ///
    /// Returns `(value, used_slot)` where `used_slot` is `Some(slot_idx)` iff
    /// `bound` is `Some` and the batch emitted at least one out-of-line view
    /// referencing the bound buffer.
    #[inline]
    pub fn with_batch<R>(
        &mut self,
        bound: Option<BoundSliceSpec<'_>>,
        pos: usize,
        validate_utf8: bool,
        make_buf: impl FnOnce() -> IrBuf<u8>,
        f: impl FnOnce(&mut ViewBatch<'_>) -> Result<R>,
    ) -> Result<(R, Option<u32>)> {
        assert!(
            !self.is_utf8 || validate_utf8,
            "cannot disable UTF-8 on UTF-8 ViewSink"
        );
        let state = BatchState::new(bound, pos, validate_utf8, self.slots.len(), |i, b| {
            self.slot_matches_slice(i, b)
        })?;
        let arena_mark = self.arena.len();
        let mut batch = ViewBatch {
            guard: Rollback::new(self),
            state,
            arena_mark,
        };
        let inner = f(&mut batch);
        let flush = batch.flush_all();
        let ViewBatch { guard, state, .. } = batch;
        let out = state.finish(flush, inner, |slot_idx, full_buf| {
            if !guard.sink.slot_matches_slice(slot_idx, full_buf) {
                let buf = checked_buf(full_buf, make_buf);
                assert_eq!(guard.sink.push_sealed_slot(buf)?, slot_idx);
            }
            Ok(())
        })?;
        guard.commit();
        Ok(out)
    }

    /// Seals any open arena, commits accumulated views and buffer slots into a
    /// validated [`ViewLeaf`], and resets `self` to empty.
    ///
    /// When `fit_excess` is `true`, an oversized view descriptor buffer may be
    /// shrunk to fit. Descriptor bounds, prefixes, and UTF-8 validity are not
    /// re-scanned because every writer maintains them on append.
    pub fn finish(&mut self, fit_excess: bool) -> Result<ViewLeaf> {
        self.bump();
        self.seal_arena(None, None);
        if self.views.is_empty() {
            self.slots.clear();
            return Ok(empty_view_leaf(self.is_utf8));
        }
        let (views, len) = finish_view_parts(std::mem::take(&mut self.views), fit_excess);
        let raw_bufs: Box<[RawBuf]> = std::mem::take(&mut self.slots)
            .into_iter()
            .map(|s| into_sealed(s).into_raw())
            .collect();
        if self.is_utf8 {
            // SAFETY: [invariant] every descriptor is inline UTF-8 or out-of-line into
            // `raw_bufs` within `i32::MAX` bounds with verified prefix and UTF-8 bytes.
            #[expect(
                unsafe_code,
                reason = "ViewSink maintains valid UTF-8 and in-bounds view descriptors"
            )]
            Ok(ViewLeaf::Utf8(unsafe {
                Utf8Views::new_unchecked(views, raw_bufs, 0, len)
            }))
        } else {
            // SAFETY: [invariant] every descriptor is inline or out-of-line into
            // `raw_bufs` within `i32::MAX` bounds with verified prefix.
            #[expect(
                unsafe_code,
                reason = "ViewSink maintains in-bounds view descriptors and verified prefixes"
            )]
            Ok(ViewLeaf::Binary(unsafe {
                BinaryViews::new_unchecked(views, raw_bufs, 0, len)
            }))
        }
    }
}

/// Scoped dictionary view writer whose slot registration and UTF-8 compatibility were verified on entry.
pub struct DictViewSink<'a> {
    guard: Rollback<'a>,
    dict: &'a [u128],
    shift_hi: u128,
}

impl DictViewSink<'_> {
    /// Number of entries in the bound dictionary.
    #[inline(always)]
    pub fn dict_len(&self) -> usize {
        self.dict.len()
    }
    /// Reserves room for `n` additional views.
    #[inline(always)]
    pub fn reserve(&mut self, n: usize) -> Result<()> {
        reserve_vec(&mut self.guard.sink.views, n)
    }
    /// Pushes one null/empty view into already-reserved capacity.
    #[inline(always)]
    pub fn push_null_reserved(&mut self) {
        self.guard.sink.views.push(0);
    }
    /// Spreads dense views appended since entering this scope across `mask`.
    #[inline(always)]
    pub fn spread_from_start(&mut self, mask: &BitSlice<'_>) -> Result<()> {
        self.guard.sink.spread_in_place(self.guard.views, mask)
    }
    /// Pushes dictionary entry `key` into already-reserved capacity.
    #[inline(always)]
    pub fn push_key_reserved(&mut self, key: u32) {
        let v = shift_view(self.dict[key as usize], self.shift_hi);
        self.guard.sink.views.push(v);
    }

    #[inline(always)]
    fn extend_shifted(
        &mut self,
        n: usize,
        f: impl FnOnce(&[u128], &mut InitCursor<'_, u128>) -> Result<()>,
    ) -> Result<()> {
        let (start, dict) = (self.guard.sink.views.len(), self.dict);
        extend_vec(&mut self.guard.sink.views, n, |out| f(dict, out))?;
        if self.shift_hi != 0 {
            shift_views(&mut self.guard.sink.views[start..], self.shift_hi);
        }
        Ok(())
    }

    /// Appends `count` copies of dictionary entry `key`.
    #[inline]
    pub fn push_repeated(&mut self, key: u32, count: usize) -> Result<()> {
        let &raw = self
            .dict
            .get(key as usize)
            .ok_or_else(|| out_of_range(key, self.dict.len()))?;
        let v = shift_view(raw, self.shift_hi);
        extend_vec(&mut self.guard.sink.views, count, |c| {
            c.write_fill_fast(count, v);
            Ok(())
        })
    }

    /// Validates and gathers `keys` from the bound dictionary.
    #[inline]
    pub fn gather_keys(&mut self, keys: &[u32], prefetch: bool) -> Result<()> {
        if keys.is_empty() {
            return Ok(());
        }
        self.extend_shifted(keys.len(), |d, c| gather_dict_keys(d, keys, prefetch, c))
    }

    /// Gathers a narrow (`W = 1..=8`, `N = 1 << W`) bit-packed run from the dictionary.
    #[inline]
    pub fn gather_narrow<const W: usize, const N: usize>(
        &mut self,
        slice: BitPackedSlice<'_>,
        offset: usize,
        len: usize,
    ) -> Result<()> {
        let step = if self.shift_hi != 0 { SHIFT_CHUNK } else { len };
        let mut pos = 0;
        while pos < len {
            let chunk = (len - pos).min(step);
            self.extend_shifted(chunk, |d, out| {
                gather_narrow_into::<u128, W, N>(d, slice, offset + pos, chunk, out)
            })?;
            pos += chunk;
        }
        Ok(())
    }

    /// Validates `keys` and scatters dictionary views across `validity`.
    #[inline]
    pub fn gather_spaced(&mut self, keys: &[u32], validity: &BitSlice<'_>) -> Result<()> {
        self.extend_shifted(validity.len(), |d, out| {
            gather_spaced_u128_zero(d, keys, validity, out)
        })
    }
}

/// Closure-scoped staged + bound-section writer opened by [`ViewSink::with_batch`].
///
/// Uses `#[repr(C)]` so hot rollback and arena-tracking fields stay ahead of
/// the cold UTF-8 staging buffers inside `BatchState`.
#[repr(C)]
pub struct ViewBatch<'a> {
    guard: Rollback<'a>,
    arena_mark: usize,
    state: BatchState<'a>,
}

impl<'a> ViewBatch<'a> {
    #[inline(always)]
    pub(super) fn state(&self) -> &BatchState<'a> {
        &self.state
    }
    #[inline(always)]
    pub(super) fn sink(&self) -> &ViewSink {
        self.guard.sink
    }
    /// Number of views emitted during this batch.
    #[inline(always)]
    pub fn written(&self) -> usize {
        self.guard.sink.views.len() - self.guard.views
    }
    /// Reserves room for `n` additional views.
    #[inline]
    pub fn reserve(&mut self, n: usize) -> Result<()> {
        self.state.track(reserve_vec(&mut self.guard.sink.views, n))
    }
    /// Appends `n` null/empty views (`0`).
    #[inline(always)]
    pub fn push_nulls(&mut self, n: usize) -> Result<()> {
        self.state.track(self.guard.sink.push_nulls(n))
    }
    /// Stages a rejected string for bulk UTF-8 validation without emitting a view.
    #[inline(always)]
    pub fn stage_rejected(&mut self, slice: &[u8]) -> Result<()> {
        self.state.stage_rejected(slice)
    }

    /// Emits an inline view (`len <= 12`) and stages non-ASCII bytes for UTF-8 validation.
    #[inline(always)]
    pub fn push_inline(&mut self, tail: &[u8], len: usize) -> Result<()> {
        assert!(len <= 12 && len <= tail.len());
        let view = inline_view_slice(tail, len);
        let r = self.guard.sink.push_view(view);
        r.map_err(|e| self.state.on_error(&tail[..len], e))?;
        if self.state.is_utf8() && (view & INLINE_HIGH_MASK) != 0 {
            self.state.stage_rejected(&tail[..len])?;
        }
        Ok(())
    }

    /// Flushes pending UTF-8 and runs `f` directly against the underlying
    /// [`ViewSink`], updating open-arena tracking and latching any error.
    #[inline(always)]
    pub fn with_flushed_sink<R>(
        &mut self,
        f: impl FnOnce(&mut ViewSink) -> Result<R>,
    ) -> Result<R> {
        assert!(
            !self.state.is_bound() && (!self.state.is_utf8() || self.guard.sink.is_utf8),
            "with_flushed_sink requires unbound ViewBatch with matching UTF-8 mode"
        );
        self.flush_all()?;
        let r = f(self.guard.sink);
        self.arena_mark = self.guard.sink.arena.len();
        self.state.track(r)
    }

    #[inline(always)]
    pub(super) fn try_push_arena_fast(
        &mut self,
        slice: &[u8],
        limit: Option<usize>,
    ) -> Result<bool> {
        let (len, utf8) = (slice.len(), self.state.is_utf8());
        let nul = utf8 && slice[len - 1] >= 0x80;
        let alloc_len = len + usize::from(nul);
        let s = &mut *self.guard.sink;
        let start = s.arena.len();
        let Some(idx) = s.arena_slot.filter(|_| {
            limit.is_none_or(|lim| start + len <= lim.min(MAX_VIEW_OFFSET))
                && s.arena.capacity() - start >= alloc_len
                && s.views.len() < s.views.capacity()
                && start.saturating_add(alloc_len) <= MAX_VIEW_OFFSET
        }) else {
            return Ok(false);
        };
        s.arena.extend_from_slice(slice);
        if nul {
            s.arena.push(0);
        }
        s.views.push(outline_view_slice(slice, idx, start as u32));
        if utf8 && start + alloc_len - self.arena_mark >= PACKED_UTF8_FLUSH_BYTES {
            self.flush_all()?;
        }
        Ok(true)
    }

    /// Reuses the previous out-of-line view truncated to `prefix_len` (`> 12`) in `O(1)` time.
    #[inline(always)]
    pub(crate) fn push_last_prefix(&mut self, prefix_len: usize) -> Result<bool> {
        let Some(&prev) = self.guard.sink.views.last() else {
            return Ok(false);
        };
        let r = prefix_long_view(prev, prefix_len, self.state.is_utf8(), |slot| {
            self.guard.sink.slot_bytes(slot).expect("slot")
        });
        let Some(view) = self.state.track(r)? else {
            return Ok(false);
        };
        self.state.track(self.guard.sink.push_view(view))?;
        Ok(true)
    }

    /// Emits a zero-copy long view aliasing `loc` and stages its bytes for UTF-8 validation.
    #[inline(always)]
    pub fn push_zero_copy(
        &mut self,
        loc: SliceRef<'_>,
        slice: &[u8],
        make_buf: impl FnOnce() -> IrBuf<u8>,
    ) -> Result<u32> {
        assert!(!self.state.is_bound(), "push_zero_copy on bound ViewBatch");
        let r = self
            .guard
            .sink
            .push_slice_raw(loc, slice, make_buf, view_offset_overflow);
        let idx = r
            .map_err(|e| self.state.on_error(slice, e))?
            .expect("push_zero_copy expects long slice");
        self.state.stage_rejected(slice)?;
        Ok(idx)
    }

    /// Emits a slice from the bound target buffer (`Some(data)` checks aliasing; `None` indexes [`Self::section`]).
    #[inline(always)]
    pub fn push_bound_entry(
        &mut self,
        data: Option<&[u8]>,
        start: usize,
        len: usize,
    ) -> Result<()> {
        let (slice, view, long) = self.state.entry_view(data, start, len);
        if !long {
            return self.push_inline(slice, len);
        }
        self.state.track(self.guard.sink.push_view(view))?;
        self.state.stage_rejected(slice)
    }

    /// Consumes a contiguous `PLAIN` frame at [`Self::pos`] of verified length `len`.
    #[inline(always)]
    pub fn consume_plain_frame(&mut self, len: usize, emit: bool) -> Result<()> {
        if let Some(view) = self.state.consume_plain_frame(len, emit)? {
            self.guard.sink.views.push(view);
        }
        Ok(())
    }

    /// Reads and validates one `PLAIN` frame at [`Self::pos`], emitting a view iff
    /// `(len == 0) == WANT_EMPTY`, and returns `len == 0`.
    #[inline(always)]
    pub fn step_plain_frame<const WANT_EMPTY: bool>(&mut self) -> Result<bool> {
        let (is_empty, view) = self.state.step_plain_frame::<WANT_EMPTY>()?;
        if let Some(v) = view {
            self.guard.sink.views.push(v);
        }
        Ok(is_empty)
    }

    /// Reads and validates one `PLAIN` frame at [`Self::pos`] without emitting a view,
    /// returning `len == 0`.
    #[inline(always)]
    pub fn skip_plain_frame(&mut self) -> Result<bool> {
        self.state.skip_plain_frame()
    }

    /// Consumes four consecutive empty `PLAIN` frames (16 zero bytes) at [`Self::pos`].
    #[inline(always)]
    pub fn try_four_empty(&mut self, emit: bool) -> bool {
        if !self.state.try_four_empty() {
            return false;
        }
        if emit {
            self.guard.sink.views.extend_from_slice(&[0u128; 4]);
        }
        true
    }

    /// Flushes contiguous section UTF-8 validation up to [`Self::pos`].
    #[inline(always)]
    pub fn flush_section_utf8(&mut self) -> Result<()> {
        self.state.flush_section()
    }

    /// Flushes all staged, open-arena, and section UTF-8 state.
    #[inline]
    pub fn flush_all(&mut self) -> Result<()> {
        let end = self.guard.sink.arena.len();
        let tail = &self.guard.sink.arena[self.arena_mark..end];
        self.arena_mark = end;
        self.state.flush_all(tail)
    }

    /// Flushes pending UTF-8 and re-anchors the section cursor at `offset`.
    #[inline]
    pub fn seek_section(&mut self, offset: usize) -> Result<()> {
        self.flush_all()?;
        self.state.seek_flushed(offset);
        Ok(())
    }

    /// Bulk-emits `count` contiguous section spans starting at [`Self::pos`] using
    /// `HDR == 4` (`PLAIN`) or `HDR == 0` (`DELTA_LENGTH`), verifying framing and UTF-8 locally.
    #[inline(always)]
    pub fn extend_section_spans<const HDR: usize>(
        &mut self,
        count: usize,
        next_len: impl FnMut(usize) -> Result<usize>,
    ) -> Result<()> {
        const { assert!(HDR == 0 || HDR == 4) };
        if count == 0 {
            return Ok(());
        }
        self.state.flush_section()?;
        let state = &mut self.state;
        let res = extend_vec(&mut self.guard.sink.views, count, |cur| {
            state.fill_spans::<HDR>(count, cur, next_len)
        });
        state.track(res)
    }

    /// Decodes `n` `PLAIN` values from `self.section()[self.pos()..]` via the fixed-stride SIMD + masked-UTF-8 kernel.
    #[inline]
    pub(crate) fn decode_plain_section(&mut self, n: usize) -> Result<usize> {
        self.state.check_plain_decode(n)?;
        self.state.flush_section()?;
        let state = &mut self.state;
        let res = extend_vec(&mut self.guard.sink.views, n, |cur| {
            state.decode_plain(n, cur)
        });
        state.track(res)
    }
}
