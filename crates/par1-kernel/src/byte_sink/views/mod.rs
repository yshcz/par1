//! Safe convenience wrappers and slot compaction policy layered above
//! [`ViewSink`], [`ViewBatch`], and [`DictViewSink`].

mod arena;
mod batch_state;
mod core;

use par1_format::errors::{ParquetError, Result};
use par1_ir::buffer::{IrBuf, SliceBatch};
use par1_ir::values::MAX_VIEW_OFFSET;

use super::dict::ViewDictionary;
use super::errors::{
    ByteInput, CompactAction, SliceRef, built_room_fits, built_view_overflow, invalid_utf8,
    packed_overflow,
};
use super::plain_frame::PlainSliceRun;

pub use arena::{ArenaPool, ArenaRelease, SlabDrop, SlabOps};
pub use core::{DictViewSink, ViewBatch, ViewSink};

impl ViewSink {
    /// Whether zero views have been accumulated.
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Byte length of the open arena.
    #[inline(always)]
    pub fn built_len(&self) -> usize {
        self.arena_info().1
    }

    /// Byte length and capacity of the open arena.
    #[inline(always)]
    pub fn packed_len_cap(&self) -> (usize, usize) {
        let (_, len, cap) = self.arena_info();
        (len, cap)
    }

    /// Slot index of the open arena, if any.
    #[inline(always)]
    pub fn packed_slot(&self) -> Option<u32> {
        self.arena_info().0
    }

    /// Seals the open arena without trimming or drop hook, returning the slot index.
    #[inline(always)]
    pub fn seal_built(&mut self) -> Option<u32> {
        self.seal_arena(None, None).map(|(i, _)| i)
    }

    /// Appends one null/empty view (`0`).
    #[inline(always)]
    pub fn push_null(&mut self) -> Result<()> {
        self.push_nulls(1)
    }

    /// Packs `batch` into the open arena and `views`, validating UTF-8 once in L1 cache when enabled.
    #[inline(always)]
    pub fn push_packed_batch<const MIN_INLINE: usize, const N: usize>(
        &mut self,
        batch: &SliceBatch<'_, MIN_INLINE, N>,
        slabs: &mut SlabOps<'_>,
    ) -> Result<()> {
        const { assert!(MIN_INLINE == 12) };
        if batch.is_empty() {
            return Ok(());
        }
        if batch.long_bytes() > 0
            && self.built_len().saturating_add(batch.long_bytes()) > MAX_VIEW_OFFSET
        {
            return self.try_transaction(|sink| {
                for &s in batch.as_slice() {
                    sink.push_arena(ByteInput::Raw(s), None, Some(slabs), packed_overflow)?;
                }
                Ok(())
            });
        }
        self.push_packed_batch_fast(batch, slabs)
    }

    /// Packs a framed, UTF-8-witnessed [`PlainSliceRun`] into the open arena
    /// and `views`.
    ///
    /// Skips UTF-8 re-validation on the fast path; when appending the run would
    /// roll over the `i32::MAX` open-arena offset limit, falls back to
    /// transactional per-entry appends that validate UTF-8 when enabled.
    #[inline(always)]
    pub fn push_plain_run(
        &mut self,
        run: PlainSliceRun<'_, '_>,
        slabs: &mut SlabOps<'_>,
    ) -> Result<()> {
        assert!(
            !self.is_utf8() || run.is_utf8(),
            "unvalidated PlainSliceRun pushed into UTF-8 ViewSink"
        );
        let batch = run.batch();
        if batch.is_empty() {
            return Ok(());
        }
        if batch.long_bytes() > 0
            && self.built_len().saturating_add(batch.long_bytes()) > MAX_VIEW_OFFSET
        {
            return self.try_transaction(|sink| {
                for &s in batch.as_slice() {
                    sink.push_arena(ByteInput::Raw(s), None, Some(slabs), packed_overflow)?;
                }
                Ok(())
            });
        }
        self.push_plain_run_fast(run, slabs)
    }

    /// Appends a pre-validated `&str` into inline or open-arena storage.
    #[inline(always)]
    pub fn push_packed_str(&mut self, s: &str, slabs: &mut SlabOps<'_>) -> Result<()> {
        self.push_arena(ByteInput::Str(s), None, Some(slabs), packed_overflow)
            .map(|_| ())
    }

    /// Appends raw bytes into inline or open-arena storage (validating UTF-8 when enabled).
    #[inline(always)]
    pub fn push_packed_bytes(&mut self, bytes: &[u8], slabs: &mut SlabOps<'_>) -> Result<()> {
        self.push_arena(ByteInput::Raw(bytes), None, Some(slabs), packed_overflow)
            .map(|_| ())
    }

    /// Scatters `input` into pre-allocated target slots from `start_view`.
    #[inline(always)]
    pub fn scatter(
        &mut self,
        input: ByteInput<'_>,
        start_view: usize,
        targets: &[(u32, u32)],
        slabs: &mut SlabOps<'_>,
    ) -> Result<()> {
        self.push_arena(input, None, Some(slabs), packed_overflow)?;
        self.pop_scatter(start_view, targets);
        Ok(())
    }

    /// Scatters a pre-validated `&str` into pre-allocated target view slots from `start_view`.
    #[inline(always)]
    pub fn scatter_str(
        &mut self,
        s: &str,
        start_view: usize,
        targets: &[(u32, u32)],
        slabs: &mut SlabOps<'_>,
    ) -> Result<()> {
        self.scatter(ByteInput::Str(s), start_view, targets, slabs)
    }

    /// Scatters raw bytes into pre-allocated target view slots from `start_view`.
    #[inline(always)]
    pub fn scatter_bytes(
        &mut self,
        bytes: &[u8],
        start_view: usize,
        targets: &[(u32, u32)],
        slabs: &mut SlabOps<'_>,
    ) -> Result<()> {
        self.scatter(ByteInput::Raw(bytes), start_view, targets, slabs)
    }

    /// Appends a pre-validated `&str` into inline or unpooled arena storage capped at `limit`.
    #[inline(always)]
    pub fn push_built_str(
        &mut self,
        s: &str,
        limit: usize,
        on_err: fn(usize) -> ParquetError,
    ) -> Result<bool> {
        self.push_arena(ByteInput::Str(s), Some(limit), None, on_err)
    }

    /// Emits a zero-copy view for a pre-validated `&str` aliasing `loc`.
    #[inline(always)]
    pub fn push_slice_str(
        &mut self,
        loc: SliceRef<'_>,
        s: &str,
        make_buf: impl FnOnce() -> IrBuf<u8>,
        on_err: impl FnOnce(usize) -> ParquetError,
    ) -> Result<Option<u32>> {
        self.push_slice(loc, ByteInput::Str(s), make_buf, on_err)
    }

    /// Emits a zero-copy view for raw bytes aliasing `loc`.
    #[inline(always)]
    pub fn push_slice_bytes(
        &mut self,
        loc: SliceRef<'_>,
        bytes: &[u8],
        make_buf: impl FnOnce() -> IrBuf<u8>,
        on_err: impl FnOnce(usize) -> ParquetError,
    ) -> Result<Option<u32>> {
        self.push_slice(loc, ByteInput::Raw(bytes), make_buf, on_err)
    }

    /// Consumes `self` into a validated [`ViewDictionary`] without re-validating.
    pub fn into_dictionary(mut self) -> Result<ViewDictionary> {
        ViewDictionary::from_leaf(self.finish(false)?)
    }
}

impl DictViewSink<'_> {
    /// Appends `n` null/empty views (`0`).
    #[inline(always)]
    pub fn push_nulls(&mut self, n: usize) -> Result<()> {
        self.reserve(n)?;
        for _ in 0..n {
            self.push_null_reserved();
        }
        Ok(())
    }
}

impl<'a> ViewBatch<'a> {
    /// Current byte cursor inside [`Self::section`].
    #[inline(always)]
    pub fn pos(&self) -> usize {
        self.state().pos()
    }

    /// Bound section slice (empty when unbound).
    #[inline(always)]
    pub fn section(&self) -> &'a [u8] {
        self.state().section()
    }

    /// Whether strict UTF-8 validation is active for this batch.
    #[inline(always)]
    pub fn is_utf8(&self) -> bool {
        self.state().is_utf8()
    }

    /// Flushes contiguous section UTF-8 once at least `threshold` unvalidated
    /// bytes have been scanned since the previous flush.
    #[inline(always)]
    pub fn maybe_flush_section_utf8(&mut self, threshold: usize) -> Result<()> {
        if self.is_utf8() && self.pos() - self.state().run_pos() >= threshold {
            self.flush_section_utf8()?;
        }
        Ok(())
    }

    /// Appends one null/empty view (`0`).
    #[inline(always)]
    pub fn push_null(&mut self) -> Result<()> {
        self.push_nulls(1)
    }

    /// Appends `slice` into inline or open-arena storage.
    ///
    /// When UTF-8 validation is active and a long value ends with a non-ASCII
    /// byte (`>= 0x80`), appends a `0x00` separator byte after it in the arena
    /// so deferred bulk UTF-8 validation cannot combine an incomplete trailing
    /// sequence with leading continuation bytes of the next value.
    #[inline(always)]
    pub fn push_arena(
        &mut self,
        slice: &[u8],
        limit: Option<usize>,
        slabs: Option<&mut SlabOps<'_>>,
    ) -> Result<bool> {
        assert!(
            !self.state().is_bound(),
            "push_arena cannot be mixed with bound ViewBatch"
        );
        if slice.len() <= 12 {
            self.push_inline(slice, slice.len())?;
            return Ok(true);
        }
        if self.try_push_arena_fast(slice, limit)? {
            return Ok(true);
        }
        self.push_arena_slow(slice, limit, slabs)
    }

    #[cold]
    #[inline(never)]
    fn push_arena_slow(
        &mut self,
        slice: &[u8],
        limit: Option<usize>,
        slabs: Option<&mut SlabOps<'_>>,
    ) -> Result<bool> {
        if limit.is_some_and(|lim| !self.has_built_room(slice.len(), lim)) {
            return Ok(false);
        }
        let utf8 = self.is_utf8();
        let on_err = if limit.is_some() {
            built_view_overflow
        } else {
            packed_overflow
        };
        self.with_flushed_sink(|sink| {
            let input = if utf8 {
                ByteInput::Str(std::str::from_utf8(slice).map_err(|_| invalid_utf8())?)
            } else {
                ByteInput::Raw(slice)
            };
            sink.push_arena(input, limit, slabs, on_err)
        })
    }

    /// Appends `slice` into open-arena storage backed by `slabs`.
    #[inline(always)]
    pub fn push_packed(&mut self, slice: &[u8], slabs: &mut SlabOps<'_>) -> Result<()> {
        self.push_arena(slice, None, Some(slabs)).map(|_| ())
    }

    /// Appends `slice` into unpooled open-arena storage capped at `limit`.
    #[inline(always)]
    pub fn push_built(&mut self, slice: &[u8], limit: usize) -> Result<bool> {
        self.push_arena(slice, Some(limit), None)
    }

    /// Whether a long built value of `len` bytes will be accepted under `max_built`
    /// without rolling back (returns `true` on empty sink so overflow triggers error precedence).
    #[inline(always)]
    pub(crate) fn has_built_room(&self, len: usize, max_built: usize) -> bool {
        built_room_fits(
            self.sink().built_len(),
            self.sink().is_empty(),
            len,
            max_built,
        )
    }
}

/// Compacts `sink`'s sealed slots according to `actions`, returning
/// `sources[new_idx] = Some(old_idx)` for kept/spanned slots and `None` for
/// newly packed slots.
pub fn compact_views<P: ArenaPool>(
    sink: &mut ViewSink,
    actions: &[CompactAction],
    mut pack_need: usize,
    pool: &P,
    mut alloc_span: impl FnMut(usize, usize) -> Result<Vec<u8>>,
    mut alloc_pack: impl FnMut(usize) -> Result<Vec<u8>>,
) -> Result<Vec<Option<usize>>> {
    let mut sources: Vec<Option<usize>> = actions
        .iter()
        .enumerate()
        .filter_map(|(i, a)| {
            matches!(a, CompactAction::Keep | CompactAction::Span { .. }).then_some(Some(i))
        })
        .collect();
    let mut alloc = |need: usize| {
        let cap = pack_need.max(need).min(i32::MAX as usize);
        pack_need = pack_need.saturating_sub(cap);
        alloc_pack(cap)
    };
    let mut seal = |len: usize, cap: usize| (None, pool_drop_hook(pool, len, cap));
    let mut release = |vec: Vec<u8>| pool.release_unused(vec);
    let mut ops = SlabOps::new(&mut alloc, &mut seal, &mut release);
    let mut span_fn = |span_len: usize, idx: usize| {
        let dst = alloc_span(span_len, idx)?;
        let hook = pool_drop_hook(pool, span_len, dst.capacity().max(span_len));
        Ok((dst, hook))
    };
    let packed_slots = sink.compact_slots(actions, &mut ops, &mut span_fn)?;
    sources.resize(sources.len() + packed_slots, None);
    Ok(sources)
}

/// Builds a [`SlabDrop`] hook from `pool` when [`ArenaPool::release_hook`] requests one.
#[inline]
fn pool_drop_hook<P: ArenaPool>(pool: &P, len: usize, cap: usize) -> Option<SlabDrop> {
    pool.release_hook(len, cap)
        .map(|rel| -> SlabDrop { Box::new(move |vec| rel.release(vec)) })
}

/// Runs `f` with [`SlabOps`] backed by `pool` and estimated slab size `est`.
#[inline(always)]
pub fn with_pool_slabs<P: ArenaPool, R>(
    pool: &P,
    est: usize,
    f: impl FnOnce(&mut SlabOps<'_>) -> R,
) -> R {
    let mut alloc = |need: usize| pool.acquire(need, est);
    let mut seal = |len: usize, cap: usize| {
        let trim = pool.acquire_trimmed(len, cap);
        let final_cap = trim.as_ref().map_or(cap, Vec::capacity);
        (trim, pool_drop_hook(pool, len, final_cap))
    };
    let mut release = |vec: Vec<u8>| pool.release_unused(vec);
    let mut ops = SlabOps::new(&mut alloc, &mut seal, &mut release);
    f(&mut ops)
}

/// Seals `sink`'s active arena through `pool`, trimming excess capacity
/// and attaching any pool release hook.
#[inline]
pub fn seal_packed_with_pool<P: ArenaPool>(sink: &mut ViewSink, pool: &P) -> Option<u32> {
    sink.packed_slot()?;
    let (len, cap) = sink.packed_len_cap();
    let trim = pool.acquire_trimmed(len, cap);
    let final_cap = trim.as_ref().map_or(cap, Vec::capacity);
    let hook = pool_drop_hook(pool, len, final_cap);
    let (idx, replaced) = sink.seal_arena(trim, hook)?;
    if let Some(old) = replaced {
        pool.release_unused(old);
    }
    Some(idx)
}
