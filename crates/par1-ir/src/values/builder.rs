//! Invariant-preserving builders for [`ByteValues`] and [`ByteViews`]
//! transforms.
//!
//! Every builder here constructs outputs strictly from empty slots and
//! validated entries borrowed or moved from leaves with the same [`ByteMode`]
//! `M`, confining `new_unchecked` commits to this module and keeping caller
//! loops in [`super::ops`] focused on traversal logic.

use std::marker::PhantomData;
use std::ops::Range;

use crate::bit::BitChunks;
use crate::buffer::{IrBuf, RawBuf, compact_bytes_in_place, extend_compacted, with_spare};
use crate::error::{IrError, Result};
use crate::mask::BitSlice;
use crate::offset::{Offset, Offsets};
use crate::scalar::{Pod, Scalar};

use super::mode::ByteMode;
use super::raw::{ByteValues, ByteViews};
use super::validate::{
    MAX_VIEW_OFFSET, UNMAPPED_BUF, checked_add_offset, checked_view_buf_index, checked_view_offset,
    map_source_buf_inner, push_buf, try_reserve, try_reserve_exact, with_buf_idx,
};

/// Accumulator constructing a [`ByteValues<O, M>`] strictly from empty entries
/// and contiguous slices of validated [`ByteValues<O, M>`] leaves.
pub(super) struct ValuesBuilder<'a, O: Offset + Scalar, M: ByteMode> {
    offsets: Vec<O>,
    slices: Vec<&'a [u8]>,
    total_bytes: usize,
    _mode: PhantomData<M>,
}

impl<'a, O: Offset + Scalar, M: ByteMode> ValuesBuilder<'a, O, M> {
    #[inline]
    pub(super) fn try_new(row_cap: usize, slice_cap: usize) -> Result<Self> {
        let offsets_cap = row_cap
            .checked_add(1)
            .ok_or_else(|| IrError::count("byte values gather offsets", usize::MAX, usize::MAX))?;
        let mut offsets = Vec::new();
        try_reserve_exact(&mut offsets, offsets_cap)?;
        offsets.push(O::ZERO);
        let mut slices = Vec::new();
        try_reserve_exact(&mut slices, slice_cap)?;
        Ok(Self {
            offsets,
            slices,
            total_bytes: 0,
            _mode: PhantomData,
        })
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        self.offsets.len() - 1
    }

    #[inline]
    pub(super) fn push_empty(&mut self, count: usize, max_rows: usize) -> Result<()> {
        let cur = self.len();
        let next_rows = cur
            .checked_add(count)
            .filter(|&n| n <= max_rows)
            .ok_or_else(|| {
                IrError::length_mismatch(
                    "byte values gather spans",
                    max_rows,
                    cur.saturating_add(count),
                )
            })?;
        self.offsets.resize(
            next_rows + 1,
            *self.offsets.last().expect("seeded with zero"),
        );
        Ok(())
    }

    #[inline]
    pub(super) fn push_range(
        &mut self,
        leaf: &'a ByteValues<O, M>,
        start: usize,
        len: usize,
        what: &'static str,
    ) -> Result<()> {
        let end = start
            .checked_add(len)
            .filter(|&e| e <= leaf.len())
            .ok_or_else(|| IrError::row_range(what, start, len, leaf.len()))?;
        if len == 0 {
            return Ok(());
        }
        let window = &leaf.offsets().as_slice()[start..=end];
        let (first, last) = (window[0].as_usize(), window[len].as_usize());
        let delta = last - first;
        let base = *self.offsets.last().expect("seeded with zero");
        let _ = checked_add_offset(base, delta)?;
        let next_total = self
            .total_bytes
            .checked_add(delta)
            .ok_or_else(|| IrError::offset_overflow(usize::MAX, 8 * O::BYTES as u32))?;
        try_reserve(&mut self.offsets, len)?;
        if delta != 0 {
            try_reserve(&mut self.slices, 1)?;
        }
        for &raw in &window[1..] {
            self.offsets
                .push(checked_add_offset(base, raw.as_usize() - first)?);
        }
        if delta != 0 {
            self.slices.push(&leaf.values().as_bytes()[first..last]);
            self.total_bytes = next_total;
        }
        Ok(())
    }

    #[inline]
    pub(super) fn finish(self) -> Result<ByteValues<O, M>> {
        let out_len = self.len();
        let mut values = Vec::<u8>::new();
        try_reserve_exact(&mut values, self.total_bytes)?;
        for slice in self.slices {
            values.extend_from_slice(slice);
        }
        let offsets = Offsets::try_new(IrBuf::from_vec(self.offsets), 0, out_len)?;
        assert_eq!(offsets.last_usize(), values.len());
        // SAFETY: [invariant] every slice and relative offset came verbatim
        // from validated `ByteValues<O, M>` leaves of mode `M` (with empty
        // entries repeating the prior offset), so offsets are monotonic, end
        // at `values.len()`, and lie on UTF-8 character boundaries when `M` is
        // `Utf8`.
        #[expect(
            unsafe_code,
            reason = "commits ByteValues assembled strictly from validated same-mode spans"
        )]
        Ok(unsafe { ByteValues::new_unchecked(offsets, RawBuf::from_vec(values)) })
    }
}

/// Out-of-place accumulator copying verbatim descriptors from one validated
/// [`ByteViews<M>`] (plus optional empty `0` slots) while retaining its backing
/// buffer table intact.
pub(super) struct ViewSliceBuilder<'a, M: ByteMode> {
    src: &'a [u128],
    buffers: &'a [RawBuf],
    out: Vec<u128>,
    _mode: PhantomData<M>,
}

impl<'a, M: ByteMode> ViewSliceBuilder<'a, M> {
    #[inline]
    pub(super) fn try_new(leaf: &'a ByteViews<M>, capacity: usize) -> Result<Self> {
        let mut out = Vec::new();
        try_reserve_exact(&mut out, capacity)?;
        Ok(Self {
            src: leaf.as_slice(),
            buffers: leaf.buffers(),
            out,
            _mode: PhantomData,
        })
    }

    #[inline(always)]
    pub(super) fn len(&self) -> usize {
        self.out.len()
    }

    #[inline(always)]
    pub(super) fn push_zeros(&mut self, count: usize) {
        self.out.resize(self.out.len() + count, 0);
    }

    #[inline(always)]
    pub(super) fn push_index(&mut self, pos: usize) -> Result<()> {
        let &word = self
            .src
            .get(pos)
            .ok_or_else(|| IrError::row_range("byte views take", pos, 1, self.src.len()))?;
        self.out.push(word);
        Ok(())
    }

    #[inline(always)]
    pub(super) fn push_range(&mut self, range: Range<usize>) {
        self.out.extend_from_slice(&self.src[range]);
    }

    #[inline(always)]
    pub(super) fn push_mask(&mut self, chunks: &BitChunks<'_>) -> usize {
        extend_compacted(self.src, chunks, &mut self.out)
    }

    #[inline]
    pub(super) fn finish(self) -> ByteViews<M> {
        let len = self.out.len();
        let buffers = self.buffers.to_vec().into_boxed_slice();
        // SAFETY: [invariant] every entry in `self.out` is either `0` or a
        // verbatim copy from `self.src`, retaining `self.buffers` unchanged.
        #[expect(
            unsafe_code,
            reason = "commits ByteViews copied verbatim from a single validated leaf"
        )]
        unsafe {
            ByteViews::new_unchecked(IrBuf::from_vec(self.out), buffers, 0, len)
        }
    }
}

/// Monotonic in-place compactor over a uniquely-owned [`ByteViews<M>`] buffer.
///
/// Maintains `written <= cursor <= len` so every compacted descriptor written
/// into `0..written` copies verbatim from untouched entries in
/// `offset + cursor..offset + len`.
pub(super) struct ViewCompactor<M: ByteMode> {
    vec: Vec<u128>,
    buffers: Box<[RawBuf]>,
    offset: usize,
    len: usize,
    written: usize,
    cursor: usize,
    _mode: PhantomData<M>,
}

impl<M: ByteMode> ViewCompactor<M> {
    #[inline]
    pub(super) fn try_from_leaf(
        leaf: ByteViews<M>,
        out_len: usize,
        inplace_shrink_bytes: usize,
    ) -> std::result::Result<Self, ByteViews<M>> {
        if leaf.views_buffer().allocation_size() > inplace_shrink_bytes
            && out_len.saturating_mul(4) < leaf.len()
        {
            return Err(leaf);
        }
        let (views, buffers, offset, len) = leaf.into_parts();
        match views.into_raw().try_into_vec::<u128>() {
            Ok(vec) => {
                assert!(offset + len <= vec.len());
                Ok(Self {
                    vec,
                    buffers,
                    offset,
                    len,
                    written: 0,
                    cursor: 0,
                    _mode: PhantomData,
                })
            }
            Err(raw) => {
                let views = raw
                    .try_into_typed::<u128>()
                    .expect("views buffer has u128 layout");
                // SAFETY: [invariant] lossless reconstruction of the input
                // `ByteViews<M>` whose parts were just unpacked unchanged.
                #[expect(
                    unsafe_code,
                    reason = "restores original ByteViews when in-place reuse is declined"
                )]
                Err(unsafe { ByteViews::new_unchecked(views, buffers, offset, len) })
            }
        }
    }

    #[inline(always)]
    pub(super) fn written(&self) -> usize {
        self.written
    }

    #[inline(always)]
    pub(super) fn copy_run(&mut self, start: usize, end: usize) {
        assert!(start >= self.cursor && start <= end && end <= self.len);
        let count = end - start;
        if count != 0 {
            let src = self.offset + start;
            let dst = self.written;
            if dst != src {
                let slice = &mut self.vec[..self.offset + self.len];
                slice.copy_within(src..self.offset + end, dst);
            }
            self.written = dst + count;
            self.cursor = end;
        }
    }

    #[inline]
    pub(super) fn compact_mask(&mut self, chunks: &BitChunks<'_>) -> usize {
        assert!(
            self.cursor == 0 && self.written == 0,
            "compact_mask requires an untouched ViewCompactor"
        );
        let end = self.offset + self.len;
        let written = compact_bytes_in_place(
            u128::as_pod_bytes_mut(&mut self.vec[..end]),
            size_of::<u128>(),
            self.offset,
            chunks,
        );
        self.written = written;
        self.cursor = self.len;
        written
    }

    #[inline]
    pub(super) fn finish(mut self) -> ByteViews<M> {
        self.vec.truncate(self.written);
        // SAFETY: [invariant] every active descriptor in `0..self.written` was
        // copied verbatim in monotonic order from untouched entries of the
        // original `ByteViews<M>`, retaining `self.buffers` intact.
        #[expect(
            unsafe_code,
            reason = "commits ByteViews after verified monotonic in-place compaction"
        )]
        unsafe {
            ByteViews::new_unchecked(IrBuf::from_vec(self.vec), self.buffers, 0, self.written)
        }
    }
}

/// Multi-source and buffer-repacking accumulator constructing a [`ByteViews<M>`]
/// strictly from empty slots, views remapped against internally tracked source
/// leaves, and out-of-line payloads copied verbatim from validated leaves.
pub(super) struct ViewAssembler<'a, M: ByteMode> {
    views: Vec<u128>,
    buffers: Vec<RawBuf>,
    packed: Vec<u8>,
    packed_idx: Option<u32>,
    sources: Vec<(&'a ByteViews<M>, Vec<u32>)>,
    _mode: PhantomData<M>,
}

impl<'a, M: ByteMode> ViewAssembler<'a, M> {
    #[inline]
    pub(super) fn try_new(view_cap: usize) -> Result<Self> {
        let mut views = Vec::new();
        try_reserve_exact(&mut views, view_cap)?;
        Ok(Self {
            views,
            buffers: Vec::new(),
            packed: Vec::new(),
            packed_idx: None,
            sources: Vec::new(),
            _mode: PhantomData,
        })
    }

    #[inline]
    pub(super) fn register_source(&mut self, leaf: &'a ByteViews<M>) -> Result<usize> {
        let leaf_ptr = std::ptr::from_ref(leaf);
        if self
            .sources
            .last()
            .is_some_and(|(s, _)| std::ptr::eq(*s, leaf_ptr))
        {
            return Ok(self.sources.len() - 1);
        }
        if let Some(idx) = self
            .sources
            .iter()
            .position(|(s, _)| std::ptr::eq(*s, leaf_ptr))
        {
            return Ok(idx);
        }
        let count = leaf.buffers().len();
        let mut remap = Vec::new();
        try_reserve_exact(&mut remap, count)?;
        remap.resize(count, UNMAPPED_BUF);
        self.sources.push((leaf, remap));
        Ok(self.sources.len() - 1)
    }

    #[inline]
    fn seal_packed(&mut self) {
        if self.packed_idx.take().is_some() {
            self.buffers
                .push(RawBuf::from_vec(std::mem::take(&mut self.packed)));
        }
    }

    #[inline]
    pub(super) fn reserve_packed(&mut self, bytes: usize) -> Result<()> {
        if self.packed.capacity() == 0 && bytes > 0 {
            try_reserve_exact(&mut self.packed, bytes.min(MAX_VIEW_OFFSET))?;
        }
        Ok(())
    }

    #[inline]
    pub(super) fn keep_buf(&mut self, src: usize, old_idx: usize) -> Result<u32> {
        self.seal_packed();
        let (leaf, remap) = &mut self.sources[src];
        let idx = push_buf(&mut self.buffers, &leaf.buffers()[old_idx])?;
        remap[old_idx] = idx;
        Ok(idx)
    }

    #[inline(always)]
    pub(super) fn push_zeros(&mut self, count: usize) {
        self.views.resize(self.views.len() + count, 0);
    }

    #[inline]
    pub(super) fn push_mapped_span(
        &mut self,
        leaf: &'a ByteViews<M>,
        valid: Option<BitSlice<'_>>,
        range: Range<usize>,
    ) -> Result<()> {
        if leaf.buffers().is_empty() {
            self.views.extend_from_slice(&leaf.as_slice()[range]);
            return Ok(());
        }
        let src = self.register_source(leaf)?;
        let (start, end) = (range.start, range.end);
        let slice = &leaf.as_slice()[range];
        if self.views.capacity() - self.views.len() < slice.len() {
            try_reserve_exact(&mut self.views, slice.len())?;
        }
        let Self {
            views,
            buffers: dst_buffers,
            packed,
            packed_idx,
            sources,
            ..
        } = self;
        let (leaf, remap) = &mut sources[src];
        let buffers = leaf.buffers();
        let mut remap_word = |word: u128| -> Result<u128> {
            if word as u32 <= 12 {
                return Ok(word);
            }
            let old_idx = (word >> 64) as u32 as usize;
            let mapped = remap[old_idx];
            let new_idx = if mapped != UNMAPPED_BUF {
                mapped
            } else {
                map_source_buf_inner(dst_buffers, packed, packed_idx, buffers, remap, old_idx)?
            };
            Ok(with_buf_idx(word, new_idx))
        };
        if let Some(mask) = valid {
            assert!(end <= mask.len(), "mapped view validity mask out of bounds");
            let mut idx = start;
            with_spare(views, slice.len(), |out| {
                out.try_write_mapped(slice, |&word| {
                    let row = idx;
                    idx += 1;
                    if mask.is_valid(row) {
                        remap_word(word)
                    } else {
                        Ok(0)
                    }
                })
            })?;
        } else {
            with_spare(views, slice.len(), |out| {
                out.try_write_mapped(slice, |&word| remap_word(word))
            })?;
        }
        Ok(())
    }

    #[inline(always)]
    pub(super) fn push_mapped(&mut self, src: usize, idx: usize) {
        let (leaf, remap) = &self.sources[src];
        let word = leaf.as_slice()[idx];
        if word as u32 <= 12 {
            self.views.push(word);
            return;
        }
        let dst_idx = remap[(word >> 64) as u32 as usize];
        assert!(
            dst_idx != UNMAPPED_BUF,
            "out-of-line view references unmapped source buffer"
        );
        self.views.push(with_buf_idx(word, dst_idx));
    }

    #[inline]
    pub(super) fn push_packed(&mut self, leaf: &ByteViews<M>, idx: usize) -> Result<()> {
        let word = leaf.as_slice()[idx];
        let v_len = word as u32 as usize;
        if v_len <= 12 {
            self.views.push(word);
            return Ok(());
        }
        let old_idx = (word >> 64) as u32 as usize;
        let old_off = (word >> 96) as u32 as usize;
        let slice = &leaf.buffers()[old_idx].as_bytes()[old_off..old_off + v_len];
        if self.packed_idx.is_some() && self.packed.len().saturating_add(v_len) > MAX_VIEW_OFFSET {
            self.seal_packed();
        }
        let buf_idx = match self.packed_idx {
            Some(idx) => idx,
            None => checked_view_buf_index(self.buffers.len())
                .ok_or_else(|| IrError::invalid("byte-view buffer count exceeds i32::MAX"))?,
        };
        let new_off = checked_view_offset(self.packed.len(), v_len)
            .ok_or_else(|| IrError::invalid("byte-view offset exceeds i32::MAX"))?;
        self.packed_idx = Some(buf_idx);
        self.packed.extend_from_slice(slice);
        self.views.push(
            u128::from(word as u64) | (u128::from(buf_idx) << 64) | (u128::from(new_off) << 96),
        );
        Ok(())
    }

    #[inline]
    pub(super) fn finish(mut self) -> ByteViews<M> {
        self.seal_packed();
        let len = self.views.len();
        // SAFETY: [invariant] every descriptor is `0`, an inline view copied
        // from a validated `ByteViews<M>`, a long view rebased to a verified
        // identical backing buffer, or a long view repacked verbatim into a
        // bounds-checked packed buffer with matching prefix and mode `M`.
        #[expect(
            unsafe_code,
            reason = "commits ByteViews assembled strictly from validated same-mode views"
        )]
        unsafe {
            ByteViews::new_unchecked(
                IrBuf::from_vec(self.views),
                self.buffers.into_boxed_slice(),
                0,
                len,
            )
        }
    }
}

/// Drops all backing buffers from `leaf` in O(N) when every active descriptor
/// is inline (`<= 12` bytes), returning `Err(leaf)` unchanged otherwise.
#[inline]
pub(super) fn try_drop_buffers_if_inline<M: ByteMode>(
    leaf: ByteViews<M>,
) -> std::result::Result<ByteViews<M>, ByteViews<M>> {
    if leaf.as_slice().iter().any(|&v| (v as u32) > 12) {
        return Err(leaf);
    }
    let (views, _, offset, len) = leaf.into_parts();
    // SAFETY: [invariant] scan above confirmed no active descriptor exceeds
    // 12 inline bytes, so no backing buffers are referenced.
    #[expect(
        unsafe_code,
        reason = "drops unused backing slabs after verifying all active views are inline"
    )]
    Ok(unsafe { ByteViews::new_unchecked(views, Box::new([]), offset, len) })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::values::{Utf8, Utf8Values, Utf8Views};

    fn inline_view(s: &str) -> u128 {
        assert!(s.len() <= 12);
        let mut raw = [0u8; 16];
        raw[..4].copy_from_slice(&(s.len() as u32).to_le_bytes());
        raw[4..4 + s.len()].copy_from_slice(s.as_bytes());
        u128::from_le_bytes(raw)
    }

    fn outline_view(buf_idx: u32, off: u32, s: &str) -> u128 {
        assert!(s.len() > 12);
        let mut raw = [0u8; 16];
        raw[..4].copy_from_slice(&(s.len() as u32).to_le_bytes());
        raw[4..8].copy_from_slice(&s.as_bytes()[..4]);
        raw[8..12].copy_from_slice(&buf_idx.to_le_bytes());
        raw[12..16].copy_from_slice(&off.to_le_bytes());
        u128::from_le_bytes(raw)
    }

    #[test]
    fn view_compactor_enforces_monotonic_bounds_before_mutating() {
        let leaf = Utf8Views::try_new(
            IrBuf::from_vec(vec![inline_view("a"), inline_view("b"), inline_view("c")]),
            Box::new([]),
            0,
            3,
        )
        .unwrap();
        let mut compactor =
            ViewCompactor::try_from_leaf(leaf, 2, 1024).unwrap_or_else(|_| panic!());
        compactor.copy_run(1, 2);
        let non_mono = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            compactor.copy_run(0, 1);
        }));
        assert!(non_mono.is_err());
        let touched = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let chunks = BitChunks::new(&[0b101u8], 0, 3);
            compactor.compact_mask(&chunks);
        }));
        assert!(touched.is_err());
        let out = compactor.finish();
        assert_eq!(out.len(), 1);
        assert_eq!(out.value(0), "b");

        // Adversarial OOB mask check on a sliced `ByteViews` (`offset = 1`):
        // passing a mask wider than `len` must panic before mutating.
        let mut raw_views = vec![u128::MAX]; // invalid pre-window sentinel at index 0
        raw_views.extend((0..10).map(|i| inline_view(&format!("v{i}"))));
        let sliced = Utf8Views::try_new(IrBuf::from_vec(raw_views), Box::new([]), 1, 10).unwrap();
        let mut sliced_compactor =
            ViewCompactor::try_from_leaf(sliced, 4, 4096).unwrap_or_else(|_| panic!());
        let wide_mask = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let chunks = BitChunks::new(&[0xFFu8; 2], 0, 11);
            sliced_compactor.compact_mask(&chunks);
        }));
        assert!(wide_mask.is_err());
        let empty_out = sliced_compactor.finish();
        assert!(empty_out.is_empty());
    }

    #[test]
    fn view_assembler_verifies_buffer_identity_and_seals_packed_before_register() {
        let long_a = "long-utf8-payload-alpha-01234";
        let long_b = "long-utf8-payload-beta-56789!";
        let buf_a = RawBuf::from_vec(long_a.as_bytes().to_vec());
        let buf_b = RawBuf::from_vec(long_b.as_bytes().to_vec());
        let va = Utf8Views::try_new(
            IrBuf::from_vec(vec![outline_view(0, 0, long_a)]),
            Box::new([buf_a]),
            0,
            1,
        )
        .unwrap();
        let vb = Utf8Views::try_new(
            IrBuf::from_vec(vec![outline_view(0, 0, long_b)]),
            Box::new([buf_b.clone()]),
            0,
            1,
        )
        .unwrap();

        // Interleaving `push_packed` and `keep_buf` must seal the open packed
        // buffer so indices never collide.
        let mut asm = ViewAssembler::<Utf8>::try_new(2).unwrap();
        let src_b = asm.register_source(&vb).unwrap();
        asm.push_packed(&va, 0).unwrap();
        let kept_b = asm.keep_buf(src_b, 0).unwrap();
        assert_eq!(kept_b, 1);
        asm.push_mapped(src_b, 0);
        let built = asm.finish();
        assert_eq!(built.len(), 2);
        assert_eq!(built.value(0), long_a);
        assert_eq!(built.value(1), long_b);

        // Referencing an unmapped buffer slot must panic.
        let mut first = ViewAssembler::<Utf8>::try_new(1).unwrap();
        let src_a = first.register_source(&va).unwrap();
        let unmapped = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            first.push_mapped(src_a, 0);
        }));
        assert!(unmapped.is_err());

        // `ValuesBuilder` rejects OOB range without corrupting accumulated rows.
        let offsets = Offsets::try_new(IrBuf::from_vec(vec![0i32, 2]), 0, 1).unwrap();
        let vals = Utf8Values::try_new(offsets, RawBuf::from_vec(b"ok".to_vec())).unwrap();
        let mut vb_acc = ValuesBuilder::<i32, Utf8>::try_new(2, 2).unwrap();
        vb_acc.push_range(&vals, 0, 1, "test").unwrap();
        assert!(vb_acc.push_range(&vals, 1, 1, "test").is_err());
        let done = vb_acc.finish().unwrap();
        assert_eq!(done.len(), 1);
        assert_eq!(done.value(0), "ok");
    }
}
