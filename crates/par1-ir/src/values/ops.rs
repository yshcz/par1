//! Invariant-preserving transforms over validated [`ByteValues`] and
//! [`ByteViews`] leaves, plus [`ByteSpan`] and [`ViewSpan`] descriptors.
//!
//! Loops, mask scans, and compaction policies live here and construct output
//! leaves through [`super::builder`].

use std::cmp::Ordering;
use std::ops::Range;

use crate::bit::BitChunks;
use crate::error::{IrError, Result};
use crate::mask::BitSlice;
use crate::offset::Offset;
use crate::scalar::Scalar;

use super::builder::{
    ValuesBuilder, ViewAssembler, ViewCompactor, ViewSliceBuilder, try_drop_buffers_if_inline,
};
use super::mode::ByteMode;
use super::raw::{ByteValues, ByteViews};

/// A contiguous row span within a validated [`ByteValues`] leaf, or `None` to
/// insert `len` empty entries.
#[derive(Debug, Clone, Copy)]
pub struct ByteSpan<'a, O: Offset + Scalar, M: ByteMode> {
    /// Borrowed source leaf and starting row index, or `None` for empty padding.
    pub source: Option<(&'a ByteValues<O, M>, usize)>,
    /// Number of rows contributed by this span.
    pub len: usize,
}

/// A contiguous row span within a validated [`ByteViews`] leaf and its optional
/// validity mask, or `None` to insert `len` empty inline views.
#[derive(Debug, Clone, Copy)]
pub struct ViewSpan<'a, M: ByteMode> {
    /// Borrowed source leaf, optional row validity mask matching the source
    /// leaf's active window, and starting row index; or `None` for empty
    /// padding.
    pub source: Option<(&'a ByteViews<M>, Option<BitSlice<'a>>, usize)>,
    /// Number of rows contributed by this span.
    pub len: usize,
}

#[inline]
fn check_run(r: &Range<usize>, len: usize, what: &'static str) -> Result<()> {
    if r.start > r.end || r.end > len {
        return Err(IrError::row_range(
            what,
            r.start,
            r.end.saturating_sub(r.start),
            len,
        ));
    }
    Ok(())
}

#[cold]
#[inline(never)]
fn mask_len_err(expected: usize, actual: usize) -> IrError {
    IrError::length_mismatch("byte views mask selection", expected, actual)
}

#[inline]
fn check_mask_args(chunks: &BitChunks<'_>, selected: usize, len: usize) -> Result<usize> {
    let mask_len = chunks
        .chunk_len()
        .checked_mul(64)
        .and_then(|n| n.checked_add(chunks.remainder_len()))
        .ok_or_else(|| IrError::count("byte views mask length", usize::MAX, len))?;
    if mask_len > len {
        return Err(IrError::row_range("byte views mask", 0, mask_len, len));
    }
    if selected > mask_len {
        return Err(mask_len_err(mask_len, selected));
    }
    Ok(mask_len)
}

struct BitChunkRuns<'a> {
    chunks: BitChunks<'a>,
    n_chunks: usize,
    rem: u64,
    wi: usize,
    bits: u64,
}

impl<'a> BitChunkRuns<'a> {
    #[inline(always)]
    fn new(chunks: BitChunks<'a>) -> Self {
        let n_chunks = chunks.chunk_len();
        let rem = chunks.remainder_bits();
        let bits = if n_chunks > 0 { chunks.chunk(0) } else { rem };
        Self {
            chunks,
            n_chunks,
            rem,
            wi: 0,
            bits,
        }
    }
}

impl Iterator for BitChunkRuns<'_> {
    type Item = Range<usize>;

    #[inline(always)]
    fn next(&mut self) -> Option<Range<usize>> {
        while self.bits == 0 {
            self.wi += 1;
            match self.wi.cmp(&self.n_chunks) {
                Ordering::Less => self.bits = self.chunks.chunk(self.wi),
                Ordering::Equal => {
                    self.bits = self.rem;
                    if self.bits == 0 {
                        return None;
                    }
                }
                Ordering::Greater => return None,
            }
        }
        let tz = self.bits.trailing_zeros() as usize;
        let start = self.wi * 64 + tz;
        let ones = (self.bits >> tz).trailing_ones() as usize;
        let end_in_word = tz + ones;
        if end_in_word < 64 {
            self.bits &= u64::MAX << end_in_word;
            return Some(start..self.wi * 64 + end_in_word);
        }
        loop {
            self.wi += 1;
            match self.wi.cmp(&self.n_chunks) {
                Ordering::Less => {
                    let w = self.chunks.chunk(self.wi);
                    if w == u64::MAX {
                        continue;
                    }
                    let lead = w.trailing_ones() as usize;
                    self.bits = w & (u64::MAX << lead);
                    return Some(start..self.wi * 64 + lead);
                }
                Ordering::Equal => {
                    let w = self.rem;
                    let lead = w.trailing_ones() as usize;
                    self.bits = w & (u64::MAX << lead);
                    return Some(start..self.wi * 64 + lead);
                }
                Ordering::Greater => {
                    self.bits = 0;
                    return Some(start..self.n_chunks * 64);
                }
            }
        }
    }
}

#[inline(never)]
fn compact_views_by_mask_runs_inplace<M: ByteMode>(
    mut compactor: ViewCompactor<M>,
    chunks: &BitChunks<'_>,
    selected: usize,
) -> Result<ByteViews<M>> {
    for run in BitChunkRuns::new(*chunks) {
        let count = run.end - run.start;
        let next_out = compactor.written() + count;
        if next_out > selected {
            return Err(mask_len_err(selected, next_out));
        }
        compactor.copy_run(run.start, run.end);
    }
    if compactor.written() != selected {
        return Err(mask_len_err(selected, compactor.written()));
    }
    Ok(compactor.finish())
}

#[inline(never)]
fn compact_views_by_mask_runs_copy<M: ByteMode>(
    leaf: &ByteViews<M>,
    chunks: &BitChunks<'_>,
    selected: usize,
) -> Result<ByteViews<M>> {
    let mut out = ViewSliceBuilder::try_new(leaf, selected)?;
    for run in BitChunkRuns::new(*chunks) {
        let count = run.end - run.start;
        let next_out = out.len() + count;
        if next_out > selected {
            return Err(mask_len_err(selected, next_out));
        }
        out.push_range(run);
    }
    if out.len() != selected {
        return Err(mask_len_err(selected, out.len()));
    }
    Ok(out.finish())
}

#[inline(never)]
fn compact_views_by_mask_scattered_inplace<M: ByteMode>(
    mut compactor: ViewCompactor<M>,
    chunks: &BitChunks<'_>,
    selected: usize,
) -> Result<ByteViews<M>> {
    let written = compactor.compact_mask(chunks);
    if written != selected {
        return Err(mask_len_err(selected, written));
    }
    Ok(compactor.finish())
}

#[inline(never)]
fn compact_views_by_mask_scattered_copy<M: ByteMode>(
    leaf: &ByteViews<M>,
    chunks: &BitChunks<'_>,
    selected: usize,
) -> Result<ByteViews<M>> {
    let actual = chunks.count_ones();
    if actual != selected {
        return Err(mask_len_err(selected, actual));
    }
    let mut out = ViewSliceBuilder::try_new(leaf, selected)?;
    out.push_mask(chunks);
    Ok(out.finish())
}

#[inline(never)]
fn compact_views_by_runs_inplace<M: ByteMode>(
    mut compactor: ViewCompactor<M>,
    len: usize,
    runs: &[Range<usize>],
    out_len: usize,
) -> Result<ByteViews<M>> {
    let mut prev_end = 0usize;
    for r in runs {
        check_run(r, len, "byte views compaction run")?;
        let count = r.end - r.start;
        if count == 0 {
            continue;
        }
        if r.start < prev_end {
            return Err(IrError::invalid(
                "byte views compaction runs must be monotonic",
            ));
        }
        if compactor
            .written()
            .checked_add(count)
            .is_none_or(|n| n > out_len)
        {
            return Err(IrError::length_mismatch(
                "byte views compaction rows",
                out_len,
                compactor.written().saturating_add(count),
            ));
        }
        compactor.copy_run(r.start, r.end);
        prev_end = r.end;
    }
    if compactor.written() != out_len {
        return Err(IrError::length_mismatch(
            "byte views compaction rows",
            out_len,
            compactor.written(),
        ));
    }
    Ok(compactor.finish())
}

impl<O: Offset + Scalar, M: ByteMode> ByteValues<O, M> {
    /// Copies byte rows selected by `runs` from `self` in a single iterator
    /// pass without re-validating UTF-8 payloads.
    ///
    /// # Errors
    ///
    /// Returns [`IrError`] if any run exceeds `self.len()`, if the combined
    /// run lengths do not equal `out_len`, if total payload bytes overflow `O`,
    /// or if allocation fails.
    #[inline]
    pub fn gather_runs(
        &self,
        runs: impl Iterator<Item = Range<usize>>,
        out_len: usize,
    ) -> Result<Self> {
        let mut builder = ValuesBuilder::try_new(out_len, 0)?;
        for run in runs {
            check_run(&run, self.len(), "byte values gather run")?;
            builder.push_range(
                self,
                run.start,
                run.end - run.start,
                "byte values gather run",
            )?;
        }
        if builder.len() != out_len {
            return Err(IrError::length_mismatch(
                "byte values gather runs",
                out_len,
                builder.len(),
            ));
        }
        builder.finish()
    }

    /// Gathers variable-length byte slices from validated [`ByteSpan`] sources
    /// (inserting empty entries for `None` spans) without re-validating UTF-8.
    ///
    /// # Errors
    ///
    /// Returns [`IrError`] if any span exceeds its source leaf, if total rows
    /// do not equal `out_len`, if total payload bytes overflow `O`, or if
    /// allocation fails.
    #[inline]
    pub fn gather_spans(spans: &[ByteSpan<'_, O, M>], out_len: usize) -> Result<Self> {
        let mut builder = ValuesBuilder::try_new(out_len, spans.len())?;
        for span in spans {
            match span.source {
                Some((leaf, start)) => {
                    builder.push_range(leaf, start, span.len, "byte values gather span")?;
                }
                None => builder.push_empty(span.len, out_len)?,
            }
        }
        if builder.len() != out_len {
            return Err(IrError::length_mismatch(
                "byte values gather spans",
                out_len,
                builder.len(),
            ));
        }
        builder.finish()
    }
}

impl<M: ByteMode> ByteViews<M> {
    /// Gathers validated byte-view spans, remapping buffer indices across
    /// distinct source leaves (zeroing invalid slots during multi-source
    /// remapping to avoid retaining unused buffers) and filling `None` padding
    /// with empty inline descriptors (`0`). Single-source spans copy validated
    /// descriptors verbatim while keeping the source buffer table intact.
    ///
    /// # Errors
    ///
    /// Returns [`IrError`] if any span exceeds its source leaf or validity
    /// mask, if total rows do not equal `out_len`, if the combined backing
    /// buffer count exceeds `i32::MAX`, or if allocation fails.
    #[inline]
    pub fn gather_spans(spans: &[ViewSpan<'_, M>], out_len: usize) -> Result<Self> {
        let mut total_rows = 0usize;
        let mut first_leaf: Option<&Self> = None;
        let mut single_source = true;
        for span in spans {
            total_rows = total_rows
                .checked_add(span.len)
                .ok_or_else(|| IrError::count("byte views gather spans", usize::MAX, out_len))?;
            if let Some((leaf, valid, start)) = span.source {
                let end = start
                    .checked_add(span.len)
                    .filter(|&e| e <= leaf.len())
                    .ok_or_else(|| {
                        IrError::row_range("byte views gather span", start, span.len, leaf.len())
                    })?;
                if let Some(mask) = valid
                    && end > mask.len()
                {
                    return Err(IrError::row_range(
                        "byte views gather mask",
                        start,
                        span.len,
                        mask.len(),
                    ));
                }
                match first_leaf {
                    None => first_leaf = Some(leaf),
                    Some(first) if std::ptr::eq(first, leaf) => {}
                    Some(_) => single_source = false,
                }
            }
        }
        if total_rows != out_len {
            return Err(IrError::length_mismatch(
                "byte views gather spans",
                out_len,
                total_rows,
            ));
        }

        if single_source && let Some(leaf) = first_leaf {
            let mut out = ViewSliceBuilder::try_new(leaf, out_len)?;
            for span in spans {
                match span.source {
                    Some((_, _, start)) => out.push_range(start..start + span.len),
                    None => out.push_zeros(span.len),
                }
            }
            return Ok(out.finish());
        }

        let mut assembler = ViewAssembler::try_new(out_len)?;
        for span in spans {
            let Some((leaf, valid, start)) = span.source else {
                assembler.push_zeros(span.len);
                continue;
            };
            if span.len != 0 {
                assembler.push_mapped_span(leaf, valid, start..start + span.len)?;
            }
        }
        Ok(assembler.finish())
    }

    /// Copies validated view descriptors over `runs` from `self` while
    /// retaining its backing buffer table intact.
    ///
    /// # Errors
    ///
    /// Returns [`IrError`] if any run exceeds `self.len()`, if combined run
    /// lengths do not equal `out_len`, or if allocation fails.
    #[inline]
    pub fn gather_runs(&self, runs: &[Range<usize>], out_len: usize) -> Result<Self> {
        let mut out = ViewSliceBuilder::try_new(self, out_len)?;
        for run in runs {
            check_run(run, self.len(), "byte views gather run")?;
            let count = run.end - run.start;
            if out.len().checked_add(count).is_none_or(|n| n > out_len) {
                return Err(IrError::length_mismatch(
                    "byte views gather runs",
                    out_len,
                    out.len().saturating_add(count),
                ));
            }
            out.push_range(run.start..run.end);
        }
        if out.len() != out_len {
            return Err(IrError::length_mismatch(
                "byte views gather runs",
                out_len,
                out.len(),
            ));
        }
        Ok(out.finish())
    }

    /// Copies verbatim view descriptors at `indices` from `self` while
    /// retaining its backing buffer table intact.
    ///
    /// # Errors
    ///
    /// Returns [`IrError`] if any index exceeds `self.len()` or allocation fails.
    #[inline]
    pub fn take_u16(&self, indices: &[u16]) -> Result<Self> {
        let mut out = ViewSliceBuilder::try_new(self, indices.len())?;
        for &idx in indices {
            out.push_index(usize::from(idx))?;
        }
        Ok(out.finish())
    }

    /// Compacts `self` across `runs` totaling `out_len` rows, reusing a
    /// uniquely-owned views buffer in place when runs are monotonic and the
    /// allocation stays within `inplace_shrink_bytes` or at least 25% dense.
    ///
    /// # Errors
    ///
    /// Returns [`IrError`] if any run is out of bounds, if run counts do not
    /// sum to `out_len`, or if allocation fails.
    #[inline]
    pub fn compact_runs(
        self,
        runs: &[Range<usize>],
        out_len: usize,
        inplace_shrink_bytes: usize,
    ) -> Result<Self> {
        let mut prev_end = 0usize;
        let mut monotonic = true;
        for r in runs {
            if r.start < r.end {
                if r.start < prev_end {
                    monotonic = false;
                    break;
                }
                prev_end = r.end;
            }
        }
        if !monotonic {
            return self.gather_runs(runs, out_len);
        }
        let len = self.len();
        if out_len == 0 {
            for r in runs {
                check_run(r, len, "byte views compaction run")?;
                if r.start != r.end {
                    return Err(IrError::length_mismatch(
                        "byte views compaction rows",
                        0,
                        r.end - r.start,
                    ));
                }
            }
            return Ok(Self::empty());
        }
        match ViewCompactor::try_from_leaf(self, out_len, inplace_shrink_bytes) {
            Ok(compactor) => compact_views_by_runs_inplace(compactor, len, runs, out_len),
            Err(leaf) => leaf.gather_runs(runs, out_len),
        }
    }

    #[inline]
    fn compact_by_mask_mode(
        self,
        chunks: &BitChunks<'_>,
        selected: usize,
        inplace_shrink_bytes: usize,
        prefer_runs: bool,
    ) -> Result<Self> {
        let len = self.len();
        let _mask_len = check_mask_args(chunks, selected, len)?;
        if selected == 0 {
            if chunks.iter_padded().any(|w| w != 0) {
                return Err(mask_len_err(0, 1));
            }
            return Ok(Self::empty());
        }
        match ViewCompactor::try_from_leaf(self, selected, inplace_shrink_bytes) {
            Ok(compactor) => {
                if prefer_runs {
                    compact_views_by_mask_runs_inplace(compactor, chunks, selected)
                } else {
                    compact_views_by_mask_scattered_inplace(compactor, chunks, selected)
                }
            }
            Err(leaf) => {
                if prefer_runs {
                    compact_views_by_mask_runs_copy(&leaf, chunks, selected)
                } else {
                    compact_views_by_mask_scattered_copy(&leaf, chunks, selected)
                }
            }
        }
    }

    /// Compacts `self` according to scattered bitmask `chunks` selecting
    /// `selected` rows, reusing a uniquely-owned views buffer in place when the
    /// allocation stays within `inplace_shrink_bytes` or at least 25% dense.
    ///
    /// # Errors
    ///
    /// Returns [`IrError`] if any set bit in `chunks` exceeds `self.len()`, if
    /// the total number of set bits does not equal `selected`, or if allocation
    /// fails.
    #[inline]
    pub fn compact_by_mask(
        self,
        chunks: &BitChunks<'_>,
        selected: usize,
        inplace_shrink_bytes: usize,
    ) -> Result<Self> {
        self.compact_by_mask_mode(chunks, selected, inplace_shrink_bytes, false)
    }

    /// Compacts `self` according to run-heavy bitmask `chunks` selecting
    /// `selected` rows by coalescing contiguous set-bit runs across 64-bit
    /// words, reusing a uniquely-owned views buffer in place when dense enough.
    ///
    /// # Errors
    ///
    /// Returns [`IrError`] if any set bit in `chunks` exceeds `self.len()`, if
    /// the total number of set bits does not equal `selected`, or if allocation
    /// fails.
    #[inline]
    pub fn compact_by_mask_runs(
        self,
        chunks: &BitChunks<'_>,
        selected: usize,
        inplace_shrink_bytes: usize,
    ) -> Result<Self> {
        self.compact_by_mask_mode(chunks, selected, inplace_shrink_bytes, true)
    }

    /// Drops unreferenced backing buffers and repacks out-of-line payloads from
    /// buffers where `keep_buf[i]` is `false`, zeroing descriptors at positions
    /// marked invalid by `valid`.
    ///
    /// Buffers with `keep_buf[i] == true` that remain referenced are retained
    /// zero-copy; all unreferenced buffers are dropped.
    ///
    /// # Errors
    ///
    /// Returns [`IrError`] if `keep_buf.len() != self.buffers().len()`, if
    /// `valid` length does not equal `self.len()`, if packed buffers exceed
    /// `i32::MAX` bounds, or if allocation fails.
    pub fn compact_buffers(self, valid: Option<BitSlice<'_>>, keep_buf: &[bool]) -> Result<Self> {
        let buffers = self.buffers();
        let len = self.len();
        if keep_buf.len() != buffers.len() {
            return Err(IrError::length_mismatch(
                "byte views keep_buf",
                buffers.len(),
                keep_buf.len(),
            ));
        }
        if let Some(mask) = valid
            && mask.len() != len
        {
            return Err(IrError::length_mismatch(
                "byte views validity",
                len,
                mask.len(),
            ));
        }
        let active = self.as_slice();
        let mut buf_used = vec![false; buffers.len()];
        let mut total_live_bytes = 0usize;
        let mut pack_live_bytes = 0usize;
        let mut any_stale_null_long = false;
        for (i, &v) in active.iter().enumerate() {
            let v_len = v as u32 as usize;
            if valid.is_some_and(|m| !m.is_valid(i)) {
                any_stale_null_long |= v_len > 12;
                continue;
            }
            if v_len > 12 {
                total_live_bytes = total_live_bytes.saturating_add(v_len);
                let old_idx = (v >> 64) as u32 as usize;
                buf_used[old_idx] = true;
                if !keep_buf[old_idx] {
                    pack_live_bytes = pack_live_bytes.saturating_add(v_len);
                }
            }
        }
        if total_live_bytes == 0 && !any_stale_null_long {
            return Ok(try_drop_buffers_if_inline(self)
                .unwrap_or_else(|_| unreachable!("verified no active out-of-line views")));
        }

        let mut assembler = ViewAssembler::try_new(len)?;
        let src = assembler.register_source(&self)?;
        for i in 0..buffers.len() {
            if buf_used[i] && keep_buf[i] {
                assembler.keep_buf(src, i)?;
            }
        }
        if pack_live_bytes > 0 {
            assembler.reserve_packed(pack_live_bytes)?;
        }

        for (i, &v) in active.iter().enumerate() {
            if valid.is_some_and(|m| !m.is_valid(i)) {
                assembler.push_zeros(1);
            } else if v as u32 <= 12 || keep_buf[(v >> 64) as u32 as usize] {
                assembler.push_mapped(src, i);
            } else {
                assembler.push_packed(&self, i)?;
            }
        }
        Ok(assembler.finish())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitmap::BitBuilder;
    use crate::buffer::{IrBuf, RawBuf};
    use crate::offset::Offsets;
    use crate::values::{BinaryValues, BinaryViews, Utf8Values, Utf8Views};

    fn make_utf8(items: &[&str]) -> Utf8Values<i32> {
        let mut offs = vec![0i32];
        let mut vals = Vec::new();
        for s in items {
            vals.extend_from_slice(s.as_bytes());
            offs.push(vals.len() as i32);
        }
        let offsets = Offsets::try_new(IrBuf::from_vec(offs), 0, items.len()).unwrap();
        Utf8Values::try_new(offsets, RawBuf::from_vec(vals)).unwrap()
    }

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
    fn byte_values_gather_runs_and_spans_preserve_utf8_and_check_bounds() {
        let a = make_utf8(&["hello", "서울", "rust", "world"]);
        let b = make_utf8(&["foo", "bar-baz"]);

        let gathered = a.gather_runs([0..1, 2..4].into_iter(), 3).unwrap();
        assert_eq!(
            (0..gathered.len())
                .map(|i| gathered.value(i))
                .collect::<Vec<_>>(),
            vec!["hello", "rust", "world"]
        );
        assert!(a.gather_runs(std::iter::once(0..5), 1).is_err());
        let short_runs = a.gather_runs(std::iter::once(0..1), 2).unwrap_err();
        assert!(matches!(
            short_runs.kind(),
            crate::IrErrorKind::LengthMismatch {
                expected: 2,
                actual: 1,
                ..
            }
        ));

        let spans = [
            ByteSpan {
                source: Some((&a, 1)),
                len: 2,
            },
            ByteSpan {
                source: None,
                len: 1,
            },
            ByteSpan {
                source: Some((&b, 0)),
                len: 2,
            },
        ];
        let merged = Utf8Values::gather_spans(&spans, 5).unwrap();
        assert_eq!(
            (0..merged.len())
                .map(|i| merged.value(i))
                .collect::<Vec<_>>(),
            vec!["서울", "rust", "", "foo", "bar-baz"]
        );
        let mismatch_spans = Utf8Values::gather_spans(&spans, 4).unwrap_err();
        assert!(matches!(
            mismatch_spans.kind(),
            crate::IrErrorKind::LengthMismatch {
                expected: 4,
                actual: 5,
                ..
            }
        ));
        let empty_overflow = Utf8Values::gather_spans(&spans[..2], 2).unwrap_err();
        assert!(matches!(
            empty_overflow.kind(),
            crate::IrErrorKind::LengthMismatch {
                expected: 2,
                actual: 3,
                ..
            }
        ));

        let bin = BinaryValues::<i32>::zeros(2).unwrap();
        assert_eq!(bin.gather_runs(std::iter::empty(), 0).unwrap().len(), 0);
    }

    #[test]
    fn byte_views_ops_gather_compact_and_repack_safely() {
        let long_a = "long-utf8-payload-alpha-서울";
        let long_b = "long-utf8-payload-beta-부산!";
        let buf_a = RawBuf::from_vec(long_a.as_bytes().to_vec());
        let buf_b = RawBuf::from_vec(long_b.as_bytes().to_vec());
        let va = Utf8Views::try_new(
            IrBuf::from_vec(vec![
                inline_view("hi"),
                outline_view(0, 0, long_a),
                inline_view("ok"),
            ]),
            Box::new([buf_a]),
            0,
            3,
        )
        .unwrap();
        let vb = Utf8Views::try_new(
            IrBuf::from_vec(vec![outline_view(0, 0, long_b), inline_view("end")]),
            Box::new([buf_b]),
            0,
            2,
        )
        .unwrap();

        let gathered = Utf8Views::gather_spans(
            &[
                ViewSpan {
                    source: Some((&va, None, 0)),
                    len: 2,
                },
                ViewSpan {
                    source: None,
                    len: 1,
                },
                ViewSpan {
                    source: Some((&vb, None, 0)),
                    len: 2,
                },
            ],
            5,
        )
        .unwrap();
        assert_eq!(
            (0..gathered.len())
                .map(|i| gathered.value(i))
                .collect::<Vec<_>>(),
            vec!["hi", long_a, "", long_b, "end"]
        );
        assert_eq!(gathered.buffers().len(), 2);

        let taken = gathered.take_u16(&[3, 0, 1]).unwrap();
        assert_eq!(
            (0..taken.len()).map(|i| taken.value(i)).collect::<Vec<_>>(),
            vec![long_b, "hi", long_a]
        );
        assert!(gathered.take_u16(&[5]).is_err());

        // Mask compact (in-place and error checks).
        let bits = [0b10101u8];
        let chunks = BitChunks::new(&bits, 0, 5);
        assert!(gathered.clone().compact_by_mask(&chunks, 2, 1024).is_err());
        let masked = gathered.clone().compact_by_mask(&chunks, 3, 1024).unwrap();
        assert_eq!(
            (0..masked.len())
                .map(|i| masked.value(i))
                .collect::<Vec<_>>(),
            vec!["hi", "", "end"]
        );

        // Non-monotonic compact_runs delegates cleanly to gather_runs.
        let reordered = gathered
            .clone()
            .compact_runs(&[3..5, 0..1], 3, 1024)
            .unwrap();
        assert_eq!(
            (0..reordered.len())
                .map(|i| reordered.value(i))
                .collect::<Vec<_>>(),
            vec![long_b, "end", "hi"]
        );

        // Compact buffers drops unused slabs when only inline values survive.
        let inline_only = masked.compact_buffers(None, &[false, false]).unwrap();
        assert!(inline_only.buffers().is_empty());

        // Compact buffers packs unselected slabs and zeroes invalid rows.
        let mut vb_bits = BitBuilder::new(5);
        vb_bits.append_slice(&[true, true, true, false, true]);
        let validity = vb_bits.finish_validity().unwrap();
        let repacked = gathered
            .compact_buffers(Some(validity.mask()), &[true, false])
            .unwrap();
        assert_eq!(repacked.buffers().len(), 1);
        assert_eq!(repacked.value(1), long_a);
        assert_eq!(repacked.value(3), "");
        assert_eq!(repacked.value(4), "end");

        let empty_bin = BinaryViews::empty();
        assert_eq!(empty_bin.gather_runs(&[], 0).unwrap().len(), 0);

        // Multi-word compact_by_mask covering partial first word, full u64::MAX
        // word, split_at_mut non-overlapping partial word, remainder bits, and
        // both in-place (offset 0 and offset > 0) and shared out-of-place paths.
        let total = 210usize;
        let words: Vec<u128> = (0..total).map(|i| inline_view(&format!("v{i}"))).collect();
        let mask_words: [u64; 4] = [
            0x0F0F_0F0F_0F0F_0F0F, // 32 scattered bits (first word overlap branch)
            u64::MAX,              // 64 full word bulk copy
            0x5555_5555_5555_5555, // 32 scattered bits (split_at_mut branch)
            0x0000_0000_0003_FFFF, // 18 remainder bits
        ];
        let mask_bytes: Vec<u8> = mask_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let expected: Vec<u128> = (0..total)
            .filter(|&i| (mask_words[i / 64] >> (i % 64)) & 1 != 0)
            .map(|i| words[i])
            .collect();
        let chunks = BitChunks::new(&mask_bytes, 0, total);
        let base_leaf =
            Utf8Views::try_new(IrBuf::from_vec(words.clone()), Box::new([]), 0, total).unwrap();
        // Out-of-place (shared clone keeps refcount > 1).
        let shared_out = base_leaf
            .clone()
            .compact_by_mask(&chunks, expected.len(), 64 * 1024)
            .unwrap();
        assert_eq!(shared_out.as_slice(), expected.as_slice());
        // In-place (unique ownership, offset == 0).
        let unique_leaf =
            Utf8Views::try_new(IrBuf::from_vec(words.clone()), Box::new([]), 0, total).unwrap();
        let orig_ptr = unique_leaf.as_slice().as_ptr();
        let inplace_out = unique_leaf
            .compact_by_mask(&chunks, expected.len(), 64 * 1024)
            .unwrap();
        assert_eq!(inplace_out.as_slice().as_ptr(), orig_ptr);
        assert_eq!(inplace_out.as_slice(), expected.as_slice());
        // In-place with offset > 0.
        let mut padded = vec![inline_view("pad"); 17];
        padded.extend_from_slice(&words);
        let sliced_leaf =
            Utf8Views::try_new(IrBuf::from_vec(padded), Box::new([]), 17, total).unwrap();
        let sliced_out = sliced_leaf
            .compact_by_mask(&chunks, expected.len(), 64 * 1024)
            .unwrap();
        assert_eq!(sliced_out.as_slice(), expected.as_slice());
        // Reject mask exceeding leaf len.
        let too_long = BitChunks::new(&mask_bytes, 0, total + 1);
        assert!(
            base_leaf
                .clone()
                .compact_by_mask(&too_long, expected.len(), 64 * 1024)
                .is_err()
        );

        // Multi-word compact_by_mask_runs covering cross-word runs, u64::MAX
        // words, zero gaps, overlapping in-place runs, offset > 0, remainder
        // continuation, shared copy path, and error rejection.
        let run_total = 275usize;
        let run_words: Vec<u128> = (0..run_total)
            .map(|i| inline_view(&format!("r{i}")))
            .collect();
        let run_mask_words: [u64; 5] = [
            0xFFFF_FFFF_FFFF_FFFE, // bit 0 = 0, bits 1..64 = 1 (overlapping cross-word run)
            u64::MAX,              // bits 64..128 = 1 (continues across whole word)
            0x0000_0000_0000_000F, // bits 128..132 = 1, then gap
            0xFFFF_FF00_0000_0000, // bits 232..256 = 1 (continues into remainder)
            0x0000_0000_0007_C0FF, // bits 256..264 = 1 + bits 270..275 = 1
        ];
        let run_mask_bytes: Vec<u8> = run_mask_words
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        let run_expected: Vec<u128> = (0..run_total)
            .filter(|&i| (run_mask_words[i / 64] >> (i % 64)) & 1 != 0)
            .map(|i| run_words[i])
            .collect();
        let run_chunks = BitChunks::new(&run_mask_bytes, 0, run_total);
        let run_base = Utf8Views::try_new(
            IrBuf::from_vec(run_words.clone()),
            Box::new([]),
            0,
            run_total,
        )
        .unwrap();
        let run_shared = run_base
            .clone()
            .compact_by_mask_runs(&run_chunks, run_expected.len(), 64 * 1024)
            .unwrap();
        assert_eq!(run_shared.as_slice(), run_expected.as_slice());
        let run_unique = Utf8Views::try_new(
            IrBuf::from_vec(run_words.clone()),
            Box::new([]),
            0,
            run_total,
        )
        .unwrap();
        let run_ptr = run_unique.as_slice().as_ptr();
        let run_inplace = run_unique
            .compact_by_mask_runs(&run_chunks, run_expected.len(), 64 * 1024)
            .unwrap();
        assert_eq!(run_inplace.as_slice().as_ptr(), run_ptr);
        assert_eq!(run_inplace.as_slice(), run_expected.as_slice());
        let mut run_padded = vec![inline_view("pad"); 13];
        run_padded.extend_from_slice(&run_words);
        let run_sliced =
            Utf8Views::try_new(IrBuf::from_vec(run_padded), Box::new([]), 13, run_total).unwrap();
        let run_sliced_out = run_sliced
            .compact_by_mask_runs(&run_chunks, run_expected.len(), 64 * 1024)
            .unwrap();
        assert_eq!(run_sliced_out.as_slice(), run_expected.as_slice());
        assert!(
            run_base
                .clone()
                .compact_by_mask_runs(&run_chunks, run_expected.len() - 1, 64 * 1024)
                .is_err()
        );
        assert!(
            run_base
                .compact_by_mask_runs(&run_chunks, run_expected.len() + 1, 64 * 1024)
                .is_err()
        );
    }
}
