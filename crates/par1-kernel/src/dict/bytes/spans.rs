//! Validated immutable span views over a backing byte slice so dictionary
//! hashing and equality loops read fixed-width head/tail windows without
//! redundant per-row bounds checks.

use par1_format::errors::Result;
use par1_ir::Offset;

pub(super) use crate::plain::bytes::SpanSource;
use crate::plain::bytes::{Pairs, Window, check_offsets, check_pairs};

/// Validated byte spans over an immutable `data` slice (`s <= e <= data.len()`
/// for every `(s, e)` yielded by `spans`).
#[derive(Clone, Copy)]
pub(super) struct ByteSpans<'a, S: SpanSource> {
    spans: S,
    data: &'a [u8],
}

impl<'a, O: Offset> ByteSpans<'a, Window<'a, O>>
where
    Window<'a, O>: SpanSource,
{
    /// Validates monotonic `offsets` against `data` once and wraps them.
    #[inline]
    pub(super) fn try_offsets(offsets: &'a [O], data: &'a [u8]) -> Result<Self> {
        check_offsets(offsets, data)?;
        Ok(Self {
            spans: Window::new(offsets),
            data,
        })
    }
}

impl<'a> ByteSpans<'a, Pairs<'a>> {
    /// Validates `(start, end)` `pairs` against `data` once and wraps them.
    #[inline]
    pub(super) fn try_pairs(pairs: &'a [[u32; 2]], data: &'a [u8]) -> Result<Self> {
        check_pairs(pairs, data)?;
        Ok(Self {
            spans: Pairs(pairs),
            data,
        })
    }
}

impl<'a, S: SpanSource> ByteSpans<'a, S> {
    #[inline(always)]
    pub(super) fn data(self) -> &'a [u8] {
        self.data
    }

    #[inline(always)]
    pub(super) fn count(self) -> usize {
        self.spans.count()
    }

    #[inline(always)]
    pub(super) fn try_data_len(self) -> Option<usize> {
        self.spans.try_data_len()
    }

    #[inline(always)]
    pub(super) fn sub(self, start: usize, end: usize) -> Self {
        assert!(start <= end && end <= self.spans.count());
        Self {
            spans: self.spans.sub(start, end),
            data: self.data,
        }
    }

    #[inline(always)]
    #[expect(unsafe_code, reason = "unchecked slice lookup on validated span")]
    pub(super) fn value(self, index: usize) -> &'a [u8] {
        assert!(index < self.spans.count());
        let (s, e) = self.spans.span(index);
        // SAFETY: [invariant] `self.spans` was validated against `self.data` at construction.
        unsafe { self.data.get_unchecked(s..e) }
    }

    #[inline(always)]
    #[expect(unsafe_code, reason = "unchecked slice lookup on validated last span")]
    pub(super) fn last_value_with_start(self) -> Option<(usize, &'a [u8])> {
        let last = self.spans.count().checked_sub(1)?;
        let (s, e) = self.spans.span(last);
        // SAFETY: [invariant] `self.spans` was validated against `self.data` at construction.
        Some((s, unsafe { self.data.get_unchecked(s..e) }))
    }

    /// Iterates over validated spans while `f(index, start, value)` returns `true`,
    /// returning the number of accepted spans.
    #[inline(always)]
    #[expect(unsafe_code, reason = "unchecked slice lookup across validated spans")]
    pub(super) fn try_for_each(self, mut f: impl FnMut(usize, usize, &'a [u8]) -> bool) -> usize {
        for (i, (s, e)) in self.spans.iter().enumerate() {
            // SAFETY: [invariant] `self.spans` was validated against `self.data` at construction.
            let value = unsafe { self.data.get_unchecked(s..e) };
            if !f(i, s, value) {
                return i;
            }
        }
        self.spans.count()
    }

    /// Upgrades to a [`PaddedSpans`] proof guaranteeing `W` readable bytes from
    /// every span's start inside `self.data`.
    #[inline(always)]
    pub(super) fn try_padded<const W: usize>(self) -> Option<PaddedSpans<'a, S, W>> {
        let end = self.spans.start_bound().checked_add(W)?;
        if end > self.data.len() {
            return None;
        }
        Some(PaddedSpans {
            spans: self.spans,
            data: self.data,
        })
    }

    /// Upgrades to a [`MidSpans`] proof guaranteeing every span has length in
    /// `min_len..=max_len` with `min_len >= 16`.
    #[inline(always)]
    pub(super) fn try_mid(self, min_len: usize, max_len: usize) -> Option<MidSpans<'a, S>> {
        if min_len < 16 || min_len > max_len || !self.spans.all_lens_in(min_len, max_len) {
            return None;
        }
        Some(MidSpans {
            spans: self.spans,
            data: self.data,
        })
    }
}

/// Validated spans with at least `W` readable bytes starting at every span's
/// start offset inside `data`.
#[derive(Clone, Copy)]
pub(super) struct PaddedSpans<'a, S: SpanSource, const W: usize> {
    spans: S,
    data: &'a [u8],
}

impl<'a, S: SpanSource, const W: usize> PaddedSpans<'a, S, W> {
    /// Iterates while `f(index, start, window_w, value)` returns `true`, returning
    /// the number of accepted spans.
    #[inline(always)]
    #[expect(
        unsafe_code,
        reason = "unchecked padded window and slice lookup on validated spans"
    )]
    pub(super) fn try_for_each(
        self,
        mut f: impl FnMut(usize, usize, &'a [u8; W], &'a [u8]) -> bool,
    ) -> usize {
        let base = self.data.as_ptr();
        for (i, (s, e)) in self.spans.iter().enumerate() {
            // SAFETY: [invariant] `start_bound() + W <= data.len()` guarantees `s + W <= data.len()`,
            // and `self.spans` guarantees `s <= e <= data.len()`.
            let (win, value) = unsafe {
                (
                    &*base.add(s).cast::<[u8; W]>(),
                    self.data.get_unchecked(s..e),
                )
            };
            if !f(i, s, win, value) {
                return i;
            }
        }
        self.spans.count()
    }
}

/// A validated byte slice of length `>= 16`, guaranteeing both 16-byte head
/// and tail chunks lie in bounds.
#[derive(Clone, Copy)]
pub(super) struct MidSpan<'a>(&'a [u8]);

impl<'a> MidSpan<'a> {
    #[inline(always)]
    pub(super) fn len(self) -> usize {
        self.0.len()
    }

    #[inline(always)]
    #[expect(
        unsafe_code,
        reason = "unchecked 16-byte head reference on validated MidSpan"
    )]
    pub(super) fn head(self) -> &'a [u8; 16] {
        // SAFETY: [invariant] `MidSpan` is only constructed with `self.0.len() >= 16`.
        unsafe { &*self.0.as_ptr().cast::<[u8; 16]>() }
    }

    #[inline(always)]
    #[expect(
        unsafe_code,
        reason = "unchecked 16-byte tail reference on validated MidSpan"
    )]
    pub(super) fn tail(self) -> &'a [u8; 16] {
        // SAFETY: [invariant] `MidSpan` is only constructed with `self.0.len() >= 16`.
        unsafe { &*self.0.as_ptr().add(self.0.len() - 16).cast::<[u8; 16]>() }
    }
}

/// Validated spans where every value has length `>= 16`, guaranteeing both
/// head and tail 16-byte slices lie inside `data`.
#[derive(Clone, Copy)]
pub(super) struct MidSpans<'a, S: SpanSource> {
    spans: S,
    data: &'a [u8],
}

impl<'a, S: SpanSource> MidSpans<'a, S> {
    #[inline(always)]
    pub(super) fn data(self) -> &'a [u8] {
        self.data
    }

    #[inline(always)]
    pub(super) fn count(self) -> usize {
        self.spans.count()
    }

    /// Returns the validated byte slice for span `i < self.count()`.
    #[inline(always)]
    #[expect(unsafe_code, reason = "unchecked slice lookup on validated MidSpans")]
    pub(super) fn value(self, i: usize) -> &'a [u8] {
        assert!(i < self.spans.count());
        let (s, e) = self.spans.span(i);
        // SAFETY: [invariant] every span satisfies `s + 16 <= e <= data.len()`.
        unsafe { self.data.get_unchecked(s..e) }
    }

    /// Zips every span with `dst` after verifying equal lengths once, eliminating
    /// per-row bounds checks and duplicate zip counters on `dst`.
    #[inline(always)]
    #[expect(
        unsafe_code,
        reason = "unchecked zipped span and destination access after length assert"
    )]
    pub(super) fn zip_ends16_mut<T>(
        self,
        dst: &mut [T],
        mut f: impl FnMut(usize, MidSpan<'a>, &mut T),
    ) {
        assert_eq!(self.spans.count(), dst.len());
        for (i, (s, e)) in self.spans.iter().enumerate() {
            // SAFETY: [invariant] every span satisfies `s + 16 <= e <= data.len()`,
            // and `i < self.spans.count() == dst.len()`.
            let (span, slot) = unsafe {
                (
                    MidSpan(self.data.get_unchecked(s..e)),
                    dst.get_unchecked_mut(i),
                )
            };
            f(s, span, slot);
        }
    }

    /// Verifies consecutive candidate hits in `words[from..]` against `page`,
    /// returning the number of matching spans before the first miss (or end).
    /// Keeping `page` borrowed read-only across the run holds `page.as_ptr()`
    /// and `page.len()` in registers without per-row reloads.
    #[inline(always)]
    #[expect(
        unsafe_code,
        reason = "unchecked 16-byte head/tail comparisons after span and page bounds checks"
    )]
    pub(super) fn verify_mid_run(
        self,
        from: usize,
        page: &[u8],
        words: &[u64],
        prefetch_dist: usize,
        mut eq_ends: impl FnMut(&'a [u8; 16], &'a [u8; 16], &[u8; 16], &[u8; 16]) -> bool,
    ) -> usize {
        let n = self.spans.count();
        assert!(from <= n && words.len() == n);
        let dptr = self.data.as_ptr();
        let pptr = page.as_ptr();
        let plen = page.len();
        let mut hit = 0usize;
        for (s, e) in self.spans.sub(from, n).iter() {
            let idx = from + hit;
            if prefetch_dist > 0
                && let Some(&w) = words.get(idx + prefetch_dist)
                && let Some(p) = page.get(w as u32 as usize)
            {
                crate::prefetch::prefetch(p);
            }
            // SAFETY: [local] `sub(from, n)` yields `n - from` items, so `idx < n == words.len()`.
            let word = unsafe { *words.get_unchecked(idx) };
            let Some((start, end)) = super::bucket::match_mid_word(word, e - s, plen) else {
                break;
            };
            // SAFETY: [invariant] `MidSpans` guarantees `s + 16 <= e <= data.len()`
            // (hence `len >= 16`), and `start + len == end <= plen`.
            let (ah, at, bh, bt) = unsafe {
                (
                    &*dptr.add(s).cast::<[u8; 16]>(),
                    &*dptr.add(e - 16).cast::<[u8; 16]>(),
                    &*pptr.add(start).cast::<[u8; 16]>(),
                    &*pptr.add(end - 16).cast::<[u8; 16]>(),
                )
            };
            if !eq_ends(ah, at, bh, bt) {
                break;
            }
            hit += 1;
        }
        hit
    }
}

#[cfg(test)]
#[derive(Clone, Copy)]
pub(super) struct OverflowSpans {
    start: usize,
    end: usize,
}

#[cfg(test)]
impl crate::plain::bytes::Spans for OverflowSpans {
    fn count(&self) -> usize {
        self.end - self.start
    }

    fn span(&self, _i: usize) -> (usize, usize) {
        (0, 0)
    }

    fn sub(&self, start: usize, end: usize) -> Self {
        Self {
            start: self.start + start,
            end: self.start + end,
        }
    }

    fn iter(&self) -> impl Iterator<Item = (usize, usize)> {
        std::iter::repeat_n((0, 0), self.count())
    }

    fn data_len(&self) -> usize {
        if self.start == 0 {
            0
        } else {
            u32::MAX as usize
        }
    }

    fn start_bound(&self) -> usize {
        0
    }
}

#[cfg(test)]
impl crate::plain::bytes::SealedSpan for OverflowSpans {}

#[cfg(test)]
impl SpanSource for OverflowSpans {}

#[cfg(test)]
impl<'a> ByteSpans<'a, OverflowSpans> {
    pub(super) fn overflow_for_test(start: usize, end: usize, data: &'a [u8]) -> Self {
        assert!(start <= end);
        Self {
            spans: OverflowSpans { start, end },
            data,
        }
    }
}
