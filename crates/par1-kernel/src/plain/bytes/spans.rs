//! Validated byte-array span descriptors (`Window` and `Pairs`) shared across
//! PLAIN, DELTA, and dictionary encoders.

use par1_format::errors::{ParquetError, Result};
use par1_ir::{BitSlice, Offset};

/// Bytes past the PLAIN encoding that [`super::encode`] and
/// [`super::encode_pairs`] may reserve.
pub const PLAIN_SLACK: usize = 16;

/// Validates an offsets window over `data`, returning the byte range it spans.
pub fn check_offsets<O: Offset>(offsets: &[O], data: &[u8]) -> Result<(usize, usize)> {
    let range = check_offset_range(offsets, data)?;
    check_value_lengths(offsets, range, |_| true)?;
    Ok(range)
}

/// [`check_offsets`] for the offsets of an array with validity `nulls`: null
/// slots may be of any length, as only valid values are encoded.
pub fn check_array_offsets<O: Offset>(
    offsets: &[O],
    data: &[u8],
    nulls: Option<BitSlice<'_>>,
) -> Result<()> {
    if nulls.is_some_and(|mask| mask.len() != offsets.len().saturating_sub(1)) {
        return Err(ParquetError::invalid_input(
            "validity length does not match byte array offsets",
        ));
    }
    let range = check_offset_range(offsets, data)?;
    check_value_lengths(offsets, range, |i| nulls.is_none_or(|n| n.is_valid(i)))
}

/// Checks that `offsets` ascend within `data`, returning the byte range they
/// span.
fn check_offset_range<O: Offset>(offsets: &[O], data: &[u8]) -> Result<(usize, usize)> {
    let (Some(first), Some(last)) = (offsets.first(), offsets.last()) else {
        return Ok((0, 0));
    };

    let (first, last) = (first.as_usize(), last.as_usize());
    let sorted = offsets
        .windows(2)
        .fold(true, |ok, w| ok & (w[0].as_usize() <= w[1].as_usize()));

    if !sorted || first > last || last > data.len() {
        return Err(ParquetError::general("invalid byte array offsets"));
    }

    Ok((first, last))
}

/// Checks that every value `i` of `offsets`, which span `first..last`, for
/// which `is_valid(i)` fits the `u32` length of its PLAIN encoding.
#[inline(always)]
fn check_value_lengths<O: Offset>(
    offsets: &[O],
    (first, last): (usize, usize),
    is_valid: impl Fn(usize) -> bool,
) -> Result<()> {
    if O::IS_LARGE && last - first > u32::MAX as usize {
        let too_long = offsets
            .windows(2)
            .enumerate()
            .any(|(i, w)| w[1].as_usize() - w[0].as_usize() > u32::MAX as usize && is_valid(i));

        if too_long {
            return Err(ParquetError::general(
                "byte array value longer than u32::MAX bytes",
            ));
        }
    }

    Ok(())
}

/// Validates value ranges `start..end` over `data`.
pub fn check_pairs(pairs: &[[u32; 2]], data: &[u8]) -> Result<()> {
    let len = data.len();
    let valid = pairs
        .iter()
        .fold(true, |ok, &[s, e]| ok & (s <= e) & (e as usize <= len));

    if !valid {
        return Err(ParquetError::general("invalid byte array value ranges"));
    }

    Ok(())
}

/// The byte ranges `start..end` of some values in a data buffer, validated against it.
pub trait Spans: Copy {
    /// Number of values.
    fn count(&self) -> usize;

    /// The range of value `i`.
    fn span(&self, i: usize) -> (usize, usize);

    /// The values `start..end`.
    fn sub(&self, start: usize, end: usize) -> Self;

    /// Iterates over `(start, end)` byte ranges for each value.
    fn iter(&self) -> impl Iterator<Item = (usize, usize)>;

    /// Sum of the value lengths.
    fn data_len(&self) -> usize;

    /// Sum of the value lengths, or `None` if it overflows `usize`.
    #[inline(always)]
    fn try_data_len(&self) -> Option<usize> {
        Some(self.data_len())
    }

    /// The smallest and largest value length, or `(usize::MAX, 0)` without values.
    fn len_range(&self) -> (usize, usize) {
        self.iter().fold((usize::MAX, 0), |(lo, hi), (s, e)| {
            (lo.min(e - s), hi.max(e - s))
        })
    }

    /// Whether every value length lies in `lo..=hi`.
    #[inline(always)]
    fn all_lens_in(&self, lo: usize, hi: usize) -> bool {
        debug_assert!(lo <= hi);
        let span = hi - lo;
        self.iter()
            .fold(true, |ok, (s, e)| ok & ((e - s).wrapping_sub(lo) <= span))
    }

    /// At least the start of every value.
    fn start_bound(&self) -> usize;
}

/// Consecutive values, as an offsets window.
#[derive(Debug, Clone, Copy)]
pub struct Window<'a, O>(&'a [O]);

impl<'a, O> Window<'a, O> {
    /// Wraps a slice of monotonic byte-array offsets.
    #[inline(always)]
    #[must_use]
    pub const fn new(offsets: &'a [O]) -> Self {
        Self(offsets)
    }
}

impl<O: Offset> Spans for Window<'_, O> {
    #[inline(always)]
    fn count(&self) -> usize {
        self.0.len().saturating_sub(1)
    }

    #[inline(always)]
    fn span(&self, i: usize) -> (usize, usize) {
        (self.0[i].as_usize(), self.0[i + 1].as_usize())
    }

    #[inline(always)]
    fn sub(&self, start: usize, end: usize) -> Self {
        Self(&self.0[start..=end])
    }

    #[inline(always)]
    fn iter(&self) -> impl Iterator<Item = (usize, usize)> {
        self.0
            .windows(2)
            .map(|w| (w[0].as_usize(), w[1].as_usize()))
    }

    #[inline(always)]
    fn data_len(&self) -> usize {
        match (self.0.first(), self.0.last()) {
            (Some(f), Some(l)) => l.as_usize() - f.as_usize(),
            _ => 0,
        }
    }

    #[inline(always)]
    fn all_lens_in(&self, lo: usize, hi: usize) -> bool {
        debug_assert!(lo <= hi);
        let span = hi - lo;
        if !O::IS_LARGE
            && let (Ok(lo), Ok(span)) = (u32::try_from(lo), u32::try_from(span))
        {
            return self.0.windows(2).fold(true, |ok, w| {
                let len = (w[1].as_usize() as u32).wrapping_sub(w[0].as_usize() as u32);
                ok & (len.wrapping_sub(lo) <= span)
            });
        }
        self.iter()
            .fold(true, |ok, (s, e)| ok & ((e - s).wrapping_sub(lo) <= span))
    }

    #[inline(always)]
    fn start_bound(&self) -> usize {
        // Offsets are sorted.
        self.0.last().map_or(0, |l| l.as_usize())
    }
}

/// Values given by their ranges, such as the valid values of a nullable array.
#[derive(Debug, Clone, Copy)]
pub struct Pairs<'a>(pub &'a [[u32; 2]]);

impl Spans for Pairs<'_> {
    #[inline(always)]
    fn count(&self) -> usize {
        self.0.len()
    }

    #[inline(always)]
    fn span(&self, i: usize) -> (usize, usize) {
        let [s, e] = self.0[i];
        (s as usize, e as usize)
    }

    #[inline(always)]
    fn sub(&self, start: usize, end: usize) -> Self {
        Self(&self.0[start..end])
    }

    #[inline(always)]
    fn iter(&self) -> impl Iterator<Item = (usize, usize)> {
        self.0.iter().map(|&[s, e]| (s as usize, e as usize))
    }

    #[inline(always)]
    fn data_len(&self) -> usize {
        self.try_data_len()
            .expect("byte array span lengths overflow usize")
    }

    #[inline(always)]
    fn try_data_len(&self) -> Option<usize> {
        self.0
            .iter()
            .try_fold(0usize, |acc, &[s, e]| acc.checked_add((e - s) as usize))
    }

    #[inline(always)]
    fn all_lens_in(&self, lo: usize, hi: usize) -> bool {
        debug_assert!(lo <= hi);
        if let (Ok(lo), Ok(span)) = (u32::try_from(lo), u32::try_from(hi - lo)) {
            return self.0.iter().fold(true, |ok, &[s, e]| {
                ok & (e.wrapping_sub(s).wrapping_sub(lo) <= span)
            });
        }
        false
    }

    #[inline(always)]
    fn start_bound(&self) -> usize {
        self.0.iter().fold(0, |m, &[s, _]| m.max(s)) as usize
    }
}

/// Minimum count before checking whether all values share a uniform length.
const MIN_UNIFORM: usize = 64;

/// Returns the shared length of all values in `spans` if at least `MIN_UNIFORM`
/// values exist and every value has the same length `<= 64`.
pub(super) fn uniform_span_len<S: Spans>(spans: S) -> Option<usize> {
    const CHUNK: usize = 256;
    let n = spans.count();
    if n < MIN_UNIFORM {
        return None;
    }
    let (s, e) = spans.span(0);
    let len = e - s;
    if len > 64 {
        return None;
    }
    let mut at = 0;
    while at < n {
        let end = (at + CHUNK).min(n);
        if !spans.sub(at, end).all_lens_in(len, len) {
            return None;
        }
        at = end;
    }
    Some(len)
}

/// Computes the exact PLAIN byte length and width class (`1` inline `<= 12`,
/// `2` uniform `17..=32`, `3` uniform `33..=64`, `0` mixed) for `views`.
pub(super) fn classify_view_stats(views: &[u128], max_inline: u32) -> (usize, u8) {
    let (data_len, bits) = views
        .iter()
        .try_fold((0usize, 0u32), |(n, bits), &v| {
            let len = v as u32;
            Some((n.checked_add(len as usize)?, bits | len))
        })
        .expect("PLAIN byte view payload length overflows usize");
    let total = views
        .len()
        .checked_mul(4)
        .and_then(|prefixes| data_len.checked_add(prefixes))
        .filter(|total| total.checked_add(PLAIN_SLACK).is_some())
        .expect("PLAIN byte view encoding length overflows usize");
    let first = views.first().map_or(0, |&v| v as u32);
    let uniform = || {
        let same = |c: &[u128]| c.iter().fold(true, |ok, &v| ok & (v as u32 == first));
        views.len() >= MIN_UNIFORM && views.chunks(256).all(same)
    };
    let class = if bits <= max_inline {
        1
    } else if (17..=32).contains(&first) && uniform() {
        2
    } else if (33..=64).contains(&first) && uniform() {
        3
    } else {
        0
    };
    (total, class)
}

mod sealed {
    use super::{Pairs, Spans, Window};

    pub trait Sealed: Spans {}

    impl Sealed for Window<'_, i32> {}
    impl Sealed for Window<'_, i64> {}
    impl Sealed for Pairs<'_> {}
}

#[cfg(test)]
pub(crate) use sealed::Sealed as SealedSpan;

/// Sealed marker implemented only for immutable offset/pair span views whose
/// range invariants are verified once at construction.
pub(crate) trait SpanSource: sealed::Sealed {}

impl SpanSource for Window<'_, i32> {}
impl SpanSource for Window<'_, i64> {}
impl SpanSource for Pairs<'_> {}

/// Computes the exact PLAIN byte length for `spans`, checking overflow against
/// [`PLAIN_SLACK`].
#[inline(always)]
pub(super) fn plain_total_len<S: Spans>(spans: S) -> Result<usize> {
    let n = spans.count();
    spans
        .try_data_len()
        .and_then(|data_len| n.checked_mul(4)?.checked_add(data_len))
        .filter(|total| total.checked_add(PLAIN_SLACK).is_some())
        .ok_or_else(|| ParquetError::general("PLAIN byte array encoding length overflows usize"))
}

/// Classifies `spans` against `data_len` into `(class, width)` where `class` is
/// `1` (uniform `<= 16` with 16B tail slack), `2` (`17..=32`), `3` (`33..=64`), or `0`.
#[inline(always)]
pub(super) fn classify_span_width<S: Spans>(spans: S, data_len: usize) -> (u8, usize) {
    if let Some(w) = uniform_span_len(spans) {
        match w {
            ..=16
                if spans
                    .start_bound()
                    .checked_add(16)
                    .is_some_and(|e| e <= data_len) =>
            {
                return (1, w);
            }
            17..=32 => return (2, w),
            33..=64 => return (3, w),
            _ => {}
        }
    }
    (0, 0)
}

/// Bundled slice inputs for [`super::writer::PlainViewWriter`].
#[derive(Clone, Copy)]
pub(super) struct ViewInputs<'a, 'b> {
    pub(super) views: &'b [u128],
    pub(super) view_bytes: &'a [u8],
    pub(super) buffers: &'b [&'a [u8]],
    pub(super) total: usize,
}
