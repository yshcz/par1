//! Prefix-key accelerated min / max tracking for byte strings and dispatched
//! slice min / max folding.

use crate::dispatch::{CpuToken, KernelRunner};

/// Returns the `(min, max)` of `key(v)` over `values` folded from `(highest,
/// lowest)`, dispatching once per call to AVX2 on `x86_64` where baseline lacks
/// 64-bit compares and 32-bit min/max.
#[inline(always)]
pub fn fold_min_max<T: Copy, K: Copy + Ord>(
    values: &[T],
    key: impl Fn(T) -> K,
    lowest: K,
    highest: K,
) -> (K, K) {
    struct Runner<'a, T, F, K> {
        values: &'a [T],
        key: F,
        lowest: K,
        highest: K,
    }
    impl<T: Copy, F: Fn(T) -> K, K: Copy + Ord> KernelRunner for Runner<'_, T, F, K> {
        type Output = (K, K);

        #[inline(always)]
        fn run<C: CpuToken>(self, _token: C) -> (K, K) {
            self.values
                .iter()
                .fold((self.highest, self.lowest), |(min, max), v| {
                    let k = (self.key)(*v);
                    (min.min(k), max.max(k))
                })
        }
    }
    crate::dispatch_tiers!(
        Runner {
            values,
            key,
            lowest,
            highest,
        };
        Avx2Popcnt,
        Baseline
    )
}

/// The ranges of the smallest and the largest of some values in their data buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MinMax {
    /// `(start, end)` byte range of the smallest value.
    pub min: (usize, usize),
    /// `(start, end)` byte range of the largest value.
    pub max: (usize, usize),
}

/// The first 8 bytes of `value` as a big-endian integer, zero-padded, so that
/// comparing keys orders values like comparing their bytes, up to ties.
#[inline(always)]
pub fn prefix_key(value: &[u8]) -> u64 {
    match value.first_chunk::<8>() {
        Some(w) => u64::from_be_bytes(*w),
        None => padded_key(value),
    }
}

/// [`prefix_key`] of a value of fewer than 8 bytes.
#[inline(always)]
fn padded_key(value: &[u8]) -> u64 {
    // A loop rather than a copy, which would call `memcpy`
    value
        .iter()
        .take(8)
        .enumerate()
        .fold(0, |k, (i, &b)| k | (u64::from(b) << (56 - 8 * i)))
}

/// [`prefix_key`] of a value of `len` bytes whose first 8 bytes, as far as they exist,
/// are the low bytes of the little-endian `head`.
#[inline(always)]
pub(crate) fn prefix_of_head(head: u64, len: usize) -> u64 {
    let key = head.swap_bytes();

    if len >= 8 {
        key
    } else {
        // `len < 8`, so the shift is below 64
        key & !(u64::MAX >> (8 * len))
    }
}

/// Running min and max of byte strings.
///
/// A value is compared by its [`prefix_key`] with those of `min` and `max`, which
/// decides unless it ties with one of them. Ties are compared from `depth`, a multiple
/// of 8 up to which `min` and `max` agree, so that a common prefix is not compared
/// twice: a value that starts with that prefix is compared by its [`prefix_key`] from
/// `depth` with the keys there of `min` and `max`, and in full only on ties; a value
/// that does not is a new min or max. As the common prefix of the min and max only
/// shortens, `depth` stays within 8 bytes of it.
#[derive(Debug, Clone, Copy)]
pub struct Extremes<'a> {
    /// Smallest byte string seen so far.
    pub min: &'a [u8],
    /// Largest byte string seen so far.
    pub max: &'a [u8],
    /// [`prefix_key`]s of `min` and `max`.
    min_head: u64,
    max_head: u64,
    depth: usize,
    /// [`prefix_key`]s of `min` and `max` from `depth`.
    min_key: u64,
    max_key: u64,
}

impl<'a> Extremes<'a> {
    /// Initializes min and max tracking with the first observed `value`.
    pub fn new(value: &'a [u8]) -> Self {
        let mut e = Self {
            min: value,
            max: value,
            min_head: 0,
            max_head: 0,
            depth: 0,
            min_key: 0,
            max_key: 0,
        };

        e.rebase();
        e
    }

    /// Adds `value`.
    #[inline(always)]
    pub fn push(&mut self, value: &'a [u8]) {
        self.push_with_head(value, prefix_key(value));
    }

    /// Adds `value`, whose [`prefix_key`] is `head`.
    #[inline(always)]
    pub fn push_with_head(&mut self, value: &'a [u8], head: u64) {
        if !self.inside(head) {
            self.push_edge(value, head, value);
        }
    }

    /// The [`prefix_key`]s of `min` and `max`.
    #[inline(always)]
    pub fn heads(&self) -> (u64, u64) {
        (self.min_head, self.max_head)
    }

    /// Whether a value with [`prefix_key`] `head` lies strictly between `min` and `max`
    /// by that key alone, so that it changes neither.
    #[inline(always)]
    fn inside(&self, head: u64) -> bool {
        head > self.min_head && head < self.max_head
    }

    /// Adds `value`, whose [`prefix_key`] is `head`. `backing` starts at
    /// `value` and may include trailing slack bytes for fast 8-byte key loads.
    #[inline(always)]
    pub(crate) fn push_edge(&mut self, value: &'a [u8], head: u64, backing: &[u8]) {
        if head > self.max_head {
            // The first 8 bytes of the new max and the min differ
            (self.max, self.max_head) = (value, head);
            (self.depth, self.min_key, self.max_key) = (0, self.min_head, head);
        } else if head < self.min_head {
            (self.min, self.min_head) = (value, head);
            (self.depth, self.min_key, self.max_key) = (0, head, self.max_head);
        } else if head == self.max_head || head == self.min_head {
            self.push_tied(value, head, backing);
        }
    }

    /// [`Self::push_edge`] of a value whose [`prefix_key`] equals that of `min` or `max`.
    #[inline(always)]
    fn push_tied(&mut self, value: &'a [u8], head: u64, backing: &[u8]) {
        let d = self.depth;

        if value.len() < d || !same_prefix(value, self.min, d) {
            return self.push_outside(value);
        }

        // With a `depth` of at least 8, the heads stay those of the common prefix
        let k = if d == 0 {
            head
        } else if let Some(w) = backing.get(d..).and_then(|s| s.first_chunk::<8>()) {
            prefix_of_head(u64::from_le_bytes(*w), value.len() - d)
        } else {
            prefix_key(&value[d..])
        };

        // Keys that tie on 8 bytes of both values tie on those bytes
        let from = |other: &[u8]| {
            if value.len().min(other.len()) >= d + 8 {
                d + 8
            } else {
                d
            }
        };

        // A new max is not a new min
        if k >= self.max_key && (k > self.max_key || greater_from(value, self.max, from(self.max)))
        {
            (self.max, self.max_key) = (value, k);
            if d == 0 {
                self.max_head = k;
            }
        } else if k <= self.min_key
            && (k < self.min_key || greater_from(self.min, value, from(self.min)))
        {
            (self.min, self.min_key) = (value, k);
            if d == 0 {
                self.min_head = k;
            }
        }
    }

    /// Adds `value`, which does not start with the first `depth` bytes of `min`, so is
    /// smaller than `min` or larger than `max`.
    #[cold]
    #[inline(never)]
    fn push_outside(&mut self, value: &'a [u8]) {
        if value < self.min {
            self.min = value;
        } else {
            self.max = value;
        }

        self.rebase();
    }

    /// Sets the keys and `depth` for `min` and `max`.
    fn rebase(&mut self) {
        let common = self
            .min
            .iter()
            .zip(self.max)
            .take_while(|(a, b)| a == b)
            .count();

        self.depth = common & !7;
        self.min_head = prefix_key(self.min);
        self.max_head = prefix_key(self.max);
        self.min_key = prefix_key(&self.min[self.depth..]);
        self.max_key = prefix_key(&self.max[self.depth..]);
    }
}

/// Whether the first `len` bytes of `a` and `b`, both at least that long, are equal;
/// `len` is a multiple of 8.
#[inline(always)]
fn same_prefix(a: &[u8], b: &[u8], len: usize) -> bool {
    debug_assert!(len.is_multiple_of(8));
    let (a, b) = (&a[..len], &b[..len]);
    let (wa, ra) = a.as_chunks::<16>();
    let (wb, rb) = b.as_chunks::<16>();

    // Exits on the first difference: the number of words is the same for most values
    wa.iter().zip(wb).all(|(x, y)| x == y)
        && match (ra.first_chunk::<8>(), rb.first_chunk::<8>()) {
            (Some(x), Some(y)) => x == y,
            _ => true,
        }
}

/// `a > b` for values whose first `from` bytes are equal.
#[inline(always)]
fn greater_from(a: &[u8], b: &[u8], from: usize) -> bool {
    let (whole_a, whole_b) = (a, b);
    let (mut a, mut b) = (&a[from..], &b[from..]);

    while let (Some(x), Some(y)) = (a.first_chunk::<16>(), b.first_chunk::<16>()) {
        let (x, y) = (u128::from_be_bytes(*x), u128::from_be_bytes(*y));
        if x != y {
            return x > y;
        }
        (a, b) = (&a[16..], &b[16..]);
    }

    if a.len() == b.len()
        && let (Some(x), Some(y)) = (whole_a.last_chunk::<16>(), whole_b.last_chunk::<16>())
    {
        // Fewer than 16 bytes left of values of equal length: their last 16 bytes, of
        // which those before the rest are equal, decide
        return u128::from_be_bytes(*x) > u128::from_be_bytes(*y);
    }

    if let (Some(x), Some(y)) = (a.first_chunk::<8>(), b.first_chunk::<8>()) {
        let (x, y) = (u64::from_be_bytes(*x), u64::from_be_bytes(*y));
        if x != y {
            return x > y;
        }
        (a, b) = (&a[8..], &b[8..]);
    }

    // One of them has fewer than 8 bytes left, so if their padded keys are equal, the
    // shorter one is a prefix of the other
    let (x, y) = (prefix_key(a), prefix_key(b));
    x > y || (x == y && a.len() > b.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_keys_order_like_bytes() {
        let values: Vec<&[u8]> = vec![
            b"",
            b"\0",
            b"\0\0",
            b"a",
            b"a\0",
            b"ab",
            b"abcdefgh",
            b"abcdefgh\0",
            b"abcdefgi",
            b"\xff",
            b"\xff\xff\xff\xff\xff\xff\xff\xff\xff",
        ];

        for a in &values {
            for b in &values {
                let (ka, kb) = (prefix_key(a), prefix_key(b));
                if ka != kb {
                    assert_eq!(ka < kb, a < b, "{a:?} {b:?}");
                }
            }

            let mut head = [0u8; 8];
            let n = a.len().min(8);
            head[..n].copy_from_slice(&a[..n]);

            // Bytes past the value must not matter
            head[n..].fill(0xAB);

            assert_eq!(
                prefix_of_head(u64::from_le_bytes(head), a.len()),
                prefix_key(a)
            );
        }
    }

    #[test]
    fn fold_min_max_matches_iterator() {
        let signed: Vec<i64> = (0..131i64)
            .map(|i| i.wrapping_mul(-37_123_457).wrapping_add(19))
            .collect();
        for len in [0usize, 1, 7, 16, 64, 131] {
            let slice = &signed[..len];
            let got = fold_min_max(slice, |v| v, i64::MIN, i64::MAX);
            let want = slice
                .iter()
                .fold((i64::MAX, i64::MIN), |(lo, hi), &v| (lo.min(v), hi.max(v)));
            assert_eq!(got, want, "len={len}");
        }
        let wide: Vec<[u8; 4]> = (0..97u32)
            .map(|i| (i ^ 0xA5A5_5A5A).to_le_bytes())
            .collect();
        let got = fold_min_max(&wide, u32::from_le_bytes, u32::MIN, u32::MAX);
        let want = wide
            .iter()
            .map(|b| u32::from_le_bytes(*b))
            .fold((u32::MAX, u32::MIN), |(lo, hi), v| (lo.min(v), hi.max(v)));
        assert_eq!(got, want);
    }
}
