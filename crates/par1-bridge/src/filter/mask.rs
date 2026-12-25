//! SQL truth values for a batch of rows.
//!
//! A comparison against a null score has an unknown result. Negating that
//! comparison still gives unknown, while combining it with a true condition
//! using `OR` gives true.
//!
//! [`TruthMask`] tracks which rows are true and which have a known result.
//! Only [`TruthMask::into_selection`] turns the final result into a row
//! selection, keeping true rows and dropping both false and unknown rows.

use par1_ir::bit::BitChunks;
use par1_ir::{BitBuf, BitBuilder, BitSlice};

/// The truth value of a predicate for each row in a batch.
///
/// A set bit in `val` means true. A clear bit means false when the row is
/// known and unknown otherwise. Every true row must be known, so
/// `val & !known == 0`. A missing `known` bitmap means all rows are known.
///
/// This representation lets [`Self::into_selection`] return `val` directly
/// once the enclosing logical operations have finished.
pub(super) struct TruthMask {
    val: BitBuf,
    known: Option<BitBuf>,
}

impl TruthMask {
    pub(super) const fn new(val: BitBuf, known: Option<BitBuf>) -> Self {
        Self { val, known }
    }

    pub(super) fn constant(len: usize, value: bool) -> Self {
        let mut b = BitBuilder::new(len);
        b.append_n(len, value);
        Self {
            val: b.finish_bit_buf(),
            known: None,
        }
    }

    pub(super) fn not(self) -> Self {
        let len = self.val.len();
        let val = match &self.known {
            None => map_words_1(len, self.val.mask(), |v| !v),
            Some(k) => map_words_2(len, self.val.mask(), k.mask(), |v, kw| !v & kw),
        };
        Self {
            val,
            known: self.known,
        }
    }

    pub(super) fn and(&self, rhs: &Self) -> Self {
        let len = self.val.len();
        let val = bit_and(self.val.mask(), rhs.val.mask());
        let known = match (&self.known, &rhs.known) {
            (None, None) => None,
            // `ak | !bv | (ak & !av)` reduces by absorption to `ak | !bv`.
            (Some(ak), None) => Some(map_words_2(len, ak.mask(), rhs.val.mask(), |ak, bv| {
                ak | !bv
            })),
            (None, Some(bk)) => Some(map_words_2(len, bk.mask(), self.val.mask(), |bk, av| {
                bk | !av
            })),
            (Some(ak), Some(bk)) => Some(map_words_4(
                len,
                ak.mask(),
                self.val.mask(),
                bk.mask(),
                rhs.val.mask(),
                |ak, av, bk, bv| (ak & bk) | (ak & !av) | (bk & !bv),
            )),
        };
        Self { val, known }
    }

    pub(super) fn or(&self, rhs: &Self) -> Self {
        let len = self.val.len();
        let val = map_words_2(len, self.val.mask(), rhs.val.mask(), |a, b| a | b);
        let known = match (&self.known, &rhs.known) {
            (None, None) => None,
            // Under invariant `val => known`, `ak | av | bv` reduces to `ak | bv`.
            (Some(ak), None) => Some(map_words_2(len, ak.mask(), rhs.val.mask(), |ak, bv| {
                ak | bv
            })),
            (None, Some(bk)) => Some(map_words_2(len, bk.mask(), self.val.mask(), |bk, av| {
                bk | av
            })),
            (Some(ak), Some(bk)) => Some(map_words_4(
                len,
                ak.mask(),
                self.val.mask(),
                bk.mask(),
                rhs.val.mask(),
                |ak, av, bk, bv| (ak & bk) | av | bv,
            )),
        };
        Self { val, known }
    }

    /// Collapses three-valued truth into a row-selection bitmap where only
    /// `TRUE` rows survive (`FALSE` and `UNKNOWN` both map to `false`).
    pub(super) fn into_selection(self) -> BitBuf {
        self.val
    }
}

pub(super) fn bit_and(a: BitSlice<'_>, b: BitSlice<'_>) -> BitBuf {
    map_words_2(a.len(), a, b, |x, y| x & y)
}

fn words_of(mask: BitSlice<'_>) -> impl Iterator<Item = u64> + '_ {
    let chunks = BitChunks::new(mask.bytes(), mask.offset(), mask.len());
    chunks
        .iter()
        .chain(std::iter::once(chunks.remainder_bits()))
}

fn pack_words(len: usize, words: impl Iterator<Item = u64>) -> BitBuf {
    let mut builder = BitBuilder::new(len);
    for (start, word) in (0..len).step_by(64).zip(words) {
        builder.append_word(word, 64.min(len - start));
    }
    builder.finish_bit_buf()
}

fn map_words_1(len: usize, a: BitSlice<'_>, f: impl Fn(u64) -> u64) -> BitBuf {
    pack_words(len, words_of(a).map(f))
}

fn map_words_2(
    len: usize,
    a: BitSlice<'_>,
    b: BitSlice<'_>,
    f: impl Fn(u64, u64) -> u64,
) -> BitBuf {
    pack_words(len, words_of(a).zip(words_of(b)).map(|(x, y)| f(x, y)))
}

fn map_words_4(
    len: usize,
    a: BitSlice<'_>,
    b: BitSlice<'_>,
    c: BitSlice<'_>,
    d: BitSlice<'_>,
    f: impl Fn(u64, u64, u64, u64) -> u64,
) -> BitBuf {
    pack_words(
        len,
        words_of(a)
            .zip(words_of(b))
            .zip(words_of(c).zip(words_of(d)))
            .map(|((w, x), (y, z))| f(w, x, y, z)),
    )
}
