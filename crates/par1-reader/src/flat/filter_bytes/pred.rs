//! Predicate inspection, anchor extraction, bit-packing helpers, and zero-copy
//! retention heuristics for PLAIN byte-array evaluation.

use par1_format::errors::ParquetError;
use par1_ir::bit::BitChunks;
use par1_ir::bitmap::BitBufferBuilder;

use crate::filter::compile::{BytesPred, CmpPred};
use crate::filter::pattern::{CompiledLike, RarePair};

#[cold]
pub(in super::super) fn truncated(len: usize) -> ParquetError {
    ParquetError::eof_fmt(format_args!(
        "PLAIN byte array value past the end of a page of {len} bytes"
    ))
}

#[inline]
pub(super) fn is_dense_survival_pred(pred: &BytesPred, want_empty_opt: Option<bool>) -> bool {
    want_empty_opt.is_some()
        || matches!(
            pred,
            BytesPred::Cmp(CmpPred::NotEq(_) | CmpPred::NotIn(_) | CmpPred::Range { .. })
                | BytesPred::NotContains(_)
        )
}

#[derive(Clone, Copy)]
pub(in super::super) enum AnchorKind<'a> {
    StartsWith,
    EndsWith,
    Contains,
    Like(&'a CompiledLike),
}

pub(in super::super) struct AnchorSpec<'a> {
    pub(in super::super) needle: &'a [u8],
    pub(in super::super) pair: RarePair,
    pub(in super::super) negated: bool,
    pub(in super::super) kind: AnchorKind<'a>,
}

#[inline]
pub(in super::super) fn anchor_spec(
    pred: &BytesPred,
    include_affixes: bool,
) -> Option<AnchorSpec<'_>> {
    match pred {
        BytesPred::StartsWith(prefix) if include_affixes && !prefix.is_empty() => {
            Some(AnchorSpec {
                needle: prefix.as_ref(),
                pair: RarePair::from_needle(prefix.as_ref()),
                negated: false,
                kind: AnchorKind::StartsWith,
            })
        }
        BytesPred::EndsWith(suffix) if include_affixes && !suffix.is_empty() => Some(AnchorSpec {
            needle: suffix.as_ref(),
            pair: RarePair::from_needle(suffix.as_ref()),
            negated: false,
            kind: AnchorKind::EndsWith,
        }),
        BytesPred::Contains(c) if !include_affixes || !c.needle.is_empty() => Some(AnchorSpec {
            needle: &c.needle,
            pair: c.pair,
            negated: false,
            kind: AnchorKind::Contains,
        }),
        BytesPred::NotContains(c) if !include_affixes || !c.needle.is_empty() => Some(AnchorSpec {
            needle: &c.needle,
            pair: c.pair,
            negated: true,
            kind: AnchorKind::Contains,
        }),
        BytesPred::Like(like) => like
            .anchor()
            .filter(|a| !include_affixes || !a.needle.is_empty())
            .map(|a| AnchorSpec {
                needle: &a.needle,
                pair: a.pair,
                negated: like.negated,
                kind: AnchorKind::Like(like.as_ref()),
            }),
        _ => None,
    }
}

/// Counts set validity bits in `valid[start..start + len]`.
#[inline]
pub(super) fn count_valid_bits(valid: &[u8], start: usize, len: usize) -> usize {
    let chunks = BitChunks::new(valid, start, len);
    let mut total = 0usize;
    for word in chunks {
        total += word.count_ones() as usize;
    }
    total + chunks.remainder_bits().count_ones() as usize
}

/// Reads `bits` (`<= 64`) validity bits from `valid` starting at 64-bit aligned
/// `row_base`.
#[inline]
pub(super) fn load_valid_word64(valid: &[u8], row_base: usize, bits: usize) -> u64 {
    debug_assert_eq!(row_base % 64, 0);
    let byte_off = row_base / 8;
    let byte_len = bits.div_ceil(8);
    let mut buf = [0u8; 8];
    buf[..byte_len].copy_from_slice(&valid[byte_off..byte_off + byte_len]);
    let mask = u64::MAX >> (64 - bits);
    u64::from_le_bytes(buf) & mask
}

/// Batches output mask bits and zero-gaps into 64-bit words before appending
/// to [`BitBufferBuilder`].
pub(super) struct WordWriter<'a> {
    pub(super) out: &'a mut BitBufferBuilder,
    word: u64,
    bits: usize,
}

impl<'a> WordWriter<'a> {
    #[inline]
    pub(super) fn new(out: &'a mut BitBufferBuilder) -> Self {
        Self {
            out,
            word: 0,
            bits: 0,
        }
    }

    #[inline]
    pub(super) fn push_bit(&mut self, bit: bool) {
        self.word |= u64::from(bit) << self.bits;
        self.bits += 1;
        if self.bits == 64 {
            self.out.append_word(self.word, 64);
            self.word = 0;
            self.bits = 0;
        }
    }

    #[inline]
    pub(super) fn push_zeros(&mut self, mut n: usize) {
        if n == 0 {
            return;
        }
        let room = 64 - self.bits;
        if n < room {
            self.bits += n;
            return;
        }
        if self.bits > 0 {
            self.out.append_word(self.word, 64);
            self.word = 0;
            self.bits = 0;
            n -= room;
        }
        if n >= 64 {
            let bulk = n & !63;
            self.out.append_n(bulk, false);
            n -= bulk;
        }
        self.bits = n;
    }

    #[inline]
    pub(super) fn flush(&mut self) {
        if self.bits > 0 {
            self.out.append_word(self.word, self.bits);
            self.word = 0;
            self.bits = 0;
        }
    }
}

/// Whether a `PLAIN` `<> ''` zero-copy slice in [`super::FilterMode::Select`]
/// should mark its page buffer as kept so `finish_selected_ir` skips
/// compaction. Every non-empty string byte in `slice_bytes` survives `<> ''`
/// (only the `4 * k` length prefixes are non-payload), so `slice_bytes >= 8 * k`
/// guarantees at least 50% surviving payload bytes even when row survival is
/// moderate (such as `SearchPhrase <> ''`).
#[inline]
pub(super) fn keep_not_empty_zero_copy(
    want_empty: bool,
    slice_bytes: usize,
    k: usize,
    total_rows: usize,
    page_bytes: usize,
    shared_zero_copy: bool,
) -> bool {
    !want_empty
        && slice_bytes >= k.saturating_mul(8)
        && (shared_zero_copy
            || k.saturating_mul(4) >= total_rows
            || k >= 4096
            || slice_bytes.saturating_mul(4) >= page_bytes)
}
