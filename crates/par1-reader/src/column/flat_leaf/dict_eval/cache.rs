//! Dictionary filter evaluation modes, outcomes, and cached per-entry bitsets.

use std::collections::HashMap;
use std::sync::Arc;

use par1_format::page_header::EncodingCode;
use par1_format::types::Encoding;
use par1_ir::bit::BitChunks;
use par1_ir::column::{ColumnData as C, Offsets, Values};
use par1_ir::schema::DataType;
use par1_ir::{Bitmap, IrColumn};

use super::super::super::page::{DataHeader, DataKind, PageBuffer};

/// How a dictionary-filter evaluation interacts with value decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DictEvalMode {
    /// Only bypass whole 0-match dictionary-encoded pages without decompressing
    /// them; if any entry (or NULL) can match, fall back to row-level decoding.
    SkipOnly,
    /// Evaluate the predicate directly on dictionary keys without materializing
    /// column values (for exclusive filter-only columns).
    FilterOnly,
    /// Skip whole 0-match dictionary pages without decompressing them; on a
    /// matching dictionary page, evaluate the predicate on cloned level/index
    /// cursors and return [`DictFilterOutcome::Peeked`] without advancing the
    /// column cursor so only final surviving rows are gathered later.
    PeekMask,
    /// Skip whole 0-match dictionary pages without decompressing them; on a
    /// matching dictionary page, evaluate the predicate and gather only the
    /// surviving values in a single pass, returning [`DictFilterOutcome::Selected`].
    /// Downgrades to [`Self::PeekMask`] if the column decoder does not support
    /// fused dictionary selection.
    Select,
}

/// Outcome of attempting dictionary-level filter evaluation on the next rows.
pub(crate) enum DictFilterOutcome {
    /// Evaluated the predicate on the next `mask.len()` rows (advancing the
    /// reader cursor by `mask.len()`), without materializing a column array.
    Evaluated(Bitmap),
    /// Evaluated the predicate on the next `mask.len()` rows without advancing
    /// the reader cursor or materializing values; the caller leaves the column
    /// undecoded so only surviving rows are selectively gathered later.
    Peeked(Bitmap),
    /// Evaluated the predicate on the next `mask.len()` rows and gathered only
    /// the surviving values into `array` in a single pass (advancing the
    /// reader cursor by `mask.len()`).
    Selected { array: IrColumn, mask: Bitmap },
    /// Dictionary evaluation did not apply; zero rows were consumed and the
    /// caller should fall back to standard row-level evaluation.
    Fallback,
}

/// Cache key for pre-evaluated dictionary filter masks:
/// `(filter_id, target_type)` for static filters.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct DictFilterKey {
    /// Registration index of the filter.
    pub(crate) filter_id: usize,
    /// Target type of the decoded column.
    pub(crate) target_type: DataType,
}

/// Pre-evaluated predicate result over every entry of a column chunk's
/// dictionary page.
#[derive(Debug, Clone)]
pub(in super::super::super) struct DictFilterCache {
    /// Packed 64-bit bitset of matching dictionary entry indices.
    pub(super) mask: Vec<u64>,
    /// Number of dictionary entries matching the predicate.
    pub(super) match_count: usize,
    /// The sole matching dictionary index when `match_count == 1`.
    pub(super) single_hit: Option<u32>,
    /// Whether a NULL value satisfies the predicate.
    pub(super) null_matches: bool,
    /// Number of entries in the dictionary page.
    pub(super) dict_len: usize,
}

impl DictFilterCache {
    /// Bytes charged for one logical cache entry, including the key and Arc,
    /// the Arc allocation (value and two reference counts), and mask words.
    pub(super) fn entry_bytes(dict_len: usize) -> usize {
        size_of::<(DictFilterKey, Arc<Self>)>()
            .saturating_add(size_of::<Self>() + 2 * size_of::<usize>())
            .saturating_add(dict_len.div_ceil(64) * size_of::<u64>())
    }

    /// Builds a [`DictFilterCache`] directly from packed 64-bit match words
    /// (with unused trailing bits in the last word already cleared).
    pub(super) fn from_words(mask: Vec<u64>, dict_len: usize, null_matches: bool) -> Self {
        let mut match_count = 0usize;
        let mut single_hit: Option<u32> = None;
        for (word_idx, &word) in mask.iter().enumerate() {
            let ones = word.count_ones() as usize;
            if ones > 0 {
                if match_count == 0 && ones == 1 {
                    single_hit = u32::try_from(word_idx * 64 + word.trailing_zeros() as usize).ok();
                } else {
                    single_hit = None;
                }
                match_count += ones;
            }
        }
        if match_count != 1 {
            single_hit = None;
        }
        Self {
            mask,
            match_count,
            single_hit,
            null_matches,
            dict_len,
        }
    }

    /// Builds a [`DictFilterCache`] from a per-entry predicate bitmap.
    pub(super) fn from_mask(buf: &Bitmap, null_matches: bool) -> Self {
        let dict_len = buf.len();
        let mut mask = vec![0u64; dict_len.div_ceil(64)];
        let window = buf.mask();
        let chunks = BitChunks::new(window.bytes(), window.offset(), window.len());
        for (slot, word) in mask.iter_mut().zip(chunks.iter_padded()) {
            *slot = word;
        }
        Self::from_words(mask, dict_len, null_matches)
    }

    /// Returns whether dictionary entry `idx` (`idx < dict_len`) matched.
    #[inline(always)]
    pub(super) fn matches_key(&self, idx: u32) -> bool {
        let i = idx as usize;
        (self.mask[i / 64] >> (i % 64)) & 1 != 0
    }
}

/// Cached dictionary page state, decoded native column, and per-filter bitsets
/// for dictionary-level filter evaluation.
pub(in super::super::super) struct DictEvalState {
    /// Decompressed PLAIN body of the dictionary page kept only while
    /// `Dictionary::decoded` is still `None`, so `DictionaryCtx::get`
    /// takes it without re-decompressing and releases it immediately.
    pub(super) body: Option<PageBuffer>,
    /// Number of entries in the dictionary page.
    pub(super) len: usize,
    /// Lazily decoded dictionary values for non-raw filter pre-evaluation.
    pub(super) array: Option<IrColumn>,
    /// Bytes charged for the array, excluding any buffer backed by input.
    pub(super) array_bytes: usize,
    /// Extra allocation held by `body` but not by `array`.
    pub(super) body_bytes: usize,
    /// Cached masks for static filters.
    pub(super) cache: HashMap<DictFilterKey, Arc<DictFilterCache>>,
}

pub(super) fn retained_dictionary_bytes(column: &IrColumn, body: &PageBuffer) -> (usize, bool) {
    fn capacity<T>(values: &Values<T>) -> usize {
        match values {
            Values::Owned(v) => v.capacity() * size_of::<T>(),
            Values::Shared(v) => v.allocation_size(),
        }
    }
    let mut shares_body = false;
    let bytes = match column.data() {
        C::Null => 0,
        C::Boolean(v) | C::UInt8(v) | C::FixedSizeBinary { values: v, .. } => capacity(v),
        C::Int8(v) => capacity(v),
        C::Int16(v) => capacity(v),
        C::Int32(v) | C::YearMonth(v) => capacity(v),
        C::Int64(v) => capacity(v),
        C::UInt16(v) | C::Float16(v) => capacity(v),
        C::UInt32(v) => capacity(v),
        C::UInt64(v) => capacity(v),
        C::Float32(v) => capacity(v),
        C::Float64(v) => capacity(v),
        C::Decimal128(v) => capacity(v),
        C::Decimal256(v) => capacity(v),
        C::DayTime(v) => capacity(v),
        C::MonthDayNano(v) => capacity(v),
        C::Binary { offsets, values } => {
            capacity(values)
                + match offsets {
                    Offsets::I32(v) => capacity(v),
                    Offsets::I64(v) => capacity(v),
                }
        }
        C::View { views, buffers } => {
            let mut bytes = capacity(views) + buffers.capacity() * size_of::<Values<u8>>();
            for v in buffers {
                let data = v.bytes();
                if !data.is_empty() && data.as_ptr() == body.as_ptr() && data.len() == body.len() {
                    if !shares_body {
                        bytes = bytes.saturating_add(body.capacity());
                    }
                    shares_body = true;
                } else {
                    bytes = bytes.saturating_add(capacity(v));
                }
            }
            bytes
        }
        // Column decoders can only produce primitive dictionary values.
        _ => return (usize::MAX, false),
    };
    (bytes.saturating_add(size_of::<IrColumn>()), shares_body)
}

impl DictEvalState {
    pub(in super::super::super) fn take_body(&mut self) -> Option<(PageBuffer, usize)> {
        let body = self.body.take()?;
        self.body_bytes = 0;
        Some((body, self.len))
    }

    pub(super) fn bytes_with_next_entry(&self) -> usize {
        self.array_bytes
            .saturating_add(self.body_bytes)
            .saturating_add(
                self.cache
                    .len()
                    .saturating_add(1)
                    .saturating_mul(DictFilterCache::entry_bytes(self.len)),
            )
    }
}

#[inline]
pub(super) fn is_dict_encoding(code: EncodingCode) -> bool {
    matches!(
        code.known(),
        Some(Encoding::RLE_DICTIONARY | Encoding::PLAIN_DICTIONARY)
    )
}

/// Returns whether a dictionary-encoded data page has zero matching rows
/// (including nulls) and can be bypassed without decompressing or CRC checks.
pub(super) fn can_whole_page_skip(
    nullable: bool,
    header: &DataHeader,
    cache: &DictFilterCache,
) -> bool {
    if cache.match_count > 0 {
        return false;
    }
    if !cache.null_matches || !nullable {
        return true;
    }
    matches!(
        header.kind,
        DataKind::V2 {
            num_nulls: Some(0),
            num_values,
            ..
        } if num_values as usize == header.rows
    )
}
