//! Per-entry dictionary mask caching ([`DictMaskCache`], [`DictFilterState`])
//! and fused single-pass key-match + value-gather (`filter_select_dict_rows`)
//! shared between [`crate::value`] decoders and [`crate::page_filter`].

use std::collections::HashMap;
use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};
use par1_format::page_header::EncodingCode;
use par1_format::types::Encoding;
use par1_ir::bitmap::BitBuilder;
use par1_ir::schema::IrType;
use par1_ir::{BitBuf, IrColumn};
use par1_kernel::bitpack::{low_bits, unpack_max_in_stream};
use par1_kernel::dict::{DictKeyPred, match_bitpacked_keys, match_dict_runs_all};
use par1_kernel::levels::BoundLevel;
use par1_kernel::rle::{BoundHybrid, Run};

use crate::page::PageBuffer;
use crate::selection::{NullableFilterOp, NullableWord, for_each_nullable_filter_chunk};

use super::{Batch, reserve};

/// Chunk size for unpacking bit-packed dictionary keys into reusable scratch.
pub(crate) const DICT_KEY_CHUNK: usize = 256;

/// Cache key for pre-matched dictionary entry bitsets.
///
/// A static predicate or column hook always uses generation `0`. A dynamic
/// filter uses the generation of the snapshot whose predicate built the
/// mask, so a mask is never reused once that filter moves to another
/// generation. Distinct predicates within one compound filter (prefilters,
/// conjunction terms, or expression leaves) use distinct `sub_id`s so they
/// never collide or evict each other.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct DictCacheKey {
    /// Registration index of the filter.
    pub(crate) filter_id: usize,
    /// Sub-predicate index within a compound filter (`0` for standalone
    /// filters; distinct per conjunction term, prefilter, or expression leaf).
    pub(crate) sub_id: usize,
    /// Target type of the decoded column.
    pub(crate) target_type: IrType,
    /// [`PredicateSnapshot::generation`](crate::filter::PredicateSnapshot::generation)
    /// of a dynamic filter; `0` for every other filter.
    pub(crate) generation: u64,
}

impl DictCacheKey {
    /// Whether `other` names the same filter, sub-predicate, and target type
    /// as `self` at a different generation.
    fn is_superseded_by(&self, other: &Self) -> bool {
        self.filter_id == other.filter_id
            && self.sub_id == other.sub_id
            && self.target_type == other.target_type
            && self.generation != other.generation
    }
}

/// Pre-matched bitset over every entry of a column chunk's dictionary page.
#[derive(Debug, Clone)]
pub(crate) struct DictMaskCache {
    mask: Vec<u64>,
    match_count: usize,
    single_hit: Option<u32>,
    passes_null: bool,
    dict_len: usize,
}

impl DictMaskCache {
    /// Bytes charged for one logical cache entry, including the key and Arc,
    /// the Arc allocation (value and two reference counts), and mask words.
    pub(crate) fn entry_bytes(dict_len: usize) -> usize {
        size_of::<(DictCacheKey, Arc<Self>)>()
            .saturating_add(size_of::<Self>() + 2 * size_of::<usize>())
            .saturating_add(dict_len.div_ceil(64) * size_of::<u64>())
    }

    /// Builds a [`DictMaskCache`] directly from packed 64-bit match words,
    /// truncating excess words and clearing unused trailing bits past
    /// `dict_len`.
    pub(crate) fn from_words(mut mask: Vec<u64>, dict_len: usize, passes_null: bool) -> Self {
        mask.truncate(dict_len.div_ceil(64));
        let rem = dict_len % 64;
        if rem != 0
            && let Some(last) = mask.last_mut()
        {
            *last &= low_bits(rem as u32);
        }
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
            passes_null,
            dict_len,
        }
    }

    /// Builds a [`DictMaskCache`] from a per-entry match bitmap.
    pub(crate) fn from_mask(buf: &BitBuf, passes_null: bool) -> Self {
        let dict_len = buf.len();
        let mut mask = vec![0u64; dict_len.div_ceil(64)];
        for (slot, word) in mask.iter_mut().zip(buf.mask().bit_chunks().iter_padded()) {
            *slot = word;
        }
        Self::from_words(mask, dict_len, passes_null)
    }

    /// Number of entries in the dictionary page.
    #[inline(always)]
    pub(crate) fn dict_len(&self) -> usize {
        self.dict_len
    }

    /// Number of dictionary entries matching the predicate.
    #[inline(always)]
    pub(crate) fn match_count(&self) -> usize {
        self.match_count
    }

    /// Sole matching dictionary index when `match_count() == 1`.
    #[inline(always)]
    pub(crate) fn single_hit(&self) -> Option<u32> {
        self.single_hit
    }

    /// Whether a logically NULL value passes the filter.
    #[inline(always)]
    pub(crate) fn passes_null(&self) -> bool {
        self.passes_null
    }

    /// Packed 64-bit bitset words of matching dictionary entries.
    #[cfg(test)]
    pub(crate) fn mask_words(&self) -> &[u64] {
        &self.mask
    }

    /// Borrows this cache as a compact kernel key predicate.
    #[inline(always)]
    pub(crate) fn as_key_pred(&self) -> DictKeyPred<'_> {
        if self.match_count == 0 {
            DictKeyPred::None
        } else if let Some(needle) = self.single_hit {
            DictKeyPred::Single(needle)
        } else if self.dict_len <= 16 {
            DictKeyPred::Small16(self.mask[0] as u16)
        } else if self.dict_len <= 64 {
            DictKeyPred::Small64(self.mask[0])
        } else {
            DictKeyPred::Wide(&self.mask)
        }
    }

    /// Validates `key < self.dict_len()` and returns whether it matched.
    #[inline(always)]
    pub(crate) fn check_key(&self, key: u32) -> Result<bool> {
        if key as usize >= self.dict_len {
            return Err(dict_index_oob(key, self.dict_len));
        }
        Ok(self.as_key_pred().matches(key))
    }

    /// Returns whether dictionary entry `idx` (`idx < dict_len`) matched.
    #[cfg(test)]
    #[inline(always)]
    pub(crate) fn matches_key(&self, idx: u32) -> bool {
        let i = idx as usize;
        (self.mask[i / 64] >> (i % 64)) & 1 != 0
    }
}

/// Chunk-level dictionary filter cache attached to `Dictionary`.
pub(crate) struct DictFilterState {
    /// Decompressed PLAIN body of the dictionary page kept only while the
    /// owning [`Dictionary`](super::Dictionary) has not materialized its
    /// decoded cache, so `DictCtl::get` takes it without re-decompressing and
    /// releases it immediately.
    pub(crate) body: Option<PageBuffer>,
    /// Number of entries in the dictionary page.
    pub(crate) len: usize,
    /// Lazily decoded native dictionary values for non-raw filter matching.
    pub(crate) array: Option<IrColumn>,
    /// Bytes charged for `array`, excluding any buffer backed by input.
    pub(crate) array_bytes: usize,
    /// Extra allocation held by `body` but not by `array`.
    pub(crate) body_bytes: usize,
    /// Cached per-entry match bitsets, at most one generation per filter.
    pub(crate) cache: HashMap<DictCacheKey, Arc<DictMaskCache>>,
}

impl DictFilterState {
    /// Drops the masks that `key`'s filter cached at other generations.
    ///
    /// Generations of a dynamic filter only move forward, so an older mask is
    /// never looked up again; dropping it keeps a frequently tightening
    /// filter from filling the dictionary filter budget with dead entries.
    pub(crate) fn evict_superseded(&mut self, key: &DictCacheKey) {
        self.cache.retain(|cached, _| !cached.is_superseded_by(key));
    }

    pub(crate) fn take_body(&mut self) -> Option<(PageBuffer, usize)> {
        let body = self.body.take()?;
        self.body_bytes = 0;
        Some((body, self.len))
    }

    pub(crate) fn projected_bytes_with_array(
        &self,
        array_bytes: usize,
        body_bytes: usize,
    ) -> usize {
        array_bytes.saturating_add(body_bytes).saturating_add(
            self.cache
                .len()
                .saturating_add(1)
                .saturating_mul(DictMaskCache::entry_bytes(self.len)),
        )
    }

    pub(crate) fn bytes_with_next_entry(&self) -> usize {
        self.projected_bytes_with_array(self.array_bytes, self.body_bytes)
    }
}

#[inline]
pub(crate) fn is_dict_encoding(code: EncodingCode) -> bool {
    matches!(
        code.known(),
        Some(Encoding::RLE_DICTIONARY | Encoding::PLAIN_DICTIONARY)
    )
}

/// Appends `total_bits` bits from `words` to `out`, returning total set bits.
#[inline(always)]
fn append_mask_words(out: &mut BitBuilder, words: &[u64], total_bits: usize) -> usize {
    let mut rem = total_bits;
    let mut hits = 0usize;
    for &raw_w in words {
        let take = rem.min(64);
        let w = raw_w & low_bits(take as u32);
        out.append_word(w, take);
        hits += w.count_ones() as usize;
        rem -= take;
    }
    hits
}

/// Dictionary table lookup used by [`filter_select_dict_rows`].
pub(super) trait DictLookup {
    type Out: Copy + Default;

    fn len(&self) -> usize;

    /// Returns dictionary entry `k`.
    fn get(&self, k: u32) -> Self::Out;
}

impl<T: Copy + Default> DictLookup for [T] {
    type Out = T;

    #[inline(always)]
    fn len(&self) -> usize {
        <[T]>::len(self)
    }

    #[inline(always)]
    fn get(&self, k: u32) -> T {
        self[k as usize]
    }
}

/// Control block passed into [`super::ValueDecoder::select_matching_dict_page`]
/// for single-pass dictionary predicate evaluation + surviving-value gather.
pub(crate) struct DictSelectCtl<'a, 'l> {
    pub(crate) nullable: bool,
    pub(crate) levels: &'a mut BoundLevel<'l>,
    pub(crate) rows: usize,
    pub(crate) cache: &'a DictMaskCache,
    pub(crate) scratch_validity: &'a mut BitBuilder,
    pub(crate) scratch_keys: &'a mut Vec<u32>,
    pub(crate) out_mask: &'a mut BitBuilder,
    pub(crate) batch: &'a mut Batch,
}

#[cold]
#[inline(never)]
pub(crate) fn dict_stream_eof(count: usize) -> ParquetError {
    ParquetError::eof_fmt(format_args!(
        "dictionary index stream ends before {count} values"
    ))
}

#[cold]
#[inline(never)]
fn dict_index_oob(key: u32, dict_len: usize) -> ParquetError {
    ParquetError::general_fmt(format_args!(
        "dictionary index {key} out of bounds for dictionary of length {dict_len}"
    ))
}

/// Per-chunk dictionary value sink so [`select_matching_dict_dense`] and the
/// mixed-null selection loop compile once across all element types.
pub(super) trait DictSelectSink {
    fn push_repeated(&mut self, key: u32, count: usize) -> Result<()>;

    fn push_nulls(&mut self, count: usize) -> Result<()>;

    fn gather_matched(&mut self, keys: &[u32], words: &[u64], total_hits: usize) -> Result<()>;

    fn gather_mixed_nullable(
        &mut self,
        keys: &[u32],
        v_word: u64,
        dense_match: u64,
        width: usize,
        total_hits: usize,
    ) -> Result<u64>;
}

struct TypedDictSelectSink<'a, D: DictLookup + ?Sized> {
    dict: &'a D,
    out: &'a mut Vec<D::Out>,
}

impl<D: DictLookup + ?Sized> DictSelectSink for TypedDictSelectSink<'_, D> {
    fn push_repeated(&mut self, key: u32, count: usize) -> Result<()> {
        let v = self.dict.get(key);
        reserve(self.out, count)?;
        self.out.resize(self.out.len() + count, v);
        Ok(())
    }

    fn push_nulls(&mut self, count: usize) -> Result<()> {
        reserve(self.out, count)?;
        self.out.resize(self.out.len() + count, D::Out::default());
        Ok(())
    }

    fn gather_matched(&mut self, keys: &[u32], words: &[u64], total_hits: usize) -> Result<()> {
        reserve(self.out, total_hits)?;
        let start = self.out.len();
        let mut base = 0usize;
        let mut rem = keys.len();
        for &raw_w in words {
            let take = rem.min(64);
            let full = low_bits(take as u32);
            let w = raw_w & full;
            let chunk = &keys[base..base + take];
            if w == full {
                self.out.extend(chunk.iter().map(|&k| self.dict.get(k)));
            } else {
                let mut bits = w;
                while bits != 0 {
                    let i = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    self.out.push(self.dict.get(chunk[i]));
                }
            }
            base += take;
            rem -= take;
        }
        debug_assert_eq!(self.out.len() - start, total_hits);
        Ok(())
    }

    fn gather_mixed_nullable(
        &mut self,
        keys: &[u32],
        v_word: u64,
        dense_match: u64,
        width: usize,
        total_hits: usize,
    ) -> Result<u64> {
        reserve(self.out, total_hits)?;
        let mut d_idx = 0usize;
        let mut valid_out_word = 0u64;
        let mut out_pos = 0usize;
        for row in 0..width {
            if (v_word >> row) & 1 != 0 {
                if (dense_match >> d_idx) & 1 != 0 {
                    let k = keys[d_idx];
                    self.out.push(self.dict.get(k));
                    valid_out_word |= 1u64 << out_pos;
                    out_pos += 1;
                }
                d_idx += 1;
            } else {
                self.out.push(D::Out::default());
                out_pos += 1;
            }
        }
        debug_assert_eq!(d_idx, keys.len());
        debug_assert_eq!(out_pos, total_hits);
        Ok(valid_out_word)
    }
}

/// Evaluates `count` non-null dictionary indices against `cache` and gathers
/// only the matching entries through `sink` into `batch` in one pass.
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "internal helper reusing caller scratch buffers"
)]
fn select_matching_dict_dense(
    indices: &mut BoundHybrid<'_>,
    dict_len: usize,
    count: usize,
    cache: &DictMaskCache,
    scratch_keys: &mut Vec<u32>,
    out_mask: &mut BitBuilder,
    sink: &mut dyn DictSelectSink,
    batch: &mut Batch,
) -> Result<()> {
    debug_assert_eq!(cache.dict_len(), dict_len);
    let bit_width = indices.bit_width();
    let pred = cache.as_key_pred();
    let single_hit = cache.single_hit();
    let no_gather = cache.match_count() == 0 || single_hit.is_some();
    if no_gather && (1..=8).contains(&bit_width) {
        let hits = match_dict_runs_all(
            indices,
            count,
            dict_len,
            pred,
            single_hit.is_some(),
            out_mask,
        )?
        .ok_or_else(|| dict_stream_eof(count))?;
        if hits > 0
            && let Some(needle) = single_hit
        {
            sink.push_repeated(needle, hits)?;
            batch.valid(hits);
        }
        return Ok(());
    }
    let mut words = [0u64; DICT_KEY_CHUNK.div_ceil(64)];
    let mut left = count;
    while left > 0 {
        let Some(run) = indices.next_run(left)? else {
            return Err(dict_stream_eof(count));
        };
        match run {
            Run::Rle { value, len } => {
                let matched = cache.check_key(value)?;
                out_mask.append_n(len, matched);
                if matched {
                    sink.push_repeated(value, len)?;
                    batch.valid(len);
                }
                left -= len;
            }
            Run::BitPacked { data, offset, len } => {
                let mut pos = 0usize;
                if no_gather && bit_width > 0 {
                    let mut run_hits = 0usize;
                    while pos < len {
                        let chunk = (len - pos).min(DICT_KEY_CHUNK);
                        let n_words = chunk.div_ceil(64);
                        match_bitpacked_keys(
                            bit_width,
                            data,
                            offset + pos,
                            chunk,
                            dict_len,
                            pred,
                            &mut words[..n_words],
                        )?;
                        if cache.match_count() == 0 {
                            out_mask.append_n(chunk, false);
                        } else {
                            run_hits += append_mask_words(out_mask, &words[..n_words], chunk);
                        }
                        pos += chunk;
                    }
                    if run_hits > 0
                        && let Some(needle) = single_hit
                    {
                        sink.push_repeated(needle, run_hits)?;
                        batch.valid(run_hits);
                    }
                    left -= len;
                    continue;
                }
                while pos < len {
                    let chunk = (len - pos).min(DICT_KEY_CHUNK);
                    scratch_keys.clear();
                    let max_key =
                        unpack_max_in_stream(bit_width, data, offset + pos, chunk, scratch_keys)?;
                    if max_key as usize >= dict_len {
                        return Err(dict_index_oob(max_key, dict_len));
                    }
                    if cache.match_count() == 0 {
                        out_mask.append_n(chunk, false);
                    } else {
                        let n_words = pred.match_slice(scratch_keys, &mut words);
                        let hits = append_mask_words(out_mask, &words[..n_words], chunk);
                        if hits > 0 {
                            if let Some(needle) = single_hit {
                                sink.push_repeated(needle, hits)?;
                            } else {
                                sink.gather_matched(scratch_keys, &words[..n_words], hits)?;
                            }
                            batch.valid(hits);
                        }
                    }
                    pos += chunk;
                }
                left -= len;
            }
        }
    }
    Ok(())
}

#[inline(never)]
fn filter_select_dict_rows_erased(
    indices: &mut BoundHybrid<'_>,
    dict_len: usize,
    sink: &mut dyn DictSelectSink,
    ctl: &mut DictSelectCtl<'_, '_>,
) -> Result<()> {
    debug_assert_eq!(ctl.cache.dict_len, dict_len);
    if !ctl.nullable {
        return select_matching_dict_dense(
            indices,
            dict_len,
            ctl.rows,
            ctl.cache,
            ctl.scratch_keys,
            ctl.out_mask,
            sink,
            ctl.batch,
        );
    }

    let m = ctl.levels.skip_max_runs(ctl.rows)?;
    if m > 0 {
        select_matching_dict_dense(
            indices,
            dict_len,
            m,
            ctl.cache,
            ctl.scratch_keys,
            ctl.out_mask,
            sink,
            ctl.batch,
        )?;
    }
    let rem = ctl.rows - m;
    if rem == 0 {
        return Ok(());
    }

    ctl.scratch_validity.truncate(0);
    let nulls = ctl.levels.decode_validity(rem, ctl.scratch_validity)?;
    let valid = rem - nulls;
    if nulls == 0 {
        return select_matching_dict_dense(
            indices,
            dict_len,
            rem,
            ctl.cache,
            ctl.scratch_keys,
            ctl.out_mask,
            sink,
            ctl.batch,
        );
    }
    if valid == 0 {
        ctl.out_mask.append_n(rem, ctl.cache.passes_null);
        if ctl.cache.passes_null {
            sink.push_nulls(rem)?;
            ctl.batch.null(rem);
        }
        return Ok(());
    }

    struct DictFilterOp<'a, 'b> {
        indices: &'a mut BoundHybrid<'b>,
        dict_len: usize,
        cache: &'a DictMaskCache,
        pred: DictKeyPred<'a>,
        passes_null: bool,
        sink: &'a mut dyn DictSelectSink,
        scratch_keys: &'a mut Vec<u32>,
        out_mask: &'a mut BitBuilder,
        batch: &'a mut Batch,
    }

    impl NullableFilterOp for DictFilterOp<'_, '_> {
        #[inline(always)]
        fn match_dense(&mut self, w: NullableWord) -> Result<u64> {
            if w.valid_count == w.width {
                select_matching_dict_dense(
                    self.indices,
                    self.dict_len,
                    w.width,
                    self.cache,
                    self.scratch_keys,
                    self.out_mask,
                    self.sink,
                    self.batch,
                )?;
                Ok(0)
            } else if w.valid_count == 0 {
                self.out_mask.append_n(w.width, self.passes_null);
                if self.passes_null {
                    self.sink.push_nulls(w.width)?;
                    self.batch.null(w.width);
                }
                Ok(0)
            } else {
                self.scratch_keys.clear();
                self.indices.decode_checked(
                    w.valid_count,
                    self.dict_len as u32,
                    self.scratch_keys,
                )?;
                let mut dense_match = 0u64;
                self.pred
                    .match_slice(self.scratch_keys, std::slice::from_mut(&mut dense_match));
                Ok(dense_match)
            }
        }

        #[inline(always)]
        fn emit_row(&mut self, w: NullableWord, dense_match: u64, row_hit: u64) -> Result<()> {
            if w.valid_count == w.width || w.valid_count == 0 {
                return Ok(());
            }
            self.out_mask.append_word(row_hit, w.width);
            if !self.passes_null {
                let hits = dense_match.count_ones() as usize;
                if hits > 0 {
                    self.sink
                        .gather_matched(self.scratch_keys, &[dense_match], hits)?;
                    self.batch.valid(hits);
                }
            } else {
                let total_hits = row_hit.count_ones() as usize;
                let valid_out_word = self.sink.gather_mixed_nullable(
                    self.scratch_keys,
                    w.valid_word,
                    dense_match,
                    w.width,
                    total_hits,
                )?;
                self.batch.append_word(valid_out_word, total_hits);
            }
            Ok(())
        }
    }

    let cache = ctl.cache;
    let pred = cache.as_key_pred();
    let passes_null = cache.passes_null();
    let valid_bytes = ctl.scratch_validity.as_slice();
    let mut op = DictFilterOp {
        indices,
        dict_len,
        cache,
        pred,
        passes_null,
        sink,
        scratch_keys: &mut *ctl.scratch_keys,
        out_mask: &mut *ctl.out_mask,
        batch: &mut *ctl.batch,
    };
    for_each_nullable_filter_chunk(valid_bytes, rem, None, passes_null, &mut op)
}

/// Single-pass dictionary filter + gather driver emitting surviving entries
/// through a custom [`DictSelectSink`] without exposing raw output buffers.
pub(super) fn filter_select_dict_rows_with_sink(
    indices: &mut BoundHybrid<'_>,
    dict_len: usize,
    sink: &mut dyn DictSelectSink,
    ctl: &mut DictSelectCtl<'_, '_>,
) -> Result<()> {
    filter_select_dict_rows_erased(indices, dict_len, sink, ctl)
}

/// Single-pass dictionary filter + gather driver for slice-backed dictionaries
/// (used by `Fixed`).
///
/// Evaluates `ctl.rows` rows against `ctl.cache`, appending the full row-level
/// predicate bitmap to `ctl.out_mask` and gathering ONLY the surviving values
/// into `out` and `ctl.batch`.
pub(super) fn filter_select_dict_rows<D: DictLookup + ?Sized>(
    indices: &mut BoundHybrid<'_>,
    dict: &D,
    out: &mut Vec<D::Out>,
    ctl: &mut DictSelectCtl<'_, '_>,
) -> Result<()> {
    let dict_len = dict.len();
    let mut sink = TypedDictSelectSink { dict, out };
    filter_select_dict_rows_erased(indices, dict_len, &mut sink, ctl)
}
