//! Per-entry dictionary mask caching ([`DictMaskCache`], [`DictFilterState`])
//! and fused single-pass key-match + value-gather (`filter_select_dict_rows`)
//! shared between [`crate::value`] decoders and [`crate::flat::filter_dict`].

use std::collections::HashMap;
use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};
use par1_format::page_header::EncodingCode;
use par1_format::types::Encoding;
use par1_ir::bit::BitChunks;
use par1_ir::bitmap::BitBufferBuilder;
use par1_ir::schema::IrType;
use par1_ir::{Bitmap, IrColumn};
use par1_ir::{IrData, RawBuf};
use par1_kernel::bitops::{BitOps, BitOpsRunner, dispatch_bitops};
use par1_kernel::bitpack::{low_bits, unpack_max_in_stream};
use par1_kernel::dict::DictKeyPred;
use par1_kernel::levels::LevelDecoder;
use par1_kernel::rle::{HybridDecoder, Run};

use crate::page::{DataHeader, DataKind, PageBuffer};

use super::{Batch, reserve};

/// Chunk size for unpacking bit-packed dictionary keys into reusable scratch.
pub(crate) const DICT_KEY_CHUNK: usize = 256;

/// Cache key for pre-matched dictionary entry bitsets:
/// `(filter_id, target_type)` for static filters.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct DictCacheKey {
    /// Registration index of the filter.
    pub(crate) filter_id: usize,
    /// Target type of the decoded column.
    pub(crate) target_type: IrType,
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

    /// Builds a [`DictMaskCache`] directly from packed 64-bit match words
    /// (with unused trailing bits in the last word already cleared).
    pub(crate) fn from_words(mask: Vec<u64>, dict_len: usize, passes_null: bool) -> Self {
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
    pub(crate) fn from_mask(buf: &Bitmap, passes_null: bool) -> Self {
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
    /// Decompressed PLAIN body of the dictionary page kept only while
    /// `Dictionary::decoded` is still `None`, so `DictCtl::get`
    /// takes it without re-decompressing and releases it immediately.
    pub(crate) body: Option<PageBuffer>,
    /// Number of entries in the dictionary page.
    pub(crate) len: usize,
    /// Lazily decoded native dictionary values for non-raw filter matching.
    pub(crate) array: Option<IrColumn>,
    /// Bytes charged for `array`, excluding any buffer backed by input.
    pub(crate) array_bytes: usize,
    /// Extra allocation held by `body` but not by `array`.
    pub(crate) body_bytes: usize,
    /// Cached per-entry match bitsets for static filters.
    pub(crate) cache: HashMap<DictCacheKey, Arc<DictMaskCache>>,
}

pub(crate) fn retained_dictionary_bytes(column: &IrColumn, body: &PageBuffer) -> (usize, bool) {
    let mut shares_body = false;
    let bytes = if let Some((raw, _, _)) = column.data().as_fixed_raw() {
        raw.allocation_size()
    } else {
        match column.data() {
            IrData::Null => 0,
            IrData::Boolean(b) => b.allocation_size(),
            IrData::Binary(leaf) => {
                leaf.offsets().buffer().allocation_size() + leaf.values().allocation_size()
            }
            IrData::LargeBinary(leaf) => {
                leaf.offsets().buffer().allocation_size() + leaf.values().allocation_size()
            }
            IrData::Utf8(leaf) => {
                leaf.offsets().buffer().allocation_size() + leaf.values().allocation_size()
            }
            IrData::LargeUtf8(leaf) => {
                leaf.offsets().buffer().allocation_size() + leaf.values().allocation_size()
            }
            IrData::BinaryView(leaf) => {
                let buffers = leaf.buffers();
                let mut bytes =
                    leaf.views_buffer().allocation_size() + std::mem::size_of_val(buffers);
                for v in buffers {
                    let data = v.as_bytes();
                    if !data.is_empty()
                        && data.as_ptr() == body.as_ptr()
                        && data.len() == body.len()
                    {
                        if !shares_body {
                            bytes = bytes.saturating_add(body.capacity());
                        }
                        shares_body = true;
                    } else {
                        bytes = bytes.saturating_add(RawBuf::allocation_size(v));
                    }
                }
                bytes
            }
            IrData::Utf8View(leaf) => {
                let buffers = leaf.buffers();
                let mut bytes =
                    leaf.views_buffer().allocation_size() + std::mem::size_of_val(buffers);
                for v in buffers {
                    let data = v.as_bytes();
                    if !data.is_empty()
                        && data.as_ptr() == body.as_ptr()
                        && data.len() == body.len()
                    {
                        if !shares_body {
                            bytes = bytes.saturating_add(body.capacity());
                        }
                        shares_body = true;
                    } else {
                        bytes = bytes.saturating_add(RawBuf::allocation_size(v));
                    }
                }
                bytes
            }
            // Column decoders can only produce primitive dictionary values.
            _ => return (usize::MAX, false),
        }
    };
    (bytes.saturating_add(size_of::<IrColumn>()), shares_body)
}

impl DictFilterState {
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

/// Returns whether a dictionary-encoded data page has zero matching rows
/// (including nulls) and can be bypassed without decompressing or CRC checks.
pub(crate) fn can_whole_page_skip(
    nullable: bool,
    header: &DataHeader,
    cache: &DictMaskCache,
) -> bool {
    if cache.match_count > 0 {
        return false;
    }
    if !cache.passes_null || !nullable {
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

/// Appends `total_bits` bits from `words` to `out`, returning total set bits.
#[inline(always)]
fn append_mask_words(out: &mut BitBufferBuilder, words: &[u64], total_bits: usize) -> usize {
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
    ///
    /// # Safety
    ///
    /// `k as usize < self.len()`.
    unsafe fn get_unchecked(&self, k: u32) -> Self::Out;
}

impl<T: Copy + Default> DictLookup for [T] {
    type Out = T;

    #[inline(always)]
    fn len(&self) -> usize {
        <[T]>::len(self)
    }

    #[inline(always)]
    unsafe fn get_unchecked(&self, k: u32) -> T {
        // SAFETY: as the caller guarantees
        *unsafe { <[T]>::get_unchecked(self, k as usize) }
    }
}

/// Control block passed into [`super::ValueDecoder::select_matching_dict_page`]
/// for single-pass dictionary predicate evaluation + surviving-value gather.
pub(crate) struct DictSelectCtl<'a, 'l> {
    pub(crate) nullable: bool,
    pub(crate) levels: &'a mut LevelDecoder<'l>,
    pub(crate) rows: usize,
    pub(crate) cache: &'a DictMaskCache,
    pub(crate) scratch_validity: &'a mut BitBufferBuilder,
    pub(crate) scratch_keys: &'a mut Vec<u32>,
    pub(crate) out_mask: &'a mut BitBufferBuilder,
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
/// portable/BMI2 mixed-null drivers compile once across all element types.
trait DictSelectSink {
    /// # Safety
    /// `key as usize < dict_len`.
    unsafe fn push_repeated(&mut self, key: u32, count: usize) -> Result<()>;

    fn push_nulls(&mut self, count: usize) -> Result<()>;

    /// # Safety
    /// Every key in `keys` is `< dict_len`, and `total_hits` equals the number
    /// of set bits in the masked low `keys.len()` bits of `words`.
    unsafe fn gather_matched(
        &mut self,
        keys: &[u32],
        words: &[u64],
        total_hits: usize,
    ) -> Result<()>;

    /// # Safety
    /// Every key in `keys` is `< dict_len`, `keys.len() == v_word.count_ones()`,
    /// and `total_hits` equals the total emitted rows (matched valid + null).
    unsafe fn gather_mixed_nullable(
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
    unsafe fn push_repeated(&mut self, key: u32, count: usize) -> Result<()> {
        // SAFETY: caller verified `key < dict.len()`.
        let v = unsafe { self.dict.get_unchecked(key) };
        reserve(self.out, count)?;
        self.out.resize(self.out.len() + count, v);
        Ok(())
    }

    fn push_nulls(&mut self, count: usize) -> Result<()> {
        reserve(self.out, count)?;
        self.out.resize(self.out.len() + count, D::Out::default());
        Ok(())
    }

    unsafe fn gather_matched(
        &mut self,
        keys: &[u32],
        words: &[u64],
        total_hits: usize,
    ) -> Result<()> {
        reserve(self.out, total_hits)?;
        let start = self.out.len();
        let dst = &mut self.out.spare_capacity_mut()[..total_hits];
        let mut dst_pos = 0usize;
        let mut base = 0usize;
        let mut rem = keys.len();
        for &raw_w in words {
            let take = rem.min(64);
            let full = low_bits(take as u32);
            let w = raw_w & full;
            if w == full {
                for &k in &keys[base..base + take] {
                    // SAFETY: every key `< dict.len()` and `dst_pos < total_hits`.
                    unsafe {
                        dst.get_unchecked_mut(dst_pos)
                            .write(self.dict.get_unchecked(k));
                    }
                    dst_pos += 1;
                }
            } else {
                let mut bits = w;
                while bits != 0 {
                    let i = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    // SAFETY: `base + i < keys.len()`, key `< dict.len()`, and `dst_pos < total_hits`.
                    unsafe {
                        let k = *keys.get_unchecked(base + i);
                        dst.get_unchecked_mut(dst_pos)
                            .write(self.dict.get_unchecked(k));
                    }
                    dst_pos += 1;
                }
            }
            base += take;
            rem -= take;
        }
        debug_assert_eq!(dst_pos, total_hits);
        // SAFETY: every slot in `out.spare_capacity_mut()[..total_hits]` was initialized.
        unsafe { self.out.set_len(start + total_hits) };
        Ok(())
    }

    unsafe fn gather_mixed_nullable(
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
                    // SAFETY: caller verified every key `< dict.len()`.
                    self.out.push(unsafe { self.dict.get_unchecked(k) });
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
    indices: &mut HybridDecoder<'_>,
    dict_len: usize,
    count: usize,
    cache: &DictMaskCache,
    scratch_keys: &mut Vec<u32>,
    out_mask: &mut BitBufferBuilder,
    sink: &mut dyn DictSelectSink,
    batch: &mut Batch,
) -> Result<()> {
    debug_assert_eq!(cache.dict_len(), dict_len);
    let mut left = count;
    let bit_width = indices.bit_width();
    let pred = cache.as_key_pred();
    while left > 0 {
        let Some(run) = indices.next_run(left)? else {
            return Err(dict_stream_eof(count));
        };
        match run {
            Run::Rle { value, len } => {
                let matched = cache.check_key(value)?;
                out_mask.append_n(len, matched);
                if matched {
                    // SAFETY: `check_key` verified `value < dict_len`.
                    unsafe { sink.push_repeated(value, len)? };
                    batch.valid(len);
                }
                left -= len;
            }
            Run::BitPacked { data, offset, len } => {
                let mut pos = 0usize;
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
                        let mut words = [0u64; DICT_KEY_CHUNK.div_ceil(64)];
                        let n_words = pred.match_slice(scratch_keys, &mut words);
                        let hits = append_mask_words(out_mask, &words[..n_words], chunk);
                        if hits > 0 {
                            if let Some(needle) = cache.single_hit() {
                                // SAFETY: `needle` was derived from a set bit `< dict_len`.
                                unsafe { sink.push_repeated(needle, hits)? };
                            } else {
                                // SAFETY: `max_key < dict_len` was checked above.
                                unsafe {
                                    sink.gather_matched(scratch_keys, &words[..n_words], hits)?;
                                }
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
    indices: &mut HybridDecoder<'_>,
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

    struct SelectMatchingDictMixed<'a, 'b, 'c, 'd, 'e> {
        indices: &'a mut HybridDecoder<'b>,
        dict_len: usize,
        sink: &'a mut (dyn DictSelectSink + 'c),
        ctl: &'a mut DictSelectCtl<'d, 'e>,
        rem: usize,
    }

    impl BitOpsRunner for SelectMatchingDictMixed<'_, '_, '_, '_, '_> {
        type Output = Result<()>;

        #[inline(always)]
        fn run<B: BitOps>(self, ops: B) -> Self::Output {
            select_matching_dict_mixed_with(
                self.indices,
                self.dict_len,
                self.sink,
                self.ctl,
                self.rem,
                ops,
            )
        }
    }

    dispatch_bitops(SelectMatchingDictMixed {
        indices,
        dict_len,
        sink,
        ctl,
        rem,
    })
}

/// Single-pass dictionary filter + gather driver shared by `Fixed` and `Views`.
///
/// Evaluates `ctl.rows` rows against `ctl.cache`, appending the full row-level
/// predicate bitmap to `ctl.out_mask` and gathering ONLY the surviving values
/// into `out` and `ctl.batch`.
pub(super) fn filter_select_dict_rows<D: DictLookup + ?Sized>(
    indices: &mut HybridDecoder<'_>,
    dict: &D,
    out: &mut Vec<D::Out>,
    ctl: &mut DictSelectCtl<'_, '_>,
) -> Result<()> {
    let dict_len = dict.len();
    let mut sink = TypedDictSelectSink { dict, out };
    filter_select_dict_rows_erased(indices, dict_len, &mut sink, ctl)
}

/// Mixed-null loop of [`filter_select_dict_rows`], parameterized over [`BitOps`]
/// so hardware `pdep` inlines directly through [`dispatch_bitops`] without
/// per-word feature checks.
#[inline(always)]
fn select_matching_dict_mixed_with(
    indices: &mut HybridDecoder<'_>,
    dict_len: usize,
    sink: &mut dyn DictSelectSink,
    ctl: &mut DictSelectCtl<'_, '_>,
    rem: usize,
    ops: impl BitOps,
) -> Result<()> {
    let pred = ctl.cache.as_key_pred();
    let chunks = BitChunks::new(ctl.scratch_validity.as_slice(), 0, rem);
    for (v_word, width) in chunks.iter_sized() {
        let ones = v_word.count_ones() as usize;
        if ones == width {
            select_matching_dict_dense(
                indices,
                dict_len,
                width,
                ctl.cache,
                ctl.scratch_keys,
                ctl.out_mask,
                sink,
                ctl.batch,
            )?;
        } else if ones == 0 {
            ctl.out_mask.append_n(width, ctl.cache.passes_null());
            if ctl.cache.passes_null() {
                sink.push_nulls(width)?;
                ctl.batch.null(width);
            }
        } else {
            ctl.scratch_keys.clear();
            indices.decode_checked(ones, dict_len as u32, ctl.scratch_keys)?;
            let mut dense_match = 0u64;
            pred.match_slice(ctl.scratch_keys, std::slice::from_mut(&mut dense_match));
            let mut row_match = ops.pdep_u64(dense_match, v_word);
            if !ctl.cache.passes_null {
                ctl.out_mask.append_word(row_match, width);
                let hits = dense_match.count_ones() as usize;
                if hits > 0 {
                    // SAFETY: `decode_checked` verified every key `< dict_len`,
                    // and `dense_match` has zero bits at `>= ones == scratch_keys.len()`.
                    unsafe {
                        sink.gather_matched(ctl.scratch_keys, &[dense_match], hits)?;
                    }
                    ctl.batch.valid(hits);
                }
            } else {
                let null_bits = (!v_word) & low_bits(width as u32);
                row_match |= null_bits;
                ctl.out_mask.append_word(row_match, width);
                let total_hits = row_match.count_ones() as usize;
                // SAFETY: `decode_checked` verified every key `< dict_len`.
                let valid_out_word = unsafe {
                    sink.gather_mixed_nullable(
                        ctl.scratch_keys,
                        v_word,
                        dense_match,
                        width,
                        total_hits,
                    )?
                };
                ctl.batch.append_word(valid_out_word, total_hits);
            }
        }
    }
    Ok(())
}
