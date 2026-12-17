//! Byte-array dictionary interner whose arena is the PLAIN-encoded dictionary page.

use super::hash::{
    SHORT_LEN, Seed, hash_bytes, hash_head_tail, hash_long, hash_short, short_words,
    short_words_unchecked, view_inline_words,
};
use super::prefetch;
use crate::dispatch::{CpuToken, KernelRunner};
use crate::plain::bytes::{Pairs, Spans, ViewSlices, Window, check_offsets, check_pairs};
use par1_format::errors::{ParquetError, Result};
use par1_ir::Offset;

/// Values are hashed in blocks of this many, then probed.
const BLOCK: usize = 256;

/// Values up to this many bytes are stored in the slot.
const INLINE_LEN: usize = 8;

/// Class bits (low 4 bits of a tag) of a value stored in the page; inline values use
/// `len + 1`, and 0 marks an empty slot.
const LONG_CLASS: u32 = 15;

const LANES: usize = 4;

/// Tables larger than this are prefetched from, as they likely miss the cache: on
/// x86_64, whose L2 holds less and streamed input evicts it, from a smaller size.
const PREFETCH_TABLE_BYTES: usize = if cfg!(target_arch = "x86_64") {
    128 << 10
} else {
    1 << 20
};

/// Long values are hashed in full once more than this many lookups, plus one in eight
/// slow-path lookups, matched a tag but not the value. Tags of distinct values match
/// for a few percent of lookups in large tables, while values whose partial hashes
/// collide all land in one chain and match each other's tags on every lookup.
const MIN_FALSE_MATCHES: usize = 1024;

/// Tables and pages larger than this together are prefetched from by
/// [`ByteDictionary::mid_block`].
const MID_PREFETCH_BYTES: usize = 256 << 10;

/// Tables with at least this many buckets per value are [`ByteDictionary::sparse`].
const SPARSE_RATIO: usize = 16;

/// Whether input is prefetched ahead of hashing: x86_64's hardware prefetchers do
/// not keep up with input read between the random accesses of the lookups.
const INPUT_PREFETCH: bool = cfg!(target_arch = "x86_64");

/// Bytes of input ahead of the value being hashed that are prefetched.
const INPUT_AHEAD: usize = 2048;

/// Values ahead whose bucket is prefetched.
const PREFETCH_DISTANCE: usize = 8;

/// Tag of a value equal to the one before it, which is not looked up.
const SAME_AS_PREVIOUS: u32 = 0;

const MIN_BITS: u32 = 6;

#[cfg(target_arch = "x86_64")]
const TZ4: [u8; 16] = [0, 0, 1, 0, 2, 0, 1, 0, 3, 0, 1, 0, 2, 0, 1, 0];

/// `m.bit_width()` for each 4-bit mask `m` in `0..16` (highest set bit index plus one, or 0).
#[cfg(target_arch = "x86_64")]
const BW4: [u8; 16] = [0, 1, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4];

/// Bucket positions come from the 28 hash bits of the tag.
const MAX_BITS: u32 = 26;

/// One cache line of 4 slots, filled in lane order.
///
/// A slot has a tag (28 hash bits above 4 class bits), its key plus one, and a word: the
/// zero-padded value if it has at most [`INLINE_LEN`] bytes, or else its length in the
/// high and the offset of its bytes in the page in the low 32 bits. An inline value
/// matches on tag and word alone, as the class holds its length.
#[derive(Debug, Clone, Copy, Default)]
#[repr(C, align(64))]
struct Bucket {
    tags: [u32; LANES],
    keys: [u32; LANES],
    words: [u64; LANES],
}

impl Bucket {
    /// Key of the inline value with `tag` and `word` if it is in this bucket.
    ///
    /// With `SPARSE`, for tables most of whose values are alone in their bucket, x86_64
    /// compares lane by lane: its branches predict well there and cost less than the
    /// vector compare, which wins once the lane of a match varies.
    #[inline(always)]
    fn find_inline<const SPARSE: bool>(&self, tag: u32, word: u64) -> Option<u32> {
        // At most one lane matches and stored keys are offset by one, so the largest
        // masked key is the match
        #[cfg(target_arch = "aarch64")]
        {
            use std::arch::aarch64::*;

            // SAFETY: NEON is part of the aarch64 baseline, and each load reads 4 `u32` or
            // 2 `u64` of a field array
            unsafe {
                let t = vld1q_u32(self.tags.as_ptr());
                let k = vld1q_u32(self.keys.as_ptr());
                let w0 = vld1q_u64(self.words.as_ptr());
                let w1 = vld1q_u64(self.words.as_ptr().add(2));
                let mt = vceqq_u32(t, vdupq_n_u32(tag));
                let wd = vdupq_n_u64(word);
                let mw = vuzp1q_u32(
                    vreinterpretq_u32_u64(vceqq_u64(w0, wd)),
                    vreinterpretq_u32_u64(vceqq_u64(w1, wd)),
                );

                vmaxvq_u32(vandq_u32(vandq_u32(mt, mw), k)).checked_sub(1)
            }
        }

        #[cfg(target_arch = "x86_64")]
        {
            use std::arch::x86_64::*;

            if SPARSE {
                return self.find_inline_lanes(tag, word);
            }

            // SAFETY: SSE2 is part of the x86_64 baseline; `Bucket` is 64-byte aligned,
            // placing `tags` at offset 0 and `words` at offset 32 (both 16-byte aligned).
            let m = unsafe {
                let t = _mm_load_si128(self.tags.as_ptr().cast());
                let w0 = _mm_castsi128_ps(_mm_load_si128(self.words.as_ptr().cast()));
                let w1 = _mm_castsi128_ps(_mm_load_si128(self.words.as_ptr().add(2).cast()));
                // The low and the high halves of the words, lane by lane: a word is equal
                // if both of its halves are
                let lo = _mm_castps_si128(_mm_shuffle_ps::<0b10_00_10_00>(w0, w1));
                let hi = _mm_castps_si128(_mm_shuffle_ps::<0b11_01_11_01>(w0, w1));
                let eq = _mm_and_si128(
                    _mm_and_si128(
                        _mm_cmpeq_epi32(lo, _mm_set1_epi32(word as i32)),
                        _mm_cmpeq_epi32(hi, _mm_set1_epi32((word >> 32) as i32)),
                    ),
                    _mm_cmpeq_epi32(t, _mm_set1_epi32(tag as i32)),
                );
                _mm_movemask_ps(_mm_castsi128_ps(eq)) as usize
            };

            // SAFETY: `_mm_movemask_ps` yields a 4-bit mask in `0..16`, and `TZ4` maps it to `0..4`.
            (m != 0).then(|| unsafe {
                let lane = usize::from(*TZ4.get_unchecked(m));
                *self.keys.get_unchecked(lane) - 1
            })
        }

        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        self.find_inline_lanes(tag, word)
    }

    /// [`Self::find_inline`] lane by lane.
    #[cfg(not(target_arch = "aarch64"))]
    #[inline(always)]
    fn find_inline_lanes(&self, tag: u32, word: u64) -> Option<u32> {
        let k = (0..LANES).fold(0, |a, l| {
            let hit = (self.tags[l] == tag) & (self.words[l] == word);
            if hit { self.keys[l] } else { a }
        });
        k.checked_sub(1)
    }

    /// The highest lane with `tag`, plus one, or 0.
    #[inline(always)]
    fn find_tag(&self, tag: u32) -> u32 {
        #[cfg(target_arch = "aarch64")]
        {
            use std::arch::aarch64::*;
            const LANE_IDS: [u32; LANES] = [1, 2, 3, 4];

            // SAFETY: as in `find_inline`; `LANE_IDS` has 4 lanes
            unsafe {
                let t = vld1q_u32(self.tags.as_ptr());
                let ids = vld1q_u32(LANE_IDS.as_ptr());
                vmaxvq_u32(vandq_u32(vceqq_u32(t, vdupq_n_u32(tag)), ids))
            }
        }

        #[cfg(target_arch = "x86_64")]
        {
            use std::arch::x86_64::*;

            // SAFETY: `Bucket` is 64-byte aligned (`tags` at offset 0) and `_mm_movemask_ps`
            // produces a 4-bit index in `0..16`.
            unsafe {
                let t = _mm_load_si128(self.tags.as_ptr().cast());
                let m = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(
                    t,
                    _mm_set1_epi32(tag as i32),
                ))) as usize;
                u32::from(*BW4.get_unchecked(m))
            }
        }

        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            (0..LANES).fold(0, |a, l| if self.tags[l] == tag { l as u32 + 1 } else { a })
        }
    }

    #[inline(always)]
    fn tag_mask(&self, tag: u32) -> u32 {
        (0..LANES).fold(0, |m, l| m | (u32::from(self.tags[l] == tag) << l))
    }

    #[inline(always)]
    fn is_full(&self) -> bool {
        self.tags[LANES - 1] != 0
    }

    #[inline(always)]
    fn first_free(&self) -> usize {
        // Lanes fill in order, so the occupied ones are a prefix
        self.tags.iter().map(|&t| usize::from(t != 0)).sum()
    }
}

/// Table of distinct byte strings: buckets of `LANES` slots, probed linearly.
#[derive(Debug)]
pub struct ByteDictionary {
    seed: Seed,
    buckets: Vec<Bucket>,
    bits: u32,
    /// Offset of each value's bytes in `page`, by key
    starts: Vec<usize>,
    page: Vec<u8>,
    max_probe: usize,
    /// Whether long values are hashed in full rather than by head and tail
    full_hash: bool,
    /// Lookups of long values that matched a tag but not the value
    false_matches: usize,
    /// Lookups of long values outside their home bucket's highest matching lane
    long_probes: usize,
}

impl Default for ByteDictionary {
    fn default() -> Self {
        Self::new()
    }
}

impl ByteDictionary {
    /// An empty dictionary with a fresh hash seed.
    pub fn new() -> Self {
        Self {
            seed: Seed::random(),
            buckets: Vec::new(),
            bits: 0,
            starts: Vec::new(),
            page: Vec::new(),
            max_probe: 0,
            full_hash: false,
            false_matches: 0,
            long_probes: 0,
        }
    }

    /// Removes all values, keeping the allocations.
    pub fn clear(&mut self) {
        self.buckets.fill(Bucket::default());
        self.clear_values();
    }

    /// Removes all values, as [`Self::clear`] does, at a cost that grows
    /// with the values when they are few for the table: the buckets they
    /// may be in are emptied, rather than all of them. For a caller that
    /// reuses the dictionary for sets of values of any size, of which a
    /// large one would otherwise make every later clear cost its table.
    pub fn clear_sparse(&mut self) {
        let slots = LANES << self.bits;
        if self.buckets.is_empty() || self.len() * 8 >= slots || self.max_probe > 4 {
            return self.clear();
        }
        // A value is in a bucket at most `max_probe` after its home
        let mask = self.buckets.len() - 1;
        for key in 0..self.len() as u32 {
            let value = self.value(key);
            let (h, _) = hash_bytes(value, &self.seed, self.full_hash);
            let home = self.home(tag(h, value.len()));
            for d in 0..=self.max_probe {
                self.buckets[(home + d) & mask] = Bucket::default();
            }
        }
        self.clear_values();
    }

    /// The part of [`Self::clear`] past the table.
    fn clear_values(&mut self) {
        self.starts.clear();
        self.page.clear();
        self.max_probe = 0;
        self.full_hash = false;
        self.false_matches = 0;
        self.long_probes = 0;
    }

    /// Number of distinct values.
    pub fn len(&self) -> usize {
        self.starts.len()
    }

    /// Whether the dictionary has no values.
    pub fn is_empty(&self) -> bool {
        self.starts.is_empty()
    }

    /// The PLAIN-encoded dictionary page: every value, in key order.
    pub fn page_bytes(&self) -> &[u8] {
        &self.page
    }

    /// The value of `key`.
    ///
    /// # Panics
    ///
    /// If `key` is not less than [`Self::len`].
    pub fn value(&self, key: u32) -> &[u8] {
        let start = self.starts[key as usize];
        let len = u32::from_le_bytes(self.page[start - 4..start].try_into().unwrap());
        &self.page[start..start + len as usize]
    }

    /// The longest distance in buckets between a value's bucket and its hash position.
    ///
    /// Bounds the buckets any lookup inspects; it stays small for well-distributed
    /// hashes, so a large value means colliding input.
    pub fn max_probe_len(&self) -> usize {
        self.max_probe
    }

    /// Makes room for `additional` more distinct values without growing the table.
    pub fn reserve(&mut self, additional: usize) {
        // Errors only past the table's maximum size, which `intern_*` reports
        let _ = self.ensure_capacity(additional);
    }

    /// Interns `data[offsets[i]..offsets[i + 1]]` for every `i`, appending one key per
    /// value to `keys`.
    #[inline]
    pub fn intern_offsets<O: Offset>(
        &mut self,
        offsets: &[O],
        data: &[u8],
        keys: &mut Vec<u32>,
    ) -> Result<()> {
        match size_of::<O>() {
            4 => {
                // SAFETY: `Offset` is sealed to `i32` (size 4) and `i64` (size 8).
                let raw = unsafe {
                    std::slice::from_raw_parts(offsets.as_ptr().cast::<i32>(), offsets.len())
                };
                self.intern_offsets_i32(raw, data, keys)
            }
            8 => {
                // SAFETY: `Offset` is sealed to `i32` (size 4) and `i64` (size 8).
                let raw = unsafe {
                    std::slice::from_raw_parts(offsets.as_ptr().cast::<i64>(), offsets.len())
                };
                self.intern_offsets_i64(raw, data, keys)
            }
            _ => unreachable!("unsupported offset width"),
        }
    }

    #[inline(never)]
    fn intern_offsets_i32(
        &mut self,
        offsets: &[i32],
        data: &[u8],
        keys: &mut Vec<u32>,
    ) -> Result<()> {
        check_offsets(offsets, data)?;
        self.intern_spans(Window(offsets), data, keys)
    }

    #[inline(never)]
    fn intern_offsets_i64(
        &mut self,
        offsets: &[i64],
        data: &[u8],
        keys: &mut Vec<u32>,
    ) -> Result<()> {
        check_offsets(offsets, data)?;
        if offsets.len() <= 1 {
            return Ok(());
        }
        let n = offsets.len() - 1;
        let orig_keys = keys.len();
        keys.reserve(n);
        let mut rebased = [0i32; BLOCK + 1];
        let mut i = 0usize;
        while i < n {
            let base = offsets[i];
            let first = base as usize;
            let limit = (i + BLOCK).min(n);
            let mut end = i;
            while end < limit && offsets[end + 1] - base <= i64::from(i32::MAX) {
                end += 1;
            }
            let res = if end > i {
                let count = end - i;
                for (dst, &off) in rebased[..=count].iter_mut().zip(&offsets[i..=end]) {
                    *dst = (off - base) as i32;
                }
                i = end;
                self.intern_spans(Window(&rebased[..=count]), &data[first..], keys)
            } else {
                let len = (offsets[i + 1] - base) as usize;
                i += 1;
                match u32::try_from(len) {
                    Ok(len_u32) => self.intern_spans(Pairs(&[[0, len_u32]]), &data[first..], keys),
                    Err(_) => self.ensure_page(len.saturating_add(4)),
                }
            };
            if let Err(e) = res {
                keys.truncate(orig_keys);
                return Err(e);
            }
        }
        Ok(())
    }

    /// Interns `data[s..e]` for every `[s, e]` of `pairs`, appending one key per value
    /// to `keys`.
    pub fn intern_pairs(
        &mut self,
        pairs: &[[u32; 2]],
        data: &[u8],
        keys: &mut Vec<u32>,
    ) -> Result<()> {
        check_pairs(pairs, data)?;
        self.intern_spans(Pairs(pairs), data, keys)
    }

    fn intern_spans<S: Spans>(&mut self, spans: S, data: &[u8], keys: &mut Vec<u32>) -> Result<()> {
        let n = spans.count();
        if n == 0 {
            return Ok(());
        }
        let mut scratch = Scratch {
            tags: [0; BLOCK],
            words: [0; BLOCK],
            found: [0; BLOCK],
        };
        let mut chunk_out = [0u32; BLOCK];

        let base = keys.len();
        keys.reserve(n);
        let mut prev = Prev::default();
        let mut last = 0;
        let mut offset = 0usize;
        while offset < n {
            let chunk_len = (n - offset).min(BLOCK);
            let spans = spans.sub(offset, offset + chunk_len);
            self.ensure_capacity(chunk_len)?;
            let data_len = spans
                .try_data_len()
                .ok_or_else(|| ParquetError::general("dictionary page larger than 4 GiB"))?;
            let bytes = data_len
                .checked_add(4 * chunk_len)
                .ok_or_else(|| ParquetError::general("dictionary page larger than 4 GiB"))?;
            self.ensure_page(bytes)?;
            let out = &mut chunk_out[..chunk_len];
            self.page.reserve(bytes);
            let runs = looks_like_runs(spans, data);

            // Short values are cheapest hashed and looked up in one pass, while long
            // values hash faster in a loop of their own; tables that miss the cache need
            // the hashes ahead of the lookups to prefetch
            let short = bytes <= (SHORT_LEN + 4) * out.len();
            let prefetch = self.buckets.len() * size_of::<Bucket>() > PREFETCH_TABLE_BYTES;
            let (seed, full) = (&self.seed, self.full_hash);
            let s = &mut scratch;

            if short && !runs && !prefetch {
                if self.sparse() {
                    self.fused_block::<S, true>(spans, data, out);
                } else {
                    self.fused_block::<S, false>(spans, data, out);
                }
                prev = Prev::after(spans, data);
            } else if !runs && is_mid(spans, data_len) {
                let far =
                    self.buckets.len() * size_of::<Bucket>() + self.page.len() > MID_PREFETCH_BYTES;

                if far {
                    self.mid_block::<S, true>(spans, data, out, s);
                } else {
                    self.mid_block::<S, false>(spans, data, out, s);
                }

                prev = Prev::after(spans, data);
            } else if !runs
                && !short
                && spans.start_bound() + WIDE <= data.len()
                && self.page.len() >= WIDE
            {
                hash_block::<S, false>(seed, full, spans, data, s, &mut prev);
                if prefetch {
                    self.wide_block::<S, true>(spans, data, out, s);
                } else {
                    self.wide_block::<S, false>(spans, data, out, s);
                }
            } else if runs {
                hash_block::<S, true>(seed, full, spans, data, s, &mut prev);
                self.probe_block::<S, true, false>(s, spans, data, out, &mut last);
            } else {
                hash_block::<S, false>(seed, full, spans, data, s, &mut prev);

                if prefetch {
                    self.probe_block::<S, false, true>(s, spans, data, out, &mut last);
                } else {
                    self.probe_block::<S, false, false>(s, spans, data, out, &mut last);
                }
            }

            // SAFETY: `keys.reserve(n)` guaranteed room for `n` elements starting at `base`,
            // and `offset + chunk_len <= n`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    out.as_ptr(),
                    keys.as_mut_ptr().add(base + offset),
                    chunk_len,
                );
            }
            last = out[chunk_len - 1];
            offset += chunk_len;
        }

        // SAFETY: every chunk covering `base..base + n` was copied above.
        unsafe {
            keys.set_len(base + n);
        }
        Ok(())
    }

    /// Writes the keys of the values of `spans` to `out`, hashing and looking up each
    /// value in one pass, for tables that stay in cache.
    #[inline(never)]
    fn fused_block<S: Spans, const SPARSE: bool>(
        &mut self,
        spans: S,
        data: &[u8],
        out: &mut [u32],
    ) {
        let n = out.len();

        // As in `hash_block`
        let unchecked = spans.start_bound() + 16 <= data.len();
        let mut i = 0;
        while i < n {
            i += self.fused_run::<S, SPARSE>(spans.sub(i, n), data, &mut out[i..], unchecked);

            if i < n {
                let (s, e) = spans.span(i);
                let value = &data[s..e];
                let (h, word) = hash_bytes(value, &self.seed, self.full_hash);
                out[i] = self.find_or_insert(tag(h, value.len()), word, value);
                i += 1;
            }
        }
    }

    /// Like [`Self::find_run`], hashing each value first.
    #[inline(always)]
    fn fused_run<S: Spans, const SPARSE: bool>(
        &self,
        spans: S,
        data: &[u8],
        out: &mut [u32],
        unchecked: bool,
    ) -> usize {
        let buckets = self.buckets.as_slice();
        let shift = 32 - self.bits;
        let (seed, full) = (self.seed, self.full_hash);

        for (i, ((s, e), o)) in spans.iter().zip(out.iter_mut()).enumerate() {
            let len = e - s;
            let key = if len <= SHORT_LEN {
                let (a, b) = if unchecked {
                    // SAFETY: as in `hash_block`
                    unsafe { short_words_unchecked(data, s, len) }
                } else {
                    short_words(data, s, len)
                };
                let tag = tag(hash_short(a, b, len, &seed), len);
                let b = &buckets[(tag >> shift) as usize];
                if len <= INLINE_LEN {
                    b.find_inline::<SPARSE>(tag, a)
                } else {
                    self.find_long(b, tag, &data[s..e])
                }
            } else {
                let value = &data[s..e];
                let tag = tag(hash_long(value, &seed, full), len);
                self.find_long(&buckets[(tag >> shift) as usize], tag, value)
            };

            match key {
                Some(k) => *o = k,
                None => return i,
            }
        }

        out.len()
    }

    /// Writes the keys of the values of `spans`, of [`MID_LENS`] bytes each, to `out`.
    ///
    /// A value is loaded as two 16-byte words, its first and last 16 bytes, which give
    /// its hash and are compared with the stored value. Hashing, finding the lane with
    /// the tag and comparing the stored value run as three loops, each with a short
    /// chain of dependent loads.
    #[inline(never)]
    fn mid_block<S: Spans, const PREFETCH: bool>(
        &mut self,
        spans: S,
        data: &[u8],
        out: &mut [u32],
        scratch: &mut Scratch,
    ) {
        struct Runner<'a, S: Spans, const PREFETCH: bool> {
            dict: &'a mut ByteDictionary,
            spans: S,
            data: &'a [u8],
            out: &'a mut [u32],
            scratch: &'a mut Scratch,
        }
        impl<S: Spans, const PREFETCH: bool> KernelRunner for Runner<'_, S, PREFETCH> {
            type Output = ();

            #[inline(always)]
            fn run<C: CpuToken>(self, token: C) {
                self.dict.mid_block_tier::<S, PREFETCH, C>(
                    self.spans,
                    self.data,
                    self.out,
                    self.scratch,
                    token,
                );
            }
        }
        crate::dispatch_tiers!(
            Runner::<S, PREFETCH> {
                dict: self,
                spans,
                data,
                out,
                scratch,
            };
            when !cfg!(miri) => Avx2FastBmi2, Avx2Popcnt, Baseline
        );
    }

    #[inline(always)]
    fn mid_block_tier<S: Spans, const PREFETCH: bool, C: CpuToken>(
        &mut self,
        spans: S,
        data: &[u8],
        out: &mut [u32],
        Scratch { tags, words, .. }: &mut Scratch,
        token: C,
    ) {
        let n = out.len();
        assert_eq!(spans.count(), n);
        let (tags, words) = (&mut tags[..n], &mut words[..n]);
        let seed = self.seed;
        for ((s, e), t) in spans.iter().zip(tags.iter_mut()) {
            if INPUT_PREFETCH && let Some(p) = data.get(s + INPUT_AHEAD) {
                prefetch(p);
            }
            let len = e - s;
            debug_assert!(MID_LENS.contains(&len) && e <= data.len());
            // SAFETY: `s + 16 <= e <= data.len()`, as the spans were checked against
            // `data` and `is_mid` checked their lengths
            let (head, tail) = unsafe { (load16(data, s), load16(data, e - 16)) };
            *t = tag(hash_head_tail(head, tail, len, &seed), len);
        }
        let buckets = self.buckets.as_slice();
        assert!(self.bits >= MIN_BITS && buckets.len() == 1usize << self.bits);
        let shift = 32 - self.bits;
        if PREFETCH {
            for &t in &tags[..n.min(PREFETCH_DISTANCE)] {
                // SAFETY: `self.bits >= MIN_BITS` with `buckets.len() == 1 << self.bits`.
                unsafe {
                    prefetch(buckets.get_unchecked((t >> shift) as usize));
                }
            }
        }
        let pre_end = n.saturating_sub(PREFETCH_DISTANCE);
        for i in 0..n {
            // SAFETY: `i < n == tags.len() == words.len() == out.len()`, and bucket indices fit.
            unsafe {
                if PREFETCH && i < pre_end {
                    let ahead = *tags.get_unchecked(i + PREFETCH_DISTANCE);
                    prefetch(buckets.get_unchecked((ahead >> shift) as usize));
                }
                let t = *tags.get_unchecked(i);
                let b = buckets.get_unchecked((t >> shift) as usize);
                let l = b.find_tag(t);
                let lane = (l.wrapping_sub(1) as usize) & (LANES - 1);
                *words.get_unchecked_mut(i) = if l == 0 {
                    u64::MAX
                } else {
                    *b.words.get_unchecked(lane)
                };
                *out.get_unchecked_mut(i) = b.keys.get_unchecked(lane).wrapping_sub(1);
            }
        }
        if PREFETCH {
            let page = self.page.as_slice();
            for &w in &words[..n.min(PREFETCH_DISTANCE)] {
                if let Some(p) = page.get(w as u32 as usize) {
                    prefetch(p);
                }
            }
        }
        let dptr = data.as_ptr();
        for (i, (s, e)) in spans.iter().enumerate() {
            let len = e - s;
            let page = self.page.as_slice();
            if PREFETCH && i < pre_end {
                // SAFETY: `i + PREFETCH_DISTANCE < n == words.len()`.
                let w = unsafe { *words.get_unchecked(i + PREFETCH_DISTANCE) };
                if let Some(p) = page.get(w as u32 as usize) {
                    prefetch(p);
                }
            }
            // SAFETY: `i < n == words.len()`.
            let word = unsafe { *words.get_unchecked(i) };
            let (start, stored_len) = (word as u32 as usize, (word >> 32) as usize);
            let eq = stored_len == len && {
                debug_assert!(start + stored_len <= page.len());
                // SAFETY: `data[s..e]` and `page[start..start + len]` are valid slices of
                // `len` in `16..=32` bytes.
                unsafe { eq_mid_bytes(dptr.add(s), page.as_ptr().add(start), len, token) }
            };
            if !eq {
                // Lookups after an insert may have missed it, but no stored value moved
                out[i] = self.find_or_insert(tags[i], 0, &data[s..e]);
            }
        }
    }

    /// Writes the keys of the values of `spans`, given their tags and words, to `out`.
    ///
    /// Like [`Self::mid_block`] for values of any length: finding the lane with the tag
    /// and comparing the stored value run as two loops, and values of up to [`WIDE`]
    /// bytes are compared in one masked [`WIDE`]-byte word, so that mixed lengths do
    /// not branch. Every value of `spans` must have [`WIDE`] bytes of `data` from its
    /// start, and the page at least [`WIDE`] bytes.
    #[inline(never)]
    fn wide_block<S: Spans, const PREFETCH: bool>(
        &mut self,
        spans: S,
        data: &[u8],
        out: &mut [u32],
        Scratch { tags, words, found }: &mut Scratch,
    ) {
        let n = out.len();
        let (tags, words, found) = (&tags[..n], &words[..n], &mut found[..n]);
        let buckets = self.buckets.as_slice();
        let shift = 32 - self.bits;
        for (i, ((&t, f), o)) in tags
            .iter()
            .zip(found.iter_mut())
            .zip(out.iter_mut())
            .enumerate()
        {
            if PREFETCH && let Some(&t) = tags.get(i + PREFETCH_DISTANCE) {
                prefetch(&buckets[(t >> shift) as usize]);
            }
            let b = &buckets[(t >> shift) as usize];
            let l = b.find_tag(t);
            let lane = (l.wrapping_sub(1) as usize) & (LANES - 1);
            // A lane-less value gets no key, and a word that matches no value: an
            // inline word is never compared without a key, and no stored long value
            // has 0 bytes
            *f = if l == 0 { 0 } else { b.words[lane] };
            *o = if l == 0 { NO_KEY } else { b.keys[lane] - 1 };
        }
        for (i, (s, e)) in spans.iter().enumerate() {
            let len = e - s;
            let (t, f) = (tags[i], found[i]);
            let page = self.page.as_slice();
            if PREFETCH
                && let Some(&w) = found.get(i + PREFETCH_DISTANCE)
                && tags[i + PREFETCH_DISTANCE] & 0xF == LONG_CLASS
                && let Some(p) = page.get(w as u32 as usize)
            {
                prefetch(p);
            }
            let eq = if t & 0xF != LONG_CLASS {
                f == words[i]
            } else {
                let (start, stored_len) = (f as u32 as usize, (f >> 32) as usize);
                stored_len == len
                    && if len <= WIDE {
                        debug_assert!(s + WIDE <= data.len());
                        // SAFETY: every value has `WIDE` bytes of `data` from its start,
                        // as the caller checked, and the page has `WIDE` bytes from
                        // `start`, as checked here
                        start + WIDE <= page.len()
                            && unsafe { masked_eq(data, s, page, start, len) }
                    } else {
                        page.get(start..start + len)
                            .is_some_and(|p| bytes_eq(p, &data[s..e]))
                    }
            };
            if !eq || out[i] == NO_KEY {
                // Lookups after an insert may have missed it, but no stored value moved
                out[i] = self.find_or_insert(t, words[i], &data[s..e]);
            }
        }
    }

    /// Key of the long `value` with `tag` if it is in bucket `b`'s highest lane with `tag`.
    #[inline(always)]
    fn find_long(&self, b: &Bucket, tag: u32, value: &[u8]) -> Option<u32> {
        match b.find_tag(tag) {
            0 => None,
            l => {
                let l = (l as usize - 1) & (LANES - 1);
                self.stored_eq(b.words[l], value).then(|| b.keys[l] - 1)
            }
        }
    }

    /// Writes the keys of the values of `offsets`, given their tags and words, to `out`.
    #[inline(never)]
    fn probe_block<S: Spans, const RUNS: bool, const PREFETCH: bool>(
        &mut self,
        Scratch { tags, words, .. }: &Scratch,
        spans: S,
        data: &[u8],
        out: &mut [u32],
        last: &mut u32,
    ) {
        let n = out.len();
        let mut i = 0;
        while i < n {
            let (t, w) = (&tags[i..n], &words[i..n]);
            let rest = spans.sub(i, n);
            i += self.find_run::<S, RUNS, PREFETCH>(t, w, rest, data, &mut out[i..], last);
            if i < n {
                let (s, e) = spans.span(i);
                let value = &data[s..e];
                *last = self.find_or_insert(tags[i], words[i], value);
                out[i] = *last;
                i += 1;
            }
        }
    }

    /// Interns the values of a byte view array, appending one key per value to `keys`.
    /// Each backing buffer is resolved once for the entire call.
    pub fn intern_views(
        &mut self,
        views: &[u128],
        buffers: &[impl AsRef<[u8]>],
        keys: &mut Vec<u32>,
    ) -> Result<()> {
        self.intern_view_slices(views, &ViewSlices::new(buffers), keys)
    }

    /// Interns views using an already resolved table of backing slices.
    pub fn intern_view_slices(
        &mut self,
        views: &[u128],
        buffers: &[&[u8]],
        keys: &mut Vec<u32>,
    ) -> Result<()> {
        if views.is_empty() {
            return Ok(());
        }
        let base = keys.len();
        keys.reserve(views.len());
        let mut scratch = Scratch {
            tags: [0; BLOCK],
            words: [0; BLOCK],
            found: [0; BLOCK],
        };
        let mut chunk_out = [0u32; BLOCK];
        // Made for the first block that needs it: blocks of inline views do not
        let mut values: Option<[&[u8]; BLOCK]> = None;
        let mut offset = 0usize;

        for chunk in views.chunks(BLOCK) {
            self.ensure_capacity(chunk.len())?;

            let (mut bytes, mut min_len, mut max_len) = (0usize, usize::MAX, 0usize);

            for &v in chunk {
                let len = v as u32 as usize;
                bytes += len + 4;
                min_len = min_len.min(len);
                max_len = max_len.max(len);
            }

            self.ensure_page(bytes)?;

            self.page.reserve(bytes);
            let out = &mut chunk_out[..chunk.len()];
            let prefetch = self.buckets.len() * size_of::<Bucket>() > PREFETCH_TABLE_BYTES;
            let far =
                self.buckets.len() * size_of::<Bucket>() + self.page.len() > MID_PREFETCH_BYTES;
            if max_len <= INLINE_LEN {
                if prefetch {
                    self.view_inline_block_prefetch(chunk, out, &mut scratch);
                } else if self.sparse() {
                    self.view_inline_block_fused::<true>(chunk, out);
                } else {
                    self.view_inline_block_fused::<false>(chunk, out);
                }
            } else if MID_LENS.contains(&min_len) && MID_LENS.contains(&max_len) {
                let values = &mut values.get_or_insert([&[]; BLOCK])[..chunk.len()];
                if far {
                    self.view_mid_block::<true>(chunk, buffers, out, &mut scratch, values)?;
                } else {
                    self.view_mid_block::<false>(chunk, buffers, out, &mut scratch, values)?;
                }
            } else if far {
                self.view_mixed_block::<true>(chunk, buffers, out, &mut scratch)?;
            } else {
                self.view_mixed_block::<false>(chunk, buffers, out, &mut scratch)?;
            }

            // SAFETY: `keys.reserve(views.len())` guaranteed capacity for `offset + chunk.len()`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    out.as_ptr(),
                    keys.as_mut_ptr().add(base + offset),
                    chunk.len(),
                );
            }
            offset += chunk.len();
        }

        // SAFETY: every chunk covering `base..base + views.len()` was copied above.
        unsafe {
            keys.set_len(base + views.len());
        }
        Ok(())
    }

    /// Interns a block of views that are all at most [`INLINE_LEN`] bytes in a
    /// single fused pass for tables that fit in cache.
    #[inline(never)]
    fn view_inline_block_fused<const SPARSE: bool>(&mut self, chunk: &[u128], out: &mut [u32]) {
        let n = chunk.len();
        let mut i = 0;
        while i < n {
            let buckets = self.buckets.as_slice();
            let shift = 32 - self.bits;
            let seed = self.seed;

            while i < n {
                let view = chunk[i];
                let len = view as u32 as usize;
                let (a, _) = view_inline_words(view, len);
                let t = tag(hash_short(a, 0, len, &seed), len);

                if let Some(key) = buckets[(t >> shift) as usize].find_inline::<SPARSE>(t, a) {
                    out[i] = key;
                    i += 1;
                } else {
                    let inline = view.to_le_bytes();
                    out[i] = self.find_or_insert(t, a, &inline[4..4 + len]);
                    i += 1;
                    break;
                }
            }
        }
    }

    /// Interns a block of views that are all at most [`INLINE_LEN`] bytes with
    /// bucket prefetching for large tables.
    #[inline(never)]
    fn view_inline_block_prefetch(
        &mut self,
        chunk: &[u128],
        out: &mut [u32],
        Scratch { tags, words, .. }: &mut Scratch,
    ) {
        let n = chunk.len();
        let (tags, words) = (&mut tags[..n], &mut words[..n]);
        let seed = self.seed;
        for ((&view, t), w) in chunk.iter().zip(tags.iter_mut()).zip(words.iter_mut()) {
            let len = view as u32 as usize;
            let (a, _) = view_inline_words(view, len);
            *t = tag(hash_short(a, 0, len, &seed), len);
            *w = a;
        }
        let mut i = 0;
        while i < n {
            let buckets = self.buckets.as_slice();
            let shift = 32 - self.bits;
            while i < n {
                if let Some(&t) = tags.get(i + PREFETCH_DISTANCE) {
                    prefetch(&buckets[(t >> shift) as usize]);
                }
                let t = tags[i];
                let w = words[i];
                if let Some(key) = buckets[(t >> shift) as usize].find_inline::<false>(t, w) {
                    out[i] = key;
                    i += 1;
                } else {
                    break;
                }
            }
            if i < n {
                let len = chunk[i] as u32 as usize;
                let inline = chunk[i].to_le_bytes();
                out[i] = self.find_or_insert(tags[i], words[i], &inline[4..4 + len]);
                i += 1;
            }
        }
    }

    /// [`Self::mid_block`] for a block of views of [`MID_LENS`] bytes each, whose
    /// values it first resolves in `buffers` into `values`, failing on a view outside
    /// them before it changes anything.
    #[inline(never)]
    fn view_mid_block<'b, const PREFETCH: bool>(
        &mut self,
        chunk: &[u128],
        buffers: &[&'b [u8]],
        out: &mut [u32],
        scratch: &mut Scratch,
        values: &mut [&'b [u8]],
    ) -> Result<()> {
        struct Runner<'a, 'b, const PREFETCH: bool> {
            dict: &'a mut ByteDictionary,
            chunk: &'a [u128],
            buffers: &'a [&'b [u8]],
            out: &'a mut [u32],
            scratch: &'a mut Scratch,
            values: &'a mut [&'b [u8]],
        }
        impl<const PREFETCH: bool> KernelRunner for Runner<'_, '_, PREFETCH> {
            type Output = Result<()>;

            #[inline(always)]
            fn run<C: CpuToken>(self, token: C) -> Result<()> {
                self.dict.view_mid_block_tier::<PREFETCH, C>(
                    self.chunk,
                    self.buffers,
                    self.out,
                    self.scratch,
                    self.values,
                    token,
                )
            }
        }
        crate::dispatch_tiers!(
            Runner::<PREFETCH> {
                dict: self,
                chunk,
                buffers,
                out,
                scratch,
                values,
            };
            when !cfg!(miri) => Avx2FastBmi2, Avx2Popcnt, Baseline
        )
    }

    #[inline(always)]
    fn view_mid_block_tier<'b, const PREFETCH: bool, C: CpuToken>(
        &mut self,
        chunk: &[u128],
        buffers: &[&'b [u8]],
        out: &mut [u32],
        Scratch { tags, words, .. }: &mut Scratch,
        values: &mut [&'b [u8]],
        token: C,
    ) -> Result<()> {
        let n = chunk.len();
        let (tags, words) = (&mut tags[..n], &mut words[..n]);
        let seed = self.seed;
        for ((&view, t), v) in chunk.iter().zip(tags.iter_mut()).zip(values.iter_mut()) {
            let len = view as u32 as usize;
            debug_assert!(MID_LENS.contains(&len));
            let value = view_value(view, len, buffers)?;
            // SAFETY: `value` has `len` bytes, at least 16, as the caller checked
            let (head, tail) = unsafe { (load16(value, 0), load16(value, len - 16)) };
            *t = tag(hash_head_tail(head, tail, len, &seed), len);
            *v = value;
        }
        let buckets = self.buckets.as_slice();
        assert!(self.bits >= MIN_BITS && buckets.len() == 1usize << self.bits);
        let shift = 32 - self.bits;
        let pre_end = n.saturating_sub(PREFETCH_DISTANCE);
        if PREFETCH {
            for &t in &tags[..n.min(PREFETCH_DISTANCE)] {
                // SAFETY: `self.bits >= MIN_BITS` with `buckets.len() == 1 << self.bits`.
                unsafe {
                    prefetch(buckets.get_unchecked((t >> shift) as usize));
                }
            }
        }
        for i in 0..n {
            // SAFETY: `i < n == tags.len() == words.len() == out.len()`, and bucket indices fit.
            unsafe {
                if PREFETCH && i < pre_end {
                    let ahead = *tags.get_unchecked(i + PREFETCH_DISTANCE);
                    prefetch(buckets.get_unchecked((ahead >> shift) as usize));
                }
                let t = *tags.get_unchecked(i);
                let b = buckets.get_unchecked((t >> shift) as usize);
                let l = b.find_tag(t);
                let lane = (l.wrapping_sub(1) as usize) & (LANES - 1);
                *words.get_unchecked_mut(i) = if l == 0 {
                    u64::MAX
                } else {
                    *b.words.get_unchecked(lane)
                };
                *out.get_unchecked_mut(i) = b.keys.get_unchecked(lane).wrapping_sub(1);
            }
        }
        if PREFETCH {
            let page = self.page.as_slice();
            for &w in &words[..n.min(PREFETCH_DISTANCE)] {
                if let Some(p) = page.get(w as u32 as usize) {
                    prefetch(p);
                }
            }
        }
        for (i, &value) in values.iter().enumerate() {
            let len = value.len();
            let page = self.page.as_slice();
            if PREFETCH
                && i < pre_end
                && let Some(p) = page.get(words[i + PREFETCH_DISTANCE] as u32 as usize)
            {
                prefetch(p);
            }
            let (start, stored_len) = (words[i] as u32 as usize, (words[i] >> 32) as usize);
            let eq = stored_len == len && {
                debug_assert!(start + stored_len <= page.len());
                // SAFETY: `value` and `page[start..start + len]` are valid slices of `16..=32` bytes.
                unsafe { eq_mid_bytes(value.as_ptr(), page.as_ptr().add(start), len, token) }
            };
            if !eq {
                // Lookups after an insert may have missed it, but no stored value moved
                out[i] = self.find_or_insert(tags[i], 0, value);
            }
        }
        Ok(())
    }

    /// Interns a block of views containing out-of-line or >[`INLINE_LEN`] values in
    /// three decoupled loops (hash → bucket prefetch → page prefetch & verify).
    #[inline(never)]
    fn view_mixed_block<const PREFETCH: bool>(
        &mut self,
        chunk: &[u128],
        buffers: &[&[u8]],
        out: &mut [u32],
        Scratch { tags, words, found }: &mut Scratch,
    ) -> Result<()> {
        let n = chunk.len();
        let (tags, words, found) = (&mut tags[..n], &mut words[..n], &mut found[..n]);
        let (seed, full) = (self.seed, self.full_hash);
        for ((&view, t), w) in chunk.iter().zip(tags.iter_mut()).zip(words.iter_mut()) {
            let len = view as u32 as usize;
            if len <= 12 {
                let (a, b) = view_inline_words(view, len);
                *t = tag(hash_short(a, b, len, &seed), len);
                *w = a;
            } else {
                let value = view_value(view, len, buffers)?;
                let h = if len <= SHORT_LEN {
                    let (a, b) = short_words(value, 0, len);
                    hash_short(a, b, len, &seed)
                } else {
                    hash_long(value, &seed, full)
                };
                *t = tag(h, len);
                *w = 0;
            }
        }
        let buckets = self.buckets.as_slice();
        let shift = 32 - self.bits;
        for (i, ((&t, f), o)) in tags
            .iter()
            .zip(found.iter_mut())
            .zip(out.iter_mut())
            .enumerate()
        {
            if PREFETCH && let Some(&t) = tags.get(i + PREFETCH_DISTANCE) {
                prefetch(&buckets[(t >> shift) as usize]);
            }
            let b = &buckets[(t >> shift) as usize];
            let l = b.find_tag(t);
            let lane = (l.wrapping_sub(1) as usize) & (LANES - 1);
            *f = if l == 0 { 0 } else { b.words[lane] };
            *o = if l == 0 { NO_KEY } else { b.keys[lane] - 1 };
        }
        for (i, &view) in chunk.iter().enumerate() {
            let (t, f) = (tags[i], found[i]);
            let page = self.page.as_slice();
            if PREFETCH
                && let Some(&w) = found.get(i + PREFETCH_DISTANCE)
                && tags[i + PREFETCH_DISTANCE] & 0xF == LONG_CLASS
                && let Some(p) = page.get(w as u32 as usize)
            {
                prefetch(p);
            }
            if t & 0xF != LONG_CLASS {
                if f != words[i] || out[i] == NO_KEY {
                    let len = view as u32 as usize;
                    let inline = view.to_le_bytes();
                    out[i] = self.find_or_insert(t, words[i], &inline[4..4 + len]);
                }
                continue;
            }
            let len = view as u32 as usize;
            let (start, stored_len) = (f as u32 as usize, (f >> 32) as usize);
            if len > 12 {
                // This exact slice table and range were checked above.
                let index = (view >> 64) as u32 as usize;
                let offset = (view >> 96) as u32 as usize;
                let value = &buffers[index][offset..offset + len];
                let eq = out[i] != NO_KEY
                    && stored_len == len
                    && page
                        .get(start..start + len)
                        .is_some_and(|p| bytes_eq(p, value));
                if !eq {
                    out[i] = self.find_or_insert(t, words[i], value);
                }
            } else {
                let inline = view.to_le_bytes();
                let value = &inline[4..4 + len];
                let eq = out[i] != NO_KEY
                    && stored_len == len
                    && page
                        .get(start..start + len)
                        .is_some_and(|p| bytes_eq(p, value));
                if !eq {
                    out[i] = self.find_or_insert(t, words[i], value);
                }
            }
        }
        Ok(())
    }

    /// Page offsets are stored in 32 bits.
    fn ensure_page(&self, additional: usize) -> Result<()> {
        if self
            .page
            .len()
            .checked_add(additional)
            .is_none_or(|total| total > u32::MAX as usize)
        {
            return Err(ParquetError::general("dictionary page larger than 4 GiB"));
        }

        Ok(())
    }

    fn ensure_capacity(&mut self, additional: usize) -> Result<()> {
        if !self.full_hash && self.false_matches > MIN_FALSE_MATCHES + self.long_probes / 8 {
            self.use_full_hash();
        }

        let needed = self.len() + additional;
        let slots = |bits: u32| LANES << bits;

        if needed * 2 <= slots(self.bits) && !self.buckets.is_empty() {
            return Ok(());
        }

        let mut bits = self.bits.max(MIN_BITS);
        while bits < MAX_BITS && needed * 2 > slots(bits) {
            bits += 1;
        }

        if needed > slots(bits) - slots(bits) / 16 {
            return Err(ParquetError::general(
                "too many distinct values for the dictionary",
            ));
        }

        if bits != self.bits || self.buckets.is_empty() {
            self.rebuild(bits);
        }

        Ok(())
    }

    /// Rehashes long values in full, after their heads and tails collided too often.
    #[cold]
    fn use_full_hash(&mut self) {
        self.full_hash = true;

        for b in &mut self.buckets {
            for l in 0..b.first_free() {
                if b.tags[l] & 0xF == LONG_CLASS {
                    let (start, len) = (b.words[l] as u32 as usize, (b.words[l] >> 32) as usize);
                    // Lookups hash values of up to `SHORT_LEN` bytes, which also have the
                    // long class, with the short hash; `hash_bytes` picks the same hash
                    let (h, _) = hash_bytes(&self.page[start..start + len], &self.seed, true);
                    b.tags[l] = tag(h, len);
                }
            }
        }

        self.rebuild(self.bits);
    }

    fn rebuild(&mut self, bits: u32) {
        let old = std::mem::replace(&mut self.buckets, vec![Bucket::default(); 1 << bits]);
        self.bits = bits;
        self.max_probe = 0;
        let mask = self.buckets.len() - 1;

        for b in old {
            for l in 0..b.first_free() {
                let tag = b.tags[l];
                let mut pos = self.home(tag);
                let mut dist = 0;
                while self.buckets[pos].is_full() {
                    pos = (pos + 1) & mask;
                    dist += 1;
                }

                let dst = &mut self.buckets[pos];
                let free = dst.first_free();
                dst.tags[free] = tag;
                dst.keys[free] = b.keys[l];
                dst.words[free] = b.words[l];
                self.max_probe = self.max_probe.max(dist);
            }
        }
    }

    /// Whether most values are alone in their bucket, for [`Bucket::find_inline`].
    fn sparse(&self) -> bool {
        cfg!(target_arch = "x86_64") && self.len() * SPARSE_RATIO <= self.buckets.len()
    }

    #[inline(always)]
    fn home(&self, tag: u32) -> usize {
        (tag >> (32 - self.bits)) as usize
    }

    /// Looks up values in their home bucket while they are found there, writing their
    /// keys to `out`; returns how many were found.
    #[inline(always)]
    fn find_run<S: Spans, const RUNS: bool, const PREFETCH: bool>(
        &self,
        tags: &[u32],
        words: &[u64],
        spans: S,
        data: &[u8],
        out: &mut [u32],
        last: &mut u32,
    ) -> usize {
        let buckets = self.buckets.as_slice();
        let shift = 32 - self.bits;

        for (i, ((&tag, &word), (s, e))) in tags.iter().zip(words).zip(spans.iter()).enumerate() {
            if PREFETCH && let Some(&t) = tags.get(i + PREFETCH_DISTANCE) {
                prefetch(&buckets[(t >> shift) as usize]);
            }

            if RUNS && tag == SAME_AS_PREVIOUS {
                out[i] = *last;
                continue;
            }

            let b = &buckets[(tag >> shift) as usize];
            let key = if tag & 0xF != LONG_CLASS {
                b.find_inline::<false>(tag, word)
            } else {
                self.find_long(b, tag, &data[s..e])
            };

            match key {
                Some(k) => {
                    out[i] = k;
                    if RUNS {
                        *last = k;
                    }
                }
                None => return i,
            }
        }

        tags.len()
    }

    /// Key of the value with `tag` and, if inline, zero-padded `word`, inserting it if new.
    #[inline(never)]
    fn find_or_insert(&mut self, tag: u32, word: u64, value: &[u8]) -> u32 {
        self.probe(self.home(tag), tag, word, value)
    }

    #[inline(always)]
    fn probe(&mut self, mut pos: usize, tag: u32, word: u64, value: &[u8]) -> u32 {
        let mask = self.buckets.len() - 1;
        let long = tag & 0xF == LONG_CLASS;
        self.long_probes += usize::from(long);
        let mut dist = 0;
        loop {
            let b = &self.buckets[pos];
            let mut m = b.tag_mask(tag);
            while m != 0 {
                let l = m.trailing_zeros() as usize & (LANES - 1);
                let hit = if long {
                    let eq = self.stored_eq(b.words[l], value);
                    self.false_matches += usize::from(!eq);
                    eq
                } else {
                    b.words[l] == word
                };

                if hit {
                    return b.keys[l] - 1;
                }

                m &= m - 1;
            }

            if !b.is_full() {
                return self.insert(pos, dist, tag, word, value);
            }

            pos = (pos + 1) & mask;
            dist += 1;
        }
    }

    #[inline(always)]
    fn stored_eq(&self, word: u64, value: &[u8]) -> bool {
        let (start, len) = (word as u32 as usize, (word >> 32) as usize);
        len == value.len() && bytes_eq(&self.page[start..start + len], value)
    }

    fn insert(&mut self, pos: usize, dist: usize, tag: u32, word: u64, value: &[u8]) -> u32 {
        let key = self.starts.len() as u32;
        self.page
            .extend_from_slice(&(value.len() as u32).to_le_bytes());
        let start = self.page.len();

        if value.len() <= INLINE_LEN {
            // A fixed-size copy of the padded value, cheaper than a variable-length one
            self.page.extend_from_slice(&word.to_le_bytes());
            self.page.truncate(start + value.len());
        } else {
            self.page.extend_from_slice(value);
        }

        self.starts.push(start);
        let b = &mut self.buckets[pos];
        let free = b.first_free();
        b.tags[free] = tag;
        b.keys[free] = key + 1;
        b.words[free] = if tag & 0xF == LONG_CLASS {
            start as u64 | ((value.len() as u64) << 32)
        } else {
            word
        };

        self.max_probe = self.max_probe.max(dist);
        key
    }
}

/// Tags and words of a block of values, between hashing and lookup, and the words of
/// the slots their lookups found.
struct Scratch {
    tags: [u32; BLOCK],
    words: [u64; BLOCK],
    found: [u64; BLOCK],
}

/// Values up to this many bytes are compared by [`ByteDictionary::wide_block`] in one
/// masked word.
const WIDE: usize = 64;

/// The key of a lookup that found no lane, which no value has.
const NO_KEY: u32 = u32::MAX;

/// `WIDE` set bytes, then `WIDE` clear ones: the `WIDE` bytes from `WIDE - len` mask
/// the first `len` bytes of a word.
static WIDE_MASKS: [u8; 2 * WIDE] = {
    let mut m = [0; 2 * WIDE];
    let mut i = 0;
    while i < WIDE {
        m[i] = 0xFF;
        i += 1;
    }

    m
};

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
fn is_zero_128_avx2(x: std::arch::x86_64::__m128i) -> bool {
    std::arch::x86_64::_mm_testz_si128(x, x) != 0
}

/// Equality of two slices of `len` bytes (`16..=32`) via overlapping 16-byte loads.
///
/// # Safety
///
/// `len` is in `16..=32`, and `a` and `b` are readable for `len` bytes.
#[inline(always)]
unsafe fn eq_mid_bytes<C: CpuToken>(a: *const u8, b: *const u8, len: usize, _token: C) -> bool {
    debug_assert!(MID_LENS.contains(&len));
    let tail = len - 16;
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::*;
        // SAFETY: SSE2 is baseline on x86_64 and caller guarantees `len` readable bytes.
        unsafe {
            let dh = _mm_xor_si128(_mm_loadu_si128(a.cast()), _mm_loadu_si128(b.cast()));
            let dt = _mm_xor_si128(
                _mm_loadu_si128(a.add(tail).cast()),
                _mm_loadu_si128(b.add(tail).cast()),
            );
            let d = _mm_or_si128(dh, dt);
            if C::HAS_AVX2 {
                is_zero_128_avx2(d)
            } else {
                _mm_movemask_epi8(_mm_cmpeq_epi8(d, _mm_setzero_si128())) == 0xffff
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    // SAFETY: caller guarantees `len` readable bytes at `a` and `b`.
    unsafe {
        let ah = a.cast::<u128>().read_unaligned();
        let at = a.add(tail).cast::<u128>().read_unaligned();
        let bh = b.cast::<u128>().read_unaligned();
        let bt = b.add(tail).cast::<u128>().read_unaligned();
        ((ah ^ bh) | (at ^ bt)) == 0
    }
}

/// Whether the `len` bytes at `a[i..]` and `b[j..]` are equal, `len <= WIDE`.
///
/// # Safety
///
/// `i + WIDE <= a.len()` and `j + WIDE <= b.len()`.
#[inline(always)]
unsafe fn masked_eq(a: &[u8], i: usize, b: &[u8], j: usize, len: usize) -> bool {
    debug_assert!(len <= WIDE && i + WIDE <= a.len() && j + WIDE <= b.len());
    let words = |w: &[u8; WIDE]| -> [u64; WIDE / 8] {
        std::array::from_fn(|k| u64::from_ne_bytes(w[8 * k..8 * k + 8].try_into().unwrap()))
    };

    // SAFETY: the caller guarantees `WIDE` bytes at both; `[u8; WIDE]` has alignment 1
    let (x, y) = unsafe {
        (
            a.as_ptr().add(i).cast::<[u8; WIDE]>().read_unaligned(),
            b.as_ptr().add(j).cast::<[u8; WIDE]>().read_unaligned(),
        )
    };

    let (x, y) = (words(&x), words(&y));
    let m = words(WIDE_MASKS[WIDE - len..].first_chunk::<WIDE>().unwrap());
    (0..WIDE / 8).fold(0, |d, k| d | ((x[k] ^ y[k]) & m[k])) == 0
}

/// The value before the next one to hash.
#[derive(Debug, Clone, Copy)]
struct Prev {
    len: usize,
    a: u64,
    b: u64,
    start: usize,
}

impl Prev {
    /// The last value of `spans`.
    fn after<S: Spans>(spans: S, data: &[u8]) -> Self {
        let mut p = Self::default();

        if let Some(last) = spans.count().checked_sub(1) {
            let (s, e) = spans.span(last);
            let len = e - s;
            (p.len, p.start) = (len, s);

            if len <= SHORT_LEN {
                (p.a, p.b) = short_words(data, s, len);
            }
        }

        p
    }
}

impl Default for Prev {
    fn default() -> Self {
        Self {
            len: usize::MAX,
            a: 0,
            b: 0,
            start: 0,
        }
    }
}

/// Computes the tags and words of the values of `offsets`.
///
/// With `RUNS`, a value equal to the one before it gets [`SAME_AS_PREVIOUS`] instead,
/// which skips its hash and lookup but costs a branch that only predicts well in runs.
#[inline(never)]
fn hash_block<S: Spans, const RUNS: bool>(
    seed: &Seed,
    full: bool,
    spans: S,
    data: &[u8],
    Scratch { tags, words, .. }: &mut Scratch,
    prev: &mut Prev,
) {
    let seed = *seed;
    let mut p = *prev;
    // Every value starts at or before the bound, so if 16 bytes follow it, they follow
    // every value
    let unchecked = spans.start_bound() + 16 <= data.len();
    for (((s, e), t), word) in spans.iter().zip(tags).zip(words) {
        let len = e - s;
        if len <= SHORT_LEN {
            let (a, b) = if unchecked {
                // SAFETY: `s <= spans.start_bound()`, and `unchecked` means that 16 bytes
                // of `data` follow that bound
                unsafe { short_words_unchecked(data, s, len) }
            } else {
                short_words(data, s, len)
            };
            if RUNS {
                if (len, a, b) == (p.len, p.a, p.b) {
                    *t = SAME_AS_PREVIOUS;
                    continue;
                }
                (p.len, p.a, p.b) = (len, a, b);
            }
            *t = tag(hash_short(a, b, len, &seed), len);
            *word = a;
        } else {
            // As in `mid_block`, for the values that span cache lines
            if INPUT_PREFETCH && let Some(p) = data.get(s + INPUT_AHEAD) {
                prefetch(p);
            }
            let value = &data[s..e];
            if RUNS {
                if len == p.len && bytes_eq(value, &data[p.start..p.start + len]) {
                    *t = SAME_AS_PREVIOUS;
                    continue;
                }
                (p.len, p.start) = (len, s);
            }
            *t = tag(hash_long(value, &seed, full), len);
        }
    }
    if !RUNS {
        p = Prev::after(spans, data);
    }
    *prev = p;
}

/// Lengths of the values that [`ByteDictionary::mid_block`] takes.
const MID_LENS: std::ops::RangeInclusive<usize> = SHORT_LEN + 1..=32;

/// Whether every value of `spans`, which hold `data_len` bytes, has [`MID_LENS`] bytes.
fn is_mid<S: Spans>(spans: S, data_len: usize) -> bool {
    let n = spans.count();

    if data_len < MID_LENS.start() * n || data_len > MID_LENS.end() * n {
        return false;
    }

    spans.all_lens_in(*MID_LENS.start(), *MID_LENS.end())
}

/// The little-endian words of the 16 bytes at `at` of `data`.
///
/// # Safety
///
/// `at + 16 <= data.len()`.
#[inline(always)]
unsafe fn load16(data: &[u8], at: usize) -> [u64; 2] {
    debug_assert!(at + 16 <= data.len());

    // SAFETY: the caller guarantees the 16 bytes are in `data`, and `[u8; 16]` has
    // alignment 1
    let w = unsafe { data.as_ptr().add(at).cast::<[u8; 16]>().read_unaligned() };
    [
        u64::from_le_bytes(w[..8].try_into().unwrap()),
        u64::from_le_bytes(w[8..].try_into().unwrap()),
    ]
}

/// Whether most values of a block equal the value before them, from a sample.
fn looks_like_runs<S: Spans>(spans: S, data: &[u8]) -> bool {
    const SAMPLES: usize = 8;
    const MAX_MISSES: usize = SAMPLES - (SAMPLES * 3).div_ceil(4);
    let n = spans.count();

    if n < 2 * SAMPLES {
        return false;
    }

    let step = n / SAMPLES;
    let mut misses = 0usize;
    for k in 0..SAMPLES {
        let i = k * step;
        let (s0, e0) = spans.span(i);
        let (s1, e1) = spans.span(i + 1);
        if e0 - s0 != e1 - s1 || !bytes_eq(&data[s0..e0], &data[s1..e1]) {
            misses += 1;
            if misses > MAX_MISSES {
                return false;
            }
        }
    }

    true
}

/// The tag of a value of `len` bytes with hash `h`: 28 hash bits and the class.
///
/// The low half of a multiply-fold hash mixes in the well-mixed high product bits.
#[inline(always)]
fn tag(h: u64, len: usize) -> u32 {
    let class = if len <= INLINE_LEN {
        len as u32 + 1
    } else {
        LONG_CLASS
    };

    (h as u32 & !0xF) | class
}

/// Equality of two slices of the same length, longer than [`INLINE_LEN`] bytes.
#[inline(always)]
fn bytes_eq(a: &[u8], b: &[u8]) -> bool {
    let len = a.len();

    if len != b.len() || len < 8 {
        return short_eq(a, b);
    }

    let r8 = |v: &[u8], at: usize| u64::from_le_bytes(v[at..at + 8].try_into().unwrap());

    if len <= 16 {
        return ((r8(a, 0) ^ r8(b, 0)) | (r8(a, len - 8) ^ r8(b, len - 8))) == 0;
    }

    let r16 = |v: &[u8], at: usize| u128::from_le_bytes(v[at..at + 16].try_into().unwrap());

    if len <= 32 {
        return ((r16(a, 0) ^ r16(b, 0)) | (r16(a, len - 16) ^ r16(b, len - 16))) == 0;
    }

    bytes_eq_long(a, b)
}

#[inline(always)]
fn bytes_eq_long(a: &[u8], b: &[u8]) -> bool {
    let len = a.len();
    debug_assert_eq!(len, b.len());
    debug_assert!(len > 32);
    let r16 = |v: &[u8], at: usize| u128::from_le_bytes(v[at..at + 16].try_into().unwrap());
    let x32 = |p: usize| (r16(a, p) ^ r16(b, p)) | (r16(a, p + 16) ^ r16(b, p + 16));

    if len <= 64 {
        return (x32(0) | x32(len - 32)) == 0;
    }

    let x64 = |x: &[u8; 64], y: &[u8; 64]| {
        (0..4).fold(0, |d, k| {
            let r = |v: &[u8; 64]| u128::from_le_bytes(v[16 * k..16 * k + 16].try_into().unwrap());
            d | (r(x) ^ r(y))
        })
    };

    let (ac, _) = a.as_chunks::<64>();
    let (bc, _) = b.as_chunks::<64>();

    for (x, y) in ac.iter().zip(bc) {
        if x64(x, y) != 0 {
            return false;
        }
    }

    len.is_multiple_of(64) || (x32(len - 64) | x32(len - 32)) == 0
}

#[cold]
fn short_eq(a: &[u8], b: &[u8]) -> bool {
    a == b
}

fn view_value<'data>(view: u128, len: usize, buffers: &[&'data [u8]]) -> Result<&'data [u8]> {
    let index = (view >> 64) as u32 as usize;
    let offset = (view >> 96) as u32 as usize;
    offset
        .checked_add(len)
        .and_then(|end| buffers.get(index)?.get(offset..end))
        .ok_or_else(|| ParquetError::general("invalid byte view"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_sizes::{StdRng, lengths, or_miri};
    use arrow_array::{Array, BinaryViewArray};
    use arrow_buffer::Buffer;
    use rand::prelude::*;
    use std::collections::HashMap;

    /// Interns `values` with `dict` in calls of `call_len` values and checks the keys and
    /// page against a `HashMap` model.
    struct Model {
        map: HashMap<Vec<u8>, u32>,
        order: Vec<Vec<u8>>,
    }

    impl Model {
        fn new() -> Self {
            Self {
                map: HashMap::new(),
                order: Vec::new(),
            }
        }

        fn key(&mut self, v: &[u8]) -> u32 {
            let next = self.order.len() as u32;
            *self.map.entry(v.to_vec()).or_insert_with(|| {
                self.order.push(v.to_vec());
                next
            })
        }

        fn check(&self, dict: &ByteDictionary) {
            assert_eq!(dict.len(), self.order.len());
            let mut page = dict.page_bytes();
            for (key, v) in self.order.iter().enumerate() {
                assert_eq!(dict.value(key as u32), v.as_slice());
                let len = u32::from_le_bytes(page[..4].try_into().unwrap()) as usize;
                assert_eq!(&page[4..4 + len], v.as_slice());
                page = &page[4 + len..];
            }

            assert!(page.is_empty());
        }
    }

    fn intern_all<O: Offset>(
        dict: &mut ByteDictionary,
        model: &mut Model,
        values: &[Vec<u8>],
        skip: usize,
        call_len: usize,
    ) {
        let mut data = vec![0xEEu8; skip];
        let mut offsets = vec![O::usize_as(skip)];
        for v in values {
            data.extend_from_slice(v);
            offsets.push(O::usize_as(data.len()));
        }

        // An allocation of exactly the values, so that over-reads past the end of the
        // last one reach past the allocation, where a checking allocator catches them
        let data = data.into_boxed_slice();
        let mut keys = vec![u32::MAX];
        for start in (0..values.len()).step_by(call_len.max(1)) {
            let end = (start + call_len).min(values.len());
            dict.intern_offsets(&offsets[start..=end], &data, &mut keys)
                .unwrap();
        }

        assert_eq!(keys.len(), values.len() + 1);
        assert_eq!(keys[0], u32::MAX);

        for (v, &k) in values.iter().zip(&keys[1..]) {
            assert_eq!(k, model.key(v), "value {v:?}");
        }

        model.check(dict);
    }

    fn random_values(rng: &mut StdRng, n: usize, distinct: usize, max_len: usize) -> Vec<Vec<u8>> {
        let pool: Vec<Vec<u8>> = (0..distinct)
            .map(|_| {
                let len = rng.random_range(0..=max_len);
                (0..len).map(|_| rng.random_range(0..4u8)).collect()
            })
            .collect();

        (0..n)
            .map(|_| pool[rng.random_range(0..distinct)].clone())
            .collect()
    }

    /// The vector lane searches against scalar ones, on buckets of every fill with
    /// repeated tags and words.
    #[test]
    fn bucket_lookups_match_scalar() {
        let mut rng = StdRng::seed_from_u64(17);
        for i in 0..or_miri(20_000, 100) {
            // Under Miri every fill in turn
            let fill = or_miri(rng.random_range(0..=LANES), i % (LANES + 1));
            let mut b = Bucket::default();
            for l in 0..fill {
                b.tags[l] = (rng.random_range(1..4) << 4) | rng.random_range(1..3);
                b.keys[l] = rng.random_range(1..1000);
                b.words[l] = [0, 1, 1 << 32, u64::MAX][rng.random_range(0..4)];
            }

            let tag = (rng.random_range(0..4) << 4) | rng.random_range(1..3);
            let word = [0, 1, 1 << 32, u64::MAX][rng.random_range(0..4)];
            let lanes = (0..LANES).filter(|&l| b.tags[l] == tag);
            assert_eq!(b.find_tag(tag), lanes.max().map_or(0, |l| l as u32 + 1));

            let hits: Vec<usize> = (0..LANES)
                .filter(|&l| b.tags[l] == tag && b.words[l] == word)
                .collect();

            // Stored inline values are distinct, so at most one lane matches
            if hits.len() <= 1 {
                let want = hits.first().map(|&l| b.keys[l] - 1);
                assert_eq!(
                    b.find_inline::<false>(tag, word),
                    want,
                    "{b:?} {tag} {word}"
                );
                assert_eq!(b.find_inline::<true>(tag, word), want, "{b:?} {tag} {word}");
            }
        }
    }

    #[test]
    fn random_against_model() {
        let mut rng = StdRng::seed_from_u64(9);
        let cases = or_miri(
            vec![
                (0, 1, 4),
                (1, 1, 0),
                (1000, 3, 2),
                (5000, 100, 9),
                (5000, 1000, 17),
                (20_000, 20_000, 40),
                (3000, 50, 300),
            ],
            vec![
                (0, 1, 4),
                (1, 1, 0),
                (100, 3, 2),
                (100, 50, 9),
                (100, 50, 17),
                (260, 260, 40),
                (50, 20, 300),
            ],
        );
        for (n, distinct, max_len) in cases {
            for call_len in or_miri(vec![1, 7, 128, 129, 4096], vec![4096]) {
                let values = random_values(&mut rng, n, distinct, max_len);
                let mut dict = ByteDictionary::new();
                let mut model = Model::new();
                intern_all::<i32>(&mut dict, &mut model, &values, 0, call_len);
                intern_all::<i64>(&mut dict, &mut model, &values, 3, call_len);
            }
        }
    }

    /// A sparse clear after sets of values of every size, a large one among
    /// them, leaves a table as empty as a full clear, and as usable.
    #[test]
    fn sparse_clears_empty_the_table() {
        let mut rng = StdRng::seed_from_u64(19);
        let mut dict = ByteDictionary::new();
        // Under Miri no large set: only the last one below, of more than 512
        // distinct values, fills an eighth of the table
        let cases = or_miri(
            vec![
                (20_000, 20_000, 30),
                (10, 5, 20),
                (300, 300, 3),
                (1, 1, 0),
                (5000, 4000, 40),
                (0, 1, 1),
                (50, 50, 12),
            ],
            vec![
                (60, 60, 30),
                (10, 5, 20),
                (50, 50, 3),
                (1, 1, 0),
                (0, 1, 1),
                (50, 50, 12),
            ],
        );
        for (n, distinct, max_len) in cases {
            let values = random_values(&mut rng, n, distinct, max_len);
            let mut model = Model::new();
            intern_all::<i32>(&mut dict, &mut model, &values, 0, 128);
            assert_findable(&dict);
            let buckets = dict.buckets.len();
            dict.clear_sparse();
            assert_eq!(dict.buckets.len(), buckets);
            assert!(dict.buckets.iter().all(|b| b.tags == [0; LANES]));
            assert!(dict.is_empty() && dict.page_bytes().is_empty());
        }
        // Full hashing, and the table cleared in full when the values fill it. Under
        // Miri fewer values drawn from the 2000, still more than 512 distinct ones
        let values = random_values(&mut rng, or_miri(2000, 700), 2000, 40);
        let mut model = Model::new();
        force_full_hash(&mut dict);
        intern_all::<i32>(&mut dict, &mut model, &values, 0, 128);
        assert_findable(&dict);
        dict.clear_sparse();
        assert!(dict.buckets.iter().all(|b| b.tags == [0; LANES]));
        let mut model = Model::new();
        // Under Miri a part of them
        let again = &values[..or_miri(values.len(), 100)];
        intern_all::<i64>(&mut dict, &mut model, again, 2, 7);
        assert_findable(&dict);
    }

    #[test]
    fn every_length() {
        // Values of each length 0..=40 sharing heads and tails, and zero bytes that
        // padding could confuse with absent bytes
        let mut values = Vec::new();
        for len in 0..=40usize {
            for fill in [0u8, 1, b'a'] {
                values.push(vec![fill; len]);

                if len > 0 {
                    let mut v = vec![fill; len];
                    v[len / 2] ^= 0x80;
                    values.push(v);
                }
            }
        }

        let rev: Vec<_> = values.iter().rev().cloned().collect();
        values.extend(rev);

        for skip in or_miri(vec![0, 1, 15], vec![1]) {
            let mut dict = ByteDictionary::new();
            let mut model = Model::new();
            intern_all::<i32>(&mut dict, &mut model, &values, skip, 100);
            // The tail of `data` (no 16 readable bytes) must hash like the rest
            intern_all::<i32>(&mut dict, &mut model, &values[..3], 0, 3);
        }
    }

    #[test]
    #[cfg_attr(
        miri,
        ignore = "interns 140 000 distinct values; the growth it repeats is safe code, and \
                  `mid_lengths` and `mixed_lengths` run the lookups of tables large enough \
                  to prefetch from, made by `reserve`"
    )]
    fn many_distinct_and_clear() {
        let values: Vec<Vec<u8>> = (0..70_000u32)
            .map(|i| {
                let mut v = vec![b'x'; 20];
                v[..4].copy_from_slice(&i.to_le_bytes());
                v
            })
            .chain((0..70_000u32).map(|i| i.to_be_bytes().to_vec()))
            .collect();

        let mut dict = ByteDictionary::new();
        let mut model = Model::new();
        intern_all::<i32>(&mut dict, &mut model, &values, 0, 4096);
        intern_all::<i64>(&mut dict, &mut model, &values, 0, 1000);
        assert_eq!(dict.len(), 140_000);
        assert_eq!(crate::rle::key_bit_width(dict.len()), 18);
        assert!(dict.max_probe_len() < 100, "{}", dict.max_probe_len());
        dict.clear();
        assert!(dict.is_empty());
        let mut model = Model::new();
        intern_all::<i32>(&mut dict, &mut model, &values[1000..2000], 0, 64);
        let mut model = Model::new();
        dict.clear();
        intern_all::<i32>(&mut dict, &mut model, &values[..10], 0, 64);
    }

    #[test]
    fn runs_mixed_with_random() {
        let mut rng = StdRng::seed_from_u64(11);
        for max_len in or_miri(vec![6, 14, 40], vec![6, 40]) {
            let pool = random_values(&mut rng, 50, 50, max_len);
            let mut values = Vec::new();
            for _ in 0..or_miri(200, 8) {
                let v = &pool[rng.random_range(0..pool.len())];
                let run = if rng.random_bool(0.5) {
                    rng.random_range(1..300)
                } else {
                    1
                };

                values.extend(std::iter::repeat_n(v.clone(), run));
            }

            // Runs of known values that start in a block of distinct values
            for k in 0..or_miri(20, 2) {
                values.extend(pool.iter().skip(k % 7).cloned());
                values.extend(std::iter::repeat_n(pool[k].clone(), or_miri(500, 300)));
            }

            for call_len in or_miri(vec![100, 128, 1000, 100_000], vec![128]) {
                let mut dict = ByteDictionary::new();
                let mut model = Model::new();
                intern_all::<i32>(&mut dict, &mut model, &values, 0, call_len);
            }
        }
    }

    #[test]
    fn shared_head_and_tail() {
        // Long values that differ only in the middle collide under the partial hash.
        // Under Miri a first call of just enough of them for the switch, at the start
        // of the next
        let values: Vec<Vec<u8>> = (0..or_miri(5000u32, 64))
            .map(|i| format!("https://example.com/api/{i:08}/details/index.html").into_bytes())
            .collect();

        let mut dict = ByteDictionary::new();
        let mut model = Model::new();
        intern_all::<i32>(&mut dict, &mut model, &values, 0, or_miri(1000, 50));
        assert!(dict.full_hash);
        intern_all::<i64>(&mut dict, &mut model, &values, 0, 4096);
        assert!(dict.max_probe_len() < 16, "{}", dict.max_probe_len());
        dict.clear();
        assert!(!dict.full_hash);
        let mut model = Model::new();
        intern_all::<i32>(&mut dict, &mut model, &values[..10], 0, 3);
    }

    /// Checks that a lookup of every stored value under the current hashing finds it:
    /// its tag is the one lookups compute, and it is within `max_probe` buckets of its
    /// home with only full buckets in between. Also that every key is stored once.
    fn assert_findable(dict: &ByteDictionary) {
        let mask = dict.buckets.len().wrapping_sub(1);
        let mut seen = vec![false; dict.len()];
        for (pos, b) in dict.buckets.iter().enumerate() {
            let used = b.first_free();
            assert!(b.tags[used..].iter().all(|&t| t == 0), "bucket {pos}");

            for l in 0..used {
                let key = b.keys[l] as usize - 1;
                assert!(!std::mem::replace(&mut seen[key], true), "key {key} twice");
                let value = dict.value(key as u32);
                let len = value.len();
                let (h, word) = hash_bytes(value, &dict.seed, dict.full_hash);
                assert_eq!(b.tags[l], tag(h, len), "tag of {len} bytes");

                if len <= INLINE_LEN {
                    assert_eq!(b.words[l], word);
                } else {
                    assert_eq!(b.words[l], dict.starts[key] as u64 | ((len as u64) << 32));
                }

                let home = dict.home(b.tags[l]);
                let dist = pos.wrapping_sub(home) & mask;
                assert!(dist <= dict.max_probe, "{dist} > {}", dict.max_probe);
                assert!((0..dist).all(|d| dict.buckets[(home + d) & mask].is_full()));
            }
        }

        assert!(seen.iter().all(|&s| s), "keys missing from the table");
    }

    /// As if many lookups had matched a tag but not the value, so that the next
    /// capacity check switches to full hashing.
    fn force_full_hash(dict: &mut ByteDictionary) {
        dict.false_matches = MIN_FALSE_MATCHES + dict.long_probes / 8 + 1;
    }

    /// Looks up every value of `model` through offsets and views, which must find
    /// their keys without adding any.
    fn look_up_all(dict: &mut ByteDictionary, model: &mut Model, call_len: usize) {
        let values = model.order.clone();
        intern_all::<i32>(dict, model, &values, 0, call_len);
        intern_all::<i64>(dict, model, &values, 5, call_len);
        let array = BinaryViewArray::from_iter_values(values.iter());
        let mut keys = Vec::new();
        dict.intern_views(array.views(), array.data_buffers(), &mut keys)
            .unwrap();
        assert!(keys.iter().copied().eq(0..values.len() as u32));
        model.check(dict);
    }

    /// Distinct values of every length 0..=80, several per length, sharing heads and
    /// tails within a length.
    fn every_length_to_80() -> Vec<Vec<u8>> {
        let mut values = Vec::new();
        for len in lengths(0..=80) {
            for fill in [0u8, b'a', 0xFF] {
                values.push(vec![fill; len]);

                // Under Miri only the middle one, which keeps the head and tail
                for at in or_miri(vec![0, len / 2, len.saturating_sub(1)], vec![len / 2]) {
                    if len > 0 {
                        let mut v = vec![fill; len];
                        v[at] ^= 0x41;
                        values.push(v);
                    }
                }
            }
        }

        values
    }

    /// Distinct values of 4 to 80 bytes, starting with their index.
    fn numbered(rng: &mut StdRng, range: std::ops::Range<u32>) -> Vec<Vec<u8>> {
        range
            .map(|i| {
                let mut v = i.to_le_bytes().to_vec();
                let len = rng.random_range(4..=80);
                v.resize(len, b'x');
                v
            })
            .collect()
    }

    #[test]
    fn full_hash_switch_keeps_values_findable() {
        let mut rng = StdRng::seed_from_u64(17);
        let mixed = every_length_to_80();

        // Up to and past the first growth of the table at 2048 values, and several
        for filler in or_miri(vec![0, 100, 1700, 2100, 5000, 20_000], vec![0]) {
            for call_len in or_miri(vec![1, 100, 4096], vec![100]) {
                let mut values = mixed.clone();
                values.extend(numbered(&mut rng, 0..filler));
                values.shuffle(&mut rng);
                let mut dict = ByteDictionary::new();
                let mut model = Model::new();
                intern_all::<i32>(&mut dict, &mut model, &values, 0, call_len);
                assert!(!dict.full_hash);
                assert_findable(&dict);
                // `look_up_all` passes the full table to `intern_views` in `BLOCK`-sized
                // chunks; match that headroom first so `bits` stays fixed across the probe
                // when `call_len < BLOCK` left `len` within `BLOCK` of half capacity.
                dict.reserve(BLOCK);
                let (len, bits) = (dict.len(), dict.bits);

                force_full_hash(&mut dict);
                look_up_all(&mut dict, &mut model, call_len);
                assert!(dict.full_hash);
                assert_eq!((dict.len(), dict.bits), (len, bits));
                assert_findable(&dict);

                // Inserts and growth after the switch. Under Miri fewer inserts, and
                // the growth from `reserve`, which rebuilds the table as an insert
                // past half its slots does
                let count = or_miri(2 * len as u32 + 1000, 40);
                let more = numbered(&mut rng, 1 << 20..(1 << 20) + count);
                if cfg!(miri) {
                    dict.reserve(2 << bits);
                }
                intern_all::<i32>(&mut dict, &mut model, &more, 0, call_len);
                intern_all::<i32>(&mut dict, &mut model, &mixed, 0, call_len);
                assert!(dict.bits > bits);
                assert_findable(&dict);
                look_up_all(&mut dict, &mut model, call_len);

                dict.clear();
                assert!(!dict.full_hash && dict.is_empty());
                assert_findable(&dict);
                let mut model = Model::new();
                intern_all::<i32>(&mut dict, &mut model, &values, 0, call_len);
                assert_findable(&dict);

                // The switch through `reserve`, with no lookup after it
                force_full_hash(&mut dict);
                dict.reserve(1);
                assert!(dict.full_hash);
                assert_findable(&dict);
                look_up_all(&mut dict, &mut model, call_len);
            }
        }
    }

    #[test]
    fn full_hash_switch_from_lookups_with_medium_values() {
        // Long values sharing heads and tails switch to full hashing on their own, in a
        // dictionary that already holds values of 9 to 15 bytes
        let medium = or_miri(100, 20);
        let mut values: Vec<Vec<u8>> = (0..medium)
            .map(|i| format!("medium-{i:04}").into_bytes())
            .collect();

        // Under Miri just enough of them in the first call for the switch
        values
            .extend((0..or_miri(5000u32, 64)).map(|i| {
                format!("https://example.com/api/{i:08}/details/index.html").into_bytes()
            }));
        values.extend(every_length_to_80());
        values.extend((0..medium).map(|i| format!("medium-{i:04}").into_bytes()));

        // Under Miri a call of fewer values than there are, for a second check
        for call_len in or_miri(vec![1000, 100_000], vec![100]) {
            let mut dict = ByteDictionary::new();
            let mut model = Model::new();
            intern_all::<i32>(&mut dict, &mut model, &values, 0, call_len);
            assert!(dict.full_hash);
            assert_findable(&dict);
            look_up_all(&mut dict, &mut model, call_len);
        }
    }

    #[test]
    fn colliding_hashes() {
        // Force every value onto one hash: correctness must not depend on the hash
        let values: Vec<Vec<u8>> = (0..or_miri(300u32, 100))
            .map(|i| i.to_le_bytes()[..2].to_vec())
            .collect();
        let mut dict = ByteDictionary::new();
        let mut keys = Vec::new();
        dict.ensure_capacity(600).unwrap();
        let mut model = Model::new();
        for v in values.iter().chain(&values) {
            let (_, word) = hash_bytes(v, &dict.seed, true);
            keys.push(dict.find_or_insert(tag(42, v.len()), word, v));
            assert_eq!(*keys.last().unwrap(), model.key(v));
        }

        let long: Vec<Vec<u8>> = (0..or_miri(200u32, 60))
            .map(|i| vec![i as u8; 9 + i as usize % 3])
            .collect();

        for v in long.iter().chain(&long) {
            keys.push(dict.find_or_insert(tag(42, v.len()), 0, v));
            assert_eq!(*keys.last().unwrap(), model.key(v));
        }

        model.check(&dict);
        // A chain of all the values, of a quarter as many buckets
        assert!(dict.max_probe_len() >= or_miri(100, 30));
    }

    #[test]
    fn views_match_offsets() {
        let mut rng = StdRng::seed_from_u64(5);
        let mut values = random_values(&mut rng, or_miri(5000, 250), or_miri(700, 60), 30);
        values.extend(random_values(
            &mut rng,
            or_miri(3000, 150),
            or_miri(300, 30),
            100,
        ));
        let array = BinaryViewArray::from_iter_values(values.iter());
        let mut dict = ByteDictionary::new();
        let mut keys = Vec::new();
        dict.intern_views(array.views(), array.data_buffers(), &mut keys)
            .unwrap();
        let mut model = Model::new();
        for (v, &k) in values.iter().zip(&keys) {
            assert_eq!(k, model.key(v));
        }

        model.check(&dict);

        // Same dictionary through offsets gives the same keys
        intern_all::<i32>(&mut dict, &mut model, &values, 0, 999);
        assert_eq!(array.len(), keys.len());
    }

    /// Interns `values` from a buffer of exactly their bytes through `pairs` of every
    /// value in `order`, in calls of `call_len`, and checks the keys against `model`.
    fn intern_pairs_all(
        dict: &mut ByteDictionary,
        model: &mut Model,
        values: &[Vec<u8>],
        order: &[usize],
        call_len: usize,
    ) {
        let mut data = Vec::new();
        let mut ranges = Vec::new();
        for v in values {
            ranges.push([data.len() as u32, (data.len() + v.len()) as u32]);
            data.extend_from_slice(v);
        }

        let data = data.into_boxed_slice();
        let pairs: Vec<[u32; 2]> = order.iter().map(|&i| ranges[i]).collect();
        let mut keys = Vec::new();
        for chunk in pairs.chunks(call_len.max(1)) {
            dict.intern_pairs(chunk, &data, &mut keys).unwrap();
        }

        assert_eq!(keys.len(), order.len());

        for (&i, &k) in order.iter().zip(&keys) {
            assert_eq!(k, model.key(&values[i]), "value {:?}", values[i]);
        }

        model.check(dict);
    }

    #[test]
    fn pairs_against_model() {
        let mut rng = StdRng::seed_from_u64(21);
        let cases = or_miri(
            vec![
                (3000, 40, 7),
                (3000, 500, 20),
                (5000, 3000, 32),
                (2000, 100, 90),
            ],
            vec![(100, 40, 7), (100, 60, 20), (260, 200, 32), (100, 50, 90)],
        );
        for (n, distinct, max_len) in cases {
            let values = random_values(&mut rng, n, distinct, max_len);

            for call_len in or_miri(vec![1, 9, 256, 1000, 5000], vec![256]) {
                let mut dict = ByteDictionary::new();
                let mut model = Model::new();

                // The valid rows of a column with nulls, in order
                let valid: Vec<usize> = (0..n).filter(|_| rng.random_bool(0.9)).collect();
                intern_pairs_all(&mut dict, &mut model, &values, &valid, call_len);

                // Any ranges: repeated, out of order, overlapping values
                let any: Vec<usize> = (0..n).map(|_| rng.random_range(0..n)).collect();
                intern_pairs_all(&mut dict, &mut model, &values, &any, call_len);
                assert_findable(&dict);
            }
        }
    }

    /// Distinct values of 16 to 32 bytes that share heads, tails or both and differ in
    /// one byte, so that only their head and tail words tell them apart.
    fn mid_values(rng: &mut StdRng, n: usize) -> Vec<Vec<u8>> {
        let mut seen = std::collections::HashSet::new();
        let mut values = Vec::new();
        while values.len() < n {
            let len = rng.random_range(16..=32);
            let mut v = vec![b'm'; len];
            let at = rng.random_range(0..len);
            v[at] = rng.random_range(0..4u8);

            if rng.random_bool(0.3) {
                v[rng.random_range(0..len)] = rng.random();
            }

            if seen.insert(v.clone()) {
                values.push(v);
            }
        }

        values
    }

    #[test]
    fn mid_lengths() {
        let mut rng = StdRng::seed_from_u64(23);

        // Small tables, and one that with its page exceeds `MID_PREFETCH_BYTES`.
        // Under Miri a few values in a table as large, from `reserve`
        let (cases, reserve) = or_miri((vec![10, 600, 12_000], 0), (vec![30], 5000));
        for distinct in cases {
            let pool = mid_values(&mut rng, distinct);
            let values: Vec<Vec<u8>> = (0..3 * distinct.max(or_miri(3000, 30)))
                .map(|_| pool[rng.random_range(0..distinct)].clone())
                .collect();

            for call_len in or_miri(vec![256, 1000, 100_000], vec![256]) {
                for skip in or_miri(vec![0, 3], vec![3]) {
                    let mut dict = ByteDictionary::new();
                    if reserve > 0 {
                        dict.reserve(reserve);
                    }
                    let mut model = Model::new();
                    intern_all::<i32>(&mut dict, &mut model, &values, skip, call_len);
                    assert_findable(&dict);

                    // Every stored value again, from a buffer that ends where the last
                    // value ends
                    look_up_all(&mut dict, &mut model, call_len);
                    let order: Vec<usize> = (0..values.len()).rev().collect();
                    intern_pairs_all(&mut dict, &mut model, &values, &order, call_len);

                    // Lookups after switching to full hashing, then more values
                    force_full_hash(&mut dict);
                    look_up_all(&mut dict, &mut model, call_len);
                    assert!(dict.full_hash);
                    assert_findable(&dict);
                    let more = mid_values(&mut rng, or_miri(500, 50));
                    intern_all::<i64>(&mut dict, &mut model, &more, 1, call_len);
                    assert_findable(&dict);
                }
            }
        }

        // Blocks of 16 to 32 bytes next to blocks of other lengths, values straddling
        // the class boundaries
        let mut values = Vec::new();
        for round in 0..or_miri(40, 4) {
            let lens: &[usize] = match round % 4 {
                0 => &[16, 32],
                1 => &[15, 16, 17],
                2 => &[31, 32, 33],
                _ => &[20, 24, 28],
            };

            for k in 0..or_miri(300, 40) {
                let len = lens[k % lens.len()];
                let mut v = vec![b'x'; len];
                v[k % len] = (k / len) as u8;
                values.push(v);
            }
        }

        for call_len in or_miri(vec![256, 300, 4096], vec![40]) {
            let mut dict = ByteDictionary::new();
            let mut model = Model::new();
            intern_all::<i32>(&mut dict, &mut model, &values, 0, call_len);
            assert_findable(&dict);
            look_up_all(&mut dict, &mut model, call_len);
        }
    }

    /// The views of `values`, whose long values are spread over `nbuf` buffers of
    /// exactly their bytes, some stored once for several views.
    fn views_of(rng: &mut StdRng, values: &[Vec<u8>], nbuf: usize) -> (Vec<u128>, Vec<Buffer>) {
        let mut bufs = vec![Vec::new(); nbuf];
        let mut views = Vec::new();
        for v in values {
            let mut bytes = [0u8; 16];
            bytes[..4].copy_from_slice(&(v.len() as u32).to_le_bytes());

            if v.len() <= 12 {
                bytes[4..4 + v.len()].copy_from_slice(v);
            } else {
                let b = rng.random_range(0..nbuf);
                let buf: &mut Vec<u8> = &mut bufs[b];
                let earlier = buf
                    .len()
                    .checked_sub(v.len())
                    .filter(|&p| buf[p..] == v[..]);
                let off = match earlier {
                    Some(p) if rng.random_bool(0.5) => p,
                    _ => {
                        buf.extend_from_slice(v);
                        buf.len() - v.len()
                    }
                };

                bytes[4..8].copy_from_slice(&v[..4]);
                bytes[8..12].copy_from_slice(&(b as u32).to_le_bytes());
                bytes[12..].copy_from_slice(&(off as u32).to_le_bytes());
            }

            views.push(u128::from_le_bytes(bytes));
        }

        let buffers = bufs
            .into_iter()
            .map(|b| Buffer::from(b.into_boxed_slice().into_vec()))
            .collect();

        (views, buffers)
    }

    /// Interns `values` through their views in calls of `call_len`, and checks the keys
    /// against `model`.
    fn intern_views_all(
        rng: &mut StdRng,
        dict: &mut ByteDictionary,
        model: &mut Model,
        values: &[Vec<u8>],
        call_len: usize,
    ) {
        let nbuf = rng.random_range(1..5);
        let (views, buffers) = views_of(rng, values, nbuf);
        let mut keys = vec![u32::MAX];
        for chunk in views.chunks(call_len.max(1)) {
            dict.intern_views(chunk, &buffers, &mut keys).unwrap();
        }

        assert_eq!(keys.len(), values.len() + 1);

        for (v, &k) in values.iter().zip(&keys[1..]) {
            assert_eq!(k, model.key(v), "value {v:?}");
        }

        model.check(dict);
    }

    /// Values of `lens` bytes that share all but one of their bytes, often a late one.
    fn late_values(rng: &mut StdRng, n: usize, lens: &[usize]) -> Vec<Vec<u8>> {
        (0..n)
            .map(|_| {
                let len = lens[rng.random_range(0..lens.len())];
                let mut v = vec![b'v'; len];
                if len > 0 {
                    let at = match rng.random_bool(0.5) {
                        true => len - 1 - rng.random_range(0..len.min(3)),
                        false => rng.random_range(0..len),
                    };
                    v[at] = rng.random_range(0..8u8);
                }
                v
            })
            .collect()
    }

    #[test]
    fn views_match_offsets_in_mid_and_mixed_blocks() {
        const BOUNDARIES: &[usize] = &[0, 5, 12, 13, 15, 16, 17, 31, 32, 33, 63, 64, 65];
        let mut rng = StdRng::seed_from_u64(31);

        // Small tables, and one that with its page exceeds `MID_PREFETCH_BYTES`
        for distinct in or_miri(vec![10, 600, 12_000], vec![25]) {
            let mid = mid_values(&mut rng, distinct);
            let mixed = late_values(&mut rng, distinct, BOUNDARIES);
            let edges = late_values(&mut rng, distinct, &[16, 17, 31, 32]);

            // Runs of whole blocks of 16 to 32 bytes between runs of other lengths,
            // at and off block boundaries
            let mut values = Vec::new();
            // Under Miri runs of at most 257 values
            while values.len() < 3 * distinct.max(or_miri(3000, 60)) {
                let n = [256, 255, 257, 512, 100, 1000][rng.random_range(0..or_miri(6, 3))];
                let pool = [&mid, &mixed, &edges][rng.random_range(0..3)];
                values.extend((0..n).map(|_| pool[rng.random_range(0..pool.len())].clone()));
            }

            for call_len in or_miri(vec![1, 255, 256, 1000, values.len()], vec![256]) {
                let mut dict = ByteDictionary::new();
                let mut model = Model::new();
                intern_views_all(&mut rng, &mut dict, &mut model, &values, call_len);
                assert_findable(&dict);

                // The same values through offsets find the same keys
                intern_all::<i32>(&mut dict, &mut model, &values, 0, call_len);

                // Sliced views, after full hashing
                force_full_hash(&mut dict);
                intern_views_all(&mut rng, &mut dict, &mut model, &values[7..], call_len);
                assert!(dict.full_hash);
                assert_findable(&dict);
            }

            // A dictionary built from offsets finds every value through views
            let mut dict = ByteDictionary::new();
            let mut model = Model::new();
            intern_all::<i32>(&mut dict, &mut model, &values, 0, 4096);
            intern_views_all(&mut rng, &mut dict, &mut model, &values, 4096);
        }
    }

    #[test]
    fn invalid_views_in_mid_blocks() {
        let mut rng = StdRng::seed_from_u64(37);
        let values = late_values(&mut rng, or_miri(600, 300), &[16, 17, 31, 32]);
        let (views, buffers) = views_of(&mut rng, &values, 3);
        let set = |view: u128, at: usize, x: u32| {
            let mask = !(u128::from(u32::MAX) << at);
            (view & mask) | (u128::from(x) << at)
        };

        for i in or_miri(vec![0, 100, 255, 300, 599], vec![0, 299]) {
            let view = views[i];
            let (index, offset) = ((view >> 64) as u32, (view >> 96) as u32);
            let end = buffers[index as usize].len() as u32;
            let len = view as u32;
            let bad = [
                set(view, 64, 3),
                set(view, 64, u32::MAX),
                set(view, 96, end - len + 1),
                set(view, 96, u32::MAX),
                set(view, 0, end - offset + 1),
            ];

            for bad in bad {
                let mut dict = ByteDictionary::new();
                let mut keys = vec![7];
                dict.intern_views(&views[..256], &buffers, &mut keys)
                    .unwrap();
                let page = dict.page_bytes().to_vec();

                let mut views = views.clone();
                views[i] = bad;
                let start = i / 256 * 256;
                let block = &views[start..(start + 256).min(views.len())];
                assert!(dict.intern_views(block, &buffers, &mut keys).is_err());
                assert_eq!(keys.len(), 257);
                assert_eq!(dict.page_bytes(), page.as_slice());
            }
        }
    }

    /// Distinct values of 0 to `max_len` bytes sharing a few long prefixes, which differ
    /// in their middles and ends.
    fn structured_values(rng: &mut StdRng, n: usize, max_len: usize) -> Vec<Vec<u8>> {
        let prefixes: Vec<Vec<u8>> = [0, 7, 9, 16, 41, 60]
            .iter()
            .map(|&l| (0..l).map(|i| b'a' + (i % 26) as u8).collect())
            .collect();

        let mut seen = std::collections::HashSet::new();
        let mut values = Vec::new();
        while values.len() < n {
            let mut v = prefixes[rng.random_range(0..prefixes.len())].clone();
            let tail = rng.random_range(0..=max_len);
            v.extend((0..tail).map(|_| [0u8, b'x', 0xFF][rng.random_range(0..3)]));
            v.truncate(max_len);

            if seen.insert(v.clone()) {
                values.push(v);
            }
        }

        values
    }

    #[test]
    fn mixed_lengths() {
        let mut rng = StdRng::seed_from_u64(29);

        // Tables that stay in cache and one that is prefetched from, values up to and
        // past the masked compare's width. Under Miri the large table holds few
        // values, from `reserve`
        let cases = or_miri(
            vec![(50, 70, 0), (3000, 48, 0), (3000, 100, 0), (40_000, 80, 0)],
            vec![(40, 70, 0), (60, 100, 5000)],
        );
        for (distinct, max_len, reserve) in cases {
            let pool = structured_values(&mut rng, distinct, max_len);
            let values: Vec<Vec<u8>> = (0..2 * distinct.max(or_miri(5000, 60)))
                .map(|_| pool[rng.random_range(0..distinct)].clone())
                .collect();

            for skip in or_miri(vec![0, 5], vec![5]) {
                let mut dict = ByteDictionary::new();
                if reserve > 0 {
                    dict.reserve(reserve);
                }
                let mut model = Model::new();
                intern_all::<i32>(&mut dict, &mut model, &values, skip, 4096);
                assert_findable(&dict);
                look_up_all(&mut dict, &mut model, 4096);
                force_full_hash(&mut dict);
                look_up_all(&mut dict, &mut model, 1000);
                assert_findable(&dict);
            }
        }
    }

    #[test]
    fn mixed_views_resolve_each_buffer_once() {
        use std::cell::Cell;

        struct ChangingBuffer(Cell<usize>);

        impl AsRef<[u8]> for ChangingBuffer {
            fn as_ref(&self) -> &[u8] {
                let call = self.0.get();
                self.0.set(call + 1);
                if call.is_multiple_of(2) {
                    b"first storage"
                } else {
                    b"other storage"
                }
            }
        }

        // The inline view forces the mixed block. Both external views must
        // read the single slice resolved for their shared buffer.
        for count in [1, 33] {
            let buffers: Vec<_> = (0..count).map(|_| ChangingBuffer(Cell::new(0))).collect();
            let view = u128::from(13u32) | (((count - 1) as u128) << 64);
            let mut dict = ByteDictionary::new();
            let mut keys = Vec::new();
            dict.intern_views(&[0, view, view], &buffers, &mut keys)
                .unwrap();
            assert!(buffers.iter().all(|buffer| buffer.0.get() == 1));
            assert_eq!(dict.value(keys[0]), b"");
            assert_eq!(dict.value(keys[1]), b"first storage");
            assert_eq!(keys[2], keys[1]);
            assert_findable(&dict);
        }
    }

    #[test]
    fn invalid_input() {
        let mut dict = ByteDictionary::new();
        let mut keys = Vec::new();
        assert!(
            dict.intern_offsets(&[0i32, 4, 2], &[0; 8], &mut keys)
                .is_err()
        );
        assert!(dict.intern_offsets(&[0i64, 9], &[0; 8], &mut keys).is_err());
        assert!(dict.intern_pairs(&[[4, 2]], &[0; 8], &mut keys).is_err());
        assert!(
            dict.intern_pairs(&[[0, 2], [7, 9]], &[0; 8], &mut keys)
                .is_err()
        );
        let bad_view = 0x14 | (3u128 << 64);
        assert!(
            dict.intern_views(&[bad_view], &[] as &[&[u8]], &mut keys)
                .is_err()
        );
        assert!(dict.intern_offsets::<i32>(&[], &[], &mut keys).is_ok());
        assert!(keys.is_empty());
    }

    #[test]
    fn intern_spans_truncates_keys_on_error() {
        #[derive(Clone, Copy)]
        struct OverflowSpans {
            start: usize,
            end: usize,
        }
        impl super::Spans for OverflowSpans {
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

        let data = b"0123456789abcdef";
        let mut dict = ByteDictionary::new();
        let mut keys = vec![42u32, 99];
        assert!(
            dict.intern_spans(OverflowSpans { start: 1, end: 5 }, data, &mut keys)
                .is_err()
        );
        assert_eq!(keys, [42, 99]);

        let multi_block = OverflowSpans {
            start: 0,
            end: super::BLOCK + 1,
        };
        assert!(dict.intern_spans(multi_block, data, &mut keys).is_err());
        assert_eq!(keys, [42, 99]);
    }

    #[test]
    fn masked_eq_and_mid_eq_match_slices() {
        struct Check;
        impl KernelRunner for Check {
            type Output = ();

            #[inline(always)]
            fn run<C: CpuToken>(self, token: C) {
                for len in 0..=WIDE {
                    let mut a = vec![0x3Cu8; WIDE + 3];
                    let mut b = vec![0x3Cu8; WIDE + 3];
                    for k in 0..len {
                        let byte = ((k * 41 + 7) & 0xff) as u8;
                        a[1 + k] = byte;
                        b[2 + k] = byte;
                    }
                    // Differing trailing bytes past `len` must be ignored.
                    for k in len..WIDE {
                        a[1 + k] = 0xAA;
                        b[2 + k] = 0x55;
                    }
                    // SAFETY: `a` and `b` hold `WIDE` readable bytes from offsets 1 and 2.
                    assert!(unsafe { masked_eq(&a, 1, &b, 2, len) });
                    if MID_LENS.contains(&len) {
                        // SAFETY: `len` is in `16..=32` and within both slices.
                        assert!(unsafe {
                            eq_mid_bytes(a.as_ptr().add(1), b.as_ptr().add(2), len, token)
                        });
                    }
                    for flip in 0..len {
                        b[2 + flip] ^= 0x81;
                        // SAFETY: as above.
                        assert!(!unsafe { masked_eq(&a, 1, &b, 2, len) });
                        if MID_LENS.contains(&len) {
                            // SAFETY: as above.
                            assert!(!unsafe {
                                eq_mid_bytes(a.as_ptr().add(1), b.as_ptr().add(2), len, token)
                            });
                        }
                        b[2 + flip] ^= 0x81;
                    }
                }
            }
        }
        crate::dispatch::Baseline.invoke(Check);
        #[cfg(target_arch = "x86_64")]
        if let Some(tok) = crate::dispatch::Avx2Popcnt::detect() {
            tok.invoke(Check);
        }
    }

    #[test]
    fn intern_small_and_large_dict_varied_utf8() {
        use std::collections::HashMap;

        for (distinct, min_len, max_len) in [(16, 16, 32), (16, 1, 8), (520, 20, 20), (400, 0, 80)]
        {
            let pool: Vec<Vec<u8>> = (0..distinct)
                .map(|i| {
                    let len = min_len + (i * 13) % (max_len - min_len + 1);
                    let mut v = Vec::with_capacity(len);
                    for j in 0..len {
                        v.push(match (i + j) % 5 {
                            0 => 0,
                            1 => 0xC3,
                            2 => 0xA9,
                            _ => ((i.wrapping_mul(31) ^ j.wrapping_mul(17)) & 0xff) as u8,
                        });
                    }
                    v
                })
                .collect();
            let mut offsets = vec![0i32];
            let mut data = Vec::new();
            let mut expected_rows = Vec::new();
            for r in 0..or_miri(1100usize, 80) {
                let row = &pool[(r * 73 + 5) % pool.len()];
                data.extend_from_slice(row);
                offsets.push(data.len() as i32);
                expected_rows.push(row.as_slice());
            }
            let mut dict = ByteDictionary::new();
            let mut keys = Vec::new();
            dict.intern_offsets(&offsets, &data, &mut keys).unwrap();
            let mut model = HashMap::new();
            let mut next = 0u32;
            for (row, &k) in expected_rows.iter().zip(&keys) {
                let want = *model.entry(*row).or_insert_with(|| {
                    let id = next;
                    next += 1;
                    id
                });
                assert_eq!(k, want);
                assert_eq!(dict.value(k), *row);
            }
            assert_eq!(dict.len(), model.len());
        }
    }
}
