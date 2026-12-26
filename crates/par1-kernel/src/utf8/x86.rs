//! x86-64 backends for UTF-8 validation, anchor-pair scanning, and substring
//! search.

use core::arch::x86_64::*;

use crate::simd::x86::{load_m128i, load_m256i};

use super::lookup::{CURR_HIGH, PREV_HIGH, PREV_LOW, TWO_CONTS};

#[inline]
pub(super) fn validate(data: &[u8]) -> bool {
    if data.len() < 64 {
        return std::str::from_utf8(data).is_ok();
    }
    validate_large(data)
}

#[inline(never)]
#[expect(unsafe_code, reason = "AVX2 and SSE4.2 runtime feature dispatch")]
pub(super) fn validate_large(data: &[u8]) -> bool {
    if crate::dispatch::has_avx2_popcnt() {
        // SAFETY: [cpu-feature] the feature check confirms AVX2 support.
        return unsafe { validate_avx2(data) };
    }
    if std::arch::is_x86_feature_detected!("sse4.2") {
        // SAFETY: [cpu-feature] the feature check confirms SSE4.2 support.
        return unsafe { validate_sse42(data) };
    }
    data.is_ascii() || std::str::from_utf8(data).is_ok()
}

// The caller already checked this block for ASCII. Skip that test in the
// selected SIMD backend but check that the final scalar is complete.
#[inline(never)]
#[expect(unsafe_code, reason = "AVX2 and SSE4.2 runtime feature dispatch")]
pub(super) fn validate_64_non_ascii(data: &[u8; 64]) -> bool {
    if crate::dispatch::has_avx2_popcnt() {
        // SAFETY: [cpu-feature] the feature check confirms AVX2 support.
        return unsafe { validate_64_avx2(data) };
    }
    if std::arch::is_x86_feature_detected!("sse4.2") {
        // SAFETY: [cpu-feature] the feature check confirms SSE4.2 support.
        return unsafe { validate_64_sse42(data) };
    }
    std::str::from_utf8(data).is_ok()
}

/// Validates masked UTF-8 via AVX2 when supported, returning `None` otherwise.
#[inline]
#[expect(unsafe_code, reason = "AVX2 runtime feature dispatch")]
pub(super) fn try_validate_masked_u32(data: &[u8], masked: &[usize]) -> Option<bool> {
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: [cpu-feature] the feature check confirms AVX2 support.
        return Some(unsafe { validate_masked_u32_avx2(data, masked) });
    }
    None
}

/// Dispatches anchor-pair scanning to AVX2 (for `limit >= 64`) or baseline SSE2.
#[inline]
#[expect(unsafe_code, reason = "AVX2 runtime feature dispatch")]
pub(super) fn find_pair(data: &[u8], c0: u8, c1: u8, delta: usize, hits: &mut Vec<usize>) {
    let limit = data.len() - delta;
    if limit >= 64 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: [cpu-feature] the feature check confirms AVX2 support.
        unsafe { find_pair_avx2(data, c0, c1, delta, hits) };
        return;
    }
    find_pair_sse2(data, c0, c1, delta, hits);
}

/// Runs fused masked UTF-8 validation and anchor-pair scanning via AVX2 when
/// supported, returning `None` otherwise.
#[inline]
#[expect(unsafe_code, reason = "AVX2 runtime feature dispatch")]
pub(super) fn try_validate_masked_u32_and_find_pair(
    data: &[u8],
    masked: &[usize],
    c0: u8,
    c1: u8,
    delta: usize,
    hits: &mut Vec<usize>,
) -> Option<bool> {
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: [cpu-feature] the feature check confirms AVX2 support.
        return Some(unsafe {
            validate_masked_u32_and_find_pair_avx2(data, masked, c0, c1, delta, hits)
        });
    }
    None
}

/// Cached AVX2 availability witness for [`super::SubsliceMatcher`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct SubsliceDispatch {
    use_avx2: bool,
}

impl SubsliceDispatch {
    #[inline]
    pub(super) fn detect() -> Self {
        Self {
            use_avx2: std::arch::is_x86_feature_detected!("avx2"),
        }
    }

    #[inline]
    #[expect(unsafe_code, reason = "AVX2 runtime feature dispatch")]
    pub(super) fn find(
        self,
        haystack: &[u8],
        needle: &[u8],
        offset: usize,
        delta: usize,
        count: usize,
    ) -> Option<usize> {
        if count >= 32 && self.use_avx2 {
            // SAFETY: [cpu-feature] `self.use_avx2` confirmed AVX2 support at construction.
            return unsafe { find_subslice_pair_avx2(haystack, needle, offset, delta) };
        }
        find_subslice_pair_sse2(haystack, needle, offset, delta)
    }
}

// Share chunk traversal and tail handling across the two register widths.
macro_rules! validate_blocks {
    ($data:ident, $load:ident, $ascii:ident, $ascii_vec:ident, $exact:ident, $check:ident, $pending:ident,
     $zero:ident, $or:ident, $testz:ident; $($lane:literal),+) => {{
        let (blocks, tail) = $data.as_chunks::<64>();
        let mut prev = $zero();
        let mut errors = $zero();

        // The common one-block case reuses its loads for ASCII and UTF-8.
        if let ([block], []) = (blocks, tail) {
            let block = $load(block);
            return $ascii(block) || $exact(block);
        }

        // Initially there is no history or accumulated error before skipping ASCII.
        let mut blocks = blocks.iter();
        'ascii: loop {
            loop {
                let Some(block) = blocks.next() else {
                    if tail.is_ascii() {
                        return true;
                    }
                    break 'ascii;
                };
                let block = $load(block);
                if !$ascii(block) {
                    $(
                        errors = $or(errors, $check(block[$lane], prev));
                        prev = block[$lane];
                    )+
                    // A proven error cannot be repaired by the next block, but
                    // a pending lead may continue there.
                    if !blocks.as_slice().is_empty() && $testz(errors, errors) == 0 {
                        return false;
                    }
                    break;
                }
            }

            // Stay branchless across 1 KiB bursts once non-ASCII bytes appear
            // so mixed ASCII and multi-byte UTF-8 text avoids per-block branch
            // mispredictions while long ASCII stretches return to the fast scan.
            while let Some((chunk, rest)) = blocks.as_slice().split_first_chunk::<16>() {
                blocks = rest.iter();
                let mut any = $zero();
                for block in chunk {
                    let block = $load(block);
                    $(
                        any = $or(any, block[$lane]);
                        errors = $or(errors, $check(block[$lane], prev));
                        prev = block[$lane];
                    )+
                }
                if $ascii_vec(any) {
                    // Flush errors before re-entering the ASCII loop so its
                    // early `return true` at EOF stays exact.
                    if $testz(errors, errors) == 0 {
                        return false;
                    }
                    prev = $zero();
                    continue 'ascii;
                }
            }

            for block in blocks {
                let block = $load(block);
                $(
                    errors = $or(errors, $check(block[$lane], prev));
                    prev = block[$lane];
                )+
            }
            break;
        }

        if !tail.is_empty() {
            // Padding with ASCII cannot make an unfinished scalar valid.
            let block = $load(&super::pad_tail(tail));
            if !$ascii(block) {
                $(
                    errors = $or(errors, $check(block[$lane], prev));
                    prev = block[$lane];
                )+
            }
        }

        // For an all-ASCII padded tail, prev still describes the last full
        // block. Otherwise it describes the tail (or the last full block at
        // exact EOF). In each case pending bytes mean a missing continuation.
        let errors = $or(errors, $pending(prev));
        $testz(errors, errors) != 0
    }};
}

// A lead in one of the last three positions is incomplete when its code
// point is at least 4, 3 or 2 bytes wide, respectively. All other lanes
// saturate to zero regardless of input.
const fn pending_thresholds<const N: usize>() -> [u8; N] {
    let mut bytes = [0xff; N];
    bytes[N - 3] = 0xef;
    bytes[N - 2] = 0xdf;
    bytes[N - 1] = 0xbf;
    bytes
}

const fn duplicate_lanes(table: [u8; 16]) -> [u8; 32] {
    let mut bytes = [0; 32];
    let mut i = 0;
    while i < bytes.len() {
        bytes[i] = table[i % 16];
        i += 1;
    }
    bytes
}

const PENDING_256_BYTES: [u8; 32] = pending_thresholds::<32>();
const PENDING_128_BYTES: [u8; 16] = pending_thresholds::<16>();
const PREVIOUS_HIGH_256_BYTES: [u8; 32] = duplicate_lanes(PREV_HIGH);
const PREVIOUS_LOW_256_BYTES: [u8; 32] = duplicate_lanes(PREV_LOW);
const CURRENT_HIGH_256_BYTES: [u8; 32] = duplicate_lanes(CURR_HIGH);

#[inline(never)]
#[target_feature(enable = "avx2")]
pub(super) fn validate_avx2(data: &[u8]) -> bool {
    let data = skip_ascii_prefix_avx2(data);
    validate_blocks!(
        data, load_avx2, ascii_avx2, ascii_vec_avx2, check_exact_avx2, check_avx2, pending_avx2,
        _mm256_setzero_si256, _mm256_or_si256, _mm256_testz_si256; 0, 1
    )
}

#[inline]
#[target_feature(enable = "avx2")]
fn skip_ascii_prefix_avx2(data: &[u8]) -> &[u8] {
    if data.len() >= 256
        && let Some(first) = data.first_chunk::<64>()
        && ascii_avx2(load_avx2(first))
    {
        if data.len() < 2048 {
            // On medium inputs, avoid alignment setup and rereading part of
            // the first block. Full 64-byte blocks already cover most inputs.
            let mut unchecked = &data[64..];
            while let Some((block, rest)) = unchecked.split_first_chunk::<64>() {
                if !ascii_avx2(load_avx2(block)) {
                    return unchecked;
                }
                unchecked = rest;
            }
            if !unchecked.is_empty()
                && let Some(last) = data.last_chunk::<64>()
                && ascii_avx2(load_avx2(last))
            {
                // The final window covers the whole short suffix. On failure,
                // keep the real start of the unchecked bytes for UTF-8.
                return &[];
            }
            return unchecked;
        }
        // Align within the proven ASCII block, so no unchecked byte is
        // skipped. Subsequent 32-byte loads don't cross cache-line boundaries.
        let start = 64 - (data.as_ptr().addr() & 63);
        let mut unchecked = &data[start..];
        while let Some((block, rest)) = unchecked.split_first_chunk::<128>() {
            if !ascii_128_avx2(block) {
                // Restart at the first unchecked byte, not at the end of
                // this block: the first non-ASCII byte could be anywhere.
                return unchecked;
            }
            unchecked = rest;
        }
        if !unchecked.is_empty()
            && let Some(last) = data.last_chunk::<128>()
            && ascii_128_avx2(last)
        {
            // The window covers the entire unchecked suffix and may overlap
            // the proven ASCII prefix. Only skip it if the probe succeeds.
            return &[];
        }
        return unchecked;
    }
    data
}

/// Clears the bytes of `block`, the 64 bytes from `base`, covered by 4-byte
/// `u32` spans starting at `masked[*next..]`, and advances `next` to the first
/// offset that may overlap the next block.
///
/// The first offset is applied without a branch, as a keep-all mask when it
/// lies beyond the block: in a page, masked offsets are the prefixes of values
/// of 128 bytes or more, so at most one starts in a block and whether one does
/// is taken at random. Further offsets in the block take a loop.
///
/// Offsets are expected sorted (unsorted ones may be left uncleared); every
/// mask read stays within [`super::U32_KEEP_MASK`] whatever the positions.
#[inline]
#[target_feature(enable = "avx2")]
fn mask_u32_avx2(
    [mut a, mut b]: [__m256i; 2],
    masked: &[usize],
    next: &mut usize,
    base: usize,
) -> [__m256i; 2] {
    let end = base + 64;
    #[inline]
    #[target_feature(enable = "avx2")]
    fn keep(at: usize) -> [__m256i; 2] {
        load_avx2(super::U32_KEEP_MASK[at..].first_chunk::<64>().unwrap())
    }
    // From `end.saturating_sub(offset)`: 0 for a span at or beyond `end`
    // (reading `U32_KEEP_MASK[0..64]`, all `0xff`), 1 to 64 for one starting in
    // the block, 65 to 67 for one reaching in from before, and 68 on
    // (`U32_KEEP_MASK[68..132]`, all `0xff`) for an earlier span. Past the last
    // offset, `usize::MAX` yields 0 and keeps the block whole without wraparound.
    let at = |offset: usize| end.saturating_sub(offset).min(68);
    let i = *next;
    let mut last = masked.get(i).copied().unwrap_or(usize::MAX);
    let [lo, hi] = keep(at(last));
    a = _mm256_and_si256(a, lo);
    b = _mm256_and_si256(b, hi);
    let mut j = i + usize::from(last < end);
    while let Some(&offset) = masked.get(j)
        && offset < end
    {
        let [lo, hi] = keep(at(offset));
        a = _mm256_and_si256(a, lo);
        b = _mm256_and_si256(b, hi);
        last = offset;
        j += 1;
    }
    // The last masked span that starts in the block may reach into the next
    // one; of sorted fixed-width spans, it reaches the farthest. That is when
    // it starts 1 to 3 bytes before the end, one compare without a branch.
    let reaches = end.saturating_sub(last).wrapping_sub(1) < 3;
    *next = j - usize::from(reaches);
    [a, b]
}

/// Whether `data` is valid UTF-8 once each 4-byte `u32` from a position in
/// `masked` is treated as ASCII. `masked` must be sorted for that answer;
/// unsorted, the call is still memory safe.
#[inline(never)]
#[target_feature(enable = "avx2")]
pub(super) fn validate_masked_u32_avx2(data: &[u8], masked: &[usize]) -> bool {
    if masked.is_empty() {
        return validate_avx2(data);
    }
    let mut unused_hits = Vec::new();
    validate_masked_u32_avx2_inner::<true, false, false>(data, masked, 0, 0, 0, &mut unused_hits)
}

#[cold]
#[inline(never)]
#[target_feature(enable = "avx2")]
fn push_pair_hits_avx2(base: usize, m0: u32, m1: u32, hits: &mut Vec<usize>) {
    let mut mask = u64::from(m0) | (u64::from(m1) << 32);
    while mask != 0 {
        let tz = mask.trailing_zeros() as usize;
        hits.push(base + tz);
        mask &= mask - 1;
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn scan_pair_block_avx2<const DELTA_ZERO: bool>(
    raw: [__m256i; 2],
    shifted: &[u8; 64],
    base: usize,
    vc0: __m256i,
    vc1: __m256i,
    hits: &mut Vec<usize>,
) {
    let [eq_a, eq_b] = if DELTA_ZERO {
        [
            _mm256_cmpeq_epi8(raw[0], vc0),
            _mm256_cmpeq_epi8(raw[1], vc0),
        ]
    } else {
        let [s_a, s_b] = load_avx2(shifted);
        [
            _mm256_and_si256(_mm256_cmpeq_epi8(raw[0], vc0), _mm256_cmpeq_epi8(s_a, vc1)),
            _mm256_and_si256(_mm256_cmpeq_epi8(raw[1], vc0), _mm256_cmpeq_epi8(s_b, vc1)),
        ]
    };
    let any = _mm256_or_si256(eq_a, eq_b);
    if _mm256_movemask_epi8(any) != 0 {
        let m0 = _mm256_movemask_epi8(eq_a) as u32;
        let m1 = _mm256_movemask_epi8(eq_b) as u32;
        push_pair_hits_avx2(base, m0, m1, hits);
    }
}

#[inline]
#[target_feature(enable = "sse2")]
fn find_pair_sse2_inner(data: &[u8], c0: u8, c1: u8, delta: usize, hits: &mut Vec<usize>) {
    let limit = data.len() - delta;
    let vc0 = _mm_set1_epi8(c0 as i8);
    let vc1 = _mm_set1_epi8(c1 as i8);
    let (raw_blocks, _) = data[..limit].as_chunks::<16>();
    let (shifted_blocks, _) = data[delta..].as_chunks::<16>();
    for (i, (raw, shifted)) in raw_blocks.iter().zip(shifted_blocks).enumerate() {
        let m0 = _mm_cmpeq_epi8(load_m128i(raw), vc0);
        let eq = if delta == 0 {
            m0
        } else {
            _mm_and_si128(m0, _mm_cmpeq_epi8(load_m128i(shifted), vc1))
        };
        let mut mask = _mm_movemask_epi8(eq) as u32;
        let base = i * 16;
        while mask != 0 {
            let tz = mask.trailing_zeros() as usize;
            hits.push(base + tz);
            mask &= mask - 1;
        }
    }
    super::find_pair_scalar(data, raw_blocks.len() * 16, c0, c1, delta, hits);
}

/// SSE2 baseline (16 bytes/iter) anchor-pair scan for x86-64.
#[expect(unsafe_code, reason = "baseline SSE2 target_feature dispatch")]
pub(super) fn find_pair_sse2(data: &[u8], c0: u8, c1: u8, delta: usize, hits: &mut Vec<usize>) {
    if delta >= data.len() || (delta == 0 && c0 != c1) {
        return;
    }
    // SAFETY: [cpu-feature] SSE2 is baseline on x86_64.
    unsafe { find_pair_sse2_inner(data, c0, c1, delta, hits) };
}

/// AVX2 (64 bytes/iter) anchor-pair scan.
#[inline(never)]
#[target_feature(enable = "avx2")]
pub(super) fn find_pair_avx2(data: &[u8], c0: u8, c1: u8, delta: usize, hits: &mut Vec<usize>) {
    if delta >= data.len() || (delta == 0 && c0 != c1) {
        return;
    }
    let limit = data.len() - delta;
    let vc0 = _mm256_set1_epi8(c0 as i8);
    let vc1 = _mm256_set1_epi8(c1 as i8);
    let (raw_blocks, _) = data[..limit].as_chunks::<64>();
    let (shifted_blocks, _) = data[delta..].as_chunks::<64>();
    if delta == 0 {
        for (i, block) in raw_blocks.iter().enumerate() {
            scan_pair_block_avx2::<true>(load_avx2(block), block, i * 64, vc0, vc1, hits);
        }
    } else {
        for (i, (block, shifted)) in raw_blocks.iter().zip(shifted_blocks).enumerate() {
            scan_pair_block_avx2::<false>(load_avx2(block), shifted, i * 64, vc0, vc1, hits);
        }
    }
    super::find_pair_scalar(data, raw_blocks.len() * 64, c0, c1, delta, hits);
}

#[inline]
#[target_feature(enable = "avx2")]
#[expect(
    clippy::too_many_arguments,
    reason = "internal SIMD state threaded across 512-byte chunk validation"
)]
fn validate_chunk_512_avx2<const MASKED: bool, const FIND_PAIR: bool, const DELTA_ZERO: bool>(
    chunk: &[[u8; 64]; 8],
    shifted_chunk: &[[u8; 64]; 8],
    base: usize,
    masked: &[usize],
    next: &mut usize,
    vc0: __m256i,
    vc1: __m256i,
    hits: &mut Vec<usize>,
    prev: &mut __m256i,
    errors: &mut __m256i,
    utf8_mode: &mut bool,
) {
    let mut p = *prev;
    let mut e = *errors;
    let mut i = 0;
    if !*utf8_mode {
        while i < 8 {
            let block_base = base + i * 64;
            let raw = load_avx2(&chunk[i]);
            if FIND_PAIR {
                scan_pair_block_avx2::<DELTA_ZERO>(
                    raw,
                    &shifted_chunk[i],
                    block_base,
                    vc0,
                    vc1,
                    hits,
                );
            }
            let [a, b] = if MASKED {
                mask_u32_avx2(raw, masked, next, block_base)
            } else {
                raw
            };
            i += 1;
            if !ascii_avx2([a, b]) {
                e = _mm256_or_si256(e, check_avx2(a, p));
                e = _mm256_or_si256(e, check_avx2(b, a));
                p = b;
                *utf8_mode = true;
                break;
            }
        }
        while i < 8 {
            let block_base = base + i * 64;
            let raw = load_avx2(&chunk[i]);
            if FIND_PAIR {
                scan_pair_block_avx2::<DELTA_ZERO>(
                    raw,
                    &shifted_chunk[i],
                    block_base,
                    vc0,
                    vc1,
                    hits,
                );
            }
            let [a, b] = if MASKED {
                mask_u32_avx2(raw, masked, next, block_base)
            } else {
                raw
            };
            e = _mm256_or_si256(e, check_avx2(a, p));
            e = _mm256_or_si256(e, check_avx2(b, a));
            p = b;
            i += 1;
        }
        *prev = p;
        *errors = e;
        return;
    }
    let mut any = _mm256_setzero_si256();
    while i < 8 {
        let block_base = base + i * 64;
        let raw = load_avx2(&chunk[i]);
        if FIND_PAIR {
            scan_pair_block_avx2::<DELTA_ZERO>(raw, &shifted_chunk[i], block_base, vc0, vc1, hits);
        }
        let [a, b] = if MASKED {
            mask_u32_avx2(raw, masked, next, block_base)
        } else {
            raw
        };
        any = _mm256_or_si256(any, _mm256_or_si256(a, b));
        e = _mm256_or_si256(e, check_avx2(a, p));
        e = _mm256_or_si256(e, check_avx2(b, a));
        p = b;
        i += 1;
    }
    *errors = e;
    if ascii_vec_avx2(any) {
        *prev = _mm256_setzero_si256();
        *utf8_mode = false;
    } else {
        *prev = p;
    }
}

#[inline]
#[target_feature(enable = "avx2")]
#[expect(
    clippy::too_many_arguments,
    reason = "internal SIMD state shared across pair-scanned and trailing full blocks"
)]
fn validate_blocks_range_avx2<
    const HAS_MASKS: bool,
    const FIND_PAIR: bool,
    const DELTA_ZERO: bool,
>(
    blocks: &[[u8; 64]],
    shifted: &[[u8; 64]],
    base: &mut usize,
    masked: &[usize],
    next: &mut usize,
    vc0: __m256i,
    vc1: __m256i,
    hits: &mut Vec<usize>,
    prev: &mut __m256i,
    errors: &mut __m256i,
    utf8_mode: &mut bool,
) {
    let (chunks, rem) = blocks.as_chunks::<8>();
    let (shifted_chunks, shifted_rem) = shifted.as_chunks::<8>();
    for (chunk, shifted_chunk) in chunks.iter().zip(shifted_chunks) {
        let chunk_base = *base;
        // `masked` is sorted and `*next` trails no span ending at or before
        // `chunk_base`, so a chunk strictly before `masked[*next]` needs no mask loads.
        if HAS_MASKS && masked.get(*next).is_some_and(|&off| off < chunk_base + 512) {
            validate_chunk_512_avx2::<true, FIND_PAIR, DELTA_ZERO>(
                chunk,
                shifted_chunk,
                chunk_base,
                masked,
                next,
                vc0,
                vc1,
                hits,
                prev,
                errors,
                utf8_mode,
            );
        } else {
            validate_chunk_512_avx2::<false, FIND_PAIR, DELTA_ZERO>(
                chunk,
                shifted_chunk,
                chunk_base,
                masked,
                next,
                vc0,
                vc1,
                hits,
                prev,
                errors,
                utf8_mode,
            );
        }
        *base = chunk_base + 512;
    }
    for (block, shifted_block) in rem.iter().zip(shifted_rem) {
        let block_base = *base;
        let raw = load_avx2(block);
        if FIND_PAIR {
            scan_pair_block_avx2::<DELTA_ZERO>(raw, shifted_block, block_base, vc0, vc1, hits);
        }
        let [a, b] = if HAS_MASKS {
            mask_u32_avx2(raw, masked, next, block_base)
        } else {
            raw
        };
        *base = block_base + 64;
        if !*utf8_mode && ascii_avx2([a, b]) {
            continue;
        }
        *utf8_mode = true;
        *errors = _mm256_or_si256(*errors, check_avx2(a, *prev));
        *errors = _mm256_or_si256(*errors, check_avx2(b, a));
        *prev = b;
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn validate_masked_u32_avx2_inner<
    const HAS_MASKS: bool,
    const FIND_PAIR: bool,
    const DELTA_ZERO: bool,
>(
    data: &[u8],
    masked: &[usize],
    c0: u8,
    c1: u8,
    delta: usize,
    hits: &mut Vec<usize>,
) -> bool {
    let limit = if FIND_PAIR && !(DELTA_ZERO && c0 != c1) {
        data.len().saturating_sub(delta)
    } else {
        0
    };
    let vc0 = _mm256_set1_epi8(c0 as i8);
    let vc1 = _mm256_set1_epi8(c1 as i8);
    let (blocks, tail) = data.as_chunks::<64>();
    let pair_blocks = if FIND_PAIR { limit / 64 } else { 0 };
    let (pair_slice, rest_slice) = blocks.split_at(pair_blocks);
    let mut prev = _mm256_setzero_si256();
    let mut errors = _mm256_setzero_si256();
    let mut next = 0usize;
    let mut base = 0usize;
    let mut utf8_mode = false;
    if FIND_PAIR && !pair_slice.is_empty() {
        let shifted_pair = if DELTA_ZERO {
            pair_slice
        } else {
            &data[delta..].as_chunks::<64>().0[..pair_blocks]
        };
        validate_blocks_range_avx2::<HAS_MASKS, true, DELTA_ZERO>(
            pair_slice,
            shifted_pair,
            &mut base,
            masked,
            &mut next,
            vc0,
            vc1,
            hits,
            &mut prev,
            &mut errors,
            &mut utf8_mode,
        );
    }
    let pair_done = base;
    if !rest_slice.is_empty() {
        validate_blocks_range_avx2::<HAS_MASKS, false, false>(
            rest_slice,
            rest_slice,
            &mut base,
            masked,
            &mut next,
            vc0,
            vc1,
            hits,
            &mut prev,
            &mut errors,
            &mut utf8_mode,
        );
    }
    if !tail.is_empty() {
        // Padding with ASCII cannot make an unfinished scalar valid
        let raw = load_avx2(&super::pad_tail(tail));
        let [a, b] = if HAS_MASKS {
            mask_u32_avx2(raw, masked, &mut next, base)
        } else {
            raw
        };
        if !ascii_avx2([a, b]) {
            errors = _mm256_or_si256(errors, check_avx2(a, prev));
            errors = _mm256_or_si256(errors, check_avx2(b, a));
            prev = b;
        }
    }
    let errors = _mm256_or_si256(errors, pending_avx2(prev));
    if _mm256_testz_si256(errors, errors) == 0 {
        return false;
    }
    if FIND_PAIR {
        super::find_pair_scalar(data, pair_done, c0, c1, delta, hits);
    }
    true
}

#[inline]
#[target_feature(enable = "sse2")]
fn check_subslice_16_sse2(
    haystack: &[u8],
    needle: &[u8],
    base: usize,
    b0: &[u8; 16],
    b1: &[u8; 16],
    vc0: __m128i,
    vc1: __m128i,
) -> Option<usize> {
    let m0 = _mm_cmpeq_epi8(load_m128i(b0), vc0);
    let eq = if needle.len() == 1 {
        m0
    } else {
        _mm_and_si128(m0, _mm_cmpeq_epi8(load_m128i(b1), vc1))
    };
    let mask = _mm_movemask_epi8(eq) as u32;
    super::verify_subslice_mask(haystack, needle, base, mask)
}

#[inline]
#[target_feature(enable = "sse2")]
fn find_subslice_pair_sse2_inner(
    haystack: &[u8],
    needle: &[u8],
    offset: usize,
    delta: usize,
) -> Option<usize> {
    let nlen = needle.len();
    assert!(
        nlen > 0 && haystack.len() >= nlen && offset.checked_add(delta).is_some_and(|i| i < nlen)
    );
    let count = haystack.len() - nlen + 1;
    assert!(count >= 16);
    let c0 = needle[offset];
    let c1 = needle[offset + delta];
    let vc0 = _mm_set1_epi8(c0 as i8);
    let vc1 = _mm_set1_epi8(c1 as i8);
    let s0 = &haystack[offset..offset + count];
    let s1 = &haystack[offset + delta..offset + delta + count];
    let (c0_blocks, _) = s0.as_chunks::<16>();
    let (c1_blocks, _) = s1.as_chunks::<16>();
    for (i, (b0, b1)) in c0_blocks.iter().zip(c1_blocks).enumerate() {
        if let Some(found) = check_subslice_16_sse2(haystack, needle, i * 16, b0, b1, vc0, vc1) {
            return Some(found);
        }
    }
    if !count.is_multiple_of(16) {
        let b0 = s0.last_chunk::<16>().unwrap();
        let b1 = s1.last_chunk::<16>().unwrap();
        return check_subslice_16_sse2(haystack, needle, count - 16, b0, b1, vc0, vc1);
    }
    None
}

/// SSE2 baseline (16 bytes/iter) zero-allocation substring pair search.
#[expect(unsafe_code, reason = "baseline SSE2 target_feature dispatch")]
pub(super) fn find_subslice_pair_sse2(
    haystack: &[u8],
    needle: &[u8],
    offset: usize,
    delta: usize,
) -> Option<usize> {
    // SAFETY: [cpu-feature] SSE2 is baseline on x86_64.
    unsafe { find_subslice_pair_sse2_inner(haystack, needle, offset, delta) }
}

#[inline]
#[target_feature(enable = "avx2")]
fn check_subslice_32_avx2(
    haystack: &[u8],
    needle: &[u8],
    base: usize,
    b0: &[u8; 32],
    b1: &[u8; 32],
    vc0: __m256i,
    vc1: __m256i,
) -> Option<usize> {
    let m0 = _mm256_cmpeq_epi8(load_m256i(b0), vc0);
    let eq = if needle.len() == 1 {
        m0
    } else {
        _mm256_and_si256(m0, _mm256_cmpeq_epi8(load_m256i(b1), vc1))
    };
    let mask = _mm256_movemask_epi8(eq) as u32;
    super::verify_subslice_mask(haystack, needle, base, mask)
}

/// AVX2 (32 bytes/iter) zero-allocation substring pair search.
#[inline(never)]
#[target_feature(enable = "avx2")]
pub(super) fn find_subslice_pair_avx2(
    haystack: &[u8],
    needle: &[u8],
    offset: usize,
    delta: usize,
) -> Option<usize> {
    let nlen = needle.len();
    assert!(
        nlen > 0 && haystack.len() >= nlen && offset.checked_add(delta).is_some_and(|i| i < nlen)
    );
    let count = haystack.len() - nlen + 1;
    assert!(count >= 32);
    let c0 = needle[offset];
    let c1 = needle[offset + delta];
    let vc0 = _mm256_set1_epi8(c0 as i8);
    let vc1 = _mm256_set1_epi8(c1 as i8);
    let s0 = &haystack[offset..offset + count];
    let s1 = &haystack[offset + delta..offset + delta + count];
    let (c0_blocks, _) = s0.as_chunks::<32>();
    let (c1_blocks, _) = s1.as_chunks::<32>();
    for (i, (b0, b1)) in c0_blocks.iter().zip(c1_blocks).enumerate() {
        if let Some(found) = check_subslice_32_avx2(haystack, needle, i * 32, b0, b1, vc0, vc1) {
            return Some(found);
        }
    }
    if !count.is_multiple_of(32) {
        let b0 = s0.last_chunk::<32>().unwrap();
        let b1 = s1.last_chunk::<32>().unwrap();
        return check_subslice_32_avx2(haystack, needle, count - 32, b0, b1, vc0, vc1);
    }
    None
}

/// Fused single-load AVX2 UTF-8 validation (with 4-byte masked `u32` spans)
/// and anchor-pair prefilter scan.
#[inline(never)]
#[target_feature(enable = "avx2")]
pub(super) fn validate_masked_u32_and_find_pair_avx2(
    data: &[u8],
    masked: &[usize],
    c0: u8,
    c1: u8,
    delta: usize,
    hits: &mut Vec<usize>,
) -> bool {
    if delta == 0 && c0 != c1 {
        return validate_masked_u32_avx2(data, masked);
    }
    match (masked.is_empty(), delta == 0) {
        (true, false) => {
            validate_masked_u32_avx2_inner::<false, true, false>(data, masked, c0, c1, delta, hits)
        }
        (false, false) => {
            validate_masked_u32_avx2_inner::<true, true, false>(data, masked, c0, c1, delta, hits)
        }
        (true, true) => {
            validate_masked_u32_avx2_inner::<false, true, true>(data, masked, c0, c1, delta, hits)
        }
        (false, true) => {
            validate_masked_u32_avx2_inner::<true, true, true>(data, masked, c0, c1, delta, hits)
        }
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn ascii_128_avx2(block: &[u8; 128]) -> bool {
    let (chunks, _) = block.as_chunks::<32>();
    let a = load_m256i(&chunks[0]);
    let b = load_m256i(&chunks[1]);
    let c = load_m256i(&chunks[2]);
    let d = load_m256i(&chunks[3]);
    let bits = _mm256_or_si256(_mm256_or_si256(a, b), _mm256_or_si256(c, d));
    _mm256_movemask_epi8(bits) == 0
}

#[target_feature(enable = "avx2")]
fn validate_64_avx2(block: &[u8; 64]) -> bool {
    check_exact_avx2(load_avx2(block))
}

#[inline]
#[target_feature(enable = "avx2")]
fn check_exact_avx2([a, b]: [__m256i; 2]) -> bool {
    let errors = _mm256_or_si256(check_avx2(a, _mm256_setzero_si256()), check_avx2(b, a));
    let errors = _mm256_or_si256(errors, pending_avx2(b));
    _mm256_testz_si256(errors, errors) != 0
}

#[inline]
#[target_feature(enable = "avx2")]
fn load_avx2(block: &[u8; 64]) -> [__m256i; 2] {
    let (chunks, _) = block.as_chunks::<32>();
    [load_m256i(&chunks[0]), load_m256i(&chunks[1])]
}

#[inline]
#[target_feature(enable = "avx2")]
fn ascii_vec_avx2(v: __m256i) -> bool {
    _mm256_movemask_epi8(v) == 0
}

#[inline]
#[target_feature(enable = "avx2")]
fn ascii_avx2([a, b]: [__m256i; 2]) -> bool {
    ascii_vec_avx2(_mm256_or_si256(a, b))
}

#[inline]
#[target_feature(enable = "avx2")]
fn pending_avx2(prev: __m256i) -> __m256i {
    _mm256_subs_epu8(prev, load_m256i(&PENDING_256_BYTES))
}

#[inline]
#[target_feature(enable = "avx2")]
fn check_avx2(bytes: __m256i, prev: __m256i) -> __m256i {
    // PALIGNR works within 128-bit lanes. Supply the correct preceding lane
    // for each half: the high half of prev and the low half of bytes.
    let preceding = _mm256_permute2x128_si256::<0x21>(prev, bytes);
    let prev1 = _mm256_alignr_epi8::<15>(bytes, preceding);
    let prev2 = _mm256_alignr_epi8::<14>(bytes, preceding);
    let prev3 = _mm256_alignr_epi8::<13>(bytes, preceding);

    let nibble = _mm256_set1_epi8(0x0f);
    let prev_hi = _mm256_and_si256(_mm256_srli_epi16::<4>(prev1), nibble);
    let prev_lo = _mm256_and_si256(prev1, nibble);
    let curr_hi = _mm256_and_si256(_mm256_srli_epi16::<4>(bytes), nibble);
    let pair = _mm256_and_si256(
        _mm256_and_si256(
            _mm256_shuffle_epi8(load_m256i(&PREVIOUS_HIGH_256_BYTES), prev_hi),
            _mm256_shuffle_epi8(load_m256i(&PREVIOUS_LOW_256_BYTES), prev_lo),
        ),
        _mm256_shuffle_epi8(load_m256i(&CURRENT_HIGH_256_BYTES), curr_hi),
    );

    // Bit 7 of pair marks adjacent continuations. Clear it exactly when a
    // lead two or three positions back requires the current continuation.
    let required = _mm256_or_si256(
        _mm256_subs_epu8(prev2, _mm256_set1_epi8(0x60)),
        _mm256_subs_epu8(prev3, _mm256_set1_epi8(0x70)),
    );
    _mm256_xor_si256(
        pair,
        _mm256_and_si256(required, _mm256_set1_epi8(i8::from_ne_bytes([TWO_CONTS]))),
    )
}

#[inline(never)]
#[target_feature(enable = "sse4.2")]
pub(super) fn validate_sse42(data: &[u8]) -> bool {
    validate_blocks!(
        data, load_sse42, ascii_sse42, ascii_vec_sse42, check_exact_sse42, check_sse42, pending_sse42,
        _mm_setzero_si128, _mm_or_si128, _mm_testz_si128; 0, 1, 2, 3
    )
}

#[target_feature(enable = "sse4.2")]
fn validate_64_sse42(block: &[u8; 64]) -> bool {
    check_exact_sse42(load_sse42(block))
}

#[inline]
#[target_feature(enable = "sse4.2")]
fn check_exact_sse42([a, b, c, d]: [__m128i; 4]) -> bool {
    let ab = _mm_or_si128(check_sse42(a, _mm_setzero_si128()), check_sse42(b, a));
    let cd = _mm_or_si128(check_sse42(c, b), check_sse42(d, c));
    let errors = _mm_or_si128(_mm_or_si128(ab, cd), pending_sse42(d));
    _mm_testz_si128(errors, errors) != 0
}

#[inline]
#[target_feature(enable = "sse4.2")]
fn load_sse42(block: &[u8; 64]) -> [__m128i; 4] {
    let (chunks, _) = block.as_chunks::<16>();
    [
        load_m128i(&chunks[0]),
        load_m128i(&chunks[1]),
        load_m128i(&chunks[2]),
        load_m128i(&chunks[3]),
    ]
}

#[inline]
#[target_feature(enable = "sse4.2")]
fn ascii_vec_sse42(v: __m128i) -> bool {
    _mm_movemask_epi8(v) == 0
}

#[inline]
#[target_feature(enable = "sse4.2")]
fn ascii_sse42([a, b, c, d]: [__m128i; 4]) -> bool {
    ascii_vec_sse42(_mm_or_si128(_mm_or_si128(a, b), _mm_or_si128(c, d)))
}

#[inline]
#[target_feature(enable = "sse4.2")]
fn pending_sse42(prev: __m128i) -> __m128i {
    _mm_subs_epu8(prev, load_m128i(&PENDING_128_BYTES))
}

#[inline]
#[target_feature(enable = "sse4.2")]
fn check_sse42(bytes: __m128i, prev: __m128i) -> __m128i {
    let prev1 = _mm_alignr_epi8::<15>(bytes, prev);
    let prev2 = _mm_alignr_epi8::<14>(bytes, prev);
    let prev3 = _mm_alignr_epi8::<13>(bytes, prev);

    let nibble = _mm_set1_epi8(0x0f);
    let prev_hi = _mm_and_si128(_mm_srli_epi16::<4>(prev1), nibble);
    let prev_lo = _mm_and_si128(prev1, nibble);
    let curr_hi = _mm_and_si128(_mm_srli_epi16::<4>(bytes), nibble);
    let pair = _mm_and_si128(
        _mm_and_si128(
            _mm_shuffle_epi8(load_m128i(&PREV_HIGH), prev_hi),
            _mm_shuffle_epi8(load_m128i(&PREV_LOW), prev_lo),
        ),
        _mm_shuffle_epi8(load_m128i(&CURR_HIGH), curr_hi),
    );
    let required = _mm_or_si128(
        _mm_subs_epu8(prev2, _mm_set1_epi8(0x60)),
        _mm_subs_epu8(prev3, _mm_set1_epi8(0x70)),
    );
    _mm_xor_si128(
        pair,
        _mm_and_si128(required, _mm_set1_epi8(i8::from_ne_bytes([TWO_CONTS]))),
    )
}

#[cfg(test)]
#[expect(
    unsafe_code,
    reason = "tests invoke AVX2 target_feature entry points directly"
)]
mod tests {
    use super::{validate_avx2, validate_masked_u32_and_find_pair_avx2, validate_masked_u32_avx2};
    use crate::test_sizes::{lengths, or_miri};

    #[test]
    fn avx2_aligned_ascii_prefix_preserves_the_first_non_ascii_bytes() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        #[repr(align(64))]
        struct Aligned([u8; 512]);

        for offset in lengths(0..64) {
            let mut storage = Aligned([b'.'; 512]);
            let data = &mut storage.0[offset..offset + 385];
            // Move a scalar (and then an invalid copy) across both the
            // initial unaligned block and every aligned prefix boundary.
            for start in lengths(0..data.len() - 3) {
                let value = &mut data[start..start + 4];
                value.copy_from_slice("🦀".as_bytes());
                // SAFETY: runtime detection confirmed AVX2 above.
                assert!(unsafe { validate_avx2(data) }, "{offset}/{start}");
                data[start + 3] = b'.';
                // SAFETY: runtime detection confirmed AVX2 above.
                assert!(!unsafe { validate_avx2(data) }, "{offset}/{start}");
                data[start..start + 4].fill(b'.');
            }
        }
    }

    #[test]
    fn avx2_overlapping_ascii_probe_preserves_unchecked_suffix() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        #[repr(align(64))]
        struct Aligned([u8; 2113]);

        let compare = |data: &[u8]| {
            // SAFETY: runtime detection confirmed AVX2 above.
            let actual = unsafe { validate_avx2(data) };
            assert_eq!(actual, std::str::from_utf8(data).is_ok(), "{data:02x?}");
        };
        let offsets = or_miri((0..64).collect::<Vec<_>>(), vec![0, 1, 15, 16, 31, 32, 63]);
        let extra_lens = or_miri(
            &[511, 512, 513, 1023, 1024, 1025, 2047, 2048, 2049][..],
            &[512, 2047, 2048, 2049][..],
        );
        for offset in offsets {
            let mut storage = Aligned([b'.'; 2113]);
            for len in lengths(65..=385)
                .into_iter()
                .chain(extra_lens.iter().copied())
            {
                let data = &mut storage.0[offset..offset + len];
                compare(data);
                let unchecked = if len < 2048 {
                    len - len % 64
                } else {
                    let aligned_start = 64 - offset;
                    len - (len - aligned_start) % 128
                };
                for pos in [len - 1, len - 64, unchecked.min(len - 1)] {
                    data[pos] = 0xff;
                    compare(data);
                    data[pos] = b'.';
                    let ascii_end = pos.min(len - 2) + 2;
                    data[ascii_end - 2..ascii_end].copy_from_slice("¢".as_bytes());
                    compare(data);
                    data[ascii_end - 2..ascii_end].fill(b'.');
                }
            }
        }
    }

    #[test]
    fn avx2_previous_bytes_cross_lane_vector_and_block_boundaries() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let compare = |bytes: &[u8]| {
            // SAFETY: runtime detection confirmed AVX2 above.
            let actual = unsafe { validate_avx2(bytes) };
            assert_eq!(actual, std::str::from_utf8(bytes).is_ok(), "{bytes:02x?}");
        };
        // All lane transitions within the first two 64-byte blocks, including
        // the transition into a padded tail at byte 128.
        for cut in (16..=128).step_by(16) {
            for scalar in ['¢', '\u{800}', '\u{d7ff}', '\u{10000}', '\u{10ffff}'] {
                let mut storage = [0; 4];
                let encoded = scalar.encode_utf8(&mut storage).as_bytes();
                for before_cut in 1..encoded.len() {
                    let mut bytes = [b'.'; 133];
                    let start = cut - before_cut;
                    bytes[start..start + encoded.len()].copy_from_slice(encoded);
                    compare(&bytes);
                    compare(&bytes[..cut]);
                    bytes[cut] = b'!';
                    compare(&bytes);
                }
            }
        }
    }

    #[test]
    fn avx2_burst_transitions_and_chunk_masked_pair_scan_match_scalar() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let check_all = |data: &[u8], masked: &[usize], c0: u8, c1: u8, delta: usize| {
            let expected_ok = super::super::validate_spans(data, masked);
            let mut expected_hits = Vec::new();
            if expected_ok {
                super::super::find_pair_scalar(data, 0, c0, c1, delta, &mut expected_hits);
            }
            if masked.is_empty() {
                // SAFETY: runtime detection confirmed AVX2 above.
                assert_eq!(unsafe { validate_avx2(data) }, expected_ok);
            }
            // SAFETY: runtime detection confirmed AVX2 above.
            assert_eq!(
                unsafe { validate_masked_u32_avx2(data, masked) },
                expected_ok,
                "len={} masked={masked:?}",
                data.len()
            );
            let mut actual_hits = Vec::new();
            // SAFETY: runtime detection confirmed AVX2 above.
            let actual_ok = unsafe {
                validate_masked_u32_and_find_pair_avx2(
                    data,
                    masked,
                    c0,
                    c1,
                    delta,
                    &mut actual_hits,
                )
            };
            assert_eq!(
                actual_ok,
                expected_ok,
                "pair len={} delta={delta} masked={masked:?}",
                data.len()
            );
            if expected_ok {
                assert_eq!(
                    actual_hits,
                    expected_hits,
                    "hits len={} delta={delta} masked={masked:?}",
                    data.len()
                );
            }
        };

        // Valid multi-byte cluster followed by >1 KiB ASCII recovery (and then
        // another cluster), plus truncated leads directly before the 512B/1 KiB burst.
        let mut buf = vec![b'a'; 3200];
        buf[64..76].copy_from_slice("Привет".as_bytes());
        buf[500..506].copy_from_slice(b"Google");
        buf[510..516].copy_from_slice(b"Google");
        buf[1600..1606].copy_from_slice("한글".as_bytes());
        buf[2688..2692].copy_from_slice("🦀".as_bytes());
        buf[3190..3196].copy_from_slice(b"Google");

        let offsets: &[usize] = or_miri(&[0, 1, 15, 31, 63], &[0, 1, 63]);
        let lens: &[usize] = or_miri(
            &[0, 63, 64, 511, 512, 513, 1024, 1088, 1600, 2693, 3137],
            &[0, 64, 512, 513, 1600],
        );
        let pairs: &[(u8, u8, usize)] = or_miri(
            &[
                (b'G', b'e', 5),
                (b'G', b'G', 0),
                (b'G', b'x', 0),
                (b'o', b'l', 2),
                (b'a', b'a', 63),
                (b'a', b'G', 520),
            ],
            &[(b'G', b'e', 5), (b'G', b'G', 0), (b'a', b'G', 520)],
        );
        for &offset in offsets {
            for &len in lens {
                let slice = &buf[offset..offset + len];
                for &(c0, c1, delta) in pairs {
                    check_all(slice, &[], c0, c1, delta);
                }
            }
        }

        // Invalid UTF-8 before a >1 KiB ASCII tail must remain rejected when
        // re-entering the ASCII fast loop, for both unmasked and masked APIs.
        let scalars: &[char] = or_miri(&['¢', '\u{800}', '\u{10000}'], &['¢', '\u{10000}']);
        let cuts: &[usize] = or_miri(&[64, 128, 512, 1024], &[64, 512]);
        for &scalar in scalars {
            let mut enc = [0u8; 4];
            let bytes = scalar.encode_utf8(&mut enc).as_bytes();
            for &cut in cuts {
                for keep in 1..bytes.len() {
                    let mut invalid = vec![b'.'; cut + 1600];
                    invalid[cut - keep..cut].copy_from_slice(&bytes[..keep]);
                    check_all(&invalid, &[], b'.', b'.', 1);
                    check_all(&invalid, &[cut + 700], b'.', b'.', 1);
                }
            }
        }

        // Masked invalid 4-byte spans crossing 64B and 512B boundaries, sparse
        // (>512B gap), overlapping, and past the last full chunk.
        let mut masked_buf = vec![b'x'; 2600];
        let masks = [0usize, 61, 62, 509, 510, 1535, 2048, 2558, 2597];
        for &m in &masks {
            let end = (m + 4).min(masked_buf.len());
            masked_buf[m..end].fill(0xff);
        }
        masked_buf[120..132].copy_from_slice("Москва".as_bytes());
        masked_buf[520..526].copy_from_slice(b"Google");
        masked_buf[1533..1539].copy_from_slice(b"Google");
        check_all(&masked_buf, &masks, b'G', b'e', 5);
        check_all(&masked_buf, &masks, 0xff, 0xff, 1);
        check_all(&masked_buf, &masks, 0xff, 0xff, 0);
        // Dropping any in-bounds non-redundant mask exposes 0xff and must fail.
        check_all(
            &masked_buf,
            &[0, 61, 62, 509, 510, 2048, 2558, 2597],
            b'G',
            b'e',
            5,
        );
    }
}
