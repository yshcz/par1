//! x86-64 backends for boolean UTF-8 validation.

use core::arch::x86_64::*;

use super::lookup::{CURR_HIGH, PREV_HIGH, PREV_LOW, TWO_CONTS};

#[inline]
pub(super) fn validate(data: &[u8]) -> bool {
    if data.len() < 64 {
        return std::str::from_utf8(data).is_ok();
    }
    validate_large(data)
}

#[inline(never)]
pub(super) fn validate_large(data: &[u8]) -> bool {
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the feature check confirms AVX2 support.
        return unsafe { validate_avx2(data) };
    }
    if std::arch::is_x86_feature_detected!("sse4.2") {
        // SAFETY: the feature check confirms SSE4.2 support.
        return unsafe { validate_sse42(data) };
    }
    data.is_ascii() || std::str::from_utf8(data).is_ok()
}

// The caller already checked this block for ASCII. Skip that test in the
// selected SIMD backend but check that the final scalar is complete.
#[inline(never)]
pub(super) fn validate_64_non_ascii(data: &[u8; 64]) -> bool {
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the feature check confirms AVX2 support.
        return unsafe { validate_64_avx2(data) };
    }
    if std::arch::is_x86_feature_detected!("sse4.2") {
        // SAFETY: the feature check confirms SSE4.2 support.
        return unsafe { validate_64_sse42(data) };
    }
    std::str::from_utf8(data).is_ok()
}

// Share chunk traversal and tail handling across the two register widths.
macro_rules! validate_blocks {
    ($data:ident, $load:ident, $ascii:ident, $exact:ident, $check:ident, $pending:ident,
     $zero:ident, $or:ident, $testz:ident; $($lane:literal),+) => {{
        let (blocks, tail) = $data.as_chunks::<64>();
        let mut prev = $zero();
        let mut errors = $zero();

        // The common one-block case reuses its loads for ASCII and UTF-8.
        if let ([block], []) = (blocks, tail) {
            let block = $load(block);
            return $ascii(block) || $exact(block);
        }

        // Initially there is no history to check before skipping ASCII.
        let mut blocks = blocks.iter();
        loop {
            let Some(block) = blocks.next() else {
                if tail.is_ascii() {
                    return true;
                }
                break;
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

        for block in blocks {
            let block = $load(block);
            if $ascii(block) {
                // ASCII cannot finish a pending sequence. Record the error
                // before discarding the previous block's history.
                errors = $or(errors, $pending(prev));
                prev = $zero();
            } else {
                $(
                    errors = $or(errors, $check(block[$lane], prev));
                    prev = block[$lane];
                )+
            }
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

const fn vector128(bytes: [u8; 16]) -> __m128i {
    // SAFETY: the types have the same size and accept all bit patterns.
    unsafe { core::mem::transmute(bytes) }
}

const fn vector256(bytes: [u8; 32]) -> __m256i {
    // SAFETY: the types have the same size and accept all bit patterns.
    unsafe { core::mem::transmute(bytes) }
}

const PENDING_256: __m256i = vector256(pending_thresholds::<32>());
const PENDING_128: __m128i = vector128(pending_thresholds::<16>());
const PREVIOUS_HIGH_256: __m256i = vector256(duplicate_lanes(PREV_HIGH));
const PREVIOUS_LOW_256: __m256i = vector256(duplicate_lanes(PREV_LOW));
const CURRENT_HIGH_256: __m256i = vector256(duplicate_lanes(CURR_HIGH));
const PREVIOUS_HIGH_128: __m128i = vector128(PREV_HIGH);
const PREVIOUS_LOW_128: __m128i = vector128(PREV_LOW);
const CURRENT_HIGH_128: __m128i = vector128(CURR_HIGH);

/// # Safety
/// The CPU must support AVX2.
#[inline(never)]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn validate_avx2(data: &[u8]) -> bool {
    let data = skip_ascii_prefix_avx2(data);
    validate_blocks!(
        data, load_avx2, ascii_avx2, check_exact_avx2, check_avx2, pending_avx2,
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
    #[inline(always)]
    fn keep(at: usize) -> [__m256i; 2] {
        let p = super::U32_KEEP_MASK[at..at + 64].as_ptr();
        // SAFETY: both 32-byte loads are within the 64 bytes from `p`
        unsafe {
            [
                _mm256_loadu_si256(p.cast()),
                _mm256_loadu_si256(p.add(32).cast()),
            ]
        }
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
///
/// # Safety
/// The CPU must support AVX2.
#[inline(never)]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn validate_masked_u32_avx2(data: &[u8], masked: &[usize]) -> bool {
    let mut unused_hits = Vec::new();
    validate_masked_u32_avx2_inner::<true, false>(data, masked, 0, 0, 0, &mut unused_hits)
}

#[inline]
#[target_feature(enable = "avx2")]
fn scan_pair_block_avx2(
    raw: [__m256i; 2],
    data: &[u8],
    base: usize,
    vc0: __m256i,
    vc1: __m256i,
    delta: usize,
    hits: &mut Vec<usize>,
) {
    let [eq_a, eq_b] = if delta == 0 {
        [
            _mm256_cmpeq_epi8(raw[0], vc0),
            _mm256_cmpeq_epi8(raw[1], vc0),
        ]
    } else {
        // SAFETY: caller ensures `base + delta + 64 <= data.len()`.
        let [s_a, s_b] = unsafe {
            let p = data.as_ptr().add(base + delta);
            [
                _mm256_loadu_si256(p.cast()),
                _mm256_loadu_si256(p.add(32).cast()),
            ]
        };
        [
            _mm256_and_si256(_mm256_cmpeq_epi8(raw[0], vc0), _mm256_cmpeq_epi8(s_a, vc1)),
            _mm256_and_si256(_mm256_cmpeq_epi8(raw[1], vc0), _mm256_cmpeq_epi8(s_b, vc1)),
        ]
    };
    let any = _mm256_or_si256(eq_a, eq_b);
    if _mm256_movemask_epi8(any) != 0 {
        let m0 = _mm256_movemask_epi8(eq_a) as u32;
        let m1 = _mm256_movemask_epi8(eq_b) as u32;
        let mut mask = u64::from(m0) | (u64::from(m1) << 32);
        while mask != 0 {
            let tz = mask.trailing_zeros() as usize;
            hits.push(base + tz);
            mask &= mask - 1;
        }
    }
}

/// SSE2 baseline (16 bytes/iter) anchor-pair scan for x86-64.
pub(super) fn find_pair_sse2(data: &[u8], c0: u8, c1: u8, delta: usize, hits: &mut Vec<usize>) {
    if delta >= data.len() || (delta == 0 && c0 != c1) {
        return;
    }
    let limit = data.len() - delta;
    // SAFETY: SSE2 is baseline on x86_64.
    let (vc0, vc1) = unsafe { (_mm_set1_epi8(c0 as i8), _mm_set1_epi8(c1 as i8)) };
    let mut base = 0usize;
    while base + 16 <= limit {
        // SAFETY: SSE2 is baseline on x86_64 and `base + delta + 16 <= data.len()`.
        let mut mask = unsafe {
            let p0 = data.as_ptr().add(base);
            let a = _mm_loadu_si128(p0.cast());
            let m0 = _mm_cmpeq_epi8(a, vc0);
            let eq = if delta == 0 {
                m0
            } else {
                let b = _mm_loadu_si128(p0.add(delta).cast());
                _mm_and_si128(m0, _mm_cmpeq_epi8(b, vc1))
            };
            _mm_movemask_epi8(eq) as u32
        };
        while mask != 0 {
            let tz = mask.trailing_zeros() as usize;
            hits.push(base + tz);
            mask &= mask - 1;
        }
        base += 16;
    }
    super::find_pair_scalar(data, base, c0, c1, delta, hits);
}

/// AVX2 (64 bytes/iter) anchor-pair scan.
///
/// # Safety
/// The CPU must support AVX2.
#[inline(never)]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn find_pair_avx2(
    data: &[u8],
    c0: u8,
    c1: u8,
    delta: usize,
    hits: &mut Vec<usize>,
) {
    if delta >= data.len() || (delta == 0 && c0 != c1) {
        return;
    }
    let limit = data.len() - delta;
    let vc0 = _mm256_set1_epi8(c0 as i8);
    let vc1 = _mm256_set1_epi8(c1 as i8);
    let mut base = 0usize;
    while base + 64 <= limit {
        // SAFETY: `base + 64 <= limit <= data.len()`.
        let raw = unsafe {
            let p = data.as_ptr().add(base);
            [
                _mm256_loadu_si256(p.cast()),
                _mm256_loadu_si256(p.add(32).cast()),
            ]
        };
        scan_pair_block_avx2(raw, data, base, vc0, vc1, delta, hits);
        base += 64;
    }
    super::find_pair_scalar(data, base, c0, c1, delta, hits);
}

#[inline]
#[target_feature(enable = "avx2")]
fn validate_masked_u32_avx2_inner<const HAS_MASKS: bool, const FIND_PAIR: bool>(
    data: &[u8],
    masked: &[usize],
    c0: u8,
    c1: u8,
    delta: usize,
    hits: &mut Vec<usize>,
) -> bool {
    let limit = if FIND_PAIR && !(delta == 0 && c0 != c1) {
        data.len().saturating_sub(delta)
    } else {
        0
    };
    let vc0 = _mm256_set1_epi8(c0 as i8);
    let vc1 = _mm256_set1_epi8(c1 as i8);
    let (blocks, tail) = data.as_chunks::<64>();
    let mut prev = _mm256_setzero_si256();
    let mut errors = _mm256_setzero_si256();
    let mut next = 0usize;
    let mut base = 0usize;
    let mut pair_done = 0usize;
    for block in blocks {
        let raw = load_avx2(block);
        if FIND_PAIR && base + 64 <= limit {
            scan_pair_block_avx2(raw, data, base, vc0, vc1, delta, hits);
            pair_done = base + 64;
        }
        let [a, b] = if HAS_MASKS {
            mask_u32_avx2(raw, masked, &mut next, base)
        } else {
            raw
        };
        base += 64;
        if ascii_avx2([a, b]) {
            // ASCII cannot finish a pending sequence
            errors = _mm256_or_si256(errors, pending_avx2(prev));
            prev = _mm256_setzero_si256();
        } else {
            errors = _mm256_or_si256(errors, check_avx2(a, prev));
            errors = _mm256_or_si256(errors, check_avx2(b, a));
            prev = b;
        }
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

/// SSE2 baseline (16 bytes/iter) zero-allocation substring pair search.
///
/// # Safety
/// `needle` must be non-empty, `offset + delta < needle.len()`, and
/// `haystack.len() >= needle.len()` with `haystack.len() - needle.len() + 1 >= 16`.
pub(super) unsafe fn find_subslice_pair_sse2(
    haystack: &[u8],
    needle: &[u8],
    offset: usize,
    delta: usize,
) -> Option<usize> {
    let nlen = needle.len();
    let count = haystack.len() - nlen + 1;
    debug_assert!(count >= 16);
    let c0 = needle[offset];
    let c1 = needle[offset + delta];
    // SAFETY: SSE2 is baseline on x86_64.
    let (vc0, vc1) = unsafe { (_mm_set1_epi8(c0 as i8), _mm_set1_epi8(c1 as i8)) };
    let check_16 = |base: usize| -> Option<usize> {
        // SAFETY: SSE2 is baseline on x86_64 and
        // `base + offset + delta + 16 <= count + (nlen - 1) == haystack.len()`.
        let mask = unsafe {
            let p0 = haystack.as_ptr().add(base + offset);
            let m0 = _mm_cmpeq_epi8(_mm_loadu_si128(p0.cast()), vc0);
            let eq = if nlen == 1 {
                m0
            } else {
                let m1 = _mm_cmpeq_epi8(_mm_loadu_si128(p0.add(delta).cast()), vc1);
                _mm_and_si128(m0, m1)
            };
            _mm_movemask_epi8(eq) as u32
        };
        super::verify_subslice_mask(haystack, needle, base, mask)
    };

    let mut base = 0usize;
    while base + 16 <= count {
        if let Some(found) = check_16(base) {
            return Some(found);
        }
        base += 16;
    }
    if base < count {
        return check_16(count - 16);
    }
    None
}

#[inline]
#[target_feature(enable = "avx2")]
fn check_subslice_32_avx2(
    haystack: &[u8],
    needle: &[u8],
    offset: usize,
    delta: usize,
    base: usize,
    vc0: __m256i,
    vc1: __m256i,
) -> Option<usize> {
    let nlen = needle.len();
    // SAFETY: AVX2 is active and
    // `base + offset + delta + 32 <= count + (nlen - 1) == haystack.len()`.
    let mask = unsafe {
        let p0 = haystack.as_ptr().add(base + offset);
        let m0 = _mm256_cmpeq_epi8(_mm256_loadu_si256(p0.cast()), vc0);
        let eq = if nlen == 1 {
            m0
        } else {
            let m1 = _mm256_cmpeq_epi8(_mm256_loadu_si256(p0.add(delta).cast()), vc1);
            _mm256_and_si256(m0, m1)
        };
        _mm256_movemask_epi8(eq) as u32
    };
    super::verify_subslice_mask(haystack, needle, base, mask)
}

/// AVX2 (32 bytes/iter) zero-allocation substring pair search.
///
/// # Safety
/// The CPU must support AVX2, `needle` must be non-empty,
/// `offset + delta < needle.len()`, and `haystack.len() - needle.len() + 1 >= 32`.
#[inline(never)]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn find_subslice_pair_avx2(
    haystack: &[u8],
    needle: &[u8],
    offset: usize,
    delta: usize,
) -> Option<usize> {
    let nlen = needle.len();
    let count = haystack.len() - nlen + 1;
    debug_assert!(count >= 32);
    let c0 = needle[offset];
    let c1 = needle[offset + delta];
    let vc0 = _mm256_set1_epi8(c0 as i8);
    let vc1 = _mm256_set1_epi8(c1 as i8);

    let mut base = 0usize;
    while base + 32 <= count {
        if let Some(found) = check_subslice_32_avx2(haystack, needle, offset, delta, base, vc0, vc1)
        {
            return Some(found);
        }
        base += 32;
    }
    if base < count {
        return check_subslice_32_avx2(haystack, needle, offset, delta, count - 32, vc0, vc1);
    }
    None
}

/// Fused single-load AVX2 UTF-8 validation (with 4-byte masked `u32` spans)
/// and anchor-pair prefilter scan.
///
/// # Safety
/// The CPU must support AVX2.
#[inline(never)]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn validate_masked_u32_and_find_pair_avx2(
    data: &[u8],
    masked: &[usize],
    c0: u8,
    c1: u8,
    delta: usize,
    hits: &mut Vec<usize>,
) -> bool {
    if masked.is_empty() {
        validate_masked_u32_avx2_inner::<false, true>(data, masked, c0, c1, delta, hits)
    } else {
        validate_masked_u32_avx2_inner::<true, true>(data, masked, c0, c1, delta, hits)
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn ascii_128_avx2(block: &[u8; 128]) -> bool {
    let p = block.as_ptr();
    // SAFETY: all four unaligned loads fit in the initialized block.
    let [a, b, c, d] = unsafe {
        [
            _mm256_loadu_si256(p.cast()),
            _mm256_loadu_si256(p.add(32).cast()),
            _mm256_loadu_si256(p.add(64).cast()),
            _mm256_loadu_si256(p.add(96).cast()),
        ]
    };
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
    let p = block.as_ptr();
    // SAFETY: both 32-byte loads fit in the block and accept unaligned pointers.
    unsafe {
        [
            _mm256_loadu_si256(p.cast()),
            _mm256_loadu_si256(p.add(32).cast()),
        ]
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn ascii_avx2([a, b]: [__m256i; 2]) -> bool {
    _mm256_movemask_epi8(_mm256_or_si256(a, b)) == 0
}

#[inline]
#[target_feature(enable = "avx2")]
fn pending_avx2(prev: __m256i) -> __m256i {
    _mm256_subs_epu8(prev, PENDING_256)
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
            _mm256_shuffle_epi8(PREVIOUS_HIGH_256, prev_hi),
            _mm256_shuffle_epi8(PREVIOUS_LOW_256, prev_lo),
        ),
        _mm256_shuffle_epi8(CURRENT_HIGH_256, curr_hi),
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

/// # Safety
/// The CPU must support SSE4.2.
#[inline(never)]
#[target_feature(enable = "sse4.2")]
pub(super) unsafe fn validate_sse42(data: &[u8]) -> bool {
    validate_blocks!(
        data, load_sse42, ascii_sse42, check_exact_sse42, check_sse42, pending_sse42,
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
    let p = block.as_ptr();
    // SAFETY: all four 16-byte loads fit in the block and accept unaligned pointers.
    unsafe {
        [
            _mm_loadu_si128(p.cast()),
            _mm_loadu_si128(p.add(16).cast()),
            _mm_loadu_si128(p.add(32).cast()),
            _mm_loadu_si128(p.add(48).cast()),
        ]
    }
}

#[inline]
#[target_feature(enable = "sse4.2")]
fn ascii_sse42([a, b, c, d]: [__m128i; 4]) -> bool {
    _mm_movemask_epi8(_mm_or_si128(_mm_or_si128(a, b), _mm_or_si128(c, d))) == 0
}

#[inline]
#[target_feature(enable = "sse4.2")]
fn pending_sse42(prev: __m128i) -> __m128i {
    _mm_subs_epu8(prev, PENDING_128)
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
            _mm_shuffle_epi8(PREVIOUS_HIGH_128, prev_hi),
            _mm_shuffle_epi8(PREVIOUS_LOW_128, prev_lo),
        ),
        _mm_shuffle_epi8(CURRENT_HIGH_128, curr_hi),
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
mod tests {
    use super::validate_avx2;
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
}
