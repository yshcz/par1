//! Cache-line-aligned byte-dictionary hash buckets and mid-length equality check.

use crate::dispatch::CpuToken;

pub(super) const LANES: usize = 4;

pub(super) const MIN_BITS: u32 = 6;

/// Bucket positions come from the 28 hash bits of the tag.
pub(super) const MAX_BITS: u32 = 26;

/// Validated power-of-two bucket slice indexed by the top `bits` of a 32-bit tag.
#[derive(Clone, Copy)]
pub(super) struct TableView<'a> {
    buckets: &'a [Bucket],
    shift: u32,
}

impl<'a> TableView<'a> {
    /// Creates a view after verifying `buckets.len() == 1 << bits` for a valid shift.
    #[inline(always)]
    pub(super) fn new(buckets: &'a [Bucket], bits: u32) -> Self {
        assert!((MIN_BITS..=MAX_BITS).contains(&bits) && buckets.len() == 1usize << bits);
        Self {
            buckets,
            shift: 32 - bits,
        }
    }

    /// Bucket addressed by the top bits of `tag`.
    #[inline(always)]
    pub(super) fn get(self, tag: u32) -> &'a Bucket {
        let idx = (tag >> self.shift) as usize;
        // SAFETY: [invariant] `Self::new` verified `buckets.len() == 1 << (32 - shift)`
        // with `shift <= 32 - MIN_BITS`, so `tag >> shift < buckets.len()`.
        #[expect(unsafe_code)]
        unsafe {
            self.buckets.get_unchecked(idx)
        }
    }
}

#[cfg(target_arch = "x86_64")]
const TZ4: [u8; 16] = [0, 0, 1, 0, 2, 0, 1, 0, 3, 0, 1, 0, 2, 0, 1, 0];

/// `m.bit_width()` for each 4-bit mask `m` in `0..16` (highest set bit index plus one, or 0).
#[cfg(target_arch = "x86_64")]
const BW4: [u8; 16] = [0, 1, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4];

/// One cache line of 4 slots, filled in lane order.
///
/// A slot has a tag (28 hash bits above 4 class bits), its key plus one, and a word: the
/// zero-padded value if it has at most `INLINE_LEN` bytes, or else its length in the
/// high and the offset of its bytes in the page in the low 32 bits. An inline value
/// matches on tag and word alone, as the class holds its length.
#[derive(Debug, Clone, Copy, Default)]
#[repr(C, align(64))]
pub(super) struct Bucket {
    pub(super) tags: [u32; LANES],
    pub(super) keys: [u32; LANES],
    pub(super) words: [u64; LANES],
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[target_feature(enable = "neon")]
#[inline]
fn load_u32x4_neon(s: &[u32; 4]) -> std::arch::aarch64::uint32x4_t {
    use std::arch::aarch64::*;

    let lo = u64::from(s[0]) | (u64::from(s[1]) << 32);
    let hi = u64::from(s[2]) | (u64::from(s[3]) << 32);
    vreinterpretq_u32_u64(vcombine_u64(vcreate_u64(lo), vcreate_u64(hi)))
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[target_feature(enable = "neon")]
#[inline]
fn find_inline_neon(bucket: &Bucket, tag: u32, word: u64) -> Option<u32> {
    use std::arch::aarch64::*;

    let t = load_u32x4_neon(&bucket.tags);
    let k = load_u32x4_neon(&bucket.keys);
    let w0 = vcombine_u64(vcreate_u64(bucket.words[0]), vcreate_u64(bucket.words[1]));
    let w1 = vcombine_u64(vcreate_u64(bucket.words[2]), vcreate_u64(bucket.words[3]));
    let mt = vceqq_u32(t, vdupq_n_u32(tag));
    let wd = vdupq_n_u64(word);
    let mw = vuzp1q_u32(
        vreinterpretq_u32_u64(vceqq_u64(w0, wd)),
        vreinterpretq_u32_u64(vceqq_u64(w1, wd)),
    );
    vmaxvq_u32(vandq_u32(vandq_u32(mt, mw), k)).checked_sub(1)
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[target_feature(enable = "neon")]
#[inline]
fn find_tag_neon(tags: &[u32; LANES], tag: u32) -> u32 {
    use std::arch::aarch64::*;

    let t = load_u32x4_neon(tags);
    let ids = load_u32x4_neon(&[1, 2, 3, 4]);
    vmaxvq_u32(vandq_u32(vceqq_u32(t, vdupq_n_u32(tag)), ids))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
#[inline]
fn load_u8x16_sse2(s: &[u8; 16]) -> std::arch::x86_64::__m128i {
    let w = |i: usize| i32::from_ne_bytes(s[i..i + 4].try_into().unwrap());
    std::arch::x86_64::_mm_setr_epi32(w(0), w(4), w(8), w(12))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
#[inline]
fn find_inline_sse2(bucket: &Bucket, tag: u32, word: u64) -> usize {
    use std::arch::x86_64::*;

    const {
        assert!(align_of::<Bucket>() >= 16);
        assert!(std::mem::offset_of!(Bucket, tags) == 0);
        assert!(std::mem::offset_of!(Bucket, words) == 32);
    }
    // SAFETY: [invariant] `Bucket` is `repr(C, align(64))` with `tags` at offset 0
    // and `words` at offset 32, so all three 16-byte loads are 16-byte aligned.
    #[expect(unsafe_code)]
    let (t, w0, w1) = unsafe {
        (
            _mm_load_si128(bucket.tags.as_ptr().cast()),
            _mm_load_si128(bucket.words.as_ptr().cast()),
            _mm_load_si128(bucket.words[2..].as_ptr().cast()),
        )
    };
    let (w0, w1) = (_mm_castsi128_ps(w0), _mm_castsi128_ps(w1));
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
    _mm_movemask_ps(_mm_castsi128_ps(eq)) as usize & 0xF
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
#[inline]
fn find_tag_sse2(bucket: &Bucket, tag: u32) -> u32 {
    use std::arch::x86_64::*;

    const {
        assert!(align_of::<Bucket>() >= 16);
        assert!(std::mem::offset_of!(Bucket, tags) == 0);
    }
    // SAFETY: [invariant] `Bucket` is `repr(C, align(64))` with `tags` at offset 0.
    #[expect(unsafe_code)]
    let t = unsafe { _mm_load_si128(bucket.tags.as_ptr().cast()) };
    let m = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(
        t,
        _mm_set1_epi32(tag as i32),
    ))) as usize
        & 0xF;
    u32::from(BW4[m])
}

impl Bucket {
    /// Key of the inline value with `tag` and `word` if it is in this bucket.
    ///
    /// With `SPARSE`, for tables most of whose values are alone in their bucket, x86_64
    /// compares lane by lane: its branches predict well there and cost less than the
    /// vector compare, which wins once the lane of a match varies.
    #[inline(always)]
    pub(super) fn find_inline<const SPARSE: bool>(&self, tag: u32, word: u64) -> Option<u32> {
        // At most one lane matches and stored keys are offset by one, so the largest
        // masked key is the match
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        {
            // SAFETY: [cpu-feature] NEON is part of the aarch64 baseline.
            #[expect(unsafe_code)]
            unsafe {
                find_inline_neon(self, tag, word)
            }
        }

        #[cfg(target_arch = "x86_64")]
        {
            if SPARSE {
                return self.find_inline_lanes(tag, word);
            }

            // SAFETY: [cpu-feature] SSE2 is part of the x86_64 baseline.
            #[expect(unsafe_code)]
            let m = unsafe { find_inline_sse2(self, tag, word) };
            (m != 0).then(|| {
                let lane = usize::from(TZ4[m]) & (LANES - 1);
                self.keys[lane] - 1
            })
        }

        #[cfg(not(any(
            all(target_arch = "aarch64", target_endian = "little"),
            target_arch = "x86_64"
        )))]
        self.find_inline_lanes(tag, word)
    }

    /// [`Self::find_inline`] lane by lane.
    #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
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
    pub(super) fn find_tag(&self, tag: u32) -> u32 {
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        {
            // SAFETY: [cpu-feature] NEON is part of the aarch64 baseline.
            #[expect(unsafe_code)]
            unsafe {
                find_tag_neon(&self.tags, tag)
            }
        }

        #[cfg(target_arch = "x86_64")]
        {
            // SAFETY: [cpu-feature] SSE2 is part of the x86_64 baseline.
            #[expect(unsafe_code)]
            unsafe {
                find_tag_sse2(self, tag)
            }
        }

        #[cfg(not(any(
            all(target_arch = "aarch64", target_endian = "little"),
            target_arch = "x86_64"
        )))]
        {
            (0..LANES).fold(0, |a, l| if self.tags[l] == tag { l as u32 + 1 } else { a })
        }
    }

    #[inline(always)]
    pub(super) fn tag_mask(&self, tag: u32) -> u32 {
        (0..LANES).fold(0, |m, l| m | (u32::from(self.tags[l] == tag) << l))
    }

    #[inline(always)]
    pub(super) fn is_full(&self) -> bool {
        self.tags[LANES - 1] != 0
    }

    #[inline(always)]
    pub(super) fn first_free(&self) -> usize {
        // Lanes fill in order, so the occupied ones are a prefix
        self.tags.iter().map(|&t| usize::from(t != 0)).sum()
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
fn is_zero_128_avx2(x: std::arch::x86_64::__m128i) -> bool {
    std::arch::x86_64::_mm_testz_si128(x, x) != 0
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
#[inline]
fn eq_mid_bytes_sse2<C: CpuToken>(
    ah: &[u8; 16],
    at: &[u8; 16],
    bh: &[u8; 16],
    bt: &[u8; 16],
) -> bool {
    use std::arch::x86_64::*;

    let dh = _mm_xor_si128(load_u8x16_sse2(ah), load_u8x16_sse2(bh));
    let dt = _mm_xor_si128(load_u8x16_sse2(at), load_u8x16_sse2(bt));
    let d = _mm_or_si128(dh, dt);
    if C::HAS_AVX2 {
        // SAFETY: [cpu-feature] `C::HAS_AVX2` is sealed to tokens that verified AVX2.
        #[expect(unsafe_code)]
        unsafe {
            is_zero_128_avx2(d)
        }
    } else {
        _mm_movemask_epi8(_mm_cmpeq_epi8(d, _mm_setzero_si128())) == 0xffff
    }
}

/// Equality of two `16..=32`-byte values given their first and last 16-byte chunks.
#[inline(always)]
pub(super) fn eq_mid_chunks<C: CpuToken>(
    ah: &[u8; 16],
    at: &[u8; 16],
    bh: &[u8; 16],
    bt: &[u8; 16],
    _token: C,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: [cpu-feature] SSE2 is part of the x86_64 baseline.
        #[expect(unsafe_code)]
        unsafe {
            eq_mid_bytes_sse2::<C>(ah, at, bh, bt)
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let dh = u128::from_ne_bytes(*ah) ^ u128::from_ne_bytes(*bh);
        let dt = u128::from_ne_bytes(*at) ^ u128::from_ne_bytes(*bt);
        (dh | dt) == 0
    }
}

/// Equality of two equal-length slices of `16..=32` bytes via overlapping 16-byte loads.
#[inline(always)]
pub(super) fn eq_mid_bytes<C: CpuToken>(a: &[u8], b: &[u8], token: C) -> bool {
    debug_assert_eq!(a.len(), b.len());
    let (Some(ah), Some(at), Some(bh), Some(bt)) = (
        a.first_chunk::<16>(),
        a.last_chunk::<16>(),
        b.first_chunk::<16>(),
        b.last_chunk::<16>(),
    ) else {
        return false;
    };
    eq_mid_chunks(ah, at, bh, bt, token)
}
