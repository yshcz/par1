//! Bitmaps, bit chunks, and runs of set bits.
//!
//! Arrow and Parquet store bits LSB-first: bit `i` of a bitmap is bit
//! `i % 8` of byte `i / 8`, counted from the least significant bit. The types
//! here read and count such bitmaps without the alignment requirements of
//! `arrow_buffer::bit_chunk_iterator`, and they never allocate.
//!
//! - [`BitChunks`] yields whole 64-bit chunks from an arbitrary bit offset,
//!   then the bits of the remainder.
//! - [`UnalignedBitChunk`] yields aligned 64-bit words plus the unaligned
//!   prefix and suffix, in the order of the logical bits.
//! - [`BitSliceIterator`] yields the `(start, end)` ranges of the set bits.
//! - [`Runs`] yields the `(start, end)` ranges of the rows a mask selects,
//!   including the single range of an all-valid bitmap.
//!
//! Every type reports positions relative to the first bit of the range it was
//! given, not relative to the start of the bitmap. A constructor panics if the
//! range does not fit its bitmap; callers that read untrusted lengths use
//! [`try_count_set_bits`] or build the range from an [`crate::mask::Mask`],
//! which validates it.

/// The low `n` bits of a 64-bit word; `n` must be at most 64.
#[inline(always)]
pub(crate) const fn low_bits(n: u32) -> u64 {
    if n >= 64 { u64::MAX } else { (1u64 << n) - 1 }
}

/// The number of bytes that hold `bits` bits.
#[inline(always)]
pub(crate) const fn bytes_for_bits(bits: usize) -> usize {
    bits.div_ceil(8)
}

/// Bit `index` of `bytes`, or `false` if it is past the end.
#[inline(always)]
#[must_use]
pub fn get_bit(bytes: &[u8], index: usize) -> bool {
    match bytes.get(index / 8) {
        Some(byte) => byte & (1 << (index % 8)) != 0,
        None => false,
    }
}

/// Sets bit `index` of `bytes` to `value`, or does nothing if it is past the
/// end.
#[inline(always)]
pub fn set_bit(bytes: &mut [u8], index: usize, value: bool) {
    let Some(byte) = bytes.get_mut(index / 8) else {
        return;
    };
    let mask = 1u8 << (index % 8);
    if value {
        *byte |= mask;
    } else {
        *byte &= !mask;
    }
}

/// Reads the up to eight bytes at `at` as a little-endian word, zero-padded
/// past the end.
#[inline(always)]
pub(crate) fn read_u64_le(bytes: &[u8], at: usize) -> u64 {
    let mut buf = [0u8; 8];
    let available = bytes.len().saturating_sub(at).min(8);
    if let Some(src) = bytes.get(at..at + available) {
        buf[..available].copy_from_slice(src);
    }
    u64::from_le_bytes(buf)
}

/// The number of set bits in bits `offset..offset + len` of `bytes`.
///
/// # Panics
///
/// Panics if the range is past the end of `bytes`.
#[must_use]
pub fn count_set_bits(bytes: &[u8], offset: usize, len: usize) -> usize {
    UnalignedBitChunk::new(bytes, offset, len).count_ones()
}

/// [`count_set_bits`] that returns an error instead of panicking on a range
/// past the end of `bytes`.
pub fn try_count_set_bits(
    bytes: &[u8],
    offset: usize,
    len: usize,
) -> Result<usize, crate::error::IrError> {
    match offset.checked_add(len) {
        Some(end) if end <= bytes.len().saturating_mul(8) => Ok(count_set_bits(bytes, offset, len)),
        _ => Err(crate::error::IrError::bit_range(
            "count_set_bits",
            offset,
            len,
            bytes.len().saturating_mul(8),
        )),
    }
}

/// Whole 64-bit chunks of a bitmap that starts at an arbitrary bit offset,
/// then its remainder.
///
/// The first bit of the range is the least significant bit of the first word
/// [`Self::iter`] yields. The last work of the remainder has its high bits
/// zero, so a caller that counts or packs them sees exactly the range.
#[derive(Debug, Clone, Copy)]
pub struct BitChunks<'a> {
    /// The bitmap from the byte of the first bit on.
    buffer: &'a [u8],
    /// The bit of `buffer` the range starts at, in `0..8`.
    bit_offset: usize,
    /// The number of whole 64-bit words.
    chunk_len: usize,
    /// The number of bits after them, in `0..64`.
    remainder_len: usize,
}

impl<'a> BitChunks<'a> {
    /// The chunks of bits `offset..offset + len` of `buffer`.
    ///
    /// # Panics
    ///
    /// Panics if the range is past the end of `buffer`.
    #[inline]
    pub fn new(buffer: &'a [u8], offset: usize, len: usize) -> Self {
        let end = offset
            .checked_add(len)
            .expect("bit range offset + len overflows");
        assert!(
            end <= buffer.len().saturating_mul(8),
            "bit range {offset}..{end} is past the {} bits of the bitmap",
            buffer.len().saturating_mul(8)
        );
        let byte_offset = offset / 8;
        Self {
            buffer: &buffer[byte_offset..],
            bit_offset: offset % 8,
            chunk_len: len / 64,
            remainder_len: len % 64,
        }
    }

    /// The number of whole 64-bit chunks.
    #[inline]
    #[must_use]
    pub const fn chunk_len(&self) -> usize {
        self.chunk_len
    }

    /// The number of bits after the whole chunks, in `0..64`.
    #[inline]
    #[must_use]
    pub const fn remainder_len(&self) -> usize {
        self.remainder_len
    }

    /// The bits after the whole chunks, as a word of which only the low
    /// [`Self::remainder_len`] bits are part of the range.
    #[inline]
    #[must_use]
    pub fn remainder_bits(&self) -> u64 {
        let len = self.remainder_len;
        if len == 0 {
            return 0;
        }
        let at = self.chunk_len * 8;
        let word = read_u64_le(self.buffer, at);
        let bits = match self.bit_offset {
            0 => word,
            offset => {
                let next = self.buffer.get(at + 8).copied().map_or(0, u64::from);
                (word >> offset) | (next << (64 - offset))
            }
        };
        bits & low_bits(len as u32)
    }

    /// The `index`th whole chunk, the value [`Self::iter`] yields at that
    /// position.
    ///
    /// # Panics
    ///
    /// Panics if `index` is at or past [`Self::chunk_len`].
    #[inline]
    #[must_use]
    pub fn chunk(&self, index: usize) -> u64 {
        assert!(index < self.chunk_len, "chunk index out of bounds");
        read_chunk(self.buffer, self.bit_offset, index)
    }

    /// Iterates over the whole 64-bit chunks.
    #[inline]
    pub fn iter(&self) -> BitChunkIterator<'a> {
        BitChunkIterator {
            buffer: self.buffer,
            bit_offset: self.bit_offset,
            chunk_len: self.chunk_len,
            index: 0,
        }
    }

    /// Iterates over the whole chunks, then the remainder as a zero-padded
    /// word.
    #[inline]
    pub fn iter_padded(&self) -> impl Iterator<Item = u64> + 'a {
        self.iter().chain(std::iter::once(self.remainder_bits()))
    }

    /// The number of `u64` values that hold the range, including a padded
    /// remainder.
    #[inline]
    #[must_use]
    pub const fn num_u64s(&self) -> usize {
        if self.remainder_len > 0 {
            self.chunk_len + 1
        } else {
            self.chunk_len
        }
    }

    /// The number of bytes that hold the range.
    #[inline]
    #[must_use]
    pub const fn num_bytes(&self) -> usize {
        bytes_for_bits(self.chunk_len * 64 + self.remainder_len)
    }
}

/// Reads the `index`th whole chunk of `buffer`, whose first bit is bit
/// `bit_offset` of the buffer.
#[inline]
fn read_chunk(buffer: &[u8], bit_offset: usize, index: usize) -> u64 {
    let at = index * 8;
    // The constructor guarantees the bytes of the chunk and, when the range
    // does not start on a byte boundary, the byte after it
    debug_assert!(at + 8 <= buffer.len());
    let word = u64::from_le_bytes(*buffer[at..].first_chunk::<8>().expect("full bitmap word"));
    match bit_offset {
        0 => word,
        offset => {
            let next = buffer.get(at + 8).copied().map_or(0, u64::from);
            (word >> offset) | (next << (64 - offset))
        }
    }
}

/// Iterates over the whole 64-bit chunks of a [`BitChunks`].
#[derive(Debug, Clone)]
pub struct BitChunkIterator<'a> {
    buffer: &'a [u8],
    bit_offset: usize,
    chunk_len: usize,
    index: usize,
}

impl Iterator for BitChunkIterator<'_> {
    type Item = u64;

    #[inline]
    fn next(&mut self) -> Option<u64> {
        if self.index >= self.chunk_len {
            return None;
        }
        let word = read_chunk(self.buffer, self.bit_offset, self.index);
        self.index += 1;
        Some(word)
    }

    #[inline]
    fn nth(&mut self, n: usize) -> Option<u64> {
        self.index = self.index.saturating_add(n).min(self.chunk_len);
        self.next()
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let left = self.chunk_len - self.index;
        (left, Some(left))
    }
}

impl ExactSizeIterator for BitChunkIterator<'_> {}

impl<'a> IntoIterator for BitChunks<'a> {
    type Item = u64;
    type IntoIter = BitChunkIterator<'a>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<'a> IntoIterator for &BitChunks<'a> {
    type Item = u64;
    type IntoIter = BitChunkIterator<'a>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

/// Aligned 64-bit words of a bitmap that starts at an arbitrary bit offset,
/// with the unaligned prefix and suffix around them.
///
/// The logical bits are the low bits of the prefix from
/// [`Self::lead_padding`] on, then every bit of [`Self::chunks`], then the low
/// bits of the suffix before [`Self::trailing_padding`]. Padding bits are
/// zero. This is the layout of
/// `arrow_buffer::bit_chunk_iterator::UnalignedBitChunk`, so code that counts
/// or scans words can move between the two without changing its arithmetic.
#[derive(Debug, Clone, Copy)]
pub struct UnalignedBitChunk<'a> {
    lead_padding: usize,
    trailing_padding: usize,
    prefix: Option<u64>,
    chunks: &'a [u64],
    suffix: Option<u64>,
}

impl<'a> UnalignedBitChunk<'a> {
    /// The words of bits `offset..offset + len` of `buffer`.
    ///
    /// # Panics
    ///
    /// Panics if the range is past the end of `buffer`.
    #[inline]
    pub fn new(buffer: &'a [u8], offset: usize, len: usize) -> Self {
        assert!(
            offset
                .checked_add(len)
                .is_some_and(|end| end.div_ceil(8) <= buffer.len()),
            "bitmap window out of bounds"
        );
        if len == 0 {
            return Self {
                lead_padding: 0,
                trailing_padding: 0,
                prefix: None,
                chunks: &[],
                suffix: None,
            };
        }

        let skip = offset % 8;
        let bytes = &buffer[offset / 8..(offset + len).div_ceil(8)];
        // SAFETY: every bit pattern is a valid u64. align_to separates the
        // bytes at either end that cannot be borrowed as aligned words.
        let (head, mut chunks, tail) = unsafe { bytes.align_to::<u64>() };

        // If the entire window is shorter than one word and none of it was
        // aligned, just keep it in a single word starting at its first byte.
        if chunks.is_empty() {
            let first = read_u64_le(bytes, 0);
            let lanes = skip + len;
            let trailing_padding = (64 - lanes % 64) % 64;
            return if lanes <= 64 {
                Self {
                    lead_padding: skip,
                    trailing_padding,
                    prefix: Some(first & !low_bits(skip as u32) & low_bits(lanes as u32)),
                    chunks: &[],
                    suffix: None,
                }
            } else {
                Self {
                    lead_padding: skip,
                    trailing_padding,
                    prefix: Some(first & !low_bits(skip as u32)),
                    chunks: &[],
                    suffix: Some(read_u64_le(bytes, 8) & low_bits((lanes - 64) as u32)),
                }
            };
        }

        let head_padding = if head.is_empty() {
            0
        } else {
            64 - head.len() * 8
        };
        let lead_padding = head_padding + skip;
        let trailing_padding = (64 - (len % 64 + lead_padding) % 64) % 64;
        let last_mask = u64::MAX >> trailing_padding;

        let prefix = if !head.is_empty() {
            Some((read_u64_le(head, 0) << head_padding) & !low_bits(lead_padding as u32))
        } else if skip != 0 {
            let (first, rest) = chunks.split_first().expect("at least one word");
            chunks = rest;
            let mut first = u64::from_le(*first) & !low_bits(skip as u32);
            if chunks.is_empty() && tail.is_empty() {
                first &= last_mask;
            }
            Some(first)
        } else {
            None
        };

        let suffix = if !tail.is_empty() {
            Some(read_u64_le(tail, 0) & last_mask)
        } else if trailing_padding != 0 {
            chunks.split_last().map(|(last, rest)| {
                chunks = rest;
                u64::from_le(*last) & last_mask
            })
        } else {
            None
        };

        Self {
            lead_padding,
            trailing_padding,
            prefix,
            chunks,
            suffix,
        }
    }

    /// The number of padding bits at the low end of [`Self::prefix`].
    #[inline]
    #[must_use]
    pub const fn lead_padding(&self) -> usize {
        self.lead_padding
    }

    /// The number of padding bits at the high end of [`Self::suffix`].
    #[inline]
    #[must_use]
    pub const fn trailing_padding(&self) -> usize {
        self.trailing_padding
    }

    /// The first word when it must be assembled or masked.
    #[inline]
    #[must_use]
    pub const fn prefix(&self) -> Option<u64> {
        self.prefix
    }

    /// Aligned full words in native byte order. Use [`Self::iter`] for
    /// words in logical LSB-first order on every platform.
    #[inline]
    #[must_use]
    pub const fn chunks(&self) -> &'a [u64] {
        self.chunks
    }

    /// A separate last word when it must be assembled or masked.
    #[inline]
    #[must_use]
    pub const fn suffix(&self) -> Option<u64> {
        self.suffix
    }

    /// Iterates over the prefix, the chunks, and the suffix, in order.
    #[inline]
    pub fn iter(&self) -> UnalignedBitChunkIterator<'a> {
        self.prefix
            .into_iter()
            .chain(self.chunks.iter().map(le_word as fn(&u64) -> u64))
            .chain(self.suffix)
    }

    /// The number of set bits.
    #[must_use]
    pub fn count_ones(&self) -> usize {
        self.prefix
            .into_iter()
            .chain(self.suffix)
            .map(|w| w.count_ones() as usize)
            .sum::<usize>()
            + self
                .chunks
                .iter()
                .map(|w| w.count_ones() as usize)
                .sum::<usize>()
    }
}

#[inline]
fn le_word(word: &u64) -> u64 {
    u64::from_le(*word)
}

/// Iterates over the words of an [`UnalignedBitChunk`]: its prefix, its
/// aligned chunks, and its suffix.
pub type UnalignedBitChunkIterator<'a> = std::iter::Chain<
    std::iter::Chain<
        std::option::IntoIter<u64>,
        std::iter::Map<std::slice::Iter<'a, u64>, fn(&u64) -> u64>,
    >,
    std::option::IntoIter<u64>,
>;

impl<'a> IntoIterator for &UnalignedBitChunk<'a> {
    type Item = u64;
    type IntoIter = UnalignedBitChunkIterator<'a>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

/// Iterates over the contiguous runs of set bits of a bitmap range.
///
/// Yields `(start, end)` pairs relative to the first bit of the range, with
/// `start` inclusive and `end` exclusive. Bits outside the range are zero, so
/// the last run never extends past its end.
#[derive(Debug, Clone)]
pub struct BitSliceIterator<'a> {
    words: BitChunkIterator<'a>,
    remainder: Option<u64>,
    len: usize,
    base: usize,
    word: u64,
}

impl<'a> BitSliceIterator<'a> {
    /// The runs of bits `offset..offset + len` of `buffer`.
    /// Panics if that range does not fit.
    pub fn new(buffer: &'a [u8], offset: usize, len: usize) -> Self {
        let chunks = BitChunks::new(buffer, offset, len);
        let mut words = chunks.iter();
        let mut remainder = (chunks.remainder_len() != 0).then(|| chunks.remainder_bits());
        let word = words.next().or_else(|| remainder.take()).unwrap_or(0);
        Self {
            words,
            remainder,
            len,
            base: 0,
            word,
        }
    }

    #[inline]
    fn advance(&mut self) -> bool {
        if let Some(word) = self.words.next().or_else(|| self.remainder.take()) {
            self.base += 64;
            self.word = word;
            true
        } else {
            self.word = 0;
            false
        }
    }
}

impl Iterator for BitSliceIterator<'_> {
    type Item = (usize, usize);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        while self.word == 0 {
            if !self.advance() {
                return None;
            }
        }
        let bit = self.word.trailing_zeros();
        let start = self.base + bit as usize;
        self.word |= low_bits(bit);
        while self.word == u64::MAX {
            if !self.advance() {
                return Some((start, self.len));
            }
        }
        let end = self.word.trailing_ones();
        self.word &= !low_bits(end);
        Some((start, self.base + end as usize))
    }
}

impl std::iter::FusedIterator for BitSliceIterator<'_> {}

/// Iterates over the positions of set bits, relative to a bitmap window.
#[derive(Debug, Clone)]
pub struct BitIndexIterator<'a> {
    runs: BitSliceIterator<'a>,
    current: std::ops::Range<usize>,
}

impl<'a> BitIndexIterator<'a> {
    /// Set-bit positions in `offset..offset + len`, relative to `offset`.
    pub fn new(buffer: &'a [u8], offset: usize, len: usize) -> Self {
        Self {
            runs: BitSliceIterator::new(buffer, offset, len),
            current: 0..0,
        }
    }
}

impl Iterator for BitIndexIterator<'_> {
    type Item = usize;

    fn next(&mut self) -> Option<usize> {
        if self.current.is_empty() {
            let (start, end) = self.runs.next()?;
            self.current = start..end;
        }
        self.current.next()
    }
}

/// The runs of valid rows of a bitmap, or the single run of an all-valid
/// range.
#[derive(Debug, Clone)]
pub enum Runs<'a> {
    /// All rows are valid: one `(0, len)` run when non-empty.
    All(Option<(usize, usize)>),
    /// Validity comes from a bitmap.
    Some(BitSliceIterator<'a>),
}

impl Iterator for Runs<'_> {
    type Item = (usize, usize);

    #[inline]
    fn next(&mut self) -> Option<(usize, usize)> {
        match self {
            Self::All(run) => run.take(),
            Self::Some(iter) => iter.next(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::prelude::*;

    /// The bits of `bytes[offset / 8..]` from `offset % 8` on, as booleans.
    fn reference_bits(bytes: &[u8], offset: usize, len: usize) -> Vec<bool> {
        (offset..offset + len)
            .map(|bit| get_bit(bytes, bit))
            .collect()
    }

    /// The runs of `true` in `bits`, as `(start, end)`.
    fn reference_runs(bits: &[bool]) -> Vec<(usize, usize)> {
        let mut runs = Vec::new();
        let mut start = None;
        for (i, &bit) in bits.iter().enumerate() {
            match (bit, start) {
                (true, None) => start = Some(i),
                (false, Some(s)) => {
                    runs.push((s, i));
                    start = None;
                }
                _ => {}
            }
        }
        if let Some(s) = start {
            runs.push((s, bits.len()));
        }
        runs
    }

    /// A bitmap of `bytes` bytes with a mix of dense and sparse runs.
    fn random_bitmap(rng: &mut StdRng, bytes: usize) -> Vec<u8> {
        let mut map = vec![0u8; bytes];
        for (i, byte) in map.iter_mut().enumerate() {
            *byte = match (i + rng.random_range(0..4)) % 4 {
                0 => rng.random(),
                1 => 0xFF,
                2 => 0x00,
                _ => 0xAA,
            };
        }
        map
    }

    /// Every bit offset in `0..=130` and every length in `0..=300`.
    fn sweep_cases() -> impl Iterator<Item = (usize, usize)> {
        (0..=130).flat_map(|offset| (0..=300).map(move |len| (offset, len)))
    }

    #[test]
    fn chunks_match_the_reference() {
        let mut rng = StdRng::seed_from_u64(11);
        let bytes = random_bitmap(&mut rng, 64);
        for (offset, len) in sweep_cases() {
            if offset + len > bytes.len() * 8 {
                continue;
            }
            let expected = reference_bits(&bytes, offset, len);
            let chunks = BitChunks::new(&bytes, offset, len);
            let mut got: Vec<bool> = Vec::with_capacity(len);
            for word in &chunks {
                for bit in 0..64 {
                    got.push(word & (1u64 << bit) != 0);
                }
            }
            for bit in 0..chunks.remainder_len() {
                got.push(chunks.remainder_bits() & (1u64 << bit) != 0);
            }
            got.truncate(len);
            assert_eq!(got, expected, "offset {offset} len {len}");
            assert_eq!(chunks.chunk_len(), len / 64, "offset {offset} len {len}");
            assert_eq!(
                chunks.remainder_len(),
                len % 64,
                "offset {offset} len {len}"
            );
        }
    }

    #[test]
    fn unaligned_chunks_match_the_reference() {
        let mut rng = StdRng::seed_from_u64(12);
        let bytes = random_bitmap(&mut rng, 64);
        for (offset, len) in sweep_cases() {
            if offset + len > bytes.len() * 8 {
                continue;
            }
            let expected = reference_bits(&bytes, offset, len);
            let chunk = UnalignedBitChunk::new(&bytes, offset, len);

            // The words carry the padding, then the logical bits, then the
            // trailing padding, all LSB-first.
            let mut got = Vec::with_capacity(chunk.iter().count() * 64);
            for word in &chunk {
                for bit in 0..64 {
                    got.push(word & (1u64 << bit) != 0);
                }
            }
            let lead = chunk.lead_padding();
            let trailing = chunk.trailing_padding();
            let end = got.len() - trailing;
            assert_eq!(lead + expected.len() + trailing, got.len());
            assert_eq!(&got[lead..end], &expected[..], "offset {offset} len {len}");
            assert!(got[..lead].iter().all(|&b| !b), "offset {offset} len {len}");
            assert!(got[end..].iter().all(|&b| !b), "offset {offset} len {len}");
            assert_eq!(
                chunk.count_ones(),
                expected.iter().filter(|&&b| b).count(),
                "offset {offset} len {len}"
            );
        }
    }

    #[test]
    fn runs_match_the_reference() {
        let mut rng = StdRng::seed_from_u64(13);
        let bytes = random_bitmap(&mut rng, 64);
        for (offset, len) in sweep_cases() {
            if offset + len > bytes.len() * 8 {
                continue;
            }
            let expected = reference_runs(&reference_bits(&bytes, offset, len));
            let got: Vec<_> = BitSliceIterator::new(&bytes, offset, len).collect();
            assert_eq!(got, expected, "offset {offset} len {len}");
            assert_eq!(
                count_set_bits(&bytes, offset, len),
                expected.iter().map(|(s, e)| e - s).sum::<usize>(),
                "offset {offset} len {len}"
            );
        }
    }

    #[test]
    fn all_byte_offsets_and_distinct_bit_windows() {
        let bytes = random_bitmap(&mut StdRng::seed_from_u64(14), 185);
        for byte_offset in 0..=130 {
            for (offset, len) in sweep_cases() {
                let end = (offset + len).div_ceil(8);
                let src = &bytes[byte_offset..byte_offset + end];
                let chunks = BitChunks::new(src, offset, len);
                // Reference one bit at a time, reused across the chunk APIs.
                let mut expected = [0u64; 5];
                for k in 0..len {
                    let bit = offset + k;
                    expected[k / 64] |= u64::from((src[bit / 8] >> (bit % 8)) & 1) << (k % 64);
                }
                assert!(chunks.iter().eq(expected[..len / 64].iter().copied()));
                assert_eq!(chunks.remainder_bits(), expected[len / 64]);
                let valid: usize = expected.iter().map(|w| w.count_ones() as usize).sum();
                assert_eq!(count_set_bits(src, offset, len), valid);
            }
        }
    }

    #[test]
    fn runs_of_single_words_and_boundaries() {
        let bytes = [0b1000_0001u8, 0xFF, 0x00, 0b1111_0000];
        // Bits 0 and 7 of the first byte, then 15 bits of ones
        let runs: Vec<_> = BitSliceIterator::new(&bytes, 0, 32).collect();
        assert_eq!(runs, [(0, 1), (7, 16), (28, 32)]);
        let runs: Vec<_> = BitSliceIterator::new(&bytes, 8, 8).collect();
        assert_eq!(runs, [(0, 8)]);
        let runs: Vec<_> = BitSliceIterator::new(&bytes, 24, 8).collect();
        assert_eq!(runs, [(4, 8)]);
        assert!(BitSliceIterator::new(&bytes, 0, 0).next().is_none());
        assert!(BitSliceIterator::new(&bytes, 16, 8).next().is_none());
    }

    #[test]
    fn all_and_empty_runs() {
        let bytes = [0xFF; 4];
        let mut runs = Runs::All(Some((0, 4)));
        assert_eq!(runs.next(), Some((0, 4)));
        assert_eq!(runs.next(), None);
        let mut runs = Runs::All(None);
        assert_eq!(runs.next(), None);
        let mut runs = Runs::Some(BitSliceIterator::new(&bytes, 0, 4));
        assert_eq!(runs.next(), Some((0, 4)));
        assert_eq!(runs.next(), None);
    }

    #[test]
    fn bits_that_are_past_the_end_read_as_zero() {
        assert!(!get_bit(&[0xFF], 8));
        assert!(!get_bit(&[], 0));
        let mut bytes = [0xFF; 2];
        set_bit(&mut bytes, 8, false);
        set_bit(&mut bytes, 100, true);
        assert_eq!(bytes, [0xFF, 0xFE]);
    }

    #[test]
    fn padded_iteration_matches_the_remainder() {
        let bytes = [0xAA; 10];
        let chunks = BitChunks::new(&bytes, 3, 70);
        let padded: Vec<_> = chunks.iter_padded().collect();
        assert_eq!(padded.len(), 2);
        assert_eq!(padded[0], chunks.chunk(0));
        assert_eq!(padded[1], chunks.remainder_bits());
        assert_eq!(chunks.num_u64s(), 2);
        assert_eq!(chunks.num_bytes(), 9);
    }
}
