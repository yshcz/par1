//! Read LSB-first packed bitmaps and iterate their word-sized windows.
//!
//! Arrow and Parquet store bits LSB-first: bit `i` of a bitmap is bit
//! `i % 8` of byte `i / 8`, counted from the least significant bit. The types
//! here read such bitmaps without requiring aligned input or allocating.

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
