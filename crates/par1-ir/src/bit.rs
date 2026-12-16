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
//! [`try_count_set_bits`] or build the range from a [`crate::mask::BitSlice`],
//! which validates it.

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum BitCountRepr {
    #[default]
    Unknown,
    Verified(usize),
}

/// Cached count of set (`1`) bits for a bitmap window.
///
/// Safe construction of a verified count is restricted to `par1-ir` (via
/// popcounting or word-counting builders such as [`crate::BitBuilder`]).
/// External bulk writers that establish an exact count independently must
/// assert the invariant through [`Self::assume_verified`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BitCount(BitCountRepr);

impl BitCount {
    /// No cached set-bit count.
    #[inline]
    #[must_use]
    pub const fn unknown() -> Self {
        Self(BitCountRepr::Unknown)
    }

    /// Returns the verified set-bit count, or `None` when unknown.
    #[inline]
    #[must_use]
    pub const fn verified(self) -> Option<usize> {
        match self.0 {
            BitCountRepr::Unknown => None,
            BitCountRepr::Verified(n) => Some(n),
        }
    }

    /// Whether this count holds a verified value.
    #[inline]
    #[must_use]
    pub const fn is_verified(self) -> bool {
        matches!(self.0, BitCountRepr::Verified(_))
    }

    #[inline]
    #[must_use]
    pub(crate) const fn new_verified(count: usize) -> Self {
        Self(BitCountRepr::Verified(count))
    }

    /// Wraps a set-bit count established outside `par1-ir` (for example by a
    /// bulk vectorized bitmap writer) as verified.
    ///
    /// # Safety
    ///
    /// `count` must equal the exact number of set (`1`) bits in the specific
    /// bitmap window to which this `BitCount` is attached. Downstream kernels
    /// rely on a verified count to authorize unchecked dense reads without
    /// rescanning the bitmap.
    #[inline]
    #[must_use]
    pub const unsafe fn assume_verified(count: usize) -> Self {
        Self(BitCountRepr::Verified(count))
    }
}

/// The low `n` bits of a 64-bit word, or `u64::MAX` when `n >= 64`.
#[inline(always)]
#[must_use]
pub const fn low_bits(n: u32) -> u64 {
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

/// Reads up to eight bytes starting at byte offset `at` as a little-endian
/// `u64`, zero-padding any bytes past the end of `bytes`.
#[inline(always)]
#[must_use]
pub fn read_u64_le(bytes: &[u8], at: usize) -> u64 {
    match bytes.get(at..).and_then(<[u8]>::first_chunk::<8>) {
        Some(chunk) => u64::from_le_bytes(*chunk),
        None => {
            let mut buf = [0u8; 8];
            if let Some(tail) = bytes.get(at..) {
                buf[..tail.len()].copy_from_slice(tail);
            }
            u64::from_le_bytes(buf)
        }
    }
}

/// Reads `count` LSB-first bits from `data` starting at bit `bit_offset`,
/// clearing bits at positions `>= count` and zero-padding past the end of
/// `data`.
///
/// Returns `0` when `count == 0`.
///
/// # Panics
///
/// Panics if `count > 64`.
#[inline(always)]
#[must_use]
pub fn read_bits64_at(data: &[u8], bit_offset: usize, count: usize) -> u64 {
    assert!(count <= 64, "bit count {count} exceeds 64");
    if count == 0 {
        return 0;
    }
    let byte = bit_offset >> 3;
    let shift = (bit_offset & 7) as u32;
    let mut raw = read_u64_le(data, byte) >> shift;
    if shift as usize + count > 64 {
        raw |= read_u64_le(data, byte + 8) << (64 - shift);
    }
    raw & low_bits(count as u32)
}

/// Returns the zero-based LSB-first index (`0..64`) of the `n`th set bit in
/// `word`, or `64` if `word` contains at most `n` set bits.
#[inline]
#[must_use]
pub const fn select_nth_set(word: u64, n: u32) -> u32 {
    if n >= word.count_ones() {
        return 64;
    }
    let mut w = word;
    let mut rem = n;
    let mut pos = 0u32;

    let lo32 = (w as u32).count_ones();
    if rem >= lo32 {
        rem -= lo32;
        pos += 32;
        w >>= 32;
    }
    let lo16 = (w as u16).count_ones();
    if rem >= lo16 {
        rem -= lo16;
        pos += 16;
        w >>= 16;
    }
    let lo8 = (w as u8).count_ones();
    if rem >= lo8 {
        rem -= lo8;
        pos += 8;
        w >>= 8;
    }
    let lo4 = (w & 0x0F).count_ones();
    if rem >= lo4 {
        rem -= lo4;
        pos += 4;
        w >>= 4;
    }
    let lo2 = (w & 0x03).count_ones();
    if rem >= lo2 {
        rem -= lo2;
        pos += 2;
        w >>= 2;
    }
    if rem >= (w & 1) as u32 {
        pos += 1;
    }
    pos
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

    /// Iterates over `(word, width)` pairs for each whole 64-bit chunk followed
    /// by the trailing partial chunk when [`Self::remainder_len`] is non-zero.
    ///
    /// Every yielded `width` lies in `1..=64`, and bits of `word` at positions
    /// `>= width` are zero.
    #[inline]
    #[must_use]
    pub fn iter_sized(&self) -> BitSizedChunkIterator<'a> {
        BitSizedChunkIterator {
            chunks: *self,
            index: 0,
        }
    }

    /// The number of set bits in this chunk window.
    #[inline]
    #[must_use]
    pub fn count_ones(&self) -> usize {
        count_set_bits(
            self.buffer,
            self.bit_offset,
            self.chunk_len * 64 + self.remainder_len,
        )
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

/// Iterates over `(word, width)` pairs of a [`BitChunks`], omitting an empty
/// trailing remainder.
#[derive(Debug, Clone)]
pub struct BitSizedChunkIterator<'a> {
    chunks: BitChunks<'a>,
    index: usize,
}

impl Iterator for BitSizedChunkIterator<'_> {
    type Item = (u64, usize);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.index < self.chunks.chunk_len {
            let word = read_chunk(self.chunks.buffer, self.chunks.bit_offset, self.index);
            self.index += 1;
            Some((word, 64))
        } else if self.index == self.chunks.chunk_len && self.chunks.remainder_len > 0 {
            self.index += 1;
            Some((self.chunks.remainder_bits(), self.chunks.remainder_len))
        } else {
            None
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let left = self.chunks.num_u64s() - self.index;
        (left, Some(left))
    }
}

impl ExactSizeIterator for BitSizedChunkIterator<'_> {}

impl std::iter::FusedIterator for BitSizedChunkIterator<'_> {}

/// Receiver for LSB-first 64-bit bitmap words flushed by [`BitWordWriter`].
pub trait BitWordSink {
    /// Writes a completed 64-bit word.
    fn write_word(&mut self, word: u64);

    /// Writes the trailing partial word containing `bits` (`1..64`) low bits,
    /// with bits at positions `>= bits` cleared to zero.
    ///
    /// The default implementation forwards the zero-padded word to
    /// [`Self::write_word`].
    #[inline(always)]
    fn write_tail(&mut self, word: u64, _bits: u32) {
        self.write_word(word);
    }
}

impl BitWordSink for &mut [u64] {
    #[inline(always)]
    fn write_word(&mut self, word: u64) {
        let slot = self
            .split_off_first_mut()
            .expect("bit word sink capacity exceeded");
        *slot = word;
    }
}

impl BitWordSink for Vec<u64> {
    #[inline(always)]
    fn write_word(&mut self, word: u64) {
        self.push(word);
    }
}

impl BitWordSink for Vec<u8> {
    #[inline(always)]
    fn write_word(&mut self, word: u64) {
        self.extend_from_slice(&word.to_le_bytes());
    }

    #[inline(always)]
    fn write_tail(&mut self, word: u64, bits: u32) {
        debug_assert!((1..64).contains(&bits));
        self.extend_from_slice(&word.to_le_bytes()[..bytes_for_bits(bits as usize)]);
    }
}

impl<S: BitWordSink> BitWordSink for &mut S {
    #[inline(always)]
    fn write_word(&mut self, word: u64) {
        (**self).write_word(word);
    }

    #[inline(always)]
    fn write_tail(&mut self, word: u64, bits: u32) {
        (**self).write_tail(word, bits);
    }
}

/// Buffers `0..=64`-bit LSB-first fragments and flushes full 64-bit words to a
/// [`BitWordSink`].
#[derive(Debug, Clone)]
pub struct BitWordWriter<S> {
    sink: S,
    acc: u64,
    pending: u32,
    ones: usize,
}

impl<S: BitWordSink> BitWordWriter<S> {
    /// Creates an empty writer targeting `sink`.
    #[inline(always)]
    #[must_use]
    pub const fn new(sink: S) -> Self {
        Self {
            sink,
            acc: 0,
            pending: 0,
            ones: 0,
        }
    }

    /// Number of buffered bits awaiting a full word or [`Self::finish`]
    /// (`0..64`).
    #[inline(always)]
    #[must_use]
    pub const fn pending_bits(&self) -> u32 {
        self.pending
    }

    /// Total number of set (`1`) bits pushed through this writer so far.
    #[inline(always)]
    #[must_use]
    pub const fn count_ones(&self) -> usize {
        self.ones + (self.acc & low_bits(self.pending)).count_ones() as usize
    }

    /// Borrows the underlying sink.
    #[inline(always)]
    #[must_use]
    pub const fn sink(&self) -> &S {
        &self.sink
    }

    /// Mutably borrows the underlying sink.
    #[inline(always)]
    pub fn sink_mut(&mut self) -> &mut S {
        &mut self.sink
    }

    /// Appends the low `count` (`0..=64`) bits of `bits`.
    ///
    /// Bits at positions `>= count` must be zero (checked with `debug_assert!`).
    #[inline(always)]
    pub fn push_bits(&mut self, bits: u64, count: u32) {
        debug_assert!(count <= 64);
        debug_assert!(count == 64 || (bits >> count) == 0);
        if count == 0 {
            return;
        }
        let have = self.pending;
        if have == 0 {
            if count == 64 {
                self.ones += bits.count_ones() as usize;
                self.sink.write_word(bits);
            } else {
                self.acc = bits;
                self.pending = count;
            }
            return;
        }
        self.acc |= bits << have;
        let total = have + count;
        if total >= 64 {
            self.ones += self.acc.count_ones() as usize;
            self.sink.write_word(self.acc);
            let rem = total - 64;
            self.acc = if rem == 0 { 0 } else { bits >> (64 - have) };
            self.pending = rem;
        } else {
            self.pending = total;
        }
    }

    /// Flushes any trailing partial word (`1..64` bits) via
    /// [`BitWordSink::write_tail`] and returns the underlying sink.
    #[inline(always)]
    pub fn finish(self) -> S {
        self.finish_with_count().0
    }

    /// Flushes any trailing partial word (`1..64` bits) via
    /// [`BitWordSink::write_tail`] and returns the underlying sink together
    /// with the number of set bits pushed through this writer.
    #[inline(always)]
    pub fn finish_with_count(mut self) -> (S, usize) {
        if self.pending > 0 {
            let tail = self.acc & low_bits(self.pending);
            self.ones += tail.count_ones() as usize;
            self.sink.write_tail(tail, self.pending);
            self.acc = 0;
            self.pending = 0;
        }
        (self.sink, self.ones)
    }
}

/// Borrowed LSB-first bit window backed by packed `u64` words with a sound
/// optional cached set-bit count.
#[derive(Debug, Clone, Copy)]
pub struct WordMask<'a> {
    words: &'a [u64],
    bit_offset: usize,
    len: usize,
    count: BitCount,
}

impl<'a> WordMask<'a> {
    /// Creates a bounds-checked bit window covering `len` bits of `words`
    /// starting at `bit_offset`.
    ///
    /// # Errors
    ///
    /// Returns an error if `bit_offset + len` overflows or exceeds
    /// `words.len() * 64`.
    #[inline]
    pub fn try_new(words: &'a [u64], bit_offset: usize, len: usize) -> crate::error::Result<Self> {
        let total_bits = words.len().saturating_mul(64);
        match bit_offset.checked_add(len) {
            Some(end) if end <= total_bits => Ok(Self {
                words,
                bit_offset,
                len,
                count: if len == 0 {
                    BitCount::new_verified(0)
                } else {
                    BitCount::unknown()
                },
            }),
            _ => Err(crate::error::IrError::bit_range(
                "word_mask",
                bit_offset,
                len,
                total_bits,
            )),
        }
    }

    /// Attaches a caller-verified count of set (`1`) bits for this window
    /// without recounting in release builds.
    ///
    /// # Safety
    ///
    /// `valid` must equal the exact number of set (`1`) bits in this window
    /// (`self.count_range(0, self.len())`).
    #[inline]
    #[must_use]
    pub unsafe fn with_valid_unchecked(self, valid: usize) -> Self {
        debug_assert_eq!(valid, self.count_range(0, self.len));
        Self {
            count: BitCount::new_verified(valid),
            ..self
        }
    }

    /// Returns the verified set-bit count if already cached.
    #[inline(always)]
    #[must_use]
    pub const fn known_valid_count(&self) -> Option<usize> {
        self.count.verified()
    }

    /// Returns the exact number of set (`1`) bits in this window, reading the
    /// cached count when verified or scanning the window otherwise.
    #[inline(always)]
    #[must_use]
    pub fn valid_count(&self) -> usize {
        self.count
            .verified()
            .unwrap_or_else(|| self.count_range(0, self.len))
    }

    /// Backing `u64` word slice.
    #[inline(always)]
    #[must_use]
    pub const fn words(&self) -> &'a [u64] {
        self.words
    }

    /// Starting bit index within [`Self::words`].
    #[inline(always)]
    #[must_use]
    pub const fn bit_offset(&self) -> usize {
        self.bit_offset
    }

    /// Logical length of the mask in bits.
    #[inline(always)]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether this mask has zero bits.
    #[inline(always)]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the sub-window covering `start..start + len`.
    ///
    /// # Errors
    ///
    /// Returns an error if `start + len` overflows or exceeds [`Self::len`].
    #[inline]
    pub fn slice(&self, start: usize, len: usize) -> crate::error::Result<Self> {
        match start.checked_add(len) {
            Some(end) if end <= self.len => Ok(Self {
                words: self.words,
                bit_offset: self.bit_offset + start,
                len,
                count: if len == 0 {
                    BitCount::new_verified(0)
                } else if start == 0 && len == self.len {
                    self.count
                } else {
                    BitCount::unknown()
                },
            }),
            _ => Err(crate::error::IrError::window(start, len, self.len)),
        }
    }

    /// Returns up to 64 LSB-first bits starting at `pos` as `(word, width)`,
    /// with bits at positions `>= width` cleared to zero. Returns `(0, 0)`
    /// when `pos >= self.len()`.
    #[inline(always)]
    #[must_use]
    pub fn word_at(&self, pos: usize) -> (u64, usize) {
        self.word_at_bounded(pos, 64)
    }

    /// Returns up to `max_bits.min(64)` LSB-first bits starting at `pos` as
    /// `(word, width)`, with bits at positions `>= width` cleared to zero.
    /// Returns `(0, 0)` when `pos >= self.len()` or `max_bits == 0`.
    #[inline(always)]
    #[must_use]
    pub fn word_at_bounded(&self, pos: usize, max_bits: usize) -> (u64, usize) {
        let width = self.len.saturating_sub(pos).min(max_bits).min(64);
        if width == 0 {
            return (0, 0);
        }
        let bit = self.bit_offset + pos;
        let wi = bit / 64;
        let bi = bit % 64;
        let raw = if bi == 0 {
            self.words[wi]
        } else {
            let lo = self.words[wi] >> bi;
            if bi + width <= 64 {
                lo
            } else {
                lo | (self.words[wi + 1] << (64 - bi))
            }
        };
        (raw & low_bits(width as u32), width)
    }

    /// Counts set bits in `start..start + count`.
    ///
    /// # Panics
    ///
    /// Panics if `start + count` overflows or exceeds [`Self::len`].
    #[inline(always)]
    #[must_use]
    pub fn count_range(&self, start: usize, count: usize) -> usize {
        assert!(
            start.checked_add(count).is_some_and(|end| end <= self.len),
            "word mask range {start}..+{count} exceeds length {}",
            self.len
        );
        if count == 0 {
            return 0;
        }
        let mut pos = start;
        let end = start + count;
        let mut total = 0usize;
        let first_bit = self.bit_offset + pos;
        let rem_in_word = 64 - (first_bit % 64);
        if !first_bit.is_multiple_of(64) || count < 64 {
            let take = rem_in_word.min(count);
            let w = (self.words[first_bit / 64] >> (first_bit % 64)) & low_bits(take as u32);
            total += w.count_ones() as usize;
            pos += take;
        }
        let mut wi = (self.bit_offset + pos) / 64;
        while end - pos >= 64 {
            total += self.words[wi].count_ones() as usize;
            wi += 1;
            pos += 64;
        }
        let tail = end - pos;
        if tail > 0 {
            total += (self.words[wi] & low_bits(tail as u32)).count_ones() as usize;
        }
        total
    }

    /// Counts all set bits in this window.
    #[inline]
    #[must_use]
    pub fn count_ones(&self) -> usize {
        self.count_range(0, self.len)
    }

    /// Returns whether any bit in `start..start + count` is set.
    ///
    /// # Panics
    ///
    /// Panics if `start + count` overflows or exceeds [`Self::len`].
    #[inline]
    #[must_use]
    pub fn any_in(&self, start: usize, count: usize) -> bool {
        assert!(
            start.checked_add(count).is_some_and(|end| end <= self.len),
            "word mask range {start}..+{count} exceeds length {}",
            self.len
        );
        let mut pos = start;
        let end = start + count;
        while pos < end {
            let (word, width) = self.word_at_bounded(pos, end - pos);
            if word != 0 {
                return true;
            }
            pos += width;
        }
        false
    }
}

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

    #[test]
    fn read_bits64_at_and_iter_sized_cover_boundaries() {
        let bytes = random_bitmap(&mut StdRng::seed_from_u64(15), 25);
        for offset in [0usize, 1, 7, 8, 13, 63, 64, 65] {
            for len in [0usize, 1, 63, 64, 65, 128] {
                let expected = reference_bits(&bytes, offset, len);
                let chunks = BitChunks::new(&bytes, offset, len);
                let sized: Vec<_> = chunks.iter_sized().collect();
                assert_eq!(sized.len(), chunks.num_u64s());
                let mut got = Vec::new();
                for (word, width) in sized {
                    assert!((1..=64).contains(&width));
                    if width < 64 {
                        assert_eq!(word >> width, 0);
                    }
                    for bit in 0..width {
                        got.push((word >> bit) & 1 != 0);
                    }
                }
                assert_eq!(got, expected, "offset={offset} len={len}");
                assert_eq!(
                    chunks.count_ones(),
                    expected.iter().filter(|&&b| b).count(),
                    "offset={offset} len={len}"
                );
                if len <= 64 {
                    let word = read_bits64_at(&bytes, offset, len);
                    if len < 64 {
                        assert_eq!(word >> len, 0);
                    }
                    for (bit, &want) in expected.iter().enumerate() {
                        assert_eq!((word >> bit) & 1 != 0, want, "offset={offset} len={len}");
                    }
                }
            }
        }
        // Reading past the slice tail zero-pads cleanly.
        assert_eq!(read_bits64_at(&[0xFF], 4, 16), 0x0F);
        assert_eq!(read_bits64_at(&[], 0, 0), 0);
        assert_eq!(read_bits64_at(&[], 8, 64), 0);
    }

    #[test]
    fn select_nth_set_matches_linear_scan() {
        let mut rng = StdRng::seed_from_u64(16);
        let samples = [
            0u64,
            1,
            1u64 << 63,
            0x5555_5555_5555_5555,
            0xAAAA_AAAA_AAAA_AAAA,
            u64::MAX,
        ];
        for word in samples.into_iter().chain((0..500).map(|_| rng.random())) {
            let set: Vec<u32> = (0..64).filter(|&i| (word >> i) & 1 != 0).collect();
            for (rank, &bit) in set.iter().enumerate() {
                assert_eq!(select_nth_set(word, rank as u32), bit, "word={word:#x}");
            }
            assert_eq!(select_nth_set(word, set.len() as u32), 64);
            assert_eq!(select_nth_set(word, 64), 64);
        }
    }

    #[test]
    fn bit_word_writer_flushes_words_and_tails() {
        let mut rng = StdRng::seed_from_u64(17);
        for total_len in [0usize, 1, 63, 64, 65, 128] {
            let bits: Vec<bool> = (0..total_len).map(|_| rng.random()).collect();
            let mut slice_out = vec![0u64; total_len.div_ceil(64)];
            let mut slice_writer = BitWordWriter::new(slice_out.as_mut_slice());
            let mut byte_out = Vec::new();
            let mut byte_writer = BitWordWriter::new(&mut byte_out);
            let mut pos = 0;
            while pos < total_len {
                let take = rng.random_range(0..=64).min(total_len - pos);
                let mut word = 0u64;
                for i in 0..take {
                    word |= u64::from(bits[pos + i]) << i;
                }
                slice_writer.push_bits(word, take as u32);
                byte_writer.push_bits(word, take as u32);
                pos += take;
            }
            let (_, slice_ones) = slice_writer.finish_with_count();
            let (_, byte_ones) = byte_writer.finish_with_count();
            let expected_ones = bits.iter().filter(|&&b| b).count();
            assert_eq!(slice_ones, expected_ones);
            assert_eq!(byte_ones, expected_ones);
            assert_eq!(byte_out.len(), total_len.div_ceil(8));
            for (i, &want) in bits.iter().enumerate() {
                assert_eq!((slice_out[i / 64] >> (i % 64)) & 1 != 0, want);
                assert_eq!(get_bit(&byte_out, i), want);
            }
        }
    }

    #[test]
    fn word_mask_matches_reference_at_boundaries() {
        let words = [
            0x0123_4567_89AB_CDEFu64,
            0xFEDC_BA98_7654_3210,
            0xA5A5_5A5A_00FF_FF00,
            0x8000_0000_0000_0001,
        ];
        assert!(WordMask::try_new(&words, 256, 0).is_ok());
        assert!(WordMask::try_new(&words, 256, 1).is_err());
        assert!(WordMask::try_new(&words, usize::MAX, 1).is_err());
        let bit_of = |i: usize| (words[i / 64] >> (i % 64)) & 1 != 0;
        for offset in [0usize, 1, 7, 63, 64, 65] {
            for len in [0usize, 1, 63, 64, 65, 128] {
                let mask = WordMask::try_new(&words, offset, len).unwrap();
                let mut pos = 0;
                let mut got = Vec::new();
                while pos < len {
                    let (w, width) = mask.word_at(pos);
                    assert!((1..=64).contains(&width));
                    for b in 0..width {
                        got.push((w >> b) & 1 != 0);
                    }
                    pos += width;
                }
                let want: Vec<bool> = (offset..offset + len).map(bit_of).collect();
                assert_eq!(got, want, "offset={offset} len={len}");
                let ones = want.iter().filter(|&&b| b).count();
                assert_eq!(mask.count_ones(), ones);
                assert_eq!(mask.known_valid_count(), (len == 0).then_some(0));
                assert_eq!(mask.valid_count(), ones);
                // SAFETY: `ones` equals the exact set-bit count for `offset..offset + len`.
                let counted = unsafe { mask.with_valid_unchecked(ones) };
                assert_eq!(counted.known_valid_count(), Some(ones));
                assert_eq!(counted.valid_count(), ones);
                assert_eq!(
                    counted.slice(0, len).unwrap().known_valid_count(),
                    Some(ones)
                );
                assert_eq!(counted.slice(len, 0).unwrap().known_valid_count(), Some(0));
                assert_eq!(mask.any_in(0, len), ones > 0);
                if len >= 2 {
                    let sub = counted.slice(1, len - 2).unwrap();
                    assert_eq!(sub.known_valid_count(), (len == 2).then_some(0));
                    let sub_ones = want[1..len - 1].iter().filter(|&&b| b).count();
                    assert_eq!(sub.count_ones(), sub_ones);
                    assert_eq!(sub.valid_count(), sub_ones);
                    assert_eq!(mask.any_in(1, len - 2), sub_ones > 0);
                }
            }
        }
    }
}
