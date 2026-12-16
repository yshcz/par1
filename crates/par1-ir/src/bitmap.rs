//! Packed bitmaps and their fallible builder.
//!
//! [`BitBufferBuilder`] keeps eight initialized scratch bytes beyond the
//! logical bitmap so kernels can store an unaligned `u64` at its end.
//! [`BitBufferBuilder::finish_bitmap`] takes over the allocation without
//! copying and discards the scratch bytes from the logical view.

use crate::bit::{bytes_for_bits, low_bits};
use crate::column::IrBuf;
use crate::error::{IrError, Result};
use crate::mask::Mask;

/// An owned window of packed bits, numbered least significant bit first in
/// each byte. A set bit has no inherent meaning: a caller may use it to
/// indicate a passing row, independently of that row's validity.
#[derive(Debug, Clone)]
pub struct Bitmap {
    bits: IrBuf<u8>,
    offset: usize,
    len: usize,
    set_count: Option<usize>,
}

impl Bitmap {
    /// Creates a bitmap over `len` bits starting at bit `offset`.
    ///
    /// # Errors
    ///
    /// Returns an error if the window exceeds the backing buffer.
    pub fn try_new(bits: IrBuf<u8>, offset: usize, len: usize) -> Result<Self> {
        Mask::try_new(bits.bytes(), offset, len)?;
        Ok(Self {
            bits,
            offset,
            len,
            set_count: None,
        })
    }

    /// As [`Self::try_new`], with a known valid (set) bit count. The bits are
    /// not recounted; passing a count that disagrees with the bitmap cannot
    /// cause UB, but may produce wrong counts or a panic in downstream kernels.
    ///
    /// # Errors
    ///
    /// Returns an error if the window exceeds the backing buffer or `valid`
    /// exceeds `len`.
    pub fn with_valid(bits: IrBuf<u8>, offset: usize, len: usize, valid: usize) -> Result<Self> {
        Mask::with_valid(bits.bytes(), offset, len, valid)?;
        Ok(Self {
            bits,
            offset,
            len,
            set_count: Some(valid),
        })
    }

    /// Borrows this bitmap with its known set count, if supplied.
    #[must_use]
    pub fn mask(&self) -> Mask<'_> {
        let bits = self.bits.bytes();
        match self.set_count {
            Some(count) => Mask::with_valid(bits, self.offset, self.len, count),
            None => Mask::try_new(bits, self.offset, self.len),
        }
        .expect("bitmap window was checked")
    }

    /// The number of bits in this window, set or unset.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether this window has zero bits.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The number of set bits in this window, counted if not already known.
    #[must_use]
    pub fn count_set(&self) -> usize {
        self.mask().valid_count()
    }

    /// Moves out the backing buffer, bit offset, and bit length.
    #[must_use]
    pub fn into_parts(self) -> (IrBuf<u8>, usize, usize) {
        (self.bits, self.offset, self.len)
    }

    /// Narrows this bitmap to a window relative to its start, without copying.
    ///
    /// # Errors
    ///
    /// Returns an error if the window exceeds this bitmap's logical length.
    pub fn slice(mut self, offset: usize, len: usize) -> Result<Self> {
        let window = self.mask().window(offset, len)?;
        let (offset, set_count) = (window.offset(), window.known_valid_count());
        self.offset = offset;
        self.set_count = set_count;
        self.len = len;
        Ok(self)
    }
}

/// Initialized scratch bytes past the last logical byte.
pub const HEADROOM: usize = 8;

/// A bitmap under construction.
///
/// [`Self::as_slice_mut`] exposes the logical bytes plus [`HEADROOM`] bytes
/// of initialized scratch space. Bits past [`Self::len`] are unspecified
/// after a raw store. Appending sets each newly logical bit to the requested
/// value. Truncating to or below the current length clears the retained
/// scratch and the unused bits in the last logical byte.
#[derive(Clone, Default)]
pub struct BitBufferBuilder {
    data: Vec<u8>,
    len: usize,
}

impl std::fmt::Debug for BitBufferBuilder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BitBufferBuilder")
            .field("len", &self.len)
            .field("bytes", &bytes_for_bits(self.len))
            .field("capacity", &self.capacity())
            .finish()
    }
}

/// Restores the partial prefix and clears the tail on success, error, or
/// unwind. The closure never sees bytes before the partial prefix.
struct Append<'a> {
    builder: &'a mut BitBufferBuilder,
    start: usize,
    prefix: u8,
}

impl Drop for Append<'_> {
    #[inline]
    fn drop(&mut self) {
        let prefix_mask = low_bits((self.start % 8) as u32) as u8;
        let first = &mut self.builder.data[self.start / 8];
        *first = (*first & !prefix_mask) | self.prefix;
        self.builder.truncate(self.builder.len);
    }
}

impl BitBufferBuilder {
    /// An empty builder with room for `capacity_bits` bits.
    #[inline]
    pub fn new(capacity_bits: usize) -> Self {
        Self::try_with_capacity(capacity_bits).expect("cannot allocate bitmap")
    }

    /// [`Self::new`] that reports a failed allocation instead of panicking.
    pub fn try_with_capacity(capacity_bits: usize) -> Result<Self> {
        let mut builder = Self::default();
        if capacity_bits != 0 {
            builder.try_reserve(capacity_bits)?;
        }
        Ok(builder)
    }

    /// An empty builder reusing the cleared heap allocation of `buf`.
    #[inline]
    #[must_use]
    pub fn from_vec(mut buf: Vec<u8>) -> Self {
        buf.clear();
        Self { data: buf, len: 0 }
    }

    /// The number of written bits.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether no bits are written.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The room in bits, excluding headroom.
    #[inline]
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.data
            .capacity()
            .saturating_sub(HEADROOM)
            .saturating_mul(8)
    }

    /// The written bytes, rounded up to whole bytes, without headroom.
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        &self.data[..bytes_for_bits(self.len)]
    }

    /// The logical bytes and the initialized, writable scratch space.
    /// A raw store must preserve any logical bits it does not intend to change.
    #[inline]
    pub fn as_slice_mut(&mut self) -> &mut [u8] {
        if self.data.is_empty() {
            self.data.resize(HEADROOM, 0);
        }
        &mut self.data
    }

    /// Bit `index`, or `false` past the written bits.
    #[inline]
    #[must_use]
    pub fn get_bit(&self, index: usize) -> bool {
        index < self.len && crate::bit::get_bit(&self.data, index)
    }

    /// Iterates over the written bits, excluding padding and scratch space.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = bool> + '_ {
        (0..self.len).map(|i| crate::bit::get_bit(&self.data, i))
    }

    /// Sets bit `index`, or does nothing past the written bits.
    #[inline]
    pub fn set_bit(&mut self, index: usize, value: bool) {
        if index < self.len {
            crate::bit::set_bit(&mut self.data, index, value);
        }
    }

    /// Reserves room for `additional` more bits, so that
    /// appending them will not grow the allocation. The logical and
    /// initialized lengths do not change.
    #[inline]
    pub fn try_reserve(&mut self, additional: usize) -> Result<()> {
        if additional == 0 {
            return Ok(());
        }
        let bits = self
            .len
            .checked_add(additional)
            .ok_or_else(|| IrError::count("bitmap reserve", additional, usize::MAX - self.len))?;
        let need = bytes_for_bits(bits) + HEADROOM;
        if need > self.data.capacity() {
            self.data
                .try_reserve(need - self.data.len())
                .map_err(|e| IrError::allocation(need, e))?;
        }
        Ok(())
    }

    /// [`Self::try_reserve`] that panics on a failed allocation.
    #[inline]
    pub fn reserve(&mut self, additional: usize) {
        self.try_reserve(additional)
            .expect("cannot reserve bitmap bits");
    }

    #[inline]
    fn try_ensure(&mut self, bits: usize) -> Result<()> {
        self.try_reserve(bits - self.len)?;
        self.data.resize(bytes_for_bits(bits) + HEADROOM, 0);
        Ok(())
    }

    /// Appends `value` `n` times.
    #[inline]
    pub fn try_append_n(&mut self, n: usize, value: bool) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let start = self.len;
        let end = start
            .checked_add(n)
            .ok_or_else(|| IrError::count("bitmap append", n, usize::MAX - start))?;
        self.try_ensure(end)?;
        self.fill(start, end, value);
        self.len = end;
        Ok(())
    }

    /// [`Self::try_append_n`] that panics on a failed allocation.
    #[inline]
    pub fn append_n(&mut self, n: usize, value: bool) {
        self.try_append_n(n, value)
            .expect("cannot append bitmap bits");
    }

    /// Appends one bit.
    #[inline]
    pub fn try_append(&mut self, value: bool) -> Result<()> {
        self.try_append_n(1, value)
    }

    /// Appends one bit, panicking on a failed allocation.
    #[inline]
    pub fn append(&mut self, value: bool) {
        self.try_append(value).expect("cannot append a bitmap bit");
    }

    /// Reserves and writes `n` new bits in one operation. `write` receives
    /// initialized bytes starting at the byte containing the first new bit,
    /// and the offset of that bit within the byte. The closure must overwrite
    /// all `n` bits, not just OR in the set bits: unwritten bits can retain
    /// prior scratch contents. The builder preserves the earlier bits and
    /// clears padding.
    /// On an error or unwind, its logical contents and length are unchanged.
    #[inline]
    pub fn try_append_with<T, E: From<IrError>>(
        &mut self,
        n: usize,
        write: impl FnOnce(&mut [u8], usize) -> std::result::Result<T, E>,
    ) -> std::result::Result<T, E> {
        if n == 0 {
            return write(&mut [], 0);
        }

        let start = self.len;
        let end = start
            .checked_add(n)
            .ok_or_else(|| IrError::count("bitmap append", n, usize::MAX - start))?;

        self.try_ensure(end)?;

        let at = start / 8;
        let lead = start % 8;
        let prefix = self.data[at] & low_bits(lead as u32) as u8;
        let guard = Append {
            builder: self,
            start,
            prefix,
        };

        let result = write(&mut guard.builder.data[at..bytes_for_bits(end)], lead);
        if result.is_ok() {
            guard.builder.len = end;
        }
        result
    }

    /// Appends the `len` bits of `bits` from bit `offset` on.
    #[inline]
    pub fn try_append_bitmap(&mut self, bits: &[u8], offset: usize, len: usize) -> Result<()> {
        let available = bits.len().saturating_mul(8);
        let end = offset
            .checked_add(len)
            .ok_or_else(|| IrError::bit_range("append_bitmap", offset, len, available))?;
        if end > available {
            return Err(IrError::bit_range("append_bitmap", offset, len, available));
        }
        if len == 0 {
            return Ok(());
        }
        let src = &bits[offset / 8..bytes_for_bits(end)];
        let src_bit = offset % 8;
        self.try_append_with(len, |dst, dst_bit| {
            match dst_bit.cmp(&src_bit) {
                std::cmp::Ordering::Equal => dst.copy_from_slice(src),
                std::cmp::Ordering::Less => shift_words::<false>(src, dst, src_bit - dst_bit),
                std::cmp::Ordering::Greater => shift_words::<true>(src, dst, dst_bit - src_bit),
            }
            Ok(())
        })
    }

    /// [`Self::try_append_bitmap`] that panics on an invalid range or a failed
    /// allocation.
    #[inline]
    pub fn append_bitmap(&mut self, bits: &[u8], offset: usize, len: usize) {
        self.try_append_bitmap(bits, offset, len)
            .expect("cannot append a bitmap");
    }

    /// Appends the bits in `range` of `bits`.
    #[inline]
    pub fn append_packed_range(&mut self, range: std::ops::Range<usize>, bits: &[u8]) {
        assert!(range.start <= range.end, "reversed bitmap range");
        self.append_bitmap(bits, range.start, range.len());
    }

    /// Appends one bit of `values` per element.
    pub fn try_append_slice(&mut self, values: &[bool]) -> Result<()> {
        if values.is_empty() {
            return Ok(());
        }
        let new_len = self
            .len
            .checked_add(values.len())
            .ok_or_else(|| IrError::count("bitmap append", values.len(), usize::MAX - self.len))?;
        self.try_ensure(new_len)?;
        for &value in values {
            let at = self.len;
            self.len = at + 1;
            crate::bit::set_bit(&mut self.data, at, value);
        }
        Ok(())
    }

    /// [`Self::try_append_slice`] that panics on a failed allocation.
    pub fn append_slice(&mut self, values: &[bool]) {
        self.try_append_slice(values)
            .expect("cannot append bitmap bits");
    }

    /// The bits `start..end` of the data, which must be initialized.
    #[inline]
    fn fill(&mut self, start: usize, end: usize, value: bool) {
        if start >= end {
            return;
        }
        let pattern = if value { u8::MAX } else { 0 };
        let first = start / 8;
        let last = (end - 1) / 8;

        if first == last {
            let low = (start % 8) as u32;
            let high = ((end - 1) % 8 + 1) as u32;
            let mask = (low_bits(high) & !low_bits(low)) as u8;
            self.data[first] = (self.data[first] & !mask) | (pattern & mask);
            return;
        }

        let head = !low_bits((start % 8) as u32) as u8;
        self.data[first] = (self.data[first] & !head) | (pattern & head);
        if first + 1 < last {
            self.data[first + 1..last].fill(pattern);
        }
        let tail = low_bits(((end - 1) % 8 + 1) as u32) as u8;
        self.data[last] = (self.data[last] & !tail) | (pattern & tail);
    }

    /// Writes the low `n` bits, preserving bits before the append.
    #[inline]
    fn write_word(&mut self, word: u64, n: usize) {
        let byte = self.len / 8;
        let shift = self.len % 8;
        let word = word & low_bits(n as u32);
        let prefix = u64::from(self.data[byte]) & low_bits(shift as u32);
        let value = prefix | (word << shift);
        self.data[byte..byte + 8].copy_from_slice(&value.to_le_bytes());
        if shift + n > 64 {
            self.data[byte + 8] = (word >> (64 - shift)) as u8;
        }
        self.len += n;
    }

    /// Appends the low `n` bits of `word`; `n` must be at most 64.
    #[inline]
    pub fn append_word(&mut self, word: u64, n: usize) {
        assert!(n <= 64);
        if n != 0 {
            self.try_ensure(self.len.checked_add(n).expect("bitmap length overflow"))
                .expect("cannot append bitmap word");
            self.write_word(word, n);
        }
    }

    /// Appends the first `bit_len` LSB-first bits from `words`, reserving once
    /// up front and clearing any unused trailing bits past `bit_len`.
    ///
    /// # Errors
    ///
    /// Returns an error if `words` holds fewer than `bit_len` bits or if
    /// reserving memory fails.
    pub fn try_append_words(&mut self, words: &[u64], bit_len: usize) -> Result<()> {
        let available = words.len().saturating_mul(64);
        if bit_len > available {
            return Err(IrError::bit_range("append_words", 0, bit_len, available));
        }
        if bit_len == 0 {
            return Ok(());
        }
        let end = self
            .len
            .checked_add(bit_len)
            .ok_or_else(|| IrError::count("bitmap append", bit_len, usize::MAX - self.len))?;
        self.try_ensure(end)?;
        let full = bit_len / 64;
        for &word in &words[..full] {
            self.write_word(word, 64);
        }
        let rem = bit_len % 64;
        if rem != 0 {
            self.write_word(words[full], rem);
        }
        Ok(())
    }

    /// [`Self::try_append_words`] that panics if `words` holds fewer than
    /// `bit_len` bits or if allocation fails.
    #[inline]
    pub fn append_words(&mut self, words: &[u64], bit_len: usize) {
        self.try_append_words(words, bit_len)
            .expect("cannot append bitmap words");
    }

    /// Truncates the bitmap to `len` bits, zeroing the bits after it.
    ///
    /// A length past the written bits has no effect.
    #[inline]
    pub fn truncate(&mut self, len: usize) {
        if len > self.len {
            return;
        }
        self.len = len;
        if self.data.is_empty() {
            return;
        }
        let keep = bytes_for_bits(len);
        if !len.is_multiple_of(8) {
            self.data[keep - 1] &= low_bits((len % 8) as u32) as u8;
        }
        // The bits a later 64-bit store may OR into are zero again
        let end = keep.saturating_add(HEADROOM).min(self.data.len());
        self.data[keep..end].fill(0);
        self.data.truncate(end);
    }

    /// Removes every bit, keeping the allocation and the zeroed headroom.
    pub fn clear(&mut self) {
        self.truncate(0);
    }

    /// Returns the written bytes and bit count as an owned `Vec` trimmed to the
    /// exact packed byte length, with no trailing headroom.
    #[must_use]
    pub fn finish(mut self) -> (Vec<u8>, usize) {
        let len = self.len;
        let bytes = bytes_for_bits(len);
        if !len.is_multiple_of(8) {
            self.data[bytes - 1] &= low_bits((len % 8) as u32) as u8;
        }
        self.data.truncate(bytes);
        (self.data, len)
    }

    /// Finishes the bitmap, reusing the allocation for the written bits.
    #[must_use]
    pub fn finish_bitmap(self) -> Bitmap {
        let (bits, len) = self.finish();
        Bitmap {
            bits: IrBuf::from_vec(bits),
            offset: 0,
            len,
            set_count: None,
        }
    }

    /// Finishes the bitmap and converts it into a [`crate::validity::Validity`],
    /// returning `None` when every bit is set.
    #[must_use]
    pub fn finish_validity(self) -> Option<crate::validity::Validity> {
        let (bits, len) = self.finish();
        crate::validity::Validity::try_new(crate::buffer::RawBuf::from_vec(bits), 0, len)
            .expect("finished bitmap length matches buffer capacity")
    }

    /// The written bytes, without the length.
    #[must_use]
    pub fn into_vec(self) -> Vec<u8> {
        self.finish().0
    }
}

/// Copies a byte span with different source and destination bit alignments.
/// Only the two ends can be partial; the caller restores the prefix and
/// masks the tail after this copy.
fn shift_words<const LEFT: bool>(mut src: &[u8], dst: &mut [u8], shift: usize) {
    let mut carry = 0;
    for out in dst.chunks_mut(8) {
        let (word, rest) = if let Some((word, rest)) = src.split_first_chunk::<8>() {
            (u64::from_le_bytes(*word), rest)
        } else {
            (crate::bit::read_u64_le(src, 0), &[][..])
        };
        let bits = if LEFT {
            let bits = (word << shift) | carry;
            carry = word >> (64 - shift);
            bits
        } else {
            let next = rest.first().copied().map_or(0, u64::from);
            (word >> shift) | (next << (64 - shift))
        };
        out.copy_from_slice(&bits.to_le_bytes()[..out.len()]);
        src = rest;
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn iter_excludes_padding() {
        let mut bits = super::BitBufferBuilder::new(64);
        assert_eq!(bits.iter().len(), 0);
        bits.append_slice(&[true, false, true]);
        assert!(bits.iter().eq([true, false, true]));
    }

    use super::*;
    use rand::prelude::*;

    #[test]
    fn empty_builder_initializes_headroom_only_on_access() {
        let mut bits = BitBufferBuilder::default();
        assert!(bits.data.is_empty());
        assert_eq!(bits.capacity(), 0);
        bits.clear();
        assert!(bits.data.is_empty());
        assert_eq!(bits.as_slice_mut(), &[0; HEADROOM]);
        assert!(bits.finish().0.is_empty());
    }

    #[test]
    fn packed_copy_does_not_import_source_padding() {
        let mut src = [0xff; 40];
        for bit in [9, 10, 17, 65, 97, 151] {
            crate::bit::set_bit(&mut src, bit, false);
        }
        for start in 8..16 {
            for head in 0..8 {
                for len in [1, 7, 16, 63, 64, 65, 128, 193] {
                    let mut builder = BitBufferBuilder::new(head + len);
                    builder.append_n(head, true);
                    builder.as_slice_mut()[bytes_for_bits(head)..].fill(0xff);
                    builder.try_append_bitmap(&src, start, len).unwrap();
                    assert!(
                        builder.iter().eq(std::iter::repeat_n(true, head)
                            .chain((start..start + len).map(|i| crate::bit::get_bit(&src, i))))
                    );
                    let written = head + len;
                    let bytes = bytes_for_bits(written);
                    if !written.is_multiple_of(8) {
                        assert_eq!(builder.as_slice()[bytes - 1] >> (written % 8), 0);
                    }
                    assert_eq!(&builder.as_slice_mut()[bytes..], &[0; HEADROOM]);
                }
            }
        }
    }

    #[test]
    fn bulk_append_preserves_prefix_and_rolls_back_on_failure() {
        let mut builder = BitBufferBuilder::new(0);
        builder.append_slice(&[true, false, true]);
        let scratch = builder.as_slice_mut();
        let initialized = scratch.len();
        scratch[1..].fill(0xff);
        let fail = builder.try_append_with(65, |bytes, prefix| {
            assert_eq!(prefix, 3);
            bytes.fill(0xff);
            Err::<(), _>(IrError::invalid("aborted bitmap fill"))
        });
        assert!(fail.is_err());
        assert_eq!(builder.len(), 3);
        assert_eq!(builder.data.len(), initialized);
        assert_eq!(builder.as_slice_mut()[1..], [0; HEADROOM]);
        let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _: Result<()> = builder.try_append_with(10, |bytes, _| {
                bytes.fill(0);
                panic!("interrupted bitmap fill")
            });
        }));
        assert!(unwind.is_err());
        assert_eq!(builder.as_slice(), &[0b101]);
        assert_eq!(builder.len(), 3);
        builder
            .try_append_with(2, |bytes, prefix| -> Result<()> {
                assert_eq!(prefix, 3);
                bytes.fill(0xff);
                Ok(())
            })
            .unwrap();
        assert_eq!(builder.as_slice(), &[0b11101]);
    }

    #[test]
    fn bitmap_checks_window_and_known_count() {
        assert!(Bitmap::try_new(IrBuf::from_vec(vec![0]), 7, 2).is_err());
        assert!(Bitmap::try_new(IrBuf::from_vec(vec![0]), usize::MAX, 2).is_err());
        assert!(Bitmap::with_valid(IrBuf::from_vec(vec![0]), 0, 8, 9).is_err());
        assert!(Bitmap::with_valid(IrBuf::from_vec(vec![0]), 7, 2, 1).is_err());
        let bitmap = Bitmap::try_new(IrBuf::from_vec(vec![0xff]), 8, 0).unwrap();
        assert!(bitmap.is_empty());
        assert_eq!(bitmap.count_set(), 0);
    }

    #[test]
    fn bitmap_slices_keep_backing_and_drop_stale_counts() {
        let bits = vec![0xff, 0x15];
        let ptr = bits.as_ptr();
        let bitmap = Bitmap::with_valid(IrBuf::from_vec(bits), 6, 7, 5).unwrap();
        let whole = bitmap.slice(0, 7).unwrap();
        assert_eq!(whole.mask().known_valid_count(), Some(5));
        let slice = whole.slice(3, 4).unwrap();
        let mask = slice.mask();
        assert_eq!(mask.offset(), 9);
        assert_eq!(mask.known_valid_count(), None);
        assert!(
            (0..slice.len())
                .map(|i| mask.is_valid(i))
                .eq([false, true, false, true])
        );
        assert_eq!(slice.count_set(), 2);
        assert!(
            Bitmap::try_new(IrBuf::from_vec(vec![0xff]), 0, 4)
                .unwrap()
                .slice(3, 2)
                .is_err()
        );
        let (bits, offset, len) = slice.into_parts();
        assert_eq!(bits.bytes().as_ptr(), ptr);
        assert_eq!((offset, len), (9, 4));
    }

    #[test]
    fn explicit_validity_conversion_preserves_window_and_count() {
        let bitmap = Bitmap::with_valid(IrBuf::from_vec(vec![0x0a]), 1, 4, 2).unwrap();
        let ptr = bitmap.mask().bytes().as_ptr();
        let nulls = crate::Validity::from_bitmap(bitmap).unwrap();
        let mask = nulls.mask();
        assert_eq!(mask.bytes().as_ptr(), ptr);
        assert_eq!(mask.offset(), 1);
        assert_eq!(mask.len(), 4);
        assert_eq!(mask.known_valid_count(), Some(2));
        assert_eq!(nulls.null_count(), 2);
    }

    #[test]
    fn finish_bitmap_reuses_bytes_and_excludes_padding() {
        let mut builder = BitBufferBuilder::new(70);
        builder.append_n(69, true);
        let ptr = builder.as_slice().as_ptr();
        builder.as_slice_mut()[8..16].fill(0xff);
        let bitmap = builder.finish_bitmap();
        assert_eq!(bitmap.len(), 69);
        assert_eq!(bitmap.count_set(), 69);
        let (bits, offset, len) = bitmap.into_parts();
        assert_eq!((offset, len), (0, 69));
        assert_eq!(bits.bytes().as_ptr(), ptr);
        assert_eq!(bits.bytes().len(), 9);
        assert_eq!(bits.bytes()[8], 0x1f);
        assert!(BitBufferBuilder::new(0).finish_bitmap().is_empty());
    }

    fn reference(builder: &BitBufferBuilder) -> Vec<bool> {
        (0..builder.len()).map(|i| builder.get_bit(i)).collect()
    }

    #[test]
    fn append_holds_the_bits_at_every_boundary() {
        for start in 0..70 {
            for n in 0..140 {
                for value in [false, true] {
                    let mut b = BitBufferBuilder::new(start);
                    b.append_n(start, !value);
                    b.append_n(n, value);
                    let bits = reference(&b);
                    assert_eq!(bits.len(), start + n);
                    assert!(bits[..start].iter().all(|&bit| bit != value));
                    assert!(bits[start..].iter().all(|&bit| bit == value));
                }
            }
        }
    }

    #[test]
    fn truncate_zeroes_the_tail() {
        let mut b = BitBufferBuilder::new(0);
        b.append_n(100, true);
        b.truncate(13);
        assert_eq!(reference(&b), [true; 13]);
        assert!(b.as_slice_mut()[2..].iter().all(|&byte| byte == 0));
        b.append_n(3, false);
        assert_eq!(
            reference(&b),
            [true; 13].into_iter().chain([false; 3]).collect::<Vec<_>>()
        );
        b.truncate(200);
        assert_eq!(b.len(), 16);
        b.clear();
        assert!(b.is_empty());
        assert!(b.as_slice_mut()[..HEADROOM].iter().all(|&byte| byte == 0));
    }

    #[test]
    fn appending_and_truncating_after_raw_scratch_writes() {
        let mut b = BitBufferBuilder::new(0);
        b.append_n(8, true);
        b.as_slice_mut()[1..9].copy_from_slice(&u64::MAX.to_le_bytes());
        b.append_n(1, false);
        assert_eq!(b.len(), 9);
        assert!(!b.get_bit(8));
        assert_eq!(b.as_slice()[0], 0xff);
        b.truncate(9);
        assert_eq!(b.as_slice(), [0xff, 0x00]);
        assert_eq!(b.as_slice_mut()[2..], [0; HEADROOM]);
        b.as_slice_mut()[1..9].copy_from_slice(&u64::MAX.to_le_bytes());
        b.truncate(8);
        assert_eq!(b.as_slice_mut()[1..], [0; HEADROOM]);
        b.append_n(10, false);
        assert_eq!(b.finish(), (vec![0xff, 0x00, 0x00], 18));
    }

    #[test]
    fn headroom_takes_unaligned_u64_stores() {
        for len in 0..=130 {
            let mut b = BitBufferBuilder::new(0);
            b.append_n(len, true);
            let byte = len / 8;
            let data = b.as_slice_mut();
            assert!(data.len() >= byte + 8, "{len}");
            data[byte..byte + 8].copy_from_slice(&0xAAAA_AAAA_AAAA_AAAAu64.to_le_bytes());
        }
    }

    #[test]
    fn finish_returns_the_written_bytes_and_bits() {
        let mut b = BitBufferBuilder::new(0);
        b.append_n(3, true);
        b.append_n(4, false);
        let (bytes, bits) = b.finish();
        assert_eq!(bits, 7);
        assert_eq!(bytes, [0b0000_0111]);
        assert!(BitBufferBuilder::new(0).finish().0.is_empty());
        let mut b = BitBufferBuilder::new(0);
        b.append_n(64, true);
        assert_eq!(b.clone().finish(), (vec![0xFF; 8], 64));
        b.append_n(1, false);
        assert_eq!(
            b.finish().0,
            [0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x00]
        );
    }

    #[test]
    fn failed_reservations_keep_the_bits() {
        let mut b = BitBufferBuilder::new(0);
        b.append_n(11, true);
        assert!(b.try_reserve(usize::MAX).is_err());
        assert_eq!(reference(&b), [true; 11]);
        assert_eq!(b.len(), 11);
    }

    #[test]
    fn random_operations_match_a_bit_vector() {
        let mut rng = StdRng::seed_from_u64(21);
        let mut b = BitBufferBuilder::new(0);
        let mut expected: Vec<bool> = Vec::new();
        for _ in 0..4000 {
            match rng.random_range(0..5) {
                0 => {
                    let n = rng.random_range(0..70);
                    b.append_n(n, false);
                    expected.extend(std::iter::repeat_n(false, n));
                }
                1 => {
                    let n = rng.random_range(0..70);
                    b.append_n(n, true);
                    expected.extend(std::iter::repeat_n(true, n));
                }
                2 => {
                    let len = rng.random_range(0..expected.len().max(1));
                    b.truncate(len);
                    expected.truncate(len);
                }
                3 => {
                    let len: usize = rng.random_range(0..300);
                    let bits: Vec<bool> = (0..len).map(|_| rng.random()).collect();
                    let offset: usize = rng.random_range(0..=3);
                    let mut source =
                        vec![rng.random::<u8>(); offset.div_ceil(8) + len.div_ceil(8) + 1];
                    for (i, &bit) in bits.iter().enumerate() {
                        crate::bit::set_bit(&mut source, offset + i, bit);
                    }
                    b.append_bitmap(&source, offset, len);
                    expected.extend(bits);
                }
                _ => {
                    let bit = rng.random();
                    b.append(bit);
                    expected.push(bit);
                }
            }
            assert_eq!(reference(&b), expected);
        }
        let (bytes, bits) = b.finish();
        assert_eq!(bits, expected.len());
        assert_eq!(bytes.len(), expected.len().div_ceil(8));
        for (i, &bit) in expected.iter().enumerate() {
            assert_eq!(crate::bit::get_bit(&bytes, i), bit, "bit {i}");
        }
    }

    #[test]
    fn bitmap_appends_at_unaligned_offsets() {
        let source = [0b1010_1100u8, 0b1100_0011, 0xFF];
        for offset in 0..16 {
            for len in 0..=17 {
                if offset + len > source.len() * 8 {
                    continue;
                }
                let mut b = BitBufferBuilder::new(3);
                b.append_n(3, true);
                b.append_bitmap(&source, offset, len);
                let got = reference(&b);
                assert_eq!(&got[..3], [true; 3]);
                for i in 0..len {
                    assert_eq!(got[3 + i], crate::bit::get_bit(&source, offset + i));
                }
            }
        }
        assert!(
            BitBufferBuilder::new(0)
                .try_append_bitmap(&[0], 8, 1)
                .is_err()
        );
    }

    #[test]
    fn append_words_covers_unaligned_starts_and_boundaries() {
        let words = [0xF0E1_D2C3_B4A5_9687u64, 0x1357_9BDF_2468_ACE0];
        assert!(
            BitBufferBuilder::new(0)
                .try_append_words(&words, 129)
                .is_err()
        );
        for prefix in [0usize, 1, 7, 63, 64, 65] {
            for bit_len in [0usize, 1, 63, 64, 65, 128] {
                let mut b = BitBufferBuilder::new(0);
                b.append_n(prefix, true);
                b.append_words(&words, bit_len);
                let got = reference(&b);
                assert_eq!(got.len(), prefix + bit_len);
                assert!(got[..prefix].iter().all(|&v| v));
                for i in 0..bit_len {
                    let want = (words[i / 64] >> (i % 64)) & 1 != 0;
                    assert_eq!(got[prefix + i], want, "prefix={prefix} bit_len={bit_len}");
                }
            }
        }
    }
}
