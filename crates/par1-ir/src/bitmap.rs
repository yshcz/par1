//! A fallible builder of validity bitmaps.
//!
//! [`BitBufferBuilder`] grows a `Vec<u8>` in fallible steps
//! ([`BitBufferBuilder::try_reserve`]) and keeps eight initialized scratch
//! bytes after the last logical byte. Kernels can store an unaligned `u64`
//! even when part of the word lies outside the logical bitmap. [`BitBufferBuilder::finish`] returns the bytes and the number
//! of bits as an owned `Vec<u8>`, which
//! `arrow_buffer::Buffer::from_vec` takes over without a copy.

use crate::bit::{bytes_for_bits, low_bits};
use crate::error::{IrError, Result};

/// Initialized scratch bytes past the last logical byte.
pub const HEADROOM: usize = 8;

/// A bitmap under construction.
///
/// [`Self::as_slice_mut`] exposes the logical bytes plus [`HEADROOM`] bytes
/// of initialized scratch space. Bits past [`Self::len`] are unspecified
/// after a raw store. Appending sets each newly logical bit to the requested
/// value. Truncating to or below the current length clears the retained
/// scratch and the unused bits in the last logical byte.
#[derive(Clone)]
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

impl Default for BitBufferBuilder {
    fn default() -> Self {
        Self::new(0)
    }
}

impl BitBufferBuilder {
    /// An empty builder with room for `capacity_bits` bits.
    pub fn new(capacity_bits: usize) -> Self {
        Self::try_with_capacity(capacity_bits).expect("cannot allocate bitmap")
    }

    /// [`Self::new`] that reports a failed allocation instead of panicking.
    pub fn try_with_capacity(capacity_bits: usize) -> Result<Self> {
        let mut builder = Self {
            data: Vec::new(),
            len: 0,
        };
        builder.try_reserve(capacity_bits)?;
        builder.data.resize(HEADROOM, 0);
        Ok(builder)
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
        (self.data.capacity() - HEADROOM).saturating_mul(8)
    }

    /// The written bytes, rounded up to whole bytes, without headroom.
    pub fn as_slice(&self) -> &[u8] {
        &self.data[..bytes_for_bits(self.len)]
    }

    /// The logical bytes and the initialized, writable scratch space.
    /// A raw store must preserve any logical bits it does not intend to change.
    #[inline]
    pub fn as_slice_mut(&mut self) -> &mut [u8] {
        &mut self.data
    }

    /// Bit `index`, or `false` past the written bits.
    #[inline]
    #[must_use]
    pub fn get_bit(&self, index: usize) -> bool {
        index < self.len && crate::bit::get_bit(&self.data, index)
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
    pub fn try_reserve(&mut self, additional: usize) -> Result<()> {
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
    pub fn reserve(&mut self, additional: usize) {
        self.try_reserve(additional)
            .expect("cannot reserve bitmap bits");
    }

    fn try_ensure(&mut self, bits: usize) -> Result<()> {
        self.try_reserve(bits - self.len)?;
        self.data.resize(bytes_for_bits(bits) + HEADROOM, 0);
        Ok(())
    }

    /// Appends `value` `n` times.
    pub fn try_append_n(&mut self, n: usize, value: bool) -> Result<()> {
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
    pub fn append_n(&mut self, n: usize, value: bool) {
        self.try_append_n(n, value)
            .expect("cannot append bitmap bits");
    }

    /// Appends one bit.
    pub fn try_append(&mut self, value: bool) -> Result<()> {
        self.try_append_n(1, value)
    }

    /// Appends one bit, panicking on a failed allocation.
    pub fn append(&mut self, value: bool) {
        self.try_append(value).expect("cannot append a bitmap bit");
    }

    /// The bits `start..end` of the data, which must be initialized.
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

    /// Truncates the bitmap to `len` bits, zeroing the bits after it.
    ///
    /// A length past the written bits has no effect.
    pub fn truncate(&mut self, len: usize) {
        if len > self.len {
            return;
        }
        self.len = len;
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

    /// The written bytes and the number of written bits, as an owned `Vec`
    /// with no headroom in its length, for
    /// `arrow_buffer::Buffer::from_vec`.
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

    /// The written bytes, without the length.
    #[must_use]
    pub fn into_vec(self) -> Vec<u8> {
        self.finish().0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
