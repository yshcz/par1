//! Owned packed bitmaps ([`BitBuf`]) and their fallible builder
//! ([`BitBuilder`]).
//!
//! `par1-ir` splits bitmask roles across four types:
//!
//! - [`BitSlice`] is a `Copy` borrowed view over LSB-first bytes with a cached
//!   [`BitCount`].
//! - [`BitBuf`] owns an immutable bit window (for example, a filter selection
//!   mask) backed by a [`RawBuf`].
//! - [`BitBuilder`] constructs a packed bitmap incrementally and finishes into
//!   either a [`BitBuf`] ([`BitBuilder::finish_bit_buf`]) or a normalized
//!   [`crate::Validity`] ([`BitBuilder::finish_validity`]).
//! - [`crate::Validity`] wraps a non-empty [`BitBuf`] for column null bitmaps
//!   and collapses all-valid columns to `None`.
//!
//! Internally, [`BitBuilder`] tracks the running set-bit count across word and
//! fill appends so finishing avoids a trailing popcount pass, and retains
//! [`HEADROOM`] initialized scratch bytes past the logical tail so bulk
//! kernels can store an unaligned `u64` at the end.

mod buf;

pub use crate::bit::BitCount;
use crate::bit::{BitWordSink, bytes_for_bits, count_set_bits, get_bit, low_bits};
use crate::buffer::RawBuf;
use crate::error::{IrError, Result};
use crate::mask::BitSlice;
pub use buf::BitBuf;

impl BitBuf {
    /// Whether this window has zero bits.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Verified set-bit count, if already cached.
    #[inline]
    #[must_use]
    pub const fn known_set_count(&self) -> Option<usize> {
        self.count().verified()
    }

    /// Whether bit `index` is set (`1`), or `false` if out of bounds.
    #[inline]
    #[must_use]
    pub fn is_valid(&self, index: usize) -> bool {
        index < self.len() && get_bit(self.bits().as_bytes(), self.offset() + index)
    }

    /// The exact number of set bits in this window, counted only when unknown.
    #[inline]
    #[must_use]
    pub fn count_set(&self) -> usize {
        self.mask().valid_count()
    }
}

/// Initialized scratch bytes past the last logical byte.
pub const HEADROOM: usize = 8;

/// A bitmap under construction.
///
/// [`Self::as_slice_mut`] exposes the logical bytes plus [`HEADROOM`] bytes
/// of initialized scratch space and clears the cached set-bit count. Appending
/// constant runs, booleans, or 64-bit words accumulates the exact count of set
/// bits so [`Self::finish_bit_buf`] and [`Self::finish_validity`] carry a
/// verified [`BitCount`] without rescanning. Truncating to or below the current
/// length clears the retained scratch and the unused bits in the last logical
/// byte.
#[derive(Clone)]
pub struct BitBuilder {
    data: Vec<u8>,
    len: usize,
    ones: BitCount,
}

impl Default for BitBuilder {
    #[inline]
    fn default() -> Self {
        Self {
            data: Vec::new(),
            len: 0,
            ones: BitCount::new_verified(0),
        }
    }
}

impl std::fmt::Debug for BitBuilder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BitBuilder")
            .field("len", &self.len)
            .field("bytes", &bytes_for_bits(self.len))
            .field("capacity", &self.capacity())
            .field("ones", &self.ones)
            .finish()
    }
}

/// Restores the partial prefix, cached count on rollback, and cleared tail on
/// success, error, or unwind.
struct Append<'a> {
    builder: &'a mut BitBuilder,
    start: usize,
    prefix: u8,
    prev_ones: BitCount,
}

impl Drop for Append<'_> {
    #[inline]
    fn drop(&mut self) {
        let prefix_mask = low_bits((self.start % 8) as u32) as u8;
        let first = &mut self.builder.data[self.start / 8];
        *first = (*first & !prefix_mask) | self.prefix;
        let rolled_back = self.builder.len == self.start;
        self.builder.truncate_tail(self.builder.len);
        self.builder.ones = if rolled_back {
            self.prev_ones
        } else {
            BitCount::unknown()
        };
    }
}

/// Restores prefix, length, headroom, and verified set-bit count if a counted
/// append aborts via error or unwind before committing.
struct CountedAppend<'a> {
    builder: &'a mut BitBuilder,
    start: usize,
    prefix: u8,
    prev_ones: BitCount,
    committed: bool,
}

impl Drop for CountedAppend<'_> {
    #[inline]
    fn drop(&mut self) {
        if !self.committed {
            let prefix_mask = low_bits((self.start % 8) as u32) as u8;
            let first = &mut self.builder.data[self.start / 8];
            *first = (*first & !prefix_mask) | self.prefix;
            self.builder.truncate_tail(self.start);
            self.builder.ones = self.prev_ones;
        }
    }
}

/// Closure-free bulk-append operation for [`BitBuilder::try_append_with_op`].
///
/// Using a trait implementation with `#[inline(always)]` instead of a closure
/// lets callers inside `#[target_feature]` functions keep the entire write loop
/// inlined with the caller's target features.
pub trait BitAppendOp {
    /// Value returned on success.
    type Output;
    /// Error type returned on failure.
    type Error: From<IrError>;

    /// Writes `bytes` starting at bit `lead` (`0..8`) of `bytes[0]`.
    fn run(self, bytes: &mut [u8], lead: usize) -> std::result::Result<Self::Output, Self::Error>;
}

struct FnAppendOp<F>(F);

impl<T, E: From<IrError>, F: FnOnce(&mut [u8], usize) -> std::result::Result<T, E>> BitAppendOp
    for FnAppendOp<F>
{
    type Output = T;
    type Error = E;

    #[inline(always)]
    fn run(self, bytes: &mut [u8], lead: usize) -> std::result::Result<T, E> {
        (self.0)(bytes, lead)
    }
}

/// Closure-free packed-bit writer operation for
/// [`BitBuilder::try_append_counted_op`] and [`BitBuilder::append_counted_op`].
///
/// Using a trait implementation with `#[inline(always)]` instead of a closure
/// lets callers inside `#[target_feature]` functions keep the entire write loop
/// inlined with the caller's target features.
pub trait BitWriterOp<const COUNT: bool = true> {
    /// Value returned on success.
    type Output;
    /// Error type returned on failure.
    type Error: From<IrError>;

    /// Appends up to the reserved bound of bits through `writer`.
    fn run(
        self,
        writer: &mut BitWriter<'_, COUNT>,
    ) -> std::result::Result<Self::Output, Self::Error>;
}

struct FnWriterOp<F>(F);

impl<
    const COUNT: bool,
    T,
    E: From<IrError>,
    F: FnOnce(&mut BitWriter<'_, COUNT>) -> std::result::Result<T, E>,
> BitWriterOp<COUNT> for FnWriterOp<F>
{
    type Output = T;
    type Error = E;

    #[inline(always)]
    fn run(self, writer: &mut BitWriter<'_, COUNT>) -> std::result::Result<T, E> {
        (self.0)(writer)
    }
}

/// Branchless packed-bit writer into a [`BitBuilder`]'s reserved tail.
///
/// With `COUNT` (the default) it also tracks the set-bit count so the builder
/// retains a verified [`BitCount`] without rescanning; without it the builder's
/// count becomes unknown once bits are written. The reserved bound is checked
/// once, when the append commits, rather than on every push.
pub struct BitWriter<'a, const COUNT: bool = true> {
    out: &'a mut [u8],
    byte: usize,
    acc: u64,
    bits: usize,
    /// Bit position of the first written bit in `out`.
    origin: usize,
    max_bits: usize,
    ones: usize,
}

impl BitWriter<'_, true> {
    /// Number of set (`1`) bits written through this writer so far.
    #[inline(always)]
    #[must_use]
    pub const fn ones(&self) -> usize {
        self.ones
    }
}

impl<const COUNT: bool> BitWriter<'_, COUNT> {
    /// Number of bits written through this writer so far.
    #[inline(always)]
    #[must_use]
    pub const fn written(&self) -> usize {
        self.byte * 8 + self.bits - self.origin
    }

    /// Appends the low `k` (`0..=64`) bits of `word`, whose bits at or above
    /// `k` are clear; with `COUNT`, `ones` of them are set.
    ///
    /// A `k` of `0` stores the pending word unchanged and advances nothing.
    /// Bits past the reserved bound land in [`HEADROOM`] or panic on the
    /// bounds of `out`; the commit rejects them either way.
    #[inline(always)]
    fn push_masked(&mut self, word: u64, k: usize, ones: usize) {
        debug_assert!(k <= 64);
        debug_assert!(k == 64 || (word >> k) == 0);
        debug_assert!(!COUNT || word.count_ones() as usize == ones);
        let total = self.bits + k;
        let lo = self.acc | (word << self.bits);
        let hi = (word >> 1) >> (63 - self.bits);
        self.out[self.byte..self.byte + 8].copy_from_slice(&lo.to_le_bytes());
        let wrapped = total >= 64;
        self.byte += usize::from(wrapped) * 8;
        self.acc = if wrapped { hi } else { lo };
        self.bits = total & 63;
        if COUNT {
            self.ones += ones;
        }
    }

    /// Appends the low `k` (`0..=64`) bits of `word`, ignoring bits at or above
    /// `k`.
    ///
    /// # Panics
    ///
    /// Panics if `k > 64`, or when the append commits if the writes exceeded
    /// the reserved bound.
    #[inline(always)]
    pub fn push(&mut self, word: u64, k: usize) {
        assert!(k <= 64, "bit writer word width {k} exceeds 64");
        let word = word & low_bits(k as u32);
        let ones = if COUNT { word.count_ones() as usize } else { 0 };
        self.push_masked(word, k, ones);
    }

    /// Appends all 64 bits of `word`.
    ///
    /// # Panics
    ///
    /// Panics when the append commits if the writes exceeded the reserved
    /// bound.
    #[inline(always)]
    pub fn push_word(&mut self, word: u64) {
        let ones = if COUNT { word.count_ones() as usize } else { 0 };
        self.push_masked(word, 64, ones);
    }

    /// Appends `k` (`0..=64`) set (`1`) bits without running `popcnt`.
    ///
    /// # Panics
    ///
    /// Panics if `k > 64`, or when the append commits if the writes exceeded
    /// the reserved bound.
    #[inline(always)]
    pub fn push_ones(&mut self, k: usize) {
        assert!(k <= 64, "bit writer word width {k} exceeds 64");
        self.push_masked(low_bits(k as u32), k, k);
    }

    /// Appends `k` (`0..=64`) cleared (`0`) bits without running `popcnt`.
    ///
    /// # Panics
    ///
    /// Panics if `k > 64`, or when the append commits if the writes exceeded
    /// the reserved bound.
    #[inline(always)]
    pub fn push_zeros(&mut self, k: usize) {
        assert!(k <= 64, "bit writer word width {k} exceeds 64");
        self.push_masked(0, k, 0);
    }

    /// Room left under the reserved bound, in bits.
    #[inline(always)]
    fn room(&self) -> usize {
        self.max_bits.saturating_sub(self.written())
    }

    /// Appends `len` copies of `value` without running `popcnt`.
    ///
    /// # Panics
    ///
    /// Panics if pushing `len` bits would exceed the reserved bound.
    #[inline(always)]
    pub fn fill(&mut self, value: bool, len: usize) {
        assert!(len <= self.room(), "bit writer overflow");
        let word = if value { u64::MAX } else { 0 };
        let full_ones = if value { 64 } else { 0 };
        let mut left = len;
        while left >= 64 {
            self.push_masked(word, 64, full_ones);
            left -= 64;
        }
        if left > 0 {
            let tail = word & low_bits(left as u32);
            self.push_masked(tail, left, if value { left } else { 0 });
        }
    }

    /// Copies `len` LSB-first bits from `data` starting at bit `offset`,
    /// returning the number of set bits copied.
    ///
    /// # Panics
    ///
    /// Panics if `[offset, offset + len)` exceeds `data` or pushing `len` bits
    /// would exceed the reserved bound.
    #[inline(always)]
    pub fn copy_bits(&mut self, data: &[u8], offset: usize, len: usize) -> usize {
        assert!(len <= self.room(), "bit writer overflow");
        assert!(
            offset
                .checked_add(len)
                .is_some_and(|end| end <= data.len().saturating_mul(8)),
            "bit copy source out of bounds"
        );
        // 56 bits at a time from where they start a byte so one unaligned
        // 64-bit load covers the window.
        let (mut at, mut left, mut set) = (offset, len, 0);
        while left > 0 {
            let k = left.min(56);
            let word = (crate::bit::read_u64_le(data, at / 8) >> (at % 8)) & low_bits(k as u32);
            let ones = word.count_ones() as usize;
            self.push_masked(word, k, ones);
            set += ones;
            (at, left) = (at + k, left - k);
        }
        set
    }

    #[inline(always)]
    fn finish(self) {
        let bytes = self.bits.div_ceil(8);
        if bytes != 0 {
            let src = self.acc.to_le_bytes();
            self.out[self.byte..self.byte + bytes].copy_from_slice(&src[..bytes]);
        }
    }
}

impl BitBuilder {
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
        Self {
            data: buf,
            len: 0,
            ones: BitCount::new_verified(0),
        }
    }

    /// Verified number of set bits written so far, if still tracked.
    #[inline]
    #[must_use]
    pub const fn known_ones(&self) -> Option<usize> {
        self.ones.verified()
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

    /// Borrows the written bits as a [`BitSlice`], preserving the tracked
    /// verified [`BitCount`] when available.
    #[inline]
    #[must_use]
    pub fn as_mask(&self) -> BitSlice<'_> {
        BitSlice::from_checked(self.as_slice(), 0, self.len, self.ones)
    }

    /// The logical bytes and the initialized, writable scratch space.
    /// A raw store must preserve any logical bits it does not intend to change.
    #[inline]
    pub fn as_slice_mut(&mut self) -> &mut [u8] {
        self.ones = BitCount::unknown();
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
            if let Some(ones) = self.ones.verified() {
                let prev = get_bit(&self.data, index);
                let next = ones + usize::from(value) - usize::from(prev);
                self.ones = BitCount::new_verified(next);
            }
            crate::bit::set_bit(&mut self.data, index, value);
        }
    }

    #[cold]
    #[inline(never)]
    fn try_reserve_cold(&mut self, need: usize) -> Result<()> {
        self.data
            .try_reserve(need - self.data.len())
            .map_err(|e| IrError::allocation(need, e))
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
            self.try_reserve_cold(need)?;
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
        let need = bytes_for_bits(bits) + HEADROOM;
        if need > self.data.capacity() {
            self.try_reserve_cold(need)?;
        }
        if need > self.data.len() {
            self.data.resize(need, 0);
        }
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
        if let Some(ones) = self.ones.verified()
            && value
        {
            self.ones = BitCount::new_verified(ones + n);
        }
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

    /// Closure-free variant of [`Self::try_append_with`] for callers inside
    /// `#[target_feature]` functions.
    #[inline(always)]
    pub fn try_append_with_op<Op: BitAppendOp>(
        &mut self,
        n: usize,
        op: Op,
    ) -> std::result::Result<Op::Output, Op::Error> {
        if n == 0 {
            return op.run(&mut [], 0);
        }

        let start = self.len;
        let end = start
            .checked_add(n)
            .ok_or_else(|| IrError::count("bitmap append", n, usize::MAX - start))?;

        self.try_ensure(end)?;

        let at = start / 8;
        let lead = start % 8;
        let prefix = self.data[at] & low_bits(lead as u32) as u8;
        let prev_ones = self.ones;
        let guard = Append {
            builder: self,
            start,
            prefix,
            prev_ones,
        };

        let result = op.run(&mut guard.builder.data[at..bytes_for_bits(end)], lead);
        if result.is_ok() {
            guard.builder.len = end;
        }
        result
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
        self.try_append_with_op(n, FnAppendOp(write))
    }

    /// Closure-free variant of [`Self::try_append_counted`] for callers inside
    /// `#[target_feature]` functions.
    #[inline(always)]
    pub fn try_append_counted_op<Op: BitWriterOp<true>>(
        &mut self,
        max_bits: usize,
        op: Op,
    ) -> std::result::Result<Op::Output, Op::Error> {
        self.try_append_writer_op(max_bits, op)
    }

    /// Closure-free variant of [`Self::append_counted`] for callers inside
    /// `#[target_feature]` functions.
    #[inline(always)]
    pub fn append_counted_op<Op: BitWriterOp<true, Error = IrError>>(
        &mut self,
        max_bits: usize,
        op: Op,
    ) -> Op::Output {
        self.try_append_writer_op(max_bits, op)
            .expect("cannot append counted bitmap bits")
    }

    /// Reserves room for up to `max_bits` new bits, lets `write` emit packed
    /// words through a [`BitWriter`] that tracks both length and set-bit count,
    /// and commits the written bits while preserving the builder's verified
    /// [`BitCount`].
    ///
    /// On error or unwind, the builder's logical contents, length, headroom,
    /// and cached count are restored to their state before the call.
    #[inline]
    pub fn try_append_counted<T, E: From<IrError>>(
        &mut self,
        max_bits: usize,
        write: impl FnOnce(&mut BitWriter<'_>) -> std::result::Result<T, E>,
    ) -> std::result::Result<T, E> {
        self.try_append_writer_op(max_bits, FnWriterOp(write))
    }

    /// [`Self::append_counted`] through a [`BitWriter`] that skips counting
    /// set bits, for callers that never read the count back: the builder's
    /// [`BitCount`] becomes unknown once any bit is written.
    #[inline]
    pub fn append_uncounted<T>(
        &mut self,
        max_bits: usize,
        write: impl FnOnce(&mut BitWriter<'_, false>) -> T,
    ) -> T {
        self.try_append_writer_op(
            max_bits,
            FnWriterOp(|w: &mut BitWriter<'_, false>| Ok::<T, IrError>(write(w))),
        )
        .expect("cannot append bitmap bits")
    }

    #[inline(always)]
    fn try_append_writer_op<const COUNT: bool, Op: BitWriterOp<COUNT>>(
        &mut self,
        max_bits: usize,
        op: Op,
    ) -> std::result::Result<Op::Output, Op::Error> {
        if max_bits == 0 {
            // Scratch so that empty pushes stay harmless; any bit written
            // into it is rejected below.
            let mut scratch = [0u8; HEADROOM];
            let mut writer = BitWriter {
                out: &mut scratch,
                byte: 0,
                acc: 0,
                bits: 0,
                origin: 0,
                max_bits: 0,
                ones: 0,
            };
            let result = op.run(&mut writer);
            assert_eq!(writer.written(), 0, "bit writer overflow");
            return result;
        }

        let start = self.len;
        let end = start
            .checked_add(max_bits)
            .ok_or_else(|| IrError::count("bitmap append", max_bits, usize::MAX - start))?;
        self.try_ensure(end)?;

        let at = start / 8;
        let lead = start % 8;
        let prefix = self.data[at] & low_bits(lead as u32) as u8;
        let prev_ones = self.ones;
        let mut guard = CountedAppend {
            builder: self,
            start,
            prefix,
            prev_ones,
            committed: false,
        };

        let mut writer = BitWriter {
            out: &mut guard.builder.data[..bytes_for_bits(end) + HEADROOM],
            byte: at,
            acc: u64::from(prefix),
            bits: lead,
            origin: start,
            max_bits,
            ones: 0,
        };
        let result = op.run(&mut writer);
        if result.is_ok() {
            let written = writer.written();
            // The one bound check of the append: pushes past `max_bits` can
            // only have reached the headroom, which the rollback discards.
            assert!(written <= max_bits, "bit writer overflow");
            let added_ones = writer.ones;
            writer.finish();
            guard.builder.truncate_tail(start + written);
            guard.builder.ones = match prev_ones.verified() {
                Some(prev) if COUNT => BitCount::new_verified(prev + added_ones),
                _ if written == 0 => prev_ones,
                _ => BitCount::unknown(),
            };
            guard.committed = true;
        }
        result
    }

    /// [`Self::try_append_counted`] for an infallible writer, panicking only on
    /// a failed allocation.
    #[inline]
    pub fn append_counted<T>(
        &mut self,
        max_bits: usize,
        write: impl FnOnce(&mut BitWriter<'_>) -> T,
    ) -> T {
        self.try_append_counted(max_bits, |w| Ok::<T, IrError>(write(w)))
            .expect("cannot append counted bitmap bits")
    }

    /// Appends the bits of `mask`, preserving the tracked verified [`BitCount`]
    /// when both `self` and `mask` carry verified counts.
    #[inline]
    pub fn try_append_mask(&mut self, mask: BitSlice<'_>) -> Result<()> {
        if mask.is_empty() {
            return Ok(());
        }
        let next_ones = match (self.ones.verified(), mask.known_valid_count()) {
            (Some(a), Some(b)) => BitCount::new_verified(a + b),
            _ => BitCount::unknown(),
        };
        self.try_append_bitmap(mask.bytes(), mask.offset(), mask.len())?;
        self.ones = next_ones;
        Ok(())
    }

    /// [`Self::try_append_mask`] that panics on a failed allocation.
    #[inline]
    pub fn append_mask(&mut self, mask: BitSlice<'_>) {
        self.try_append_mask(mask)
            .expect("cannot append validity mask");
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
        let mut added = 0usize;
        for &value in values {
            let at = self.len;
            self.len = at + 1;
            added += usize::from(value);
            crate::bit::set_bit(&mut self.data, at, value);
        }
        if let Some(ones) = self.ones.verified() {
            self.ones = BitCount::new_verified(ones + added);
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
        if let Some(ones) = self.ones.verified() {
            self.ones = BitCount::new_verified(ones + word.count_ones() as usize);
        }
    }

    /// Appends the low `n` bits of `word`; `n` must be at most 64.
    #[inline]
    pub fn append_word(&mut self, word: u64, n: usize) {
        assert!(n <= 64);
        if n != 0 {
            let end = self.len.checked_add(n).expect("bitmap length overflow");
            let need = bytes_for_bits(end) + HEADROOM;
            let cur = self.data.len();
            if need > cur {
                if need - cur == 8 && self.data.capacity() - cur >= 8 {
                    self.data.extend_from_slice(&[0u8; 8]);
                } else {
                    if need > self.data.capacity() {
                        self.try_reserve_cold(need)
                            .expect("cannot append bitmap word");
                    }
                    self.data.resize(need, 0);
                }
            }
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

    #[inline]
    fn truncate_tail(&mut self, len: usize) {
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

    /// Truncates the bitmap to `len` bits, zeroing the bits after it.
    ///
    /// A length at or past the written bits has no effect.
    #[inline]
    pub fn truncate(&mut self, len: usize) {
        if len >= self.len {
            self.truncate_tail(self.len);
            return;
        }
        self.truncate_tail(len);
        self.ones = if len == 0 {
            BitCount::new_verified(0)
        } else {
            BitCount::unknown()
        };
    }

    /// Removes every bit, keeping the allocation and the zeroed headroom.
    pub fn clear(&mut self) {
        self.truncate_tail(0);
        self.ones = BitCount::new_verified(0);
    }

    /// Returns the written bytes and bit count as an owned `Vec` trimmed to the
    /// exact packed byte length, with no trailing headroom.
    #[must_use]
    pub fn finish(self) -> (Vec<u8>, usize) {
        let (data, len, _) = self.finish_with_count();
        (data, len)
    }

    /// Returns the written bytes, bit count, and tracked [`BitCount`] with no
    /// trailing headroom.
    #[must_use]
    pub fn finish_with_count(mut self) -> (Vec<u8>, usize, BitCount) {
        let len = self.len;
        let bytes = bytes_for_bits(len);
        if !len.is_multiple_of(8) {
            self.data[bytes - 1] &= low_bits((len % 8) as u32) as u8;
        }
        self.data.truncate(bytes);
        if let Some(ones) = self.ones.verified() {
            debug_assert_eq!(count_set_bits(&self.data, 0, len), ones);
        }
        (self.data, len, self.ones)
    }

    /// Finishes the bitmap into an owned [`BitBuf`], reusing the allocation and
    /// preserving the tracked verified [`BitCount`] without rescanning.
    #[must_use]
    pub fn finish_bit_buf(self) -> BitBuf {
        let (bits, len, count) = self.finish_with_count();
        BitBuf::from_builder(RawBuf::from_vec(bits), len, count)
    }

    /// The written bytes, without the length.
    #[must_use]
    pub fn into_vec(self) -> Vec<u8> {
        self.finish().0
    }
}

impl BitWordSink for BitBuilder {
    #[inline(always)]
    fn write_word(&mut self, word: u64) {
        self.append_word(word, 64);
    }

    #[inline(always)]
    fn write_tail(&mut self, word: u64, bits: u32) {
        self.append_word(word, bits as usize);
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
        let mut bits = super::BitBuilder::new(64);
        assert_eq!(bits.iter().len(), 0);
        bits.append_slice(&[true, false, true]);
        assert!(bits.iter().eq([true, false, true]));
    }

    use super::*;
    use rand::prelude::*;

    #[test]
    fn empty_builder_initializes_headroom_only_on_access() {
        let mut bits = BitBuilder::default();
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
                    let mut builder = BitBuilder::new(head + len);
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
        let mut builder = BitBuilder::new(0);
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
    fn bitmap_checks_window_and_empty_count() {
        assert!(BitBuf::try_new(RawBuf::from_vec(vec![0u8]), 7, 2).is_err());
        assert!(BitBuf::try_new(RawBuf::from_vec(vec![0u8]), usize::MAX, 2).is_err());
        let bitmap = BitBuf::try_new(RawBuf::from_vec(vec![0xffu8]), 8, 0).unwrap();
        assert!(bitmap.is_empty());
        assert_eq!(bitmap.known_set_count(), Some(0));
        assert_eq!(bitmap.count_set(), 0);
    }

    #[test]
    fn bitmap_slices_keep_backing_and_drop_stale_counts() {
        let bits = vec![0xff, 0x15];
        let ptr = bits.as_ptr();
        // bits 6..13: 1, 1, 1, 0, 1, 0, 1 (5 set bits)
        let bitmap = BitBuf::try_new(RawBuf::from_vec(bits), 6, 7)
            .unwrap()
            .verify();
        let whole = bitmap.slice(0, 7).unwrap();
        assert_eq!(whole.mask().known_valid_count(), Some(5));
        let borrowed_slice = whole.slice(3, 4).unwrap();
        assert_eq!(borrowed_slice.count_set(), 2);
        let slice = whole.into_slice(3, 4).unwrap();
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
            BitBuf::try_new(RawBuf::from_vec(vec![0xff]), 0, 4)
                .unwrap()
                .into_slice(3, 2)
                .is_err()
        );
        let (bits, offset, len) = slice.into_parts();
        assert_eq!(bits.as_bytes().as_ptr(), ptr);
        assert_eq!((offset, len), (9, 4));
    }

    #[test]
    fn explicit_validity_conversion_preserves_window_and_count() {
        // `0x0a` bits 1..5 are `[1, 0, 1, 0]` (2 set bits).
        let bitmap = BitBuf::try_new(RawBuf::from_vec(vec![0x0a]), 1, 4)
            .unwrap()
            .verify();
        let ptr = bitmap.mask().bytes().as_ptr();
        let nulls = crate::Validity::from_bit_buf(bitmap).unwrap();
        let mask = nulls.mask();
        assert_eq!(mask.bytes().as_ptr(), ptr);
        assert_eq!(mask.offset(), 1);
        assert_eq!(mask.len(), 4);
        assert_eq!(mask.known_valid_count(), Some(2));
        assert_eq!(nulls.null_count(), 2);
    }

    #[test]
    fn finish_bitmap_reuses_bytes_and_excludes_padding() {
        let mut builder = BitBuilder::new(70);
        builder.append_n(69, true);
        let ptr = builder.as_slice().as_ptr();
        builder.as_slice_mut()[8..16].fill(0xff);
        let bitmap = builder.finish_bit_buf();
        assert_eq!(bitmap.len(), 69);
        assert_eq!(bitmap.known_set_count(), None);
        assert_eq!(bitmap.count_set(), 69);
        let (bits, offset, len) = bitmap.into_parts();
        assert_eq!((offset, len), (0, 69));
        assert_eq!(bits.as_bytes().as_ptr(), ptr);
        assert_eq!(bits.as_bytes().len(), 9);
        assert_eq!(bits.as_bytes()[8], 0x1f);
        let empty = BitBuilder::new(0).finish_bit_buf();
        assert!(empty.is_empty());
        assert_eq!(empty.known_set_count(), Some(0));
    }

    fn reference(builder: &BitBuilder) -> Vec<bool> {
        (0..builder.len()).map(|i| builder.get_bit(i)).collect()
    }

    #[test]
    fn append_holds_the_bits_at_every_boundary() {
        for start in 0..70 {
            for n in 0..140 {
                for value in [false, true] {
                    let mut b = BitBuilder::new(start);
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
        let mut b = BitBuilder::new(0);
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
        let mut b = BitBuilder::new(0);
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
            let mut b = BitBuilder::new(0);
            b.append_n(len, true);
            let byte = len / 8;
            let data = b.as_slice_mut();
            assert!(data.len() >= byte + 8, "{len}");
            data[byte..byte + 8].copy_from_slice(&0xAAAA_AAAA_AAAA_AAAAu64.to_le_bytes());
        }
    }

    #[test]
    fn finish_returns_the_written_bytes_and_bits() {
        let mut b = BitBuilder::new(0);
        b.append_n(3, true);
        b.append_n(4, false);
        let (bytes, bits) = b.finish();
        assert_eq!(bits, 7);
        assert_eq!(bytes, [0b0000_0111]);
        assert!(BitBuilder::new(0).finish().0.is_empty());
        let mut b = BitBuilder::new(0);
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
        let mut b = BitBuilder::new(0);
        b.append_n(11, true);
        assert!(b.try_reserve(usize::MAX).is_err());
        assert_eq!(reference(&b), [true; 11]);
        assert_eq!(b.len(), 11);
    }

    #[test]
    fn random_operations_match_a_bit_vector() {
        let mut rng = StdRng::seed_from_u64(21);
        let mut b = BitBuilder::new(0);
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
                let mut b = BitBuilder::new(3);
                b.append_n(3, true);
                b.append_bitmap(&source, offset, len);
                let got = reference(&b);
                assert_eq!(&got[..3], [true; 3]);
                for i in 0..len {
                    assert_eq!(got[3 + i], crate::bit::get_bit(&source, offset + i));
                }
            }
        }
        assert!(BitBuilder::new(0).try_append_bitmap(&[0], 8, 1).is_err());
    }

    #[test]
    fn append_words_covers_unaligned_starts_and_boundaries() {
        let words = [0xF0E1_D2C3_B4A5_9687u64, 0x1357_9BDF_2468_ACE0];
        assert!(BitBuilder::new(0).try_append_words(&words, 129).is_err());
        for prefix in [0usize, 1, 7, 63, 64, 65] {
            for bit_len in [0usize, 1, 63, 64, 65, 128] {
                let mut b = BitBuilder::new(0);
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

    #[test]
    fn counted_append_tracks_exact_ones_masks_high_bits_and_rolls_back() {
        for prefix in [0usize, 1, 7, 8, 63, 64, 65] {
            let mut b = BitBuilder::new(prefix);
            b.append_n(prefix, true);
            assert_eq!(b.known_ones(), Some(prefix));

            // Error rollback keeps prefix, length, headroom, and verified ones.
            let err = b.try_append_counted(128, |w| {
                w.push(u64::MAX, 5);
                w.push_word(0xAAAA_5555_1234_5678);
                Err::<(), _>(IrError::invalid("abort counted append"))
            });
            assert!(err.is_err());
            assert_eq!(b.len(), prefix);
            assert_eq!(b.known_ones(), Some(prefix));
            assert_eq!(reference(&b), vec![true; prefix]);

            // Unwind rollback restores identical state.
            let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _: Result<()> = b.try_append_counted(64, |w| {
                    w.push_ones(13);
                    panic!("unwind counted append");
                });
            }));
            assert!(unwound.is_err());
            assert_eq!(b.len(), prefix);
            assert_eq!(b.known_ones(), Some(prefix));
            assert_eq!(reference(&b), vec![true; prefix]);

            // Mix push (with dirty high bits), push_ones, push_zeros, fill, copy_bits,
            // writing strictly fewer bits than max_bits.
            let src = [0b1011_0010u8, 0b0101_1101, 0xF0, 0x0F];
            let (written, added_ones) = b
                .try_append_counted(256, |w| -> Result<(usize, usize)> {
                    w.push(u64::MAX, 3); // high bits must be masked off -> 3 ones
                    w.push_zeros(4);
                    w.push_ones(11);
                    w.push(0xFFFF_FFFF_FFFF_FF00 | 0b10101, 5); // only low 5 bits: 3 ones
                    w.fill(true, 67);
                    w.fill(false, 65);
                    let copied = w.copy_bits(&src, 3, 21);
                    assert_eq!(copied, count_set_bits(&src, 3, 21));
                    Ok((w.written(), w.ones()))
                })
                .unwrap();

            assert_eq!(written, 3 + 4 + 11 + 5 + 67 + 65 + 21);
            assert_eq!(b.len(), prefix + written);
            assert_eq!(b.known_ones(), Some(prefix + added_ones));
            let mask = b.as_mask();
            assert_eq!(mask.known_valid_count(), Some(prefix + added_ones));
            assert_eq!(
                count_set_bits(mask.bytes(), mask.offset(), mask.len()),
                prefix + added_ones
            );

            // Appending a verified mask preserves verified count on the target.
            let mut target = BitBuilder::new(0);
            target.append_n(5, false);
            target.append_mask(mask);
            assert_eq!(target.len(), 5 + prefix + written);
            assert_eq!(target.known_ones(), Some(prefix + added_ones));
            let finished = target.finish_bit_buf();
            assert_eq!(finished.known_set_count(), Some(prefix + added_ones));
        }
    }

    #[test]
    fn writer_overflow_is_rejected_at_commit_and_uncounted_appends_drop_the_count() {
        for prefix in [0usize, 3, 64] {
            let mut b = BitBuilder::new(prefix);
            b.append_n(prefix, true);

            // Pushing past the reserved bound panics at the commit and rolls
            // back to the prefix with clean headroom.
            for max_bits in [0usize, 1, 10] {
                let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    b.append_counted(max_bits, |w| {
                        w.push(0, 0);
                        w.push_ones(max_bits.min(64));
                        w.push_ones(1);
                    });
                }));
                assert!(unwound.is_err());
                assert_eq!(b.len(), prefix);
                assert_eq!(b.known_ones(), Some(prefix));
                assert_eq!(reference(&b), vec![true; prefix]);
                let bytes = bytes_for_bits(prefix);
                assert_eq!(&b.clone().as_slice_mut()[bytes..], &[0; HEADROOM]);
            }

            // An empty uncounted append keeps the verified count.
            b.append_uncounted(0, |w| w.push(u64::MAX, 0));
            assert_eq!(b.known_ones(), Some(prefix));

            let written = b.append_uncounted(70, |w| {
                w.push(0b1011, 4);
                w.push_word(u64::MAX);
                w.written()
            });
            assert_eq!(written, 68);
            assert_eq!(b.len(), prefix + 68);
            assert_eq!(b.known_ones(), None);
            let mut expected = vec![true; prefix];
            expected.extend([true, true, false, true]);
            expected.extend([true; 64]);
            assert_eq!(reference(&b), expected);
        }
    }

    #[test]
    fn validity_try_from_raw_matching_reuses_count_and_handles_copies() {
        let raw = RawBuf::from_vec(vec![0b1011_0100u8, 0b0000_1101]);
        let full = BitSlice::try_new(raw.as_bytes(), 0, 12).unwrap();
        let sub = full.window(2, 9).unwrap().verify();
        let expected_nulls = sub.null_count();

        // Matching raw buffer + offset reuses verified count without rescanning.
        let v_same = crate::Validity::try_from_raw_matching(raw.clone(), 2, sub)
            .unwrap()
            .unwrap();
        assert_eq!(
            v_same.known_null_count().map(usize::from),
            Some(expected_nulls)
        );
        assert_eq!(v_same.mask().offset(), 2);
        assert_eq!(v_same.mask().len(), 9);

        // Distinct allocation with identical bytes still produces exact count.
        let copied = RawBuf::from_vec(raw.as_bytes().to_vec());
        let v_copy = crate::Validity::try_from_raw_matching(copied, 2, sub)
            .unwrap()
            .unwrap();
        assert_eq!(v_copy.null_count(), expected_nulls);

        // Distinct allocation with all-valid bytes normalizes to None even when `sub` had nulls.
        let all_valid = RawBuf::from_vec(vec![0xffu8, 0xff]);
        assert!(
            crate::Validity::try_from_raw_matching(all_valid, 2, sub)
                .unwrap()
                .is_none()
        );
    }
}
