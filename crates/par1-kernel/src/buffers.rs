//! Growing the outputs of the decoders without panicking or aborting, and the
//! appending of byte array values to offsets and values that the PLAIN
//! decoder and the dictionary gathers share.

use std::mem::MaybeUninit;

use arrow_array::OffsetSizeTrait;
use arrow_buffer::{BooleanBufferBuilder, MutableBuffer};
use par1_format::errors::{ParquetError, Result};

/// Bytes past the values that [`ByteOut`] keeps reserved and may write, to
/// copy a value of up to 64 bytes in one move of 16 or 64.
const SLACK: usize = 64;

/// Writes the `N` bytes of `block` at `dst + at`, and returns them folded
/// into 16 by `|`, as [`copy_value`] does.
///
/// # Safety
///
/// `dst + at` is writable for `N` bytes.
#[inline(always)]
unsafe fn put<const N: usize>(dst: *mut u8, at: usize, block: &[u8; N]) -> u128 {
    // SAFETY: as the caller guarantees
    unsafe { dst.add(at).cast::<[u8; N]>().write_unaligned(*block) };
    block
        .as_chunks::<16>()
        .0
        .iter()
        .fold(0, |acc, c| acc | u128::from_le_bytes(*c))
}

/// Copies `value` to `dst`: from 16 to 128 bytes in two moves of 16, 32 or
/// 64 bytes, its head and its tail, which may overlap, rather than with a
/// call to `memcpy`, which costs more than the copy of a value this short.
/// Each move ends within the `value.len()` bytes of `dst`. The size classes
/// keep the bytes stored close to the length of the value, as the stores
/// bound these copies more than the loads: a shape chosen by measurement,
/// which a change of the classes should be measured against.
///
/// Returns the bytes it moved folded into 16 by `|`, for an ASCII check
/// that needs no pass of its own (a byte of 128 or more sets a high bit of
/// a byte of the result exactly if the value has one), and which costs
/// nothing to a caller that drops it.
///
/// # Safety
///
/// `dst` is writable for `value.len()` bytes and does not overlap `value`.
#[inline(always)]
unsafe fn copy_value(value: &[u8], dst: *mut u8) -> u128 {
    let len = value.len();
    // The first and the last `N` bytes, which together cover a value of
    // `N..=2 * N` bytes: each write ends at most at `dst + len`
    match len {
        16..=32 => {
            if let (Some(head), Some(tail)) = (value.first_chunk::<16>(), value.last_chunk::<16>())
            {
                // SAFETY: as the caller guarantees, and above
                return unsafe { put(dst, 0, head) | put(dst, len - 16, tail) };
            }
        }
        33..=64 => {
            if let (Some(head), Some(tail)) = (value.first_chunk::<32>(), value.last_chunk::<32>())
            {
                // SAFETY: as the caller guarantees, and above
                return unsafe { put(dst, 0, head) | put(dst, len - 32, tail) };
            }
        }
        65..=96 => {
            if let (Some(head), Some(tail)) = (value.first_chunk::<64>(), value.last_chunk::<32>())
            {
                // SAFETY: as the caller guarantees, and above
                return unsafe { put(dst, 0, head) | put(dst, len - 32, tail) };
            }
        }
        97..=128 => {
            if let (Some(head), Some(tail)) = (value.first_chunk::<64>(), value.last_chunk::<64>())
            {
                // SAFETY: as the caller guarantees, and above
                return unsafe { put(dst, 0, head) | put(dst, len - 64, tail) };
            }
        }
        _ => {}
    }
    // SAFETY: as the caller guarantees
    unsafe { std::ptr::copy_nonoverlapping(value.as_ptr(), dst, len) };
    match value.is_ascii() {
        true => 0,
        false => 0x80,
    }
}

/// Appends the `p` bytes of `values` from `from`, then `suffix`, to
/// `values`: a value that shares a prefix with one before it. Copies with
/// [`copy_any`] rather than two calls to `memcpy`, which cost more than the
/// copies of values this short: both copies must stay inline.
///
/// Fails if those `p` bytes are not all in `values`, or the allocation
/// fails; then `values` is unchanged.
#[inline(always)]
pub(crate) fn append_prefixed(
    values: &mut Vec<u8>,
    from: usize,
    p: usize,
    suffix: &[u8],
) -> Result<()> {
    let len = values.len();
    if from.checked_add(p).is_none_or(|end| end > len) {
        return Err(ParquetError::General(format!(
            "prefix of {p} bytes at {from} past the {len} bytes of values"
        )));
    }
    let total = p
        .checked_add(suffix.len())
        .ok_or_else(|| alloc_error(format_args!("{p} + {} bytes", suffix.len())))?;
    reserve(values, total)?;
    let base = values.as_mut_ptr();
    // SAFETY: `from + p <= len`, checked above, so the prefix is within the
    // initialized bytes and before `len`, where the copies write: they do
    // not overlap it, nor `suffix`, borrowed apart from `values`. The
    // reserve made room for the `total` bytes written from `len`, which are
    // then all initialized
    unsafe {
        copy_any(std::slice::from_raw_parts(base.add(from), p), base.add(len));
        copy_any(suffix, base.add(len + p));
        values.set_len(len + total);
    }
    Ok(())
}

/// Appends `prefix`, then `suffix`, to `values`, as [`append_prefixed`]
/// does; on an error `values` is unchanged.
#[inline(always)]
pub(crate) fn append_two(values: &mut Vec<u8>, prefix: &[u8], suffix: &[u8]) -> Result<()> {
    let len = values.len();
    let total = prefix
        .len()
        .checked_add(suffix.len())
        .ok_or_else(|| alloc_error(format_args!("{} + {} bytes", prefix.len(), suffix.len())))?;
    reserve(values, total)?;
    let base = values.as_mut_ptr();
    // SAFETY: the reserve made room for the `total` bytes written from
    // `len`, which are then all initialized; `prefix` and `suffix` are
    // borrowed apart from `values`, so the copies do not overlap them
    unsafe {
        copy_any(prefix, base.add(len));
        copy_any(suffix, base.add(len + prefix.len()));
        values.set_len(len + total);
    }
    Ok(())
}

/// [`copy_value`], with values below 16 bytes in two moves of 4 or 8
/// bytes (a byte at a time below 4) too. Kept apart from [`copy_value`],
/// which [`ByteOut::push`] calls only for values past 16 bytes: arms for
/// shorter values ahead of its own slowed those copies when measured.
///
/// # Safety
///
/// As [`copy_value`].
#[inline(always)]
unsafe fn copy_any(value: &[u8], dst: *mut u8) {
    let len = value.len();
    if len >= 16 {
        // SAFETY: as the caller guarantees
        unsafe { copy_value(value, dst) };
        return;
    }
    if let (Some(head), Some(tail)) = (value.first_chunk::<8>(), value.last_chunk::<8>()) {
        // SAFETY: as the caller guarantees: both moves end at `dst + len`
        // at most
        unsafe {
            dst.cast::<[u8; 8]>().write_unaligned(*head);
            dst.add(len - 8).cast::<[u8; 8]>().write_unaligned(*tail);
        }
        return;
    }
    if let (Some(head), Some(tail)) = (value.first_chunk::<4>(), value.last_chunk::<4>()) {
        // SAFETY: as above
        unsafe {
            dst.cast::<[u8; 4]>().write_unaligned(*head);
            dst.add(len - 4).cast::<[u8; 4]>().write_unaligned(*tail);
        }
        return;
    }
    for (i, &b) in value.iter().enumerate() {
        // SAFETY: as the caller guarantees, `i < len`
        unsafe { dst.add(i).write(b) };
    }
}

#[cold]
fn alloc_error(what: std::fmt::Arguments<'_>) -> ParquetError {
    ParquetError::General(format!("cannot allocate {what}"))
}

/// Reserves room for `additional` more elements in `v`, or returns an error
/// if the size overflows or the allocation fails.
#[inline]
pub(crate) fn reserve<T>(v: &mut Vec<T>, additional: usize) -> Result<()> {
    if v.capacity() - v.len() >= additional {
        return Ok(());
    }
    v.try_reserve(additional)
        .map_err(|e| alloc_error(format_args!("{additional} values: {e}")))
}

/// [`reserve`] for `additional` more bits in `b`.
pub(crate) fn reserve_bits(b: &mut BooleanBufferBuilder, additional: usize) -> Result<()> {
    let need = b
        .len()
        .checked_add(additional)
        .ok_or_else(|| alloc_error(format_args!("{additional} more bits")))?;
    if need <= b.capacity() {
        return Ok(());
    }

    // The builder has no fallible reserve: take its buffer out, grow that,
    // and put it back
    let len = b.len();
    let buffer = std::mem::replace(b, BooleanBufferBuilder::new(0))
        .build()
        .into_inner();
    let mut buffer = buffer
        .into_mutable()
        .unwrap_or_else(|shared| MutableBuffer::from(shared.as_slice().to_vec()));
    let r = buffer.try_reserve(need.div_ceil(8) - buffer.len());
    *b = BooleanBufferBuilder::new_from_buffer(buffer, len);
    r.map_err(|e| alloc_error(format_args!("{additional} more bits: {e}")))
}

/// Whether a test can expect [`reserve`] and [`reserve_bits`] to fail for a size that
/// fits `isize::MAX` bytes but no memory. Natively the allocator refuses it; Miri stops
/// with "resource exhaustion" instead. Sizes past `isize::MAX` fail before allocating,
/// under Miri too.
#[cfg(test)]
pub(crate) const HUGE_RESERVATIONS_FAIL: bool = !cfg!(miri);

/// `s` as a slice of possibly uninitialized elements, for a writer.
///
/// # Safety
///
/// Nothing writes an uninitialized value through the result.
#[inline(always)]
pub(crate) unsafe fn as_uninit<T>(s: &mut [T]) -> &mut [MaybeUninit<T>] {
    // SAFETY: `MaybeUninit<T>` has the layout of `T`, and the caller writes
    // only initialized values
    unsafe { &mut *(std::ptr::from_mut(s) as *mut [MaybeUninit<T>]) }
}

/// The largest offset `O` holds.
fn max_offset<O: OffsetSizeTrait>() -> usize {
    if O::IS_LARGE {
        usize::try_from(i64::MAX).unwrap_or(usize::MAX)
    } else {
        i32::MAX as usize
    }
}

/// The number of value bytes that may follow `base` bytes in an array of
/// offsets `O`, at most `max_bytes`.
pub(crate) fn offset_room<O: OffsetSizeTrait>(base: usize, max_bytes: usize) -> usize {
    max_offset::<O>().saturating_sub(base).min(max_bytes)
}

/// Byte array values being appended to an offsets buffer and a values buffer.
///
/// Dropping it without [`Self::finish`] restores both buffers to their
/// lengths on entry, so that every early return of an error leaves them as
/// they were.
///
/// The state that [`Self::push`] changes is kept in its own fields, with
/// raw pointers into the buffers, rather than in the `Vec`s, and its slow
/// paths take the `Vec`s alone: then nothing takes the address of a
/// `ByteOut`, its fields stay in registers, and no store of a value's bytes
/// (which may alias anything) makes them be read again from memory.
pub(crate) struct ByteOut<'a, O: OffsetSizeTrait> {
    offsets: &'a mut Vec<O>,
    values: &'a mut Vec<u8>,
    /// `offsets.len()` on entry, and the position of the start offset of the
    /// first value appended.
    had: usize,
    first: usize,
    /// `values.len()` on entry.
    base: usize,
    /// The bytes that may be appended in all, and those appended.
    room: usize,
    used: usize,
    /// The bytes that may be appended without growing `values`:
    /// `min(room, capacity - base - SLACK)`, at least `used`.
    fast: usize,
    /// `values.as_mut_ptr() + base`, until `values` grows.
    dst: *mut u8,
    /// The offsets written, past the length of `offsets` (which is set when
    /// done) from `had`, and its pointer and capacity until it grows.
    len: usize,
    off: *mut O,
    cap: usize,
    /// The bytes that the copies of the values read, folded by `|`: they
    /// cover every value, and may be past one too.
    seen: u64,
    done: bool,
}

/// The bytes of `x` folded into 8 by `|`: one register, where the 16 of an
/// ASCII check across a loop take two.
#[inline(always)]
fn fold(x: u128) -> u64 {
    x as u64 | (x >> 64) as u64
}

/// Grows `values`, whose first `keep` bytes are initialized, to have room
/// for `len` bytes and [`SLACK`] after them.
#[cold]
#[inline(never)]
fn grow_values(values: &mut Vec<u8>, keep: usize, len: usize) -> Result<()> {
    // SAFETY: the `keep` bytes are initialized, and within the capacity;
    // they are kept by a reallocation as part of the length
    unsafe { values.set_len(keep) };
    reserve(values, len.saturating_add(SLACK))
}

/// Grows `offsets`, whose first `len` offsets are initialized, by one.
#[cold]
#[inline(never)]
fn grow_offsets<O>(offsets: &mut Vec<O>, len: usize) -> Result<()> {
    // SAFETY: as in `grow_values`
    unsafe { offsets.set_len(len) };
    reserve(offsets, 1)
}

impl<'a, O: OffsetSizeTrait> ByteOut<'a, O> {
    /// Starts appending values of at most `max_bytes` bytes in all to
    /// `offsets`, which ends with `values.len()` or is empty and then gets
    /// that offset first, reserving for `n` of them.
    #[inline(always)]
    pub(crate) fn new(
        offsets: &'a mut Vec<O>,
        values: &'a mut Vec<u8>,
        n: usize,
        max_bytes: usize,
    ) -> Result<Self> {
        let base = values.len();
        if offsets.last().is_some_and(|o| o.as_usize() != base) || base > max_offset::<O>() {
            return Err(stale_offsets::<O>(
                offsets.last().map(|o| o.as_usize()),
                base,
            ));
        }

        let had = offsets.len();
        // The first offset only for an empty `offsets`: a batch that holds
        // its first offset and reserved its rows has room for them
        reserve(offsets, n.saturating_add(usize::from(had == 0)))?;
        reserve(values, SLACK)?;
        if had == 0 {
            offsets.push(O::usize_as(base));
        }

        let room = offset_room::<O>(base, max_bytes);
        let fast = room.min((values.capacity() - base).saturating_sub(SLACK));
        Ok(Self {
            first: offsets.len() - 1,
            len: offsets.len(),
            off: offsets.as_mut_ptr(),
            cap: offsets.capacity(),
            // SAFETY: `base` is the length of `values`, within its capacity
            dst: unsafe { values.as_mut_ptr().add(base) },
            offsets,
            values,
            had,
            base,
            room,
            used: 0,
            fast,
            seen: 0,
            done: false,
        })
    }

    /// Appends the first `len` bytes of `src` as a value, or returns `false`
    /// if they do not fit the room left.
    ///
    /// Bytes of `src` after the value make the copy of a short one cheaper.
    #[inline(always)]
    pub(crate) fn push(&mut self, src: &[u8], len: usize) -> Result<bool> {
        if len > self.fast - self.used {
            if len > self.room - self.used {
                return Ok(false);
            }
            grow_values(self.values, self.base + self.used, len)?;
            // SAFETY: `base` is within the capacity of `values`
            self.dst = unsafe { self.values.as_mut_ptr().add(self.base) };
            self.fast = self
                .room
                .min((self.values.capacity() - self.base).saturating_sub(SLACK));
        }
        if self.len == self.cap {
            grow_offsets(self.offsets, self.len)?;
            self.off = self.offsets.as_mut_ptr();
            self.cap = self.offsets.capacity();
        }

        // SAFETY: `dst + fast + SLACK` is within the capacity of `values`,
        // and `used + len <= fast` (or the growth above made it so), so a
        // copy of `len` bytes, or of up to `SLACK` bytes more, writes within
        // it
        let dst = unsafe { self.dst.add(self.used) };
        let seen = match (src.first_chunk::<16>(), src.first_chunk::<64>()) {
            // SAFETY: as above
            (Some(block), _) if len <= 16 => unsafe { put(dst, 0, block) },
            // One move of 64 bytes for any length up to 64: lengths that vary
            // there take no branch on a size class
            // SAFETY: as above
            (_, Some(block)) if len <= 64 => unsafe { put(dst, 0, block) },
            _ => {
                let value = src.get(..len).ok_or_else(|| past_source(len))?;
                // SAFETY: as above
                unsafe { copy_value(value, dst) }
            }
        };
        self.seen |= fold(seen);

        self.used += len;
        // SAFETY: `len < cap`, checked above, and `off` points to the
        // `cap` offsets of `offsets`
        unsafe {
            self.off
                .add(self.len)
                .write(O::usize_as(self.base + self.used))
        };
        self.len += 1;
        Ok(true)
    }

    /// Appends `k` values of `w` bytes, value `j` the bytes of `src` from
    /// `j * stride`, if they fit without growing either buffer and `src`
    /// has 16 bytes past the last; returns whether it did. The values may
    /// be at most `stride` apart, at least `w`.
    #[inline(always)]
    pub(crate) fn push_strided(&mut self, src: &[u8], k: usize, w: usize, stride: usize) -> bool {
        debug_assert!(stride >= w);
        let fits = k.checked_mul(w).is_some_and(|b| b <= self.fast - self.used)
            && k <= self.cap - self.len
            && k.checked_mul(stride)
                .and_then(|b| b.checked_add(w.max(16)))
                .is_some_and(|end| end <= src.len());
        if !fits || k == 0 {
            return false;
        }
        let mut seen = 0u128;
        for j in 0..k {
            // SAFETY: `j * stride + max(w, 16) <= src.len()`, checked above;
            // `dst` is writable for the `k * w <= fast - used` bytes after
            // `used`, and 16 more (`SLACK`), so each copy of `w` bytes, or 16
            // if `w <= 16`, writes within the capacity
            unsafe {
                let from = src.as_ptr().add(j * stride);
                let dst = self.dst.add(self.used);
                seen |= if w <= 16 {
                    let block = from.cast::<[u8; 16]>().read_unaligned();
                    dst.cast::<[u8; 16]>().write_unaligned(block);
                    u128::from_le_bytes(block)
                } else {
                    copy_value(std::slice::from_raw_parts(from, w), dst)
                };
                self.used += w;
                // `len + j < cap`, checked above
                self.off
                    .add(self.len)
                    .write(O::usize_as(self.base + self.used));
                self.len += 1;
            }
        }
        self.seen |= fold(seen);
        true
    }

    /// Sets the lengths of both buffers to what was appended.
    #[inline(always)]
    fn set_lens(&mut self) {
        // SAFETY: the `used` bytes after `base` and the `len` offsets are
        // initialized, and within the capacities
        unsafe {
            self.values.set_len(self.base + self.used);
            self.offsets.set_len(self.len);
        }
    }

    /// The number of values appended.
    pub(crate) fn len(&self) -> usize {
        self.len - 1 - self.first
    }

    /// Whether the values appended are ASCII, as far as their copies tell:
    /// `false` may be for bytes read past a value.
    #[inline(always)]
    pub(crate) fn surely_ascii(&self) -> bool {
        self.seen & u64::from_ne_bytes([0x80; 8]) == 0
    }

    /// The length of the values buffer on entry, the bytes of the values
    /// appended, and the offsets of their starts.
    pub(crate) fn appended(&mut self) -> (usize, &[u8], &[O]) {
        self.set_lens();
        let starts = &self.offsets[self.first..self.len - 1];
        (self.base, &self.values[self.base..], starts)
    }

    /// Keeps the values appended, and returns their number.
    #[inline(always)]
    pub(crate) fn finish(mut self) -> usize {
        self.set_lens();
        self.done = true;
        self.len()
    }
}

impl<O: OffsetSizeTrait> Drop for ByteOut<'_, O> {
    #[inline(always)]
    fn drop(&mut self) {
        if !self.done {
            // The lengths are at least those on entry
            self.offsets.truncate(self.had);
            self.values.truncate(self.base);
        }
    }
}

#[cold]
fn stale_offsets<O>(last: Option<usize>, base: usize) -> ParquetError {
    match last {
        Some(last) if last != base => ParquetError::InvalidInput(format!(
            "offsets end at {:?}, not at the {base} bytes of values",
            Some(last)
        )),
        _ => ParquetError::InvalidInput(format!(
            "{base} bytes of values overflow {}-bit offsets",
            8 * size_of::<O>()
        )),
    }
}

#[cold]
fn past_source(len: usize) -> ParquetError {
    ParquetError::General(format!("value of {len} bytes past its source"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_sizes::lengths;

    /// [`lengths`] of `range`, under Miri with the edges of the arms of
    /// [`copy_any`] and [`copy_value`] that are not next to a power of two.
    fn copy_lengths(range: std::ops::RangeInclusive<usize>) -> Vec<usize> {
        let mut lens = lengths(range);
        if cfg!(miri) {
            lens.extend([4, 96, 97]);
        }
        lens
    }

    #[test]
    fn prefixed_values_append_every_length() {
        let source: Vec<u8> = (0..=255).collect();
        for p in copy_lengths(0..=140) {
            for s in [
                0, 1, 2, 3, 4, 7, 8, 15, 16, 17, 33, 64, 65, 97, 128, 129, 200,
            ] {
                let suffix = &source[50..50 + s];
                // From within: a value of `p + 3` bytes at 5, after junk
                let mut values: Vec<u8> = (0..5).chain(100..100 + p as u8 + 3).collect();
                append_prefixed(&mut values, 5, p, suffix).unwrap();
                let mut want: Vec<u8> = (0..5).chain(100..100 + p as u8 + 3).collect();
                want.extend_from_within(5..5 + p);
                want.extend_from_slice(suffix);
                assert_eq!(values, want, "{p} {s}");
                // From outside
                let mut values = vec![9u8; 3];
                append_two(&mut values, &source[7..7 + p], suffix).unwrap();
                let mut want = vec![9u8; 3];
                want.extend_from_slice(&source[7..7 + p]);
                want.extend_from_slice(suffix);
                assert_eq!(values, want, "{p} {s}");
            }
        }
        // A prefix past the values is an error, and changes nothing
        let mut values = vec![1u8, 2, 3];
        assert!(append_prefixed(&mut values, 2, 2, b"x").is_err());
        assert!(append_prefixed(&mut values, usize::MAX, 2, b"x").is_err());
        assert_eq!(values, [1, 2, 3]);
    }

    #[test]
    fn bits_reserve_keeps_the_bits() {
        let mut b = BooleanBufferBuilder::new(0);
        b.append_slice(&[true, false, true]);
        reserve_bits(&mut b, 1000).unwrap();
        assert!(b.capacity() >= 1003);
        assert_eq!(b.len(), 3);
        b.append(true);
        assert_eq!(
            b.finish().iter().collect::<Vec<_>>(),
            [true, false, true, true]
        );
        // Bits in 2^61 and 2^60 bytes
        if HUGE_RESERVATIONS_FAIL {
            assert!(reserve_bits(&mut b, usize::MAX).is_err());
            assert!(reserve_bits(&mut b, usize::MAX / 2).is_err());
        }
        assert!(b.is_empty());
        assert!(reserve(&mut Vec::<u64>::new(), usize::MAX / 4).is_err());
    }

    #[test]
    fn offset_rooms() {
        let max = i32::MAX as usize;
        assert_eq!(offset_room::<i32>(max - 23, usize::MAX), 23);
        assert_eq!(offset_room::<i32>(max - 23, 5), 5);
        assert_eq!(offset_room::<i32>(max + 1, usize::MAX), 0);
        assert_eq!(offset_room::<i64>(max, 7), 7);
        assert_eq!(offset_room::<i64>(0, usize::MAX), i64::MAX as usize);
    }

    /// Values of every length up to past the longest copied in 16-byte
    /// moves, with and without bytes after them in their source, land whole
    /// and alone, at every alignment.
    #[test]
    fn values_of_every_length_are_copied_exactly() {
        let source: Vec<u8> = (0..400u32).map(|i| (i * 7 + 3) as u8).collect();
        let lens = copy_lengths(0..=200);
        for &len in &lens {
            for shift in [0, 1, 7, 15] {
                // At the end of the source, then with bytes after it
                for src in [&source[source.len() - len..], &source[shift..]] {
                    let mut dst = vec![0xAAu8; len + 48];
                    // SAFETY: `dst` has room for `len` bytes after `shift`
                    unsafe { copy_value(&src[..len], dst.as_mut_ptr().add(shift)) };
                    assert_eq!(dst[shift..shift + len], src[..len], "{len} at {shift}");
                    assert!(dst[..shift].iter().all(|&b| b == 0xAA));
                    assert!(dst[shift + len..].iter().all(|&b| b == 0xAA), "{len}");
                }
            }
        }
        let (mut offsets, mut values) = (Vec::<i64>::new(), Vec::new());
        let mut out = ByteOut::new(&mut offsets, &mut values, 300, usize::MAX).unwrap();
        for &len in &lens {
            assert!(out.push(&source[source.len() - len..], len).unwrap());
            assert!(out.push(&source[len..], len).unwrap());
        }
        out.finish();
        let mut want = Vec::new();
        for &len in &lens {
            want.extend_from_slice(&source[source.len() - len..]);
            want.extend_from_slice(&source[len..2 * len]);
        }
        assert_eq!(values, want);
        // 403 natively
        assert_eq!(offsets.len(), 2 * lens.len() + 1);
        assert_eq!(*offsets.last().unwrap() as usize, want.len());
    }

    #[test]
    fn byte_out_limits_and_restores() {
        let (mut offsets, mut values) = (vec![0i32, 2], vec![1u8, 2]);
        {
            let mut out = ByteOut::new(&mut offsets, &mut values, 3, 40).unwrap();
            assert!(out.push(&[7; 30], 20).unwrap());
            assert!(out.push(&[8; 5], 5).unwrap());
            assert!(!out.push(&[9; 16], 16).unwrap());
            assert!(out.push(&[9; 15], 15).unwrap());
            assert_eq!(out.appended().2, [2, 22, 27]);
            assert_eq!(out.finish(), 3);
        }
        assert_eq!(offsets, [0, 2, 22, 27, 42]);
        assert_eq!(values.len(), 42);
        assert_eq!(values[22..27], [8; 5]);

        {
            let mut out = ByteOut::new(&mut offsets, &mut values, 1, usize::MAX).unwrap();
            assert!(out.push(&vec![3; 100_000], 100_000).unwrap());
            assert!(out.push(&[3; 4], 5).is_err());
        }
        assert_eq!(offsets.len(), 5);
        assert_eq!(values.len(), 42);

        // More values than reserved for grow the offsets as they come; an
        // error after them restores both buffers
        {
            let mut out = ByteOut::new(&mut offsets, &mut values, 0, usize::MAX).unwrap();
            for i in 0..1000 {
                assert!(out.push(&[i as u8; 3], i % 4).unwrap());
            }
            assert_eq!(out.len(), 1000);
            assert!(out.push(&[1; 2], 3).is_err());
        }
        assert_eq!(offsets, [0, 2, 22, 27, 42]);
        assert_eq!(values.len(), 42);
        {
            let mut out = ByteOut::new(&mut offsets, &mut values, 1, usize::MAX).unwrap();
            for i in 0..1000 {
                assert!(out.push(&[i as u8; 3], i % 4).unwrap());
            }
            assert_eq!(out.finish(), 1000);
        }
        assert_eq!(offsets.len(), 1005);
        let mut at = 42;
        for (i, w) in offsets[4..].windows(2).enumerate() {
            assert_eq!(w, [at, at + (i % 4) as i32]);
            assert!(
                values[w[0] as usize..w[1] as usize]
                    .iter()
                    .all(|&b| b == i as u8)
            );
            at = w[1];
        }
        assert_eq!(values.len(), at as usize);

        let mut stale = vec![0i64, 5];
        assert!(ByteOut::new(&mut stale, &mut values, 1, 0).is_err());
        let mut empty: Vec<i32> = Vec::new();
        drop(ByteOut::new(&mut empty, &mut values, 1, 0).unwrap());
        assert!(empty.is_empty());
    }
}
