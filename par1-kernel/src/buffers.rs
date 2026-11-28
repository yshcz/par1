//! Growing the outputs of the decoders without panicking or aborting, and the
//! appending of byte array values to offsets and values that the PLAIN
//! decoder and the dictionary gathers share.

use std::mem::MaybeUninit;

use arrow_array::OffsetSizeTrait;
use arrow_buffer::{BooleanBufferBuilder, MutableBuffer};
use par1_format::errors::{ParquetError, Result};

/// Bytes past the values that [`ByteOut`] keeps reserved and may write, to
/// copy a short value in one 16-byte move.
const SLACK: usize = 16;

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
    done: bool,
}

impl<'a, O: OffsetSizeTrait> ByteOut<'a, O> {
    /// Starts appending values of at most `max_bytes` bytes in all to
    /// `offsets`, which ends with `values.len()` or is empty and then gets
    /// that offset first, reserving for `n` of them.
    pub(crate) fn new(
        offsets: &'a mut Vec<O>,
        values: &'a mut Vec<u8>,
        n: usize,
        max_bytes: usize,
    ) -> Result<Self> {
        let base = values.len();
        if offsets.last().is_some_and(|o| o.as_usize() != base) {
            return Err(ParquetError::InvalidInput(format!(
                "offsets end at {:?}, not at the {base} bytes of values",
                offsets.last()
            )));
        }
        if base > max_offset::<O>() {
            return Err(ParquetError::InvalidInput(format!(
                "{base} bytes of values overflow {}-bit offsets",
                8 * size_of::<O>()
            )));
        }

        let had = offsets.len();
        reserve(offsets, n.saturating_add(1))?;
        reserve(values, SLACK)?;
        if had == 0 {
            offsets.push(O::usize_as(base));
        }

        let room = offset_room::<O>(base, max_bytes);
        let fast = room.min((values.capacity() - base).saturating_sub(SLACK));
        Ok(Self {
            first: offsets.len() - 1,
            offsets,
            values,
            had,
            base,
            room,
            used: 0,
            fast,
            done: false,
        })
    }

    /// Appends the first `len` bytes of `src` as a value, or returns `false`
    /// if they do not fit the room left.
    ///
    /// Bytes of `src` after the value make the copy of a short one cheaper.
    #[inline(always)]
    pub(crate) fn push(&mut self, src: &[u8], len: usize) -> Result<bool> {
        if len > self.fast - self.used && !self.grow(len)? {
            return Ok(false);
        }

        // SAFETY: `base + fast + SLACK` is within the capacity of `values`,
        // and `used + len <= fast` (or `grow` made it so), so the copy below
        // of `len` bytes, or 16 if `len <= 16`, writes within it
        let dst = unsafe { self.values.as_mut_ptr().add(self.base + self.used) };
        match src.first_chunk::<16>() {
            // SAFETY: as above
            Some(block) if len <= 16 => unsafe { dst.cast::<[u8; 16]>().write_unaligned(*block) },
            _ => {
                let value = src.get(..len).ok_or_else(|| {
                    ParquetError::General(format!("value of {len} bytes past its source"))
                })?;
                // SAFETY: as above
                unsafe { std::ptr::copy_nonoverlapping(value.as_ptr(), dst, len) };
            }
        }

        self.used += len;
        self.offsets.push(O::usize_as(self.base + self.used));
        Ok(true)
    }

    /// Makes room for a value of `len` bytes, or returns `false` if it does
    /// not fit the room left.
    #[cold]
    #[inline(never)]
    fn grow(&mut self, len: usize) -> Result<bool> {
        if len > self.room - self.used {
            return Ok(false);
        }

        // SAFETY: the `used` bytes after `base` are initialized, and within
        // the capacity; they are kept by a reallocation as part of the length
        unsafe { self.values.set_len(self.base + self.used) };
        reserve(self.values, len.saturating_add(SLACK))?;
        self.fast = self
            .room
            .min((self.values.capacity() - self.base).saturating_sub(SLACK));
        Ok(true)
    }

    /// The number of values appended.
    pub(crate) fn len(&self) -> usize {
        self.offsets.len() - 1 - self.first
    }

    /// The length of the values buffer on entry, the bytes of the values
    /// appended, and the offsets of their starts.
    pub(crate) fn appended(&mut self) -> (usize, &[u8], &[O]) {
        // SAFETY: as in `grow`
        unsafe { self.values.set_len(self.base + self.used) };
        let starts = &self.offsets[self.first..self.offsets.len() - 1];
        (self.base, &self.values[self.base..], starts)
    }

    /// Keeps the values appended, and returns their number.
    pub(crate) fn finish(mut self) -> usize {
        // SAFETY: as in `grow`
        unsafe { self.values.set_len(self.base + self.used) };
        self.done = true;
        self.len()
    }
}

impl<O: OffsetSizeTrait> Drop for ByteOut<'_, O> {
    fn drop(&mut self) {
        if !self.done {
            self.offsets.truncate(self.had);
            self.values.truncate(self.base);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        assert!(reserve_bits(&mut b, usize::MAX).is_err());
        assert!(reserve_bits(&mut b, usize::MAX / 2).is_err());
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

        let mut stale = vec![0i64, 5];
        assert!(ByteOut::new(&mut stale, &mut values, 1, 0).is_err());
        let mut empty: Vec<i32> = Vec::new();
        drop(ByteOut::new(&mut empty, &mut values, 1, 0).unwrap());
        assert!(empty.is_empty());
    }
}
