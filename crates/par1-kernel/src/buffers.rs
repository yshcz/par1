//! Growing the outputs of the decoders without panicking or aborting, and the
//! appending of byte array values to offsets and values that the PLAIN
//! decoder and the dictionary gathers share.

use std::mem::MaybeUninit;

use par1_format::errors::{ParquetError, Result};
use par1_ir::{Offset, Pod};

/// Alignment of the erased scalar unit chosen for `width` bytes.
#[inline(always)]
pub(crate) const fn erased_unit_align(width: usize) -> usize {
    match width {
        1 => align_of::<u8>(),
        2 => align_of::<u16>(),
        4 => align_of::<u32>(),
        8 => align_of::<u64>(),
        12 => align_of::<[u8; 12]>(),
        16 => align_of::<u128>(),
        32 => align_of::<[u128; 2]>(),
        _ => usize::MAX,
    }
}

/// Whether `T` satisfies the alignment of its erased scalar unit.
#[inline(always)]
pub(crate) const fn is_erased_aligned<T>() -> bool {
    align_of::<T>() >= erased_unit_align(size_of::<T>())
}

/// Returns `true` when `T`'s byte width matches one of the width-erased
/// scalar kernels (`1, 2, 4, 8, 12, 16, 32` bytes).
#[inline(always)]
pub(crate) const fn is_erased_width<T: Pod>() -> bool {
    matches!(size_of::<T>(), 1 | 2 | 4 | 8 | 12 | 16 | 32)
}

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
#[expect(unsafe_code)]
unsafe fn put<const N: usize>(dst: *mut u8, at: usize, block: &[u8; N]) -> u128 {
    // SAFETY: [caller] as the caller guarantees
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
#[expect(unsafe_code)]
unsafe fn copy_value(value: &[u8], dst: *mut u8) -> u128 {
    let len = value.len();
    // The first and the last `N` bytes, which together cover a value of
    // `N..=2 * N` bytes: each write ends at most at `dst + len`
    match len {
        16..=32 => {
            if let (Some(head), Some(tail)) = (value.first_chunk::<16>(), value.last_chunk::<16>())
            {
                // SAFETY: [caller] as the caller guarantees, and above
                return unsafe { put(dst, 0, head) | put(dst, len - 16, tail) };
            }
        }
        33..=64 => {
            if let (Some(head), Some(tail)) = (value.first_chunk::<32>(), value.last_chunk::<32>())
            {
                // SAFETY: [caller] as the caller guarantees, and above
                return unsafe { put(dst, 0, head) | put(dst, len - 32, tail) };
            }
        }
        65..=96 => {
            if let (Some(head), Some(tail)) = (value.first_chunk::<64>(), value.last_chunk::<32>())
            {
                // SAFETY: [caller] as the caller guarantees, and above
                return unsafe { put(dst, 0, head) | put(dst, len - 32, tail) };
            }
        }
        97..=128 => {
            if let (Some(head), Some(tail)) = (value.first_chunk::<64>(), value.last_chunk::<64>())
            {
                // SAFETY: [caller] as the caller guarantees, and above
                return unsafe { put(dst, 0, head) | put(dst, len - 64, tail) };
            }
        }
        _ => {}
    }
    // SAFETY: [caller] as the caller guarantees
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
#[expect(unsafe_code)]
pub(crate) fn append_prefixed(
    values: &mut Vec<u8>,
    from: usize,
    p: usize,
    suffix: &[u8],
) -> Result<()> {
    let len = values.len();
    if from.checked_add(p).is_none_or(|end| end > len) {
        return Err(ParquetError::general_fmt(format_args!(
            "prefix of {p} bytes at {from} past the {len} bytes of values"
        )));
    }
    let total = p
        .checked_add(suffix.len())
        .ok_or_else(|| alloc_error(format_args!("{p} + {} bytes", suffix.len())))?;
    reserve(values, total)?;
    let base = values.as_mut_ptr();
    // SAFETY: [local] `from + p <= len`, checked above, so the prefix is within the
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

/// Appends `src` to `values` using [`copy_any`] to avoid library `memcpy` calls
/// on short byte strings; on an error `values` is unchanged.
#[inline(always)]
#[expect(unsafe_code)]
pub(crate) fn append_inline(values: &mut Vec<u8>, src: &[u8]) -> Result<()> {
    let slen = src.len();
    if slen == 0 {
        return Ok(());
    }
    let dlen = values.len();
    reserve(values, slen)?;
    // SAFETY: [local] `reserve` ensured room for `slen` bytes past `dlen`, and `src` cannot alias `values`.
    unsafe {
        copy_any(src, values.as_mut_ptr().add(dlen));
        values.set_len(dlen + slen);
    }
    Ok(())
}

/// Appends `prefix`, then `suffix`, to `values`, as [`append_prefixed`]
/// does; on an error `values` is unchanged.
#[inline(never)]
#[expect(unsafe_code)]
pub(crate) fn append_two(values: &mut Vec<u8>, prefix: &[u8], suffix: &[u8]) -> Result<()> {
    let len = values.len();
    let total = prefix
        .len()
        .checked_add(suffix.len())
        .ok_or_else(|| alloc_error(format_args!("{} + {} bytes", prefix.len(), suffix.len())))?;
    reserve(values, total)?;
    let base = values.as_mut_ptr();
    // SAFETY: [local] the reserve made room for the `total` bytes written from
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
#[expect(unsafe_code)]
unsafe fn copy_any(value: &[u8], dst: *mut u8) {
    let len = value.len();
    if len >= 16 {
        // SAFETY: [caller] as the caller guarantees
        unsafe { copy_value(value, dst) };
        return;
    }
    if let (Some(head), Some(tail)) = (value.first_chunk::<8>(), value.last_chunk::<8>()) {
        // SAFETY: [caller] as the caller guarantees: both moves end at `dst + len`
        // at most
        unsafe {
            dst.cast::<[u8; 8]>().write_unaligned(*head);
            dst.add(len - 8).cast::<[u8; 8]>().write_unaligned(*tail);
        }
        return;
    }
    if let (Some(head), Some(tail)) = (value.first_chunk::<4>(), value.last_chunk::<4>()) {
        // SAFETY: [caller] both 4-byte writes stay within `dst[..len]`.
        unsafe {
            dst.cast::<[u8; 4]>().write_unaligned(*head);
            dst.add(len - 4).cast::<[u8; 4]>().write_unaligned(*tail);
        }
        return;
    }
    for (i, &b) in value.iter().enumerate() {
        // SAFETY: [caller] as the caller guarantees, `i < len`
        unsafe { dst.add(i).write(b) };
    }
}

#[cold]
fn alloc_error(what: std::fmt::Arguments<'_>) -> ParquetError {
    ParquetError::general_fmt(format_args!("cannot allocate {what}"))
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

/// Cursor tracking an initialized prefix `buf[..len]` inside an uninitialized
/// slice so callers can fill spare capacity without writing `unsafe`.
pub(crate) struct InitCursor<'a, T> {
    buf: &'a mut [MaybeUninit<T>],
    len: usize,
}

impl<'a, T> InitCursor<'a, T> {
    /// Creates an empty cursor backed by `buf`.
    #[inline(always)]
    pub(crate) fn new(buf: &'a mut [MaybeUninit<T>]) -> Self {
        Self { buf, len: 0 }
    }

    /// Number of elements initialized from the start of the backing slice.
    #[inline(always)]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// Number of uninitialized slots remaining in the backing slice.
    #[inline(always)]
    pub(crate) fn remaining_len(&self) -> usize {
        self.buf.len() - self.len
    }

    /// Appends `value`, panicking if the backing slice is full.
    #[inline(always)]
    pub(crate) fn push(&mut self, value: T) {
        self.buf[self.len].write(value);
        self.len += 1;
    }

    /// Appends `value` if room remains, returning `true` when written.
    #[inline(always)]
    pub(crate) fn try_push(&mut self, value: T) -> bool {
        let Some(slot) = self.buf.get_mut(self.len) else {
            return false;
        };
        slot.write(value);
        self.len += 1;
        true
    }

    /// Appends `n` elements produced by calling `f(0..n)` when room remains.
    #[inline(always)]
    pub(crate) fn try_write_n(&mut self, n: usize, mut f: impl FnMut(usize) -> T) -> bool {
        let Some(end) = self.len.checked_add(n) else {
            return false;
        };
        let Some(slots) = self.buf.get_mut(self.len..end) else {
            return false;
        };
        for (i, slot) in slots.iter_mut().enumerate() {
            slot.write(f(i));
        }
        self.len = end;
        true
    }

    /// Appends up to `count` elements yielded by `f`, stopping early when `f`
    /// returns `Ok(None)`. Returns `true` if all `count` slots were written.
    #[inline(always)]
    pub(crate) fn try_fill_some<E>(
        &mut self,
        count: usize,
        mut f: impl FnMut() -> std::result::Result<Option<T>, E>,
    ) -> std::result::Result<bool, E>
    where
        T: Copy,
    {
        let end = self.len + count;
        for (wrote, slot) in self.buf[self.len..end].iter_mut().enumerate() {
            let Some(v) = f()? else {
                self.len += wrote;
                return Ok(false);
            };
            slot.write(v);
        }
        self.len = end;
        Ok(true)
    }

    /// Appends `count` elements produced by `f`.
    #[inline(always)]
    pub(crate) fn try_fill<E>(
        &mut self,
        count: usize,
        mut f: impl FnMut() -> std::result::Result<T, E>,
    ) -> std::result::Result<(), E>
    where
        T: Copy,
    {
        let end = self.len + count;
        for slot in &mut self.buf[self.len..end] {
            slot.write(f()?);
        }
        self.len = end;
        Ok(())
    }

    /// Appends `N` elements produced by calling `f(0..N)`.
    #[inline(always)]
    pub(crate) fn write_array_with<const N: usize>(&mut self, mut f: impl FnMut(usize) -> T) {
        let end = self.len + N;
        for (i, slot) in self.buf[self.len..end].iter_mut().enumerate() {
            slot.write(f(i));
        }
        self.len = end;
    }

    /// Copies `src` into `dst` with a single unaligned write, avoiding
    /// `array::map(MaybeUninit::new)` which can inhibit inlining for larger `N`.
    #[inline(always)]
    #[expect(unsafe_code)]
    fn copy_init_array<const N: usize>(dst: &mut [MaybeUninit<T>], src: &[T; N])
    where
        T: Copy,
    {
        assert_eq!(dst.len(), N);
        // SAFETY: [local] `dst` is uniquely borrowed for `N` writable slots and disjoint from `src`.
        unsafe { dst.as_mut_ptr().cast::<[T; N]>().write_unaligned(*src) };
    }

    /// Copies the fixed-size array `src` into the cursor.
    #[inline(always)]
    pub(crate) fn write_array<const N: usize>(&mut self, src: &[T; N])
    where
        T: Copy,
    {
        let end = self.len + N;
        Self::copy_init_array(&mut self.buf[self.len..end], src);
        self.len = end;
    }

    /// Copies all elements of `src`, transformed by `f`, into the cursor.
    #[inline(always)]
    pub(crate) fn write_map<S: Copy>(&mut self, src: &[S], mut f: impl FnMut(S) -> T) {
        let end = self.len + src.len();
        for (d, &s) in self.buf[self.len..end].iter_mut().zip(src) {
            d.write(f(s));
        }
        self.len = end;
    }

    /// Appends `count` copies of `value` into the cursor.
    #[inline(always)]
    #[expect(unsafe_code)]
    pub(crate) fn write_fill(&mut self, count: usize, value: T)
    where
        T: Copy,
    {
        assert!(count <= self.buf.len() - self.len);
        // SAFETY: [local] at least `count` writable slots remain starting at `self.len`.
        let slot =
            unsafe { std::slice::from_raw_parts_mut(self.buf.as_mut_ptr().add(self.len), count) };
        slot.fill(MaybeUninit::new(value));
        self.len += count;
    }

    /// Unpacks `count` bit-packed elements from `slice` starting at `offset`
    /// into the cursor, returning their maximum when `MAX` is set.
    #[inline(always)]
    #[expect(unsafe_code)]
    pub(crate) fn unpack_lane<const MAX: bool>(
        &mut self,
        bit_width: u8,
        slice: crate::bitpack::BitPackedSlice<'_>,
        offset: usize,
        count: usize,
    ) -> u32
    where
        T: crate::bitpack::Lane,
    {
        assert!(count <= self.buf.len() - self.len);
        // SAFETY: [local] at least `count` writable slots remain starting at `self.len`.
        let slot =
            unsafe { std::slice::from_raw_parts_mut(self.buf.as_mut_ptr().add(self.len), count) };
        let max = T::unpack_stream_uninit::<MAX>(bit_width, slice, offset, slot);
        self.len += count;
        max
    }

    /// Appends `count` fixed-size arrays produced by `f(0..count)` with a
    /// single entry bounds check and register-local write pointer.
    #[inline(always)]
    #[expect(unsafe_code)]
    pub(crate) fn write_arrays_with<const N: usize>(
        &mut self,
        count: usize,
        mut f: impl FnMut(usize) -> [T; N],
    ) where
        T: Copy,
    {
        let end = self.len + count * N;
        let mut dst = self.buf[self.len..end].as_mut_ptr().cast::<[T; N]>();
        for i in 0..count {
            // SAFETY: [local] `self.buf[self.len..end]` holds `count` writable `[T; N]` slots.
            unsafe {
                dst.write_unaligned(f(i));
                dst = dst.add(1);
            }
        }
        self.len = end;
    }

    /// Copies all elements of `src` into the cursor.
    #[inline(always)]
    #[expect(unsafe_code)]
    pub(crate) fn write_slice(&mut self, src: &[T])
    where
        T: Copy,
    {
        let end = self.len + src.len();
        let dst = self.buf[self.len..end].as_mut_ptr().cast::<T>();
        // SAFETY: [local] `self.buf[self.len..end]` has length `src.len()` and cannot alias `src`.
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len()) };
        self.len = end;
    }

    /// Writes `N` elements from `src` (requiring `N` bytes/slots of slack) and
    /// advances the initialized prefix by `advance <= N`.
    #[inline(always)]
    #[expect(unsafe_code)]
    pub(crate) fn write_padded<const N: usize>(&mut self, src: &[T; N], advance: usize)
    where
        T: Copy,
    {
        assert!(advance <= N && self.buf.len() - self.len >= N);
        // SAFETY: [local] at least `N` writable slots remain at `self.len`, disjoint from `src`.
        unsafe {
            self.buf
                .as_mut_ptr()
                .add(self.len)
                .cast::<[T; N]>()
                .write_unaligned(*src);
        }
        self.len += advance;
    }

    /// Overwrites an already-initialized slot `index < self.len()`.
    #[inline(always)]
    pub(crate) fn set_init(&mut self, index: usize, value: T) {
        assert!(index < self.len);
        self.buf[index].write(value);
    }

    /// Returns the initialized prefix as a shared slice.
    #[inline(always)]
    #[expect(unsafe_code)]
    pub(crate) fn as_slice(&self) -> &[T] {
        // SAFETY: [invariant] slots `0..self.len` were initialized through this cursor.
        unsafe { std::slice::from_raw_parts(self.buf.as_ptr().cast::<T>(), self.len) }
    }
}

impl InitCursor<'_, u8> {
    /// Maps each element of `src` to a `Pod` value `O` and appends its raw
    /// bytes using unaligned stores after a single entry bounds check.
    #[inline(always)]
    #[expect(unsafe_code)]
    pub(crate) fn write_map_pod<S: Copy, O: Pod>(&mut self, src: &[S], mut f: impl FnMut(S) -> O) {
        let bytes = src
            .len()
            .checked_mul(size_of::<O>())
            .expect("the mapped values fit a buffer");
        assert!(self.buf.len() - self.len >= bytes);
        // SAFETY: [local] `bytes` writable bytes remain at `self.len`.
        let mut dst = unsafe { self.buf.as_mut_ptr().add(self.len).cast::<O>() };
        for &item in src {
            // SAFETY: [local] `dst` advances strictly within `bytes` reserved bytes, and `O: Pod` has no uninit padding.
            unsafe {
                dst.write_unaligned(f(item));
                dst = dst.add(1);
            }
        }
        self.len += bytes;
    }

    /// Packs each 8-byte chunk through `f` into the low `W` (`1..=8`) bytes of
    /// an overlapping 8-byte little-endian store after a single entry bounds check.
    #[inline(always)]
    #[expect(unsafe_code)]
    pub(crate) fn write_packed_groups<const W: usize>(
        &mut self,
        chunks: &[[u8; 8]],
        mut f: impl FnMut([u8; 8]) -> u64,
    ) {
        const { assert!(W >= 1 && W <= 8) };
        if chunks.is_empty() {
            return;
        }
        let bytes = chunks.len() * W;
        assert!(self.buf.len() - self.len >= bytes - W + 8);
        // SAFETY: [local] entry assert reserves `bytes - W + 8` writable bytes starting at `self.len`,
        // covering the final overlapping 8-byte store and leaving `bytes` contiguous bytes initialized.
        unsafe {
            let mut dst = self.buf.as_mut_ptr().add(self.len).cast::<u8>();
            for &chunk in chunks {
                dst.cast::<u64>().write_unaligned(f(chunk).to_le());
                dst = dst.add(W);
            }
        }
        self.len += bytes;
    }
}

/// Fallible filler passed to [`try_extend_with_filler`] so implementations can
/// carry `#[inline(always)]` on stable Rust without outlining a closure body.
pub(crate) trait InitFiller<T, R, E> {
    fn fill(self, cursor: &mut InitCursor<'_, T>) -> std::result::Result<R, E>;
}

/// Reserves `reserve_cap` spare slots in `vec`, initializes a prefix via
/// `filler`, and commits the written count. On error, `vec` stays unchanged.
#[inline(always)]
#[expect(unsafe_code)]
pub(crate) fn try_extend_with_filler<T, R, E>(
    vec: &mut Vec<T>,
    reserve_cap: usize,
    filler: impl InitFiller<T, R, E>,
) -> std::result::Result<R, E>
where
    E: From<ParquetError>,
{
    reserve(vec, reserve_cap)?;
    let base = vec.len();
    let mut cursor = InitCursor::new(&mut vec.spare_capacity_mut()[..reserve_cap]);
    let out = filler.fill(&mut cursor)?;
    let written = cursor.len();
    // SAFETY: [invariant] `InitCursor` only advances `len` after initializing slots `0..written`.
    unsafe { vec.set_len(base + written) };
    Ok(out)
}

/// Reserves `reserve_cap` spare slots in `vec`, lets `f` initialize a prefix
/// via [`InitCursor`], and commits the written count. On error, `vec` is left
/// at its original length.
#[inline(always)]
#[expect(unsafe_code)]
pub(crate) fn try_extend_with<T, R, E>(
    vec: &mut Vec<T>,
    reserve_cap: usize,
    f: impl FnOnce(&mut InitCursor<'_, T>) -> std::result::Result<R, E>,
) -> std::result::Result<R, E>
where
    E: From<ParquetError>,
{
    reserve(vec, reserve_cap)?;
    let base = vec.len();
    let mut cursor = InitCursor::new(&mut vec.spare_capacity_mut()[..reserve_cap]);
    let out = f(&mut cursor)?;
    let written = cursor.len();
    // SAFETY: [invariant] `InitCursor` only advances `len` after initializing slots `0..written`.
    unsafe { vec.set_len(base + written) };
    Ok(out)
}

/// Reserves `count` spare slots of `T: Pod` in `vec`, exposes their exact
/// `count * size_of::<T>()` raw bytes through an [`InitCursor`], asserts that
/// every byte was initialized, and commits `count` elements on `Ok`.
#[inline(always)]
#[expect(unsafe_code)]
pub(crate) fn try_extend_pod_bytes<T: Pod, R>(
    vec: &mut Vec<T>,
    count: usize,
    f: impl FnOnce(&mut InitCursor<'_, u8>) -> Result<R>,
) -> Result<R> {
    let byte_len = count
        .checked_mul(size_of::<T>())
        .ok_or_else(|| alloc_error(format_args!("{count} values of {} bytes", size_of::<T>())))?;
    reserve(vec, count)?;
    let base = vec.len();
    let ptr = vec
        .spare_capacity_mut()
        .as_mut_ptr()
        .cast::<MaybeUninit<u8>>();
    // SAFETY: [local] `reserve(vec, count)` provides `byte_len` contiguous writable bytes.
    let bytes = unsafe { std::slice::from_raw_parts_mut(ptr, byte_len) };
    let mut cursor = InitCursor::new(bytes);
    let out = f(&mut cursor)?;
    assert_eq!(cursor.len(), byte_len, "incomplete Pod byte initialization");
    // SAFETY: [invariant] `InitCursor` initialized all `byte_len` bytes, valid for `T: Pod`.
    unsafe { vec.set_len(base + count) };
    Ok(out)
}

/// Reserves `reserve_cap` spare slots in `vec`, lets `f` initialize a prefix
/// via [`InitCursor`], and commits the written count.
#[inline(always)]
#[expect(unsafe_code)]
pub(crate) fn extend_with<T, R>(
    vec: &mut Vec<T>,
    reserve_cap: usize,
    f: impl FnOnce(&mut InitCursor<'_, T>) -> R,
) -> R {
    vec.reserve(reserve_cap);
    let base = vec.len();
    let mut cursor = InitCursor::new(&mut vec.spare_capacity_mut()[..reserve_cap]);
    let out = f(&mut cursor);
    let written = cursor.len();
    // SAFETY: [invariant] `InitCursor` only advances `len` after initializing slots `0..written`.
    unsafe { vec.set_len(base + written) };
    out
}

/// Whether a test can expect [`reserve`] to fail for a size that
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
#[expect(unsafe_code)]
pub(crate) unsafe fn as_uninit<T>(s: &mut [T]) -> &mut [MaybeUninit<T>] {
    // SAFETY: [caller] `MaybeUninit<T>` has the layout of `T`, and the caller writes
    // only initialized values
    unsafe { &mut *(std::ptr::from_mut(s) as *mut [MaybeUninit<T>]) }
}

/// The largest offset `O` holds.
fn max_offset<O: Offset>() -> usize {
    if O::IS_LARGE {
        usize::try_from(i64::MAX).unwrap_or(usize::MAX)
    } else {
        i32::MAX as usize
    }
}

/// The number of value bytes that may follow `base` bytes in an array of
/// offsets `O`, at most `max_bytes`.
pub(crate) fn offset_room<O: Offset>(base: usize, max_bytes: usize) -> usize {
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
pub(crate) struct ByteOut<'a, O: Offset> {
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
#[expect(unsafe_code)]
fn grow_values(values: &mut Vec<u8>, keep: usize, len: usize) -> Result<()> {
    // SAFETY: [invariant] the `keep` bytes are initialized, and within the capacity;
    // they are kept by a reallocation as part of the length
    unsafe { values.set_len(keep) };
    reserve(values, len.saturating_add(SLACK))
}

/// Grows `offsets`, whose first `len` offsets are initialized, by one.
#[cold]
#[inline(never)]
#[expect(unsafe_code)]
fn grow_offsets<O>(offsets: &mut Vec<O>, len: usize) -> Result<()> {
    // SAFETY: [invariant] as in `grow_values`
    unsafe { offsets.set_len(len) };
    reserve(offsets, 1)
}

impl<'a, O: Offset> ByteOut<'a, O> {
    /// Starts appending values of at most `max_bytes` bytes in all to
    /// `offsets`, which ends with `values.len()` or is empty and then gets
    /// that offset first, reserving for `n` of them.
    #[inline(always)]
    #[expect(unsafe_code)]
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
            // SAFETY: [invariant] `base` is the length of `values`, within its capacity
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
    #[expect(unsafe_code)]
    pub(crate) fn push(&mut self, src: &[u8], len: usize) -> Result<bool> {
        if len > self.fast - self.used {
            if len > self.room - self.used {
                return Ok(false);
            }
            grow_values(self.values, self.base + self.used, len)?;
            // SAFETY: [invariant] `base` is within the capacity of `values`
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

        // SAFETY: [invariant] `dst + fast + SLACK` is within the capacity of `values`,
        // and `used + len <= fast` (or the growth above made it so), so a
        // copy of `len` bytes, or of up to `SLACK` bytes more, writes within
        // it
        let dst = unsafe { self.dst.add(self.used) };
        let seen = match (src.first_chunk::<16>(), src.first_chunk::<64>()) {
            // SAFETY: [invariant] `dst` has at least `16 <= SLACK` writable bytes remaining.
            (Some(block), _) if len <= 16 => unsafe { put(dst, 0, block) },
            // One move of 64 bytes for any length up to 64: lengths that vary
            // there take no branch on a size class
            // SAFETY: [invariant] `dst` has at least `64 <= SLACK` writable bytes remaining.
            (_, Some(block)) if len <= 64 => unsafe { put(dst, 0, block) },
            _ => {
                let value = src.get(..len).ok_or_else(|| past_source(len))?;
                // SAFETY: [invariant] `dst` has at least `len` writable bytes remaining.
                unsafe { copy_value(value, dst) }
            }
        };
        self.seen |= fold(seen);

        self.used += len;
        // SAFETY: [invariant] `len < cap`, checked above, and `off` points to the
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
    #[expect(unsafe_code)]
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
            // SAFETY: [local] `j * stride + max(w, 16) <= src.len()`, checked above;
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
    #[expect(unsafe_code)]
    fn set_lens(&mut self) {
        // SAFETY: [invariant] the `used` bytes after `base` and the `len` offsets are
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
    #[expect(unsafe_code)]
    pub(crate) fn appended(&mut self) -> (usize, &[u8], &[O]) {
        self.set_lens();
        // Refresh cached raw pointers after updating vector lengths, then
        // derive the returned shared slices from them so any subsequent push
        // through `self.dst` and `self.off` keeps valid provenance.
        // SAFETY: [invariant] `self.base + self.used <= self.values.capacity()` with
        // `self.used` initialized bytes starting at `self.base`, and
        // `self.first < self.len <= self.cap` with `self.len` initialized
        // offsets starting at `self.off`.
        unsafe {
            self.dst = self.values.as_mut_ptr().add(self.base);
            self.off = self.offsets.as_mut_ptr();
            let values = std::slice::from_raw_parts(self.dst, self.used);
            let starts =
                std::slice::from_raw_parts(self.off.add(self.first), self.len - 1 - self.first);
            (self.base, values, starts)
        }
    }

    /// Keeps the values appended, and returns their number.
    #[inline(always)]
    pub(crate) fn finish(mut self) -> usize {
        self.set_lens();
        self.done = true;
        self.len()
    }
}

impl<O: Offset> Drop for ByteOut<'_, O> {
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
        Some(last) if last != base => ParquetError::invalid_input_fmt(format_args!(
            "offsets end at {:?}, not at the {base} bytes of values",
            Some(last)
        )),
        _ => ParquetError::invalid_input_fmt(format_args!(
            "{base} bytes of values overflow {}-bit offsets",
            8 * size_of::<O>()
        )),
    }
}

#[cold]
fn past_source(len: usize) -> ParquetError {
    ParquetError::general_fmt(format_args!("value of {len} bytes past its source"))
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
                    #[expect(unsafe_code)]
                    unsafe {
                        copy_value(&src[..len], dst.as_mut_ptr().add(shift));
                    }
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
            assert_eq!(out.appended().2, [2, 22]);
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
