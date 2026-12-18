//! Checked allocation helpers and initialization cursors for growing decoder
//! outputs without panicking or aborting.

mod alloc;
mod cursor;

use par1_ir::Offset;
use std::convert::Infallible;

use par1_format::errors::{ParquetError, Result};
use par1_ir::Pod;

#[cfg(test)]
pub(crate) use alloc::HUGE_RESERVATIONS_FAIL;
pub(crate) use alloc::{
    alloc_error, is_erased_width, max_offset, offset_room, past_source, reserve, stale_offsets,
};
pub(crate) use cursor::{InitCursor, overwrite_slice};

impl<T> InitCursor<'_, T> {
    /// Appends `value` if room remains, returning `true` when written.
    #[inline(always)]
    pub(crate) fn try_push(&mut self, value: T) -> bool {
        if self.remaining_len() == 0 {
            return false;
        }
        self.push(value);
        true
    }

    /// Appends `n` elements produced by calling `f(0..n)` when room remains.
    #[inline(always)]
    pub(crate) fn try_write_n(&mut self, n: usize, f: impl FnMut(usize) -> T) -> bool {
        if n > self.remaining_len() {
            return false;
        }
        self.write_with(n, f);
        true
    }

    /// Copies the fixed-size array `src` into the cursor.
    #[inline(always)]
    pub(crate) fn write_array<const N: usize>(&mut self, src: &[T; N])
    where
        T: Copy,
    {
        self.write_slice(src);
    }

    /// Maps each element of `src` through `f` into a `[T; N]` array and appends
    /// them with a single entry bounds check and register-local write pointer.
    #[inline(always)]
    pub(crate) fn write_map_arrays<S, const N: usize>(
        &mut self,
        src: &[S],
        mut f: impl FnMut(&S) -> [T; N],
    ) where
        T: Copy,
    {
        self.write_arrays_with(src.len(), |i| f(&src[i]));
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
        let full = self.try_fill_some(count, || f().map(Some))?;
        debug_assert!(full);
        Ok(())
    }

    /// Appends `N` elements produced by calling `f(0..N)`.
    #[inline(always)]
    pub(crate) fn write_array_with<const N: usize>(&mut self, f: impl FnMut(usize) -> T) {
        self.write_with(N, f);
    }
}

/// Reserves `reserve_cap` spare slots in `vec`, lets `f` initialize a prefix
/// via [`InitCursor`], and commits the written count. On error, `vec` is left
/// at its original length.
#[inline(always)]
pub(crate) fn try_extend_with<T, R, E>(
    vec: &mut Vec<T>,
    reserve_cap: usize,
    f: impl FnOnce(&mut InitCursor<'_, T>) -> std::result::Result<R, E>,
) -> std::result::Result<R, E>
where
    E: From<ParquetError>,
{
    reserve(vec, reserve_cap)?;
    cursor::commit_spare(vec, Some(reserve_cap), f)
}

/// Reserves `count` spare slots of `T: Pod` in `vec`, exposes their exact
/// `count * size_of::<T>()` raw bytes through an [`InitCursor`], asserts that
/// every byte was initialized, and commits `count` elements on `Ok`.
#[inline(always)]
pub(crate) fn try_extend_pod_bytes<T: Pod, R>(
    vec: &mut Vec<T>,
    count: usize,
    f: impl FnOnce(&mut InitCursor<'_, u8>) -> Result<R>,
) -> Result<R> {
    try_extend_with(vec, count, |cursor| {
        let out = cursor.as_pod_bytes_cursor(f)?;
        assert_eq!(cursor.len(), count, "incomplete Pod byte initialization");
        Ok(out)
    })
}

/// Reserves `reserve_cap` spare slots in `vec`, lets `f` initialize a prefix
/// via [`InitCursor`] covering full spare capacity (including slack beyond
/// `reserve_cap`), and commits the written count. On error, `vec` stays unchanged.
#[inline(always)]
pub(crate) fn try_extend_spare<T, R, E>(
    vec: &mut Vec<T>,
    reserve_cap: usize,
    f: impl FnOnce(&mut InitCursor<'_, T>) -> std::result::Result<R, E>,
) -> std::result::Result<R, E>
where
    E: From<ParquetError>,
{
    reserve(vec, reserve_cap)?;
    cursor::commit_spare(vec, None, f)
}

/// Reserves `reserve_cap` spare slots in `vec`, lets `f` initialize a prefix
/// via [`InitCursor`] covering full spare capacity (including slack beyond
/// `reserve_cap`), and commits the written count.
#[inline(always)]
pub(crate) fn extend_spare<T, R>(
    vec: &mut Vec<T>,
    reserve_cap: usize,
    f: impl FnOnce(&mut InitCursor<'_, T>) -> R,
) -> R {
    vec.reserve(reserve_cap);
    match cursor::commit_spare(vec, None, |c| Ok::<_, Infallible>(f(c))) {
        Ok(out) => out,
    }
}

/// Reserves `reserve_cap` spare slots in `vec`, lets `f` initialize a prefix
/// via [`InitCursor`], and commits the written count.
#[inline(always)]
pub(crate) fn extend_with<T, R>(
    vec: &mut Vec<T>,
    reserve_cap: usize,
    f: impl FnOnce(&mut InitCursor<'_, T>) -> R,
) -> R {
    vec.reserve(reserve_cap);
    match cursor::commit_spare(vec, Some(reserve_cap), |c| Ok::<_, Infallible>(f(c))) {
        Ok(out) => out,
    }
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

#[cfg(test)]
mod tests {
    use super::*;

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
    fn write_while_and_tail_mut_commit_exact_prefix() {
        let mut out = vec![7u32];
        extend_with(&mut out, 8, |cursor| {
            let n = cursor.write_while(8, |i| (i < 5).then_some((i as u32) * 10));
            assert_eq!(n, 5);
            for slot in cursor.tail_mut(3) {
                *slot += 1;
            }
        });
        assert_eq!(out, [7, 0, 10, 21, 31, 41]);
    }

    #[test]
    fn write_array_pairs_and_try_write_groups8() {
        let mut out = vec![10i64];
        extend_with(&mut out, 16, |cursor| {
            cursor
                .try_write_groups8::<i64, ()>(1, |_| Ok(1), |&base, i| base + i as i64)
                .unwrap();
            cursor.write_array_pairs_with::<4>(1, |_| ([9, 10, 11, 12], [13, 14, 15, 16]));
        });
        assert_eq!(
            out,
            [10, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
        );

        let mut rollback = vec![99i64];
        let res: Result<(), ParquetError> = try_extend_with(&mut rollback, 16, |cursor| {
            cursor
                .try_write_groups8::<i64, &'static str>(
                    2,
                    |g| if g == 0 { Ok(1) } else { Err("stop") },
                    |&base, i| base + i as i64,
                )
                .map_err(|_| ParquetError::general("stop"))
        });
        assert!(res.is_err());
        assert_eq!(rollback, [99]);
    }

    #[test]
    fn write_fill_fast_covers_every_width_and_short_length() {
        for len in 0..=36 {
            let mut v2 = vec![9u16];
            extend_with(&mut v2, len, |c| c.write_fill_fast(len, 0x1234));
            assert_eq!(v2.len(), 1 + len);
            assert!(v2[1..].iter().all(|&x| x == 0x1234));

            let mut v4 = vec![9u32];
            extend_with(&mut v4, len, |c| c.write_fill_fast(len, 0x1234_5678));
            assert_eq!(v4.len(), 1 + len);
            assert!(v4[1..].iter().all(|&x| x == 0x1234_5678));

            let mut v8 = vec![9u64];
            extend_with(&mut v8, len, |c| {
                c.write_fill_fast(len, 0x0102_0304_0506_0708)
            });
            assert_eq!(v8.len(), 1 + len);
            assert!(v8[1..].iter().all(|&x| x == 0x0102_0304_0506_0708));

            let mut v16 = vec![9u128];
            extend_with(&mut v16, len, |c| {
                c.write_fill_fast(len, 0x1122_3344_5566_7788_99aa_bbcc_ddee_ff00)
            });
            assert_eq!(v16.len(), 1 + len);
            assert!(
                v16[1..]
                    .iter()
                    .all(|&x| x == 0x1122_3344_5566_7788_99aa_bbcc_ddee_ff00)
            );

            let mut v1 = vec![9u8];
            extend_with(&mut v1, len, |c| c.write_fill_fast(len, 0xAB));
            assert_eq!(v1.len(), 1 + len);
            assert!(v1[1..].iter().all(|&x| x == 0xAB));
        }
    }

    #[test]
    fn write_bit_select8_try_write_window_and_as_pod_cursor() {
        let mut out = vec![0i32];
        try_extend_with(&mut out, 16, |cursor| {
            cursor.try_write_window(16, |sub| {
                sub.as_pod_cursor::<u32, _>(|u| {
                    let bytes = [0b1010_0101u8, 0b0101_1010u8];
                    u.write_bit_select8(2, 10, 20, |g| bytes[g]);
                });
                Ok::<(), ParquetError>(())
            })
        })
        .unwrap();
        assert_eq!(
            out,
            [
                0, 20, 10, 20, 10, 10, 20, 10, 20, 10, 20, 10, 20, 20, 10, 20, 10
            ]
        );

        let mut rollback = vec![5i32];
        let err: Result<()> = try_extend_with(&mut rollback, 4, |cursor| {
            cursor.try_write_window(4, |sub| {
                sub.push(1);
                Err(ParquetError::general("abort"))
            })
        });
        assert!(err.is_err());
        assert_eq!(rollback, [5]);
    }
}
