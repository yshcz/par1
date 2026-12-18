//! Spare-capacity initialization cursor ([`InitCursor`]) and checked `Vec`
//! extension / slice overwrite primitives.

use std::marker::PhantomData;
use std::mem::MaybeUninit;

use par1_ir::Pod;

use super::alloc::checked_window;

/// Cursor tracking an initialized prefix `buf[..len]` inside an uninitialized
/// slice so callers can fill spare capacity without writing `unsafe`.
///
/// Invariant in `'a` so scoped helpers (`extend_with`, `try_write_window`,
/// `as_pod_cursor`, etc.) cannot accept a coerced outer/static cursor via
/// `*cursor = ...`.
pub(crate) struct InitCursor<'a, T> {
    buf: &'a mut [MaybeUninit<T>],
    len: usize,
    _brand: PhantomData<fn(&'a ()) -> &'a ()>,
}

#[inline(always)]
fn try_run_sub<U, R, E>(
    buf: &mut [MaybeUninit<U>],
    f: impl FnOnce(&mut InitCursor<'_, U>) -> std::result::Result<R, E>,
) -> std::result::Result<(usize, R), E> {
    let (base_ptr, cap) = (buf.as_ptr(), buf.len());
    let mut sub = InitCursor::new(buf);
    let out = f(&mut sub)?;
    sub.assert_backing(base_ptr, cap);
    Ok((sub.len(), out))
}

/// Writes `count >= K` copies of `value` to `dst` in `K`-element unaligned
/// chunks with an overlapping final store.
///
/// # Safety
///
/// `dst` must be valid for writes of `count` unaligned `T` values, with
/// `count >= K`.
#[inline(always)]
#[expect(
    unsafe_code,
    reason = "chunked unaligned fill writes within caller-verified buffer"
)]
unsafe fn fill_chunks<T: Copy, const K: usize>(dst: *mut T, count: usize, value: T) {
    let chunk = [value; K];
    let mut i = 0;
    // SAFETY: [caller] `dst` is writable for `count >= K` unaligned `T` values.
    unsafe {
        while i + K < count {
            dst.add(i).cast::<[T; K]>().write_unaligned(chunk);
            i += K;
        }
        dst.add(count - K).cast::<[T; K]>().write_unaligned(chunk);
    }
}

impl<'a, T> InitCursor<'a, T> {
    /// Creates an empty cursor backed by `buf`.
    #[inline(always)]
    pub(crate) fn new(buf: &'a mut [MaybeUninit<T>]) -> Self {
        Self {
            buf,
            len: 0,
            _brand: PhantomData,
        }
    }

    #[inline(always)]
    fn assert_backing(&self, base_ptr: *const MaybeUninit<T>, cap: usize) {
        assert!(
            std::ptr::eq(self.buf.as_ptr(), base_ptr) && self.buf.len() == cap,
            "InitCursor backing mismatch"
        );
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

    /// Appends `count` copies of `value` via `slice::fill` (preserving `memset`).
    #[inline(always)]
    pub(crate) fn write_fill(&mut self, count: usize, value: T)
    where
        T: Copy,
    {
        let end = self.len + count;
        self.buf[self.len..end].fill(MaybeUninit::new(value));
        self.len = end;
    }

    /// Appends `count` elements produced by `f(0..count)` with a single bounds check.
    #[inline(always)]
    pub(crate) fn write_with(&mut self, count: usize, mut f: impl FnMut(usize) -> T) {
        let end = self.len + count;
        for (i, slot) in self.buf[self.len..end].iter_mut().enumerate() {
            slot.write(f(i));
        }
        self.len = end;
    }

    /// Copies all elements of `src`, transformed by `f`, into the cursor.
    #[inline(always)]
    pub(crate) fn write_map<S: Copy>(&mut self, src: &[S], mut f: impl FnMut(S) -> T) {
        let end = self.len + src.len();
        for (slot, &val) in self.buf[self.len..end].iter_mut().zip(src) {
            slot.write(f(val));
        }
        self.len = end;
    }

    /// Zips `a` and `b`, transforms each pair with `f`, and appends to the cursor.
    #[inline(always)]
    pub(crate) fn write_map_zip<A: Copy, B: Copy>(
        &mut self,
        a: &[A],
        b: &[B],
        mut f: impl FnMut(A, B) -> T,
    ) {
        let end = self.len + a.len().min(b.len());
        for (slot, (&x, &y)) in self.buf[self.len..end].iter_mut().zip(a.iter().zip(b)) {
            slot.write(f(x, y));
        }
        self.len = end;
    }

    /// Appends up to `max_count` elements produced by `f(i)` while `f(i)` returns `Some(v)`.
    #[inline(always)]
    #[expect(
        unsafe_code,
        reason = "pointer writes inside entry-checked MaybeUninit tail"
    )]
    pub(crate) fn write_while(
        &mut self,
        max_count: usize,
        mut f: impl FnMut(usize) -> Option<T>,
    ) -> usize {
        let start = self.len;
        assert!(max_count <= self.buf.len() - start, "write_while overflow");
        // SAFETY: [local] `start <= self.buf.len()` and `max_count <= self.buf.len() - start`.
        let dst = unsafe { self.buf.as_mut_ptr().add(start) };
        let mut i = 0usize;
        while i < max_count
            && let Some(v) = f(i)
        {
            // SAFETY: [local] `i < max_count <= self.buf.len() - start`.
            unsafe { dst.add(i).write(MaybeUninit::new(v)) };
            i += 1;
        }
        self.len = start + i;
        i
    }

    /// Mutably borrows the last `count` already-initialized elements of `self`.
    #[inline(always)]
    #[expect(
        unsafe_code,
        reason = "borrow initialized cursor tail as initialized slice"
    )]
    pub(crate) fn tail_mut(&mut self, count: usize) -> &mut [T] {
        assert!(count <= self.len, "tail_mut past initialized prefix");
        let start = self.len - count;
        // SAFETY: [invariant] slots `start..self.len` were initialized through this cursor.
        unsafe { std::slice::from_raw_parts_mut(self.buf.as_mut_ptr().add(start).cast(), count) }
    }

    /// Appends `count` copies of `value` with chunked stores and overlapping
    /// tail writes for 2-, 4-, 8-, and 16-byte elements so short RLE runs avoid
    /// per-element bounds checks, scalar tail loops, or `memset` overhead.
    #[inline(always)]
    #[expect(
        unsafe_code,
        reason = "chunked unaligned fill stores inside verified spare capacity"
    )]
    pub(crate) fn write_fill_fast(&mut self, count: usize, value: T)
    where
        T: Copy,
    {
        assert!(count <= self.buf.len() - self.len);
        if count == 0 {
            return;
        }
        // SAFETY: [local] `count` writable slots remain starting at `self.len`.
        let dst = unsafe { self.buf.as_mut_ptr().add(self.len).cast::<T>() };
        // SAFETY: [local] `dst` is writable for `count >= 1` unaligned `T` values.
        unsafe {
            match size_of::<T>() {
                2 if count >= 16 => fill_chunks::<T, 16>(dst, count, value),
                2 if count >= 8 => fill_chunks::<T, 8>(dst, count, value),
                4 if count >= 8 => fill_chunks::<T, 8>(dst, count, value),
                2 | 4 | 8 if count >= 4 => fill_chunks::<T, 4>(dst, count, value),
                16 if count >= 2 => fill_chunks::<T, 2>(dst, count, value),
                2 | 4 | 8 if count >= 2 => {
                    dst.write_unaligned(value);
                    dst.add(1).write_unaligned(value);
                    dst.add(count - 1).write_unaligned(value);
                }
                2 | 4 | 8 | 16 => dst.write_unaligned(value),
                _ => {
                    self.write_fill(count, value);
                    return;
                }
            }
        }
        self.len += count;
    }

    /// Reserves an exact `count`-slot local sub-cursor, runs `f(&mut sub)`,
    /// asserts every slot was initialized on `Ok`, and commits `self.len` once.
    /// Keeping `sub` local avoids escaping `self`'s cursor pointer across cold
    /// fallback calls inside `f`.
    #[inline(always)]
    pub(crate) fn try_write_window<E>(
        &mut self,
        count: usize,
        f: impl FnOnce(&mut InitCursor<'_, T>) -> std::result::Result<(), E>,
    ) -> std::result::Result<(), E> {
        let end = self.len.checked_add(count).expect("window overflow");
        let (written, ()) = try_run_sub(&mut self.buf[self.len..end], f)?;
        assert_eq!(written, count);
        self.len = end;
        Ok(())
    }

    /// Appends `count` fixed-size arrays produced by `f(0..count)` with a
    /// single entry bounds check and register-local write pointer.
    #[inline(always)]
    #[expect(
        unsafe_code,
        reason = "unaligned fixed-array stores inside entry-checked capacity"
    )]
    pub(crate) fn write_arrays_with<const N: usize>(
        &mut self,
        count: usize,
        mut f: impl FnMut(usize) -> [T; N],
    ) where
        T: Copy,
    {
        const { assert!(N > 0) };
        let end = checked_window(self.len, count, N);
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

    /// Prepares each of `groups` 8-element blocks via `prep(g)` and writes its
    /// 8 elements into the cursor via `elem(&state, 0..8)` (8-wide for
    /// `<= 8`-byte elements, and in 2-element pairs for wider types). Leaves
    /// `self` unchanged if `prep` returns `Err`.
    #[inline(always)]
    #[expect(
        unsafe_code,
        reason = "unaligned 8-element group stores inside entry-checked capacity"
    )]
    pub(crate) fn try_write_groups8<S, E>(
        &mut self,
        groups: usize,
        mut prep: impl FnMut(usize) -> std::result::Result<S, E>,
        mut elem: impl FnMut(&S, usize) -> T,
    ) -> std::result::Result<(), E>
    where
        T: Copy,
    {
        let end = checked_window(self.len, groups, 8);
        let mut dst = self.buf[self.len..end].as_mut_ptr().cast::<T>();
        for g in 0..groups {
            let state = prep(g)?;
            // SAFETY: [local] `self.buf[self.len..end]` holds `groups * 8` writable `T` slots.
            // Issue 8-wide loads before stores for `<= 8`-byte elements (2+2+2+2 for wider types)
            // so hardware memory-level parallelism overlaps gather loads without 128B stack spills.
            unsafe {
                if size_of::<T>() <= 8 {
                    let vals: [T; 8] = std::array::from_fn(|j| elem(&state, j));
                    dst.cast::<[T; 8]>().write_unaligned(vals);
                } else {
                    for p in 0..4 {
                        let a = elem(&state, p * 2);
                        let b = elem(&state, p * 2 + 1);
                        dst.add(p * 2).cast::<[T; 2]>().write_unaligned([a, b]);
                    }
                }
                dst = dst.add(8);
            }
        }
        self.len = end;
        Ok(())
    }

    /// Writes `groups * 8` elements by selecting `v0` (0-bit) or `v1` (1-bit)
    /// for each bit of the `u8` returned by `load_byte(g)` in LSB-first order,
    /// storing each element directly to avoid register pressure or spurious
    /// bit-test vectorization.
    #[inline(always)]
    #[expect(
        unsafe_code,
        reason = "unaligned bit-selected stores inside entry-checked capacity"
    )]
    pub(crate) fn write_bit_select8(
        &mut self,
        groups: usize,
        v0: T,
        v1: T,
        mut load_byte: impl FnMut(usize) -> u8,
    ) where
        T: Copy,
    {
        let end = checked_window(self.len, groups, 8);
        let mut dst = self.buf[self.len..end].as_mut_ptr().cast::<T>();
        for g in 0..groups {
            let b = load_byte(g);
            // SAFETY: [local] `self.buf[self.len..end]` holds `groups * 8` writable `T` slots.
            unsafe {
                for j in 0..8 {
                    dst.add(j)
                        .write_unaligned(if (b & (1u8 << j)) != 0 { v1 } else { v0 });
                }
                dst = dst.add(8);
            }
        }
        self.len = end;
    }

    /// Appends `count` pairs of fixed-size arrays (`2 * N` slots per step)
    /// produced by `f(0..count)` with a single entry bounds check and a
    /// pointer-advancing destination register.
    #[cfg(any(all(target_arch = "x86_64", not(miri)), test))]
    #[inline(always)]
    #[expect(
        unsafe_code,
        reason = "unaligned paired-array stores inside entry-checked capacity"
    )]
    pub(crate) fn write_array_pairs_with<const N: usize>(
        &mut self,
        count: usize,
        mut f: impl FnMut(usize) -> ([T; N], [T; N]),
    ) where
        T: Copy,
    {
        let end = checked_window(
            self.len,
            count,
            N.checked_mul(2).expect("InitCursor overflow"),
        );
        let mut dst = self.buf[self.len..end].as_mut_ptr().cast::<[T; N]>();
        for i in 0..count {
            let (lo, hi) = f(i);
            // SAFETY: [local] `self.buf[self.len..end]` holds `2 * count` writable `[T; N]` slots.
            unsafe {
                dst.write_unaligned(lo);
                dst.add(1).write_unaligned(hi);
                dst = dst.add(2);
            }
        }
        self.len = end;
    }

    /// Copies all elements of `src` into the cursor.
    #[inline(always)]
    #[expect(
        unsafe_code,
        reason = "non-overlapping slice copy into entry-checked MaybeUninit tail"
    )]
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

    /// Writes `N` elements from `src` (requiring `N` elements/slots of slack)
    /// and advances the initialized prefix by `advance <= N`.
    #[inline(always)]
    #[expect(
        unsafe_code,
        reason = "slack-padded unaligned array store inside verified capacity"
    )]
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

    /// Runs `G` groups of `N` bits (`N * G == 64`) of `mask`, calling
    /// `f(group_idx, group_bits)` to produce an `N`-element compacted block
    /// whose first `group_bits.count_ones()` slots are valid, writing each
    /// block unaligned and advancing by `group_bits.count_ones()` after a
    /// single entry check `remaining >= (pop + N).min(64)`.
    #[inline(always)]
    #[expect(
        unsafe_code,
        reason = "unaligned compacted block stores inside entry-checked slack"
    )]
    pub(crate) fn write_compacted_mask<const N: usize, const G: usize>(
        &mut self,
        mask: u64,
        mut f: impl FnMut(usize, usize) -> [T; N],
    ) where
        T: Copy,
    {
        const { assert!(N * G == 64 && N >= 1 && N <= 16) };
        let pop = mask.count_ones() as usize;
        let need = (pop + N).min(64);
        assert!(self.buf.len() - self.len >= need);
        let bits_mask = (1u64 << N) - 1;
        // SAFETY: [local] across `G` disjoint `N`-bit slices of `mask`, before
        // group `g` we have `written <= min(pop, g * N) <= min(pop, 64 - N)`,
        // so `written + N <= (pop + N).min(64) <= self.buf.len() - self.len`.
        unsafe {
            let base = self.buf.as_mut_ptr().add(self.len).cast::<T>();
            let mut written = 0usize;
            for g in 0..G {
                let bits = ((mask >> (g * N)) & bits_mask) as usize;
                base.add(written)
                    .cast::<[T; N]>()
                    .write_unaligned(f(g, bits));
                written += bits.count_ones() as usize;
            }
            debug_assert_eq!(written, pop);
        }
        self.len += pop;
    }

    /// Projects the remaining uninitialized tail starting at `self.len` as
    /// `count` slots of `U` and drives `f` over a scoped sub-cursor.
    ///
    /// # Safety
    ///
    /// `count * size_of::<U>() <= (self.buf.len() - self.len) * size_of::<T>()`
    /// and the pointer at `self.buf[self.len..]` must be properly aligned for `U`.
    #[inline(always)]
    #[expect(
        unsafe_code,
        reason = "reinterpret uninitialized tail slice after caller-verified layout"
    )]
    unsafe fn cast_tail<U, R>(
        &mut self,
        count: usize,
        f: impl FnOnce(&mut InitCursor<'_, U>) -> R,
    ) -> (usize, R) {
        // SAFETY: [caller] caller verified size, alignment, and writable slot count.
        let raw = unsafe {
            std::slice::from_raw_parts_mut(
                self.buf.as_mut_ptr().add(self.len).cast::<MaybeUninit<U>>(),
                count,
            )
        };
        let Ok(v) = try_run_sub(raw, |c| Ok::<_, std::convert::Infallible>(f(c)));
        v
    }

    /// Exposes the remaining uninitialized capacity as a cursor of an
    /// identically sized, compatibly aligned `Pod` type `U`, advancing `self`
    /// by the elements written into `sub`.
    #[inline(always)]
    #[expect(
        unsafe_code,
        reason = "reinterpret Pod cursor tail as same-size compatibly-aligned Pod type"
    )]
    pub(crate) fn as_pod_cursor<U: Pod, R>(
        &mut self,
        f: impl FnOnce(&mut InitCursor<'_, U>) -> R,
    ) -> R
    where
        T: Pod,
    {
        assert!(size_of::<T>() == size_of::<U>() && align_of::<T>() >= align_of::<U>());
        let rem = self.buf.len() - self.len;
        // SAFETY: [local] `T` and `U` are `Pod` with identical size and compatible alignment.
        let (written, out) = unsafe { self.cast_tail(rem, f) };
        self.len += written;
        out
    }

    /// Exposes the remaining uninitialized capacity as a raw byte cursor for a
    /// `Pod` element type, advancing `self` by the exact number of whole `T`
    /// elements written.
    #[inline(always)]
    #[expect(unsafe_code, reason = "reinterpret Pod cursor tail as raw bytes")]
    pub(crate) fn as_pod_bytes_cursor<R>(
        &mut self,
        f: impl FnOnce(&mut InitCursor<'_, u8>) -> R,
    ) -> R
    where
        T: Pod,
    {
        assert!(size_of::<T>() > 0);
        let rem_bytes = (self.buf.len() - self.len) * size_of::<T>();
        // SAFETY: [local] `T: Pod` has no padding, so remaining slots equal `rem_bytes` writable bytes.
        let (written, out) = unsafe { self.cast_tail(rem_bytes, f) };
        assert!(
            written.is_multiple_of(size_of::<T>()),
            "incomplete Pod element write"
        );
        self.len += written / size_of::<T>();
        out
    }

    /// Overwrites an already-initialized slot `index < self.len()`.
    #[inline(always)]
    pub(crate) fn set_init(&mut self, index: usize, value: T) {
        assert!(index < self.len);
        self.buf[index].write(value);
    }

    /// Returns the initialized prefix as a shared slice.
    #[inline(always)]
    #[expect(
        unsafe_code,
        reason = "view initialized cursor prefix as initialized slice"
    )]
    pub(crate) fn as_slice(&self) -> &[T] {
        // SAFETY: [invariant] slots `0..self.len` were initialized through this cursor.
        unsafe { std::slice::from_raw_parts(self.buf.as_ptr().cast::<T>(), self.len) }
    }

    /// Consumes the cursor after verifying every slot of its backing slice was
    /// initialized, returning the fully initialized mutable slice.
    #[inline(always)]
    #[expect(
        unsafe_code,
        reason = "convert fully initialized cursor backing into initialized slice"
    )]
    pub(crate) fn into_init_exact(self) -> &'a mut [T] {
        assert_eq!(self.len, self.buf.len());
        // SAFETY: [invariant] all `self.len` slots of `self.buf` were initialized through this cursor.
        unsafe { std::slice::from_raw_parts_mut(self.buf.as_mut_ptr().cast::<T>(), self.len) }
    }
}

impl InitCursor<'_, u8> {
    /// Views the remaining byte capacity as a cursor for a 1-aligned `Pod`
    /// type `O`, advancing `self` by `written * size_of::<O>()` bytes on return.
    #[inline(always)]
    #[expect(
        unsafe_code,
        reason = "reinterpret byte cursor tail as 1-aligned Pod slots"
    )]
    pub(crate) fn write_unaligned_pod<O: Pod, R>(
        &mut self,
        f: impl FnOnce(&mut InitCursor<'_, O>) -> R,
    ) -> R {
        assert!(align_of::<O>() == 1 && size_of::<O>() > 0);
        let cap = (self.buf.len() - self.len) / size_of::<O>();
        // SAFETY: [local] `align_of::<O>() == 1` and `cap * size_of::<O>()` writable bytes remain.
        let (written, out) = unsafe { self.cast_tail(cap, f) };
        self.len += written * size_of::<O>();
        out
    }

    /// Maps each element of `src` to a `Pod` value `O` and appends its raw
    /// bytes using unaligned stores after a single entry bounds check.
    #[inline(always)]
    #[expect(
        unsafe_code,
        reason = "unaligned Pod writes into entry-checked byte capacity"
    )]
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
    #[expect(
        unsafe_code,
        reason = "overlapping unaligned u64 stores inside entry-checked byte slack"
    )]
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

/// Exposes `vec`'s spare capacity (optionally capped to `limit` slots) via
/// [`InitCursor`], verifies cursor backing identity, and commits the written
/// count on `Ok`. On `Err` or unwind, `vec` stays at its original length.
#[inline(always)]
#[expect(
    unsafe_code,
    reason = "commit Vec length after InitCursor initializes spare prefix"
)]
pub(crate) fn commit_spare<T, R, E>(
    vec: &mut Vec<T>,
    limit: Option<usize>,
    f: impl FnOnce(&mut InitCursor<'_, T>) -> std::result::Result<R, E>,
) -> std::result::Result<R, E> {
    let base = vec.len();
    let spare = vec.spare_capacity_mut();
    let slice = match limit {
        Some(n) => &mut spare[..n],
        None => spare,
    };
    let (written, out) = try_run_sub(slice, f)?;
    // SAFETY: [invariant] `InitCursor` only advances `len` after initializing slots `0..written`.
    unsafe { vec.set_len(base + written) };
    Ok(out)
}

/// Re-initializes elements of an already-initialized `Copy` slice via an
/// [`InitCursor`] without exposing `&mut [MaybeUninit<T>]`. Because
/// [`InitCursor`] only writes initialized `T` values, every slot of `slice`
/// remains initialized even on early return or unwind.
#[inline(always)]
#[expect(
    unsafe_code,
    reason = "view initialized Copy slice as MaybeUninit for write-only InitCursor"
)]
pub(crate) fn overwrite_slice<T: Copy, R>(
    slice: &mut [T],
    f: impl FnOnce(&mut InitCursor<'_, T>) -> R,
) -> R {
    // SAFETY: [invariant] `MaybeUninit<T>` has identical layout to `T`, `T: Copy`
    // has no `Drop` glue, and `InitCursor` only writes initialized values, so
    // `slice` remains fully initialized on return or unwind.
    let uninit = unsafe {
        std::slice::from_raw_parts_mut(slice.as_mut_ptr().cast::<MaybeUninit<T>>(), slice.len())
    };
    let mut cursor = InitCursor::new(uninit);
    f(&mut cursor)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[should_panic(expected = "InitCursor backing mismatch")]
    fn init_cursor_backing_assert_rejects_swapped_buffer() {
        let mut a = [MaybeUninit::<u32>::uninit(); 4];
        let mut b = [MaybeUninit::<u32>::uninit(); 4];
        let base_ptr = a.as_ptr();
        let mut ca = InitCursor::new(&mut a);
        let mut cb = InitCursor::new(&mut b);
        cb.write_fill(4, 7);
        std::mem::swap(&mut ca, &mut cb);
        ca.assert_backing(base_ptr, 4);
    }
}
