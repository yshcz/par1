//! Scoped spare-capacity writers and uninitialized stack scratch buffers.
//!
//! Encapsulates `Vec::set_len` and `MaybeUninit` stack batch projection behind
//! entry-checked handles so callers stay free of `unsafe`.

use std::mem::MaybeUninit;

/// Uninitialized-backed fixed-capacity stack buffer avoiding entry zero-fill.
pub struct StackBuf<T: Copy, const N: usize> {
    buf: [MaybeUninit<T>; N],
    len: usize,
}

impl<T: Copy, const N: usize> StackBuf<T, N> {
    /// Creates an empty stack buffer without zero-initializing backing slots.
    #[inline(always)]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            buf: [const { MaybeUninit::uninit() }; N],
            len: 0,
        }
    }

    /// Resets the length to zero without touching backing storage.
    #[inline(always)]
    pub fn clear(&mut self) {
        self.len = 0;
    }

    /// Number of initialized entries currently stored.
    #[inline(always)]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Writes `value` into the next slot and advances `len` iff `cond` is
    /// `true`, preserving branchless conditional appends without pre-zeroing.
    ///
    /// # Panics
    ///
    /// Panics if `self.len >= N`.
    #[inline(always)]
    pub fn push_if(&mut self, value: T, cond: bool) {
        assert!(self.len < N, "stack buffer overflow");
        self.buf[self.len].write(value);
        self.len += usize::from(cond);
    }

    /// Borrows the initialized prefix.
    #[inline(always)]
    #[must_use]
    pub fn as_slice(&self) -> &[T] {
        // SAFETY: [invariant] `self.buf[..self.len]` was initialized via
        // `MaybeUninit::write` and `self.len <= N`.
        #[expect(
            unsafe_code,
            reason = "borrows initialized prefix of StackBuf on MSRV 1.88"
        )]
        unsafe {
            std::slice::from_raw_parts(self.buf.as_ptr().cast::<T>(), self.len)
        }
    }
}

/// Uninitialized-backed batch of byte slices tracking exact long-slice
/// total byte length (`len > MIN_INLINE`) and whether every entry is long.
pub struct SliceBatch<'a, const MIN_INLINE: usize, const N: usize> {
    slices: StackBuf<&'a [u8], N>,
    long_bytes: usize,
    all_long: bool,
}

impl<'a, const MIN_INLINE: usize, const N: usize> SliceBatch<'a, MIN_INLINE, N> {
    /// Creates an empty slice batch without zero-initializing backing slots.
    #[inline(always)]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            slices: StackBuf::new(),
            long_bytes: 0,
            all_long: true,
        }
    }

    /// Resets the batch to empty without touching backing storage.
    #[inline(always)]
    pub fn clear(&mut self) {
        self.slices.clear();
        self.long_bytes = 0;
        self.all_long = true;
    }

    /// Number of slices pushed into this batch.
    #[inline(always)]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.slices.len()
    }

    /// Saturated byte sum of pushed slices whose length exceeds `MIN_INLINE`.
    #[inline(always)]
    #[must_use]
    pub const fn long_bytes(&self) -> usize {
        self.long_bytes
    }

    /// Whether every pushed slice has length `> MIN_INLINE`.
    #[inline(always)]
    #[must_use]
    pub const fn all_long(&self) -> bool {
        self.all_long
    }

    /// Appends `slice` into the batch, updating `long_bytes` and `all_long`.
    ///
    /// # Panics
    ///
    /// Panics if `self.len() >= N`.
    #[inline(always)]
    pub fn push(&mut self, slice: &'a [u8]) {
        if slice.len() > MIN_INLINE {
            self.long_bytes = self.long_bytes.saturating_add(slice.len());
        } else {
            self.all_long = false;
        }
        self.slices.push_if(slice, true);
    }

    /// Borrows the initialized slice entries.
    #[inline(always)]
    #[must_use]
    pub fn as_slice(&self) -> &[&'a [u8]] {
        self.slices.as_slice()
    }
}

/// Monotonic write cursor over a fixed reserved prefix of a `Vec<T>`'s spare
/// capacity, yielded by [`with_spare`].
pub struct SpareSlice<'a, T: Copy> {
    tail: &'a mut [MaybeUninit<T>],
    cap: usize,
}

impl<T: Copy> SpareSlice<'_, T> {
    /// Number of elements written into this spare window so far.
    #[inline(always)]
    #[must_use]
    pub const fn written(&self) -> usize {
        self.cap - self.tail.len()
    }

    /// Writes one initialized element into the next spare slot.
    ///
    /// # Panics
    ///
    /// Panics if `self.written() == limit`.
    #[inline(always)]
    pub fn push(&mut self, value: T) {
        assert!(!self.tail.is_empty(), "spare slice overflow");
        self.tail[0].write(value);
        let _ = self.tail.split_off_mut(..1);
    }

    /// Writes one element per entry in `items` directly into spare capacity,
    /// checking capacity once up front and advancing the cursor only after all
    /// `items.len()` slots are initialized. On error or unwind, the write
    /// cursor stays at its entry position so partial writes are never
    /// committed.
    ///
    /// # Errors
    ///
    /// Returns the first error yielded by `f`.
    ///
    /// # Panics
    ///
    /// Panics if `items.len()` exceeds the remaining reserved spare capacity.
    #[inline(always)]
    pub fn try_write_mapped<U, E>(
        &mut self,
        items: &[U],
        mut f: impl FnMut(&U) -> std::result::Result<T, E>,
    ) -> std::result::Result<(), E> {
        let n = items.len();
        assert!(n <= self.tail.len(), "spare slice overflow");
        let dst = &mut self.tail[..n];
        for (slot, item) in dst.iter_mut().zip(items) {
            slot.write(f(item)?);
        }
        let _ = self.tail.split_off_mut(..n);
        Ok(())
    }
}

#[inline(always)]
fn copy_bytes_to_uninit(dst: &mut [MaybeUninit<u8>], src: &[u8]) {
    assert_eq!(dst.len(), src.len());
    // SAFETY: [local] `dst` and `src` have equal length and `&mut` forbids
    // aliasing; writing `u8` bytes into `MaybeUninit<u8>` is always valid.
    #[expect(
        unsafe_code,
        reason = "initializes MaybeUninit<u8> slice from bytes on MSRV 1.88"
    )]
    unsafe {
        std::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr().cast::<u8>(), src.len());
    }
}

#[inline(always)]
#[expect(
    unsafe_code,
    reason = "inline fixed-width overlapping copy for >= 8B slices into MaybeUninit"
)]
unsafe fn copy_long_bytes_unchecked(dst: *mut u8, src: &[u8]) -> [u8; 4] {
    let len = src.len();
    let s = src.as_ptr();
    // SAFETY: [caller] `len >= 8`, `dst` is writable for `len` bytes, and
    // `dst` does not overlap `src`.
    unsafe {
        let prefix = std::ptr::read_unaligned(s.cast::<[u8; 4]>());
        if len <= 16 {
            std::ptr::copy_nonoverlapping(s, dst, 8);
            std::ptr::copy_nonoverlapping(s.add(len - 8), dst.add(len - 8), 8);
        } else if len <= 32 {
            std::ptr::copy_nonoverlapping(s, dst, 16);
            std::ptr::copy_nonoverlapping(s.add(len - 16), dst.add(len - 16), 16);
        } else if len <= 64 {
            std::ptr::copy_nonoverlapping(s, dst, 16);
            std::ptr::copy_nonoverlapping(s.add(16), dst.add(16), 16);
            std::ptr::copy_nonoverlapping(s.add(len - 32), dst.add(len - 32), 16);
            std::ptr::copy_nonoverlapping(s.add(len - 16), dst.add(len - 16), 16);
        } else {
            std::ptr::copy_nonoverlapping(s, dst, len);
        }
        prefix
    }
}

impl SpareSlice<'_, u8> {
    /// Copies `src` directly into the next `src.len()` spare bytes.
    ///
    /// # Panics
    ///
    /// Panics if `src.len()` exceeds the remaining reserved spare capacity.
    #[inline(always)]
    pub fn extend_from_slice(&mut self, src: &[u8]) {
        let len = src.len();
        assert!(len <= self.tail.len(), "spare slice overflow");
        copy_bytes_to_uninit(&mut self.tail[..len], src);
        let _ = self.tail.split_off_mut(..len);
    }

    /// Copies `src` into the next `src.len()` spare bytes using overlapping
    /// fixed-width copies through 64 bytes to avoid short `memcpy` calls.
    ///
    /// # Panics
    ///
    /// Panics if `src.len()` exceeds the remaining reserved spare capacity.
    #[inline(always)]
    pub fn extend_inline_bytes(&mut self, src: &[u8]) {
        let len = src.len();
        assert!(len <= self.tail.len(), "spare slice overflow");
        if len >= 8 {
            // SAFETY: [local] `8 <= len <= self.tail.len()` and `&mut self`
            // forbids aliasing with `src`.
            #[expect(
                unsafe_code,
                reason = "reuses inline fixed-width overlapping copy for >= 8B spare appends"
            )]
            let _ = unsafe { copy_long_bytes_unchecked(self.tail.as_mut_ptr().cast::<u8>(), src) };
        } else {
            let dst = &mut self.tail[..len];
            if len >= 4 {
                copy_bytes_to_uninit(&mut dst[..4], &src[..4]);
                copy_bytes_to_uninit(&mut dst[len - 4..], &src[len - 4..]);
            } else if len >= 2 {
                copy_bytes_to_uninit(&mut dst[..2], &src[..2]);
                dst[len - 1].write(src[len - 1]);
            } else if len == 1 {
                dst[0].write(src[0]);
            }
        }
        let _ = self.tail.split_off_mut(..len);
    }

    /// Copies every slice in `batch` whose length exceeds `MIN_INLINE`
    /// (`MIN_INLINE >= 7`, guaranteeing `>= 8`-byte payloads) into `self` with
    /// a single O(1) capacity check against `batch.long_bytes()`, writing
    /// `on_inline(slice)` for shorter slices and `on_copied(slice, prefix4, off)`
    /// directly into `out`.
    ///
    /// On panic inside either callback, neither `self` nor `out` advances its
    /// cursor.
    ///
    /// # Panics
    ///
    /// Panics if `MIN_INLINE < 7`, if `batch.len() > out.tail.len()`, or if
    /// `batch.long_bytes() > self.tail.len()`.
    #[inline(always)]
    pub fn pack_slice_batch_into<const MIN_INLINE: usize, const N: usize, V: Copy>(
        &mut self,
        out: &mut SpareSlice<'_, V>,
        batch: &SliceBatch<'_, MIN_INLINE, N>,
        mut on_inline: impl FnMut(&[u8]) -> V,
        mut on_copied: impl FnMut(&[u8], [u8; 4], usize) -> V,
    ) {
        assert!(MIN_INLINE >= 7, "MIN_INLINE must guarantee >= 8B copies");
        let n = batch.len();
        assert!(
            n <= out.tail.len() && batch.long_bytes <= self.tail.len(),
            "spare slice pack bounds violated"
        );
        let slices = batch.as_slice();
        let dst_base = self.tail.as_mut_ptr().cast::<u8>();
        let out_dst = &mut out.tail[..n];
        let mut written = 0usize;
        let mut copy_long = |slice: &[u8]| -> V {
            let off = written;
            // SAFETY: [invariant] called only for entries with `slice.len() >
            // MIN_INLINE >= 7` (`>= 8`), and `batch.long_bytes <= self.tail.len()
            // <= isize::MAX < usize::MAX` bounds the cumulative byte sum within
            // `self.tail`; `&mut self` forbids overlap.
            #[expect(
                unsafe_code,
                reason = "copies verified long SliceBatch entry into spare capacity"
            )]
            let prefix = unsafe { copy_long_bytes_unchecked(dst_base.add(off), slice) };
            written += slice.len();
            on_copied(slice, prefix, off)
        };
        if batch.all_long {
            for (slot, &slice) in out_dst.iter_mut().zip(slices) {
                slot.write(copy_long(slice));
            }
        } else {
            for (slot, &slice) in out_dst.iter_mut().zip(slices) {
                slot.write(if slice.len() > MIN_INLINE {
                    copy_long(slice)
                } else {
                    on_inline(slice)
                });
            }
        }
        debug_assert_eq!(written, batch.long_bytes);
        let _ = self.tail.split_off_mut(..written);
        let _ = out.tail.split_off_mut(..n);
    }
}

/// Runs `f` with a [`SpareSlice`] covering the next `limit` reserved slots of
/// `vec`, then commits the exact number of elements written into `vec`.
///
/// If `f` unwinds, `vec.len()` remains unchanged (rolling back all writes made
/// inside `f`).
///
/// # Panics
///
/// Panics if `vec.capacity() - vec.len() < limit`, or if `f` swaps the
/// [`SpareSlice`] handle with one originating from another `with_spare` scope.
#[inline(always)]
pub fn with_spare<T: Copy, R>(
    vec: &mut Vec<T>,
    limit: usize,
    f: impl FnOnce(&mut SpareSlice<'_, T>) -> R,
) -> R {
    let start = vec.len();
    assert!(
        limit <= vec.capacity() - start,
        "spare slice limit exceeds Vec spare capacity"
    );
    let (res, written) = {
        let tail = &mut vec.spare_capacity_mut()[..limit];
        let base_ptr = tail.as_ptr();
        let end_ptr = tail.as_ptr_range().end;
        let mut cursor = SpareSlice { tail, cap: limit };
        let res = f(&mut cursor);
        let written = cursor
            .cap
            .checked_sub(cursor.tail.len())
            .expect("spare cap");
        assert!(
            cursor.cap == limit
                && written <= limit
                && std::ptr::eq(cursor.tail.as_ptr(), base_ptr.wrapping_add(written))
                && std::ptr::eq(cursor.tail.as_ptr_range().end, end_ptr),
            "spare slice identity or bounds violated"
        );
        (res, written)
    };
    // SAFETY: [local] `cursor.tail` was verified to be the exact unconsumed
    // suffix of `vec`'s `limit`-slot spare slice at `start`,
    // `written <= limit <= vec.capacity() - start`, and every mutator on
    // `SpareSlice` initializes slots strictly before advancing `tail`.
    #[expect(
        unsafe_code,
        reason = "commits elements initialized through verified SpareSlice handle"
    )]
    unsafe {
        vec.set_len(start + written);
    }
    res
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn with_spare_pushes_maps_and_packs_slice_batches() {
        let mut views = Vec::<u128>::with_capacity(16);
        views.push(7);
        with_spare(&mut views, 8, |cur| {
            cur.push(11);
            cur.write_mapped(&[20u32, 30, 40], |&x| u128::from(x + 2));
            cur.try_write_mapped(&[50u32, 60], |&x| Ok::<u128, ()>(u128::from(x)))
                .unwrap();
            assert_eq!(cur.written(), 6);
        });
        assert_eq!(views, [7, 11, 22, 32, 42, 50, 60]);

        let mut sb = StackBuf::<usize, 8>::new();
        for i in 0..8 {
            sb.push_if(i * 10, i % 2 == 0);
        }
        assert_eq!(sb.as_slice(), &[0, 20, 40, 60]);
        sb.clear();
        assert!(sb.is_empty());

        let src: Vec<u8> = (0..100u8).collect();
        let mut buf = Vec::<u8>::with_capacity(2048);
        buf.extend_from_slice(b"hdr");
        let lens = [0, 1, 2, 3, 4, 5, 7, 8, 12, 13, 16, 17, 32, 33, 64, 65, 99];
        let mut mixed = SliceBatch::<12, 16>::new();
        for n in [3, 13, 16, 17, 32, 33, 64, 65, 99] {
            mixed.push(&src[..n]);
        }
        assert!(!mixed.all_long());
        let mut all_long = SliceBatch::<12, 16>::new();
        for n in [13, 16, 17, 32, 33, 64, 65, 99] {
            all_long.push(&src[..n]);
        }
        assert!(all_long.all_long());
        let total: usize =
            lens.iter().sum::<usize>() + mixed.long_bytes() + all_long.long_bytes() + 5;
        let mut tags = Vec::<(usize, [u8; 4], usize)>::with_capacity(32);
        with_spare(&mut buf, total, |cur| {
            cur.extend_from_slice(b"exact");
            for &len in &lens {
                cur.extend_inline_bytes(&src[..len]);
            }
            with_spare(&mut tags, mixed.len() + all_long.len(), |out| {
                cur.pack_slice_batch_into(
                    out,
                    &mixed,
                    |s| (s.len(), [0; 4], usize::MAX),
                    |s, p4, off| (s.len(), p4, off),
                );
                cur.pack_slice_batch_into(
                    out,
                    &all_long,
                    |_| unreachable!(),
                    |s, p4, off| (s.len(), p4, off),
                );
            });
            assert_eq!(cur.written(), total);
        });
        assert_eq!(tags[0], (3, [0; 4], usize::MAX));
        assert_eq!(tags[1], (13, [0, 1, 2, 3], 0));
        assert_eq!(tags[2], (16, [0, 1, 2, 3], 13));
        assert_eq!(tags[mixed.len()], (13, [0, 1, 2, 3], 0));
        let mut expected = b"hdrexact".to_vec();
        for &len in &lens {
            expected.extend_from_slice(&src[..len]);
        }
        for &s in mixed.as_slice() {
            if s.len() > 12 {
                expected.extend_from_slice(s);
            }
        }
        for &s in all_long.as_slice() {
            expected.extend_from_slice(s);
        }
        assert_eq!(buf, expected);
    }

    #[test]
    fn with_spare_rolls_back_on_panic_error_and_checks_capacity() {
        let mut v = Vec::<u32>::with_capacity(8);
        v.push(1);
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            with_spare(&mut v, 4, |cur| {
                cur.push(2);
                panic!("boom");
            });
        }))
        .is_err();
        assert!(panicked);
        assert_eq!(v, [1]);

        with_spare(&mut v, 4, |cur| {
            cur.push(2);
            let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                cur.write_mapped(&[10u32, 20, 30], |&x| {
                    assert!(x != 20, "mid-batch panic");
                    x
                });
            }));
            assert!(caught.is_err());
            assert_eq!(cur.written(), 1);
            let err =
                cur.try_write_mapped(&[10u32, 20], |&x| if x == 20 { Err(()) } else { Ok(x) });
            assert!(err.is_err());
            assert_eq!(cur.written(), 1);
        });
        assert_eq!(v, [1, 2]);

        let mut b = Vec::<u8>::with_capacity(64);
        let mut out = Vec::<usize>::with_capacity(4);
        let mut batch = SliceBatch::<12, 4>::new();
        batch.push(b"0123456789abcdef");
        batch.push(b"fedcba9876543210");
        with_spare(&mut b, 64, |bc| {
            with_spare(&mut out, 4, |oc| {
                let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    bc.pack_slice_batch_into(
                        oc,
                        &batch,
                        |_| 0,
                        |_, _, off| {
                            assert!(off == 0, "mid-pack panic");
                            off
                        },
                    );
                }));
                assert!(caught.is_err());
                assert_eq!(bc.written(), 0);
                assert_eq!(oc.written(), 0);
            });
        });
        assert!(b.is_empty());
        assert!(out.is_empty());
    }
}
