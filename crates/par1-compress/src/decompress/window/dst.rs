//! Whole-page uninitialized output target ([`Dst`]) and scoped `Vec` /
//! [`SegmentBuf`] projection helpers.

use std::collections::TryReserveError;
use std::marker::PhantomData;
use std::mem::MaybeUninit;

#[cfg(any(feature = "snap", feature = "lz4"))]
use super::match_window::MatchWindow;
use crate::SegmentBuf;

/// Restores any pre-existing initialized prefix (`0 < dst.init < dst.buf.len()`)
/// that wild copies may have dirtied before an error or unwind.
#[cfg(any(feature = "snap", feature = "lz4"))]
#[cold]
#[inline(never)]
fn restore_partial_prefix(dst: &mut Dst<'_>, written: usize) {
    if dst.init > 0 && dst.init < dst.buf.len() && written < dst.init {
        dst.buf[written..dst.init].fill(MaybeUninit::new(0));
    }
    dst.init = dst.init.max(written);
}

/// The output space of a page: exactly the claimed length, of which a prefix
/// `buf[..init]` is strictly initialized.
///
/// Invariant in `'a` so scoped writers ([`write_vec_uninit`],
/// [`write_segment_uninit`]) cannot accept a replaced outer or static `Dst`.
pub(in crate::decompress) struct Dst<'a> {
    pub(super) buf: &'a mut [MaybeUninit<u8>],
    pub(super) init: usize,
    _brand: PhantomData<fn(&'a ()) -> &'a ()>,
}

impl<'a> Dst<'a> {
    #[inline]
    pub(in crate::decompress) fn uninit(buf: &'a mut [MaybeUninit<u8>]) -> Self {
        Self {
            buf,
            init: 0,
            _brand: PhantomData,
        }
    }

    #[inline]
    pub(in crate::decompress) fn init(buf: &'a mut [u8]) -> Self {
        let len = buf.len();

        // SAFETY: [invariant] `MaybeUninit<u8>` has the layout of `u8`. Only initialized
        // bytes are ever written through a `Dst` whose bytes are all
        // initialized: zeros by `init_to`, decompressed bytes by the codec
        // libraries inside this module, and by the raw block decoders bytes
        // copied from the input or from this space.
        #[expect(
            unsafe_code,
            reason = "views fully initialized output slice as MaybeUninit for shared Dst API"
        )]
        let buf = unsafe {
            std::slice::from_raw_parts_mut(buf.as_mut_ptr().cast::<MaybeUninit<u8>>(), len)
        };

        Self {
            buf,
            init: len,
            _brand: PhantomData,
        }
    }

    /// # Safety
    ///
    /// The first `init` bytes of `buf` must be initialized.
    #[cfg(all(test, any(feature = "snap", feature = "lz4")))]
    #[expect(
        unsafe_code,
        reason = "records caller-guaranteed initialized prefix length inside Dst for unit tests"
    )]
    pub(in crate::decompress) unsafe fn partly_init(
        buf: &'a mut [MaybeUninit<u8>],
        init: usize,
    ) -> Self {
        let init = init.min(buf.len());
        Self {
            buf,
            init,
            _brand: PhantomData,
        }
    }

    #[inline(always)]
    fn assert_backing(&self, base_ptr: *const MaybeUninit<u8>, len: usize) {
        assert!(
            std::ptr::eq(self.buf.as_ptr(), base_ptr) && self.buf.len() == len,
            "Dst backing mismatch"
        );
    }

    #[inline(always)]
    pub(in crate::decompress) fn len(&self) -> usize {
        self.buf.len()
    }

    #[inline(always)]
    pub(in crate::decompress) fn is_init(&self) -> bool {
        self.init == self.buf.len()
    }

    /// The first `n` bytes (at most the length), zero-filling those not yet
    /// initialized.
    #[cfg(any(
        feature = "lz4",
        feature = "flate2-rust_backend",
        feature = "flate2-zlib-rs",
        feature = "brotli"
    ))]
    pub(in crate::decompress) fn init_to(&mut self, n: usize) -> &mut [u8] {
        let n = n.min(self.buf.len());
        if self.init < n {
            #[cfg(test)]
            super::super::tests::count_zeroed(n - self.init);
            self.buf[self.init..n].fill(MaybeUninit::new(0));
            self.init = n;
        }

        // SAFETY: [invariant] the first `self.init >= n` bytes are initialized.
        #[expect(
            unsafe_code,
            reason = "borrows initialized prefix tracked by Dst::init"
        )]
        unsafe {
            std::slice::from_raw_parts_mut(self.buf.as_mut_ptr().cast::<u8>(), n)
        }
    }

    #[inline]
    pub(in crate::decompress) fn into_init(self) -> &'a mut [u8] {
        assert!(self.is_init());
        let len = self.buf.len();

        // SAFETY: [invariant] all `len` bytes are initialized, as just checked.
        #[expect(unsafe_code, reason = "returns fully initialized Dst slice")]
        unsafe {
            std::slice::from_raw_parts_mut(self.buf.as_mut_ptr().cast::<u8>(), len)
        }
    }

    /// Runs an LZ77 raw-block decoder over a [`MatchWindow`] backed by `self`,
    /// advancing `self.init` to the window's written prefix and restoring any
    /// pre-existing initialized prefix if wild copies could have dirtied it on
    /// error or unwind.
    #[cfg(any(feature = "snap", feature = "lz4"))]
    #[inline(always)]
    pub(in crate::decompress) fn with_match_window(
        &mut self,
        f: impl FnOnce(&mut MatchWindow<'_>) -> std::result::Result<(), String>,
    ) -> std::result::Result<(), String> {
        struct RestoreOnUnwind<'d, 'b>(&'d mut Dst<'b>);

        impl Drop for RestoreOnUnwind<'_, '_> {
            #[inline(always)]
            fn drop(&mut self) {
                restore_partial_prefix(self.0, 0);
            }
        }

        let guard = RestoreOnUnwind(self);
        let mut win = MatchWindow {
            buf: guard.0.buf,
            written: 0,
            _brand: PhantomData,
        };
        let res = f(&mut win);
        let written = win.written;
        std::mem::forget(guard);
        if written == self.buf.len() {
            self.init = written;
        } else if self.init == 0 || self.init == self.buf.len() {
            self.init = self.init.max(written);
        } else {
            restore_partial_prefix(self, written);
        }
        res
    }

    /// Runs one `flate2::Decompress::decompress_uninit` step into
    /// `self.buf[written..]`, validating the reported byte counts and advancing
    /// `self.init` to `written + produced`.
    #[cfg(any(feature = "flate2-rust_backend", feature = "flate2-zlib-rs"))]
    pub(in crate::decompress) fn inflate_uninit_step(
        &mut self,
        inflate: &mut flate2::Decompress,
        input: &[u8],
        written: usize,
    ) -> std::result::Result<(flate2::Status, usize, usize), String> {
        assert!(
            written <= self.init,
            "inflate offset {written} exceeds initialized prefix {}",
            self.init
        );
        let (in_before, out_before) = (inflate.total_in(), inflate.total_out());
        let room = self.buf.len() - written;
        let status = inflate
            .decompress_uninit(
                input,
                &mut self.buf[written..],
                flate2::FlushDecompress::None,
            )
            .map_err(|e| format!("invalid deflate stream: {e}"))?;
        let consumed = inflate.total_in() - in_before;
        let produced = inflate.total_out() - out_before;
        if produced > room as u64 || consumed > input.len() as u64 {
            return Err("inflate reported more than it was given".to_string());
        }
        let produced = produced as usize;
        self.init = self.init.max(written + produced);
        Ok((status, consumed as usize, produced))
    }
}

/// Reserves `len` spare bytes at the end of `out`, runs `f` over an uninit
/// [`Dst`], and commits `len` bytes only after verifying `dst.is_init()`.
#[inline]
pub(in crate::decompress) fn write_vec_uninit<E>(
    out: &mut Vec<u8>,
    len: usize,
    on_reserve_err: impl FnOnce(TryReserveError) -> E,
    f: impl FnOnce(&mut Dst<'_>) -> std::result::Result<(), E>,
) -> std::result::Result<(), E> {
    if out.is_empty() {
        out.try_reserve_exact(len)
    } else {
        out.try_reserve(len)
    }
    .map_err(on_reserve_err)?;
    let start = out.len();
    let spare = &mut out.spare_capacity_mut()[..len];
    let base_ptr = spare.as_ptr();
    let mut dst = Dst::uninit(spare);
    f(&mut dst)?;
    dst.assert_backing(base_ptr, len);
    assert!(
        dst.is_init(),
        "decompressor returned Ok without filling Dst"
    );
    // SAFETY: [invariant] `dst.is_init()` guarantees all `len` bytes of
    // `out.spare_capacity_mut()[..len]` were initialized through `Dst`.
    #[expect(unsafe_code, reason = "commits bytes initialized through Dst into Vec")]
    unsafe {
        out.set_len(start + len);
    }
    Ok(())
}

struct RestoreSegment<'a> {
    seg: &'a mut SegmentBuf,
    vec: Vec<u8>,
    len: usize,
}

impl Drop for RestoreSegment<'_> {
    #[inline(always)]
    fn drop(&mut self) {
        self.seg
            .replace_vec(std::mem::take(&mut self.vec), self.len);
    }
}

/// Exposes `start..start + len` within `out`'s allocated capacity as a mutable
/// `MaybeUninit<u8>` slice alongside how many leading bytes of that slice lie
/// below the initialized high-water mark, committing `written` bytes past
/// `start` on `Ok((written, value))` and restoring the backing `Vec` on return
/// or unwind.
///
/// # Safety
///
/// `f` must not write uninitialized bytes into the first `initialized` bytes of
/// the yielded slice unless the caller resets or restores the high-water mark
/// before reading them. On `Ok((written, _))`, `written <= len` must hold and
/// every byte in `0..start + written` must be initialized.
#[inline]
#[expect(
    unsafe_code,
    reason = "scoped uninitialized slice projection for SegmentBuf decompression"
)]
pub(super) unsafe fn write_segment_range_uninit<T, E>(
    out: &mut SegmentBuf,
    start: usize,
    len: usize,
    f: impl FnOnce(&mut [MaybeUninit<u8>], usize) -> std::result::Result<(usize, T), E>,
) -> std::result::Result<T, E> {
    let end = start
        .checked_add(len)
        .expect("segment buffer range overflow");
    let old_len = out.len();
    let vec = out.take_vec();
    let mut guard = RestoreSegment {
        seg: out,
        vec,
        len: old_len,
    };
    assert!(
        end <= guard.vec.capacity(),
        "range {start}..+{len} exceeds capacity {}",
        guard.vec.capacity()
    );
    let initialized = guard.vec.len().saturating_sub(start).min(len);
    // SAFETY: [local] `start + len <= guard.vec.capacity()`, `&mut guard.vec`
    // grants exclusive access, and `MaybeUninit<u8>` matches the layout of `u8`.
    let slice = unsafe {
        std::slice::from_raw_parts_mut(
            guard.vec.as_mut_ptr().add(start).cast::<MaybeUninit<u8>>(),
            len,
        )
    };
    let (written, value) = f(slice, initialized)?;
    assert!(
        written <= len,
        "written length {written} exceeds requested range {len}"
    );
    let new_len = start + written;
    if new_len > guard.vec.len() {
        // SAFETY: [caller] `f` guarantees `0..new_len` is initialized and
        // `new_len <= end <= guard.vec.capacity()`.
        unsafe { guard.vec.set_len(new_len) };
    }
    guard.len = new_len;
    Ok(value)
}

/// Reserves `len` bytes in `out`, projects the spare range alongside its
/// initialized high-water prefix into a [`Dst`], and commits `len` bytes only
/// after verifying `dst.is_init()`.
#[inline]
pub(in crate::decompress) fn write_segment_uninit<E>(
    out: &mut SegmentBuf,
    len: usize,
    on_reserve_err: impl FnOnce(TryReserveError) -> E,
    f: impl FnOnce(&mut Dst<'_>) -> std::result::Result<(), E>,
) -> std::result::Result<(), E> {
    out.try_reserve(len).map_err(on_reserve_err)?;
    let start = out.len();
    // SAFETY: [invariant] `Dst` tracks `initialized`, restores any dirtied
    // prefix on error or unwind, and `assert!(dst.is_init())` proves all `len`
    // bytes of `spare` are initialized before returning `Ok`.
    #[expect(
        unsafe_code,
        reason = "projects SegmentBuf spare range into Dst and commits initialized bytes"
    )]
    unsafe {
        write_segment_range_uninit(out, start, len, |spare, initialized| {
            let init = initialized.min(spare.len());
            let base_ptr = spare.as_ptr();
            let mut dst = Dst {
                buf: spare,
                init,
                _brand: PhantomData,
            };
            f(&mut dst)?;
            dst.assert_backing(base_ptr, len);
            assert!(
                dst.is_init(),
                "decompressor returned Ok without filling Dst"
            );
            Ok::<_, E>((len, ()))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[should_panic(expected = "Dst backing mismatch")]
    fn dst_backing_assert_rejects_swapped_buffer() {
        let mut a = [MaybeUninit::<u8>::uninit(); 16];
        let mut b = [0u8; 16];
        let mut dst_a = Dst::uninit(&mut a);
        let base_ptr = dst_a.buf.as_ptr();
        let len = dst_a.buf.len();
        let dst_b = Dst::init(&mut b);
        dst_a = dst_b;
        dst_a.assert_backing(base_ptr, len);
    }

    #[cfg(any(feature = "snap", feature = "lz4"))]
    #[test]
    fn match_window_writes_and_copies_with_bounds() {
        use super::super::super::MatchCopyError;
        use super::super::match_window::MatchCursor;

        let mut raw = [MaybeUninit::<u8>::uninit(); 32];
        let mut win = MatchWindow {
            buf: &mut raw,
            written: 0,
            _brand: PhantomData,
        };
        assert!(win.write_literal(b"abc"));
        assert_eq!(win.written(), 3);
        assert_eq!(win.copy_match(0, 1), Err(MatchCopyError::InvalidOffset));
        assert_eq!(win.copy_match(4, 1), Err(MatchCopyError::InvalidOffset));
        assert_eq!(win.copy_match(1, 30), Err(MatchCopyError::OutputOverflow));
        // RLE overlap (`offset == 1`).
        assert_eq!(win.copy_match(1, 3), Ok(()));
        // Multi-byte overlap (`1 < offset < len`).
        assert_eq!(win.copy_match(3, 7), Ok(()));
        // Non-overlapping copy (`offset >= len`).
        assert_eq!(win.copy_match(13, 4), Ok(()));
        // By-value step advances cursor on Ok and keeps prior written on Err.
        let stepped = win
            .step(|mut sub| {
                assert!(sub.write_literal(b"XY"));
                Ok::<_, ()>((42usize, sub.into_cursor()))
            })
            .unwrap();
        assert_eq!(stepped, 42);
        assert_eq!(win.written(), 19);
        assert!(
            win.step(|mut sub| {
                assert!(sub.write_literal(b"!"));
                Err::<((), MatchCursor<'_>), _>("fail")
            })
            .is_err()
        );
        assert_eq!(win.written(), 19);
        assert!(!win.write_literal(&[0u8; 20]));
        let written = win.written();
        assert_eq!(written, 19);
        // SAFETY: `MatchWindow` guarantees `raw[..19]` is strictly initialized.
        #[expect(unsafe_code, reason = "verifies MatchWindow initialized prefix")]
        let got = unsafe { std::slice::from_raw_parts(raw.as_ptr().cast::<u8>(), written) };
        assert_eq!(got, b"abcccccccccccabccXY");
    }

    #[cfg(any(feature = "snap", feature = "lz4"))]
    #[test]
    fn dst_with_match_window_restores_prefix_on_error_and_unwind() {
        let mut space = vec![MaybeUninit::<u8>::uninit(); 64];
        for b in &mut space[..24] {
            b.write(0x7E);
        }
        // Unwind mid-decode must restore `0..24` so every byte remains initialized.
        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            // SAFETY: first 24 bytes were initialized above.
            #[expect(unsafe_code, reason = "constructs partly initialized test Dst")]
            let mut dst = unsafe { Dst::partly_init(&mut space, 24) };
            let _ = dst.with_match_window(|win| {
                assert!(win.write_literal(b"abcd"));
                panic!("simulated unwind");
            });
        }));
        assert!(unwound.is_err());
        // SAFETY: `RestoreOnUnwind::drop` zero-filled `0..24` during unwind.
        #[expect(unsafe_code, reason = "reads restored initialized prefix")]
        let prefix: Vec<u8> = space[..24]
            .iter()
            .map(|b| unsafe { b.assume_init() })
            .collect();
        assert!(prefix.iter().all(|&b| b == 0));

        // Returning Ok without filling the whole Dst leaves `dst.is_init() == false`.
        let mut space2 = vec![MaybeUninit::<u8>::uninit(); 16];
        let mut dst2 = Dst::uninit(&mut space2);
        dst2.with_match_window(|win| {
            assert!(win.write_literal(b"partial"));
            Ok(())
        })
        .unwrap();
        assert!(!dst2.is_init());
    }
}
