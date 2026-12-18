//! Sealed LZ77 output window ([`MatchWindow`]) and branded cursor
//! ([`MatchCursor`]) enforcing that `buf[..written]` is strictly initialized.

use std::marker::PhantomData;
use std::mem::MaybeUninit;

use super::super::MatchCopyError;

/// Zero-cost lifetime-branded cursor produced by consuming a [`MatchWindow`].
///
/// Used with [`MatchWindow::step`] so outline (`#[inline(never)]`) fallback
/// decoders can take `MatchWindow<'w>` by value in registers rather than
/// taking `&mut MatchWindow` and spilling the window's slice pointer and
/// length to the stack across the hot loop.
pub(in crate::decompress) struct MatchCursor<'w> {
    written: usize,
    _brand: PhantomData<fn(&'w mut ()) -> &'w mut ()>,
}

/// Sealed LZ77 output window enforcing that `buf[..written]` is strictly
/// initialized (`written <= buf.len()`).
pub(in crate::decompress) struct MatchWindow<'a> {
    pub(super) buf: &'a mut [MaybeUninit<u8>],
    pub(super) written: usize,
    pub(super) _brand: PhantomData<fn(&'a mut ()) -> &'a mut ()>,
}

#[cfg(feature = "snap")]
#[cold]
#[inline(never)]
fn invalid_written_offset(next_w: usize, written: usize, len: usize) -> ! {
    panic!(
        "MatchWindow fast loop returned invalid written offset {next_w} (was {written}, len {len})"
    );
}

impl<'a> MatchWindow<'a> {
    /// Consumes this window into its invariant-branded [`MatchCursor`].
    #[inline(always)]
    pub(in crate::decompress) fn into_cursor(self) -> MatchCursor<'a> {
        MatchCursor {
            written: self.written,
            _brand: PhantomData,
        }
    }

    /// Passes a by-value reborrowed `MatchWindow<'w>` into `f` and commits
    /// the returned branded [`MatchCursor`].
    ///
    /// Because `MatchWindow` cannot be constructed outside this module and both
    /// `MatchWindow<'w>` and `MatchCursor<'w>` are invariant in the universally
    /// quantified lifetime `'w`, the only `MatchCursor<'w>` `f` can return is
    /// the one produced by consuming `sub` itself.
    #[inline(always)]
    pub(in crate::decompress) fn step<R, E>(
        &mut self,
        f: impl for<'w> FnOnce(MatchWindow<'w>) -> std::result::Result<(R, MatchCursor<'w>), E>,
    ) -> std::result::Result<R, E> {
        let len = self.buf.len();
        let sub = MatchWindow {
            buf: &mut *self.buf,
            written: self.written,
            _brand: PhantomData,
        };
        let (res, cursor) = f(sub)?;
        let next_w = cursor.written;
        debug_assert!(next_w >= self.written && next_w <= len);
        self.written = next_w;
        Ok(res)
    }

    /// Total capacity of the window in bytes.
    #[inline(always)]
    pub(in crate::decompress) fn len(&self) -> usize {
        self.buf.len()
    }

    /// Number of strictly initialized bytes written so far.
    #[inline(always)]
    pub(in crate::decompress) fn written(&self) -> usize {
        self.written
    }

    /// Remaining unwritten capacity (`self.len() - self.written()`).
    #[inline(always)]
    pub(in crate::decompress) fn remaining(&self) -> usize {
        self.buf.len() - self.written
    }

    /// Copies `src` directly into the unwritten tail, advancing `written`.
    /// Returns `false` without mutating `self` if `src.len() > self.remaining()`.
    #[inline]
    pub(in crate::decompress) fn write_literal(&mut self, src: &[u8]) -> bool {
        let Some(end) = self.written.checked_add(src.len()) else {
            return false;
        };
        if end > self.buf.len() {
            return false;
        }
        if !src.is_empty() {
            // SAFETY: [local] `end <= self.buf.len()`, `src` and `self.buf` do
            // not overlap, and `MaybeUninit<u8>` has the same layout as `u8`.
            #[expect(unsafe_code, reason = "copies literal bytes into MatchWindow tail")]
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src.as_ptr(),
                    self.buf.as_mut_ptr().add(self.written).cast::<u8>(),
                    src.len(),
                );
            }
            self.written = end;
        }
        true
    }

    /// Copies `len` bytes starting `offset` bytes back in the initialized
    /// prefix into the tail, including overlapping RLE/repeating patterns.
    #[inline]
    pub(in crate::decompress) fn copy_match(
        &mut self,
        offset: usize,
        len: usize,
    ) -> std::result::Result<(), MatchCopyError> {
        if offset == 0 || offset > self.written {
            return Err(MatchCopyError::InvalidOffset);
        }
        let Some(end) = self.written.checked_add(len) else {
            return Err(MatchCopyError::OutputOverflow);
        };
        if end > self.buf.len() {
            return Err(MatchCopyError::OutputOverflow);
        }
        if len > 0 {
            let start = self.written - offset;
            if offset >= len {
                self.buf.copy_within(start..start + len, self.written);
            } else if offset == 1 {
                let val = self.buf[self.written - 1];
                self.buf[self.written..end].fill(val);
            } else {
                self.buf.copy_within(start..start + offset, self.written);
                let mut copied = offset;
                while copied < len {
                    let step = copied.min(len - copied);
                    self.buf
                        .copy_within(self.written..self.written + step, self.written + copied);
                    copied += step;
                }
            }
            self.written = end;
        }
        Ok(())
    }

    /// Projects raw output pointer, total length, and current initialized
    /// prefix length to a margin-checked wild-copy fast loop, advancing
    /// `self.written` to the returned offset.
    ///
    /// # Safety
    ///
    /// `f` receives `(dst_ptr, dst_len, written)` where `dst_ptr` is valid for
    /// `dst_len` bytes and `dst_ptr[..written]` is initialized. `f` must not
    /// overwrite `dst_ptr[..written]` and must return `(next_w, out)` with
    /// `written <= next_w <= dst_len` and `dst_ptr[..next_w]` strictly
    /// initialized.
    #[cfg(feature = "snap")]
    #[inline(always)]
    #[expect(
        unsafe_code,
        reason = "scoped raw-pointer projection for margin-checked LZ77 wild-copy fast loops"
    )]
    pub(in crate::decompress) unsafe fn with_raw_tail<R>(
        &mut self,
        f: impl FnOnce(*mut MaybeUninit<u8>, usize, usize) -> (usize, R),
    ) -> R {
        let len = self.buf.len();
        let written = self.written;
        let (next_w, out) = f(self.buf.as_mut_ptr(), len, written);
        if next_w < written || next_w > len {
            invalid_written_offset(next_w, written, len);
        }
        self.written = next_w;
        out
    }
}
