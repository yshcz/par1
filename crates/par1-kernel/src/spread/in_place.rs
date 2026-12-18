//! Back-to-front in-place expansion primitive ([`InPlaceSpread`]).

use std::marker::PhantomData;
use std::mem::MaybeUninit;

use par1_format::errors::{ParquetError, Result};
use par1_ir::Pod;

use crate::buffers::reserve;

use super::spread_window_bounds;

/// Back-to-front in-place expander over `buf[..len]` where `buf[..read_end]`
/// holds initialized dense inputs and `buf[write_end..len]` holds initialized
/// spread outputs (`read_end <= write_end <= len`).
///
/// Invariant in `'a` so scoped spread helpers cannot accept a replaced cursor.
pub(crate) struct InPlaceSpread<'a, T: Copy> {
    buf: &'a mut [MaybeUninit<T>],
    read_end: usize,
    write_end: usize,
    _brand: PhantomData<fn(&'a ()) -> &'a ()>,
}

#[inline(always)]
fn run_sub_spread<U: Copy, R>(
    buf: &mut [MaybeUninit<U>],
    read_end: usize,
    write_end: usize,
    f: impl FnOnce(&mut InPlaceSpread<'_, U>) -> R,
) -> (usize, usize, R) {
    let base_ptr = buf.as_ptr();
    let cap = buf.len();
    let mut sub = InPlaceSpread {
        buf,
        read_end,
        write_end,
        _brand: PhantomData,
    };
    let out = f(&mut sub);
    sub.assert_backing(base_ptr, cap);
    (sub.read_end, sub.write_end, out)
}

impl<T: Copy> InPlaceSpread<'_, T> {
    #[inline(always)]
    fn assert_backing(&self, base_ptr: *const MaybeUninit<T>, cap: usize) {
        assert!(
            std::ptr::eq(self.buf.as_ptr(), base_ptr) && self.buf.len() == cap,
            "InPlaceSpread backing mismatch"
        );
    }

    /// Total slot count of the spread region.
    #[inline(always)]
    pub(crate) fn len(&self) -> usize {
        self.buf.len()
    }

    /// Number of unconsumed initialized dense elements remaining at the front.
    #[inline(always)]
    pub(crate) fn read_end(&self) -> usize {
        self.read_end
    }

    /// Whether the dense prefix and spread suffix have met (`read_end == write_end`).
    #[inline(always)]
    pub(crate) fn is_done(&self) -> bool {
        self.read_end == self.write_end
    }

    /// Reinterprets this `Pod` spread region as raw bytes, forwarding updates
    /// to `(read_end, write_end)` on return.
    #[inline(always)]
    #[expect(unsafe_code, reason = "reinterpret Pod MaybeUninit slice as raw bytes")]
    pub(crate) fn as_pod_bytes<R>(&mut self, f: impl FnOnce(&mut InPlaceSpread<'_, u8>) -> R) -> R
    where
        T: Pod,
    {
        const { assert!(size_of::<T>() > 0) };
        let w = size_of::<T>();
        let byte_len = self.buf.len() * w;
        // SAFETY: [local] `self.buf` is a valid slice of `MaybeUninit<T>`, so its
        // byte length fits `isize::MAX` and `T: Pod` has no uninit padding bytes.
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(
                self.buf.as_mut_ptr().cast::<MaybeUninit<u8>>(),
                byte_len,
            )
        };
        let (read_end, write_end, out) =
            run_sub_spread(bytes, self.read_end * w, self.write_end * w, f);
        assert!(
            read_end.is_multiple_of(w) && write_end.is_multiple_of(w),
            "misaligned Pod in-place spread cursor"
        );
        self.read_end = read_end / w;
        self.write_end = write_end / w;
        out
    }

    /// Spreads one 64-slot word back-to-front in `G` groups of `N` slots
    /// (`N * G == 64`). For each group from `G - 1` down to `0`, loads the `N`
    /// initialized dense elements ending at the current read cursor, passes
    /// them and the `N`-bit mask slice to `f`, stores the resulting `N`
    /// elements to the group's destination slots, and rewinds the read cursor
    /// by `bits.count_ones()`.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    #[expect(
        unsafe_code,
        reason = "back-to-front unaligned block read/write inside verified spread bounds"
    )]
    pub(crate) fn spread_word_back<const N: usize, const G: usize>(
        &mut self,
        word: u64,
        mut f: impl FnMut(&[T; N], usize) -> [T; N],
    ) {
        const { assert!(N * G == 64 && N >= 1 && N <= 8) };
        let ones_total = word.count_ones() as usize;
        let base = self
            .write_end
            .checked_sub(64)
            .expect("in-place spread word past start");
        let first = self
            .read_end
            .checked_sub(ones_total)
            .expect("in-place spread underflow");
        assert!(first >= N && first <= base && self.read_end <= self.write_end);
        let bits_mask = (1u64 << N) - 1;
        let mut k = self.read_end;
        let ptr = self.buf.as_mut_ptr();
        for g in (0..G).rev() {
            let bits = ((word >> (g * N)) & bits_mask) as usize;
            // SAFETY: [local] `N <= first <= k <= base + (g + 1) * N <= self.buf.len()`,
            // and prior groups only wrote `>= base + (g + 1) * N >= k`, so `k - N..k`
            // remains initialized.
            let dense = unsafe { ptr.add(k - N).cast::<[T; N]>().read_unaligned() };
            let out = f(&dense, bits);
            // SAFETY: [local] `base + (g + 1) * N <= self.write_end <= self.buf.len()`.
            unsafe {
                ptr.add(base + g * N).cast::<[T; N]>().write_unaligned(out);
            }
            k -= bits.count_ones() as usize;
        }
        debug_assert_eq!(k, first);
        self.read_end = first;
        self.write_end = base;
    }

    /// Spreads `width` (`<= 64`) trailing slots back-to-front using `default`
    /// for null bits.
    #[inline(always)]
    #[expect(
        unsafe_code,
        reason = "back-to-front element read/write inside verified spread bounds"
    )]
    pub(crate) fn spread_bits_back(&mut self, word: u64, width: usize, default: T) {
        let Some((masked, ones, base, first)) =
            spread_window_bounds(self.write_end, self.read_end, word, width, 0)
        else {
            return;
        };
        if ones == width {
            if first != base {
                self.buf.copy_within(first..self.read_end, base);
            }
        } else if ones == 0 {
            self.buf[base..self.write_end].fill(MaybeUninit::new(default));
        } else if width == 64 && first > 0 {
            let ptr = self.buf.as_mut_ptr();
            let mut i = self.read_end;
            for c in (0..8).rev() {
                let byte = masked >> (8 * c);
                for j in (0..8).rev() {
                    let bit = (byte >> j) & 1;
                    // SAFETY: [local] `1 <= first <= i <= base + 8 * c + j + 1 <= self.buf.len()`
                    // and `0..i` remains initialized.
                    let v = unsafe { ptr.add(i - 1).read().assume_init() };
                    i -= bit as usize;
                    let slot = if bit != 0 { v } else { default };
                    // SAFETY: [local] `base + 8 * c + j < self.write_end <= self.buf.len()`.
                    unsafe { ptr.add(base + 8 * c + j).write(MaybeUninit::new(slot)) };
                }
            }
            debug_assert_eq!(i, first);
        } else {
            let ptr = self.buf.as_mut_ptr();
            let mut i = self.read_end;
            for j in (0..width).rev() {
                let bit = (masked >> j) & 1;
                let slot = if bit != 0 {
                    i -= 1;
                    // SAFETY: [local] `first <= i <= base + j < self.write_end` and `0..=i` is initialized.
                    unsafe { ptr.add(i).read().assume_init() }
                } else {
                    default
                };
                // SAFETY: [local] `base + j < self.write_end <= self.buf.len()`.
                unsafe { ptr.add(base + j).write(MaybeUninit::new(slot)) };
            }
            debug_assert_eq!(i, first);
        }
        self.read_end = first;
        self.write_end = base;
    }

    /// Spreads `width` (`<= 64`) trailing offset slots back-to-front, repeating
    /// the preceding offset at null slots while keeping the leading start
    /// offset at index `0`.
    #[inline(always)]
    #[expect(
        unsafe_code,
        reason = "back-to-front offset read/write inside verified spread bounds"
    )]
    pub(crate) fn spread_offsets_bits_back(&mut self, word: u64, width: usize) {
        let Some((masked, ones, base, first)) =
            spread_window_bounds(self.write_end, self.read_end, word, width, 1)
        else {
            return;
        };
        if ones == width {
            if first != base {
                self.buf.copy_within(first..self.read_end, base);
            }
        } else if ones == 0 {
            // SAFETY: [local] `1 <= self.read_end`, so `self.read_end - 1` is initialized.
            let fill = unsafe { self.buf[self.read_end - 1].assume_init() };
            self.buf[base..self.write_end].fill(MaybeUninit::new(fill));
        } else {
            let ptr = self.buf.as_mut_ptr();
            let mut i = self.read_end - 1;
            for j in (0..width).rev() {
                // SAFETY: [local] `first - 1 <= i <= base + j < self.write_end` and `0..=i` is initialized.
                let v = unsafe { ptr.add(i).read().assume_init() };
                // SAFETY: [local] `base + j < self.write_end <= self.buf.len()`.
                unsafe { ptr.add(base + j).write(MaybeUninit::new(v)) };
                i -= ((masked >> j) & 1) as usize;
            }
            debug_assert_eq!(i, first - 1);
        }
        self.read_end = first;
        self.write_end = base;
    }
}

impl InPlaceSpread<'_, u8> {
    /// Views this byte spread region as 1-aligned `Pod` elements of type `O`.
    #[inline(always)]
    #[expect(
        unsafe_code,
        reason = "reinterpret 1-aligned Pod byte slice for unaligned spread"
    )]
    pub(crate) fn with_unaligned_pod<O: Pod, R>(
        &mut self,
        f: impl FnOnce(&mut InPlaceSpread<'_, O>) -> R,
    ) -> R {
        assert!(align_of::<O>() == 1 && size_of::<O>() > 0);
        let w = size_of::<O>();
        assert!(
            self.buf.len().is_multiple_of(w)
                && self.read_end.is_multiple_of(w)
                && self.write_end.is_multiple_of(w),
            "misaligned byte spread for unaligned Pod"
        );
        let slot_len = self.buf.len() / w;
        // SAFETY: [local] `align_of::<O>() == 1`, `self.buf.len()` is a multiple of `w`,
        // and `O: Pod` has no uninit padding bytes.
        let slots = unsafe {
            std::slice::from_raw_parts_mut(self.buf.as_mut_ptr().cast::<MaybeUninit<O>>(), slot_len)
        };
        let (read_end, write_end, out) =
            run_sub_spread(slots, self.read_end / w, self.write_end / w, f);
        self.read_end = read_end * w;
        self.write_end = write_end * w;
        out
    }
}

/// Reserves space in `vec` to expand `vec[start..]` from its current dense
/// length to `total` elements in place via [`InPlaceSpread`], committing
/// `start + total` once the dense prefix and spread suffix meet.
#[inline(always)]
#[expect(
    unsafe_code,
    reason = "expose Vec spare tail as MaybeUninit and commit verified spread length"
)]
pub(crate) fn try_spread_in_place<T: Copy>(
    vec: &mut Vec<T>,
    start: usize,
    total: usize,
    f: impl FnOnce(&mut InPlaceSpread<'_, T>),
) -> Result<()> {
    let dense = vec.len().checked_sub(start).expect("spread start past Vec");
    let extra = total
        .checked_sub(dense)
        .expect("spread total smaller than dense length");
    let new_len = start.checked_add(total).ok_or_else(|| {
        ParquetError::general_fmt(format_args!("spread length {start} + {total} overflows"))
    })?;
    reserve(vec, extra)?;
    assert!(vec.capacity() >= new_len);
    // SAFETY: [local] `start <= vec.len()` and `vec.capacity() >= new_len`,
    // and `T: Copy` ensures `vec[..start + dense]` remains initialized on unwind.
    let buf = unsafe {
        std::slice::from_raw_parts_mut(vec.as_mut_ptr().add(start).cast::<MaybeUninit<T>>(), total)
    };
    let (read_end, write_end, ()) = run_sub_spread(buf, dense, total, f);
    assert_eq!(read_end, write_end, "incomplete in-place spread");
    // SAFETY: [invariant] `read_end == write_end` verifies `0..read_end` (untouched dense
    // prefix) and `write_end..total` (spread suffix) meet, initializing all `total` slots.
    unsafe { vec.set_len(new_len) };
    Ok(())
}
