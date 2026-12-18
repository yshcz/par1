//! Checked allocation helpers and initialization cursors for growing decoder
//! outputs without panicking or aborting.

mod alloc;
mod cursor;

use std::convert::Infallible;

use par1_format::errors::{ParquetError, Result};
use par1_ir::Pod;

#[cfg(test)]
pub(crate) use alloc::HUGE_RESERVATIONS_FAIL;
pub(crate) use alloc::{
    alloc_error, is_erased_width, max_offset, offset_room, past_source, reserve, stale_offsets,
};
pub(crate) use cursor::{InitCursor, commit_spare, overwrite_slice};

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
