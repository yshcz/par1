//! PLAIN decoding of fixed-width values and booleans into the buffers of Arrow
//! arrays, under the [decoding contract](crate#decoding-contract).
//!
//! Every decoder reads `n` values from the front of an unaligned byte slice,
//! appends them to a `Vec` through its spare capacity (no zero-fill first),
//! and returns the number of bytes it consumed. A count of values is checked
//! against the bytes present before anything is reserved for it.
//!
//! The Arrow types and the kernel that decodes each, from the physical type
//! of the column (conversions follow the arrow-rs reader):
//!
//! | Physical type | Arrow type | Kernel |
//! | --- | --- | --- |
//! | INT32 | Int32, Date32, Time32, Decimal32 | [`decode::<i32>`](decode) |
//! | INT32 | UInt32 (reinterpreted) | [`decode::<u32>`](decode) |
//! | INT32 | Int8, Int16, UInt8, UInt16 (truncated, `v as _`) | [`decode_map`] |
//! | INT32 | Int64, Timestamp, Decimal64, Decimal128 (widened) | [`decode_map`] |
//! | INT32 | Date64 (`v as i64 * 86_400_000`, which cannot overflow) | [`decode_map`] |
//! | INT32 | Decimal256 (`i256::from_i128(v as i128)`) | [`decode_map`] |
//! | INT64 | Int64, Date64, Time64, Timestamp, Duration, Decimal64 | [`decode::<i64>`](decode) |
//! | INT64 | UInt64 (reinterpreted) | [`decode::<u64>`](decode) |
//! | INT64 | Decimal128, Decimal256 (widened) | [`decode_map`] |
//! | FLOAT, DOUBLE | Float32, Float64 | [`decode`] |
//! | INT96 | Timestamp | [`decode_int96`] |
//! | BOOLEAN | Boolean | [`decode_bool`] |
//! | FIXED_LEN_BYTE_ARRAY | FixedSizeBinary | [`decode_fixed_binary`] |
//! | FIXED_LEN_BYTE_ARRAY(2) | Float16, as its `u16` bits | [`decode::<u16>`](decode) |
//! | FIXED_LEN_BYTE_ARRAY | Decimal32 to Decimal256 | [`decode_decimal`] |
//! | FIXED_LEN_BYTE_ARRAY(12) | Interval | [`decode_fixed_map`] |
//! | BYTE_ARRAY | Decimal32 to Decimal256 | [`super::decode_bytes::decode_decimals`] |
//!
//! [`decode_map_spaced`] decodes straight into the slots of a nullable
//! array, with `T::default()` at the null slots.

#[cfg(test)]
use arrow_buffer::i256;
use par1_format::errors::{ParquetError, Result};
use par1_ir::Mask;
use par1_ir::bit::BitChunks;
use par1_ir::bitmap::BitBufferBuilder;

use super::PlainValue;
use crate::buffers::reserve;
use crate::spread::{exact_mask, scatter, scatter_dense};
use crate::validity::{compact, count_set_bits};

/// The number of bytes of `n` values of `width` bytes, or an error if
/// `input` is shorter.
#[inline]
fn bytes_of(input: &[u8], n: usize, width: usize) -> Result<usize> {
    n.checked_mul(width)
        .filter(|&b| b <= input.len())
        .ok_or_else(|| {
            ParquetError::EOF(format!(
                "{n} PLAIN values of {width} bytes in {} bytes",
                input.len()
            ))
        })
}

/// Reads value `i` of the PLAIN values at `src`.
///
/// # Safety
///
/// `src` is readable for `i + 1` values of `P`.
#[inline(always)]
unsafe fn read<P: PlainValue>(src: *const u8, i: usize) -> P {
    // SAFETY: as the caller guarantees; any bytes are a `P::PlainBytes`
    P::from_plain_bytes(unsafe {
        src.add(i * size_of::<P::PlainBytes>())
            .cast::<P::PlainBytes>()
            .read_unaligned()
    })
}

/// Appends the `n` PLAIN values of `T` at the front of `input` to `out`, and
/// returns the number of bytes consumed.
///
/// On a little-endian target this is one `memcpy`.
pub fn decode<T: PlainValue>(input: &[u8], n: usize, out: &mut Vec<T>) -> Result<usize> {
    #[cfg(target_endian = "little")]
    {
        const { assert!(size_of::<T>() == size_of::<T::PlainBytes>()) };
        let bytes = bytes_of(input, n, size_of::<T>())?;
        reserve(out, n)?;
        // SAFETY: `input` has the `bytes` of `n` values, which the reserve
        // makes room for; the bytes of a little-endian `T` are its value, and
        // any bytes are a value of the sealed `T`
        unsafe {
            std::ptr::copy_nonoverlapping(
                input.as_ptr(),
                out.spare_capacity_mut().as_mut_ptr().cast::<u8>(),
                bytes,
            );
            out.set_len(out.len() + n);
        }
        Ok(bytes)
    }

    #[cfg(not(target_endian = "little"))]
    decode_map(input, n, out, |v: T| v)
}

/// Appends the PLAIN values selected by `mask` in row order. The mask has
/// one bit for each input value, including values not selected. Returns the
/// bytes consumed by all these values. `input` need not be aligned.
#[inline]
pub fn decode_compacted<T: PlainValue>(
    input: &[u8],
    mask: &BitChunks<'_>,
    out: &mut Vec<T>,
) -> Result<usize> {
    const COPY: bool = cfg!(target_endian = "little");
    let n = mask.chunk_len() * 64 + mask.remainder_len();
    let bytes = bytes_of(input, n, size_of::<T::PlainBytes>())?;
    let selected = count_set_bits(mask);
    if selected == 0 {
        return Ok(bytes);
    }
    if selected == n {
        return decode(input, n, out);
    }
    let values = T::plain_chunks(&input[..bytes]);
    reserve(out, selected)?;
    let spare = out.spare_capacity_mut();
    let dst = spare.as_mut_ptr().cast::<T>();
    // SAFETY: `values` and `mask` have the same length, `dst` does not alias
    // `values`, and `spare` is writable for at least `selected` values. On
    // little-endian targets the sealed `T` has the same bytes as its PLAIN
    // representation.
    let written = unsafe {
        compact::<T::PlainBytes, T, COPY>(mask, spare.len(), values, dst, T::from_plain_bytes)
    };
    debug_assert_eq!(written, selected);
    // SAFETY: `compact` initialized the `written` values after the length.
    unsafe { out.set_len(out.len() + written) };
    Ok(bytes)
}

/// Appends `f(v)` for each of the `n` PLAIN values `v` of `P` at the front of
/// `input` to `out`, and returns the number of bytes consumed.
///
/// For the casts of INT32 and INT64 to the narrower or wider Arrow types,
/// such as `|v: i32| v as i8` or `|v: i64| v as i128`.
#[inline]
pub fn decode_map<P: PlainValue, T>(
    input: &[u8],
    n: usize,
    out: &mut Vec<T>,
    f: impl Fn(P) -> T,
) -> Result<usize> {
    let bytes = bytes_of(input, n, size_of::<P::PlainBytes>())?;
    reserve(out, n)?;
    let src = input.as_ptr();
    for (i, d) in out.spare_capacity_mut()[..n].iter_mut().enumerate() {
        // SAFETY: `i < n`, whose values `input` has
        d.write(f(unsafe { read::<P>(src, i) }));
    }
    // SAFETY: the loop initialized `n` values after the length
    unsafe { out.set_len(out.len() + n) };
    Ok(bytes)
}

/// Appends one value per slot of `validity` to `out`: `f(v)` of the next
/// PLAIN value `v` of `P` from the front of `input` at a valid slot, and
/// `T::default()` at a null slot. Returns the number of bytes consumed, those
/// of `validity.valid_count()` values.
#[inline]
pub fn decode_map_spaced<P: PlainValue, T: Copy + Default>(
    input: &[u8],
    validity: &Mask<'_>,
    out: &mut Vec<T>,
    f: impl Fn(P) -> T,
) -> Result<usize> {
    let validity = &exact_mask(validity)?;
    let bytes = bytes_of(input, validity.valid_count(), size_of::<P::PlainBytes>())?;
    let len = validity.len();
    reserve(out, len)?;
    let src = input.as_ptr();
    let dst = out.spare_capacity_mut().as_mut_ptr().cast::<T>();
    // SAFETY: the reserve makes `dst` writable for `len` values, and `input`
    // has `valid` values
    unsafe { scatter(validity, dst, |k| f(read::<P>(src, k))) };
    // SAFETY: `scatter` initialized `len` values after the length
    unsafe { out.set_len(out.len() + len) };
    Ok(bytes)
}

/// [`decode_map_spaced`] without a conversion.
pub fn decode_spaced<T: PlainValue + Default>(
    input: &[u8],
    validity: &Mask<'_>,
    out: &mut Vec<T>,
) -> Result<usize> {
    #[cfg(target_endian = "little")]
    {
        const { assert!(size_of::<T>() == size_of::<T::PlainBytes>()) };
        let validity = &exact_mask(validity)?;
        let bytes = bytes_of(input, validity.valid_count(), size_of::<T>())?;
        let len = validity.len();
        reserve(out, len)?;
        let dst = out.spare_capacity_mut().as_mut_ptr().cast::<T>();
        // SAFETY: the reserve makes `dst` writable for `len` values, and
        // `input` has `valid` values, whose little-endian bytes are their
        // values, as any bytes are of the sealed `T`
        unsafe { scatter_dense(validity, dst, input.as_ptr().cast::<T>()) };
        // SAFETY: `scatter_dense` initialized `len` values after the length
        unsafe { out.set_len(out.len() + len) };
        Ok(bytes)
    }

    #[cfg(not(target_endian = "little"))]
    decode_map_spaced(input, validity, out, |v: T| v)
}

/// Appends the `n` PLAIN `FIXED_LEN_BYTE_ARRAY` values of `width` bytes at the
/// front of `input` to `out`, the values buffer of a `FixedSizeBinary`
/// array, and returns the number of bytes consumed.
pub fn decode_fixed_binary(
    input: &[u8],
    n: usize,
    width: usize,
    out: &mut Vec<u8>,
) -> Result<usize> {
    let bytes = bytes_of(input, n, width)?;
    reserve(out, bytes)?;
    out.extend_from_slice(&input[..bytes]);
    Ok(bytes)
}

/// Appends `f(v)` for each of the `n` PLAIN `FIXED_LEN_BYTE_ARRAY` values `v`
/// of `W` (at least 1) bytes at the front of `input` to `out`, and returns the
/// number of bytes consumed.
///
/// For intervals, `|v: [u8; 12]| i32::from_le_bytes(v[..4].try_into().unwrap())`
/// is `YearMonth`, and the days of bytes `4..8` and milliseconds of bytes
/// `8..12` are `DayTime`.
#[inline]
pub fn decode_fixed_map<const W: usize, T>(
    input: &[u8],
    n: usize,
    out: &mut Vec<T>,
    mut f: impl FnMut([u8; W]) -> T,
) -> Result<usize> {
    const { assert!(W > 0) };
    let bytes = bytes_of(input, n, W)?;
    let (values, _) = input[..bytes].as_chunks::<W>();
    reserve(out, n)?;
    for (d, &v) in out.spare_capacity_mut()[..n].iter_mut().zip(values) {
        d.write(f(v));
    }
    // SAFETY: `values` has `n` values, so the loop initialized `n` values
    // after the length
    unsafe { out.set_len(out.len() + n) };
    Ok(bytes)
}

mod private {
    use par1_format::errors::Result;

    pub trait Decimal: Sized {
        /// The value of the big-endian two's complement bytes `b`,
        /// sign-extended: 0 if `b` is empty, and the value of its last
        /// `size_of::<Self>()` bytes if it is longer.
        fn from_be_tail(b: &[u8]) -> Self;

        /// [`super::decode_decimal`].
        fn decode_be(input: &[u8], n: usize, width: usize, out: &mut Vec<Self>) -> Result<usize>;
    }
}

/// A decoded decimal: `i32`, `i64`, `i128`, native 256-bit limbs, or 32
/// sign-extended big-endian bytes.
pub trait DecimalNative: private::Decimal + Copy + Default + 'static {}

/// The most bytes a decimal value may take, here and in the readers: twice
/// the 32 of a `Decimal256`. No writer writes a longer one; refusing it
/// bounds what a value costs to convert, a few bytes of a
/// `DELTA_BYTE_ARRAY` page standing for a value of any length.
pub const MAX_DECIMAL_LEN: usize = 64;

/// The value of the big-endian two's complement bytes `b` as `T`, or `None`
/// if they are longer than [`MAX_DECIMAL_LEN`], or than `T` with extra
/// leading bytes that are not pure sign extension. An empty `b` is zero.
#[inline]
pub(crate) fn decimal_from_be<T: DecimalNative>(b: &[u8]) -> Option<T> {
    if b.len() > MAX_DECIMAL_LEN {
        return None;
    }
    if let Some(extra) = b.len().checked_sub(size_of::<T>()).filter(|&e| e > 0) {
        let (high, low) = b.split_at(extra);
        let sign = if low.first().is_some_and(|&x| x & 0x80 != 0) {
            0xff
        } else {
            0
        };
        if high.iter().any(|&h| h != sign) {
            return None;
        }
    }
    Some(T::from_be_tail(b))
}

/// The error of a decimal of `len` bytes that [`decimal_from_be`] refused.
#[cold]
pub(crate) fn decimal_error<T>(len: usize) -> ParquetError {
    match len > MAX_DECIMAL_LEN {
        true => ParquetError::General(format!(
            "decimal of {len} bytes, longer than the {MAX_DECIMAL_LEN} a decimal may take"
        )),
        false => ParquetError::General(format!(
            "decimal of {len} bytes overflows {} bytes",
            size_of::<T>()
        )),
    }
}

/// [`decode_decimal`] of decimals wider than `T`.
fn decode_wide<T: DecimalNative>(
    input: &[u8],
    n: usize,
    width: usize,
    out: &mut Vec<T>,
) -> Result<usize> {
    if width == 0 {
        return Err(ParquetError::General("decimal of 0 bytes".to_string()));
    }

    let bytes = bytes_of(input, n, width)?;
    reserve(out, n)?;
    let dst = &mut out.spare_capacity_mut()[..n];
    for (d, b) in dst.iter_mut().zip(input[..bytes].chunks_exact(width)) {
        d.write(decimal_from_be(b).ok_or_else(|| decimal_error::<T>(width))?);
    }
    // SAFETY: `input[..bytes]` has `n` chunks of `width > 0` bytes, so the loop
    // initialized `n` values after the length
    unsafe { out.set_len(out.len() + n) };
    Ok(bytes)
}

macro_rules! decimal_native {
    ($t:ty, [$($w:literal),*]) => {
        impl DecimalNative for $t {}

        impl private::Decimal for $t {
            #[inline]
            fn from_be_tail(b: &[u8]) -> Self {
                const SIZE: usize = size_of::<$t>();
                let b = &b[b.len().saturating_sub(SIZE)..];
                let sign = if b.first().is_some_and(|&x| x & 0x80 != 0) { 0xff } else { 0 };
                let mut buf = [sign; SIZE];
                buf[SIZE - b.len()..].copy_from_slice(b);
                <$t>::from_be_bytes(buf)
            }

            fn decode_be(
                input: &[u8],
                n: usize,
                width: usize,
                out: &mut Vec<Self>,
            ) -> Result<usize> {
                match width {
                    $($w => decode_fixed_map::<$w, $t>(input, n, out, |b| {
                        let mut buf = [0u8; size_of::<$t>()];
                        buf[..$w].copy_from_slice(&b);
                        <$t>::from_be_bytes(buf) >> (8 * (size_of::<$t>() - $w)) as u8
                    }),)*
                    _ => decode_wide(input, n, width, out),
                }
            }
        }
    };
}

decimal_native!(i32, [1, 2, 3, 4]);
decimal_native!(i64, [1, 2, 3, 4, 5, 6, 7, 8]);
decimal_native!(
    i128,
    [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
);
impl DecimalNative for [u8; 32] {}

impl private::Decimal for [u8; 32] {
    fn from_be_tail(b: &[u8]) -> Self {
        let b = &b[b.len().saturating_sub(32)..];
        let sign = if b.first().is_some_and(|&x| x & 0x80 != 0) {
            0xff
        } else {
            0
        };
        let mut bytes = [sign; 32];
        bytes[32 - b.len()..].copy_from_slice(b);
        bytes
    }

    fn decode_be(input: &[u8], n: usize, width: usize, out: &mut Vec<Self>) -> Result<usize> {
        decode_wide(input, n, width, out)
    }
}

impl DecimalNative for par1_ir::column::Int256 {}

impl private::Decimal for par1_ir::column::Int256 {
    #[inline]
    fn from_be_tail(b: &[u8]) -> Self {
        let bytes = <[u8; 32] as private::Decimal>::from_be_tail(b);
        let (high, low) = bytes.split_at(16);
        Self {
            low: u128::from_be_bytes(low.try_into().expect("16 bytes")),
            high: i128::from_be_bytes(high.try_into().expect("16 bytes")),
        }
    }

    fn decode_be(input: &[u8], n: usize, width: usize, out: &mut Vec<Self>) -> Result<usize> {
        decode_wide(input, n, width, out)
    }
}

/// Appends the `n` PLAIN `FIXED_LEN_BYTE_ARRAY` decimals of `width` bytes at
/// the front of `input`, big-endian two's complement, to `out` as `T`, and
/// returns the number of bytes consumed.
///
/// A decimal wider than `T` is accepted when its extra leading bytes only
/// repeat the sign, as for `decimal(10, 2)` in 17 bytes, and is an error
/// otherwise; a `width` of 0 is an error.
pub fn decode_decimal<T: DecimalNative>(
    input: &[u8],
    n: usize,
    width: usize,
    out: &mut Vec<T>,
) -> Result<usize> {
    T::decode_be(input, n, width, out)
}

/// The unit of the timestamps decoded from INT96.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Int96Unit {
    /// Seconds since the Unix epoch.
    Second,
    /// Milliseconds since the Unix epoch.
    Millisecond,
    /// Microseconds since the Unix epoch.
    Microsecond,
    /// Nanoseconds since the Unix epoch.
    Nanosecond,
}

/// The Julian day of 1970-01-01.
const JULIAN_DAY_OF_EPOCH: i64 = 2_440_588;

impl Int96Unit {
    /// Units per day, and nanoseconds per unit.
    const fn scale(self) -> (i64, i64) {
        match self {
            Self::Second => (86_400, 1_000_000_000),
            Self::Millisecond => (86_400_000, 1_000_000),
            Self::Microsecond => (86_400_000_000, 1_000),
            Self::Nanosecond => (86_400_000_000_000, 1),
        }
    }
}

/// The day and the nanoseconds of an INT96 timestamp, as arrow-rs reads them:
/// the nanoseconds are the first 8 bytes as an `i64`, the Julian day the last
/// 4 as an `i32`.
#[inline(always)]
fn int96_parts(b: [u8; 12]) -> (i64, i64) {
    let (nanos, day) = b.split_at(8);
    let nanos = i64::from_le_bytes(nanos.try_into().unwrap());
    let day = i32::from_le_bytes(day.try_into().unwrap());
    (day as i64 - JULIAN_DAY_OF_EPOCH, nanos)
}

/// Appends the `n` PLAIN INT96 timestamps at the front of `input` to `out` as
/// `i64`s in `unit` since the epoch, and returns the number of bytes
/// consumed.
///
/// The value is `(day - 2_440_588) * units_per_day + nanos / nanos_per_unit`
/// with wrapping multiplication and addition and a division truncated toward
/// zero, exactly as the arrow-rs reader computes it (`Int96::to_nanos` and
/// its siblings): a timestamp outside the range of `i64` in `unit` (for
/// nanoseconds, before 1677-09-21 or after 2262-04-11) wraps silently to a
/// wrong value, and nanoseconds of day outside `0..86_400 * 10^9`, negative
/// ones included, are added as they are.
pub fn decode_int96(input: &[u8], n: usize, unit: Int96Unit, out: &mut Vec<i64>) -> Result<usize> {
    macro_rules! by_unit {
        ($($u:ident)*) => {
            match unit {
                $(Int96Unit::$u => {
                    const S: (i64, i64) = Int96Unit::$u.scale();
                    decode_fixed_map::<12, i64>(input, n, out, |b| {
                        let (day, nanos) = int96_parts(b);
                        day.wrapping_mul(S.0).wrapping_add(nanos / S.1)
                    })
                })*
            }
        };
    }
    by_unit!(Second Millisecond Microsecond Nanosecond)
}

/// Appends the `n` PLAIN booleans from bit `bit_offset` of `input`, bit-packed
/// LSB first, to `out`, and returns the bit position after them,
/// `bit_offset + n`.
pub fn decode_bool(
    input: &[u8],
    bit_offset: usize,
    n: usize,
    out: &mut BitBufferBuilder,
) -> Result<usize> {
    let end = bit_offset
        .checked_add(n)
        .filter(|&end| end.div_ceil(8) <= input.len())
        .ok_or_else(|| {
            ParquetError::EOF(format!(
                "{n} PLAIN booleans from bit {bit_offset} of {} bytes",
                input.len()
            ))
        })?;
    out.try_reserve(n)?;
    out.append_packed_range(bit_offset..end, input);
    Ok(end)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plain::encode;
    use crate::spread::tests::random_validity;
    use crate::test_sizes::{StdRng, or_miri, random_bytes};
    use rand::prelude::*;

    fn encoded<T: PlainValue>(values: &[T]) -> Vec<u8> {
        let mut page = Vec::new();
        encode(values, None, &mut page);
        page
    }

    fn check_round_trip<T>(seed: u64, value: impl Fn(&mut StdRng) -> T)
    where
        T: PlainValue + PartialEq + std::fmt::Debug,
    {
        let mut rng = StdRng::seed_from_u64(seed);
        for _ in 0..or_miri(200, 8) {
            let n = rng.random_range(0..300);
            let values: Vec<T> = (0..n).map(|_| value(&mut rng)).collect();
            let mut page = vec![0xa5; rng.random_range(0..3)];
            let skip_front = page.len();
            page.extend(encoded(&values));
            let tail = rng.random_range(0..9);
            page.extend(std::iter::repeat_n(0x5a, tail));
            let input = &page[skip_front..];

            let mut out = vec![value(&mut rng)];
            let first = out[0];
            let split = rng.random_range(0..=n);
            let a = decode(input, split, &mut out).unwrap();
            let b = decode(&input[a..], n - split, &mut out).unwrap();
            assert_eq!(a + b, n * T::WIDTH);
            assert_eq!(out[0], first);
            assert_eq!(&out[1..], values);

            let mut mapped = Vec::new();
            decode_map(input, n, &mut mapped, |v: T| v).unwrap();
            assert_eq!(mapped, values);

            if n > 0 {
                let short = &input[..n * T::WIDTH - 1];
                let mut out = Vec::new();
                assert!(decode(short, n, &mut out).is_err());
                assert!(decode_map(short, n, &mut out, |v: T| v).is_err());
                assert!(out.is_empty());
            }
        }
    }

    #[test]
    fn round_trips() {
        check_round_trip(1, |r| r.random::<i32>());
        check_round_trip(2, |r| r.random::<u32>());
        check_round_trip(3, |r| r.random::<i64>());
        check_round_trip(4, |r| r.random::<u64>());
        check_round_trip(5, |r| (r.random::<f32>() - 0.5) * 1e30);
        check_round_trip(6, |r| (r.random::<f64>() - 0.5) * 1e300);
    }

    fn check_compacted<T>(values: impl Fn(usize) -> T)
    where
        T: PlainValue + arrow_buffer::ArrowNativeType,
        T::PlainBytes: std::fmt::Debug + Eq,
    {
        let offsets = or_miri(&[0, 1, 7, 63, 73][..], &[0, 7, 63][..]);
        let lens = or_miri(
            &[0, 1, 63, 64, 65, 5 * 64 + 31][..],
            &[0, 1, 64, 65, 2 * 64 + 17][..],
        );
        let counts = or_miri(&[0, 16, 17, 63, 64][..], &[0, 17, 64][..]);
        for &offset in offsets {
            for &len in lens {
                for (shift, &count) in counts.iter().enumerate() {
                    let mut select: Vec<_> = (0..len)
                        .map(|i| (i * 17 + shift) % 64 < [count, 64, 0, 17, 63][i / 64 % 5])
                        .collect();
                    select.splice(..0, std::iter::repeat_n(true, offset));
                    select.extend([true; 7]);
                    let mask = arrow_buffer::BooleanBuffer::from(select);
                    let chunks = BitChunks::new(mask.values(), offset, len);
                    let first = values(3);
                    let values: Vec<T> = (0..len).map(&values).collect();
                    let mut page = vec![0xA5];
                    page.extend(encoded(&values));
                    let want: Vec<_> = std::iter::once(first.plain_bytes())
                        .chain(
                            (0..len)
                                .filter(|&i| mask.value(offset + i))
                                .map(|i| values[i].plain_bytes()),
                        )
                        .collect();
                    for spare in [0, 64] {
                        let mut out = Vec::with_capacity(want.len() + spare);
                        out.push(first);
                        let capacity = out.capacity();
                        assert_eq!(
                            decode_compacted(&page[1..], &chunks, &mut out).unwrap(),
                            len * T::WIDTH
                        );
                        assert_eq!(out.capacity(), capacity);
                        assert_eq!(
                            out.into_iter().map(T::plain_bytes).collect::<Vec<_>>(),
                            want
                        );
                    }
                    if len != 0 {
                        assert!(
                            decode_compacted::<T>(&page[1..page.len() - 1], &chunks, &mut vec![])
                                .is_err()
                        );
                    }
                }
            }
        }
    }

    fn check_compacted_types() {
        check_compacted(|i| (i as i32).wrapping_mul(21341));
        check_compacted(|i| (i as u64).wrapping_mul(0x1234_5678_9ABC_DEF0));
        check_compacted(|i| {
            f32::from_bits([0, 1 << 31, 0x7F80_0001, 0xFFC0_0042, i as u32][i % 5])
        });
        check_compacted(|i| {
            f64::from_bits(
                [
                    0,
                    1 << 63,
                    0x7FF0_0000_0000_0001,
                    0xFFF8_0000_0000_0042,
                    i as u64,
                ][i % 5],
            )
        });
    }

    #[test]
    fn compacted_matches_scalar() {
        check_compacted_types();
    }

    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    #[test]
    fn compacted_portable_matches_scalar() {
        crate::validity::PORTABLE.set(true);
        check_compacted_types();
        crate::validity::PORTABLE.set(false);
    }

    #[test]
    fn floats_keep_bits() {
        let values = [f32::NAN, -0.0, f32::INFINITY, f32::from_bits(1)];
        let page = encoded(&values);
        let mut out = Vec::new();
        decode::<f32>(&page, 4, &mut out).unwrap();
        assert!(
            out.iter()
                .zip(&values)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        let mut bits = Vec::new();
        decode::<u32>(&page, 4, &mut bits).unwrap();
        assert_eq!(bits[1], 0x8000_0000);
    }

    #[test]
    fn casts() {
        let values = [
            0i32,
            -1,
            127,
            128,
            -129,
            255,
            256,
            65_535,
            i32::MIN,
            i32::MAX,
        ];
        let page = encoded(&values);
        macro_rules! check {
            ($t:ty, $f:expr) => {{
                let mut out: Vec<$t> = Vec::new();
                decode_map(&page, values.len(), &mut out, $f).unwrap();
                let want: Vec<$t> = values.iter().map(|&v| $f(v)).collect();
                assert_eq!(out, want);
            }};
        }
        check!(i8, |v: i32| v as i8);
        check!(u8, |v: i32| v as u8);
        check!(i16, |v: i32| v as i16);
        check!(u16, |v: i32| v as u16);
        check!(i64, |v: i32| v as i64 * 86_400_000);
        check!(i128, |v: i32| v as i128);
        check!(i256, |v: i32| i256::from_i128(v as i128));

        let mut out = Vec::new();
        decode::<u32>(&page, values.len(), &mut out).unwrap();
        assert_eq!(out[1], u32::MAX);
        let mut out = Vec::new();
        decode_map(&page, 3, &mut out, |v: i32| v as i8).unwrap();
        assert_eq!(out, [0, -1, 127]);
        assert_eq!(i32::MIN as i64 * 86_400_000, -185_542_587_187_200_000);

        let wide = [i64::MIN, -1, 0, i64::MAX];
        let page = encoded(&wide);
        let mut out = Vec::new();
        decode_map(&page, 4, &mut out, |v: i64| i256::from_i128(v as i128)).unwrap();
        assert_eq!(out[0], i256::from_i128(i64::MIN as i128));
        let mut out = Vec::new();
        decode::<u64>(&page, 4, &mut out).unwrap();
        assert_eq!(out[1], u64::MAX);
    }

    #[test]
    fn float16_bits() {
        let bits: Vec<u16> = vec![0x3c00, 0x7e00, 0x8000, 1];
        let page: Vec<u8> = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
        let mut out = Vec::new();
        assert_eq!(decode::<u16>(&page, 4, &mut out).unwrap(), 8);
        assert_eq!(out, bits);
    }

    #[test]
    fn spaced_matches_spread() {
        let mut rng = StdRng::seed_from_u64(7);
        for _ in 0..or_miri(300, 12) {
            let n = rng.random_range(0..400);
            let (bits, shift, valid) = random_validity(&mut rng, n);
            let validity = Mask::new(&bits, shift, n).unwrap();
            let dense: Vec<i32> = (0..validity.valid_count()).map(|_| rng.random()).collect();
            let page = encoded(&dense);
            let mut out = vec![3i64];
            let used = decode_map_spaced(&page, &validity, &mut out, |v: i32| v as i64).unwrap();
            assert_eq!(used, page.len());
            let mut it = dense.iter();
            let want: Vec<i64> = valid
                .iter()
                .map(|&v| if v { *it.next().unwrap() as i64 } else { 0 })
                .collect();
            assert_eq!(&out[1..], want);

            let mut same = Vec::new();
            decode_spaced::<i32>(&page, &validity, &mut same).unwrap();
            assert!(same.iter().zip(&want).all(|(&a, &b)| a as i64 == b));

            if !dense.is_empty() {
                assert!(decode_spaced::<i32>(&page[1..], &validity, &mut same).is_err());
            }
        }
    }

    #[test]
    fn fixed_binary() {
        let mut rng = StdRng::seed_from_u64(8);
        for width in [0usize, 1, 3, 16, 33] {
            let n = rng.random_range(0..50);
            let page = random_bytes(&mut rng, n * width + 5);
            let mut out = vec![1u8];
            assert_eq!(
                decode_fixed_binary(&page, n, width, &mut out).unwrap(),
                n * width
            );
            assert_eq!(&out[1..], &page[..n * width]);
            if width > 0 {
                assert!(decode_fixed_binary(&page, n + 6, width, &mut out).is_err());
            }
        }
        // A huge count of empty values reads nothing and reserves nothing
        let mut out = Vec::new();
        assert_eq!(
            decode_fixed_binary(&[], usize::MAX, 0, &mut out).unwrap(),
            0
        );
        assert!(decode_fixed_binary(&[0; 8], usize::MAX / 2, 3, &mut out).is_err());
        assert!(decode::<i64>(&[0; 8], usize::MAX / 4, &mut Vec::new()).is_err());
    }

    #[test]
    fn intervals() {
        let mut page = Vec::new();
        for (m, d, ms) in [(1i32, 2i32, 3i32), (-1, i32::MAX, i32::MIN)] {
            page.extend(m.to_le_bytes());
            page.extend(d.to_le_bytes());
            page.extend(ms.to_le_bytes());
        }
        let mut months = Vec::new();
        decode_fixed_map(&page, 2, &mut months, |v: [u8; 12]| {
            i32::from_le_bytes(v[..4].try_into().unwrap())
        })
        .unwrap();
        assert_eq!(months, [1, -1]);
    }

    /// The big-endian two's complement bytes of `v` in `w` bytes, as the
    /// writer stores a decimal.
    fn be(v: i256, w: usize) -> Vec<u8> {
        v.to_be_bytes()[32 - w..].to_vec()
    }

    fn random_decimal(rng: &mut StdRng, w: usize) -> i256 {
        let bytes: [u8; 32] = rng.random();
        let v = i256::from_be_bytes(bytes);
        // Sign-extend from `w` bytes
        (v << (8 * (32 - w)) as u8) >> (8 * (32 - w)) as u8
    }

    #[test]
    fn decimals_of_every_width() {
        let mut rng = StdRng::seed_from_u64(9);
        for w in 1..=32 {
            let n = rng.random_range(0..or_miri(40, 12));
            let mut values: Vec<i256> = (0..n).map(|_| random_decimal(&mut rng, w)).collect();
            if n >= 2 {
                let top = i256::ONE << (8 * w - 1) as u8;
                values[0] = i256::ZERO.wrapping_sub(top);
                values[1] = top.wrapping_sub(i256::ONE);
            }
            let page: Vec<u8> = values.iter().flat_map(|&v| be(v, w)).collect();

            let mut wide = Vec::new();
            assert_eq!(
                decode_decimal::<[u8; 32]>(&page, n, w, &mut wide).unwrap(),
                n * w
            );
            assert!(
                wide.iter()
                    .copied()
                    .map(i256::from_be_bytes)
                    .eq(values.iter().copied())
            );

            // Values wider than the target fit if they only extend the sign
            let narrow = |out: &mut dyn FnMut() -> Result<Vec<i256>>, size: usize| {
                let shift = (8 * (32 - size)) as u8;
                let fits = values.iter().all(|&v| (v << shift) >> shift == v);
                match out() {
                    Ok(got) => {
                        assert!(fits);
                        assert_eq!(got, values);
                    }
                    Err(_) => assert!(!fits),
                }
            };
            narrow(
                &mut || {
                    let mut out = Vec::new();
                    decode_decimal::<i128>(&page, n, w, &mut out)?;
                    Ok(out.into_iter().map(i256::from_i128).collect())
                },
                16,
            );
            narrow(
                &mut || {
                    let mut out = Vec::new();
                    decode_decimal::<i64>(&page, n, w, &mut out)?;
                    Ok(out.into_iter().map(|v| i256::from_i128(v.into())).collect())
                },
                8,
            );
            narrow(
                &mut || {
                    let mut out = Vec::new();
                    decode_decimal::<i32>(&page, n, w, &mut out)?;
                    Ok(out.into_iter().map(|v| i256::from_i128(v.into())).collect())
                },
                4,
            );
            if n > 0 {
                assert!(decode_decimal::<[u8; 32]>(&page[1..], n, w, &mut wide).is_err());
            }
        }
        let mut out = Vec::new();
        assert!(decode_decimal::<i128>(&[0; 4], 1, 0, &mut out).is_err());
        let mut wide = Vec::new();
        decode_decimal::<[u8; 32]>(&[0xff; 40], 1, 33, &mut wide).unwrap();
        assert_eq!(wide, [[0xff; 32]]);
        assert!(decode_decimal::<[u8; 32]>(&[1; 40], 1, 33, &mut wide).is_err());
        assert_eq!(wide.len(), 1);
    }

    /// `decimal(10, 2)` in a `FIXED_LEN_BYTE_ARRAY(17)`, as some writers store
    /// it, into `i64` and `i32`.
    #[test]
    fn wide_fixed_decimals() {
        let values: [i64; 6] = [0, -1, 12_345_678_901, -99_999_999_999, i64::MIN, 1 << 40];
        let page: Vec<u8> = values
            .iter()
            .flat_map(|&v| be(i256::from_i128(v.into()), 17))
            .collect();
        let mut out = vec![7i64];
        assert_eq!(decode_decimal(&page, 6, 17, &mut out).unwrap(), 6 * 17);
        assert_eq!(out[1..], values);

        let small: [i32; 4] = [0, -1, i32::MAX, i32::MIN];
        let page: Vec<u8> = small
            .iter()
            .flat_map(|&v| be(i256::from_i128(v.into()), 17))
            .collect();
        let mut out = vec![7i32];
        decode_decimal(&page, 4, 17, &mut out).unwrap();
        assert_eq!(out[1..], small);

        // One value that does not fit leaves the output as it was
        let mut page = page;
        page.extend(be(i256::from_i128(i128::from(i32::MAX) + 1), 17));
        let mut out = vec![7i32];
        assert!(decode_decimal(&page, 5, 17, &mut out).is_err());
        assert_eq!(out, [7]);
    }

    /// The decoding contract: on every error the outputs are as they were, and no count
    /// panics.
    #[test]
    fn a_cached_count_cannot_authorize_spaced_reads() {
        let input = 25i32.to_le_bytes();
        let mask = Mask::with_valid(&[0b11], 0, 2, 1).unwrap();
        let mut out = vec![7i32];
        assert!(decode_spaced(&input, &mask, &mut out).is_err());
        assert!(decode_map_spaced(&input, &mask, &mut out, |v: i32| v).is_err());
        assert_eq!(out, [7]);
    }

    #[test]
    fn errors_leave_outputs_unchanged() {
        let page = [0u8; 50];
        let validity_bits = [0xffu8; 16];
        let validity = Mask::new(&validity_bits, 0, 100).unwrap();
        for n in [26, 51, usize::MAX / 16, usize::MAX / 4, usize::MAX] {
            let mut a = vec![1i64];
            assert!(decode::<i64>(&page, n, &mut a).is_err());
            assert!(decode_map(&page, n, &mut a, |v: i64| v).is_err());
            assert!(decode_int96(&page, n, Int96Unit::Second, &mut a).is_err());
            assert_eq!(a, [1]);
            let mut b = vec![1u8];
            assert!(decode_fixed_binary(&page, n, 2, &mut b).is_err());
            assert_eq!(b, [1]);
            let mut c = vec![1i128];
            assert!(decode_decimal(&page, n, 3, &mut c).is_err());
            assert!(decode_decimal(&page, n, 17, &mut c).is_err());
            assert!(decode_fixed_map(&page, n, &mut c, |v: [u8; 5]| v[0].into()).is_err());
            assert_eq!(c, [1]);
            let mut bits = BitBufferBuilder::new(0);
            bits.append(true);
            assert!(decode_bool(&page, 3, n.max(400), &mut bits).is_err());
            assert_eq!(bits.len(), 1);
        }
        let mut a = vec![1i64];
        assert!(decode_spaced::<i64>(&page, &validity, &mut a).is_err());
        assert!(decode_map_spaced(&page, &validity, &mut a, |v: i32| v.into()).is_err());
        assert_eq!(a, [1]);
        // Empty values take no bytes, however many
        let mut b = Vec::new();
        assert_eq!(decode_fixed_binary(&[], usize::MAX, 0, &mut b).unwrap(), 0);
    }

    /// The value arrow-rs computes for an INT96 timestamp.
    fn arrow_int96(b: [u8; 12], unit: Int96Unit) -> i64 {
        let data: Vec<u32> = b
            .chunks(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let day = data[2] as i32 as i64 - JULIAN_DAY_OF_EPOCH;
        let nanos = ((data[1] as i64) << 32) + data[0] as i64;
        match unit {
            Int96Unit::Second => day.wrapping_mul(86_400).wrapping_add(nanos / 1_000_000_000),
            Int96Unit::Millisecond => day.wrapping_mul(86_400_000).wrapping_add(nanos / 1_000_000),
            Int96Unit::Microsecond => day.wrapping_mul(86_400_000_000).wrapping_add(nanos / 1_000),
            Int96Unit::Nanosecond => day.wrapping_mul(86_400_000_000_000).wrapping_add(nanos),
        }
    }

    fn int96(day: i32, nanos: i64) -> [u8; 12] {
        let mut b = [0u8; 12];
        b[..8].copy_from_slice(&nanos.to_le_bytes());
        b[8..].copy_from_slice(&day.to_le_bytes());
        b
    }

    #[test]
    fn int96_matches_arrow() {
        let mut rng = StdRng::seed_from_u64(10);
        let units = [
            Int96Unit::Second,
            Int96Unit::Millisecond,
            Int96Unit::Microsecond,
            Int96Unit::Nanosecond,
        ];
        let mut values: Vec<[u8; 12]> = vec![
            int96(2_440_588, 0),
            int96(2_440_588, 86_399_999_999_999),
            int96(2_440_587, 1),
            int96(0, 0),
            int96(i32::MAX, i64::MAX),
            int96(i32::MIN, i64::MIN),
            int96(2_440_588, -1),
            // 2262-04-12, past the nanosecond range
            int96(2_440_588 + 106_752, 0),
        ];
        values.extend((0..200).map(|_| {
            if rng.random() {
                int96(
                    2_440_588 + rng.random_range(-200_000..200_000),
                    rng.random_range(0..86_400_000_000_000),
                )
            } else {
                rng.random()
            }
        }));
        let page = values.concat();
        for unit in units {
            let mut out = vec![5];
            assert_eq!(
                decode_int96(&page, values.len(), unit, &mut out).unwrap(),
                page.len()
            );
            let want: Vec<i64> = values.iter().map(|&b| arrow_int96(b, unit)).collect();
            assert_eq!(&out[1..], want);

            assert!(decode_int96(&page[..11], 1, unit, &mut out).is_err());
        }
        let mut out = Vec::new();
        decode_int96(
            &int96(2_440_589, 1_500),
            1,
            Int96Unit::Microsecond,
            &mut out,
        )
        .unwrap();
        assert_eq!(out, [86_400_000_001]);
    }

    #[test]
    fn booleans() {
        let mut rng = StdRng::seed_from_u64(11);
        for _ in 0..or_miri(500, 20) {
            let n = rng.random_range(0..300);
            let bools: Vec<bool> = (0..n).map(|_| rng.random()).collect();
            let lead = rng.random_range(0..20);
            let mut page = BitBufferBuilder::new(lead + n);
            page.append_n(lead, true);
            page.append_slice(&bools);
            let page = page.as_slice().to_vec();

            let have = rng.random_range(0..20);
            let mut out = BitBufferBuilder::new(0);
            out.append_n(have, true);
            let split = rng.random_range(0..=n);
            let mid = decode_bool(&page, lead, split, &mut out).unwrap();
            assert_eq!(mid, lead + split);
            assert_eq!(
                decode_bool(&page, mid, n - split, &mut out).unwrap(),
                lead + n
            );
            let got = out;
            assert_eq!(got.len(), have + n);
            assert!((0..have).all(|i| got.get_bit(i)));
            assert!((0..n).all(|i| got.get_bit(have + i) == bools[i]));

            let mut out = BitBufferBuilder::new(0);
            let too_many = page.len() * 8 - lead + 1;
            assert!(decode_bool(&page, lead, too_many, &mut out).is_err());
            assert!(out.is_empty());
        }
        let mut out = BitBufferBuilder::new(0);
        assert!(decode_bool(&[0], usize::MAX, 2, &mut out).is_err());
        assert!(decode_bool(&[0], 0, usize::MAX, &mut out).is_err());
    }

    #[test]
    fn truncation_at_every_prefix() {
        let values: Vec<i64> = (0..9).map(|i| i * 0x0101_0101_0101).collect();
        let page = encoded(&values);
        for cut in 0..page.len() {
            let n = cut / 8;
            let mut out = Vec::new();
            assert_eq!(decode::<i64>(&page[..cut], n, &mut out).unwrap(), n * 8);
            assert!(decode::<i64>(&page[..cut], n + 1, &mut out).is_err());
            assert!(decode_int96(&page[..cut], cut / 12 + 1, Int96Unit::Second, &mut out).is_err());
            assert!(decode_decimal::<i128>(&page[..cut], cut / 5 + 1, 5, &mut Vec::new()).is_err());
        }
    }
}
