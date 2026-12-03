//! The PLAIN `FIXED_LEN_BYTE_ARRAY` values of Arrow arrays: fixed-size binary
//! as is, decimals as big-endian two's complement truncated to the column's
//! length, `Float16` as its little-endian bits, and intervals as 12 bytes of
//! months, days and milliseconds.
//!
//! Conversions are monomorphized per value length, so that each value is a
//! byte swap and fixed-size stores.

use arrow_array::types::{
    Decimal128Type, Decimal256Type, Float16Type, IntervalDayTimeType, IntervalYearMonthType,
};
use arrow_array::{Array, ArrowPrimitiveType, FixedSizeBinaryArray, PrimitiveArray};
use arrow_buffer::NullBuffer;
use arrow_schema::{DataType, IntervalUnit};
use par1_format::errors::Result;

use super::super::values::{AppendFn, downcast};
use par1_kernel::plain::{Selection, encode_mapped};
use par1_kernel::validity::valid_runs;

/// Returns the PLAIN values of `array[offset..offset + len]`, which has no
/// nulls, if the array stores them as they are.
pub(crate) type BorrowFn = for<'a> fn(&'a dyn Array, usize, usize) -> Result<&'a [u8]>;

/// Returns the values of `array[offset..offset + len]` of a 16-byte decimal
/// array, as `i128`s.
pub(crate) type NativeFn = for<'a> fn(&'a dyn Array, usize, usize) -> Result<&'a [i128]>;

/// How to read one Arrow type into values of `width` bytes.
#[derive(Clone, Copy)]
pub(crate) struct FlbaInput {
    pub(crate) append: AppendFn,
    pub(crate) borrow: Option<BorrowFn>,
    /// For `Decimal128` in 16 bytes, whose PLAIN values are the big-endian
    /// bytes of the `i128`s.
    pub(crate) native: Option<NativeFn>,
}

/// Calls `$f::<W>` with the literal `W` that equals `$w`, among `$n`, or
/// returns `None`.
macro_rules! by_width {
    ($w:expr, $f:ident, [$($n:literal),*]) => {
        match $w {
            $($n => Some($f::<$n> as _),)*
            _ => None,
        }
    };
}
pub(crate) use by_width;

/// Byte width required for a decimal of `precision` digits.
pub(crate) fn decimal_length(precision: u8) -> usize {
    (((10.0_f64.powi(precision as i32) + 1.0).log2() + 1.0) / 8.0).ceil() as usize
}

impl FlbaInput {
    /// The input of `data_type` in a column of `width`-byte values, or `None`
    /// if this writer cannot store it there.
    pub(crate) fn of(data_type: &DataType, width: usize) -> Option<Self> {
        let append: AppendFn = match data_type {
            DataType::FixedSizeBinary(w) if usize::try_from(*w).ok() == Some(width) => {
                return Some(Self {
                    append: append_fsb,
                    borrow: Some(borrow_fsb),
                    native: None,
                });
            }
            DataType::Float16 if width == 2 => {
                return Some(Self {
                    append: append_f16,
                    borrow: cfg!(target_endian = "little").then_some(borrow_f16 as BorrowFn),
                    native: None,
                });
            }
            DataType::Decimal128(p, _) if decimal_length(*p) == width && width == 16 => {
                return Some(Self {
                    append: append_decimal128::<16>,
                    borrow: None,
                    native: Some(native_decimal128),
                });
            }
            DataType::Decimal128(p, _) if decimal_length(*p) == width => by_width!(
                width,
                append_decimal128,
                [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
            )?,
            DataType::Decimal256(p, _) if decimal_length(*p) == width => by_width!(
                width,
                append_decimal256,
                [
                    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
                    23, 24, 25, 26, 27, 28, 29, 30, 31, 32
                ]
            )?,
            DataType::Interval(IntervalUnit::YearMonth) if width == 12 => append_year_month,
            DataType::Interval(IntervalUnit::DayTime) if width == 12 => append_day_time,
            _ => return None,
        };

        Some(Self {
            append,
            borrow: None,
            native: None,
        })
    }
}

fn native_decimal128(array: &dyn Array, offset: usize, len: usize) -> Result<&[i128]> {
    Ok(&downcast_primitive::<Decimal128Type>(array)?.values()[offset..offset + len])
}

fn downcast_primitive<T: ArrowPrimitiveType>(array: &dyn Array) -> Result<&PrimitiveArray<T>> {
    downcast::<PrimitiveArray<T>>(array, T::DATA_TYPE)
}

fn downcast_fsb(array: &dyn Array) -> Result<&FixedSizeBinaryArray> {
    downcast::<FixedSizeBinaryArray>(array, "FixedSizeBinary")
}

/// The value length of `array`, which must be a `FixedSizeBinary` array.
pub(crate) fn fsb_width(array: &dyn Array) -> Result<usize> {
    Ok(downcast_fsb(array)?.value_length() as usize)
}

fn borrow_fsb(array: &dyn Array, offset: usize, len: usize) -> Result<&[u8]> {
    let a = downcast_fsb(array)?;
    let w = a.value_length() as usize;
    Ok(&a.value_data()[offset * w..(offset + len) * w])
}

fn append_fsb(
    array: &dyn Array,
    offset: usize,
    len: usize,
    valid: usize,
    out: &mut Vec<u8>,
) -> Result<()> {
    let a = downcast_fsb(array)?;
    let w = a.value_length() as usize;
    let data = a.value_data();

    match a.nulls() {
        Some(n) if valid < len => {
            for (s, e) in valid_runs(Some(n), offset, len) {
                out.extend_from_slice(&data[(offset + s) * w..(offset + e) * w]);
            }
        }
        _ => out.extend_from_slice(&data[offset * w..(offset + len) * w]),
    }

    Ok(())
}

fn borrow_f16(array: &dyn Array, offset: usize, len: usize) -> Result<&[u8]> {
    let bytes = downcast_primitive::<Float16Type>(array)?
        .values()
        .inner()
        .as_slice();
    Ok(&bytes[offset * 2..(offset + len) * 2])
}

fn append_f16(
    array: &dyn Array,
    offset: usize,
    len: usize,
    valid: usize,
    out: &mut Vec<u8>,
) -> Result<()> {
    let a = downcast_primitive::<Float16Type>(array)?;
    let slice = &a.values()[offset..offset + len];

    match a.nulls() {
        Some(n) if valid < len => {
            let selection = Selection {
                nulls: n,
                offset,
                valid,
            };
            encode_mapped(slice, Some(selection), out, |v| v.to_le_bytes());
        }
        _ => {
            #[cfg(target_endian = "little")]
            {
                use arrow_buffer::ToByteSlice;
                out.extend_from_slice(slice.to_byte_slice());
            }

            #[cfg(not(target_endian = "little"))]
            encode_mapped(slice, None, out, |v| v.to_le_bytes());
        }
    }

    Ok(())
}

/// Appends the `W` bytes of `bytes(v)` for each valid value `v` of
/// `values[offset..offset + len]`, of which `valid` are valid, to `out`.
#[inline(always)]
fn append_fixed<T: Copy, const W: usize>(
    nulls: Option<&NullBuffer>,
    values: &[T],
    offset: usize,
    len: usize,
    valid: usize,
    out: &mut Vec<u8>,
    bytes: impl Fn(T) -> [u8; W],
) {
    let selection = nulls.filter(|_| valid < len).map(|nulls| Selection {
        nulls,
        offset,
        valid,
    });
    encode_mapped(&values[offset..offset + len], selection, out, bytes);
}

fn append_decimal128<const W: usize>(
    array: &dyn Array,
    offset: usize,
    len: usize,
    valid: usize,
    out: &mut Vec<u8>,
) -> Result<()> {
    let a = downcast_primitive::<Decimal128Type>(array)?;
    append_fixed::<_, W>(a.nulls(), a.values(), offset, len, valid, out, |v| {
        // Keep the low `W` bytes (values exceeding the precision truncate).
        v.to_be_bytes()[16 - W..].try_into().unwrap()
    });

    Ok(())
}

fn append_decimal256<const W: usize>(
    array: &dyn Array,
    offset: usize,
    len: usize,
    valid: usize,
    out: &mut Vec<u8>,
) -> Result<()> {
    let a = downcast_primitive::<Decimal256Type>(array)?;
    append_fixed::<_, W>(a.nulls(), a.values(), offset, len, valid, out, |v| {
        v.to_be_bytes()[32 - W..].try_into().unwrap()
    });

    Ok(())
}

fn append_year_month(
    array: &dyn Array,
    offset: usize,
    len: usize,
    valid: usize,
    out: &mut Vec<u8>,
) -> Result<()> {
    let a = downcast_primitive::<IntervalYearMonthType>(array)?;
    append_fixed(a.nulls(), a.values(), offset, len, valid, out, |v| {
        let mut dst = [0u8; 12];
        dst[..4].copy_from_slice(&v.to_le_bytes());
        dst
    });

    Ok(())
}

fn append_day_time(
    array: &dyn Array,
    offset: usize,
    len: usize,
    valid: usize,
    out: &mut Vec<u8>,
) -> Result<()> {
    let a = downcast_primitive::<IntervalDayTimeType>(array)?;
    append_fixed(a.nulls(), a.values(), offset, len, valid, out, |v| {
        let mut dst = [0u8; 12];
        dst[4..8].copy_from_slice(&v.days.to_le_bytes());
        dst[8..].copy_from_slice(&v.milliseconds.to_le_bytes());
        dst
    });

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{Decimal128Array, Decimal256Array};
    use arrow_buffer::i256;

    #[test]
    fn decimal_lengths() {
        for (p, len) in [
            (1, 1),
            (9, 4),
            (18, 8),
            (19, 9),
            (38, 16),
            (39, 17),
            (76, 32),
        ] {
            assert_eq!(decimal_length(p), len, "{p}");
        }
    }

    #[test]
    fn decimals_are_truncated_big_endian() {
        let values = [
            0i128,
            1,
            -1,
            255,
            -256,
            i128::MAX,
            i128::MIN,
            10i128.pow(30) + 7,
        ];
        let array = Decimal128Array::from(values.to_vec());
        let wide = Decimal256Array::from(values.map(i256::from_i128).to_vec());

        for w in 1..=16 {
            let mut out = vec![];
            (FlbaInput::of(&DataType::Decimal128(38, 0), 16)
                .unwrap()
                .append)(&array, 0, values.len(), values.len(), &mut out)
            .unwrap();
            let append: AppendFn = by_width!(
                w,
                append_decimal128,
                [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
            )
            .unwrap();

            let mut truncated = vec![];
            append(
                &array,
                1,
                values.len() - 1,
                values.len() - 1,
                &mut truncated,
            )
            .unwrap();
            let expected: Vec<u8> = values[1..]
                .iter()
                .flat_map(|v| v.to_be_bytes()[16 - w..].to_vec())
                .collect();

            assert_eq!(truncated, expected, "{w}");

            assert_eq!(
                &out[16..],
                values[1..]
                    .iter()
                    .flat_map(|v| v.to_be_bytes())
                    .collect::<Vec<_>>()
            );
        }

        for w in 1..=32 {
            let append: AppendFn = by_width!(
                w,
                append_decimal256,
                [
                    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
                    23, 24, 25, 26, 27, 28, 29, 30, 31, 32
                ]
            )
            .unwrap();

            let mut out = vec![];
            append(&wide, 0, values.len(), values.len(), &mut out).unwrap();
            let expected: Vec<u8> = values
                .iter()
                .flat_map(|v| i256::from_i128(*v).to_be_bytes()[32 - w..].to_vec())
                .collect();

            assert_eq!(out, expected, "{w}");
        }
    }
}
