//! The PLAIN `FIXED_LEN_BYTE_ARRAY` values of input columns: fixed-size binary
//! as is, decimals as big-endian two's complement truncated to the column's
//! length, `Float16` as its little-endian bits, and intervals as 12 bytes of
//! months, days and milliseconds.
//!
//! Conversions are monomorphized per value length, so that each value is a
//! byte swap and fixed-size stores.

use par1_format::errors::Result;
use par1_ir::column::{ColumnData, Values};
use par1_ir::schema::{DataType, IntervalUnit};
use par1_ir::{IrColumn, Mask};

use par1_kernel::plain::encode_mapped;
use par1_kernel::validity::valid_runs;

use super::super::input::{Borrowed, borrow, borrow_bytes, invalid, validity, window};
use super::super::values::AppendFn;
use crate::column::known_mask_window;

/// Returns the PLAIN values of `array[offset..offset + len]`, which has no
/// nulls, if the array stores them as they are.
pub(crate) type BorrowFn = for<'a> fn(&'a IrColumn, usize, usize) -> Result<Borrowed<'a>>;

/// Returns the values of `array[offset..offset + len]` of a 16-byte decimal
/// array, as `i128`s.
pub(crate) type NativeFn = for<'a> fn(&'a IrColumn, usize, usize) -> Result<&'a [i128]>;

/// How to read one input type into values of `width` bytes.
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

fn native_decimal128(array: &IrColumn, offset: usize, len: usize) -> Result<&[i128]> {
    let ColumnData::Decimal128(values) = array.data() else {
        return Err(invalid("Decimal128"));
    };
    Ok(&window(values, array)?[offset..offset + len])
}

fn downcast_fsb(array: &IrColumn) -> Result<(usize, &Values<u8>)> {
    match array.data() {
        ColumnData::FixedSizeBinary { width, values } => Ok((*width, values)),
        _ => Err(invalid("FixedSizeBinary")),
    }
}

/// Width of a fixed-size binary column.
pub(crate) fn fsb_width(array: &IrColumn) -> Result<usize> {
    Ok(downcast_fsb(array)?.0)
}

fn borrow_fsb(array: &IrColumn, offset: usize, len: usize) -> Result<Borrowed<'_>> {
    let (width, values) = downcast_fsb(array)?;
    let start = (array.offset() + offset) * width;
    Ok(borrow_bytes(values, start..start + len * width))
}

fn append_fsb(
    array: &IrColumn,
    offset: usize,
    len: usize,
    valid: usize,
    out: &mut Vec<u8>,
) -> Result<()> {
    let (width, _) = downcast_fsb(array)?;
    let bytes = borrow_fsb(array, offset, len)?;
    let data = bytes.bytes();
    let selection = known_mask_window(validity(array), offset, len, valid)?;
    for (s, e) in valid_runs(selection, len) {
        out.extend_from_slice(&data[s * width..e * width]);
    }
    Ok(())
}

fn borrow_f16(array: &IrColumn, offset: usize, len: usize) -> Result<Borrowed<'_>> {
    let ColumnData::Float16(values) = array.data() else {
        return Err(invalid("Float16"));
    };
    let start = (array.offset() + offset) * 2;
    if let Some(bytes) = borrow(values, start..start + 2 * len) {
        return Ok(bytes);
    }
    let values = &window(values, array)?[offset..offset + len];
    // SAFETY: Every byte of a u16 is initialized, and byte alignment is 1.
    let (_, bytes, _) = unsafe { values.align_to::<u8>() };
    Ok(Borrowed::Owned(bytes))
}

fn append_f16(
    array: &IrColumn,
    offset: usize,
    len: usize,
    valid: usize,
    out: &mut Vec<u8>,
) -> Result<()> {
    let ColumnData::Float16(values) = array.data() else {
        return Err(invalid("Float16"));
    };
    if valid == len && cfg!(target_endian = "little") {
        out.extend_from_slice(borrow_f16(array, offset, len)?.bytes());
        return Ok(());
    }
    append_fixed(
        validity(array),
        window(values, array)?,
        offset,
        len,
        valid,
        out,
        u16::to_le_bytes,
    )
}

/// Appends the `W` bytes of `bytes(v)` for each valid value `v` of
/// `values[offset..offset + len]`, of which `valid` are valid, to `out`.
#[inline(always)]
fn append_fixed<T: Copy, const W: usize>(
    nulls: Option<Mask<'_>>,
    values: &[T],
    offset: usize,
    len: usize,
    valid: usize,
    out: &mut Vec<u8>,
    bytes: impl Fn(T) -> [u8; W],
) -> Result<()> {
    let selection = known_mask_window(nulls, offset, len, valid)?;
    encode_mapped(&values[offset..offset + len], selection, out, bytes);
    Ok(())
}

fn append_decimal128<const W: usize>(
    array: &IrColumn,
    offset: usize,
    len: usize,
    valid: usize,
    out: &mut Vec<u8>,
) -> Result<()> {
    let ColumnData::Decimal128(values) = array.data() else {
        return Err(invalid("Decimal128"));
    };
    append_fixed::<_, W>(
        validity(array),
        window(values, array)?,
        offset,
        len,
        valid,
        out,
        |v| {
            // Keep the low `W` bytes (values exceeding the precision truncate).
            v.to_be_bytes()[16 - W..].try_into().unwrap()
        },
    )
}

fn append_decimal256<const W: usize>(
    array: &IrColumn,
    offset: usize,
    len: usize,
    valid: usize,
    out: &mut Vec<u8>,
) -> Result<()> {
    let ColumnData::Decimal256(values) = array.data() else {
        return Err(invalid("Decimal256"));
    };
    append_fixed::<_, W>(
        validity(array),
        window(values, array)?,
        offset,
        len,
        valid,
        out,
        |v| {
            let mut bytes = [0; 32];
            bytes[..16].copy_from_slice(&v.high.to_be_bytes());
            bytes[16..].copy_from_slice(&v.low.to_be_bytes());
            bytes[32 - W..].try_into().unwrap()
        },
    )
}

fn append_year_month(
    array: &IrColumn,
    offset: usize,
    len: usize,
    valid: usize,
    out: &mut Vec<u8>,
) -> Result<()> {
    let ColumnData::YearMonth(values) = array.data() else {
        return Err(invalid("YearMonth"));
    };
    append_fixed(
        validity(array),
        window(values, array)?,
        offset,
        len,
        valid,
        out,
        |v| {
            let mut dst = [0u8; 12];
            dst[..4].copy_from_slice(&v.to_le_bytes());
            dst
        },
    )
}

fn append_day_time(
    array: &IrColumn,
    offset: usize,
    len: usize,
    valid: usize,
    out: &mut Vec<u8>,
) -> Result<()> {
    let ColumnData::DayTime(values) = array.data() else {
        return Err(invalid("DayTime"));
    };
    append_fixed(
        validity(array),
        window(values, array)?,
        offset,
        len,
        valid,
        out,
        |v| {
            let mut dst = [0u8; 12];
            dst[4..8].copy_from_slice(&v.days.to_le_bytes());
            dst[8..].copy_from_slice(&v.milliseconds.to_le_bytes());
            dst
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{Decimal128Array, Decimal256Array};
    use arrow_buffer::i256;
    use par1_arrow::writer::InputAdapter;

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
        let mut input = InputAdapter::default();
        let array = input.column(&array).unwrap();
        let wide = input.column(&wide).unwrap();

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
