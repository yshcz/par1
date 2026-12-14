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
use crate::column::known_mask_window;

/// Appends the `valid` non-null values of `array[offset..offset + len]` to
/// `out` as `width`-byte PLAIN `FIXED_LEN_BYTE_ARRAY` entries.
type FlbaAppendFn = fn(
    array: &IrColumn,
    offset: usize,
    len: usize,
    valid: usize,
    width: usize,
    out: &mut Vec<u8>,
) -> Result<()>;

/// Returns the PLAIN values of `array[offset..offset + len]`, which has no
/// nulls, if the array stores them as they are.
pub(crate) type BorrowFn = for<'a> fn(&'a IrColumn, usize, usize) -> Result<Borrowed<'a>>;

/// Returns the values of `array[offset..offset + len]` of a 16-byte decimal
/// array, as `i128`s.
pub(crate) type NativeFn = for<'a> fn(&'a IrColumn, usize, usize) -> Result<&'a [i128]>;

/// How to read one input type into values of `width` bytes.
#[derive(Clone, Copy)]
pub(crate) struct FlbaInput {
    append_fn: FlbaAppendFn,
    width: usize,
    pub(crate) borrow: Option<BorrowFn>,
    /// For `Decimal128` in 16 bytes, whose PLAIN values are the big-endian
    /// bytes of the `i128`s.
    pub(crate) native: Option<NativeFn>,
}

impl FlbaInput {
    /// Appends the `valid` non-null values of `array[offset..offset + len]` to `out`.
    #[inline]
    pub(crate) fn append(
        self,
        array: &IrColumn,
        offset: usize,
        len: usize,
        valid: usize,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        (self.append_fn)(array, offset, len, valid, self.width, out)
    }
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
        let append_fn: FlbaAppendFn = match data_type {
            DataType::FixedSizeBinary(w) if usize::try_from(*w).ok() == Some(width) => {
                return Some(Self {
                    append_fn: append_fsb,
                    width,
                    borrow: Some(borrow_fsb),
                    native: None,
                });
            }
            DataType::Float16 if width == 2 => {
                return Some(Self {
                    append_fn: append_f16,
                    width,
                    borrow: cfg!(target_endian = "little").then_some(borrow_f16 as BorrowFn),
                    native: None,
                });
            }
            DataType::Decimal128(p, _) if decimal_length(*p) == width && width == 16 => {
                return Some(Self {
                    append_fn: append_decimal128_16,
                    width,
                    borrow: None,
                    native: Some(native_decimal128),
                });
            }
            DataType::Decimal128(p, _)
                if decimal_length(*p) == width && (1..=15).contains(&width) =>
            {
                append_decimal128_narrow
            }
            DataType::Decimal256(p, _)
                if decimal_length(*p) == width && (1..=32).contains(&width) =>
            {
                append_decimal256
            }
            DataType::Interval(IntervalUnit::YearMonth) if width == 12 => append_year_month,
            DataType::Interval(IntervalUnit::DayTime) if width == 12 => append_day_time,
            _ => return None,
        };

        Some(Self {
            append_fn,
            width,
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
    _width: usize,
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
    _width: usize,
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

fn append_decimal128_16(
    array: &IrColumn,
    offset: usize,
    len: usize,
    valid: usize,
    _width: usize,
    out: &mut Vec<u8>,
) -> Result<()> {
    let ColumnData::Decimal128(values) = array.data() else {
        return Err(invalid("Decimal128"));
    };
    append_fixed::<_, 16>(
        validity(array),
        window(values, array)?,
        offset,
        len,
        valid,
        out,
        i128::to_be_bytes,
    )
}

/// Writes the low `width` (`1..=16`) big-endian bytes of each valid element
/// produced by `to_be` into `out` without reserving beyond `valid * width`.
///
/// Uses overlapping 16-byte stores while at least 16 bytes remain before the
/// end of the reserved output range, and exact `width`-byte copies for the
/// final tail.
#[inline(always)]
fn append_shifted_be<T: Copy>(
    slice: &[T],
    selection: Option<Mask<'_>>,
    valid: usize,
    width: usize,
    out: &mut Vec<u8>,
    to_be: impl Fn(T) -> [u8; 16],
) {
    debug_assert!((1..=16).contains(&width));
    let total_bytes = valid * width;
    let start = out.len();
    out.reserve(total_bytes);
    let end = start + total_bytes;
    // SAFETY: `end <= out.capacity()`. Fast iterations run only while at least
    // 16 bytes remain before `end`, so each 16-byte store stays within
    // `start..end` and later values overwrite the trailing `16 - width` bytes;
    // the final tail (< 16 bytes remaining) copies exact `width` bytes.
    unsafe {
        let base = out.as_mut_ptr();
        let mut pos = start;
        for (s, e) in valid_runs(selection, slice.len()) {
            let run = &slice[s..e];
            let rem = end - pos;
            let fast = if rem >= 16 {
                ((rem - 16) / width + 1).min(run.len())
            } else {
                0
            };
            let mut dst = base.add(pos);
            for &v in &run[..fast] {
                dst.cast::<[u8; 16]>().write(to_be(v));
                dst = dst.add(width);
            }
            for &v in &run[fast..] {
                let bytes = to_be(v);
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, width);
                dst = dst.add(width);
            }
            pos += run.len() * width;
        }
        debug_assert_eq!(pos, end);
        out.set_len(end);
    }
}

fn append_decimal128_narrow(
    array: &IrColumn,
    offset: usize,
    len: usize,
    valid: usize,
    width: usize,
    out: &mut Vec<u8>,
) -> Result<()> {
    debug_assert!((1..=15).contains(&width));
    let ColumnData::Decimal128(values) = array.data() else {
        return Err(invalid("Decimal128"));
    };
    let slice = &window(values, array)?[offset..offset + len];
    let selection = known_mask_window(validity(array), offset, len, valid)?;
    if valid == 0 {
        return Ok(());
    }
    let shift = ((16 - width) * 8) as u32;
    append_shifted_be(slice, selection, valid, width, out, |v| {
        v.wrapping_shl(shift).to_be_bytes()
    });
    Ok(())
}

fn append_decimal256(
    array: &IrColumn,
    offset: usize,
    len: usize,
    valid: usize,
    width: usize,
    out: &mut Vec<u8>,
) -> Result<()> {
    debug_assert!((1..=32).contains(&width));
    let ColumnData::Decimal256(values) = array.data() else {
        return Err(invalid("Decimal256"));
    };
    let slice = &window(values, array)?[offset..offset + len];
    let selection = known_mask_window(validity(array), offset, len, valid)?;
    if valid == 0 {
        return Ok(());
    }
    if width <= 16 {
        let shift = ((16 - width) * 8) as u32;
        append_shifted_be(slice, selection, valid, width, out, |v| {
            v.low.wrapping_shl(shift).to_be_bytes()
        });
        return Ok(());
    }
    let total_bytes = valid * width;
    let start = out.len();
    out.reserve(total_bytes);
    let hi_w = width - 16;
    let shift = ((16 - hi_w) * 8) as u32;
    // SAFETY: `start + total_bytes <= out.capacity()`; for `width` in `17..=32`,
    // `hi_w` is in `1..=16`, so the high 16-byte store stays within `width`
    // bytes and the low 16-byte store at `+ hi_w` covers the remaining bytes
    // ending at `dst + width`.
    unsafe {
        let mut dst = out.as_mut_ptr().add(start);
        for (s, e) in valid_runs(selection, len) {
            for &v in &slice[s..e] {
                dst.cast::<[u8; 16]>()
                    .write(v.high.wrapping_shl(shift).to_be_bytes());
                dst.add(hi_w).cast::<[u8; 16]>().write(v.low.to_be_bytes());
                dst = dst.add(width);
            }
        }
        debug_assert_eq!(
            dst.offset_from(out.as_ptr().add(start)) as usize,
            total_bytes
        );
        out.set_len(start + total_bytes);
    }
    Ok(())
}

fn append_year_month(
    array: &IrColumn,
    offset: usize,
    len: usize,
    valid: usize,
    _width: usize,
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
    _width: usize,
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
            FlbaInput::of(&DataType::Decimal128(38, 0), 16)
                .unwrap()
                .append(&array, 0, values.len(), values.len(), &mut out)
                .unwrap();

            let mut truncated = vec![];
            if w == 16 {
                append_decimal128_16(
                    &array,
                    1,
                    values.len() - 1,
                    values.len() - 1,
                    w,
                    &mut truncated,
                )
            } else {
                append_decimal128_narrow(
                    &array,
                    1,
                    values.len() - 1,
                    values.len() - 1,
                    w,
                    &mut truncated,
                )
            }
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
            let mut out = vec![];
            append_decimal256(&wide, 0, values.len(), values.len(), w, &mut out).unwrap();
            let expected: Vec<u8> = values
                .iter()
                .flat_map(|v| i256::from_i128(*v).to_be_bytes()[32 - w..].to_vec())
                .collect();

            assert_eq!(out, expected, "{w}");
        }
    }

    #[test]
    fn decimals_fit_exact_capacity_without_reallocating() {
        let mut input = InputAdapter::default();
        let prefix = [0xAAu8, 0xBB, 0xCC];
        for n in [1usize, 2, 3, 7, 15, 16, 17, 33] {
            for nullable in [false, true] {
                let d128_opts: Vec<Option<i128>> = (0..n)
                    .map(|i| {
                        (!nullable || i % 3 != 1).then(|| {
                            let base = (i as i128 + 1).wrapping_mul(0x0102_0304_0506_0708_090a);
                            if i % 2 == 0 { base } else { -base }
                        })
                    })
                    .collect();
                let d256_opts: Vec<Option<i256>> = d128_opts
                    .iter()
                    .enumerate()
                    .map(|(i, opt)| {
                        opt.map(|v| {
                            let low = (i as u128 + 1)
                                .wrapping_mul(0x1122_3344_5566_7788_99aa_bbcc_ddee_ff01);
                            i256::from_parts(low, v)
                        })
                    })
                    .collect();
                let valid = d128_opts.iter().filter(|v| v.is_some()).count();

                let d128_arr = Decimal128Array::from(d128_opts.clone());
                let d256_arr = Decimal256Array::from(d256_opts.clone());
                let d128_col = input.column(&d128_arr).unwrap();
                let d256_col = input.column(&d256_arr).unwrap();

                for w in 1..=15 {
                    let mut out = Vec::with_capacity(prefix.len() + valid * w);
                    out.extend_from_slice(&prefix);
                    let cap = out.capacity();
                    append_decimal128_narrow(&d128_col, 0, n, valid, w, &mut out).unwrap();
                    assert_eq!(out.capacity(), cap, "d128 n={n} nullable={nullable} w={w}");
                    let expected: Vec<u8> = d128_opts
                        .iter()
                        .flatten()
                        .flat_map(|v| v.to_be_bytes()[16 - w..].to_vec())
                        .collect();
                    assert_eq!(&out[..prefix.len()], &prefix);
                    assert_eq!(&out[prefix.len()..], expected.as_slice());
                }

                for w in 1..=32 {
                    let mut out = Vec::with_capacity(prefix.len() + valid * w);
                    out.extend_from_slice(&prefix);
                    let cap = out.capacity();
                    append_decimal256(&d256_col, 0, n, valid, w, &mut out).unwrap();
                    assert_eq!(out.capacity(), cap, "d256 n={n} nullable={nullable} w={w}");
                    let expected: Vec<u8> = d256_opts
                        .iter()
                        .flatten()
                        .flat_map(|v| v.to_be_bytes()[32 - w..].to_vec())
                        .collect();
                    assert_eq!(&out[..prefix.len()], &prefix);
                    assert_eq!(&out[prefix.len()..], expected.as_slice());
                }
            }
        }
    }
}
