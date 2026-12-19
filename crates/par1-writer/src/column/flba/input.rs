//! The PLAIN `FIXED_LEN_BYTE_ARRAY` values of input columns: fixed-size binary
//! as is, decimals as big-endian two's complement truncated to the column's
//! length, `Float16` as its little-endian bits, and intervals as 12 bytes of
//! little-endian months, days, and milliseconds (`MonthDayNano` validates that
//! non-null nanoseconds are non-negative whole milliseconds fitting in `u32`,
//! while `months` and `days` preserve their 32-bit little-endian layout).
//!
//! Narrowed decimal encoders iterate with a runtime byte width using
//! overlapping 16-byte stores, while fixed-size binary, `Float16`, and
//! 16-byte decimals convert directly in fixed-size chunks.

use par1_format::errors::{ParquetError, Result};
use par1_ir::BitSlice;
use par1_ir::column::{DayTime, Int256, MonthDayNano};
use par1_ir::schema::{IntervalUnit, IrType, decimal_length_from_precision};

use par1_kernel::plain::encode_mapped_with_valid;
use par1_kernel::validity::valid_runs;

use super::super::input::{Borrowed, borrow_raw, mask_window, page_mask_window};
use crate::leaf::{FlatValuesView, KeyedLeafView, LeafColumnData};

/// Appends the `valid` non-null values of `array[offset..offset + len]` to
/// `out` as `width`-byte PLAIN `FIXED_LEN_BYTE_ARRAY` entries.
type FlbaAppendFn = fn(
    array: FlatValuesView<'_>,
    offset: usize,
    len: usize,
    valid: usize,
    width: usize,
    out: &mut Vec<u8>,
) -> Result<()>;

/// Returns the PLAIN values of `array[offset..offset + len]`, which has no
/// nulls, if the array stores them as they are.
pub(crate) type BorrowFn = for<'a> fn(FlatValuesView<'a>, usize, usize) -> Result<Borrowed<'a>>;

/// Returns the values of `array[offset..offset + len]` of a 16-byte decimal
/// array, as `i128`s.
pub(crate) type NativeFn = for<'a> fn(FlatValuesView<'a>, usize, usize) -> Result<&'a [i128]>;

/// Validates every non-null value in `array` (flat or keyed) before encoding.
pub(crate) type FlbaCheckFn = fn(array: &LeafColumnData) -> Result<()>;

/// Appends the encoded `width`-byte values for each non-null key in `keys`,
/// looking up entries in `values`.
pub(crate) type FlbaKeysFn = fn(
    values: FlatValuesView<'_>,
    keys: &[u32],
    nulls: Option<BitSlice<'_>>,
    out: &mut Vec<u8>,
) -> Result<()>;

/// Trailing spare capacity required by the overlapping 16-byte stores in
/// `append_decimal128_narrow` and `append_decimal256`.
const OVERLAPPING_STORE_SLACK: usize = 16;

/// How to read one input type into values of `width` bytes.
#[derive(Clone, Copy)]
pub(crate) struct FlbaInput {
    append_fn: FlbaAppendFn,
    width: usize,
    /// Extra tail bytes reserved during PLAIN page encoding (non-zero only for
    /// narrowed decimal encoders using overlapping 16-byte stores).
    pub(crate) plain_slack: usize,
    pub(crate) borrow: Option<BorrowFn>,
    /// For `Decimal128` in 16 bytes, whose PLAIN values are the big-endian
    /// bytes of the `i128`s.
    pub(crate) native: Option<NativeFn>,
    /// Optional value-level validation run in `check_array` before mutating
    /// encoder state (for fallible conversions such as `MonthDayNano`).
    pub(crate) check: Option<FlbaCheckFn>,
    /// Optional per-key encoder for keyed inputs (dictionary / REE) whose
    /// conversion is fallible, avoiding eager validation of unreferenced or
    /// null dictionary slots.
    pub(crate) append_keys: Option<FlbaKeysFn>,
}

impl FlbaInput {
    /// Appends the `valid` non-null values of `array[offset..offset + len]` to `out`.
    #[inline]
    pub(crate) fn append(
        self,
        array: FlatValuesView<'_>,
        offset: usize,
        len: usize,
        valid: usize,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        (self.append_fn)(array, offset, len, valid, self.width, out)
    }
}

/// Byte width required for a decimal of `precision` digits.
fn decimal_length(precision: u8) -> usize {
    decimal_length_from_precision(precision) as usize
}

impl FlbaInput {
    /// The input of `data_type` in a column of `width`-byte values, or `None`
    /// if this writer cannot store it there.
    pub(crate) fn of(data_type: &IrType, width: usize) -> Option<Self> {
        let (append_fn, plain_slack): (FlbaAppendFn, usize) = match data_type {
            IrType::FixedSizeBinary(w) if *w as usize == width => {
                return Some(Self {
                    append_fn: append_fsb,
                    width,
                    plain_slack: 0,
                    borrow: Some(borrow_fsb),
                    native: None,
                    check: None,
                    append_keys: None,
                });
            }
            IrType::Uuid if width == 16 => {
                return Some(Self {
                    append_fn: append_fsb,
                    width,
                    plain_slack: 0,
                    borrow: Some(borrow_fsb),
                    native: None,
                    check: None,
                    append_keys: None,
                });
            }
            IrType::Float16 if width == 2 => {
                return Some(Self {
                    append_fn: append_f16,
                    width,
                    plain_slack: 0,
                    borrow: cfg!(target_endian = "little").then_some(borrow_f16 as BorrowFn),
                    native: None,
                    check: None,
                    append_keys: None,
                });
            }
            IrType::Decimal128(p, _) if decimal_length(*p) == width && width == 16 => {
                return Some(Self {
                    append_fn: append_decimal128_16,
                    width,
                    plain_slack: 0,
                    borrow: None,
                    native: Some(native_decimal128),
                    check: None,
                    append_keys: None,
                });
            }
            IrType::Decimal128(p, _)
                if decimal_length(*p) == width && (1..=15).contains(&width) =>
            {
                (append_decimal128_narrow, OVERLAPPING_STORE_SLACK)
            }
            IrType::Decimal256(p, _)
                if decimal_length(*p) == width && (1..=32).contains(&width) =>
            {
                (append_decimal256, OVERLAPPING_STORE_SLACK)
            }
            IrType::Interval(IntervalUnit::YearMonth) if width == 12 => (append_year_month, 0),
            IrType::Interval(IntervalUnit::DayTime) if width == 12 => (append_day_time, 0),
            IrType::Interval(IntervalUnit::MonthDayNano) if width == 12 => {
                return Some(Self {
                    append_fn: append_month_day_nano,
                    width,
                    plain_slack: 0,
                    borrow: None,
                    native: None,
                    check: Some(check_month_day_nano),
                    append_keys: Some(append_month_day_nano_keys),
                });
            }
            _ => return None,
        };

        Some(Self {
            append_fn,
            width,
            plain_slack,
            borrow: None,
            native: None,
            check: None,
            append_keys: None,
        })
    }
}

fn native_decimal128(array: FlatValuesView<'_>, offset: usize, len: usize) -> Result<&[i128]> {
    Ok(&array.as_scalar_slice::<i128>("Decimal128")?[offset..offset + len])
}

/// Width of a fixed-size binary column.
pub(crate) fn fsb_width(array: FlatValuesView<'_>) -> Result<usize> {
    Ok(array.as_fixed()?.0)
}

fn borrow_fsb(array: FlatValuesView<'_>, offset: usize, len: usize) -> Result<Borrowed<'_>> {
    let (width, values) = array.as_fixed()?;
    let start = (array.offset() + offset) * width;
    Ok(borrow_raw(values, start..start + len * width))
}

fn append_fsb(
    array: FlatValuesView<'_>,
    offset: usize,
    len: usize,
    valid: usize,
    _width: usize,
    out: &mut Vec<u8>,
) -> Result<()> {
    let (width, _) = array.as_fixed()?;
    if valid == 0 {
        return Ok(());
    }
    let bytes = borrow_fsb(array, offset, len)?;
    let data = bytes.bytes();
    let selection = page_mask_window(array.validity(), offset, len, valid)?;
    for (s, e) in valid_runs(selection, len) {
        out.extend_from_slice(&data[s * width..e * width]);
    }
    Ok(())
}

fn borrow_f16(array: FlatValuesView<'_>, offset: usize, len: usize) -> Result<Borrowed<'_>> {
    let values = array.as_scalar_raw::<u16>("Float16")?;
    let start = (array.offset() + offset) * 2;
    Ok(borrow_raw(values, start..start + 2 * len))
}

fn append_f16(
    array: FlatValuesView<'_>,
    offset: usize,
    len: usize,
    valid: usize,
    _width: usize,
    out: &mut Vec<u8>,
) -> Result<()> {
    let slice = array.as_scalar_slice::<u16>("Float16")?;
    if valid == len && cfg!(target_endian = "little") {
        out.extend_from_slice(borrow_f16(array, offset, len)?.bytes());
        return Ok(());
    }
    append_fixed(
        array.validity(),
        slice,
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
    nulls: Option<BitSlice<'_>>,
    values: &[T],
    offset: usize,
    len: usize,
    valid: usize,
    out: &mut Vec<u8>,
    bytes: impl Fn(T) -> [u8; W],
) -> Result<()> {
    if valid == 0 {
        return Ok(());
    }
    let selection = page_mask_window(nulls, offset, len, valid)?;
    encode_mapped_with_valid(&values[offset..offset + len], selection, valid, out, bytes);
    Ok(())
}

fn append_decimal128_16(
    array: FlatValuesView<'_>,
    offset: usize,
    len: usize,
    valid: usize,
    _width: usize,
    out: &mut Vec<u8>,
) -> Result<()> {
    let values = array.as_scalar_slice::<i128>("Decimal128")?;
    append_fixed::<_, 16>(
        array.validity(),
        values,
        offset,
        len,
        valid,
        out,
        i128::to_be_bytes,
    )
}

fn append_decimal128_narrow(
    array: FlatValuesView<'_>,
    offset: usize,
    len: usize,
    valid: usize,
    width: usize,
    out: &mut Vec<u8>,
) -> Result<()> {
    debug_assert!((1..=15).contains(&width));
    let slice = &array.as_scalar_slice::<i128>("Decimal128")?[offset..offset + len];
    let selection = page_mask_window(array.validity(), offset, len, valid)?;
    if valid == 0 {
        return Ok(());
    }
    let shift = ((16 - width) * 8) as u32;
    let total_bytes = valid * width;
    let start = out.len();
    // Append slack so each valid value writes one overlapping 16-byte store.
    out.resize(start + total_bytes + OVERLAPPING_STORE_SLACK, 0);
    let mut pos = start;
    for (s, e) in valid_runs(selection, len) {
        for &v in &slice[s..e] {
            let bytes = v.wrapping_shl(shift).to_be_bytes();
            out[pos..pos + 16].copy_from_slice(&bytes);
            pos += width;
        }
    }
    debug_assert_eq!(pos - start, total_bytes);
    out.truncate(start + total_bytes);
    Ok(())
}

fn append_decimal256(
    array: FlatValuesView<'_>,
    offset: usize,
    len: usize,
    valid: usize,
    width: usize,
    out: &mut Vec<u8>,
) -> Result<()> {
    debug_assert!((1..=32).contains(&width));
    let slice = &array.as_scalar_slice::<Int256>("Decimal256")?[offset..offset + len];
    let selection = page_mask_window(array.validity(), offset, len, valid)?;
    if valid == 0 {
        return Ok(());
    }
    let total_bytes = valid * width;
    let start = out.len();
    out.resize(start + total_bytes + OVERLAPPING_STORE_SLACK, 0);
    let mut pos = start;
    if width <= 16 {
        let shift = ((16 - width) * 8) as u32;
        for (s, e) in valid_runs(selection, len) {
            for &v in &slice[s..e] {
                let bytes = v.low.wrapping_shl(shift).to_be_bytes();
                out[pos..pos + 16].copy_from_slice(&bytes);
                pos += width;
            }
        }
    } else {
        let hi_w = width - 16;
        let shift = ((16 - hi_w) * 8) as u32;
        for (s, e) in valid_runs(selection, len) {
            for &v in &slice[s..e] {
                out[pos..pos + 16].copy_from_slice(&v.high.wrapping_shl(shift).to_be_bytes());
                out[pos + hi_w..pos + hi_w + 16].copy_from_slice(&v.low.to_be_bytes());
                pos += width;
            }
        }
    }
    debug_assert_eq!(pos - start, total_bytes);
    out.truncate(start + total_bytes);
    Ok(())
}

fn append_year_month(
    array: FlatValuesView<'_>,
    offset: usize,
    len: usize,
    valid: usize,
    _width: usize,
    out: &mut Vec<u8>,
) -> Result<()> {
    let values = array.as_scalar_slice::<i32>("YearMonth")?;
    append_fixed(array.validity(), values, offset, len, valid, out, |v| {
        let mut dst = [0u8; 12];
        dst[..4].copy_from_slice(&v.to_le_bytes());
        dst
    })
}

fn append_day_time(
    array: FlatValuesView<'_>,
    offset: usize,
    len: usize,
    valid: usize,
    _width: usize,
    out: &mut Vec<u8>,
) -> Result<()> {
    let values = array.as_scalar_slice::<DayTime>("DayTime")?;
    append_fixed(array.validity(), values, offset, len, valid, out, |v| {
        let mut dst = [0u8; 12];
        dst[4..8].copy_from_slice(&v.days.to_le_bytes());
        dst[8..].copy_from_slice(&v.milliseconds.to_le_bytes());
        dst
    })
}

const NANOS_PER_MILLI: i64 = 1_000_000;
const MAX_INTERVAL_NANOS: i64 = u32::MAX as i64 * NANOS_PER_MILLI;

/// Converts `Interval(MonthDayNano)` nanoseconds to Parquet's unsigned 32-bit
/// milliseconds, rejecting negative, sub-millisecond, or out-of-range values.
#[inline]
fn month_day_nano_millis(nanoseconds: i64) -> Result<u32> {
    let nanos = nanoseconds as u64;
    if nanos <= MAX_INTERVAL_NANOS as u64 && nanos.is_multiple_of(NANOS_PER_MILLI as u64) {
        return Ok((nanos / NANOS_PER_MILLI as u64) as u32);
    }
    invalid_month_day_nano(nanoseconds)
}

#[cold]
#[inline(never)]
fn invalid_month_day_nano(nanoseconds: i64) -> Result<u32> {
    if nanoseconds < 0 {
        Err(ParquetError::invalid_input_fmt(format_args!(
            "Interval(MonthDayNano) nanoseconds ({nanoseconds}) must be non-negative for Parquet INTERVAL"
        )))
    } else if nanoseconds > MAX_INTERVAL_NANOS {
        Err(ParquetError::invalid_input_fmt(format_args!(
            "Interval(MonthDayNano) nanoseconds ({nanoseconds}) exceeds u32 milliseconds for Parquet INTERVAL"
        )))
    } else {
        Err(ParquetError::invalid_input_fmt(format_args!(
            "Interval(MonthDayNano) nanoseconds ({nanoseconds}) has sub-millisecond precision unsupported by Parquet INTERVAL"
        )))
    }
}

#[inline]
fn encode_month_day_nano(v: MonthDayNano) -> Result<[u8; 12]> {
    let millis = month_day_nano_millis(v.nanoseconds)?;
    let mut dst = [0u8; 12];
    dst[..4].copy_from_slice(&v.months.to_le_bytes());
    dst[4..8].copy_from_slice(&v.days.to_le_bytes());
    dst[8..].copy_from_slice(&millis.to_le_bytes());
    Ok(dst)
}

fn check_month_day_nano(array: &LeafColumnData) -> Result<()> {
    match array.as_keyed() {
        Some(dict) => check_month_day_nano_keyed(dict),
        None => {
            let flat = array.as_flat()?;
            let values = flat.as_scalar_slice::<MonthDayNano>("MonthDayNano")?;
            let selection = mask_window(flat.validity(), 0, flat.len())?;
            for (s, e) in valid_runs(selection, flat.len()) {
                for &v in &values[s..e] {
                    month_day_nano_millis(v.nanoseconds)?;
                }
            }
            Ok(())
        }
    }
}

fn check_month_day_nano_keyed(dict: KeyedLeafView<'_>) -> Result<()> {
    let values = dict
        .values
        .as_scalar_slice::<MonthDayNano>("MonthDayNano")?;
    let selection = mask_window(dict.nulls, 0, dict.keys.len())?;
    for (s, e) in valid_runs(selection, dict.keys.len()) {
        for &k in &dict.keys[s..e] {
            let v = values
                .get(k as usize)
                .ok_or_else(|| crate::invalid("dictionary key within its values"))?;
            month_day_nano_millis(v.nanoseconds)?;
        }
    }
    Ok(())
}

fn append_month_day_nano(
    array: FlatValuesView<'_>,
    offset: usize,
    len: usize,
    valid: usize,
    _width: usize,
    out: &mut Vec<u8>,
) -> Result<()> {
    let values = array.as_scalar_slice::<MonthDayNano>("MonthDayNano")?;
    if valid == 0 {
        return Ok(());
    }
    let selection = page_mask_window(array.validity(), offset, len, valid)?;
    let slice = &values[offset..offset + len];
    let start = out.len();
    out.reserve(valid * 12);
    for (s, e) in valid_runs(selection, len) {
        for &v in &slice[s..e] {
            match encode_month_day_nano(v) {
                Ok(bytes) => out.extend_from_slice(&bytes),
                Err(err) => {
                    out.truncate(start);
                    return Err(err);
                }
            }
        }
    }
    debug_assert_eq!(out.len() - start, valid * 12);
    Ok(())
}

fn append_month_day_nano_keys(
    values: FlatValuesView<'_>,
    keys: &[u32],
    nulls: Option<BitSlice<'_>>,
    out: &mut Vec<u8>,
) -> Result<()> {
    let vals = values.as_scalar_slice::<MonthDayNano>("MonthDayNano")?;
    let start = out.len();
    for (s, e) in valid_runs(nulls, keys.len()) {
        out.reserve((e - s) * 12);
        for &k in &keys[s..e] {
            let Some(&v) = vals.get(k as usize) else {
                out.truncate(start);
                return Err(crate::invalid("dictionary key within its values"));
            };
            match encode_month_day_nano(v) {
                Ok(bytes) => out.extend_from_slice(&bytes),
                Err(err) => {
                    out.truncate(start);
                    return Err(err);
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::leaf::{FlatLeafValues, LeafColumnData, LeafPayload};
    use arrow_buffer::i256;
    use par1_ir::buffer::IrBuf;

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
        let wide_values: Vec<Int256> = values
            .into_iter()
            .map(|v| {
                let (low, high) = i256::from_i128(v).to_parts();
                Int256 { low, high }
            })
            .collect();
        let array_data = LeafColumnData::new(
            LeafPayload::Flat(FlatLeafValues::Fixed {
                width: 16,
                data: IrBuf::from_vec(values.to_vec()).into_raw(),
            }),
            0,
            values.len(),
            None,
        );
        let wide_data = LeafColumnData::new(
            LeafPayload::Flat(FlatLeafValues::Fixed {
                width: 32,
                data: IrBuf::from_vec(wide_values).into_raw(),
            }),
            0,
            values.len(),
            None,
        );
        let array = array_data.as_flat().unwrap();
        let wide = wide_data.as_flat().unwrap();

        for w in 1..=16 {
            let mut out = vec![];
            FlbaInput::of(&IrType::Decimal128(38, 0), 16)
                .unwrap()
                .append(array, 0, values.len(), values.len(), &mut out)
                .unwrap();

            let mut truncated = vec![];
            if w == 16 {
                append_decimal128_16(
                    array,
                    1,
                    values.len() - 1,
                    values.len() - 1,
                    w,
                    &mut truncated,
                )
            } else {
                append_decimal128_narrow(
                    array,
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
            append_decimal256(wide, 0, values.len(), values.len(), w, &mut out).unwrap();
            let expected: Vec<u8> = values
                .iter()
                .flat_map(|v| i256::from_i128(*v).to_be_bytes()[32 - w..].to_vec())
                .collect();

            assert_eq!(out, expected, "{w}");
        }
    }

    #[test]
    fn month_day_nano_encodes_and_validates() {
        use par1_format::errors::ParquetErrorKind;
        use par1_ir::Validity;
        use par1_ir::buffer::RawBuf;

        let valid_vals = [
            MonthDayNano {
                months: 0,
                days: 0,
                nanoseconds: 0,
            },
            MonthDayNano {
                months: 1,
                days: 2,
                nanoseconds: 3_000_000_000,
            },
            MonthDayNano {
                months: -3,
                days: -4,
                nanoseconds: i64::from(i32::MAX) * 1_000_000,
            },
            MonthDayNano {
                months: i32::MIN,
                days: i32::MAX,
                nanoseconds: (i64::from(i32::MAX) + 1) * 1_000_000,
            },
            MonthDayNano {
                months: 0,
                days: 0,
                nanoseconds: i64::from(u32::MAX) * 1_000_000,
            },
        ];

        let mut expected = Vec::new();
        for &(m, d, ms) in &[
            (0i32, 0i32, 0u32),
            (1, 2, 3_000),
            (-3, -4, i32::MAX as u32),
            (i32::MIN, i32::MAX, i32::MAX as u32 + 1),
            (0, 0, u32::MAX),
        ] {
            expected.extend_from_slice(&m.to_le_bytes());
            expected.extend_from_slice(&d.to_le_bytes());
            expected.extend_from_slice(&ms.to_le_bytes());
        }

        let input = FlbaInput::of(&IrType::Interval(IntervalUnit::MonthDayNano), 12).unwrap();
        assert!(FlbaInput::of(&IrType::Interval(IntervalUnit::MonthDayNano), 8).is_none());

        let leaf = LeafColumnData::new(
            LeafPayload::Flat(FlatLeafValues::Fixed {
                width: 16,
                data: IrBuf::from_vec(valid_vals.to_vec()).into_raw(),
            }),
            0,
            valid_vals.len(),
            None,
        );
        (input.check.unwrap())(&leaf).unwrap();
        let mut out = Vec::new();
        input
            .append(
                leaf.as_flat().unwrap(),
                0,
                valid_vals.len(),
                valid_vals.len(),
                &mut out,
            )
            .unwrap();
        assert_eq!(out, expected);

        // Garbage in NULL slots is ignored by both check and append.
        let with_null_garbage = vec![
            valid_vals[1],
            MonthDayNano {
                months: 0,
                days: 0,
                nanoseconds: 1,
            },
            MonthDayNano {
                months: 0,
                days: 0,
                nanoseconds: -1_000_000,
            },
            valid_vals[4],
        ];
        let validity = Validity::try_new(RawBuf::from_vec(vec![0b1001]), 0, 4).unwrap();
        let nullable_leaf = LeafColumnData::new(
            LeafPayload::Flat(FlatLeafValues::Fixed {
                width: 16,
                data: IrBuf::from_vec(with_null_garbage).into_raw(),
            }),
            0,
            4,
            validity,
        );
        (input.check.unwrap())(&nullable_leaf).unwrap();
        out.clear();
        input
            .append(nullable_leaf.as_flat().unwrap(), 0, 4, 2, &mut out)
            .unwrap();
        assert_eq!(&out[..12], &expected[12..24]);
        assert_eq!(&out[12..24], &expected[48..60]);

        // Unreferenced and null dictionary slots with invalid nanoseconds are ignored.
        let dict_vals = vec![
            valid_vals[1],
            MonthDayNano {
                months: 0,
                days: 0,
                nanoseconds: 500,
            },
            MonthDayNano {
                months: 0,
                days: 0,
                nanoseconds: (i64::from(u32::MAX) + 1) * 1_000_000,
            },
        ];
        let key_validity = Validity::try_new(RawBuf::from_vec(vec![0b01]), 0, 2).unwrap();
        let keyed_leaf = LeafColumnData::new(
            LeafPayload::Dict {
                keys: IrBuf::from_vec(vec![0u32, 1u32]),
                values: FlatLeafValues::Fixed {
                    width: 16,
                    data: IrBuf::from_vec(dict_vals).into_raw(),
                },
                values_offset: 0,
                values_len: 3,
                values_validity: None,
            },
            0,
            2,
            key_validity,
        );
        (input.check.unwrap())(&keyed_leaf).unwrap();
        out.clear();
        let keyed = keyed_leaf.as_keyed().unwrap();
        (input.append_keys.unwrap())(keyed.values, keyed.keys, keyed.nulls, &mut out).unwrap();
        assert_eq!(out, &expected[12..24]);

        // Non-null invalid nanoseconds fail with InvalidInput and leave `out` untouched.
        for bad_nanos in [
            1i64,
            1_500_000,
            -1,
            -1_000_000,
            i64::MIN,
            (i64::from(u32::MAX) + 1) * 1_000_000,
            i64::MAX,
        ] {
            let bad = vec![
                valid_vals[0],
                MonthDayNano {
                    months: 0,
                    days: 0,
                    nanoseconds: bad_nanos,
                },
            ];
            let bad_leaf = LeafColumnData::new(
                LeafPayload::Flat(FlatLeafValues::Fixed {
                    width: 16,
                    data: IrBuf::from_vec(bad).into_raw(),
                }),
                0,
                2,
                None,
            );
            let err = (input.check.unwrap())(&bad_leaf).unwrap_err();
            assert!(
                matches!(err.kind(), ParquetErrorKind::InvalidInput(_)),
                "bad_nanos={bad_nanos}: {err:?}"
            );
            let mut buf = vec![0xAAu8; 4];
            let err = input
                .append(bad_leaf.as_flat().unwrap(), 0, 2, 2, &mut buf)
                .unwrap_err();
            assert!(
                matches!(err.kind(), ParquetErrorKind::InvalidInput(_)),
                "bad_nanos={bad_nanos}: {err:?}"
            );
            assert_eq!(buf, vec![0xAAu8; 4], "out truncated back on error");
        }
    }
}
