//! The PLAIN `FIXED_LEN_BYTE_ARRAY` values of input columns: fixed-size binary
//! as is, decimals as big-endian two's complement truncated to the column's
//! length, `Float16` as its little-endian bits, and intervals as 12 bytes of
//! months, days and milliseconds.
//!
//! Conversions are monomorphized per value length, so that each value is a
//! byte swap and fixed-size stores.

use par1_format::errors::Result;
use par1_ir::Mask;
use par1_ir::column::{DayTime, Int256};
use par1_ir::schema::{IntervalUnit, IrType};

use par1_kernel::plain::encode_mapped;
use par1_kernel::validity::valid_runs;

use super::super::input::{Borrowed, borrow_raw};
use crate::column::known_mask_window;
use crate::leaf::FlatValuesView;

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
    pub(crate) fn of(data_type: &IrType, width: usize) -> Option<Self> {
        let (append_fn, plain_slack): (FlbaAppendFn, usize) = match data_type {
            IrType::FixedSizeBinary(w) if usize::try_from(*w).ok() == Some(width) => {
                return Some(Self {
                    append_fn: append_fsb,
                    width,
                    plain_slack: 0,
                    borrow: Some(borrow_fsb),
                    native: None,
                });
            }
            IrType::Uuid if width == 16 => {
                return Some(Self {
                    append_fn: append_fsb,
                    width,
                    plain_slack: 0,
                    borrow: Some(borrow_fsb),
                    native: None,
                });
            }
            IrType::Float16 if width == 2 => {
                return Some(Self {
                    append_fn: append_f16,
                    width,
                    plain_slack: 0,
                    borrow: cfg!(target_endian = "little").then_some(borrow_f16 as BorrowFn),
                    native: None,
                });
            }
            IrType::Decimal128(p, _) if decimal_length(*p) == width && width == 16 => {
                return Some(Self {
                    append_fn: append_decimal128_16,
                    width,
                    plain_slack: 0,
                    borrow: None,
                    native: Some(native_decimal128),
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
            _ => return None,
        };

        Some(Self {
            append_fn,
            width,
            plain_slack,
            borrow: None,
            native: None,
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
    let bytes = borrow_fsb(array, offset, len)?;
    let data = bytes.bytes();
    let selection = known_mask_window(array.validity(), offset, len, valid)?;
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
    let selection = known_mask_window(array.validity(), offset, len, valid)?;
    if valid == 0 {
        return Ok(());
    }
    let shift = ((16 - width) * 8) as u32;
    let total_bytes = valid * width;
    let start = out.len();
    // Reserve slack so each valid value writes one overlapping 16-byte store.
    out.reserve(total_bytes + OVERLAPPING_STORE_SLACK);
    // SAFETY: `start + total_bytes + 16 <= out.capacity()`; each valid value
    // writes 16 bytes at `dst` and advances by `width`, so the last write ends
    // at `start + total_bytes + (16 - width) <= out.capacity()`.
    unsafe {
        let mut dst = out.as_mut_ptr().add(start);
        for (s, e) in valid_runs(selection, len) {
            for &v in &slice[s..e] {
                let bytes = v.wrapping_shl(shift).to_be_bytes();
                dst.cast::<[u8; 16]>().write(bytes);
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
    let selection = known_mask_window(array.validity(), offset, len, valid)?;
    if valid == 0 {
        return Ok(());
    }
    let total_bytes = valid * width;
    let start = out.len();
    out.reserve(total_bytes + OVERLAPPING_STORE_SLACK);
    // SAFETY: `start + total_bytes + 16 <= out.capacity()`; for `width <= 16`
    // the overlapping 16-byte store fits within the slack, and for `17..=32`
    // the high 16-byte store is followed immediately by the low 16-byte store
    // at `+ (width - 16)` covering exactly `width` bytes.
    unsafe {
        let mut dst = out.as_mut_ptr().add(start);
        if width <= 16 {
            let shift = ((16 - width) * 8) as u32;
            for (s, e) in valid_runs(selection, len) {
                for &v in &slice[s..e] {
                    let bytes = v.low.wrapping_shl(shift).to_be_bytes();
                    dst.cast::<[u8; 16]>().write(bytes);
                    dst = dst.add(width);
                }
            }
        } else {
            let hi_w = width - 16;
            let shift = ((16 - hi_w) * 8) as u32;
            for (s, e) in valid_runs(selection, len) {
                for &v in &slice[s..e] {
                    dst.cast::<[u8; 16]>()
                        .write(v.high.wrapping_shl(shift).to_be_bytes());
                    dst.add(hi_w).cast::<[u8; 16]>().write(v.low.to_be_bytes());
                    dst = dst.add(width);
                }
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
}
