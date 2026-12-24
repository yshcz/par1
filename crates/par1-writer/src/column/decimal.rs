//! Decimal precision validation for [`ColumnEncoder::check`] and
//! [`ColumnEncoder::write_slice`].
//!
//! Ensures every valid unscaled integer written to a `Decimal32`, `Decimal64`,
//! `Decimal128`, or `Decimal256` column fits within `±(10^precision - 1)` so
//! narrow physical encodings (`INT32`, `INT64`, or shortened
//! `FIXED_LEN_BYTE_ARRAY`) cannot silently truncate overflowing digits.

use std::fmt::Write as _;
use std::ops::Range;

use par1_format::errors::{ParquetError, Result};
use par1_format::schema::ColumnDescriptor;
use par1_format::types::LogicalType;
use par1_ir::column::Int256;
use par1_ir::schema::IrType;
use par1_kernel::validity::valid_runs;

use super::dict_input::keyed_values;
use super::input::mask_window;
use crate::leaf::{KeyedLeafView, LeafColumnData};

const DECIMAL32_MAX_PRECISION: u8 = 9;
const DECIMAL64_MAX_PRECISION: u8 = 18;
const DECIMAL128_MAX_PRECISION: u8 = 38;
const DECIMAL256_MAX_PRECISION: u8 = 76;

const fn pow10_u32_max(precision: u8) -> u32 {
    10_u32.pow(precision as u32) - 1
}

const fn pow10_u64_max(precision: u8) -> u64 {
    10_u64.pow(precision as u32) - 1
}

const fn pow10_u128_max(precision: u8) -> u128 {
    10_u128.pow(precision as u32) - 1
}

const fn mul_u256_by_10(hi: u128, lo: u128) -> (u128, u128) {
    let lo_low = lo & 0xffff_ffff_ffff_ffff;
    let lo_high = lo >> 64;
    let p0 = lo_low * 10;
    let p1 = lo_high * 10 + (p0 >> 64);
    let new_lo = (p1 << 64) | (p0 & 0xffff_ffff_ffff_ffff);
    let new_hi = hi * 10 + (p1 >> 64);
    (new_hi, new_lo)
}

const fn build_int256_bounds() -> ([Int256; 77], [Int256; 77]) {
    let mut mins = [Int256::ZERO; 77];
    let mut maxs = [Int256::ZERO; 77];
    let mut pow_hi = 0_u128;
    let mut pow_lo = 1_u128;
    let mut p = 1_usize;
    while p <= 76 {
        (pow_hi, pow_lo) = mul_u256_by_10(pow_hi, pow_lo);
        let (max_lo, borrow) = pow_lo.overflowing_sub(1);
        let max_hi = pow_hi - if borrow { 1 } else { 0 };
        maxs[p] = Int256 {
            low: max_lo,
            high: max_hi as i128,
        };
        let (neg_lo, neg_borrow) = 0_u128.overflowing_sub(max_lo);
        let neg_hi = 0_i128
            .wrapping_sub(max_hi as i128)
            .wrapping_sub(if neg_borrow { 1 } else { 0 });
        mins[p] = Int256 {
            low: neg_lo,
            high: neg_hi,
        };
        p += 1;
    }
    (mins, maxs)
}

const INT256_BOUNDS: ([Int256; 77], [Int256; 77]) = build_int256_bounds();

/// Effective decimal precision for a leaf column, bounded by both the IR type
/// and the Parquet column descriptor when the descriptor carries decimal
/// metadata.
fn effective_precision(
    ir_precision: u8,
    max_precision: u8,
    descr: &ColumnDescriptor,
    label: &str,
) -> Result<u8> {
    let col_precision = match descr.logical_type() {
        Some(LogicalType::Decimal(d)) => Some(d.precision),
        _ => descr.precision(),
    };
    let precision = match col_precision {
        Some(p) if p < 1 => {
            return Err(ParquetError::invalid_input_fmt(format_args!(
                "Column '{}' has invalid {label} precision {p}",
                descr.path()
            )));
        }
        Some(p) => match u8::try_from(p) {
            Ok(col_p) => ir_precision.min(col_p),
            Err(_) => ir_precision,
        },
        None => ir_precision,
    };
    if precision < 1 || precision > max_precision {
        return Err(ParquetError::invalid_input_fmt(format_args!(
            "Column '{}' has invalid {label} precision {precision} (expected 1..={max_precision})",
            descr.path()
        )));
    }
    Ok(precision)
}

#[cold]
#[inline(never)]
fn overflow_i128(
    descr: &ColumnDescriptor,
    label: &str,
    value: i128,
    precision: u8,
    max: u128,
) -> ParquetError {
    ParquetError::invalid_input_fmt(format_args!(
        "Column '{}' {label} value {value} exceeds precision {precision} (max {max})",
        descr.path()
    ))
}

#[cold]
#[inline(never)]
fn format_int256(value: Int256) -> String {
    if value == Int256::ZERO {
        return "0".to_string();
    }
    let negative = value.high < 0;
    let (hi, lo) = if negative {
        let (neg_lo, borrow) = 0_u128.overflowing_sub(value.low);
        let neg_hi = 0_u128
            .wrapping_sub(value.high as u128)
            .wrapping_sub(u128::from(borrow));
        (neg_hi, neg_lo)
    } else {
        (value.high as u128, value.low)
    };
    const BASE: u128 = 10_000_000_000_000_000_000; // 10^19
    let mut limbs = [(hi >> 64) as u64, hi as u64, (lo >> 64) as u64, lo as u64];
    let mut chunks = Vec::with_capacity(5);
    while limbs != [0; 4] {
        let mut rem = 0_u128;
        for limb in &mut limbs {
            let cur = (rem << 64) | u128::from(*limb);
            *limb = (cur / BASE) as u64;
            rem = cur % BASE;
        }
        chunks.push(rem as u64);
    }
    let mut out = String::with_capacity(chunks.len() * 19 + usize::from(negative));
    if negative {
        out.push('-');
    }
    if let Some(&most_sig) = chunks.last() {
        let _ = write!(out, "{most_sig}");
        for &chunk in chunks[..chunks.len() - 1].iter().rev() {
            let _ = write!(out, "{chunk:019}");
        }
    }
    out
}

#[cold]
#[inline(never)]
fn overflow_int256(descr: &ColumnDescriptor, value: Int256, precision: u8) -> ParquetError {
    let formatted = format_int256(value);
    let max_digits = "9".repeat(usize::from(precision));
    ParquetError::invalid_input_fmt(format_args!(
        "Column '{}' Decimal256 value {formatted} exceeds precision {precision} (max {max_digits})",
        descr.path()
    ))
}

fn check_decimal32(
    descr: &ColumnDescriptor,
    array: &LeafColumnData,
    precision: u8,
    slot_range: Range<usize>,
) -> Result<()> {
    if slot_range.is_empty() {
        return Ok(());
    }
    let max = pow10_u32_max(precision);
    match array.as_keyed() {
        Some(dict) => check_decimal32_keyed(descr, dict, precision, max, slot_range),
        None => {
            let flat = array.as_flat()?;
            let values = flat.as_scalar_slice::<i32>("Decimal32")?;
            let slice = &values[slot_range.clone()];
            let selection = mask_window(flat.validity(), slot_range.start, slot_range.len())?;
            for (s, e) in valid_runs(selection, slot_range.len()) {
                for &v in &slice[s..e] {
                    if v.unsigned_abs() > max {
                        return Err(overflow_i128(
                            descr,
                            "Decimal32",
                            i128::from(v),
                            precision,
                            u128::from(max),
                        ));
                    }
                }
            }
            Ok(())
        }
    }
}

fn check_decimal32_keyed(
    descr: &ColumnDescriptor,
    dict: KeyedLeafView<'_>,
    precision: u8,
    max: u32,
    slot_range: Range<usize>,
) -> Result<()> {
    let values = dict.values.as_scalar_slice::<i32>("Decimal32")?;
    let val_mask = mask_window(dict.values.validity(), 0, dict.values.len())?;
    let keys = &dict.keys[slot_range.clone()];
    let selection = mask_window(dict.nulls, slot_range.start, slot_range.len())?;
    for (s, e) in valid_runs(selection, slot_range.len()) {
        for &k in &keys[s..e] {
            let idx = k as usize;
            let &v = values
                .get(idx)
                .ok_or_else(|| crate::invalid("dictionary key within its values"))?;
            if val_mask.is_some_and(|m| !m.is_valid(idx)) {
                continue;
            }
            if v.unsigned_abs() > max {
                return Err(overflow_i128(
                    descr,
                    "Decimal32",
                    i128::from(v),
                    precision,
                    u128::from(max),
                ));
            }
        }
    }
    Ok(())
}

fn check_decimal64(
    descr: &ColumnDescriptor,
    array: &LeafColumnData,
    precision: u8,
    slot_range: Range<usize>,
) -> Result<()> {
    if slot_range.is_empty() {
        return Ok(());
    }
    let max = pow10_u64_max(precision);
    match array.as_keyed() {
        Some(dict) => check_decimal64_keyed(descr, dict, precision, max, slot_range),
        None => {
            let flat = array.as_flat()?;
            let values = flat.as_scalar_slice::<i64>("Decimal64")?;
            let slice = &values[slot_range.clone()];
            let selection = mask_window(flat.validity(), slot_range.start, slot_range.len())?;
            for (s, e) in valid_runs(selection, slot_range.len()) {
                for &v in &slice[s..e] {
                    if v.unsigned_abs() > max {
                        return Err(overflow_i128(
                            descr,
                            "Decimal64",
                            i128::from(v),
                            precision,
                            u128::from(max),
                        ));
                    }
                }
            }
            Ok(())
        }
    }
}

fn check_decimal64_keyed(
    descr: &ColumnDescriptor,
    dict: KeyedLeafView<'_>,
    precision: u8,
    max: u64,
    slot_range: Range<usize>,
) -> Result<()> {
    let values = dict.values.as_scalar_slice::<i64>("Decimal64")?;
    let val_mask = mask_window(dict.values.validity(), 0, dict.values.len())?;
    let keys = &dict.keys[slot_range.clone()];
    let selection = mask_window(dict.nulls, slot_range.start, slot_range.len())?;
    for (s, e) in valid_runs(selection, slot_range.len()) {
        for &k in &keys[s..e] {
            let idx = k as usize;
            let &v = values
                .get(idx)
                .ok_or_else(|| crate::invalid("dictionary key within its values"))?;
            if val_mask.is_some_and(|m| !m.is_valid(idx)) {
                continue;
            }
            if v.unsigned_abs() > max {
                return Err(overflow_i128(
                    descr,
                    "Decimal64",
                    i128::from(v),
                    precision,
                    u128::from(max),
                ));
            }
        }
    }
    Ok(())
}

fn check_decimal128(
    descr: &ColumnDescriptor,
    array: &LeafColumnData,
    precision: u8,
    slot_range: Range<usize>,
) -> Result<()> {
    if slot_range.is_empty() {
        return Ok(());
    }
    let max = pow10_u128_max(precision);
    match array.as_keyed() {
        Some(dict) => check_decimal128_keyed(descr, dict, precision, max, slot_range),
        None => {
            let flat = array.as_flat()?;
            let values = flat.as_scalar_slice::<i128>("Decimal128")?;
            let slice = &values[slot_range.clone()];
            let selection = mask_window(flat.validity(), slot_range.start, slot_range.len())?;
            for (s, e) in valid_runs(selection, slot_range.len()) {
                for &v in &slice[s..e] {
                    if v.unsigned_abs() > max {
                        return Err(overflow_i128(descr, "Decimal128", v, precision, max));
                    }
                }
            }
            Ok(())
        }
    }
}

fn check_decimal128_keyed(
    descr: &ColumnDescriptor,
    dict: KeyedLeafView<'_>,
    precision: u8,
    max: u128,
    slot_range: Range<usize>,
) -> Result<()> {
    let values = dict.values.as_scalar_slice::<i128>("Decimal128")?;
    let val_mask = mask_window(dict.values.validity(), 0, dict.values.len())?;
    let keys = &dict.keys[slot_range.clone()];
    let selection = mask_window(dict.nulls, slot_range.start, slot_range.len())?;
    for (s, e) in valid_runs(selection, slot_range.len()) {
        for &k in &keys[s..e] {
            let idx = k as usize;
            let &v = values
                .get(idx)
                .ok_or_else(|| crate::invalid("dictionary key within its values"))?;
            if val_mask.is_some_and(|m| !m.is_valid(idx)) {
                continue;
            }
            if v.unsigned_abs() > max {
                return Err(overflow_i128(descr, "Decimal128", v, precision, max));
            }
        }
    }
    Ok(())
}

fn check_decimal256(
    descr: &ColumnDescriptor,
    array: &LeafColumnData,
    precision: u8,
    slot_range: Range<usize>,
) -> Result<()> {
    if slot_range.is_empty() {
        return Ok(());
    }
    let min = INT256_BOUNDS.0[precision as usize];
    let max = INT256_BOUNDS.1[precision as usize];
    match array.as_keyed() {
        Some(dict) => check_decimal256_keyed(descr, dict, precision, min, max, slot_range),
        None => {
            let flat = array.as_flat()?;
            let values = flat.as_scalar_slice::<Int256>("Decimal256")?;
            let slice = &values[slot_range.clone()];
            let selection = mask_window(flat.validity(), slot_range.start, slot_range.len())?;
            for (s, e) in valid_runs(selection, slot_range.len()) {
                for &v in &slice[s..e] {
                    if v < min || v > max {
                        return Err(overflow_int256(descr, v, precision));
                    }
                }
            }
            Ok(())
        }
    }
}

fn check_decimal256_keyed(
    descr: &ColumnDescriptor,
    dict: KeyedLeafView<'_>,
    precision: u8,
    min: Int256,
    max: Int256,
    slot_range: Range<usize>,
) -> Result<()> {
    let values = dict.values.as_scalar_slice::<Int256>("Decimal256")?;
    let val_mask = mask_window(dict.values.validity(), 0, dict.values.len())?;
    let keys = &dict.keys[slot_range.clone()];
    let selection = mask_window(dict.nulls, slot_range.start, slot_range.len())?;
    for (s, e) in valid_runs(selection, slot_range.len()) {
        for &k in &keys[s..e] {
            let idx = k as usize;
            let &v = values
                .get(idx)
                .ok_or_else(|| crate::invalid("dictionary key within its values"))?;
            if val_mask.is_some_and(|m| !m.is_valid(idx)) {
                continue;
            }
            if v < min || v > max {
                return Err(overflow_int256(descr, v, precision));
            }
        }
    }
    Ok(())
}

/// Validates that every non-null value of a decimal leaf column in `slot_range`
/// fits within its declared precision `±(10^precision - 1)`.
pub(super) fn check_precision_range(
    field_type: &IrType,
    descr: &ColumnDescriptor,
    array: &LeafColumnData,
    slot_range: Range<usize>,
) -> Result<()> {
    let (values_ty, _) = keyed_values(field_type);
    match *values_ty {
        IrType::Decimal32(p, _) => {
            let precision = effective_precision(p, DECIMAL32_MAX_PRECISION, descr, "Decimal32")?;
            check_decimal32(descr, array, precision, slot_range)
        }
        IrType::Decimal64(p, _) => {
            let precision = effective_precision(p, DECIMAL64_MAX_PRECISION, descr, "Decimal64")?;
            check_decimal64(descr, array, precision, slot_range)
        }
        IrType::Decimal128(p, _) => {
            let precision = effective_precision(p, DECIMAL128_MAX_PRECISION, descr, "Decimal128")?;
            check_decimal128(descr, array, precision, slot_range)
        }
        IrType::Decimal256(p, _) => {
            let precision = effective_precision(p, DECIMAL256_MAX_PRECISION, descr, "Decimal256")?;
            check_decimal256(descr, array, precision, slot_range)
        }
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::ParquetWriter;
    use par1_ir::buffer::{IrBuf, RawBuf};
    use par1_ir::column::{DictKeys, IrColumn, SharedDict};
    use par1_ir::schema::{DictKey, IrField, IrSchema};
    use par1_ir::{IrBatch, Validity};

    #[test]
    fn int256_bounds_and_decimal_formatting_are_exact() {
        for p in 1..=38_u8 {
            let expected = (10_i128.pow(u32::from(p))) - 1;
            assert_eq!(INT256_BOUNDS.1[p as usize], Int256::from_i128(expected));
            assert_eq!(INT256_BOUNDS.0[p as usize], Int256::from_i128(-expected));
            assert_eq!(
                format_int256(INT256_BOUNDS.1[p as usize]),
                "9".repeat(usize::from(p))
            );
            assert_eq!(
                format_int256(INT256_BOUNDS.0[p as usize]),
                format!("-{}", "9".repeat(usize::from(p)))
            );
        }
        for p in 1..=76_usize {
            let min = INT256_BOUNDS.0[p];
            let max = INT256_BOUNDS.1[p];
            assert!(min < max);
            assert!(min > Int256::MIN);
            assert!(max < Int256::MAX);
            // min + max == 0
            let (low, carry) = min.low.overflowing_add(max.low);
            let high = min
                .high
                .wrapping_add(max.high)
                .wrapping_add(i128::from(carry));
            assert_eq!(low, 0);
            assert_eq!(high, 0);
        }
        assert_eq!(format_int256(Int256::ZERO), "0");
        assert_eq!(
            format_int256(Int256::MIN),
            "-57896044618658097711785492504343953926634992332820282019728792003956564819968"
        );
        assert_eq!(
            format_int256(Int256::MAX),
            "57896044618658097711785492504343953926634992332820282019728792003956564819967"
        );
        assert_eq!(format_int256(INT256_BOUNDS.1[76]), "9".repeat(76));
        assert_eq!(
            format_int256(INT256_BOUNDS.0[76]),
            format!("-{}", "9".repeat(76))
        );
        // 10^39 - 1 = 999999999999999999999999999999999999999
        let p39 = INT256_BOUNDS.1[39];
        assert_eq!(p39.high, 2);
        assert_eq!(p39.low, 0xf050_fe93_8943_acc4_5f65_567f_ffff_ffff);
        assert_eq!(format_int256(p39), "9".repeat(39));
    }

    fn write_single_column(
        ty: IrType,
        col: IrColumn,
        nullable: bool,
        validate_decimal_precision: bool,
    ) -> Result<()> {
        let len = col.len();
        let schema = Arc::new(IrSchema::new(vec![IrField::new("price", ty, nullable)]));
        let batch = IrBatch::try_new(Arc::clone(&schema), vec![col], len)?;
        let options =
            crate::WriteOptions::new().with_validate_decimal_precision(validate_decimal_precision);
        let mut writer = ParquetWriter::try_new_with(Vec::new(), schema, options)?;
        writer.write(&batch)?;
        let _ = writer.finish()?;
        Ok(())
    }

    #[test]
    fn rejects_overflowing_decimal32_64_128_256_with_column_path_and_value() {
        // Decimal32(5, 2): max = 99_999
        let ty32 = IrType::Decimal32(5, 2);
        let ok_d32 = IrColumn::from_fixed(
            &ty32,
            IrBuf::from(vec![-99_999_i32, 0, 99_999]).into_raw(),
            0,
            3,
            None,
        )
        .unwrap();
        write_single_column(ty32.clone(), ok_d32, false, true).unwrap();

        let bad_d32 = IrColumn::from_fixed(
            &ty32,
            IrBuf::from(vec![0_i32, 100_000]).into_raw(),
            0,
            2,
            None,
        )
        .unwrap();
        // Default mode preserves arrow-rs truncation semantics; strict mode rejects overflow.
        write_single_column(ty32.clone(), bad_d32.clone(), false, false).unwrap();
        let err32 = write_single_column(ty32.clone(), bad_d32, false, true).unwrap_err();
        let msg32 = err32.to_string();
        assert!(
            msg32.contains("price") && msg32.contains("100000"),
            "{msg32}"
        );

        // Null slot containing out-of-range garbage must be ignored.
        let validity = Validity::try_new(RawBuf::from_vec(vec![0b01]), 0, 2).unwrap();
        let null_d32 = IrColumn::from_fixed(
            &ty32,
            IrBuf::from(vec![99_999_i32, i32::MAX]).into_raw(),
            0,
            2,
            validity,
        )
        .unwrap();
        write_single_column(ty32, null_d32, true, true).unwrap();

        // Decimal64(10, 2) stored as INT64: max = 9_999_999_999
        let ty64 = IrType::Decimal64(10, 2);
        let ok_d64 = IrColumn::from_fixed(
            &ty64,
            IrBuf::from(vec![-9_999_999_999_i64, 9_999_999_999]).into_raw(),
            0,
            2,
            None,
        )
        .unwrap();
        write_single_column(ty64.clone(), ok_d64, false, true).unwrap();

        let bad_d64 = IrColumn::from_fixed(
            &ty64,
            IrBuf::from(vec![-10_000_000_000_i64]).into_raw(),
            0,
            1,
            None,
        )
        .unwrap();
        let err64 = write_single_column(ty64, bad_d64, false, true).unwrap_err();
        assert!(err64.to_string().contains("price"));

        // Decimal128(5, 2) stored as INT32: overflowing value must fail rather than truncate.
        let ty128_narrow = IrType::Decimal128(5, 2);
        let bad_d128_narrow = IrColumn::from_fixed(
            &ty128_narrow,
            IrBuf::from(vec![9_999_999_999_i128]).into_raw(),
            0,
            1,
            None,
        )
        .unwrap();
        assert!(write_single_column(ty128_narrow, bad_d128_narrow, false, true).is_err());

        // Decimal128(20, 2) stored as FLBA(9): max = 10^20 - 1
        let ty128_flba = IrType::Decimal128(20, 2);
        let max_20 = 10_i128.pow(20) - 1;
        let ok_d128_flba = IrColumn::from_fixed(
            &ty128_flba,
            IrBuf::from(vec![-max_20, max_20]).into_raw(),
            0,
            2,
            None,
        )
        .unwrap();
        write_single_column(ty128_flba.clone(), ok_d128_flba, false, true).unwrap();

        let bad_d128_flba = IrColumn::from_fixed(
            &ty128_flba,
            IrBuf::from(vec![max_20 + 1]).into_raw(),
            0,
            1,
            None,
        )
        .unwrap();
        assert!(write_single_column(ty128_flba, bad_d128_flba, false, true).is_err());

        // Decimal256(40, 2) stored as FLBA(17): error includes both column name and exact decimal value.
        let ty256 = IrType::Decimal256(40, 2);
        let ok_d256 = IrColumn::from_fixed(
            &ty256,
            IrBuf::from(vec![INT256_BOUNDS.0[40], INT256_BOUNDS.1[40]]).into_raw(),
            0,
            2,
            None,
        )
        .unwrap();
        write_single_column(ty256.clone(), ok_d256, false, true).unwrap();

        let over_40 = INT256_BOUNDS.1[40].checked_next().unwrap();
        let bad_d256 =
            IrColumn::from_fixed(&ty256, IrBuf::from(vec![over_40]).into_raw(), 0, 1, None)
                .unwrap();
        let err256 = write_single_column(ty256, bad_d256, false, true).unwrap_err();
        let msg256 = err256.to_string();
        assert!(
            msg256.contains("price") && msg256.contains(&format!("1{}", "0".repeat(40))),
            "{msg256}"
        );

        // Dictionary-encoded Decimal128(5, 2): unreferenced overflow entry is ignored,
        // referenced overflow entry is rejected.
        let dict_ty = IrType::Dict {
            key: DictKey::I32,
            value: Box::new(IrType::Decimal128(5, 2)),
            ordered: false,
        };
        let dict_vals = IrColumn::from_fixed(
            &IrType::Decimal128(5, 2),
            IrBuf::from(vec![12_345_i128, 999_999_i128]).into_raw(),
            0,
            2,
            None,
        )
        .unwrap();
        let shared_vals = SharedDict::new(dict_vals);
        let ok_dict = IrColumn::try_new_dict(
            DictKeys::I32(IrBuf::from(vec![0_i32, 0])),
            shared_vals.clone(),
            0,
            2,
            None,
        )
        .unwrap();
        write_single_column(dict_ty.clone(), ok_dict, false, true).unwrap();

        let bad_dict = IrColumn::try_new_dict(
            DictKeys::I32(IrBuf::from(vec![0_i32, 1])),
            shared_vals,
            0,
            2,
            None,
        )
        .unwrap();
        assert!(write_single_column(dict_ty, bad_dict, false, true).is_err());
    }

    #[test]
    fn write_slice_only_validates_the_requested_range() {
        let ty = IrType::Decimal32(3, 0);
        let schema = Arc::new(IrSchema::new(vec![IrField::new(
            "price",
            ty.clone(),
            false,
        )]));
        let options = crate::WriteOptions::new().with_validate_decimal_precision(true);
        let mut writer =
            ParquetWriter::try_new_with(Vec::new(), Arc::clone(&schema), options).unwrap();
        let mut encoders = writer.column_encoders().unwrap();

        // Row 0..2 are valid (<= 999); row 2 overflows (1000).
        let col = IrColumn::from_fixed(
            &ty,
            IrBuf::from(vec![10_i32, 999, 1_000]).into_raw(),
            0,
            3,
            None,
        )
        .unwrap();
        let leaves = crate::shred_column(
            schema.field(0).unwrap(),
            crate::IrColumnInput::new(&col, &ty),
        )
        .unwrap();
        let leaf = &leaves[0];

        // Full-leaf check rejects row 2 without poisoning the encoder.
        assert!(encoders[0].check_leaf(leaf).is_err());
        // Writing only valid slice 0..2 succeeds.
        encoders[0].write_slice(leaf, 0..2).unwrap();
        // Writing the overflowing slice 2..3 fails without corrupting the encoder.
        assert!(encoders[0].write_slice(leaf, 2..3).is_err());
        let chunk = encoders[0].finish_chunk().unwrap();
        writer.write_row_group(&mut [chunk]).unwrap();
        let meta = writer.finish().unwrap();
        assert_eq!(meta.num_rows(), 2);
    }
}
