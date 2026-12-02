//! Column value-type classification (float and decimal columns) and signed
//! big-endian decimal byte decoding.
//!
//! Shared by filter compilation, statistics pruning, and page-index
//! validation, so it depends only on `par1_format`, `arrow_array`, and
//! `arrow_buffer`, and on no other module of this crate.

use arrow_array::types::{ArrowPrimitiveType, Float16Type};
use arrow_buffer::i256;
use par1_format::schema::ColumnDescriptor;
use par1_format::types::{ConvertedType, LogicalType, Type as PhysicalType};

/// IEEE 754 binary16 native type re-exported via `arrow_array`.
pub(crate) type F16 = <Float16Type as ArrowPrimitiveType>::Native;

/// Whether `descr` is a floating-point Parquet column (`FLOAT`, `DOUBLE`, or
/// `FIXED_LEN_BYTE_ARRAY(2)` annotated with `FLOAT16`).
#[inline]
pub(crate) fn is_float_column(descr: &ColumnDescriptor) -> bool {
    match descr.physical_type() {
        PhysicalType::FLOAT | PhysicalType::DOUBLE => true,
        PhysicalType::FIXED_LEN_BYTE_ARRAY => {
            matches!(descr.logical_type(), Some(LogicalType::Float16))
                && descr.type_length() == Some(2)
        }
        _ => false,
    }
}

/// Whether `descr` is a `DECIMAL` column (by `LogicalType` or `ConvertedType`).
#[inline]
pub(crate) fn is_decimal_column(descr: &ColumnDescriptor) -> bool {
    matches!(descr.logical_type(), Some(LogicalType::Decimal(_)))
        || descr.converted_type() == Some(ConvertedType::DECIMAL)
}

/// Decodes a signed two's-complement big-endian byte slice into `i256`.
///
/// An empty byte slice represents `0` (guarding against `bytes[0]` panics on
/// empty `BYTE_ARRAY` decimals). Returns `None` if the value overflows `i256`.
pub(crate) fn decode_be_signed_i256(bytes: &[u8]) -> Option<i256> {
    if bytes.is_empty() {
        return Some(i256::ZERO);
    }
    let negative = (bytes[0] & 0x80) != 0;
    let pad = if negative { 0xFF } else { 0x00 };
    let mut start = 0;
    while start + 1 < bytes.len()
        && bytes[start] == pad
        && ((bytes[start + 1] & 0x80) != 0) == negative
    {
        start += 1;
    }
    let trimmed = &bytes[start..];
    if trimmed.len() > 32 {
        return None;
    }
    let mut buf = [pad; 32];
    buf[32 - trimmed.len()..].copy_from_slice(trimmed);
    Some(i256::from_be_bytes(buf))
}
