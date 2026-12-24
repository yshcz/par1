//! Column buffers for arrays in the host language.
//!
//! A binding can expose an [`IrColumn`] a buffer at a time. For a slice of
//! fixed-width values, [`fixed_values`] shares just the selected byte range.
//! For strings and binary values, [`flatten_bytes`] returns a contiguous
//! payload and offsets starting at zero. It can reuse existing buffers or
//! pack values from separate views into one buffer.
//!
//! Validity travels separately from the values. [`aligned_validity`] makes
//! bit zero correspond to the first exported row, even when a slice starts
//! in the middle of a byte. A column of type `Null` has no buffers at all.
//! Every row in that column is null.
//!
//! # Exporting a string column
//!
//! The columns `["hi", ""]` and `["hi", null]` can both have the payload
//! `"hi"` and offsets `[0, 2, 2]`. The validity bitmap distinguishes the
//! empty string from the missing value.
//!
//! ```
//! # use par1_ir::buffer::{IrBuf, RawBuf};
//! # use par1_ir::offset::Offsets;
//! # use par1_ir::values::Utf8Values;
//! # use par1_ir::{BitBuilder, IrColumn};
//! use par1_bridge::column::{aligned_validity, flatten_bytes};
//!
//! # fn main() -> par1_bridge::Result<()> {
//! # let offsets = Offsets::try_new(IrBuf::from_vec(vec![0i32, 2, 2]), 0, 2)?;
//! # let values = Utf8Values::try_new(offsets, RawBuf::from_vec(b"hi".to_vec()))?;
//! # let mut valid = BitBuilder::new(2);
//! # valid.append(true);
//! # valid.append(false);
//! # let column = IrColumn::from_utf8(values, valid.finish_validity())?;
//! // The column contains ["hi", null].
//! let flat = flatten_bytes(&column)?;
//! let bitmap = aligned_validity(&column).expect("the second row is null");
//!
//! assert_eq!(flat.data.as_bytes(), b"hi");
//! assert_eq!(flat.offsets.len(), 3);
//! assert_eq!(bitmap.null_count, 1);
//! # assert_eq!(bitmap.bytes.as_bytes()[0] & 0b11, 0b01);
//! # Ok(())
//! # }
//! ```
//!
//! When the host borrows a buffer, the binding keeps its owner alive until
//! the host releases the last view.

use par1_format::errors::{ParquetError, Result};
use par1_ir::buffer::{IrBuf, RawBuf};
use par1_ir::offset::Offset;
use par1_ir::values::BinaryValues;
use par1_ir::{BitBuilder, BitSlice, IrColumn, IrData};

/// Row validity for a host array, starting at bit zero of the first byte.
///
/// Row `i` uses bit `i % 8` of byte `i / 8`, counting from the least
/// significant bit. A set bit marks a valid value. A clear bit marks a null.
/// Only the first [`bit_len`](Self::bit_len) bits describe rows, even when
/// the last byte also contains bits from outside the slice.
#[derive(Debug, Clone)]
pub struct AlignedBitmap {
    /// Packed validity bits in `bit_len.div_ceil(8)` bytes. Any bits beyond
    /// [`Self::bit_len`] in the last byte are unspecified.
    pub bytes: RawBuf,
    /// Number of logical rows covered by [`Self::bytes`].
    pub bit_len: usize,
    /// Number of null rows, excluding padding bits.
    pub null_count: usize,
}

/// Returns a byte-aligned validity bitmap for `column`, or `None` when every
/// row is valid, the column is empty, or `column` is a bufferless
/// [`IrData::Null`] column.
///
/// Bufferless [`IrData::Null`] columns ([`IrColumn::is_null_column`]) store no
/// validity bitmap even though every row is logically NULL; callers must
/// handle [`IrType::Null`](par1_ir::schema::IrType::Null) / [`IrData::Null`]
/// before interpreting `None` as "zero nulls".
///
/// When `column`'s validity bitmap already starts on a byte boundary
/// (`bit_offset % 8 == 0`), this slices the underlying [`RawBuf`] without
/// copying (leaving trailing padding bits past `bit_len` in the last byte
/// unspecified). Otherwise it packs the bits into a fresh 0-offset [`RawBuf`].
#[must_use]
pub fn aligned_validity(column: &IrColumn) -> Option<AlignedBitmap> {
    let validity = column.validity()?;
    let null_count = validity.null_count();
    if null_count == 0 {
        return None;
    }
    let bit_len = validity.len();
    let bit_offset = validity.bit_offset();
    let byte_len = bit_len.div_ceil(8);
    let bytes = if bit_offset.is_multiple_of(8) {
        let byte_start = bit_offset / 8;
        validity
            .bits()
            .try_slice(byte_start..byte_start + byte_len)
            .expect("validity bit range is validated on construction")
    } else {
        repack_bits(validity.mask())
    };
    Some(AlignedBitmap {
        bytes,
        bit_len,
        null_count,
    })
}

/// Returns byte-aligned (`bit_offset == 0`) packed LSB-first boolean values of
/// length `column.len().div_ceil(8)` for an [`IrData::Boolean`] column.
///
/// Slices the underlying buffer without copying when `offset % 8 == 0`, in
/// which case trailing padding bits past `column.len()` in the final byte are
/// unspecified.
///
/// # Errors
///
/// Returns [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput)
/// if `column` is not an [`IrData::Boolean`] column.
pub fn aligned_boolean_values(column: &IrColumn) -> Result<RawBuf> {
    let IrData::Boolean {
        values,
        offset,
        len,
    } = column.data()
    else {
        return Err(ParquetError::invalid_input(
            "Expected a Boolean column for aligned_boolean_values",
        ));
    };
    let byte_len = len.div_ceil(8);
    if byte_len == 0 {
        return Ok(RawBuf::empty());
    }
    if offset.is_multiple_of(8) {
        let byte_start = offset / 8;
        let raw = values
            .as_raw()
            .try_slice(byte_start..byte_start + byte_len)
            .map_err(ParquetError::from)?;
        return Ok(raw);
    }
    let mask = BitSlice::try_new(values.as_slice(), *offset, *len).map_err(ParquetError::from)?;
    Ok(repack_bits(mask))
}

/// Returns `(element_width, values)` for an [`IrData::Fixed`] column, sliced to
/// the column's active `[offset..offset + len)` window without copying.
///
/// Covers all fixed-width scalar and binary types (`Int8`..`Float64`,
/// `Float16`, `Date32`, `Date64`, `Time32`, `Time64`, `Timestamp`, `Duration`,
/// `Interval`, `Decimal32`..`Decimal256`, `Uuid`, and `FixedSizeBinary`).
///
/// # Errors
///
/// Returns [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput)
/// if `column` is not an [`IrData::Fixed`] column.
pub fn fixed_values(column: &IrColumn) -> Result<(u32, RawBuf)> {
    let IrData::Fixed {
        width,
        values,
        offset,
        len,
        ..
    } = column.data()
    else {
        return Err(ParquetError::invalid_input(
            "Expected a fixed-width column for fixed_values",
        ));
    };
    let stride = *width as usize;
    if stride == 0 || *len == 0 {
        return Ok((*width, RawBuf::empty()));
    }
    let start = offset
        .checked_mul(stride)
        .ok_or_else(|| ParquetError::general("Fixed column byte offset overflow"))?;
    let byte_len = len
        .checked_mul(stride)
        .ok_or_else(|| ParquetError::general("Fixed column byte length overflow"))?;
    let end = start
        .checked_add(byte_len)
        .ok_or_else(|| ParquetError::general("Fixed column byte range overflow"))?;
    let raw = values.try_slice(start..end).map_err(ParquetError::from)?;
    Ok((*width, raw))
}

fn repack_bits(mask: BitSlice<'_>) -> RawBuf {
    let mut builder = BitBuilder::new(mask.len());
    for (word, width) in mask.bit_chunks().iter_sized() {
        builder.append_word(word, width);
    }
    builder.finish_bit_buf().into_parts().0
}

/// Byte boundaries for the rows in a [`FlatBytes`] buffer.
///
/// For `n` rows, [`flatten_bytes`] returns `n + 1` offsets in native byte
/// order. The offsets are nonnegative and never decrease. The first is
/// zero and the last is the payload length in bytes.
/// Row `i` occupies the half-open range `offsets[i]..offsets[i + 1]`.
///
/// A binding can match on the variant to choose the host array's integer
/// width without converting the offsets.
#[derive(Debug, Clone)]
pub enum FlatOffsets {
    /// Offsets stored as signed 32-bit integers.
    I32(IrBuf<i32>),
    /// Offsets stored as signed 64-bit integers.
    I64(IrBuf<i64>),
}

impl FlatOffsets {
    /// Byte width of each offset entry (`4` for [`Self::I32`], `8` for [`Self::I64`]).
    #[inline]
    #[must_use]
    pub const fn width(&self) -> u8 {
        match self {
            Self::I32(_) => 4,
            Self::I64(_) => 8,
        }
    }

    /// Number of offset entries (`row_count + 1`).
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::I32(buf) => buf.len(),
            Self::I64(buf) => buf.len(),
        }
    }

    /// Returns `true` if there are no offset entries.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Borrows the underlying raw offset bytes in native endianness.
    #[inline]
    #[must_use]
    pub fn as_raw(&self) -> &RawBuf {
        match self {
            Self::I32(buf) => buf.as_raw(),
            Self::I64(buf) => buf.as_raw(),
        }
    }

    /// Consumes the offsets and returns the underlying raw buffer without copying.
    #[inline]
    #[must_use]
    pub fn into_raw(self) -> RawBuf {
        match self {
            Self::I32(buf) => buf.into_raw(),
            Self::I64(buf) => buf.into_raw(),
        }
    }
}

/// A string or binary column laid out as one byte buffer and an offset array.
///
/// The offsets count bytes, including for UTF-8 strings. For example, the
/// strings `["é", "x"]` have offsets `[0, 2, 3]`. The first string occupies
/// two bytes even though it contains a single character.
///
/// Nulls are recorded separately. The binding checks [`aligned_validity`]
/// before interpreting a row's bytes as a value.
#[derive(Debug, Clone)]
pub struct FlatBytes {
    /// Contiguous UTF-8 or binary payload bytes.
    pub data: RawBuf,
    /// Start of each row in [`Self::data`], followed by the end of the last row.
    pub offsets: FlatOffsets,
    /// Whether the column contains UTF-8 text made up entirely of ASCII bytes.
    /// In that case byte offsets also count UTF-16 code units. Binary columns
    /// always report `false`.
    pub is_ascii: bool,
}

/// Normalizes a UTF-8 or binary column (`Utf8`, `LargeUtf8`, `Utf8View`,
/// `Binary`, `LargeBinary`, or `BinaryView`) into a contiguous [`FlatBytes`]
/// payload with 0-based offsets.
///
/// Reuses both `data` and `offsets` without copying when an offset-backed
/// column already starts at offset `0`. View columns are compacted in one pass.
///
/// # Errors
///
/// Returns [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput)
/// if `column` is not a string or binary column, or an error if compacting a
/// view column fails to allocate.
pub fn flatten_bytes(column: &IrColumn) -> Result<FlatBytes> {
    match column.data() {
        IrData::Utf8(v) => flatten_values(v.as_binary(), true),
        IrData::LargeUtf8(v) => flatten_values(v.as_binary(), true),
        IrData::Binary(v) => flatten_values(v, false),
        IrData::LargeBinary(v) => flatten_values(v, false),
        IrData::Utf8View(v) => flatten_views(v.as_binary(), true),
        IrData::BinaryView(v) => flatten_views(v, false),
        _ => Err(ParquetError::invalid_input(
            "Expected a string or binary column for flatten_bytes",
        )),
    }
}

/// Wraps an offset buffer in the [`FlatOffsets`] variant that preserves its
/// original integer width.
trait IntoFlatOffsets: Offset {
    fn into_flat_offsets(buf: IrBuf<Self>) -> FlatOffsets;
}

impl IntoFlatOffsets for i32 {
    fn into_flat_offsets(buf: IrBuf<Self>) -> FlatOffsets {
        FlatOffsets::I32(buf)
    }
}

impl IntoFlatOffsets for i64 {
    fn into_flat_offsets(buf: IrBuf<Self>) -> FlatOffsets {
        FlatOffsets::I64(buf)
    }
}

fn flatten_values<O: IntoFlatOffsets>(
    values: &BinaryValues<O>,
    check_ascii: bool,
) -> Result<FlatBytes> {
    let offsets = values.offsets();
    let first = offsets.first_usize();
    let last = offsets.last_usize();

    let data = if first == last {
        RawBuf::empty()
    } else {
        values
            .values()
            .try_slice(first..last)
            .map_err(ParquetError::from)?
    };

    let offset_buf = if first == 0 {
        let elem_bytes = size_of::<O>();
        let byte_start = offsets.offset() * elem_bytes;
        let byte_end = byte_start + (offsets.len() + 1) * elem_bytes;
        offsets
            .buffer()
            .as_raw()
            .try_slice(byte_start..byte_end)
            .and_then(RawBuf::try_into_typed::<O>)
            .map_err(ParquetError::from)?
    } else {
        let count = offsets.len() + 1;
        let mut rebased = Vec::new();
        rebased.try_reserve_exact(count).map_err(|err| {
            ParquetError::general_fmt(format_args!(
                "Cannot allocate {count} rebased offsets: {err}"
            ))
        })?;
        for &off in offsets.as_slice() {
            rebased.push(O::from_usize(off.as_usize() - first).expect("rebased offset fits in O"));
        }
        IrBuf::from_vec(rebased)
    };

    let is_ascii = check_ascii && data.as_bytes().is_ascii();
    Ok(FlatBytes {
        data,
        offsets: O::into_flat_offsets(offset_buf),
        is_ascii,
    })
}

fn flatten_views(views: &par1_ir::values::BinaryViews, check_ascii: bool) -> Result<FlatBytes> {
    let len = views.len();
    let mut total_bytes = 0usize;
    for i in 0..len {
        total_bytes = total_bytes
            .checked_add(views.value(i).len())
            .ok_or_else(|| ParquetError::general("Flattened view payload exceeds usize::MAX"))?;
    }

    if i32::try_from(total_bytes).is_ok() {
        flatten_views_typed::<i32>(views, total_bytes, check_ascii)
    } else {
        flatten_views_typed::<i64>(views, total_bytes, check_ascii)
    }
}

fn flatten_views_typed<O: IntoFlatOffsets>(
    views: &par1_ir::values::BinaryViews,
    total_bytes: usize,
    check_ascii: bool,
) -> Result<FlatBytes> {
    let len = views.len();
    let mut data = Vec::new();
    data.try_reserve_exact(total_bytes).map_err(|err| {
        ParquetError::general_fmt(format_args!(
            "Cannot allocate {total_bytes} bytes for flattened views: {err}"
        ))
    })?;

    let offset_count = len + 1;
    let mut offsets = Vec::new();
    offsets.try_reserve_exact(offset_count).map_err(|err| {
        ParquetError::general_fmt(format_args!(
            "Cannot allocate {offset_count} offsets for flattened views: {err}"
        ))
    })?;
    offsets.push(O::ZERO);

    for i in 0..len {
        let slice = views.value(i);
        data.extend_from_slice(slice);
        offsets.push(O::try_from_usize(data.len()).map_err(ParquetError::from)?);
    }

    let is_ascii = check_ascii && data.is_ascii();
    Ok(FlatBytes {
        data: RawBuf::from_vec(data),
        offsets: O::into_flat_offsets(IrBuf::from_vec(offsets)),
        is_ascii,
    })
}

#[cfg(test)]
mod tests {
    use par1_ir::BitBuilder;
    use par1_ir::buffer::IrBuf;
    use par1_ir::offset::Offsets;
    use par1_ir::schema::IrType;
    use par1_ir::values::{BinaryViews, Utf8Values};

    use super::*;

    fn make_utf8(items: &[Option<&str>]) -> IrColumn {
        let mut offsets = vec![0i32];
        let mut bytes = Vec::new();
        let mut valid = BitBuilder::new(items.len());
        for item in items {
            valid.append(item.is_some());
            bytes.extend_from_slice(item.unwrap_or_default().as_bytes());
            offsets.push(bytes.len() as i32);
        }
        let offsets = Offsets::try_new(IrBuf::from_vec(offsets), 0, items.len()).unwrap();
        let vals = Utf8Values::try_new(offsets, RawBuf::from_vec(bytes)).unwrap();
        IrColumn::from_utf8(vals, valid.finish_validity()).unwrap()
    }

    #[test]
    fn aligns_validity_boolean_and_fixed_values() {
        // 10 rows with a non-byte-aligned slice starting at bit 3.
        let mut val_b = BitBuilder::new(10);
        let mut bool_b = BitBuilder::new(10);
        let expected_valid = [
            true, true, true, false, true, false, true, true, false, true,
        ];
        let expected_vals = [
            false, true, false, true, true, false, true, false, true, true,
        ];
        for (&v, &b) in expected_valid.iter().zip(&expected_vals) {
            val_b.append(v);
            bool_b.append(b);
        }
        let bool_raw = RawBuf::from_vec(bool_b.finish_bit_buf().bits().as_bytes().to_vec());
        let col = IrColumn::from_bool(bool_raw, 0, 10, val_b.finish_validity()).unwrap();

        // Zero-copy aligned path.
        let full_v = aligned_validity(&col).unwrap();
        assert_eq!(full_v.bit_len, 10);
        assert_eq!(full_v.null_count, 3);
        assert_eq!(full_v.bytes.len(), 2);

        // Unaligned slice path (start = 3, len = 6).
        let sliced = col.slice(3, 6).unwrap();
        let sv = aligned_validity(&sliced).unwrap();
        assert_eq!(sv.bit_len, 6);
        assert_eq!(sv.null_count, 3);
        assert_eq!(sv.bytes.len(), 1);
        for i in 0..6 {
            let bit = (sv.bytes.as_bytes()[i / 8] >> (i % 8)) & 1 == 1;
            assert_eq!(bit, expected_valid[3 + i]);
        }

        let sb = aligned_boolean_values(&sliced).unwrap();
        assert_eq!(sb.len(), 1);
        for i in 0..6 {
            let bit = (sb.as_bytes()[i / 8] >> (i % 8)) & 1 == 1;
            assert_eq!(bit, expected_vals[3 + i]);
        }

        // Bufferless Null column returns None for aligned_validity.
        let null_col = IrColumn::from_null(5);
        assert!(null_col.is_null_column());
        assert!(aligned_validity(&null_col).is_none());

        // All-valid fixed column: aligned_validity -> None, fixed_values -> sliced bytes.
        let all_valid = IrColumn::from_typed(
            &IrType::Int32,
            IrBuf::from_vec(vec![10i32, 20, 30, 40]),
            0,
            4,
            None,
        )
        .unwrap();
        assert!(aligned_validity(&all_valid).is_none());
        assert!(aligned_boolean_values(&all_valid).is_err());

        let sliced_fixed = all_valid.slice(1, 2).unwrap();
        let (width, raw) = fixed_values(&sliced_fixed).unwrap();
        assert_eq!(width, 4);
        let ints: Vec<i32> = raw
            .as_bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| i32::from_ne_bytes(c))
            .collect();
        assert_eq!(ints, vec![20, 30]);
        assert!(fixed_values(&col).is_err());
    }

    #[test]
    fn flattens_utf8_sliced_and_views_with_ascii_detection() {
        let col = make_utf8(&[Some("alpha"), Some("beta"), Some("서울")]);
        let full = flatten_bytes(&col).unwrap();
        assert_eq!(full.offsets.width(), 4);
        assert_eq!(full.offsets.len(), 4);
        assert!(!full.is_ascii);
        assert_eq!(full.data.as_bytes(), "alphabeta서울".as_bytes());

        // Slice to ASCII-only window starting at row 1 -> rebases offsets to 0.
        let ascii_slice = col.slice(1, 1).unwrap();
        let flat_ascii = flatten_bytes(&ascii_slice).unwrap();
        assert!(flat_ascii.is_ascii);
        assert_eq!(flat_ascii.data.as_bytes(), b"beta");
        let FlatOffsets::I32(offs) = &flat_ascii.offsets else {
            panic!("expected I32 offsets");
        };
        assert_eq!(offs.as_slice(), &[0, 4]);
        assert_eq!(flat_ascii.offsets.as_raw().len(), 8);

        // Utf8View (both inline <=12 bytes and out-of-line >12 bytes).
        let long_str = "hello_parquet_view_payload";
        let slab = RawBuf::from_vec(long_str.as_bytes().to_vec());
        let mut inline_bytes = [0u8; 16];
        inline_bytes[0..4].copy_from_slice(&2u32.to_le_bytes());
        inline_bytes[4..6].copy_from_slice(b"hi");
        let inline_view = u128::from_le_bytes(inline_bytes);

        let mut long_bytes = [0u8; 16];
        long_bytes[0..4].copy_from_slice(&(long_str.len() as u32).to_le_bytes());
        long_bytes[4..8].copy_from_slice(&long_str.as_bytes()[0..4]);
        long_bytes[8..12].copy_from_slice(&0i32.to_le_bytes());
        long_bytes[12..16].copy_from_slice(&0i32.to_le_bytes());
        let long_view = u128::from_le_bytes(long_bytes);

        let bviews = BinaryViews::try_new(
            IrBuf::from_vec(vec![inline_view, long_view]),
            Box::new([slab]),
            0,
            2,
        )
        .unwrap();
        let uviews = bviews.try_into_utf8().unwrap();
        let view_col = IrColumn::from_utf8_view(uviews, None).unwrap();
        let flat_view = flatten_bytes(&view_col).unwrap();
        assert!(flat_view.is_ascii);
        assert_eq!(flat_view.offsets.width(), 4);
        assert_eq!(
            flat_view.data.as_bytes(),
            format!("hi{long_str}").as_bytes()
        );
        let raw_offs = flat_view.offsets.into_raw();
        assert_eq!(raw_offs.len(), 12);
    }
}
