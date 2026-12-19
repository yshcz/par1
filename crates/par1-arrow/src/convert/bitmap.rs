//! Stateless zero-copy conversions between `par1-ir` bitmaps and Arrow
//! boolean buffers and arrays.

use arrow_array::{Array, BooleanArray};
use arrow_buffer::BooleanBuffer;
use par1_format::errors::Result;
use par1_ir::BitBuf;
use par1_ir::buffer::RawBuf;

use super::buffers::{raw_shared_buf, raw_to_buffer};

/// Transfers a packed bitmap's backing buffer and bit window to Arrow.
pub fn bitmap_to_boolean_buffer(bitmap: BitBuf) -> BooleanBuffer {
    let (values, offset, len) = bitmap.into_parts();
    BooleanBuffer::new(raw_to_buffer::<u8>(values, raw_shared_buf), offset, len)
}

/// Converts a packed bitmap to a non-null Arrow boolean array without copying.
pub fn bitmap_to_boolean_array(bitmap: BitBuf) -> BooleanArray {
    BooleanArray::new(bitmap_to_boolean_buffer(bitmap), None)
}

/// Shares an Arrow boolean buffer with a packed bitmap, retaining its bit offset.
pub fn boolean_buffer_to_bitmap(bits: &BooleanBuffer) -> Result<BitBuf> {
    if bits.is_empty() {
        return Ok(BitBuf::try_new(RawBuf::empty(), 0, 0)?);
    }
    let inner = bits.inner();
    let values = if inner.is_empty() {
        RawBuf::empty()
    } else {
        RawBuf::from_owner(crate::ArrowBufferOwner::new(inner.clone()))
    };
    Ok(BitBuf::try_new(values, bits.offset(), bits.len())?)
}

/// Converts an Arrow boolean array to a pass mask, treating NULL as false.
/// If there are no nulls, the result shares the values buffer and bit offset.
/// Otherwise, the two logical bit windows are intersected into a new packed buffer.
pub fn boolean_array_to_bitmap(array: &BooleanArray) -> Result<BitBuf> {
    let values = array.values();
    if let Some(validity) = array.nulls().filter(|nulls| nulls.null_count() != 0) {
        boolean_buffer_to_bitmap(&(values & validity.inner()))
    } else {
        boolean_buffer_to_bitmap(values)
    }
}

#[cfg(test)]
mod tests {
    use arrow_buffer::NullBuffer;

    use super::*;

    #[test]
    fn bitmap_round_trip_shares_storage_and_sliced_bit_offset() {
        let values = vec![0b1011_0101, 0b0101_0110];
        let address = values.as_ptr();
        let bitmap = BitBuf::try_new(RawBuf::from_vec(values), 5, 8).unwrap();
        let array = bitmap_to_boolean_array(bitmap);
        assert_eq!(array.values().inner().as_ptr(), address);
        let sliced = array.slice(2, 4);
        let bitmap = boolean_array_to_bitmap(&sliced).unwrap();
        assert_eq!(bitmap.mask().bytes().as_ptr(), address);
        assert_eq!(bitmap.mask().offset(), 7);
        assert_eq!(bitmap_to_boolean_array(bitmap), sliced);

        let empty = BooleanBuffer::new(arrow_buffer::Buffer::from_vec(Vec::<u8>::new()), 0, 0);
        let empty_bitmap = boolean_buffer_to_bitmap(&empty).unwrap();
        assert!(empty_bitmap.is_empty());

        // An empty slice of a non-empty Arrow buffer must not retain the backing buffer.
        let backing = BooleanBuffer::from(vec![true; 128]);
        let empty_slice = backing.slice(64, 0);
        let empty_slice_bitmap = boolean_buffer_to_bitmap(&empty_slice).unwrap();
        assert!(empty_slice_bitmap.is_empty());
        assert_eq!(empty_slice_bitmap.bits().len(), 0);
    }

    #[test]
    fn nullable_mask_intersects_independently_sliced_windows() {
        let values = BooleanBuffer::from(vec![false, true, true, false, true, true]).slice(1, 4);
        let validity =
            BooleanBuffer::from(vec![false, false, false, true, true, false]).slice(2, 4);
        let array = BooleanArray::new(values, Some(NullBuffer::new(validity))).slice(1, 3);
        assert_ne!(array.values().offset(), array.nulls().unwrap().offset());
        let bitmap = boolean_array_to_bitmap(&array).unwrap();
        assert_eq!(bitmap.len(), 3);
        assert_eq!(bitmap.count_set(), 1);
        assert_eq!(
            bitmap_to_boolean_array(bitmap),
            BooleanArray::from(vec![true, false, false])
        );
    }
}
