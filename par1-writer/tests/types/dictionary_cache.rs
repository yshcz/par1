//! The per-dictionary cache of entry validation (`ByteArrayEncoder::
//! check_array`) identifies entries by `ArrayData::ptr_eq`, which compares buffer
//! pointers but not lengths. Entries whose data buffer is a shorter slice of the
//! one already checked pass as checked.

use std::sync::Arc;

use arrow::array::*;
use arrow::buffer::{Buffer, ScalarBuffer};
use arrow::datatypes::*;
use parquet::file::properties::WriterProperties;

fn dictionary(entries: ArrayRef) -> ArrayRef {
    Arc::new(
        DictionaryArray::<UInt32Type>::try_new(UInt32Array::from(vec![0u32]), entries).unwrap(),
    )
}

/// `views` (one view of 20 bytes at offset 0) over `data`.
fn views(views: ScalarBuffer<u128>, data: Buffer) -> ArrayRef {
    // SAFETY: deliberately not checked when `data` is shorter than 20 bytes, to model
    // an invalid input (as from FFI) that the writer otherwise rejects with an error
    Arc::new(unsafe { BinaryViewArray::new_unchecked(views, vec![data].into(), None) })
}

fn write(batches: &[ArrayRef]) -> std::thread::Result<parquet::errors::Result<()>> {
    let schema = Arc::new(Schema::new(vec![Field::new(
        "c",
        batches[0].data_type().clone(),
        true,
    )]));

    let props = WriterProperties::builder()
        .set_dictionary_enabled(false)
        .build();

    let batches: Vec<RecordBatch> = batches
        .iter()
        .map(|a| RecordBatch::try_new(Arc::clone(&schema), vec![Arc::clone(a)]).unwrap())
        .collect();

    std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        let mut out = Vec::new();
        let mut w = par1_compat::ArrowWriter::try_new(&mut out, Arc::clone(&schema), Some(props))?;

        for b in &batches {
            w.write(b)?;
        }

        w.close().map(|_| ())
    }))
}

#[test]
fn shorter_entries_buffer_is_rejected_after_a_valid_one() {
    let value = *b"abcdefghijklmnopqrst";
    let data = Buffer::from_vec(value.to_vec());
    let mut v = [0u8; 16];
    v[..4].copy_from_slice(&20u32.to_le_bytes());
    v[4..8].copy_from_slice(&value[..4]);
    let vb = ScalarBuffer::<u128>::from(vec![u128::from_le_bytes(v)]);
    let valid = dictionary(views(vb.clone(), data.clone()));

    // Same pointers, 10 of the 20 bytes the view refers to
    let invalid = dictionary(views(vb.clone(), data.slice_with_length(0, 10)));

    // Alone, the invalid array is rejected with an error
    let alone = write(std::slice::from_ref(&invalid));
    assert!(matches!(alone, Ok(Err(_))), "alone: {alone:?}");

    // After a valid array with the same buffer pointers it is taken as checked
    let after = write(&[valid, invalid]);

    assert!(
        matches!(after, Ok(Err(_))),
        "after a valid one: {:?}",
        after.map_err(|p| p.downcast_ref::<String>().cloned())
    );
}
