//! Batch columns whose Arrow types differ from the writer schema's: in
//! parameters the physical values do not show (decimal precision and scale,
//! time zones), which must be rejected, and in layouts `parquet`'s
//! `ArrowWriter` accepts (offset widths and views of strings and binaries,
//! dictionaries, run-end encoding), which must be accepted and read back as
//! the reference's files do, flat and nested.

use crate::helpers;

use std::sync::Arc;

use arrow::array::*;
use arrow::buffer::{OffsetBuffer, ScalarBuffer};
use arrow::datatypes::*;
use bytes::Bytes;
use par1_arrow::schema::arrow_to_parquet_schema;
use par1_arrow::writer::{ColumnEncoder, LeafColumn, ParquetError, ParquetWriter, WriteOptions};
use par1_format::errors::ParquetErrorKind;

/// `array` written to a column of `writer_type` by both writers, and what
/// each reads back.
fn outcome(
    writer_type: DataType,
    array: ArrayRef,
) -> (
    Result<ArrayRef, ParquetError>,
    Result<ArrayRef, parquet::errors::ParquetError>,
) {
    let ws = Arc::new(Schema::new(vec![Field::new("c", writer_type, true)]));
    let bs = Arc::new(Schema::new(vec![Field::new(
        "c",
        array.data_type().clone(),
        true,
    )]));

    let batch = RecordBatch::try_new(bs, vec![array]).unwrap();
    let new = (|| {
        let mut out = vec![];
        let mut w = ParquetWriter::try_new(&mut out, Arc::clone(&ws))?;
        w.write(&batch)?;
        w.finish()?;
        let (data, _) = helpers::read(&Bytes::from(out));
        Ok(Arc::clone(data.column(0)))
    })();

    let old = (|| {
        let mut out = vec![];
        let mut w = parquet::arrow::ArrowWriter::try_new(&mut out, Arc::clone(&ws), None)?;
        w.write(&batch)?;
        w.close()?;
        let (data, _) = helpers::read(&Bytes::from(out));
        Ok(Arc::clone(data.column(0)))
    })();

    (new, old)
}

fn dec(values: &[i128], p: u8, s: i8) -> ArrayRef {
    Arc::new(
        Decimal128Array::from(values.to_vec())
            .with_precision_and_scale(p, s)
            .unwrap(),
    )
}

fn list(values: ArrayRef) -> ArrayRef {
    let n = values.len() as i32;
    Arc::new(ListArray::new(
        Arc::new(Field::new_list_field(values.data_type().clone(), true)),
        OffsetBuffer::new(ScalarBuffer::from(vec![0i32, n / 2, n])),
        values,
        None,
    ))
}

fn list_of(t: DataType) -> DataType {
    DataType::List(Arc::new(Field::new_list_field(t, true)))
}

/// Both writers reject it, and `par1` reports `InvalidInput`.
fn rejected_alike(writer_type: DataType, array: ArrayRef) {
    let ctx = format!("{writer_type} <- {}", array.data_type());
    match outcome(writer_type, array) {
        (Err(n), Err(_)) => assert!(
            matches!(n.kind(), ParquetErrorKind::InvalidInput(_)),
            "{ctx}: expected InvalidInput, got {n}"
        ),
        (n, o) => panic!("{ctx}: new {n:?}, reference {o:?}"),
    }
}

/// A Decimal128(10, 2) batch column written to a Decimal128(10, 3) column:
/// 1.23 must not be stored as 0.123.
#[test]
fn decimal_scale_mismatch_is_rejected() {
    rejected_alike(DataType::Decimal128(10, 3), dec(&[123, -4500], 10, 2));
}

#[test]
fn nested_decimal_scale_mismatch_is_rejected() {
    let values = dec(&[123, -4500, 7], 10, 2);
    rejected_alike(list_of(DataType::Decimal128(10, 3)), list(values));
}

/// 10^12 as Decimal128(18, 0) into a Decimal128(9, 0) (INT32) column must
/// not be truncated to 32 bits.
#[test]
fn decimal_precision_mismatch_is_rejected() {
    rejected_alike(
        DataType::Decimal128(9, 0),
        dec(&[1_000_000_000_000, 5], 18, 0),
    );
}

/// 10^28 as Decimal128(30, 0) into a Decimal128(20, 0) column of 9-byte
/// values.
#[test]
fn flba_decimal_precision_mismatch_is_rejected() {
    rejected_alike(
        DataType::Decimal128(20, 0),
        dec(&[10i128.pow(28), -3], 30, 0),
    );
}

/// UTC instants of a zoned timestamp must not become wall-clock times.
#[test]
fn timestamp_timezone_mismatch_is_rejected() {
    let zoned: ArrayRef = Arc::new(
        TimestampMicrosecondArray::from(vec![0i64, 3_600_000_000]).with_timezone("+05:00"),
    );

    rejected_alike(
        DataType::Timestamp(TimeUnit::Microsecond, None),
        Arc::clone(&zoned),
    );
    let local: ArrayRef = Arc::new(TimestampMicrosecondArray::from(vec![0i64, 1]));
    let utc = DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into()));
    rejected_alike(utc, local);
}

/// A leaf computed for another field than the encoder's is rejected by the
/// encoder, before it changes.
#[test]
fn leaves_of_other_fields_are_rejected_by_the_encoder() {
    let field = Field::new("c", DataType::Decimal128(10, 3), true);
    let schema = Schema::new(vec![field.clone()]);
    let parquet = arrow_to_parquet_schema(&schema, false, None).unwrap();

    let descr = Arc::clone(parquet.column(0));
    let mut encoder = ColumnEncoder::try_new(&field, descr, &WriteOptions::default()).unwrap();
    let other = Field::new("c", DataType::Decimal128(10, 2), true);
    let array = dec(&[123], 10, 2);
    let leaves = LeafColumn::compute(&other, &array).unwrap();
    assert!(encoder.write(&leaves[0]).is_err());
    let ok = LeafColumn::compute(&field, &dec(&[123], 10, 3)).unwrap();
    encoder.write(&ok[0]).unwrap();
    encoder.finish_chunk().unwrap();
}

fn dictionary(values: ArrayRef) -> ArrayRef {
    let keys = Int8Array::from_iter_values((0..values.len() as i8).rev());
    Arc::new(DictionaryArray::try_new(keys, values).unwrap())
}

fn runs(values: ArrayRef) -> ArrayRef {
    let ends = Int32Array::from_iter_values(1..=values.len() as i32);
    Arc::new(RunArray::<Int32Type>::try_new(&ends, &values).unwrap())
}

/// Every pair of writer type and batch type of the matrix: both writers
/// accept it and read back the same, or both reject it (with `par1` returning
/// `InvalidInput`), except where this writer is documented to be stricter.
#[test]
fn type_mismatch_matrix() {
    use DataType::*;
    let strings: ArrayRef = Arc::new(StringArray::from(vec!["a", "b"]));
    let i64s: ArrayRef = Arc::new(Int64Array::from(vec![1, 2]));
    let mut arrays: Vec<ArrayRef> = vec![
        Arc::new(BinaryArray::from(vec![&[0xffu8, 0xfe][..], b"ok"])),
        Arc::clone(&strings),
        Arc::new(LargeStringArray::from(vec!["c", "d"])),
        Arc::new(StringViewArray::from(vec!["e", "a-long-view-value-here"])),
        Arc::new(LargeBinaryArray::from(vec![&[0xffu8][..], b"x"])),
        Arc::new(BinaryViewArray::from(vec![&[0xc3u8][..], b"y"])),
        Arc::new(TimestampMicrosecondArray::from(vec![1, 2]).with_timezone("+05:00")),
        Arc::new(TimestampMicrosecondArray::from(vec![1, 2])),
        Arc::new(
            Decimal256Array::from(vec![i256::from(123), i256::from(5)])
                .with_precision_and_scale(40, 2)
                .unwrap(),
        ),
        Arc::new(
            Decimal64Array::from(vec![123, 5])
                .with_precision_and_scale(12, 2)
                .unwrap(),
        ),
        Arc::new(
            Decimal32Array::from(vec![123, 5])
                .with_precision_and_scale(7, 2)
                .unwrap(),
        ),
        Arc::new(
            FixedSizeBinaryArray::try_from_iter(vec![vec![1u8; 16], vec![2u8; 16]].into_iter())
                .unwrap(),
        ),
        Arc::clone(&i64s),
        Arc::new(Int32Array::from(vec![1, 2])),
        dictionary(Arc::clone(&strings)),
        dictionary(Arc::new(LargeStringArray::from(vec!["x", "y"]))),
        dictionary(Arc::clone(&i64s)),
        runs(Arc::clone(&strings)),
        runs(Arc::clone(&i64s)),
        Arc::new(BooleanArray::from(vec![true, false])),
        dictionary(Arc::new(BooleanArray::from(vec![true, false]))),
    ];
    arrays.push(list(Arc::new(LargeStringArray::from(vec!["p", "q", "r"]))));
    arrays.push(list(Arc::new(StringViewArray::from(vec!["p", "q", "r"]))));
    arrays.push(list(dictionary(Arc::new(Int64Array::from(vec![4, 5, 6])))));
    let dict = |t: DataType| Dictionary(Box::new(Int32), Box::new(t));
    let writer_types = vec![
        Utf8,
        Binary,
        LargeUtf8,
        Utf8View,
        LargeBinary,
        BinaryView,
        Timestamp(TimeUnit::Microsecond, None),
        Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
        Decimal256(40, 3),
        Decimal64(12, 3),
        Decimal32(7, 1),
        Decimal128(38, 2),
        FixedSizeBinary(16),
        Int64,
        Int32,
        Boolean,
        dict(Utf8),
        dict(Int64),
        list_of(Utf8),
        list_of(Int64),
        list_of(dict(Int64)),
    ];
    let mut differences = vec![];
    let mut cases = 0;
    for wt in &writer_types {
        for a in &arrays {
            cases += 1;
            let ctx = format!("{wt} <- {}", a.data_type());

            match outcome(wt.clone(), Arc::clone(a)) {
                (Ok(n), Ok(o)) if n.as_ref() == o.as_ref() => {}
                (Err(n), Err(_)) if matches!(n.kind(), ParquetErrorKind::InvalidInput(_)) => {}
                // This writer has no dictionary input of booleans
                (Err(n), Ok(_)) if wt == &Boolean && a.data_type() != &Boolean => {
                    assert!(
                        matches!(n.kind(), ParquetErrorKind::InvalidInput(_)),
                        "{ctx}: {n}"
                    );
                }
                (n, o) => differences.push(format!("{ctx}: new {n:?}, reference {o:?}")),
            }
        }
    }

    for d in &differences {
        eprintln!("{d}");
    }

    assert!(
        differences.is_empty(),
        "{} of {cases} differ",
        differences.len()
    );
}
