//! Inputs whose buffers end exactly at the last byte the writer may read, so
//! that an over-read faults under a guard-page allocator such as macOS
//! libgmalloc (`DYLD_INSERT_LIBRARIES=/usr/lib/libgmalloc.dylib
//! MALLOC_STRICT_SIZE=1`), and, in `guard_pages`, buffers placed against
//! pages that cannot be read.

use crate::helpers;

use std::sync::Arc;

use arrow::array::*;
use arrow::buffer::{BooleanBuffer, NullBuffer, OffsetBuffer, ScalarBuffer};
use arrow::datatypes::*;
use helpers::exact;
use parquet::file::properties::{EnabledStatistics, WriterProperties};

fn write(schema: &SchemaRef, batch: &RecordBatch, props: WriterProperties) -> Vec<u8> {
    let mut out = Vec::new();
    let mut w =
        par1_compat::ArrowWriter::try_new(&mut out, Arc::clone(schema), Some(props)).unwrap();
    w.write(batch).unwrap();
    w.close().unwrap();
    out
}

#[test]
fn buffers_ending_at_last_value() {
    for last_len in 0..40usize {
        for n in [1usize, 2, 3, 17, 300] {
            let mut data = vec![];
            let mut offsets = vec![0i32];
            for i in 0..n {
                let len = if i + 1 == n { last_len } else { i % 23 };
                data.extend((0..len).map(|k| b'a' + ((i + k) % 26) as u8));
                offsets.push(data.len() as i32);
            }

            let data_len = data.len();
            let values = exact(data);
            assert_eq!(values.len(), data_len);
            let offs = OffsetBuffer::new(ScalarBuffer::from(exact(
                offsets.iter().flat_map(|o| o.to_le_bytes()).collect(),
            )));

            let bits: Vec<bool> = (0..n).map(|i| i % 5 != 3 || i + 1 == n).collect();
            let mut bytes = vec![0u8; n.div_ceil(8)];
            for (i, b) in bits.iter().enumerate() {
                if *b {
                    bytes[i / 8] |= 1 << (i % 8);
                }
            }

            let nulls = NullBuffer::new(BooleanBuffer::new(exact(bytes), 0, n));
            let s = StringArray::new(offs.clone(), values.clone(), Some(nulls.clone()));
            let b = BinaryArray::new(offs, values, None);
            let views = StringViewArray::from_iter(s.iter());
            let schema = Arc::new(Schema::new(vec![
                Field::new("s", DataType::Utf8, true),
                Field::new("b", DataType::Binary, false),
                Field::new("v", DataType::Utf8View, true),
            ]));

            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![Arc::new(s), Arc::new(b), Arc::new(views)],
            )
            .unwrap();

            for props in [
                WriterProperties::default(),
                WriterProperties::builder()
                    .set_dictionary_enabled(false)
                    .set_write_page_header_statistics(true)
                    .build(),
                WriterProperties::builder()
                    .set_statistics_enabled(EnabledStatistics::Chunk)
                    .set_data_page_row_count_limit(2)
                    .build(),
            ] {
                let file = write(&schema, &batch, props);
                let reader = parquet::arrow::arrow_reader::ParquetRecordBatchReader::try_new(
                    bytes::Bytes::from(file),
                    1024,
                )
                .unwrap();

                let got: Vec<RecordBatch> = reader.collect::<Result<_, _>>().unwrap();
                let got = arrow::compute::concat_batches(&schema, &got).unwrap();
                assert_eq!(got, batch);
            }

            for (i, slice) in [(0usize, n), (n - 1, 1), (n / 2, n - n / 2)]
                .into_iter()
                .enumerate()
            {
                let sb = batch.slice(slice.0, slice.1);
                let file = write(&schema, &sb, WriterProperties::default());
                let reader = parquet::arrow::arrow_reader::ParquetRecordBatchReader::try_new(
                    bytes::Bytes::from(file),
                    1024,
                )
                .unwrap();

                let got: Vec<RecordBatch> = reader.collect::<Result<_, _>>().unwrap();
                let got = arrow::compute::concat_batches(&schema, &got).unwrap();
                assert_eq!(got, sb, "slice {i}");
            }
        }
    }
}

#[test]
fn fixed_width_exact_buffers() {
    for n in [1usize, 7, 8, 9, 63, 64, 65, 1000] {
        let vals: Vec<u8> = (0..n as i64).flat_map(|v| v.to_le_bytes()).collect();
        let a = Int64Array::new(ScalarBuffer::from(exact(vals)), None);
        let mut bytes = vec![0u8; n.div_ceil(8)];
        for i in 0..n {
            if i % 3 != 0 {
                bytes[i / 8] |= 1 << (i % 8);
            }
        }

        let nulls = NullBuffer::new(BooleanBuffer::new(exact(bytes), 0, n));
        let f: Vec<u8> = (0..n).flat_map(|v| (v as f32).to_le_bytes()).collect();
        let f = Float32Array::new(ScalarBuffer::from(exact(f)), Some(nulls));
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int64, false),
            Field::new("f", DataType::Float32, true),
        ]));

        let batch =
            RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(a), Arc::new(f)]).unwrap();

        for s in [(0, n), (n / 3, n - n / 3), (n - 1, 1)] {
            let sb = batch.slice(s.0, s.1);
            let file = write(&schema, &sb, WriterProperties::default());
            let reader = parquet::arrow::arrow_reader::ParquetRecordBatchReader::try_new(
                bytes::Bytes::from(file),
                1024,
            )
            .unwrap();

            let got: Vec<RecordBatch> = reader.collect::<Result<_, _>>().unwrap();
            assert_eq!(arrow::compute::concat_batches(&schema, &got).unwrap(), sb);
        }
    }
}
