//! Tests of the decode task that the file-level tests cannot reach: batches
//! cut short by a column whose 32-bit offsets would overflow.

use std::sync::Arc;

use arrow_array::{Array, ArrayRef, LargeBinaryArray, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use bytes::Bytes;
use par1_format::metadata::{MetadataOptions, read_footer};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use rand::prelude::*;

use super::{DecodeColumn, DecodeTask};
use crate::column::tests::{TestChunk, byte_limited_reader};
use crate::column::{ChunkMeta, ChunkOptions, ColumnChunkReader};

/// A file of one row group of a `Utf8`, a `LargeBinary` and a `Utf8`
/// column, with nulls, and the arrow-rs reader's batch of it.
fn file(rng: &mut StdRng, rows: usize) -> (Bytes, RecordBatch) {
    let text = |rng: &mut StdRng| -> StringArray {
        (0..rows)
            .map(|_| {
                let len = rng.random_range(0..30);
                rng.random_bool(0.9).then(|| {
                    (0..len)
                        .map(|_| rng.random_range('a'..='z'))
                        .collect::<String>()
                })
            })
            .collect()
    };
    let a = text(rng);
    let c = text(rng);
    let b: LargeBinaryArray = (0..rows)
        .map(|_| {
            let len = rng.random_range(0..50);
            Some((0..len).map(|_| rng.random()).collect::<Vec<u8>>())
        })
        .collect();
    let batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("a", DataType::Utf8, true),
            Field::new("b", DataType::LargeBinary, false),
            Field::new("c", DataType::Utf8, true),
        ])),
        vec![Arc::new(a), Arc::new(b), Arc::new(c)],
    )
    .unwrap();
    let props = parquet::file::properties::WriterProperties::builder()
        .set_data_page_row_count_limit(100)
        .set_write_batch_size(50)
        .build();
    let mut out = Vec::new();
    let mut writer =
        parquet::arrow::ArrowWriter::try_new(&mut out, batch.schema(), Some(props)).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
    let file = Bytes::from(out);
    let expected = ParquetRecordBatchReaderBuilder::try_new(file.clone())
        .unwrap()
        .with_batch_size(rows)
        .build()
        .unwrap()
        .next()
        .unwrap()
        .unwrap();
    (file, expected)
}

/// The chunks of row group 0 of `file`.
fn chunks(file: &Bytes) -> Vec<TestChunk> {
    let meta = read_footer(file, &MetadataOptions::new()).unwrap();
    let rg = &meta.row_groups[0];
    (0..rg.num_columns())
        .map(|i| {
            let c = rg.column(i);
            let start = match c.dictionary_page_offset {
                Some(d) if d > 0 && d < c.data_page_offset => d,
                _ => c.data_page_offset,
            } as usize;
            let len = c.total_compressed_size as usize;
            TestChunk {
                data: file.slice(start..start + len),
                column: Arc::clone(meta.file_metadata.schema_descr.column(i)),
                meta: ChunkMeta::from_metadata(c, start as u64).unwrap(),
                rows: rg.num_rows as usize,
            }
        })
        .collect()
}

#[test]
fn a_batch_is_cut_to_its_shortest_column() {
    let mut rng = StdRng::seed_from_u64(11);
    let rows = 2000;
    let (file, expected) = file(&mut rng, rows);
    let schema = expected.schema();
    for limits in [
        [usize::MAX; 3],
        [40, usize::MAX, usize::MAX],
        [usize::MAX, 70, usize::MAX],
        [40, 70, 25],
        [13, 13, 13],
        [1, 1000, 1],
    ] {
        for (batch_size, range) in [(64, 0..rows), (7, 0..rows), (500, 0..1234), (1, 0..90)] {
            let chunks = chunks(&file);
            let columns: Vec<DecodeColumn> = chunks
                .iter()
                .zip(schema.fields())
                .map(|(chunk, field)| DecodeColumn {
                    leaf: 0,
                    descriptor: Arc::clone(&chunk.column),
                    data_type: field.data_type().clone(),
                })
                .collect();
            let readers: Vec<ColumnChunkReader> = chunks
                .iter()
                .zip(&columns)
                .zip(limits)
                .map(|((chunk, column), limit)| match limit {
                    usize::MAX => ColumnChunkReader::try_new(
                        chunk.data.clone(),
                        &chunk.column,
                        &chunk.meta,
                        &column.data_type,
                        &ChunkOptions::default(),
                    )
                    .unwrap(),
                    limit => byte_limited_reader(chunk, &column.data_type, limit),
                })
                .collect();
            let task = DecodeTask::with_readers(
                range.clone(),
                Arc::clone(&schema),
                columns.into(),
                readers,
                batch_size,
            );
            let batches: Vec<RecordBatch> = task.map(Result::unwrap).collect();
            let mut at = 0;
            let mut short = 0;
            for batch in &batches {
                let n = batch.num_rows();
                assert!(n > 0 && n <= batch_size);
                short += usize::from(n < batch_size && at + n < range.end);
                let want: Vec<ArrayRef> =
                    expected.columns().iter().map(|c| c.slice(at, n)).collect();
                for (got, want) in batch.columns().iter().zip(&want) {
                    assert_eq!(got.as_ref(), want.as_ref(), "{limits:?} {batch_size}");
                }
                at += n;
            }
            assert_eq!(at, range.end, "{limits:?} {batch_size}");
            if limits[0] == 13 && batch_size == 64 {
                assert!(short > 0, "no batch was cut short");
            }
        }
    }
}
