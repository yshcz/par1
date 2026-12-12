use std::sync::Arc;

use bytes::Bytes;
use par1_format::errors::ParquetError;
use par1_format::types::{Encoding, PageType};
use par1_ir::column::{ColumnData, Values};
use par1_ir::schema::{DataType, Field, Schema};
use par1_ir::{IrBatch, IrColumn};
use parquet::file::reader::{FileReader, SerializedFileReader};

use crate::leaf::compute_leaves;
use crate::options::{BloomFilterOptions, BloomFilterPosition, ColumnOptions, DataPageVersion};
use crate::{ParquetWriter, WriteOptions};

fn sample_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("score", DataType::Int32, false),
    ]))
}

fn sample_batch(schema: &Arc<Schema>, start: i64, len: usize) -> IrBatch {
    let ids: Vec<i64> = (0..len).map(|i| start + i as i64).collect();
    let scores: Vec<i32> = (0..len).map(|i| ((start + i as i64) * 7) as i32).collect();
    let c0 = IrColumn::new(ColumnData::Int64(Values::Owned(ids)), 0, len, None).unwrap();
    let c1 = IrColumn::new(ColumnData::Int32(Values::Owned(scores)), 0, len, None).unwrap();
    IrBatch::new(Arc::clone(schema), vec![c0, c1], len).unwrap()
}

#[test]
fn sync_writer_decouples_data_page_version() {
    let schema = sample_schema();
    let b1 = sample_batch(&schema, 0, 120);
    let b2 = sample_batch(&schema, 120, 130);

    for page_version in [DataPageVersion::V1, DataPageVersion::V2] {
        for bf_pos in [BloomFilterPosition::AfterRowGroup, BloomFilterPosition::End] {
            let options = WriteOptions::new()
                .with_data_page_version(page_version)
                .with_max_row_group_rows(Some(80))
                .with_dictionary(false)
                .with_bloom_filter_position(bf_pos)
                .with_bloom_filter(Some(BloomFilterOptions::new().with_fpp(0.05)))
                .with_column(
                    "score",
                    ColumnOptions::new().with_encoding(Encoding::DELTA_BINARY_PACKED),
                )
                .with_metadata("k1", Some("v1".to_string()));

            let mut sync_w =
                ParquetWriter::try_new_with(Vec::new(), Arc::clone(&schema), options).unwrap();
            sync_w.write(&b1).unwrap();
            sync_w.flush().unwrap();
            sync_w.write(&b2).unwrap();
            sync_w.append_metadata("k2", Some("v2".to_string()));
            let (sync_meta, sync_bytes) = sync_w.finish_into_inner().unwrap();

            assert_eq!(sync_meta.file_metadata.num_rows, 250);
            assert_eq!(sync_meta.num_row_groups(), 4);

            // Per parquet.thrift, FileMetaData.version is always 1.
            assert_eq!(sync_meta.file_metadata.version, 1);

            // DataPageVersion::V2 does NOT silently switch fallback encoding away from PLAIN.
            let id_col = &sync_meta.row_groups[0].columns[0];
            let stats = id_col.encoding_stats.as_ref().unwrap();
            let expected_page = match page_version {
                DataPageVersion::V1 => PageType::DATA_PAGE,
                DataPageVersion::V2 => PageType::DATA_PAGE_V2,
            };
            assert!(
                stats
                    .iter()
                    .any(|s| s.page_type == expected_page && s.encoding == Encoding::PLAIN),
                "expected {expected_page:?} + PLAIN for id column, got {stats:?}"
            );

            // Explicitly configured DELTA_BINARY_PACKED on `score` is respected for both V1 and V2.
            let score_col = &sync_meta.row_groups[0].columns[1];
            let score_stats = score_col.encoding_stats.as_ref().unwrap();
            assert!(score_stats.iter().any(|s| {
                s.page_type == expected_page && s.encoding == Encoding::DELTA_BINARY_PACKED
            }));

            // Verify readable by reference `parquet` crate.
            let reader = SerializedFileReader::new(Bytes::from(sync_bytes)).unwrap();
            assert_eq!(reader.metadata().file_metadata().version(), 1);
            assert_eq!(reader.metadata().file_metadata().num_rows(), 250);
        }
    }
}

#[test]
fn parallel_assembly_works_without_allocating_internal_encoders() {
    let schema = sample_schema();
    let batch = sample_batch(&schema, 0, 64);
    let options = WriteOptions::new().with_dictionary(false);

    // Reference sequential write.
    let mut seq =
        ParquetWriter::try_new_with(Vec::new(), Arc::clone(&schema), options.clone()).unwrap();
    seq.write(&batch).unwrap();
    seq.flush_row_group().unwrap();
    seq.write(&batch).unwrap();
    let (_, expected) = seq.finish_into_inner().unwrap();

    // Sync unified parallel write (`write_row_group` + scoped `begin_row_group`).
    let mut sync_w = ParquetWriter::try_new_with(Vec::new(), Arc::clone(&schema), options).unwrap();
    assert_eq!(sync_w.metrics().memory_bytes, 0);
    let mut encoders = sync_w.column_encoders().unwrap();
    let leaves = compute_leaves(&schema, &batch).unwrap();

    let mut chunks: Vec<_> = encoders
        .iter_mut()
        .zip(&leaves)
        .map(|(e, l)| {
            e.write(l).unwrap();
            e.finish_chunk().unwrap()
        })
        .collect();
    sync_w.write_row_group(&mut chunks).unwrap();
    for (e, c) in encoders.iter_mut().zip(chunks) {
        e.recycle(c);
    }

    {
        let mut rg = sync_w.begin_row_group().unwrap();
        for (e, l) in encoders.iter_mut().zip(&leaves) {
            e.write(l).unwrap();
            let mut chunk = e.finish_chunk().unwrap();
            rg.append(&mut chunk).unwrap();
            e.recycle(chunk);
        }
        rg.finish().unwrap();
    }
    assert_eq!(sync_w.metrics().memory_bytes, 0);
    let (_, sync_out) = sync_w.finish_into_inner().unwrap();
    assert_eq!(sync_out, expected);
}

#[test]
fn mixing_buffered_rows_and_pre_encoded_chunks_requires_flush_row_group() {
    let schema = sample_schema();
    let batch = sample_batch(&schema, 0, 10);
    let leaves = compute_leaves(&schema, &batch).unwrap();

    let mut w = ParquetWriter::try_new(Vec::new(), Arc::clone(&schema)).unwrap();
    w.write(&batch).unwrap();
    assert_eq!(w.metrics().buffered_rows, 10);
    assert!(matches!(
        w.begin_row_group(),
        Err(ParquetError::InvalidInput(_))
    ));
    assert!(matches!(
        w.write_row_group(&mut []),
        Err(ParquetError::InvalidInput(_))
    ));
    // Writer remains open and usable.
    w.flush_row_group().unwrap();
    let mut encoders = w.column_encoders().unwrap();
    let mut chunks: Vec<_> = encoders
        .iter_mut()
        .zip(&leaves)
        .map(|(e, l)| {
            e.write(l).unwrap();
            e.finish_chunk().unwrap()
        })
        .collect();
    w.write_row_group(&mut chunks).unwrap();
    let meta = w.finish().unwrap();
    assert_eq!(meta.num_row_groups(), 2);
    assert_eq!(meta.file_metadata.num_rows, 20);
}

#[test]
fn row_group_guard_drop_rolls_back_when_empty_and_fails_when_partial() {
    let schema = sample_schema();
    let batch = sample_batch(&schema, 0, 8);
    let leaves = compute_leaves(&schema, &batch).unwrap();

    // Sync: empty drop rolls back.
    let mut w = ParquetWriter::try_new(Vec::new(), Arc::clone(&schema)).unwrap();
    {
        let _rg = w.begin_row_group().unwrap();
    }
    w.write(&batch).unwrap();
    let meta = w.finish().unwrap();
    assert_eq!(meta.file_metadata.num_rows, 8);

    // Sync: partial drop poisons writer.
    let mut w = ParquetWriter::try_new(Vec::new(), Arc::clone(&schema)).unwrap();
    let mut enc = w.column_encoders().unwrap();
    enc[0].write(&leaves[0]).unwrap();
    let mut c0 = enc[0].finish_chunk().unwrap();
    {
        let mut rg = w.begin_row_group().unwrap();
        rg.append(&mut c0).unwrap();
    }
    assert!(w.write(&batch).is_err());
    assert!(w.finish().is_err());
}

#[test]
fn invalid_options_rejected_before_writing_bytes() {
    let schema = sample_schema();
    let bad = WriteOptions::new().with_max_row_group_rows(Some(0));
    let mut out = Vec::new();
    let err = ParquetWriter::try_new_with(&mut out, schema, bad).unwrap_err();
    assert!(matches!(err, ParquetError::InvalidInput(_)));
    assert!(out.is_empty());
}
