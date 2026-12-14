//! Statistics, chunk, row group and file metadata and the page index, against
//! what `parquet`'s reader decodes from the native bytes.

use std::sync::Arc;

use par1_compat::*;
use par1_format::metadata::{ColumnChunkMetaData, ColumnChunkRef, ParquetMetaData};
use par1_format::statistics::{StatValue, Statistics};
use par1_format::types::{CompressionCodec, PhysicalType};
use parquet::bloom_filter::Sbbf as PqSbbf;
use parquet::file::metadata as pqm;
use parquet::file::metadata::{PageIndexPolicy, ParquetMetaDataOptions, ParquetMetaDataReader};

use crate::data::assert_same_metadata;
use crate::generate::{
    File, Rng, metadata_as_read, random_bloom_filter, random_file, random_stats, random_value,
};

fn read(file: &File, options: ParquetMetaDataOptions) -> pqm::ParquetMetaData {
    ParquetMetaDataReader::new()
        .with_page_index_policy(PageIndexPolicy::Optional)
        .with_metadata_options(Some(options))
        .parse_and_finish(&file.bytes)
        .unwrap()
}

fn full_encoding_stats() -> ParquetMetaDataOptions {
    ParquetMetaDataOptions::new().with_encoding_stats_as_mask(false)
}

/// `s` as the native type holds what `parquet` exposes: the exactness of a
/// missing min or max is not observable.
fn canonical_statistics(s: &Statistics) -> Statistics {
    Statistics::new(s.min().cloned(), s.max().cloned())
        .with_distinct_count(s.distinct_count())
        .with_null_count(s.null_count())
        .with_min_max_encoding(s.min_max_encoding())
        .with_min_is_exact(s.min_is_exact())
        .with_max_is_exact(s.max_is_exact())
        .with_nan_count(s.nan_count())
}

/// `chunk` as it comes back from `parquet`.
fn canonical_chunk(chunk: ColumnChunkRef<'_>) -> ColumnChunkMetaData {
    let mut c = chunk.to_owned();
    let stats = c.statistics().map(canonical_statistics);
    c.set_statistics(stats);
    c
}

fn assert_native_same(a: &ParquetMetaData, b: &ParquetMetaData, what: &str) {
    assert_eq!(
        a.file_metadata(),
        b.file_metadata(),
        "{what}: file metadata"
    );
    assert_eq!(a.row_groups().len(), b.row_groups().len(), "{what}");
    for (i, (x, y)) in a.row_groups().iter().zip(b.row_groups()).enumerate() {
        for (j, (cx, cy)) in x.columns().zip(y.columns()).enumerate() {
            assert_eq!(cx, cy, "{what}: row group {i}, column {j}");
        }
        assert_eq!(x, y, "{what}: row group {i}");
    }
    assert_eq!(
        a.column_indexes(),
        b.column_indexes(),
        "{what}: column indexes"
    );
    assert_eq!(
        a.offset_indexes(),
        b.offset_indexes(),
        "{what}: offset indexes"
    );
}

#[test]
fn native_metadata_converts_to_what_parquet_reads() {
    let mut rng = Rng(0x0123_4567_89ab_cdef);
    let (mut chunks, mut column_indexes, mut offset_indexes, mut filters) = (0, 0, 0, 0);
    for i in 0..400 {
        let file = random_file(&mut rng);
        let what = format!("file {i}");
        let decoded = read(&file, full_encoding_stats());
        let expected = metadata_as_read(&file.metadata);
        let converted = parquet_metadata_to_parquet(&expected).unwrap();
        assert_same_metadata(&converted, &decoded, &what);

        // A row group converts on its own, with the schema converted once.
        let schema = Arc::new(
            schema_descriptor_to_parquet(file.metadata.file_metadata().schema_descr()).unwrap(),
        );
        for (rg, d) in expected.row_groups().iter().zip(decoded.row_groups()) {
            assert_eq!(&row_group_to_parquet(rg, &schema).unwrap(), d, "{what}");
            chunks += rg.num_columns();
        }

        // The bloom filters `parquet` reads are those converted.
        for (rg, (d, filters_of_rg)) in decoded
            .row_groups()
            .iter()
            .zip(&file.bloom_filters)
            .enumerate()
        {
            for (col, filter) in filters_of_rg.iter().enumerate() {
                let Some(filter) = filter else { continue };
                let read = PqSbbf::read_from_column_chunk(d.column(col), &file.bytes)
                    .unwrap()
                    .unwrap();
                let converted = bloom_filter_to_parquet(filter).unwrap();
                let (mut a, mut b) = (Vec::new(), Vec::new());
                read.write_bitset(&mut a).unwrap();
                converted.write_bitset(&mut b).unwrap();
                assert_eq!(a, b, "{what}: bloom filter {rg}, {col}");
                assert_eq!(&bloom_filter_from_parquet(&read).unwrap(), filter);
                filters += 1;
            }
        }
        if let Some(pi) = decoded.page_index() {
            for (rg, row_group) in decoded.row_groups().iter().enumerate() {
                for col in 0..row_group.num_columns() {
                    column_indexes += usize::from(pi.column_index(rg, col).is_some());
                    offset_indexes += usize::from(pi.offset_index(rg, col).is_some());
                }
            }
        }

        // `parquet` to native to `parquet` is the identity.
        let native = parquet_metadata_from_parquet(&decoded).unwrap();
        assert_same_metadata(
            &parquet_metadata_to_parquet(&native).unwrap(),
            &decoded,
            &format!("{what}, round trip"),
        );

        // Native to `parquet` to native keeps what `parquet` can hold.
        let back = parquet_metadata_from_parquet(&converted).unwrap();
        let canonical = ParquetMetaData::new(
            expected.file_metadata().clone(),
            expected
                .row_groups()
                .iter()
                .map(|rg| {
                    let mut rg = rg.clone();
                    let cols: Vec<_> = rg.columns().map(canonical_chunk).collect();
                    rg.set_columns(cols);
                    rg
                })
                .collect(),
        )
        .with_column_indexes(expected.column_indexes_ptr().cloned())
        .with_offset_indexes(expected.offset_indexes_ptr().cloned());
        assert_native_same(&back, &canonical, &format!("{what}, native round trip"));
    }
    // The sweep covers every part.
    assert!(chunks > 2000, "{chunks} chunks");
    assert!(column_indexes > 300, "{column_indexes} column indexes");
    assert!(offset_indexes > 300, "{offset_indexes} offset indexes");
    assert!(filters > 300, "{filters} bloom filters");
}

#[test]
fn statistics_of_every_type_round_trip() {
    let mut rng = Rng(42);
    for t in PhysicalType::VARIANTS.iter().copied() {
        for _ in 0..500 {
            let n = random_stats(&mut rng, t, 7);
            let o = statistics_to_parquet(&n, t).unwrap();
            assert_eq!(physical_type_from_parquet(o.physical_type()), t);
            assert_eq!(o.min_bytes_opt(), n.min_bytes());
            assert_eq!(o.max_bytes_opt(), n.max_bytes());
            assert_eq!(o.min_is_exact(), n.min_is_exact());
            assert_eq!(o.max_is_exact(), n.max_is_exact());
            assert_eq!(o.distinct_count_opt(), n.distinct_count());
            assert_eq!(o.null_count_opt(), n.null_count());
            assert_eq!(o.nan_count_opt(), n.nan_count());
            assert_eq!(
                o.is_min_max_deprecated(),
                !n.min_max_encoding().writes_current()
            );
            assert_eq!(
                o.is_min_max_backwards_compatible(),
                n.min_max_encoding().writes_deprecated()
            );
            let back = statistics_from_parquet(&o);
            assert_eq!(back, canonical_statistics(&n));
            assert_eq!(statistics_to_parquet(&back, t).unwrap(), o);
        }
    }
}

#[test]
fn statistics_keep_nan_bit_patterns_and_cut_like_the_reader() {
    // NaN payloads survive as bytes (the typed values do not compare equal).
    let nan = f32::from_bits(0x7fc0_1234);
    let n = Statistics::new(Some(StatValue::from(nan)), Some(StatValue::from(f32::NAN)))
        .with_null_count(Some(3))
        .with_nan_count(Some(5));
    let o = statistics_to_parquet(&n, PhysicalType::FLOAT).unwrap();
    assert_eq!(o.min_bytes_opt(), Some(&nan.to_le_bytes()[..]));
    assert_eq!(o.nan_count_opt(), Some(5));
    assert_eq!(statistics_from_parquet(&o), n);

    // Longer values keep their first bytes, as the footer decoder does.
    let long = Statistics::new(Some(StatValue::new(&[1, 0, 0, 0, 9])), None);
    let o = statistics_to_parquet(&long, PhysicalType::INT32).unwrap();
    assert_eq!(o.min_bytes_opt(), Some(&[1, 0, 0, 0][..]));
    let b = Statistics::new(Some(StatValue::new(&[2])), None);
    let o = statistics_to_parquet(&b, PhysicalType::BOOLEAN).unwrap();
    assert_eq!(o.min_bytes_opt(), Some(&[1][..]));

    // Shorter ones, and INT96 of another length, are errors.
    let short = Statistics::new(Some(StatValue::new(&[1, 2, 3])), None);
    assert!(statistics_to_parquet(&short, PhysicalType::INT32).is_err());
    assert!(statistics_to_parquet(&short, PhysicalType::DOUBLE).is_err());
    assert!(statistics_to_parquet(&short, PhysicalType::INT96).is_err());
    let empty = Statistics::new(None, Some(StatValue::new(&[])));
    assert!(statistics_to_parquet(&empty, PhysicalType::BOOLEAN).is_err());
    assert!(statistics_to_parquet(&empty, PhysicalType::BYTE_ARRAY).is_ok());
    let int96 = Statistics::new(Some(StatValue::new(&[7; 12])), None);
    let o = statistics_to_parquet(&int96, PhysicalType::INT96).unwrap();
    assert_eq!(o.min_bytes_opt(), Some(&[7; 12][..]));

    let mut rng = Rng(7);
    for _ in 0..100 {
        let v = random_value(&mut rng, PhysicalType::INT96, 0);
        let s = Statistics::new(Some(StatValue::new(&v)), None);
        let o = statistics_to_parquet(&s, PhysicalType::INT96).unwrap();
        assert_eq!(o.min_bytes_opt(), Some(&v[..]));
    }
}

/// What does not carry over, as the crate documents.
#[test]
fn documented_losses() {
    let mut rng = Rng(99);
    let mut file = random_file(&mut rng);
    while file.metadata.row_groups().is_empty()
        || file.metadata.row_groups()[0].num_columns() == 0
        || file.metadata.row_groups()[0]
            .column(0)
            .encoding_stats()
            .is_none_or(<[_]>::is_empty)
    {
        file = random_file(&mut rng);
    }

    // `parquet`'s default reader keeps page encoding stats as a mask, which
    // the native chunk cannot hold.
    let decoded = read(&file, ParquetMetaDataOptions::new());
    let chunk = decoded.row_group(0).column(0);
    assert!(chunk.page_encoding_stats_mask().is_some());
    assert_eq!(
        column_chunk_from_parquet(chunk).unwrap().encoding_stats(),
        None
    );

    // `parquet`'s builders cannot set the deprecated file offset.
    let schema = Arc::new(
        schema_descriptor_to_parquet(file.metadata.file_metadata().schema_descr()).unwrap(),
    );
    let mut chunk = file.metadata.row_groups()[0].column(0).to_owned();
    chunk.set_file_offset(1234);
    let o = column_chunk_to_parquet(&chunk, &schema.columns()[0]).unwrap();
    assert_eq!(o.file_offset(), 0);

    // Wire-format codecs round-trip losslessly.
    chunk.set_compression(CompressionCodec::ZSTD);
    let o = column_chunk_to_parquet(&chunk, &schema.columns()[0]).unwrap();
    assert_eq!(
        column_chunk_from_parquet(&o).unwrap().compression(),
        CompressionCodec::ZSTD
    );

    // A row group needs one chunk per leaf.
    let mut rg = file.metadata.row_groups()[0].clone();
    rg.push_column(chunk);
    assert!(row_group_to_parquet(&rg, &schema).is_err());

    // A bloom filter of a size a native filter cannot have.
    let odd = PqSbbf::new(&[0; 16]);
    assert!(bloom_filter_from_parquet(&odd).is_err());
    let filter = random_bloom_filter(&mut rng);
    assert_eq!(
        bloom_filter_from_parquet(&bloom_filter_to_parquet(&filter).unwrap()).unwrap(),
        filter
    );
}

/// A column index without null counts keeps them unknown both ways and in
/// the bytes, rather than getting counts of zero.
#[test]
fn column_index_without_null_counts_round_trips() {
    // One page of INT32 in Thrift compact: null_pages [false], min_values
    // [1], max_values [2], boundary_order UNORDERED, no null_counts.
    let bytes: &[u8] = &[
        0x19, 0x12, 0x02, // null_pages
        0x19, 0x18, 0x04, 1, 0, 0, 0, // min_values
        0x19, 0x18, 0x04, 2, 0, 0, 0, // max_values
        0x15, 0x00, // boundary_order
        0x00,
    ];
    let pq = parquet::file::page_index::index_reader::decode_column_index(
        bytes,
        parquet::basic::Type::INT32,
    )
    .unwrap();
    assert!(pq.null_counts().is_none());

    let native = column_index_from_parquet(&pq).unwrap();
    assert_eq!(native.null_counts(), None);
    let back = column_index_to_parquet(&native, PhysicalType::INT32).unwrap();
    assert!(back.null_counts().is_none());
    assert_eq!(back, pq);
    let mut out = Vec::new();
    par1_format::metadata::encode_column_index(&mut out, &native).unwrap();
    assert_eq!(out, bytes);
}
