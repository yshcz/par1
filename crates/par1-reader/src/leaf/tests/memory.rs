//! What a read allocates and keeps: wide fixed-size binaries, the page
//! buffers views keep, the reuse of decompression buffers, and the value
//! bytes reserved for byte arrays.

use std::collections::BTreeSet;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::{Array, ArrayRef, StringArray, StringViewArray};
use arrow_schema::DataType;
use bytes::Bytes;
use par1_format::types::{CompressionCodec, Encoding, PhysicalType};
use rand::prelude::*;

use super::differential::{arrow_rs_codec, page_bodies, write_arrow_rs};
use super::generate::Settings;
use super::hostile::{column_of_length, meta, plain_v1, rle_run, v1_levels};
use super::{ChunkDecodeInfo, ChunkOptions, TestChunk, byte_limited_reader, chunks, footer};

/// A chunk of one page of `nulls` nulls of an optional fixed-size binary
/// column of `width` bytes, whose footer claims `num_values`.
fn null_page(width: i32, nulls: u32, num_values: u64) -> TestChunk {
    let body = v1_levels(&rle_run(u64::from(nulls), 0));
    TestChunk {
        data: Bytes::from(plain_v1(nulls, Encoding::PLAIN, &body)),
        column: Arc::new(column_of_length(
            PhysicalType::FIXED_LEN_BYTE_ARRAY,
            1,
            0,
            width,
        )),
        meta: meta(num_values, CompressionCodec::UNCOMPRESSED),
        rows: num_values as usize,
    }
}

#[test]
fn wide_fixed_size_binaries_reserve_what_they_hold() {
    // 64 nulls of 1 MiB, from a page of a few bytes: the array is 64 MiB,
    // and the read reserves no more
    let width = 1 << 20;
    let target = DataType::FixedSizeBinary(width);
    let chunk = null_page(width, 64, 64);
    assert!(chunk.data.len() < 32);
    let a = chunk.reader(&target).unwrap().read(65536).unwrap();
    assert_eq!((a.len(), a.null_count()), (64, 64));
    let values = a.as_fixed_size_binary().values();
    assert_eq!(values.len(), 64 << 20);
    assert_eq!(values.capacity(), 64 << 20);

    // A footer that claims more rows than the pages hold: no allocation
    // for them, an end of the chunk
    let chunk = null_page(width, 64, 1 << 16);
    let err = chunk.reader(&target).unwrap().read(65536).unwrap_err();
    assert!(
        matches!(err.kind(), par1_format::errors::ParquetErrorKind::EOF(_)),
        "{err}"
    );
}

#[test]
fn fixed_size_binary_batches_are_cut_by_their_bytes() {
    let width = 1 << 16;
    let target = DataType::FixedSizeBinary(width);
    let chunk = null_page(width, 300, 300);
    // By default, all of them
    assert_eq!(
        chunk.reader(&target).unwrap().read(1000).unwrap().len(),
        300
    );
    // With 4 MiB a batch, 64 at a time
    let mut r = byte_limited_reader(&chunk, &target, 4 << 20);
    let lens: Vec<usize> = (0..6).map(|_| r.read(1000).unwrap().len()).collect();
    assert_eq!(lens, [64, 64, 64, 64, 44, 0]);
    // At least one value, whatever the budget
    let mut r = byte_limited_reader(&chunk, &target, 0);
    assert_eq!(r.read(1000).unwrap().len(), 1);
}

/// A file of the arrow-rs writer of `values`, PLAIN, in v1 pages of 100
/// rows compressed with `codec`.
fn pages_of_100(values: ArrayRef, codec: &'static str) -> Bytes {
    let props = parquet::file::properties::WriterProperties::builder()
        .set_writer_version(parquet::file::properties::WriterVersion::PARQUET_1_0)
        .set_dictionary_enabled(false)
        .set_encoding(parquet::basic::Encoding::PLAIN)
        .set_data_page_size_limit(1 << 20)
        .set_data_page_row_count_limit(100)
        .set_write_batch_size(100)
        .set_compression(arrow_rs_codec(codec))
        .build();
    let batch =
        arrow_array::RecordBatch::try_from_iter_with_nullable([("c", values, false)]).unwrap();
    let mut out = Vec::new();
    let mut writer =
        parquet::arrow::ArrowWriter::try_new(&mut out, batch.schema(), Some(props)).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
    Bytes::from(out)
}

/// `n` strings: `long` (more than 12 bytes) for the rows of `long_rows`,
/// two bytes for the others.
fn strings(n: usize, long_rows: std::ops::Range<usize>) -> Vec<String> {
    (0..n)
        .map(|i| match long_rows.contains(&i) {
            // Of one length, so that pages of the same number of long values
            // decompress to the same number of bytes
            true => format!("a value longer than twelve bytes {i:04}"),
            false => format!("{:02}", i % 100),
        })
        .collect()
}

#[test]
fn views_keep_only_the_pages_they_point_into() {
    let mut rng = StdRng::seed_from_u64(30);
    for codec in ["uncompressed", "snappy"] {
        for (long_rows, buffers) in [(0..0, 0), (310..320, 1), (150..450, 4)] {
            let values = strings(1000, long_rows.clone());
            let array: ArrayRef = Arc::new(StringViewArray::from_iter_values(&values));
            let file = pages_of_100(Arc::clone(&array), codec);
            let chunk = &chunks(&file)[0];
            assert_eq!(page_bodies(&chunk.data).len(), 10);
            let got = chunk
                .reader(&DataType::Utf8View)
                .unwrap()
                .read(1000)
                .unwrap();
            assert_eq!(got.as_ref(), array.as_ref());
            let got = got.as_string_view();
            assert_eq!(got.data_buffers().len(), buffers, "{codec} {long_rows:?}");
        }
    }

    // A dictionary of short values keeps no buffer either
    let values = strings(1000, 0..0);
    let array: ArrayRef = Arc::new(StringViewArray::from_iter_values(&values));
    let settings = Settings {
        dictionary: true,
        dictionary_page_size: 1 << 20,
        ..Settings::random(&mut rng)
    };
    let file = write_arrow_rs(&array, &settings, &mut rng);
    for chunk in chunks(&file) {
        let got = chunk
            .reader(&DataType::Utf8View)
            .unwrap()
            .read(1000)
            .unwrap();
        assert!(got.as_string_view().data_buffers().is_empty());
    }
}

/// The addresses of the page bodies a reader of `chunk` into `target`
/// decodes, read a row at a time, every array kept.
fn page_addresses(chunk: &TestChunk, target: &DataType) -> BTreeSet<usize> {
    let mut r = chunk.reader(target).unwrap();
    let mut kept = Vec::new();
    let mut addresses = BTreeSet::new();
    for _ in 0..chunk.rows {
        kept.push(r.read(1).unwrap());
        addresses.insert(r.page_address().unwrap());
    }
    addresses
}

#[test]
fn decompression_buffers_are_reused_across_pages() {
    let short: ArrayRef = Arc::new(StringArray::from_iter_values(strings(1000, 0..0)));
    let long: ArrayRef = Arc::new(StringArray::from_iter_values(strings(1000, 0..1000)));
    for (values, target, reused) in [
        (&short, DataType::Utf8, true),
        (&long, DataType::Utf8, true),
        (&long, DataType::LargeBinary, true),
        (&short, DataType::Utf8View, true),
        // Views of long values keep their pages
        (&long, DataType::Utf8View, false),
    ] {
        let file = pages_of_100(Arc::clone(values), "snappy");
        let chunk = &chunks(&file)[0];
        let pages = page_bodies(&chunk.data).len();
        assert_eq!(pages, 10);
        let addresses = page_addresses(chunk, &target);
        let want = if reused { 1 } else { pages };
        assert_eq!(addresses.len(), want, "{target}");
    }
}

#[test]
fn byte_arrays_reserve_the_bytes_of_the_page() {
    let mut rng = StdRng::seed_from_u64(32);
    let values: Vec<String> = (0..500)
        .map(|_| {
            let len = rng.random_range(0..60);
            "x".repeat(len)
        })
        .collect();
    let array: ArrayRef = Arc::new(StringArray::from_iter_values(&values));
    for codec in ["uncompressed", "zstd"] {
        let settings = Settings {
            v2: false,
            dictionary: false,
            data_page_size: 1 << 20,
            page_rows: 1000,
            codec,
            row_group_rows: 1 << 20,
            required: true,
            ..Settings::random(&mut rng)
        };
        let file = write_arrow_rs(&array, &settings, &mut rng);
        let chunk = &chunks(&file)[0];
        assert_eq!(page_bodies(&chunk.data).len(), 1);
        let got = chunk.reader(&DataType::Utf8).unwrap().read(500).unwrap();
        assert_eq!(got.as_ref(), array.as_ref());
        // The values of the page, and the slack of the copies: no doubling
        let bytes = got.as_string::<i32>().values();
        assert_eq!(bytes.capacity(), bytes.len() + 64, "{codec}");
    }
}

#[test]
fn page_sizes_of_the_footer_are_not_trusted() {
    // A chunk whose footer claims a negative uncompressed size (once the
    // bound of its pages) reads as any other; the bound of the options
    // holds
    let array: ArrayRef = Arc::new(StringArray::from_iter_values(strings(1000, 0..1000)));
    let file = pages_of_100(Arc::clone(&array), "zstd");
    let footer = footer(&file);
    let chunk = &chunks(&file)[0];
    let mut rg = footer.row_groups()[0].clone();
    rg.column_mut(0).set_total_uncompressed_size(-1);
    let meta = ChunkDecodeInfo::from_metadata(rg.column(0), chunk.meta.file_offset).unwrap();
    let mut r = super::FlatLeafDecoder::try_new(
        chunk.data.clone(),
        &chunk.column,
        &meta,
        &par1_ir::schema::IrType::Utf8,
        &ChunkOptions::default(),
    )
    .unwrap();
    assert_eq!(r.read(1000).unwrap().as_ref(), array.as_ref());

    let small = ChunkOptions {
        max_page_size: 1000,
        ..ChunkOptions::default()
    };
    let mut r = chunk
        .reader_with(chunk.data.clone(), &DataType::Utf8, &small)
        .unwrap();
    let err = r.read(1000).unwrap_err().to_string();
    assert!(err.contains("limit of 1000 bytes"), "{err}");
}

/// Finding: a read of dictionary-encoded byte arrays reserved the mean
/// length of the dictionary's values times the values of the call (up to
/// 16 MiB), and the array kept that capacity: a chunk of empty strings and
/// one of 2 MiB returned batches of no value bytes that held 16 MiB each.
/// An array now holds at most about twice its bytes, for every byte-array
/// family.
#[test]
fn arrays_keep_no_reservation_they_do_not_use() {
    let mut rng = StdRng::seed_from_u64(33);
    let rows = 3 * 8192;
    let long = "x".repeat(2 << 20);
    let values: Vec<&str> = (0..rows)
        .map(|r| if r + 1 == rows { long.as_str() } else { "" })
        .collect();
    let array: ArrayRef = Arc::new(StringArray::from(values));
    let settings = Settings {
        v2: false,
        dictionary: true,
        dictionary_page_size: 4 << 20,
        data_page_size: 1 << 20,
        page_rows: 20_000,
        write_batch: 1024,
        codec: "zstd",
        row_group_rows: 1 << 20,
        required: true,
        encoding: None,
        ..Settings::random(&mut rng)
    };
    let file = write_arrow_rs(&array, &settings, &mut rng);
    assert!(file.len() < 1 << 20, "{}", file.len());
    let chunk = &chunks(&file)[0];
    for target in [DataType::Utf8, DataType::LargeUtf8, DataType::Binary] {
        let mut reader = chunk.reader(&target).unwrap();
        let mut at = 0;
        while at < rows {
            let got = reader.read(8192).unwrap();
            assert_eq!(
                got.as_ref(),
                arrow_cast_like(&array.slice(at, got.len()), &target).as_ref()
            );
            let data = got.to_data();
            let bytes = &data.buffers()[1];
            assert!(
                bytes.capacity() <= 2 * bytes.len() + (64 << 10),
                "{target} at {at}: {} bytes held for {}",
                bytes.capacity(),
                bytes.len()
            );
            let offsets = &data.buffers()[0];
            assert!(offsets.capacity() <= 2 * offsets.len() + (64 << 10));
            at += got.len();
        }
    }
}

/// The strings `a` as an array of `target`, `Utf8`, `LargeUtf8` or
/// `Binary`.
fn arrow_cast_like(a: &ArrayRef, target: &DataType) -> ArrayRef {
    let strings = a.as_string::<i32>();
    match target {
        DataType::LargeUtf8 => Arc::new(arrow_array::LargeStringArray::from_iter(strings)),
        DataType::Binary => Arc::new(arrow_array::BinaryArray::from_iter(
            strings.iter().map(|s| s.map(str::as_bytes)),
        )),
        _ => Arc::clone(a),
    }
}
