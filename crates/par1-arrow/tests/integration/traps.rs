//! Files as writers that are not the specification write them: footers
//! whose offsets or sizes are wrong for some writers, pages the reader must
//! skip, annotations it must ignore, encodings that change within a chunk.
//! Each file is made from one of the arrow-rs writer, edited, and read by
//! par1 against the values written; arrow-rs is compared where it reads the
//! file, and where it fails the test says so.

use std::sync::Arc;

use arrow_array::{Array, ArrayRef, Int32Array, Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use bytes::Bytes;
use par1_arrow::reader::{
    ColumnSelector, OpenOptions, ParquetError, ParquetFile, ScanOptions, SchemaOptions,
};
use par1_format::metadata::{
    DecodedFooter, FileMetadata, MetadataOptions, decode_footer_body, encode_footer,
};
use par1_format::page_header::{
    DataPageV1Header, PageHeaderOptions, PageKind, decode_page_header, encode_data_page_v1_header,
};
use par1_format::types::{Encoding as ParEncoding, LogicalType, SortOrder};
use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::arrow_writer::ArrowWriterOptions;
use parquet::basic::{Compression, Encoding};
use parquet::file::properties::{EnabledStatistics, WriterProperties, WriterVersion};

/// `batch` written by arrow-rs with `props`, in one row group per
/// `rows_per_group` rows.
fn arrow_rs_file(batch: &RecordBatch, props: WriterProperties) -> Bytes {
    let options = ArrowWriterOptions::new()
        .with_properties(props)
        .with_skip_arrow_metadata(true);
    let mut out = Vec::new();
    let mut writer = ArrowWriter::try_new_with_options(&mut out, batch.schema(), options).unwrap();
    writer.write(batch).unwrap();
    writer.close().unwrap();
    Bytes::from(out)
}

/// Properties that write no page index nor statistics, so that pages can be
/// moved without leaving an index that points at the old places.
fn plain_props() -> parquet::file::properties::WriterPropertiesBuilder {
    WriterProperties::builder()
        .set_statistics_enabled(EnabledStatistics::None)
        .set_offset_index_disabled(true)
}

/// Where the footer of `file` starts, and the metadata it holds.
fn footer(file: &[u8]) -> (usize, DecodedFooter) {
    let at = file.len() - 8;
    let len = u32::from_le_bytes(file[at..at + 4].try_into().unwrap()) as usize;
    let start = at - len;
    let metadata = decode_footer_body(&file[start..at], &MetadataOptions::new()).unwrap();
    (start, metadata)
}

/// `data` (a file up to its footer) with the footer of `metadata`.
fn with_footer(data: &[u8], metadata: &DecodedFooter) -> Bytes {
    let mut out = data.to_vec();
    encode_footer(
        &mut out,
        metadata.properties(),
        metadata.schema(),
        metadata.row_groups(),
        true,
    )
    .unwrap();
    Bytes::from(out)
}

/// `file` with its footer metadata edited by `edit`.
fn edit_footer(file: &Bytes, edit: impl FnOnce(&mut DecodedFooter)) -> Bytes {
    let (start, mut metadata) = footer(file);
    edit(&mut metadata);
    with_footer(&file[..start], &metadata)
}

/// Every batch of `file` by par1.
fn ours(file: &Bytes) -> Result<Vec<RecordBatch>, ParquetError> {
    let metadata = ParquetFile::open(file, OpenOptions::default())?;
    metadata
        .scan(ScanOptions::default())?
        .into_reader(file.clone())
        .collect()
}

/// Every batch of `file` by arrow-rs.
fn theirs(file: &Bytes) -> parquet::errors::Result<Vec<RecordBatch>> {
    let reader = ParquetRecordBatchReaderBuilder::try_new(file.clone())?.build()?;
    Ok(reader.collect::<Result<Vec<_>, _>>()?)
}

/// Asserts that `batches` hold the rows of `expected`, in order.
fn assert_rows(batches: &[RecordBatch], expected: &RecordBatch, context: &str) {
    let rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(rows, expected.num_rows(), "{context}");
    let mut offset = 0;
    for batch in batches {
        assert_eq!(batch.num_columns(), expected.num_columns(), "{context}");
        for (got, want) in batch.columns().iter().zip(expected.columns()) {
            let want = want.slice(offset, batch.num_rows());
            assert_eq!(got.as_ref(), want.as_ref(), "{context}");
        }
        offset += batch.num_rows();
    }
}

/// `rows` rows: an `INT64` column and a string column of few values (so
/// that both are dictionary-encoded), a third of the strings null.
fn sample(rows: usize) -> RecordBatch {
    let ints: ArrayRef = Arc::new(Int64Array::from_iter_values(
        (0..rows as i64).map(|i| i * 7 % 13),
    ));
    let strings: ArrayRef = Arc::new(StringArray::from_iter(
        (0..rows).map(|i| (i % 3 != 0).then(|| format!("value {}", i % 5))),
    ));
    RecordBatch::try_from_iter([("i", ints), ("s", strings)]).unwrap()
}

/// The length of the page header at `at` in `file` and of its body.
fn page_at(file: &[u8], at: usize) -> (usize, usize, i32) {
    let (header, len) = decode_page_header(&file[at..], &PageHeaderOptions::new()).unwrap();
    (len, header.compressed_size, header.kind.code())
}

/// `ColumnChunk.file_offset` and `RowGroup.file_offset` mean different
/// things to different writers (parquet-mr 1.12.0 wrote a wrong row group
/// offset, PARQUET-2078); chunks are found from their page offsets only.
#[test]
fn file_offsets_are_not_used() {
    let batch = sample(3000);
    let file = arrow_rs_file(
        &batch,
        plain_props()
            .set_max_row_group_row_count(Some(1000))
            .build(),
    );
    let edited = edit_footer(&file, |m| {
        let mut row_groups = m.row_groups().to_vec();
        for (i, rg) in row_groups.iter_mut().enumerate() {
            rg.set_file_offset(Some(-7 - i as i64));
            for col in 0..rg.num_columns() {
                rg.column_mut(col).set_file_offset(1 << 50);
            }
        }
        m.set_row_groups(row_groups.into());
    });
    assert_rows(&ours(&edited).unwrap(), &batch, "garbage file offsets");
    assert_rows(&theirs(&edited).unwrap(), &batch, "arrow-rs");
}

/// A `dictionary_page_offset` of 0 means no dictionary to parquet-mr
/// 1.12.0 (parquet-testing's `dict-page-offset-zero.parquet`), and old
/// writers point `data_page_offset` at the dictionary page and leave
/// `dictionary_page_offset` out: a chunk starts at the dictionary page
/// offset only if it is above 0 and before the data page offset.
#[test]
fn dictionary_page_offsets_of_zero_or_left_out() {
    let batch = sample(2000);
    let plain = arrow_rs_file(&batch, plain_props().set_dictionary_enabled(false).build());
    let zero = edit_footer(&plain, |m| {
        let mut row_groups = m.row_groups().to_vec();
        for col in 0..row_groups[0].num_columns() {
            let mut chunk = row_groups[0].column_mut(col);
            assert_eq!(chunk.as_ref().dictionary_page_offset(), None);
            chunk.set_dictionary_page_offset(Some(0));
        }
        m.set_row_groups(row_groups.into());
    });
    assert_rows(&ours(&zero).unwrap(), &batch, "dictionary page offset 0");

    let dictionary = arrow_rs_file(&batch, plain_props().build());
    let left_out = edit_footer(&dictionary, |m| {
        let mut row_groups = m.row_groups().to_vec();
        for col in 0..row_groups[0].num_columns() {
            let mut chunk = row_groups[0].column_mut(col);
            let at = chunk.as_ref().dictionary_page_offset().unwrap();
            assert!(at > 0 && at < chunk.as_ref().data_page_offset());
            chunk.set_dictionary_page_offset(None);
            chunk.set_data_page_offset(at);
        }
        m.set_row_groups(row_groups.into());
    });
    assert_rows(
        &ours(&left_out).unwrap(),
        &batch,
        "no dictionary page offset",
    );
    assert_rows(&theirs(&left_out).unwrap(), &batch, "arrow-rs");
}

/// parquet-mr before 1.2.9 left the dictionary page header out of a
/// chunk's `total_compressed_size` (PARQUET-816), and wrote no
/// `dictionary_page_offset`: for such a `created_by` the reader reads 100
/// bytes past the chunk, as Arrow C++ does. parquet-testing's
/// `nation.dict-malformed.parquet` (`created_by` "parquet-mr") is such a
/// file; arrow-rs fails on it ("Invalid page header"), and on this one.
#[test]
fn old_parquet_mr_chunk_sizes_leave_out_the_dictionary_header() {
    let batch = sample(2000);
    let file = arrow_rs_file(&batch, plain_props().build());
    let short = |created_by: &str| {
        edit_footer(&file, |m| {
            let mut row_groups = m.row_groups().to_vec();
            for col in 0..row_groups[0].num_columns() {
                let mut chunk = row_groups[0].column_mut(col);
                let at = chunk.as_ref().dictionary_page_offset().unwrap();
                let (header_len, _, code) = page_at(&file, at as usize);
                assert_eq!(code, 2, "a dictionary page");
                chunk.set_dictionary_page_offset(None);
                chunk.set_data_page_offset(at);
                let new_size = chunk.as_ref().total_compressed_size() - header_len as i64;
                chunk.set_total_compressed_size(new_size);
            }
            m.set_row_groups(row_groups.into());
            m.properties_mut()
                .set_created_by(Some(created_by.to_string()));
        })
    };
    for created_by in [
        "parquet-mr version 1.2.8 (build abc)",
        "parquet-mr version 1.2",
        "parquet-mr",
    ] {
        let old = short(created_by);
        assert_rows(&ours(&old).unwrap(), &batch, created_by);
        assert!(theirs(&old).is_err(), "arrow-rs reads {created_by}");
    }
    // From a writer without the bug, the chunk is as long as it says.
    for created_by in ["parquet-mr version 1.2.9", "parquet-cpp version 1.0.0"] {
        assert!(ours(&short(created_by)).is_err(), "{created_by}");
    }
}

/// The page header of a page of type `page_type` (written as an `i32` of
/// one byte) of a body of `len` bytes of garbage, carrying the struct of a
/// Data Page v1 as well.
fn foreign_page(page_type: i32, len: usize) -> Vec<u8> {
    let mut out = Vec::new();
    encode_data_page_v1_header(
        &mut out,
        &DataPageV1Header {
            uncompressed_size: len,
            compressed_size: len,
            crc: None,
            num_values: 1000,
            encoding: ParEncoding::PLAIN,
            def_level_encoding: ParEncoding::RLE,
            rep_level_encoding: ParEncoding::RLE,
            statistics: None,
        },
    )
    .unwrap();
    // Field 1, an i32: its header byte, then the zigzag varint of the type.
    assert_eq!(out[0], 0x15);
    out[1] = u8::try_from(page_type * 2).unwrap();
    out.extend(std::iter::repeat_n(0xa5, len));
    out
}

/// "Page types: Additional page types can be added and safely skipped",
/// and no writer is known to write the index page of the format: a reader
/// skips both by their size, whatever their header holds. arrow-rs skips
/// index pages and fails on a page type it does not know ("Unexpected
/// PageType").
#[test]
fn pages_of_unknown_types_and_index_pages_are_skipped() {
    let values: ArrayRef = Arc::new(Int32Array::from_iter_values(0..5000));
    let batch = RecordBatch::try_from_iter([("v", values)]).unwrap();
    let props = plain_props()
        .set_dictionary_enabled(false)
        .set_data_page_row_count_limit(1000)
        .set_write_batch_size(1000)
        .build();
    let file = arrow_rs_file(&batch, props);
    let (start, metadata) = footer(&file);
    let chunk = metadata.row_groups()[0].column(0);
    let first = chunk.data_page_offset() as usize;
    let (header_len, body_len, code) = page_at(&file, first);
    assert_eq!(code, 0);
    let after_first = first + header_len + body_len;
    assert!(
        after_first < first + chunk.total_compressed_size() as usize,
        "one page"
    );

    for (inserted, arrow_rs_reads) in [
        (foreign_page(1, 0), true),
        (foreign_page(1, 12), true),
        (foreign_page(9, 33), false),
        (
            [foreign_page(4, 5), foreign_page(60, 0), foreign_page(1, 3)].concat(),
            false,
        ),
    ] {
        let mut data = file[..after_first].to_vec();
        data.extend_from_slice(&inserted);
        data.extend_from_slice(&file[after_first..start]);
        let mut edited = metadata.clone();
        let mut row_groups = edited.row_groups().to_vec();
        let new_size = row_groups[0].column(0).total_compressed_size() + inserted.len() as i64;
        row_groups[0]
            .column_mut(0)
            .set_total_compressed_size(new_size);
        edited.set_row_groups(row_groups.into());
        let edited = with_footer(&data, &edited);
        assert_rows(&ours(&edited).unwrap(), &batch, "skipped pages");
        match theirs(&edited) {
            Ok(batches) if arrow_rs_reads => assert_rows(&batches, &batch, "arrow-rs"),
            Err(e) if !arrow_rs_reads => assert!(e.to_string().contains("PageType"), "{e}"),
            other => panic!("arrow-rs: {:?}", other.map(|b| b.len())),
        }
    }
}

/// Writers fall back from the dictionary to PLAIN within a chunk when the
/// dictionary grows too large: both encodings in one chunk.
#[test]
fn dictionary_and_plain_pages_in_one_chunk() {
    let strings: ArrayRef = Arc::new(StringArray::from_iter_values(
        (0..20_000).map(|i| format!("a fairly long string value {}", i % 4000)),
    ));
    let batch = RecordBatch::try_from_iter([("s", strings)]).unwrap();
    let props = plain_props()
        .set_dictionary_page_size_limit(4096)
        .set_data_page_size_limit(4096)
        .build();
    let file = arrow_rs_file(&batch, props);
    let metadata = ParquetFile::open(&file, OpenOptions::default()).unwrap();
    let chunk = metadata
        .row_group(0)
        .unwrap()
        .column(ColumnSelector::leaf(0))
        .unwrap();
    let encodings: Vec<String> = chunk.encodings().map(|e| e.to_string()).collect();
    assert!(
        encodings.iter().any(|e| e == "PLAIN") && encodings.iter().any(|e| e == "RLE_DICTIONARY"),
        "{encodings:?}"
    );
    assert_rows(&ours(&file).unwrap(), &batch, "fallback");
}

/// A Data Page v2 may be stored uncompressed in a compressed chunk
/// (`is_compressed = false`): arrow-rs does so when compression does not
/// shrink the page. Only parquet-cpp before Arrow 3.0 set the flag wrongly
/// (ARROW-10353); a modern writer's flag is read as it says.
#[test]
fn v2_pages_stored_uncompressed_in_a_compressed_chunk() {
    // Pages of noise that Snappy cannot shrink, and pages of zeros.
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let values: ArrayRef = Arc::new(Int64Array::from_iter_values((0..20_000).map(|i| {
        if (i / 1000) % 2 == 0 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state as i64
        } else {
            0
        }
    })));
    let batch = RecordBatch::try_from_iter([("v", values)]).unwrap();
    let props = plain_props()
        .set_writer_version(WriterVersion::PARQUET_2_0)
        .set_compression(Compression::SNAPPY)
        .set_dictionary_enabled(false)
        .set_encoding(Encoding::PLAIN)
        .set_data_page_row_count_limit(1000)
        .set_write_batch_size(1000)
        .build();
    let file = arrow_rs_file(&batch, props);
    let (_, metadata) = footer(&file);
    let chunk = metadata.row_groups()[0].column(0);
    let (mut at, end) = (
        chunk.data_page_offset() as usize,
        (chunk.data_page_offset() + chunk.total_compressed_size()) as usize,
    );
    let mut flags = Vec::new();
    while at < end {
        let (header, len) = decode_page_header(&file[at..], &PageHeaderOptions::new()).unwrap();
        if let PageKind::DataPageV2(v2) = header.kind {
            flags.push(v2.is_compressed);
        }
        at += len + header.compressed_size;
    }
    assert!(flags.contains(&true) && flags.contains(&false), "{flags:?}");
    assert_rows(&ours(&file).unwrap(), &batch, "mixed is_compressed");
    assert_rows(&theirs(&file).unwrap(), &batch, "arrow-rs");
}

/// parquet-cpp before Arrow 3.0 marked every Data Page v2 it compressed as
/// not compressed (ARROW-10353). In a file of such a writer every v2 page is
/// decompressed with the chunk's codec, as Arrow C++ does; in a file of
/// another writer the flag is read as it says, and the compressed bytes
/// taken as values fail to decode.
#[test]
fn v2_pages_of_old_parquet_cpp_are_compressed_whatever_they_say() {
    use par1_format::page_header::{DataPageV2Header, encode_data_page_v2_header};
    let values: ArrayRef = Arc::new(Int64Array::from_iter_values((0..20_000).map(|i| i % 7)));
    let batch = RecordBatch::try_from_iter([("v", values)]).unwrap();
    let props = plain_props()
        .set_writer_version(WriterVersion::PARQUET_2_0)
        .set_compression(Compression::SNAPPY)
        .set_dictionary_enabled(false)
        .set_encoding(Encoding::PLAIN)
        .set_data_page_row_count_limit(1000)
        .set_write_batch_size(1000)
        .build();
    let file = arrow_rs_file(&batch, props);
    let (start, metadata) = footer(&file);
    let mut data = file[..start].to_vec();
    let chunk = metadata.row_groups()[0].column(0);
    let (mut at, end) = (
        chunk.data_page_offset() as usize,
        (chunk.data_page_offset() + chunk.total_compressed_size()) as usize,
    );
    let mut flipped = 0;
    while at < end {
        let (header, len) = decode_page_header(&data[at..], &PageHeaderOptions::new()).unwrap();
        let body = header.compressed_size;
        let header = match header.kind {
            PageKind::DataPageV2(v2) => {
                assert!(v2.is_compressed && v2.statistics.is_none());
                DataPageV2Header {
                    uncompressed_size: header.uncompressed_size,
                    compressed_size: header.compressed_size,
                    crc: header.crc,
                    num_values: v2.num_values,
                    num_nulls: v2.num_nulls.unwrap_or(0),
                    num_rows: v2.num_rows,
                    encoding: v2.encoding.known().unwrap(),
                    def_levels_byte_len: v2.def_levels_byte_len,
                    rep_levels_byte_len: v2.rep_levels_byte_len,
                    is_compressed: true,
                    statistics: None,
                }
            }
            _ => {
                at += len + body;
                continue;
            }
        };
        let write = |is_compressed: bool| {
            let mut out = Vec::new();
            let h = DataPageV2Header {
                is_compressed,
                ..header
            };
            encode_data_page_v2_header(&mut out, &h).unwrap();
            out
        };
        // The header as written, but for the flag
        assert_eq!(write(true), data[at..at + len]);
        data[at..at + len].copy_from_slice(&write(false));
        flipped += 1;
        at += len + body;
    }
    assert!(flipped >= 20, "{flipped}");
    let flipped = with_footer(&data, &metadata);
    let by = |created_by: &str| {
        edit_footer(&flipped, |m| {
            m.properties_mut()
                .set_created_by(Some(created_by.to_string()));
        })
    };
    let old = by("parquet-cpp version 1.5.1-SNAPSHOT");
    assert_rows(&ours(&old).unwrap(), &batch, "parquet-cpp 1.5.1");
    for modern in [
        "parquet-cpp-arrow version 14.0.2",
        "parquet-cpp version 2.0.0",
        "parquet-rs version 57.0.0",
    ] {
        assert!(ours(&by(modern)).is_err(), "{modern}");
    }
}

/// "readers should ignore both the logical type annotation and column
/// order" of "an unrecognized logical/physical type combination" and read
/// the physical type (parquet-testing's
/// `int32_with_uuid_logical_type.parquet`): a UUID on an INT32 reads as
/// the INT32 values, with an undefined sort order. arrow-rs fails the file.
#[test]
fn logical_types_not_defined_on_the_physical_type_are_ignored() {
    let values: ArrayRef = Arc::new(Int32Array::from_iter_values(0..10));
    let schema = Arc::new(Schema::new(vec![Field::new(
        "uuid_on_int32",
        DataType::Int32,
        false,
    )]));
    let batch = RecordBatch::try_new(schema, vec![values]).unwrap();
    let file = arrow_rs_file(&batch, plain_props().build());

    // The schema element ends with its name (field 4, binary) and a stop:
    // put a LogicalType (field 10) of the UUID member (14) before the stop.
    let name = b"uuid_on_int32";
    let mut pattern = vec![0x18, name.len() as u8];
    pattern.extend_from_slice(name);
    let (start, _) = footer(&file);
    let at = start
        + file[start..]
            .windows(pattern.len())
            .position(|w| w == pattern)
            .unwrap()
        + pattern.len();
    assert_eq!(file[at], 0, "the stop of the schema element");
    let footer_len = file.len() - 8 - start;
    let mut edited = file[..at].to_vec();
    edited.extend_from_slice(&[0x6c, 0xec, 0x00, 0x00]);
    edited.extend_from_slice(&file[at..file.len() - 8]);
    edited.extend_from_slice(&u32::try_from(footer_len + 4).unwrap().to_le_bytes());
    edited.extend_from_slice(b"PAR1");
    let edited = Bytes::from(edited);

    let metadata = ParquetFile::open(&edited, OpenOptions::default()).unwrap();
    let leaf = metadata.parquet_schema().column(0);
    assert_eq!(
        leaf.logical_type(),
        Some(&LogicalType::_Unknown { field_id: 14 })
    );
    assert_eq!(leaf.sort_order(), SortOrder::UNDEFINED);
    assert_eq!(
        metadata.arrow_schema().field(0).data_type(),
        &DataType::Int32
    );
    assert_rows(&ours(&edited).unwrap(), &batch, "UUID on INT32");
    let e = theirs(&edited).unwrap_err();
    assert!(e.to_string().contains("Uuid"), "{e}");

    // The same metadata given to `ParquetFile::from_metadata` maps the same.
    let again = ParquetFile::from_metadata(
        FileMetadata::from(metadata.footer().materialize().unwrap()),
        edited.len() as u64,
        SchemaOptions::default(),
    )
    .unwrap();
    assert_eq!(again.arrow_schema(), metadata.arrow_schema());
}

/// All-null `Encoding::RLE` `BOOLEAN` pages written by `par1-writer` (v1 and
/// v2, flat and nested, uncompressed and ZSTD) carry the mandatory 4-byte
/// little-endian length prefix `[0, 0, 0, 0]` and roundtrip through both
/// `par1` and `arrow-rs`; stripping those 4 bytes from the v2 value section
/// causes both readers to fail.
#[test]
fn rle_boolean_all_null_pages_require_length_prefix() {
    use arrow_array::BooleanArray;
    use arrow_array::builder::{BooleanBuilder, ListBuilder};
    use par1_arrow::writer::{DataPageVersion, ParquetWriter, WriteOptions};
    use par1_format::errors::ParquetErrorKind;
    use par1_format::page_header::{DataPageV2Header, encode_data_page_v2_header};
    use par1_format::types::{Compression as ParCompression, ZstdLevel};

    let flat_schema = Arc::new(Schema::new(vec![Field::new("b", DataType::Boolean, true)]));
    let flat_batch = RecordBatch::try_new(
        Arc::clone(&flat_schema),
        vec![Arc::new(BooleanArray::from(vec![None; 16])) as ArrayRef],
    )
    .unwrap();

    let mut list_builder = ListBuilder::new(BooleanBuilder::new());
    for _ in 0..4 {
        list_builder.values().append_null();
        list_builder.values().append_null();
        list_builder.append(true);
    }
    list_builder.append_null();
    let list_array: ArrayRef = Arc::new(list_builder.finish());
    let list_schema = Arc::new(Schema::new(vec![Field::new(
        "bs",
        list_array.data_type().clone(),
        true,
    )]));
    let list_batch = RecordBatch::try_new(Arc::clone(&list_schema), vec![list_array]).unwrap();

    let mut uncompressed_v2_flat: Option<Bytes> = None;

    for version in [DataPageVersion::V1, DataPageVersion::V2] {
        for codec in [
            ParCompression::UNCOMPRESSED,
            ParCompression::ZSTD(ZstdLevel::default()),
        ] {
            for (label, batch) in [("flat", &flat_batch), ("list", &list_batch)] {
                let opts = WriteOptions::new()
                    .with_data_page_version(version)
                    .with_encoding(ParEncoding::RLE)
                    .with_compression(codec)
                    .with_statistics(par1_arrow::writer::StatisticsLevel::None)
                    .with_offset_index(false);
                let mut out = Vec::new();
                let mut writer =
                    ParquetWriter::try_new_with(&mut out, batch.schema(), opts).unwrap();
                writer.write(batch).unwrap();
                writer.finish().unwrap();
                let file = Bytes::from(out);

                assert_rows(
                    &ours(&file).unwrap(),
                    batch,
                    &format!("par1 {label} {version:?} {codec:?}"),
                );
                assert_rows(
                    &theirs(&file).unwrap(),
                    batch,
                    &format!("arrow-rs {label} {version:?} {codec:?}"),
                );

                if version == DataPageVersion::V2
                    && codec == ParCompression::UNCOMPRESSED
                    && label == "flat"
                {
                    uncompressed_v2_flat = Some(file);
                }
            }
        }
    }

    // Verify the raw uncompressed v2 page body ends with `[0, 0, 0, 0]`, then
    // rewrite the page without that 4-byte length prefix and confirm both
    // readers reject the truncated RLE boolean value section.
    let file = uncompressed_v2_flat.expect("captured uncompressed v2 flat file");
    let (footer_start, metadata) = footer(&file);
    let chunk = metadata.row_groups()[0].column(0);
    let page_offset = chunk.data_page_offset() as usize;
    let (page_hdr, header_len) =
        decode_page_header(&file[page_offset..], &PageHeaderOptions::new()).unwrap();
    let body = &file[page_offset + header_len..page_offset + header_len + page_hdr.compressed_size];
    let PageKind::DataPageV2(v2) = page_hdr.kind else {
        panic!("expected DataPageV2, got {:?}", page_hdr.kind);
    };
    assert_eq!(v2.encoding.known(), Some(ParEncoding::RLE));
    let levels_len = v2.rep_levels_byte_len as usize + v2.def_levels_byte_len as usize;
    assert_eq!(&body[levels_len..], &[0, 0, 0, 0]);

    let levels_only = &body[..levels_len];
    let mut stripped_page = Vec::new();
    encode_data_page_v2_header(
        &mut stripped_page,
        &DataPageV2Header {
            uncompressed_size: levels_only.len(),
            compressed_size: levels_only.len(),
            crc: None,
            num_values: v2.num_values,
            num_nulls: v2.num_nulls.unwrap(),
            num_rows: v2.num_rows,
            encoding: ParEncoding::RLE,
            def_levels_byte_len: v2.def_levels_byte_len,
            rep_levels_byte_len: v2.rep_levels_byte_len,
            is_compressed: false,
            statistics: None,
        },
    )
    .unwrap();
    stripped_page.extend_from_slice(levels_only);

    let mut data = file[..page_offset].to_vec();
    data.extend_from_slice(&stripped_page);
    let mut edited = metadata.clone();
    let mut row_groups = edited.row_groups().to_vec();
    row_groups[0]
        .column_mut(0)
        .set_total_compressed_size(stripped_page.len() as i64);
    row_groups[0]
        .column_mut(0)
        .set_total_uncompressed_size(stripped_page.len() as i64);
    edited.set_row_groups(row_groups.into());
    assert_eq!(page_offset + header_len + body.len(), footer_start);
    let truncated_file = with_footer(&data, &edited);

    let err = ours(&truncated_file).unwrap_err();
    assert!(
        matches!(err.kind(), ParquetErrorKind::EOF(_)),
        "expected EOF from par1 on 0-byte RLE boolean value section, got {err:?}"
    );
    assert!(
        theirs(&truncated_file).is_err(),
        "expected arrow-rs to reject 0-byte RLE boolean value section"
    );
}
