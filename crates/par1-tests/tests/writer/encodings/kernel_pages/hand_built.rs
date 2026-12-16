//! Files of hand-built pages, read back by `parquet` and DuckDB.

use std::ops::Range;
use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, BinaryArray, BooleanArray, FixedSizeBinaryArray, Float32Array, Float64Array,
    Int32Array, Int64Array, RecordBatch,
};
use bytes::Bytes;
use par1_compat::{
    encoding_from_parquet, schema_descriptor_from_parquet, write_options_from_parquet,
};
use par1_format::metadata::ColumnChunkMetaData;
use par1_format::page_header::{
    DataPageV1Header, DataPageV2Header, encode_data_page_v1_header, encode_data_page_v2_header,
};
use par1_format::schema::ColumnDescriptor;
use par1_format::types::{self as native, CompressionCodec, EncodingMask};
use par1_kernel::byte_stream_split::ByteStreamSplitEncoder;
use par1_kernel::delta::{
    DeltaBitPackEncoder, DeltaByteArrayEncoder, DeltaInt, DeltaLayout, DeltaLengthEncoder,
};
use par1_writer::file::{ColumnCloseResult, FileFramer, FramerOptions};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::basic::Encoding;
use parquet::file::properties::{WriterProperties, WriterVersion};
use parquet::schema::parser::parse_message_type;
use parquet::schema::types::SchemaDescriptor;

use super::byte_array::{
    binary, byte_datasets, byte_sizes, encode_dba, flba_array, flba_datasets, pairs,
};
use super::delta::{dbp_sizes, encode_dbp};
use super::rle_boolean::{bitmap, bool_datasets, encode_bools};
use super::*;

/// Appends the 1-bit definition levels `valid` as one bit-packed run.
fn levels(valid: &[bool]) -> Vec<u8> {
    let mut out = vec![];
    let mut header = (valid.len().div_ceil(8) << 1) | 1;
    while header >= 0x80 {
        out.push((header as u8) | 0x80);
        header >>= 7;
    }

    out.push(header as u8);
    out.extend(bitmap(valid, 0));
    out
}

/// Encodes the values of the valid rows of a range into a page buffer.
type EncodeRows = Box<dyn Fn(Range<usize>, &mut Vec<u8>)>;

struct HandColumn {
    message: String,
    encoding: Encoding,
    valid: Option<Vec<bool>>,
    encode: EncodeRows,
    expected: ArrayRef,
}

/// Pages: `(rows, Data Page version)`.
fn hand_chunk(
    column: &HandColumn,
    leaf: Arc<ColumnDescriptor>,
    pages: &[(Range<usize>, u8)],
) -> (Vec<u8>, ColumnCloseResult) {
    let encoding = encoding_from_parquet(column.encoding);
    let mut bytes = vec![];
    let mut uncompressed = 0;
    let mut num_values = 0;
    for (rows, version) in pages {
        let level_bytes = column.valid.as_ref().map(|v| levels(&v[rows.clone()]));
        let nulls = column
            .valid
            .as_ref()
            .map_or(0, |v| v[rows.clone()].iter().filter(|b| !**b).count());

        let mut values = vec![];
        (column.encode)(rows.clone(), &mut values);
        let header_start = bytes.len();
        let body = if *version == 1 {
            let mut body = vec![];

            if let Some(l) = &level_bytes {
                body.extend_from_slice(&(l.len() as u32).to_le_bytes());
                body.extend_from_slice(l);
            }

            body.extend_from_slice(&values);
            let header = DataPageV1Header {
                uncompressed_size: body.len(),
                compressed_size: body.len(),
                crc: None,
                num_values: rows.len() as u32,
                encoding,
                def_level_encoding: native::Encoding::RLE,
                rep_level_encoding: native::Encoding::RLE,
                statistics: None,
            };

            encode_data_page_v1_header(&mut bytes, &header).unwrap();
            body
        } else {
            let mut body = level_bytes.clone().unwrap_or_default();
            body.extend_from_slice(&values);
            let header = DataPageV2Header {
                uncompressed_size: body.len(),
                compressed_size: body.len(),
                crc: None,
                num_values: rows.len() as u32,
                num_nulls: nulls as u32,
                num_rows: rows.len() as u32,
                encoding,
                def_levels_byte_len: level_bytes.as_ref().map_or(0, |l| l.len() as u32),
                rep_levels_byte_len: 0,
                is_compressed: false,
                statistics: None,
            };

            encode_data_page_v2_header(&mut bytes, &header).unwrap();
            body
        };

        uncompressed += bytes.len() - header_start + body.len();
        bytes.extend_from_slice(&body);
        num_values += rows.len();
    }

    let mut encodings = vec![encoding];

    if column.valid.is_some() {
        encodings.push(native::Encoding::RLE);
    }

    let metadata = ColumnChunkMetaData::new()
        .with_compression(CompressionCodec::UNCOMPRESSED)
        .with_encodings(EncodingMask::new_from_encodings(encodings.iter()))
        .with_total_compressed_size(bytes.len() as i64)
        .with_total_uncompressed_size(uncompressed as i64)
        .with_num_values(num_values as i64)
        .with_data_page_offset(0);

    let close = ColumnCloseResult::new(leaf, bytes.len() as u64, num_values as u64, metadata);

    (bytes, close)
}

fn hand_file(columns: &[HandColumn], pages: &[(Range<usize>, u8)]) -> Bytes {
    let message = format!(
        "message schema {{ {} }}",
        columns
            .iter()
            .map(|c| c.message.as_str())
            .collect::<Vec<_>>()
            .join(" ")
    );

    let parquet = SchemaDescriptor::new(Arc::new(parse_message_type(&message).unwrap()));
    let descr = Arc::new(schema_descriptor_from_parquet(&parquet).unwrap());
    let props = write_options_from_parquet(&WriterProperties::default(), &parquet).unwrap();
    let kvs = props.key_value_metadata();
    let sorting = props.sorting_columns();
    let options = FramerOptions {
        writer_version: par1_writer::compat::options(par1_arrow::writer::compat::options(&props))
            .file_version,
        created_by: props.created_by().to_string(),
        key_value_metadata: (!kvs.is_empty()).then(|| kvs.to_vec()),
        sorting_columns: (!sorting.is_empty()).then(|| sorting.to_vec()),
        bloom_filter_position: props.bloom_filter_position(),
        offset_index_disabled: !props.offset_index(),
        write_path_in_schema: props.write_path_in_schema(),
    };

    let mut out = vec![];
    let mut writer = FileFramer::try_new(&mut out, Arc::clone(&descr), options).unwrap();

    writer.start_row_group().unwrap();

    for (i, column) in columns.iter().enumerate() {
        let (bytes, close) = hand_chunk(column, Arc::clone(descr.column(i)), pages);
        writer.append_chunk(&[&bytes], close).unwrap();
    }

    writer.close_row_group().unwrap();
    writer.close().unwrap();
    Bytes::from(out)
}

fn read_back(file: Bytes) -> RecordBatch {
    let builder = ParquetRecordBatchReaderBuilder::try_new(file).unwrap();
    let rows = builder.metadata().file_metadata().num_rows() as usize;
    let batches: Vec<RecordBatch> = builder
        .with_batch_size(rows.max(1))
        .build()
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();

    assert_eq!(batches.len(), 1);
    batches.into_iter().next().unwrap()
}

/// The valid rows of `rows`, or all of them.
fn valid_rows(valid: Option<&Vec<bool>>, rows: Range<usize>) -> Vec<usize> {
    rows.filter(|&i| valid.is_none_or(|v| v[i])).collect()
}

/// Columns of every encoding, nullable and required, of `rows` rows.
fn hand_columns(rows: usize, seed: u64) -> Vec<HandColumn> {
    let mut rng = Rng::new(seed);
    let mut columns = vec![];
    for nullable in [true, false] {
        let opt = if nullable { "optional" } else { "required" };
        let validity = |rng: &mut Rng| {
            nullable.then(|| {
                (0..rows)
                    .map(|i| i % 500 > 150 || rng.bool(0.7))
                    .collect::<Vec<bool>>()
            })
        };

        let valid = validity(&mut rng);
        let v32: Vec<i32> = (0..rows)
            .map(|i| (i as i32 * 37) ^ (rng.next() as i32 >> rng.below(32)))
            .collect();

        let expected: ArrayRef = Arc::new(Int32Array::from_iter(
            (0..rows).map(|i| valid.as_ref().is_none_or(|v| v[i]).then_some(v32[i])),
        ));

        let (vals, valid_c) = (v32.clone(), valid.clone());
        columns.push(HandColumn {
            message: format!("{opt} int32 dbp32_{opt};"),
            encoding: Encoding::DELTA_BINARY_PACKED,
            valid,
            expected,
            encode: Box::new(move |r, out| {
                let present: Vec<i32> = valid_rows(valid_c.as_ref(), r)
                    .iter()
                    .map(|&i| vals[i])
                    .collect();
                let mut e = DeltaBitPackEncoder::<i32>::new(DeltaLayout::try_new(256, 2).unwrap());
                e.begin(present.len());
                for c in chunks(present.len(), Chunking::Random(1)) {
                    e.put(out, &present[c]);
                }
                e.finish(out).unwrap();
            }),
        });

        let valid = validity(&mut rng);
        let v64: Vec<i64> = (0..rows)
            .map(|_| rng.next() as i64 >> rng.below(64))
            .collect();

        let expected: ArrayRef = Arc::new(Int64Array::from_iter(
            (0..rows).map(|i| valid.as_ref().is_none_or(|v| v[i]).then_some(v64[i])),
        ));

        let (vals, valid_c) = (v64.clone(), valid.clone());
        columns.push(HandColumn {
            message: format!("{opt} int64 dbp64_{opt};"),
            encoding: Encoding::DELTA_BINARY_PACKED,
            valid,
            expected,
            encode: Box::new(move |r, out| {
                let present: Vec<i64> = valid_rows(valid_c.as_ref(), r)
                    .iter()
                    .map(|&i| vals[i])
                    .collect();
                let mut e = DeltaBitPackEncoder::<i64>::new(DeltaLayout::default_for::<i64>());
                e.begin(present.len());
                e.put(out, &present);
                e.finish(out).unwrap();
            }),
        });

        for encoding in [
            Encoding::DELTA_LENGTH_BYTE_ARRAY,
            Encoding::DELTA_BYTE_ARRAY,
        ] {
            let valid = validity(&mut rng);
            let strings: Vec<Vec<u8>> = byte_datasets(rows, &mut rng).swap_remove(rng.below(8)).1;
            let expected: ArrayRef = Arc::new(BinaryArray::from_iter((0..rows).map(|i| {
                valid
                    .as_ref()
                    .is_none_or(|v| v[i])
                    .then_some(strings[i].as_slice())
            })));

            let (array, valid_c) = (binary(&strings), valid.clone());

            columns.push(HandColumn {
                message: format!("{opt} binary {encoding}_{opt};"),
                encoding,
                valid,
                expected,
                encode: Box::new(move |r, out| {
                    let all = pairs(&array);
                    let present: Vec<[u32; 2]> = valid_rows(valid_c.as_ref(), r)
                        .iter()
                        .map(|&i| all[i])
                        .collect();
                    let data = array.value_data();
                    if encoding == Encoding::DELTA_BYTE_ARRAY {
                        let mut e = DeltaByteArrayEncoder::new(DeltaLayout::default_for::<i32>());
                        e.begin(present.len());
                        for c in chunks(present.len(), Chunking::Random(2)) {
                            e.put_pairs(out, &present[c], data).unwrap();
                        }
                        e.finish(out).unwrap();
                    } else {
                        let mut e = DeltaLengthEncoder::new(DeltaLayout::try_new(128, 1).unwrap());
                        e.begin(present.len());
                        e.put_lengths_pairs(out, &present, data).unwrap();
                        e.put_bytes_pairs(out, &present, data).unwrap();
                        e.finish(out).unwrap();
                    }
                }),
            });
        }

        let valid = validity(&mut rng);
        let flba = rng.bytes(rows * 5);
        let expected: ArrayRef = Arc::new(
            FixedSizeBinaryArray::try_from_sparse_iter_with_size(
                (0..rows).map(|i| {
                    valid
                        .as_ref()
                        .is_none_or(|v| v[i])
                        .then(|| &flba[i * 5..i * 5 + 5])
                }),
                5,
            )
            .unwrap(),
        );

        let (vals, valid_c) = (flba.clone(), valid.clone());
        columns.push(HandColumn {
            message: format!("{opt} fixed_len_byte_array(5) dba_flba_{opt};"),
            encoding: Encoding::DELTA_BYTE_ARRAY,
            valid,
            expected,
            encode: Box::new(move |r, out| {
                let present: Vec<u8> = valid_rows(valid_c.as_ref(), r)
                    .iter()
                    .flat_map(|&i| vals[i * 5..i * 5 + 5].to_vec())
                    .collect();
                let mut e = DeltaByteArrayEncoder::new(DeltaLayout::default_for::<i32>());
                e.begin(present.len() / 5);
                e.put_fixed(out, &present, 5).unwrap();
                e.finish(out).unwrap();
            }),
        });

        let valid = validity(&mut rng);
        let bools: Vec<bool> = bool_datasets(rows, &mut rng).swap_remove(rng.below(13)).1;
        let expected: ArrayRef =
            Arc::new(BooleanArray::from_iter((0..rows).map(|i| {
                valid.as_ref().is_none_or(|v| v[i]).then_some(bools[i])
            })));

        let (vals, valid_c) = (bools.clone(), valid.clone());
        columns.push(HandColumn {
            message: format!("{opt} boolean rle_{opt};"),
            encoding: Encoding::RLE,
            valid,
            expected,
            encode: Box::new(move |r, out| {
                let present: Vec<bool> = valid_rows(valid_c.as_ref(), r)
                    .iter()
                    .map(|&i| vals[i])
                    .collect();
                out.extend(encode_bools(&present, Chunking::Random(3)));
            }),
        });

        for (name, width) in [
            ("float", 4),
            ("double", 8),
            ("int32", 4),
            ("int64", 8),
            ("fixed_len_byte_array(3)", 3),
        ] {
            let valid = validity(&mut rng);
            let bytes = rng.bytes(rows * width);
            let present = |i: usize| valid.as_ref().is_none_or(|v| v[i]);
            let value = |i: usize| &bytes[i * width..(i + 1) * width];
            let expected: ArrayRef = match name {
                "float" => Arc::new(Float32Array::from_iter((0..rows).map(|i| {
                    present(i).then(|| f32::from_le_bytes(value(i).try_into().unwrap()))
                }))),
                "double" => Arc::new(Float64Array::from_iter((0..rows).map(|i| {
                    present(i).then(|| f64::from_le_bytes(value(i).try_into().unwrap()))
                }))),
                "int32" => Arc::new(Int32Array::from_iter((0..rows).map(|i| {
                    present(i).then(|| i32::from_le_bytes(value(i).try_into().unwrap()))
                }))),
                "int64" => Arc::new(Int64Array::from_iter((0..rows).map(|i| {
                    present(i).then(|| i64::from_le_bytes(value(i).try_into().unwrap()))
                }))),
                _ => Arc::new(
                    FixedSizeBinaryArray::try_from_sparse_iter_with_size(
                        (0..rows).map(|i| present(i).then(|| value(i))),
                        3,
                    )
                    .unwrap(),
                ),
            };

            let valid_c = valid.clone();
            let short = name.split('(').next().unwrap();

            columns.push(HandColumn {
                message: format!("{opt} {name} bss_{short}_{opt};"),
                encoding: Encoding::BYTE_STREAM_SPLIT,
                valid,
                expected,
                encode: Box::new(move |r, out| {
                    let rows = valid_rows(valid_c.as_ref(), r);
                    let mut e = ByteStreamSplitEncoder::try_new(width).unwrap();
                    e.begin(out, rows.len());
                    for c in chunks(rows.len(), Chunking::Random(4)) {
                        let run: Vec<u8> = rows[c]
                            .iter()
                            .flat_map(|&i| bytes[i * width..(i + 1) * width].to_vec())
                            .collect();
                        e.put(out, &run).unwrap();
                    }
                    e.finish().unwrap();
                }),
            });
        }
    }

    columns
}

fn hand_pages(rows: usize) -> Vec<(Range<usize>, u8)> {
    let cuts = [0, rows / 3, rows / 3 + 1, rows / 2, rows / 2 + 129, rows];
    cuts.windows(2)
        .enumerate()
        .map(|(i, w)| (w[0]..w[1], if i % 2 == 0 { 1 } else { 2 }))
        .collect()
}

#[test]
fn hand_built_pages_read_back() {
    for (rows, seed) in [(3000, 1), (700, 2)] {
        let columns = hand_columns(rows, seed);
        let batch = read_back(hand_file(&columns, &hand_pages(rows)));

        for (column, read) in columns.iter().zip(batch.columns()) {
            assert_eq!(
                read.as_ref(),
                column.expected.as_ref(),
                "{}",
                column.message
            );
        }
    }
}

/// Pages of only nulls hold empty values of every encoding.
#[test]
fn pages_of_nulls_read_back() {
    let rows = 300;
    let mut columns = hand_columns(rows, 3);
    columns.retain(|c| c.valid.is_some());

    for c in &mut columns {
        c.valid = Some(vec![false; rows]);
        c.expected = arrow::array::new_null_array(c.expected.data_type(), rows);
    }

    let batch = read_back(hand_file(&columns, &hand_pages(rows)));

    for (column, read) in columns.iter().zip(batch.columns()) {
        assert_eq!(
            read.as_ref(),
            column.expected.as_ref(),
            "{}",
            column.message
        );
    }
}

/// The verdict of DuckDB on the rows of the parquet file `file`, whose
/// column is `name`, against those of `plain`, whose column is `v`.
fn duckdb_verdict(
    duckdb: &str,
    file: &std::path::Path,
    name: &str,
    plain: &std::path::Path,
) -> String {
    let sql = format!(
        "SELECT count(*) FROM read_parquet('{file}', file_row_number = true) a \
         FULL JOIN read_parquet('{plain}', file_row_number = true) b USING (file_row_number) \
         WHERE a.\"{name}\" IS DISTINCT FROM b.v OR a.file_row_number IS NULL \
         OR b.file_row_number IS NULL",
        file = file.display(),
        plain = plain.display(),
    );

    let output = std::process::Command::new(duckdb)
        .args(["-csv", "-noheader", "-c", &sql])
        .output()
        .unwrap();

    let stdout = String::from_utf8_lossy(&output.stdout).trim().to_string();
    let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();

    if output.status.success() && stdout == "0" {
        "reads identically".to_string()
    } else {
        format!("fails: {stdout} {stderr}")
    }
}

/// Writes one file per encoding and column kind, the same data PLAIN with
/// `ArrowWriter`, and the same data with `ArrowWriter` forced to the
/// encoding, and checks that DuckDB reads our file as the PLAIN one whenever
/// it can read `ArrowWriter`'s file of the encoding.
///
/// With DuckDB 1.4.1 every file reads identically but those of
/// `BYTE_STREAM_SPLIT` on `INT32`, `INT64` and `FIXED_LEN_BYTE_ARRAY`, which
/// DuckDB rejects ("only supported for FLOAT or DOUBLE data"), ours and
/// `ArrowWriter`'s alike.
#[test]
#[ignore = "needs the DuckDB command line"]
fn cross_read_with_duckdb() {
    let duckdb = std::env::var("DUCKDB").unwrap_or_else(|_| "duckdb".to_string());
    let dir = std::env::var("PAR1_DUCKDB_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| std::env::temp_dir().join("pw-encodings-duckdb"));

    std::fs::create_dir_all(&dir).unwrap();
    let rows = 3000;
    let mut report = vec![];
    let mut failures = vec![];
    let mut columns = hand_columns(rows, 4);
    let mut rng = Rng::new(5);
    for width in [1, 2, 4, 16, 33] {
        for (dataset, values) in flba_datasets(width, rows, &mut rng) {
            let expected = flba_array(&values, width);

            columns.push(HandColumn {
                message: format!(
                    "required fixed_len_byte_array({width}) dba_flba{width}_{dataset};"
                ),
                encoding: Encoding::DELTA_BYTE_ARRAY,
                valid: None,
                expected,
                encode: Box::new(move |r, out| {
                    let mut e = DeltaByteArrayEncoder::new(DeltaLayout::default_for::<i32>());
                    e.begin(r.len());
                    e.put_fixed(out, &values[r.start * width..r.end * width], width)
                        .unwrap();
                    e.finish(out).unwrap();
                }),
            });
        }
    }

    for column in columns {
        let name = column
            .message
            .split_whitespace()
            .last()
            .unwrap()
            .trim_end_matches(';')
            .to_string();

        let nullable = column.valid.is_some();
        let ours = dir.join(format!("{name}.parquet"));
        std::fs::write(
            &ours,
            hand_file(std::slice::from_ref(&column), &hand_pages(rows)),
        )
        .unwrap();
        let plain = dir.join(format!("{name}.plain.parquet"));
        let file = write_reference(
            &column.expected,
            nullable,
            base_props(WriterVersion::PARQUET_1_0).build(),
        );

        std::fs::write(&plain, file).unwrap();
        let forced = dir.join(format!("{name}.reference.parquet"));
        let file = write_reference(
            &column.expected,
            nullable,
            props(column.encoding, WriterVersion::PARQUET_2_0),
        );

        std::fs::write(&forced, file).unwrap();
        let ours_verdict = duckdb_verdict(&duckdb, &ours, &name, &plain);
        let reference_verdict = duckdb_verdict(&duckdb, &forced, "v", &plain);

        if ours_verdict != "reads identically" && reference_verdict == "reads identically" {
            failures.push(name.clone());
        }

        report.push(format!(
            "{name} ({}): ours {ours_verdict}; ArrowWriter's {reference_verdict}",
            column.encoding
        ));
    }

    println!("{}", report.join("\n"));
    assert!(failures.is_empty(), "{report:#?}");
}

/// Pages begun open, whose number of values is known only at the end, are
/// the pages begun with that number, however the values are split.
#[test]
fn open_pages_match_closed_pages() {
    fn check<T: DeltaInt>(values: &[T], layout: DeltaLayout, chunking: Chunking) {
        let closed = encode_dbp(values, layout, Chunking::Whole);
        let mut encoder = DeltaBitPackEncoder::<T>::new(layout);
        let (mut blocks, mut page) = (vec![0xAB], vec![0xCD]);

        for round in 0..2 {
            encoder.begin_open();

            for r in chunks(values.len(), chunking) {
                encoder.put(&mut blocks, &values[r]);
            }

            let estimate = encoder.estimated_len();
            encoder.finish_open(&mut blocks, &mut page);
            assert!(page.len() + blocks.len() - 2 <= estimate, "{round}");
            page.extend_from_slice(&blocks[1..]);
            assert_eq!(
                &page[1..],
                closed.as_slice(),
                "n={} {chunking:?}",
                values.len()
            );
            blocks.truncate(1);
            page.truncate(1);
        }
    }

    let mut rng = Rng::new(17);
    for n in dbp_sizes().into_iter().chain([0]) {
        for (_, values) in int_patterns!(i32, n, &mut rng) {
            for chunking in CHUNKINGS {
                check(&values, DeltaLayout::default_for::<i32>(), chunking);
            }
        }

        for (_, values) in int_patterns!(i64, n, &mut rng) {
            check(
                &values,
                DeltaLayout::try_new(128, 2).unwrap(),
                Chunking::Random(3),
            );
            check(&values, DeltaLayout::default_for::<i64>(), Chunking::Ones);
        }
    }

    let layout = DeltaLayout::default_for::<i32>();

    for n in byte_sizes() {
        for (name, values) in byte_datasets(n, &mut rng) {
            let array = binary(&values);
            let closed = encode_dba(&array, Chunking::Whole, false);
            let (offsets, data) = (array.value_offsets(), array.value_data());
            let mut encoder = DeltaByteArrayEncoder::new(layout);
            for chunking in CHUNKINGS {
                let (mut staged, mut out) = (vec![], vec![0xEF]);
                encoder.begin_open();
                for r in chunks(n, chunking) {
                    encoder
                        .put(&mut staged, &offsets[r.start..=r.end], data)
                        .unwrap();
                }
                let estimate = encoder.estimated_len();
                encoder.finish_open(&mut staged, &mut out);
                assert!(staged.is_empty());
                assert!(out.len() - 1 <= estimate, "{name} n={n}");
                assert_eq!(&out[1..], closed.as_slice(), "{name} n={n} {chunking:?}");
            }
        }
    }
}
