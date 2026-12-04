//! Chunk storage and the public `FileWriter`: buffer reuse, page sizes, and
//! how bytes reach the sink.

use crate::helpers;
use crate::helpers::invariants;

use std::io::Write;
use std::sync::Arc;

use arrow::array::*;
use arrow::datatypes::*;
use bytes::Bytes;
use helpers::*;
use par1_compat::{ArrowWriter, ColumnEncoder, EncodedChunk, FileWriter, LeafColumn};
use parquet::basic::PageType;
use parquet::file::page_index::column_index::ColumnIndexMetaData;
use parquet::file::properties::{EnabledStatistics, ReaderProperties, WriterProperties};
use parquet::file::reader::{FileReader, SerializedFileReader};
use parquet::file::serialized_reader::ReadOptionsBuilder;
use parquet::file::statistics::Statistics;
use rand::RngExt;

/// The framer's `DIRECT_WRITE_MIN`: longer buffers go straight to the sink.
const DIRECT_WRITE_MIN: usize = 32 << 10;

fn mixed_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("i", DataType::Int64, true),
        Field::new("low", DataType::Utf8, true),
        Field::new("uniq", DataType::Utf8, false),
        Field::new("f", DataType::Float32, false),
    ]))
}

fn mixed_batch(schema: &SchemaRef, rows: usize, rng: &mut rand::rngs::StdRng) -> RecordBatch {
    let i: Int64Array = (0..rows)
        .map(|_| rng.random_bool(0.8).then(|| rng.random::<i64>()))
        .collect();

    let low: StringArray = (0..rows)
        .map(|_| {
            rng.random_bool(0.9)
                .then(|| format!("v{}", rng.random_range(0..7)))
        })
        .collect();

    let uniq: StringArray = (0..rows)
        .map(|_| Some(format!("{:064x}", rng.random::<u128>())))
        .collect();

    let f: Float32Array = (0..rows).map(|_| Some(rng.random::<f32>())).collect();

    RecordBatch::try_new(
        Arc::clone(schema),
        vec![Arc::new(i), Arc::new(low), Arc::new(uniq), Arc::new(f)],
    )
    .unwrap()
}

#[test]
fn long_lived_encoders_match_fresh_ones() {
    let schema = mixed_schema();
    let mut rng = rng(30);

    // Chunks of varied sizes, so that recycled segments are both too small
    // and too large for the next chunk.
    let row_groups: Vec<_> = [150_000, 10, 40_000, 1, 220_000, 3_000, 90_000]
        .into_iter()
        .map(|rows| mixed_batch(&schema, rows, &mut rng))
        .collect();

    let small_pages = WriterProperties::builder()
        .set_data_page_row_count_limit(300)
        .build();

    for props in [WriterProperties::default(), small_pages] {
        let recycled = write_row_groups(&schema, &row_groups, &props, Reuse::Recycle);
        let dropped = write_row_groups(&schema, &row_groups, &props, Reuse::Drop);
        assert!(recycled == dropped, "recycled buffers change the file");

        // A reused encoder remembers that the random columns abandoned their
        // dictionaries, so compare the low-cardinality one with fresh encoders.
        let others = Arc::new(Schema::new(vec![schema.field(1).clone()]));
        let others_rgs: Vec<_> = row_groups
            .iter()
            .map(|b| b.project(&[1]).unwrap())
            .collect();

        let reused = write_row_groups(&others, &others_rgs, &props, Reuse::Recycle);
        let fresh = write_row_groups(&others, &others_rgs, &props, Reuse::Fresh);
        assert!(reused == fresh, "a reused encoder differs from fresh ones");

        let (actual, metadata) = read(&recycled);
        assert_eq!(actual, concat(&schema, &row_groups));
        assert_eq!(metadata.num_row_groups(), row_groups.len());
        check_page_index(&metadata);
    }
}

#[test]
fn pages_larger_than_a_segment() {
    // 8 MiB pages; segments grow to 4 MiB.
    let props = WriterProperties::builder()
        .set_dictionary_enabled(false)
        .set_data_page_size_limit(8 << 20)
        .set_data_page_row_count_limit(usize::MAX)
        .build();

    let rows: i64 = 1_100_000;
    let schema = Arc::new(Schema::new(vec![
        Field::new("i", DataType::Int64, false),
        Field::new("s", DataType::Utf8, true),
    ]));

    let i: Int64Array = (0..rows).map(Some).collect();
    let s: StringArray = (0..rows)
        .map(|i| (i % 5 != 0).then(|| format!("{i:08}")))
        .collect();

    let batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(i), Arc::new(s)]).unwrap();
    let file = check_roundtrip(&schema, &[batch], Some(props));
    let (_, metadata) = read(&file);
    let page_index = metadata.page_index_for_row_group(0);

    for column in 0..2 {
        let index = page_index.offset_index(column).unwrap();
        let largest = index
            .page_locations
            .iter()
            .map(|p| p.compressed_page_size)
            .max();

        assert!(largest.unwrap() > 4 << 20, "{largest:?}");
    }
}

#[test]
fn statistics_longer_than_the_header_gap() {
    // Untruncated statistics of long values outgrow the space reserved for
    // the header, for small and large pages.
    let mut rng = rng(31);
    let values: Vec<Option<Vec<u8>>> = (0..30_000usize)
        .map(|i| {
            let len = rng.random_range(100..400usize);
            Some((0..len).map(|j| b'a' + ((i * 7 + j) % 26) as u8).collect())
        })
        .collect();

    let schema = Arc::new(Schema::new(vec![Field::new("b", DataType::Binary, false)]));
    let array = byte_array(&DataType::Binary, &values);
    let batch = RecordBatch::try_new(Arc::clone(&schema), vec![array]).unwrap();

    for (dictionary, page_rows) in [(false, 20_000), (false, 7), (true, 20_000), (true, 7)] {
        let props = WriterProperties::builder()
            .set_dictionary_enabled(dictionary)
            .set_write_page_header_statistics(true)
            .set_statistics_truncate_length(None)
            .set_column_index_truncate_length(None)
            .set_data_page_row_count_limit(page_rows)
            .build();

        let file = check_roundtrip(&schema, std::slice::from_ref(&batch), Some(props));
        let (_, metadata) = read(&file);
        let page_index = metadata.page_index_for_row_group(0);
        let Some(ColumnIndexMetaData::BYTE_ARRAY(column_index)) = page_index.column_index(0) else {
            panic!("no column index");
        };

        let options = ReadOptionsBuilder::new()
            .with_reader_properties(
                ReaderProperties::builder()
                    .set_read_page_statistics(true)
                    .build(),
            )
            .build();

        let reader = SerializedFileReader::new_with_options(file.clone(), options).unwrap();
        let mut page = 0;
        for p in reader
            .get_row_group(0)
            .unwrap()
            .get_column_page_reader(0)
            .unwrap()
        {
            let p = p.unwrap();

            if p.page_type() != PageType::DATA_PAGE {
                continue;
            }

            let Some(Statistics::ByteArray(stats)) = p.statistics() else {
                panic!("page {page} has no statistics");
            };

            assert_eq!(
                Some(stats.min_opt().unwrap().data()),
                column_index.min_value(page),
                "page {page}"
            );
            assert_eq!(
                Some(stats.max_opt().unwrap().data()),
                column_index.max_value(page),
                "page {page}"
            );
            page += 1;
        }

        assert!(page > 1);
    }
}

/// A sink that records the length of every write call.
#[derive(Default)]
struct Recorder {
    data: Vec<u8>,
    writes: Vec<usize>,
}

impl Write for Recorder {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.writes.push(buf.len());
        self.data.extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[test]
fn sink_sees_few_writes_and_every_byte_once() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("tiny_pages", DataType::Utf8, false),
        Field::new("big", DataType::Int64, false),
        Field::new("small_chunk", DataType::Int32, false),
    ]));

    let rows = 1 << 20;
    let tiny: StringArray = (0..rows).map(|i| Some(["a", "b", "c"][i % 3])).collect();
    let big: Int64Array = (0..rows as i64)
        .map(|i| i.wrapping_mul(0x5E37_79B9_7F4A_7C15))
        .collect();

    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(tiny),
            Arc::new(big),
            Arc::new(Int32Array::from(vec![7; rows])),
        ],
    )
    .unwrap();

    // Thousands of dictionary pages of a few dozen bytes, 8 MiB of PLAIN
    // pages, and many row groups of small chunks.
    let props = WriterProperties::builder()
        .set_column_data_page_row_count_limit("tiny_pages".into(), 256)
        .set_max_row_group_row_count(Some(rows / 2))
        .build();

    let mut sink = Recorder::default();
    let mut writer = ArrowWriter::try_new(&mut sink, Arc::clone(&schema), Some(props)).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
    let small_props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(100))
        .build();

    let mut small_sink = Recorder::default();
    let mut writer =
        ArrowWriter::try_new(&mut small_sink, Arc::clone(&schema), Some(small_props)).unwrap();
    writer.write(&batch.slice(0, 10_000)).unwrap();
    writer.close().unwrap();

    for (sink, row_groups) in [(sink, 2), (small_sink, 100)] {
        let file = Bytes::from(sink.data);
        let (actual, metadata) = read(&file);
        assert_eq!(metadata.num_row_groups(), row_groups);
        assert_eq!(
            actual.num_rows(),
            metadata.file_metadata().num_rows() as usize
        );
        assert_eq!(sink.writes.iter().sum::<usize>(), file.len());

        let large = sink
            .writes
            .iter()
            .filter(|&&w| w >= DIRECT_WRITE_MIN)
            .count();

        let small = sink.writes.len() - large;

        // A short write only drains gathered bytes before a long write, or at
        // the end of a row group or of the file.
        assert!(
            small <= large + row_groups + 1,
            "{small} short writes, {large} long ones: {:?}",
            sink.writes
        );

        // Chunks are written from their segments, not assembled first.
        let chunk_max = metadata
            .row_groups()
            .iter()
            .flat_map(|rg| rg.columns())
            .map(|c| c.compressed_size() as usize)
            .max()
            .unwrap();

        if chunk_max > 4 << 20 {
            assert!(sink.writes.iter().all(|&w| w < chunk_max));
        }
    }
}

#[test]
fn parallel_encoders_through_file_writer() {
    let schema = mixed_schema();
    let mut rng = rng(32);
    let row_groups: Vec<_> = (0..6)
        .map(|i| mixed_batch(&schema, 5_000 + 7_919 * i, &mut rng))
        .collect();

    let mut out = Vec::new();
    let mut writer = FileWriter::try_new(&mut out, Arc::clone(&schema), None).unwrap();

    // Two row groups in flight, each with its own encoders, every column
    // on its own thread.
    let mut slots = [
        writer.column_encoders().unwrap(),
        writer.column_encoders().unwrap(),
    ];

    for pair in row_groups.chunks(2) {
        let encoded: Vec<Vec<EncodedChunk>> = std::thread::scope(|s| {
            let handles: Vec<Vec<_>> = slots
                .iter_mut()
                .zip(pair)
                .map(|(encoders, batch)| {
                    encoders
                        .iter_mut()
                        .enumerate()
                        .map(|(i, encoder)| {
                            let field = schema.field(i);
                            let column = batch.column(i);
                            s.spawn(move || {
                                for leaf in LeafColumn::compute(field, column).unwrap() {
                                    encoder.write(&leaf).unwrap();
                                }
                                encoder.finish_chunk().unwrap()
                            })
                        })
                        .collect()
                })
                .collect();

            handles
                .into_iter()
                .map(|h| h.into_iter().map(|h| h.join().unwrap()).collect())
                .collect()
        });

        for (encoders, chunks) in slots.iter_mut().zip(encoded) {
            writer.start_row_group().unwrap();

            for (encoder, mut chunk) in encoders.iter_mut().zip(chunks) {
                writer.append_chunk(&mut chunk).unwrap();
                encoder.recycle(chunk);
            }

            writer.close_row_group().unwrap();
        }
    }

    writer.append_key_value_metadata(parquet::file::metadata::KeyValue::new(
        "k".to_string(),
        "v".to_string(),
    ));
    let metadata = writer.close().unwrap();
    assert_eq!(metadata.num_row_groups(), row_groups.len());

    let file = Bytes::from(out);
    let (actual, read_metadata) = read(&file);
    assert_eq!(actual.schema().fields(), schema.fields());
    assert_eq!(actual.columns(), concat(&schema, &row_groups).columns());
    check_page_index(&read_metadata);
    let kv = read_metadata.file_metadata().key_value_metadata().unwrap();
    assert_eq!(kv.last().unwrap().key, "k");
    assert!(kv.iter().any(|kv| kv.key == "ARROW:schema"));
}

#[test]
fn file_writer_rejects_misuse() {
    let schema = mixed_schema();
    let batch = mixed_batch(&schema, 100, &mut rng(33));
    let mut out = Vec::new();
    let mut writer = FileWriter::try_new(&mut out, Arc::clone(&schema), None).unwrap();
    let mut encoders = writer.column_encoders().unwrap();

    // A leaf of another type, and nulls in a required column, leave the
    // encoders usable
    let strings: ArrayRef = Arc::new(StringArray::from(vec!["x"]));
    let wrong = LeafColumn::compute(schema.field(1), &strings).unwrap();
    assert!(encoders[0].write(&wrong[0]).is_err());
    let nulls: ArrayRef = Arc::new(Float32Array::from(vec![Some(1.0), None]));
    let leaf = LeafColumn::compute(schema.field(3), &nulls).unwrap();
    assert!(encoders[3].write(&leaf[0]).is_err());
    let mut chunks = encode(&mut encoders, &batch);

    assert!(
        writer.append_chunk(&mut chunks[0]).is_err(),
        "no open row group"
    );
    assert!(writer.close_row_group().is_err(), "no open row group");
    writer.start_row_group().unwrap();
    assert!(writer.start_row_group().is_err());
    assert!(writer.append_chunk(&mut chunks[1]).is_err(), "wrong column");
    writer.append_chunk(&mut chunks[0]).unwrap();
    assert!(
        writer.append_chunk(&mut chunks[0]).is_err(),
        "appended twice"
    );
    assert!(writer.close_row_group().is_err(), "missing columns");

    let shorter = mixed_batch(&schema, 99, &mut rng(34));
    let mut other = encode(&mut writer.column_encoders().unwrap(), &shorter);
    assert!(writer.append_chunk(&mut other[1]).is_err(), "row count");

    // Failed appends leave the chunks appendable.
    for chunk in &mut chunks[1..] {
        assert!(chunk.close_result().is_some());
        writer.append_chunk(chunk).unwrap();
    }

    writer.close_row_group().unwrap();
    writer.close().unwrap();
    let file = Bytes::from(out);
    let errs = invariants::failures(&file, None);
    assert!(errs.is_empty(), "{errs:#?}");
    let (actual, _) = read(&file);
    assert_eq!(actual, batch);
}

#[test]
fn interop_path_matches_file_writer() {
    let schema = mixed_schema();
    let mut rng = rng(35);
    let row_groups: Vec<_> = [20_000, 3]
        .map(|n| mixed_batch(&schema, n, &mut rng))
        .to_vec();

    let props = WriterProperties::builder()
        .set_statistics_enabled(EnabledStatistics::Page)
        .build();

    let ours = write_row_groups(&schema, &row_groups, &props, Reuse::Recycle);

    let mut file_props = props.clone();
    parquet::arrow::add_encoded_arrow_schema_to_metadata(&schema, &mut file_props);
    let parquet = parquet::arrow::ArrowSchemaConverter::new()
        .convert(&schema)
        .unwrap();

    let mut encoders = ColumnEncoder::try_new_for_schema(&schema, &parquet, &props).unwrap();
    let mut out = Vec::new();
    let mut writer = parquet::file::writer::SerializedFileWriter::new(
        &mut out,
        parquet.root_schema_ptr(),
        Arc::new(file_props),
    )
    .unwrap();

    for batch in &row_groups {
        let chunks = encode(&mut encoders, batch);
        let mut row_group = writer.next_row_group().unwrap();
        for (encoder, mut chunk) in encoders.iter_mut().zip(chunks) {
            chunk.append_to_row_group(&mut row_group).unwrap();
            encoder.recycle(chunk);
        }

        row_group.close().unwrap();
    }

    writer.close().unwrap();
    assert!(ours == out, "files differ");
}

fn varied_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("a", DataType::Int64, false),
        Field::new("b", DataType::Utf8, true),
        Field::new("c", DataType::Boolean, true),
        Field::new("d", DataType::FixedSizeBinary(3), true),
    ]))
}

/// Rows `start..start + n`: dictionary friendly for some row groups and
/// all distinct for others, so that the dictionary decision changes.
fn varied_columns(start: usize, n: usize, distinct: bool) -> RecordBatch {
    let m = if distinct { usize::MAX } else { 13 };
    let a: Int64Array = (start..start + n)
        .map(|i| ((i % m) as i64) * 1_000_003)
        .collect();

    let b: StringArray = (start..start + n)
        .map(|i| (i % 11 != 0).then(|| format!("{:x}", (i % m).wrapping_mul(2654435761))))
        .collect();

    let c: BooleanArray = (start..start + n)
        .map(|i| (i % 5 != 0).then_some(i % 3 == 0))
        .collect();

    let d = FixedSizeBinaryArray::try_from_sparse_iter_with_size(
        (start..start + n).map(|i| (i % 7 != 0).then(|| [(i % m) as u8, (i >> 8) as u8, 1])),
        3,
    )
    .unwrap();

    batch_of(
        &varied_schema(),
        vec![Arc::new(a), Arc::new(b), Arc::new(c), Arc::new(d)],
    )
}

/// Rows and distinctness of the row groups of [`write_varied`].
const VARIED: &[(usize, bool)] = &[
    (0, false),
    (1, false),
    (70_000, true),
    (3, false),
    (0, true),
    (50_000, false),
    (20_001, true),
    (2, true),
    (40_000, false),
];

fn varied_props() -> WriterProperties {
    WriterProperties::builder()
        .set_dictionary_page_size_limit(64 << 10)
        .set_data_page_row_count_limit(4000)
        .build()
}

/// The row groups of [`VARIED`] through recycled encoders, or fresh ones
/// per row group.
fn write_varied(recycle: bool) -> Bytes {
    let schema = varied_schema();
    let mut out = Vec::new();
    let mut w = FileWriter::try_new(&mut out, Arc::clone(&schema), Some(varied_props())).unwrap();
    let mut encoders = w.column_encoders().unwrap();
    let mut start = 0;
    for &(n, distinct) in VARIED {
        if !recycle {
            encoders = w.column_encoders().unwrap();
        }
        let batch = varied_columns(start, n, distinct);
        start += n;
        let mut chunks = encode(&mut encoders, &batch);
        w.start_row_group().unwrap();
        for c in &mut chunks {
            w.append_chunk(c).unwrap();
        }
        w.close_row_group().unwrap();
        if recycle {
            // Into the encoders of other columns, to mix buffer sizes
            let k = encoders.len();
            for (i, c) in chunks.into_iter().enumerate() {
                encoders[(i + 1) % k].recycle(c);
            }
        }
    }

    w.close().unwrap();
    Bytes::from(out)
}

/// The dictionary decision sticks across row groups ("REPROBE"), so fresh
/// and recycled encoders may differ in encodings; the rows, statistics and
/// invariants must not.
#[test]
fn recycled_encoders_across_very_different_row_groups() {
    let recycled = write_varied(true);
    let errs = invariants::failures(&recycled, None);
    assert!(errs.is_empty(), "{errs:#?}");
    let (data, meta) = helpers::read(&recycled);
    let mut start = 0;
    let mut expected = vec![];
    for &(n, distinct) in VARIED {
        expected.push(varied_columns(start, n, distinct));
        start += n;
    }

    let expected = helpers::concat(&varied_schema(), &expected);
    assert_eq!(data.columns(), expected.columns());
    let fresh = write_varied(false);
    let (fdata, fmeta) = helpers::read(&fresh);
    assert_eq!(fdata.columns(), expected.columns());
    let stats = |m: &parquet::file::metadata::ParquetMetaData| {
        helpers::summarize(m)
            .into_iter()
            .map(|(rows, chunks)| {
                (
                    rows,
                    chunks.into_iter().map(|c| c.statistics).collect::<Vec<_>>(),
                )
            })
            .collect::<Vec<_>>()
    };

    assert_eq!(stats(&meta), stats(&fmeta));
}

/// Many tiny row groups and a wide schema: 120 columns and 100 row groups,
/// or 600 and 429 with [`full`].
#[test]
fn many_row_groups_and_columns() {
    let (columns, n) = if full() { (600, 3000) } else { (120, 700) };
    let fields: Vec<Field> = (0..columns)
        .map(|i| match i % 4 {
            0 => Field::new(format!("i{i}"), DataType::Int32, true),
            1 => Field::new(format!("s{i}"), DataType::Utf8View, true),
            2 => Field::new(format!("b{i}"), DataType::Boolean, false),
            _ => Field::new(format!("f{i}"), DataType::Float16, true),
        })
        .collect();

    let schema = Arc::new(Schema::new(fields));
    let cols: Vec<ArrayRef> = schema
        .fields()
        .iter()
        .enumerate()
        .map(|(c, f)| -> ArrayRef {
            match f.data_type() {
                DataType::Int32 => Arc::new(
                    (0..n)
                        .map(|i| (i % 3 != 0).then_some((i * c) as i32))
                        .collect::<Int32Array>(),
                ),
                DataType::Utf8View => Arc::new(
                    (0..n)
                        .map(|i| (i % 4 != 0).then(|| format!("{}{}", "q".repeat(i % 20), c)))
                        .collect::<StringViewArray>(),
                ),
                DataType::Boolean => Arc::new(
                    (0..n)
                        .map(|i| Some((i + c) % 2 == 0))
                        .collect::<BooleanArray>(),
                ),
                _ => Arc::new(
                    (0..n)
                        .map(|i| (i % 6 != 0).then(|| helpers::flba::F16::from_f32(i as f32 / 4.0)))
                        .collect::<Float16Array>(),
                ),
            }
        })
        .collect();

    let batch = RecordBatch::try_new(Arc::clone(&schema), cols).unwrap();
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(7))
        .build();

    let new = helpers::write_new(&schema, std::slice::from_ref(&batch), Some(props.clone()));
    let errs = invariants::failures(&new, None);
    assert!(errs.is_empty(), "{:#?}", &errs[..errs.len().min(10)]);
    let (data, meta) = helpers::read(&new);
    assert_eq!(meta.num_row_groups(), n.div_ceil(7));
    assert_eq!(data.columns(), batch.columns());
    let old = helpers::write_old(&schema, &[batch], Some(props));
    let (_, ometa) = helpers::read(&old);
    assert_eq!(helpers::summarize(&meta), helpers::summarize(&ometa));
}

/// The native `FileWriter` appends a chunk only where its schema has the
/// chunk's column: not a chunk of the same position of another schema, nor a
/// chunk of another column of its own.
#[test]
fn native_file_writer_rejects_chunks_of_other_columns() {
    use par1_arrow::writer::{ColumnEncoder as Encoder, FileWriter as Writer};

    let mismatch = |r: par1_arrow::writer::Result<()>| match r {
        Err(e) => assert!(e.to_string().contains("column descriptor mismatch"), "{e}"),
        Ok(()) => panic!("appended a chunk of another column"),
    };
    let encode = |encoder: &mut Encoder, field: &Field, array: ArrayRef| {
        for leaf in LeafColumn::compute(field, &array).unwrap() {
            encoder.write(&leaf).unwrap();
        }
        encoder.finish_chunk().unwrap()
    };

    // A chunk of another file's INT64 column into this file's INT32 column.
    let a64 = Arc::new(Schema::new(vec![Field::new("a", DataType::Int64, false)]));
    let a32 = Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, false)]));
    let other = Writer::try_new(Vec::new(), Arc::clone(&a64), None).unwrap();
    let mut encoders = other.column_encoders().unwrap();
    let ints: ArrayRef = Arc::new(Int64Array::from(vec![1, 2, 3]));
    let mut chunk = encode(&mut encoders[0], a64.field(0), ints);
    let mut out = Vec::new();
    let mut writer = Writer::try_new(&mut out, Arc::clone(&a32), None).unwrap();
    writer.start_row_group().unwrap();
    mismatch(writer.append_chunk(&mut chunk));
    assert!(chunk.close_result().is_some());

    // A file of the same schema, made apart, takes it.
    let mut same = Writer::try_new(Vec::new(), Arc::clone(&a64), None).unwrap();
    same.start_row_group().unwrap();
    same.append_chunk(&mut chunk).unwrap();

    // The columns of one file in swapped positions, from encoders made of
    // its descriptors.
    let schema = Arc::new(Schema::new(vec![
        Field::new("x", DataType::Int32, false),
        Field::new("y", DataType::Int64, false),
    ]));
    let mut out = Vec::new();
    let mut writer = Writer::try_new(&mut out, Arc::clone(&schema), None).unwrap();
    let encoders = writer.column_encoders().unwrap();
    let props = par1_arrow::writer::WriterProperties::default();
    let chunk_of = |i: usize| {
        let array: ArrayRef = match i {
            0 => Arc::new(Int32Array::from(vec![1, 2, 3])),
            _ => Arc::new(Int64Array::from(vec![10, 20, 30])),
        };
        let descr = Arc::clone(encoders[i].column_descr());
        let mut encoder = Encoder::try_new(schema.field(i), descr, &props).unwrap();
        encode(&mut encoder, schema.field(i), array)
    };
    writer.start_row_group().unwrap();
    mismatch(writer.append_chunk(&mut chunk_of(1)));
    writer.append_chunk(&mut chunk_of(0)).unwrap();
    mismatch(writer.append_chunk(&mut chunk_of(0)));
    writer.append_chunk(&mut chunk_of(1)).unwrap();
    writer.close_row_group().unwrap();
    writer.close().unwrap();
    let (actual, _) = read(&Bytes::from(out));
    assert_eq!(actual.num_rows(), 3);
}
