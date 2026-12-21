//! Reading whole files: [`ParquetReader`] and [`ParquetScan`] against the
//! arrow-rs reader, on random flat files of the arrow-rs and par1 writers;
//! the decoder driven by hand; and corrupted files.

use std::fs::File;
use std::io::Write as _;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::sync::Arc;

use arrow_array::types::*;
use arrow_array::*;
use arrow_buffer::{Buffer, IntervalDayTime, NullBuffer, ScalarBuffer, i256};
use arrow_schema::{DataType, Field, IntervalUnit, Schema, SchemaRef, TimeUnit};
use bytes::Bytes;
use par1_arrow::reader::*;
use par1_format::metadata::FileMetadata;
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::basic::{BrotliLevel, Compression, Encoding, GzipLevel, ZstdLevel};
use parquet::file::properties::{WriterProperties, WriterVersion};
use parquet::schema::types::ColumnPath;
use rand::prelude::*;

/// The types read from files of the arrow-rs writer.
fn arrow_rs_types() -> Vec<DataType> {
    use DataType::*;
    let utc = || Some("UTC".into());
    vec![
        Boolean,
        Int8,
        Int16,
        Int32,
        Int64,
        UInt8,
        UInt16,
        UInt32,
        UInt64,
        Float16,
        Float32,
        Float64,
        Date32,
        Date64,
        Time32(TimeUnit::Second),
        Time32(TimeUnit::Millisecond),
        Time64(TimeUnit::Microsecond),
        Time64(TimeUnit::Nanosecond),
        Timestamp(TimeUnit::Second, None),
        Timestamp(TimeUnit::Millisecond, utc()),
        Timestamp(TimeUnit::Microsecond, None),
        Timestamp(TimeUnit::Nanosecond, utc()),
        Duration(TimeUnit::Second),
        Duration(TimeUnit::Millisecond),
        Duration(TimeUnit::Microsecond),
        Duration(TimeUnit::Nanosecond),
        Decimal32(7, 2),
        Decimal64(15, 3),
        Decimal128(5, 1),
        Decimal128(15, 2),
        Decimal128(30, 5),
        Decimal256(40, 4),
        Utf8,
        LargeUtf8,
        Utf8View,
        Binary,
        LargeBinary,
        BinaryView,
        FixedSizeBinary(5),
        FixedSizeBinary(16),
        Interval(IntervalUnit::YearMonth),
        Interval(IntervalUnit::DayTime),
        Null,
    ]
}

/// The types read from files of the par1 writer.
fn par1_types() -> Vec<DataType> {
    use DataType::*;
    vec![
        Boolean,
        Int16,
        Int32,
        Int64,
        UInt32,
        UInt64,
        Float32,
        Float64,
        Date32,
        Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
        Decimal128(9, 2),
        Decimal128(25, 3),
        Utf8,
        LargeUtf8,
        Utf8View,
        Binary,
        BinaryView,
        FixedSizeBinary(3),
    ]
}

/// A random string, mostly ASCII, some of it longer than the 12 bytes a
/// view inlines.
fn string(rng: &mut StdRng) -> String {
    let len = *[0, 1, 3, 11, 12, 13, 30].choose(rng).unwrap();
    (0..len)
        .map(|_| match rng.random_range(0..20) {
            0 => 'é',
            1 => '漢',
            _ => rng.random_range(b'a'..=b'z') as char,
        })
        .collect()
}

fn blob(rng: &mut StdRng, len: usize) -> Vec<u8> {
    (0..len).map(|_| rng.random()).collect()
}

/// A random array of `data_type` and `len` slots, null with probability
/// `null_p`, of values drawn from a pool of `distinct`.
fn array(
    rng: &mut StdRng,
    data_type: &DataType,
    len: usize,
    null_p: f64,
    distinct: usize,
) -> ArrayRef {
    let distinct = distinct.max(1);
    let pool: Vec<u64> = (0..distinct).map(|_| rng.random()).collect();
    let slots: Vec<Option<usize>> = (0..len)
        .map(|_| (!rng.random_bool(null_p)).then(|| rng.random_range(0..distinct)))
        .collect();

    macro_rules! prim {
        ($t:ty, $f:expr) => {{
            let f = $f;
            let a: PrimitiveArray<$t> = slots.iter().map(|s| s.map(|i| f(pool[i]))).collect();
            Arc::new(a.with_data_type(data_type.clone())) as ArrayRef
        }};
    }

    use DataType as D;
    match data_type {
        D::Boolean => {
            let a: BooleanArray = slots.iter().map(|s| s.map(|i| pool[i] & 1 == 1)).collect();
            Arc::new(a)
        }
        D::Int8 => prim!(Int8Type, |v: u64| v as i8),
        D::Int16 => prim!(Int16Type, |v: u64| v as i16),
        D::Int32 => prim!(Int32Type, |v: u64| v as i32),
        D::Int64 => prim!(Int64Type, |v: u64| v as i64),
        D::UInt8 => prim!(UInt8Type, |v: u64| v as u8),
        D::UInt16 => prim!(UInt16Type, |v: u64| v as u16),
        D::UInt32 => prim!(UInt32Type, |v: u64| v as u32),
        D::UInt64 => prim!(UInt64Type, |v: u64| v),
        D::Float16 => {
            // Finite values only: a NaN is not equal to itself.
            let bits: Vec<u16> = slots
                .iter()
                .map(|s| s.map_or(0, |i| pool[i] as u16 & 0x7bff))
                .collect();
            let nulls = NullBuffer::from(slots.iter().map(Option::is_some).collect::<Vec<_>>());
            let values = ScalarBuffer::new(Buffer::from_vec(bits), 0, len);
            Arc::new(Float16Array::new(values, Some(nulls)))
        }
        D::Float32 => prim!(Float32Type, |v: u64| (v % 1_000_000) as f32 / 7.0),
        D::Float64 => prim!(Float64Type, |v: u64| (v % 1_000_000_000) as f64 / 7.0),
        D::Date32 => prim!(Date32Type, |v: u64| (v % 100_000) as i32),
        D::Date64 => prim!(Date64Type, |v: u64| (v % 100_000) as i64 * 86_400_000),
        D::Time32(TimeUnit::Second) => prim!(Time32SecondType, |v: u64| (v % 86_400) as i32),
        D::Time32(_) => prim!(Time32MillisecondType, |v: u64| (v % 86_400_000) as i32),
        D::Time64(TimeUnit::Microsecond) => {
            prim!(Time64MicrosecondType, |v: u64| (v % 86_400_000_000) as i64)
        }
        D::Time64(_) => prim!(Time64NanosecondType, |v: u64| (v % 86_400_000_000_000)
            as i64),
        D::Timestamp(TimeUnit::Second, _) => prim!(TimestampSecondType, |v: u64| v as i64 >> 20),
        D::Timestamp(TimeUnit::Millisecond, _) => {
            prim!(TimestampMillisecondType, |v: u64| v as i64 >> 10)
        }
        D::Timestamp(TimeUnit::Microsecond, _) => {
            prim!(TimestampMicrosecondType, |v: u64| v as i64)
        }
        D::Timestamp(TimeUnit::Nanosecond, _) => prim!(TimestampNanosecondType, |v: u64| v as i64),
        D::Duration(TimeUnit::Second) => prim!(DurationSecondType, |v: u64| v as i64),
        D::Duration(TimeUnit::Millisecond) => prim!(DurationMillisecondType, |v: u64| v as i64),
        D::Duration(TimeUnit::Microsecond) => prim!(DurationMicrosecondType, |v: u64| v as i64),
        D::Duration(TimeUnit::Nanosecond) => prim!(DurationNanosecondType, |v: u64| v as i64),
        D::Decimal32(p, _) => {
            let m = 10i64.pow(u32::from(*p));
            prim!(Decimal32Type, move |v: u64| (v as i64 % m) as i32)
        }
        D::Decimal64(p, _) => {
            let m = 10i64.pow(u32::from(*p));
            prim!(Decimal64Type, move |v: u64| v as i64 % m)
        }
        D::Decimal128(p, _) => {
            let m = 10i128.pow(u32::from(*p).min(36));
            prim!(Decimal128Type, move |v: u64| (i128::from(v as i64)
                * 0x1_0000_0001)
                % m)
        }
        D::Decimal256(_, _) => prim!(Decimal256Type, |v: u64| {
            i256::from_i128(i128::from(v as i64)).wrapping_mul(i256::from_i128(1 << 100))
        }),
        D::Utf8 | D::LargeUtf8 | D::Utf8View => {
            let strings: Vec<String> = (0..distinct).map(|_| string(rng)).collect();
            let values = slots.iter().map(|s| s.map(|i| strings[i].as_str()));
            match data_type {
                D::Utf8 => Arc::new(values.collect::<StringArray>()),
                D::LargeUtf8 => Arc::new(values.collect::<LargeStringArray>()),
                _ => Arc::new(values.collect::<StringViewArray>()),
            }
        }
        D::Binary | D::LargeBinary | D::BinaryView => {
            let blobs: Vec<Vec<u8>> = (0..distinct)
                .map(|_| {
                    let len = rng.random_range(0..40);
                    blob(rng, len)
                })
                .collect();
            let values = slots.iter().map(|s| s.map(|i| blobs[i].as_slice()));
            match data_type {
                D::Binary => Arc::new(values.collect::<BinaryArray>()),
                D::LargeBinary => Arc::new(values.collect::<LargeBinaryArray>()),
                _ => Arc::new(values.collect::<BinaryViewArray>()),
            }
        }
        D::FixedSizeBinary(w) => {
            let blobs: Vec<Vec<u8>> = (0..distinct).map(|_| blob(rng, *w as usize)).collect();
            let values = slots.iter().map(|s| s.map(|i| blobs[i].as_slice()));
            Arc::new(FixedSizeBinaryArray::try_from_sparse_iter_with_size(values, *w).unwrap())
        }
        D::Interval(IntervalUnit::YearMonth) => prim!(IntervalYearMonthType, |v: u64| v as i32),
        D::Interval(_) => prim!(IntervalDayTimeType, |v: u64| IntervalDayTime::new(
            v as i32,
            (v >> 32) as i32
        )),
        D::Null => Arc::new(NullArray::new(len)),
        other => panic!("no generator for {other}"),
    }
}

const CODECS: [&str; 7] = [
    "uncompressed",
    "snappy",
    "gzip",
    "lz4",
    "lz4_raw",
    "zstd",
    "brotli",
];

fn arrow_rs_codec(name: &str) -> Compression {
    match name {
        "uncompressed" => Compression::UNCOMPRESSED,
        "snappy" => Compression::SNAPPY,
        "gzip" => Compression::GZIP(GzipLevel::default()),
        "lz4" => Compression::LZ4,
        "lz4_raw" => Compression::LZ4_RAW,
        "zstd" => Compression::ZSTD(ZstdLevel::default()),
        "brotli" => Compression::BROTLI(BrotliLevel::default()),
        other => panic!("codec {other}"),
    }
}

fn par1_codec(name: &str) -> par1_arrow::writer::Compression {
    use par1_arrow::writer::Compression as C;
    match name {
        "uncompressed" => C::UNCOMPRESSED,
        "snappy" => C::SNAPPY,
        "gzip" => C::GZIP(Default::default()),
        "lz4" => C::LZ4,
        "lz4_raw" => C::LZ4_RAW,
        "zstd" => C::ZSTD(Default::default()),
        "brotli" => C::BROTLI(Default::default()),
        other => panic!("codec {other}"),
    }
}

/// Writer settings, chosen at random.
#[derive(Debug, Clone)]
struct Settings {
    v2: bool,
    dictionary: bool,
    dictionary_page_size: usize,
    data_page_size: usize,
    page_rows: usize,
    codec: &'static str,
    row_group_rows: usize,
    rle_booleans: bool,
    /// Each column in a DELTA encoding or BYTE_STREAM_SPLIT that its
    /// physical type allows, chosen at random, or PLAIN; with a dictionary
    /// (whose fallback it is) if `dictionary`, for some columns.
    other_encodings: bool,
}

impl Settings {
    fn random(rng: &mut StdRng) -> Self {
        Self {
            v2: rng.random_bool(0.5),
            dictionary: rng.random_bool(0.6),
            dictionary_page_size: *[64, 512, 1 << 20].choose(rng).unwrap(),
            data_page_size: *[64, 300, 4096, 1 << 20].choose(rng).unwrap(),
            page_rows: *[7, 50, 1000, 20_000].choose(rng).unwrap(),
            codec: CODECS.choose(rng).unwrap(),
            row_group_rows: *[37, 300, 1000, 1 << 20].choose(rng).unwrap(),
            rle_booleans: rng.random_bool(0.5),
            other_encodings: false,
        }
    }
}

/// The encodings besides PLAIN and the dictionary that the format allows
/// for the values of `physical`.
fn other_encodings(physical: parquet::basic::Type) -> &'static [Encoding] {
    use Encoding as E;
    use parquet::basic::Type as T;
    match physical {
        T::INT32 | T::INT64 => &[E::DELTA_BINARY_PACKED, E::BYTE_STREAM_SPLIT],
        T::FLOAT | T::DOUBLE => &[E::BYTE_STREAM_SPLIT],
        T::BYTE_ARRAY => &[E::DELTA_LENGTH_BYTE_ARRAY, E::DELTA_BYTE_ARRAY],
        T::FIXED_LEN_BYTE_ARRAY => &[E::DELTA_BYTE_ARRAY, E::BYTE_STREAM_SPLIT],
        T::BOOLEAN | T::INT96 => &[],
    }
}

/// For each column of `schema` (flat), an encoding its physical type allows
/// other than PLAIN, if it has one, or PLAIN, and whether it may have a
/// dictionary.
fn column_encodings(schema: &Schema, rng: &mut StdRng) -> Vec<(Encoding, bool)> {
    let descriptor = parquet::arrow::ArrowSchemaConverter::new()
        .convert(schema)
        .unwrap();
    (0..schema.fields().len())
        .map(|i| {
            let others = other_encodings(descriptor.column(i).physical_type());
            let encoding = match rng.random_bool(0.9) {
                true => others.choose(rng).copied().unwrap_or(Encoding::PLAIN),
                false => Encoding::PLAIN,
            };
            (encoding, rng.random_bool(0.3))
        })
        .collect()
}

/// A random batch of 1 to 6 columns of `types`, nullable or not.
fn random_batch(rng: &mut StdRng, types: &[DataType]) -> RecordBatch {
    let rows = *[0, 1, 50, 700, 2500].choose(rng).unwrap();
    let columns = rng.random_range(1..=6);
    let mut fields = Vec::new();
    let mut arrays = Vec::new();
    for c in 0..columns {
        let data_type = types.choose(rng).unwrap();
        let nullable = rng.random_bool(0.6) || data_type == &DataType::Null;
        let null_p = match nullable {
            true => *[0.0, 0.1, 0.5, 1.0].choose(rng).unwrap(),
            false => 0.0,
        };
        let distinct = *[1, 5, 100, rows.max(1)].choose(rng).unwrap();
        arrays.push(array(rng, data_type, rows, null_p, distinct));
        fields.push(Field::new(format!("c{c}"), data_type.clone(), nullable));
    }
    RecordBatch::try_new(Arc::new(Schema::new(fields)), arrays).unwrap()
}

/// `batch` written by the arrow-rs writer with `s`, in slices of random
/// lengths.
fn write_arrow_rs(batch: &RecordBatch, s: &Settings, rng: &mut StdRng) -> Bytes {
    let mut props = WriterProperties::builder()
        .set_writer_version(match s.v2 {
            true => WriterVersion::PARQUET_2_0,
            false => WriterVersion::PARQUET_1_0,
        })
        .set_dictionary_enabled(s.dictionary)
        .set_dictionary_page_size_limit(s.dictionary_page_size)
        .set_data_page_size_limit(s.data_page_size)
        .set_data_page_row_count_limit(s.page_rows)
        .set_write_batch_size(*[3, 64, 1024].choose(rng).unwrap())
        .set_max_row_group_row_count(Some(s.row_group_rows))
        .set_compression(arrow_rs_codec(s.codec))
        // Not the DELTA encodings that v2 falls back to by default.
        .set_encoding(Encoding::PLAIN);
    for field in batch.schema().fields() {
        if field.data_type() == &DataType::Boolean && s.rle_booleans {
            props =
                props.set_column_encoding(ColumnPath::from(field.name().as_str()), Encoding::RLE);
        }
    }
    if s.other_encodings {
        let encodings = column_encodings(&batch.schema(), rng);
        for (field, (encoding, dictionary)) in batch.schema().fields().iter().zip(encodings) {
            let path = || ColumnPath::from(field.name().as_str());
            props = props
                .set_column_encoding(path(), encoding)
                .set_column_dictionary_enabled(path(), s.dictionary && dictionary);
        }
    }
    let mut out = Vec::new();
    let mut writer =
        parquet::arrow::ArrowWriter::try_new(&mut out, batch.schema(), Some(props.build()))
            .unwrap();
    let mut at = 0;
    while at < batch.num_rows() {
        let n = rng.random_range(1..=batch.num_rows() - at);
        writer.write(&batch.slice(at, n)).unwrap();
        at += n;
    }
    writer.close().unwrap();
    Bytes::from(out)
}

/// `batch` written by the par1 writer with `s`, with page checksums.
fn write_par1(batch: &RecordBatch, s: &Settings) -> Bytes {
    write_par1_with(batch, s, &mut StdRng::seed_from_u64(0))
}

/// [`write_par1`], with `rng` for the encodings of the columns.
fn write_par1_with(batch: &RecordBatch, s: &Settings, rng: &mut StdRng) -> Bytes {
    use par1_arrow::writer::{
        ColumnOptions, DataPageVersion as V, Encoding as E, WriteOptions as O,
    };
    let mut options = O::new()
        .with_data_page_version(match s.v2 {
            true => V::V2,
            false => V::V1,
        })
        .with_dictionary(s.dictionary)
        .with_dictionary_page_bytes(s.dictionary_page_size)
        .with_data_page_bytes(s.data_page_size)
        .with_data_page_rows(s.page_rows)
        .with_max_row_group_rows(Some(s.row_group_rows))
        .with_compression(par1_codec(s.codec))
        .with_encoding(E::PLAIN)
        .with_page_checksums(true);
    for field in batch.schema().fields() {
        if field.data_type() == &DataType::Boolean && s.rle_booleans {
            options = options.with_column(
                field.name().as_str(),
                ColumnOptions::new().with_encoding(E::RLE),
            );
        }
    }
    if s.other_encodings {
        let encodings = column_encodings(&batch.schema(), rng);
        for (field, (encoding, dictionary)) in batch.schema().fields().iter().zip(encodings) {
            let encoding: E = format!("{encoding:?}").parse().unwrap();
            let path = par1_arrow::writer::ColumnPath::from(field.name().as_str());
            options = options.with_column(
                path,
                ColumnOptions::new()
                    .with_encoding(encoding)
                    .with_dictionary(s.dictionary && dictionary),
            );
        }
    }
    let mut out = Vec::new();
    let mut writer =
        par1_arrow::writer::ParquetWriter::try_new_with(&mut out, batch.schema(), options).unwrap();
    writer.write(batch).unwrap();
    writer.finish().unwrap();
    Bytes::from(out)
}

/// A random file of either writer, with its writer settings.
fn random_file(rng: &mut StdRng) -> (Bytes, Settings) {
    let s = Settings::random(rng);
    let file = match rng.random_bool(0.5) {
        true => {
            let batch = random_batch(rng, &arrow_rs_types());
            write_arrow_rs(&batch, &s, rng)
        }
        false => {
            let batch = random_batch(rng, &par1_types());
            write_par1(&batch, &s)
        }
    };
    (file, s)
}

/// A random file of either writer whose columns are in the DELTA encodings
/// and BYTE_STREAM_SPLIT (see [`Settings::other_encodings`]).
fn random_file_in_other_encodings(rng: &mut StdRng) -> (Bytes, Settings) {
    let s = Settings {
        other_encodings: true,
        ..Settings::random(rng)
    };
    let file = match rng.random_bool(0.5) {
        true => {
            let batch = random_batch(rng, &arrow_rs_types());
            write_arrow_rs(&batch, &s, rng)
        }
        false => {
            let batch = random_batch(rng, &par1_types());
            write_par1_with(&batch, &s, rng)
        }
    };
    (file, s)
}

/// The settings of one read, given to both readers.
#[derive(Debug, Clone)]
struct Read {
    batch_size: usize,
    /// Top-level fields; `None` for all.
    roots: Option<Vec<usize>>,
    row_groups: Option<Vec<usize>>,
    offset: Option<usize>,
    limit: Option<usize>,
}

impl Read {
    fn all(batch_size: usize) -> Self {
        Self {
            batch_size,
            roots: None,
            row_groups: None,
            offset: None,
            limit: None,
        }
    }

    fn random(rng: &mut StdRng, fields: usize, row_groups: usize, rows: usize) -> Self {
        let roots = rng.random_bool(0.5).then(|| {
            let mut roots: Vec<usize> = (0..fields).filter(|_| rng.random_bool(0.6)).collect();
            roots.shuffle(rng);
            roots
        });
        let row_groups = rng.random_bool(0.5).then(|| {
            let mut groups: Vec<usize> = (0..row_groups).filter(|_| rng.random_bool(0.7)).collect();
            groups.shuffle(rng);
            groups
        });
        let mut pick = |p| rng.random_bool(p).then(|| rng.random_range(0..=rows + 3));
        let (offset, limit) = (pick(0.4), pick(0.4));
        Self {
            batch_size: *[1, 3, 64, 333, 1024, 8192].choose(rng).unwrap(),
            roots,
            row_groups,
            offset,
            limit,
        }
    }

    fn options(&self) -> ScanOptions {
        let mut options = ScanOptions::new().with_batch_size(self.batch_size);
        if let Some(roots) = &self.roots {
            options = options.with_columns(Columns::roots(roots.iter().copied()));
        }
        if let Some(groups) = &self.row_groups {
            options = options.with_rows(Rows::row_groups(groups.iter().copied()));
        }
        if let Some(offset) = self.offset {
            options = options.with_offset(offset);
        }
        if let Some(limit) = self.limit {
            options = options.with_limit(limit);
        }
        options
    }
}

/// The schema and batches of the arrow-rs reader.
fn theirs(file: &Bytes, read: &Read) -> (SchemaRef, Vec<RecordBatch>) {
    let mut builder = ParquetRecordBatchReaderBuilder::try_new(file.clone())
        .unwrap()
        .with_batch_size(read.batch_size);
    if let Some(roots) = &read.roots {
        let mask = ProjectionMask::roots(builder.parquet_schema(), roots.iter().copied());
        builder = builder.with_projection(mask);
    }
    if let Some(groups) = &read.row_groups {
        builder = builder.with_row_groups(groups.clone());
    }
    if let Some(offset) = read.offset {
        builder = builder.with_offset(offset);
    }
    if let Some(limit) = read.limit {
        builder = builder.with_limit(limit);
    }
    let reader = builder.build().unwrap();
    let schema = reader.schema();
    (schema, reader.map(Result::unwrap).collect())
}

/// Asserts that the two sequences of batches hold the same rows, whatever
/// their batch boundaries.
fn assert_same_rows(ours: &[RecordBatch], theirs: &[RecordBatch], context: &dyn std::fmt::Debug) {
    let count = |b: &[RecordBatch]| b.iter().map(RecordBatch::num_rows).sum::<usize>();
    assert_eq!(count(ours), count(theirs), "row counts: {context:?}");
    let (mut i, mut at_i, mut j, mut at_j) = (0, 0, 0, 0);
    while i < ours.len() && j < theirs.len() {
        let (a, b) = (&ours[i], &theirs[j]);
        assert_eq!(a.num_columns(), b.num_columns(), "{context:?}");
        let n = (a.num_rows() - at_i).min(b.num_rows() - at_j);
        for c in 0..a.num_columns() {
            let x = a.column(c).slice(at_i, n);
            let y = b.column(c).slice(at_j, n);
            assert_eq!(x.as_ref(), y.as_ref(), "column {c}: {context:?}");
        }
        at_i += n;
        at_j += n;
        if at_i == a.num_rows() {
            (i, at_i) = (i + 1, 0);
        }
        if at_j == b.num_rows() {
            (j, at_j) = (j + 1, 0);
        }
    }
}

/// Asserts that our batches are non-empty, of at most the batch size (but
/// for a read of no columns, which has one batch per row group), with the
/// reader's schema.
fn assert_batch_shapes(batches: &[RecordBatch], schema: &SchemaRef, read: &Read) {
    let most = match schema.fields().is_empty() {
        true => usize::MAX,
        false => read.batch_size,
    };
    for batch in batches {
        assert!(batch.num_rows() > 0 && batch.num_rows() <= most, "{read:?}");
        assert_eq!(batch.schema_ref(), schema);
    }
}

/// Reads `file` as `read` with the par1 reader from `source`.
fn ours<R: ReadAt>(source: R, read: &Read) -> (SchemaRef, Vec<RecordBatch>) {
    let metadata = ParquetFile::open(&source, OpenOptions::default()).unwrap();
    let reader = metadata.scan(read.options()).unwrap().into_reader(source);
    let schema = Arc::clone(reader.schema());
    let batches = reader.map(Result::unwrap).collect();
    (schema, batches)
}

fn compare(file: &Bytes, read: &Read, context: &dyn std::fmt::Debug) {
    let (their_schema, their_batches) = theirs(file, read);
    let (schema, batches) = ours(file.clone(), read);
    assert_eq!(
        schema.fields(),
        their_schema.fields(),
        "{read:?} {context:?}"
    );
    assert_batch_shapes(&batches, &schema, read);
    assert_same_rows(&batches, &their_batches, &(read, context));
}

fn temp_path(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!("par1-reader-read-{tag}-{}", std::process::id()))
}

#[test]
fn random_files_match_arrow_rs() {
    let mut rng = StdRng::seed_from_u64(0x5eed_0001);
    for case in 0..70 {
        let (file, settings) = random_file(&mut rng);
        let metadata = ParquetFile::open(&file, OpenOptions::default()).unwrap();
        let fields = metadata.arrow_schema().fields().len();
        let row_groups = metadata.num_row_groups();
        let rows = metadata.footer().num_rows() as usize;
        compare(
            &file,
            &Read::all(*[1, 1000, 8192].choose(&mut rng).unwrap()),
            &(case, &settings),
        );
        for _ in 0..4 {
            let read = Read::random(&mut rng, fields, row_groups, rows);
            compare(&file, &read, &(case, &settings));
        }
    }
}

#[test]
fn delta_and_split_files_match_arrow_rs() {
    let mut rng = StdRng::seed_from_u64(0x5eed_0004);
    let mut seen = std::collections::BTreeSet::new();
    for case in 0..50 {
        let (file, s) = random_file_in_other_encodings(&mut rng);
        let metadata = ParquetFile::open(&file, OpenOptions::default()).unwrap();
        let footer = metadata.footer().materialize().unwrap();
        for rg in footer.row_groups() {
            for c in rg.chunks() {
                seen.extend(c.encodings().map(|e| e.to_string()));
            }
        }
        let fields = metadata.arrow_schema().fields().len();
        let row_groups = metadata.num_row_groups();
        let rows = metadata.footer().num_rows() as usize;
        compare(
            &file,
            &Read::all(*[1, 1000, 8192].choose(&mut rng).unwrap()),
            &(case, &s),
        );
        for _ in 0..4 {
            let read = Read::random(&mut rng, fields, row_groups, rows);
            compare(&file, &read, &(case, &s));
        }
    }
    for encoding in [
        "DELTA_BINARY_PACKED",
        "DELTA_LENGTH_BYTE_ARRAY",
        "DELTA_BYTE_ARRAY",
        "BYTE_STREAM_SPLIT",
        "RLE_DICTIONARY",
    ] {
        assert!(seen.contains(encoding), "{encoding} not in {seen:?}");
    }
}

#[test]
fn files_read_from_a_file_match_bytes() {
    let mut rng = StdRng::seed_from_u64(0x5eed_0002);
    let path = temp_path("file");
    for case in 0..8 {
        let (bytes, settings) = random_file(&mut rng);
        File::create(&path).unwrap().write_all(&bytes).unwrap();
        let metadata = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();
        let read = Read::random(
            &mut rng,
            metadata.arrow_schema().fields().len(),
            metadata.num_row_groups(),
            metadata.footer().num_rows() as usize,
        );
        let (their_schema, theirs) = theirs(&bytes, &read);
        let (schema, batches) = ours(File::open(&path).unwrap(), &read);
        assert_eq!(schema.fields(), their_schema.fields());
        assert_same_rows(&batches, &theirs, &(case, &settings, &read));

        // `ParquetReader::open` reads everything.
        let reader = ParquetReader::open(File::open(&path).unwrap()).unwrap();
        assert_eq!(reader.file().file_size(), bytes.len() as u64);
        let all: Vec<RecordBatch> = reader.map(Result::unwrap).collect();
        let (_, expected) = theirs_all(&bytes);
        assert_same_rows(&all, &expected, &(case, &settings));
    }
    std::fs::remove_file(&path).unwrap();
}

/// Every row of `file` by the arrow-rs reader, with our default batch size.
fn theirs_all(file: &Bytes) -> (SchemaRef, Vec<RecordBatch>) {
    theirs(file, &Read::all(8192))
}

/// The par1 reader writes what arrow-rs reads too, verifying checksums.
#[test]
fn checksums_verify_on_good_files() {
    let mut rng = StdRng::seed_from_u64(0x5eed_0003);
    for _ in 0..10 {
        let s = Settings::random(&mut rng);
        let batch = random_batch(&mut rng, &par1_types());
        let file = write_par1(&batch, &s);
        let metadata = ParquetFile::open(&file, OpenOptions::default()).unwrap();
        let batches: Vec<RecordBatch> = metadata
            .scan(ScanOptions::new().with_verify_checksums(true))
            .map(|r| r.into_reader(file.clone()))
            .unwrap()
            .map(Result::unwrap)
            .collect();
        let (_, expected) = theirs_all(&file);
        assert_same_rows(&batches, &expected, &s);
    }
}

fn simple_file(rows: usize, row_group_rows: usize) -> Bytes {
    simple_file_with(rows, row_group_rows, true)
}

fn simple_file_with(rows: usize, row_group_rows: usize, dictionary: bool) -> Bytes {
    let ids: Int64Array = (0..rows as i64).collect();
    let names: StringArray = (0..rows)
        .map(|i| (i % 3 != 0).then(|| format!("name {i}")))
        .collect();
    let batch = RecordBatch::try_from_iter([
        ("id", Arc::new(ids) as ArrayRef),
        ("name", Arc::new(names) as ArrayRef),
    ])
    .unwrap();
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(row_group_rows))
        .set_dictionary_enabled(dictionary)
        .build();
    let mut out = Vec::new();
    let mut writer =
        parquet::arrow::ArrowWriter::try_new(&mut out, batch.schema(), Some(props)).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
    Bytes::from(out)
}

#[test]
fn supported_and_invalid_scan_options() {
    let meta = ParquetFile::open(&simple_file(10, 4), OpenOptions::default()).unwrap();

    // Supported settings, including virtual columns, filters, partial row
    // selections, FilterFirst, and byte budgets, build cleanly.
    let filter = Filter::Pred {
        column: ColumnSelector::Name("id".into()),
        pred: Predicate::IsNotNull,
        null_allowed: false,
    };
    let decoder = meta.scan(
        ScanOptions::new()
            .with_virtual_columns(vec![
                VirtualColumn::row_number("rn"),
                VirtualColumn::row_group_index("rg"),
            ])
            .with_filter(filter.clone())
            .with_filters([filter])
            .with_rows(Rows::builder().row_group(0, [1..2, 3..4]).build())
            .with_fetch_policy(FetchPolicy::FilterFirst)
            .with_filter_order(FilterOrder::Fixed)
            .with_pruning(PruningOptions::DECODE_ONLY)
            .with_batch_bytes(1024)
            .with_window_bytes(1024)
            .with_prefetch_bytes(4096)
            .with_io_hints(IoHints::REMOTE)
            .with_verify_checksums(true),
    );
    assert!(decoder.is_ok(), "{decoder:?}");

    // Wrong settings.
    for options in [
        ScanOptions::new().with_batch_size(0),
        ScanOptions::new().with_batch_bytes(0),
        ScanOptions::new().with_window_bytes(0),
        ScanOptions::new().with_rows(Rows::row_group(3)),
        ScanOptions::new().with_rows(
            Rows::builder()
                .row_group(0, arrow_buffer::BooleanBuffer::new_set(5))
                .build(),
        ),
        ScanOptions::new().with_virtual_columns(vec![VirtualColumn::RowNumber {
            field: Arc::new(Field::new("rn", DataType::Int32, false)),
            offset: 0,
        }]),
    ] {
        let e = meta.scan(options).unwrap_err();
        assert!(
            matches!(
                e.kind(),
                par1_arrow::reader::ParquetErrorKind::InvalidInput(_)
            ),
            "{e}"
        );
    }
}

/// A column of `rows` rows drawn from `values` as a `Dictionary(Int32, _)`,
/// in a file of the arrow-rs writer: the dictionary cases of the reader
/// benchmark.
fn dictionary_file(rows: usize, values: ArrayRef, seed: u64, page_limit: usize) -> Bytes {
    let mut rng = StdRng::seed_from_u64(seed);
    let n = values.len() as i32;
    let keys: Int32Array = (0..rows)
        .map(|_| (!rng.random_bool(0.05)).then(|| rng.random_range(0..n)))
        .collect();
    let array = DictionaryArray::try_new(keys, values).unwrap();
    let batch = RecordBatch::try_from_iter([("d", Arc::new(array) as ArrayRef)]).unwrap();
    let props = WriterProperties::builder()
        .set_dictionary_page_size_limit(page_limit)
        .build();
    let mut out = Vec::new();
    let mut writer =
        parquet::arrow::ArrowWriter::try_new(&mut out, batch.schema(), Some(props)).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
    Bytes::from(out)
}

/// The reader benchmark's dictionary cases, and the same with a dictionary
/// page small enough to fall back to PLAIN part-way.
#[test]
fn dictionary_columns_match_arrow_rs() {
    let mut rng = StdRng::seed_from_u64(0x5eed_0007);
    let strings: StringArray = (0..4096)
        .map(|i| Some(format!("{i:08}{}", "x".repeat(24))))
        .collect();
    let ints: Int64Array = (0..100).map(|_| rng.random::<i64>()).collect();
    let bound = 10i128.pow(38) - 1;
    let decimals: Decimal128Array = (0..100).map(|_| rng.random_range(-bound..=bound)).collect();
    let decimals = decimals.with_precision_and_scale(38, 10).unwrap();
    let cases: [(&str, ArrayRef); 3] = [
        ("dict_str_c4k_l32", Arc::new(strings)),
        ("dict_i64_card100", Arc::new(ints)),
        ("dict_dec128_card100", Arc::new(decimals)),
    ];
    for (name, values) in cases {
        for page_limit in [1 << 20, 2048] {
            let file = dictionary_file(30_000, Arc::clone(&values), 16, page_limit);
            let metadata = ParquetFile::open(&file, OpenOptions::default()).unwrap();
            let field = metadata.arrow_schema().field(0).clone();
            assert!(
                matches!(field.data_type(), DataType::Dictionary(_, _)),
                "{name}: {field}"
            );
            if name != "dict_dec128_card100" {
                // Offsets and limits
                for _ in 0..4 {
                    let mut pick = || rng.random_bool(0.7).then(|| rng.random_range(0..31_000));
                    let read = Read {
                        offset: pick(),
                        limit: pick(),
                        ..Read::all(*[1, 333, 8192].choose(&mut rng).unwrap())
                    };
                    compare(&file, &read, &(name, page_limit));
                }
            }
            for batch_size in [8192, 1000, 7] {
                let read = Read::all(batch_size);
                // arrow-rs does not read a dictionary of FIXED_LEN_BYTE_ARRAY
                // decimals: without the embedded schema, it reads the values
                let theirs = match name {
                    "dict_dec128_card100" => {
                        let options = parquet::arrow::arrow_reader::ArrowReaderOptions::new()
                            .with_skip_arrow_metadata(true);
                        ParquetRecordBatchReaderBuilder::try_new_with_options(file.clone(), options)
                            .unwrap()
                            .with_batch_size(batch_size)
                            .build()
                            .unwrap()
                            .map(Result::unwrap)
                            .collect()
                    }
                    _ => theirs(&file, &read).1,
                };
                let (schema, ours) = ours(file.clone(), &read);
                assert_batch_shapes(&ours, &schema, &read);
                let their_type = theirs[0].schema().field(0).data_type().clone();
                if &their_type == field.data_type() {
                    assert_same_rows(&ours, &theirs, &(name, page_limit, batch_size));
                } else {
                    // The values of each row are the same
                    let unpack = |batches: &[RecordBatch]| -> Vec<ArrayRef> {
                        batches
                            .iter()
                            .map(|b| {
                                let column = b.column(0);
                                let Some(dict) = arrow_array::cast::AsArray::as_any_dictionary_opt(
                                    column.as_ref(),
                                ) else {
                                    return Arc::clone(column);
                                };
                                let values = dict.values().to_data();
                                let mut m = arrow_data::transform::MutableArrayData::new(
                                    vec![&values],
                                    true,
                                    column.len(),
                                );
                                for (i, k) in dict.normalized_keys().into_iter().enumerate() {
                                    match column.is_valid(i) {
                                        true => m.try_extend(0, k, k + 1).unwrap(),
                                        false => m.try_extend_nulls(1).unwrap(),
                                    }
                                }
                                make_array(m.freeze())
                            })
                            .collect()
                    };
                    let (a, b) = (unpack(&ours), unpack(&theirs));
                    let a: Vec<&dyn Array> = a.iter().map(|a| a.as_ref()).collect();
                    let b: Vec<&dyn Array> = b.iter().map(|a| a.as_ref()).collect();
                    let a = arrow_concat(&a);
                    let b = arrow_concat(&b);
                    assert_eq!(a.as_ref(), b.as_ref(), "{name} {page_limit} {batch_size}");
                }
            }
        }
    }
}

/// A required leaf under a nullable struct, read as an Arrow dictionary
/// from pages that are not dictionary-encoded: the slots under null structs
/// take a key of the batch's dictionary without adding a value to it, so
/// that 128 distinct values fit `Int8` keys.
#[test]
fn required_dictionary_leaves_under_null_structs_add_no_value() {
    use arrow_array::cast::AsArray;
    let rows = 400;
    let valid: Vec<bool> = (0..rows).map(|i| i % 3 != 0).collect();
    let mut k = 0;
    let strings: Vec<String> = valid
        .iter()
        .map(|&v| match v {
            true => {
                k += 1;
                format!("value {}", (k - 1) % 128)
            }
            false => "value 0".to_string(),
        })
        .collect();
    let leaf: DictionaryArray<Int8Type> = strings.iter().map(|s| s.as_str()).collect();
    let child = Field::new("a", leaf.data_type().clone(), false);
    let structs = StructArray::new(
        vec![child].into(),
        vec![Arc::new(leaf) as ArrayRef],
        Some(NullBuffer::from(valid.clone())),
    );
    let batch = RecordBatch::try_from_iter([("s", Arc::new(structs) as ArrayRef)]).unwrap();
    let props = WriterProperties::builder()
        .set_dictionary_enabled(false)
        .build();
    let mut out = Vec::new();
    let mut writer =
        parquet::arrow::ArrowWriter::try_new(&mut out, batch.schema(), Some(props)).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
    let file = Bytes::from(out);
    let (_, ours) = ours(file, &Read::all(1000));
    assert_eq!(ours.len(), 1);
    let s = ours[0].column(0).as_struct();
    assert_eq!(s.nulls().map(|n| n.null_count()), Some(rows / 3 + 1));
    let a = s.column(0).as_dictionary::<Int8Type>();
    let values = a.values().as_string::<i32>();
    assert_eq!(values.len(), 128);
    for (i, want) in strings.iter().enumerate().filter(|&(i, _)| valid[i]) {
        let key = a.keys().value(i) as usize;
        assert_eq!(values.value(key), want, "row {i}");
    }
}

/// The arrays one after the other.
fn arrow_concat(arrays: &[&dyn Array]) -> ArrayRef {
    let data: Vec<arrow_data::ArrayData> = arrays.iter().map(|a| a.to_data()).collect();
    let len = arrays.iter().map(|a| a.len()).sum();
    let mut m = arrow_data::transform::MutableArrayData::new(data.iter().collect(), true, len);
    for (i, a) in arrays.iter().enumerate() {
        m.try_extend(i, 0, a.len()).unwrap();
    }
    make_array(m.freeze())
}

/// The values of the flat `BYTE_ARRAY` leaf `column` of `file`, as stored
/// (`None` for a null), read by the arrow-rs column reader.
fn stored_byte_arrays(file: &Bytes, column: usize) -> Vec<Option<Vec<u8>>> {
    use parquet::column::reader::ColumnReader;
    use parquet::file::reader::{FileReader, SerializedFileReader};
    let reader = SerializedFileReader::new(file.clone()).unwrap();
    let max_def = reader
        .metadata()
        .file_metadata()
        .schema_descr()
        .column(column)
        .max_def_level();
    let mut out = Vec::new();
    for rg in 0..reader.num_row_groups() {
        let ColumnReader::ByteArrayColumnReader(mut r) = reader
            .get_row_group(rg)
            .unwrap()
            .get_column_reader(column)
            .unwrap()
        else {
            panic!("column {column} is not a BYTE_ARRAY");
        };
        let (mut def, mut values) = (Vec::new(), Vec::new());
        while r
            .read_records(1 << 20, Some(&mut def), None, &mut values)
            .unwrap()
            .0
            > 0
        {}
        let mut values = values.into_iter();
        for d in def {
            out.push((d == max_def).then(|| values.next().unwrap().data().to_vec()));
        }
    }
    out
}

/// The corpus files with invalid UTF-8 in DELTA pages, under the directory
/// of `PAR1_PARQUET_CORPUS` (DuckDB's `data/parquet-testing`), read with
/// invalid UTF-8 replaced, against `String::from_utf8_lossy` of the values
/// as stored. Without the variable, or the files, the test does nothing.
#[test]
fn corpus_files_with_invalid_utf8_are_replaced() {
    let Some(dir) = std::env::var_os("PAR1_PARQUET_CORPUS") else {
        return;
    };
    for name in ["invalid_utf8_dba.parquet", "invalid_utf8_dlba.parquet"] {
        let Ok(bytes) = std::fs::read(PathBuf::from(&dir).join(name)) else {
            continue;
        };
        let file = Bytes::from(bytes);
        let config =
            OpenOptions::new().with_schema(SchemaOptions::new().with_utf8_mode(Utf8Mode::Replace));
        let metadata = ParquetFile::open(&file, config).unwrap();
        let strict = ParquetFile::open(&file, OpenOptions::default()).unwrap();
        let schema = Arc::clone(metadata.arrow_schema());
        for batch_size in [1, 3, 8192] {
            let batches: Vec<RecordBatch> = metadata
                .scan(ScanOptions::new().with_batch_size(batch_size))
                .map(|r| r.into_reader(file.clone()))
                .unwrap()
                .map(Result::unwrap)
                .collect();
            let mut replaced = 0;
            for (c, field) in schema.fields().iter().enumerate() {
                if !matches!(field.data_type(), DataType::Utf8 | DataType::LargeUtf8) {
                    continue;
                }
                let want: Vec<Option<String>> = stored_byte_arrays(&file, c)
                    .into_iter()
                    .map(|v| v.map(|v| String::from_utf8_lossy(&v).into_owned()))
                    .collect();
                let got: Vec<Option<String>> = batches
                    .iter()
                    .flat_map(|b| {
                        let a = arrow_array::cast::AsArray::as_string::<i32>(b.column(c));
                        a.iter().map(|v| v.map(str::to_string)).collect::<Vec<_>>()
                    })
                    .collect();
                assert_eq!(got, want, "{name} column {c}");
                replaced += want
                    .iter()
                    .flatten()
                    .filter(|v| v.contains('\u{FFFD}'))
                    .count();
            }
            assert!(replaced > 0, "{name}");
            // Strict: the invalid values are an error
            let strict = strict
                .scan(ScanOptions::new().with_batch_size(batch_size))
                .map(|r| r.into_reader(file.clone()))
                .unwrap()
                .collect::<Result<Vec<_>, _>>();
            assert!(strict.is_err(), "{name}");
        }
    }
}

/// Answers every request drained from `decoder` from `file`, in a random
/// order.
fn answer_all(decoder: &mut ParquetScan, file: &Bytes, rng: &mut StdRng) -> Vec<IoRequest> {
    let mut requests = Vec::new();
    decoder.drain_requests(&mut requests);
    let mut shuffled = requests.clone();
    shuffled.shuffle(rng);
    for r in shuffled {
        let data = file.slice(r.range.start as usize..r.range.end as usize);
        decoder.complete(r.id, data).unwrap();
    }
    requests
}

/// Drives `decoder` with `poll_batch`, returning its batches, skips, and
/// distinct row groups fetched in plan order.
fn all_batches(
    decoder: &mut ParquetScan,
    file: &Bytes,
    rng: &mut StdRng,
) -> (Vec<RecordBatch>, Vec<(usize, SkipReason)>, Vec<usize>) {
    let mut batches = Vec::new();
    let mut skips = Vec::new();
    let mut requested_rgs = Vec::new();
    loop {
        match decoder.poll_batch().unwrap() {
            ScanPoll::Ready(batch) => batches.push(batch),
            ScanPoll::RowGroupSkipped { row_group, reason } => skips.push((row_group, reason)),
            ScanPoll::NeedIo => {
                let requests = answer_all(decoder, file, rng);
                assert!(!requests.is_empty());
                for r in &requests {
                    assert_eq!(r.intent, IoIntent::Required);
                    assert_eq!(r.kind, RangeKind::ColumnChunk);
                    let rg = r
                        .row_group
                        .expect("column chunk request must carry row_group");
                    assert!(r.column.is_some());
                    assert!(r.range.end <= file.len() as u64);
                    if requested_rgs.last().copied() != Some(rg as usize) {
                        requested_rgs.push(rg as usize);
                    }
                }
                // Priorities in read order.
                assert!(requests.windows(2).all(|w| w[0].priority < w[1].priority));
            }
            ScanPoll::Finished => return (batches, skips, requested_rgs),
        }
    }
}

#[test]
fn independent_readers_run_in_parallel_give_the_same_rows() {
    let mut rng = StdRng::seed_from_u64(0x5eed_0004);
    for case in 0..25 {
        let (file, settings) = random_file(&mut rng);
        let metadata = ParquetFile::open(&file, OpenOptions::default()).unwrap();
        let read = Read::random(
            &mut rng,
            metadata.arrow_schema().fields().len(),
            metadata.num_row_groups(),
            metadata.footer().num_rows() as usize,
        );
        let plan_rgs: Vec<usize> = read
            .row_groups
            .clone()
            .unwrap_or_else(|| (0..metadata.num_row_groups()).collect());
        let mut rem_off = read.offset.unwrap_or(0);
        let mut rem_lim = read.limit;
        let mut worker_specs = Vec::new();
        for &rg in &plan_rgs {
            let rg_rows = metadata.row_group(rg).unwrap().num_rows() as usize;
            if rem_off >= rg_rows {
                rem_off -= rg_rows;
                continue;
            }
            let avail = rg_rows - rem_off;
            let take = match rem_lim {
                Some(0) => continue,
                Some(l) => avail.min(l),
                None => avail,
            };
            let local_off = rem_off;
            rem_off = 0;
            if let Some(l) = &mut rem_lim {
                *l -= take;
            }
            worker_specs.push((rg, local_off, take));
        }

        let schema = Arc::clone(metadata.scan(read.options()).unwrap().schema());
        let seeds: Vec<u64> = (0..worker_specs.len()).map(|_| rng.random()).collect();

        // Each row-group partition runs an independent ParquetScan on its own
        // thread sharing one ParquetFile, started in reverse order.
        let handles: Vec<_> = worker_specs
            .into_iter()
            .zip(seeds)
            .rev()
            .map(|((rg, local_off, take), seed)| {
                let metadata = metadata.clone();
                let file = file.clone();
                let roots = read.roots.clone();
                let batch_size = read.batch_size;
                std::thread::spawn(move || {
                    let mut opts = ScanOptions::new()
                        .with_batch_size(batch_size)
                        .with_rows(Rows::row_group(rg))
                        .with_offset(local_off)
                        .with_limit(take);
                    if let Some(roots) = roots {
                        opts = opts.with_columns(Columns::roots(roots));
                    }
                    let mut decoder = metadata.scan(opts).unwrap();
                    let mut worker_rng = StdRng::seed_from_u64(seed);
                    let (batches, _, _) = all_batches(&mut decoder, &file, &mut worker_rng);
                    assert!(decoder.is_at_row_group_boundary());
                    assert_eq!(decoder.peek_row_group_index(), None);
                    let emitted: usize = batches.iter().map(RecordBatch::num_rows).sum();
                    assert_eq!(decoder.metrics().rows_emitted, emitted as u64);
                    batches
                })
            })
            .collect();
        let mut results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        results.reverse();
        let batches: Vec<RecordBatch> = results.into_iter().flatten().collect();
        assert_batch_shapes(&batches, &schema, &read);
        let (_, expected) = theirs(&file, &read);
        assert_same_rows(&batches, &expected, &(case, &settings, &read));
    }
}

/// Independent `ParquetScan`s sharing one `ParquetFile` across threads match
/// single-reader results for unordered aggregation, ordered merge of repeated
/// row groups (`[2, 0, 2]`), and filtered `OFFSET`/`LIMIT` merge, while early
/// termination or I/O failure in one reader never affects sibling readers or
/// shared `ParquetFile` metadata.
#[test]
fn multi_reader_parallel_execution_and_fault_isolation() {
    use std::sync::Barrier;

    use par1_arrow::writer::{ParquetWriter, StatisticsLevel, WriteOptions};

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("group", DataType::Int64, false),
        Field::new("payload", DataType::Utf8, false),
    ]));
    let mut out = Vec::new();
    let mut writer = ParquetWriter::try_new_with(
        &mut out,
        Arc::clone(&schema),
        WriteOptions::new()
            .with_dictionary(false)
            .with_max_row_group_rows(Some(50))
            .with_data_page_rows(25)
            .with_statistics(StatisticsLevel::Page),
    )
    .unwrap();
    for rg in 0..4i64 {
        let base = rg * 100;
        let ids: Int64Array = (0..50).map(|i| base + i).collect();
        let groups: Int64Array = (0..50).map(|i| i % 5).collect();
        let payloads: StringArray = (0..50).map(|i| Some(format!("rg{rg}-row{i:02}"))).collect();
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(ids), Arc::new(groups), Arc::new(payloads)],
        )
        .unwrap();
        writer.write(&batch).unwrap();
        writer.flush_row_group().unwrap();
    }
    writer.finish().unwrap();
    let bytes = Bytes::from(out);
    let file = ParquetFile::open(
        &bytes,
        OpenOptions::new().with_page_index(PageIndexPolicy::Optional),
    )
    .unwrap();

    let sum_ids = |batches: &[RecordBatch]| -> (usize, i64) {
        let mut count = 0usize;
        let mut sum = 0i64;
        for b in batches {
            let ids = b.column(0).as_any().downcast_ref::<Int64Array>().unwrap();
            count += ids.len();
            sum += ids.values().iter().copied().sum::<i64>();
        }
        (count, sum)
    };

    // (a)(i) Unordered aggregation across 4 threads sharing one ParquetFile.
    let single_all: Vec<RecordBatch> = file
        .scan(ScanOptions::new().with_batch_size(17))
        .unwrap()
        .into_reader(bytes.clone())
        .map(Result::unwrap)
        .collect();
    let expected_agg = sum_ids(&single_all);
    let agg_handles: Vec<_> = (0..4usize)
        .map(|rg| {
            let file = file.clone();
            let bytes = bytes.clone();
            std::thread::spawn(move || {
                let batches: Vec<RecordBatch> = file
                    .scan(
                        ScanOptions::new()
                            .with_rows(Rows::row_group(rg))
                            .with_batch_size(17),
                    )
                    .unwrap()
                    .into_reader(bytes)
                    .map(Result::unwrap)
                    .collect();
                sum_ids(&batches)
            })
        })
        .collect();
    let (par_count, par_sum) = agg_handles
        .into_iter()
        .map(|h| h.join().unwrap())
        .fold((0usize, 0i64), |(c, s), (dc, ds)| (c + dc, s + ds));
    assert_eq!((par_count, par_sum), expected_agg);

    // (a)(ii) Ordered merge across repeated plan `[2, 0, 2]`.
    let plan = [2usize, 0, 2];
    let single_repeated: Vec<RecordBatch> = file
        .scan(
            ScanOptions::new()
                .with_rows(Rows::row_groups(plan))
                .with_batch_size(13),
        )
        .unwrap()
        .into_reader(bytes.clone())
        .map(Result::unwrap)
        .collect();
    let rep_handles: Vec<_> = plan
        .iter()
        .copied()
        .enumerate()
        .rev()
        .map(|(slot, rg)| {
            let file = file.clone();
            let bytes = bytes.clone();
            std::thread::spawn(move || {
                let batches: Vec<RecordBatch> = file
                    .scan(
                        ScanOptions::new()
                            .with_rows(Rows::row_group(rg))
                            .with_batch_size(13),
                    )
                    .unwrap()
                    .into_reader(bytes)
                    .map(Result::unwrap)
                    .collect();
                (slot, batches)
            })
        })
        .collect();
    let mut rep_parts: Vec<_> = rep_handles.into_iter().map(|h| h.join().unwrap()).collect();
    rep_parts.sort_by_key(|(slot, _)| *slot);
    let parallel_repeated: Vec<RecordBatch> =
        rep_parts.into_iter().flat_map(|(_, bs)| bs).collect();
    assert_same_rows(&parallel_repeated, &single_repeated, &"repeated [2, 0, 2]");

    // (a)(iii) Filtered OFFSET/LIMIT merge at the consumer in plan order.
    let filter = Filter::Pred {
        column: ColumnSelector::Name("group".into()),
        pred: Predicate::In(Arc::from([ScalarValue::Int64(1), ScalarValue::Int64(4)])),
        null_allowed: false,
    };
    let offset = 7usize;
    let limit = 19usize;
    let single_filtered: Vec<RecordBatch> = file
        .scan(
            ScanOptions::new()
                .with_filter(filter.clone())
                .with_offset(offset)
                .with_limit(limit)
                .with_batch_size(11),
        )
        .unwrap()
        .into_reader(bytes.clone())
        .map(Result::unwrap)
        .collect();
    let filt_handles: Vec<_> = (0..4usize)
        .map(|rg| {
            let file = file.clone();
            let bytes = bytes.clone();
            let filter = filter.clone();
            std::thread::spawn(move || {
                let batches: Vec<RecordBatch> = file
                    .scan(
                        ScanOptions::new()
                            .with_rows(Rows::row_group(rg))
                            .with_filter(filter)
                            .with_batch_size(11),
                    )
                    .unwrap()
                    .into_reader(bytes)
                    .map(Result::unwrap)
                    .collect();
                batches
            })
        })
        .collect();
    let mut rem_off = offset;
    let mut rem_lim = limit;
    let mut merged_filtered = Vec::new();
    for handle in filt_handles {
        for batch in handle.join().unwrap() {
            if rem_lim == 0 {
                break;
            }
            let len = batch.num_rows();
            if rem_off >= len {
                rem_off -= len;
                continue;
            }
            let start = rem_off;
            rem_off = 0;
            let take = (len - start).min(rem_lim);
            rem_lim -= take;
            merged_filtered.push(batch.slice(start, take));
        }
    }
    assert_same_rows(
        &merged_filtered,
        &single_filtered,
        &"parallel filtered offset/limit merge",
    );

    // (b) Early termination and I/O failure in sibling readers never affect
    //     other concurrent ParquetScans or shared ParquetFile metadata.
    let barrier = Arc::new(Barrier::new(3));

    let early_drop_thread = {
        let file = file.clone();
        let barrier = Arc::clone(&barrier);
        std::thread::spawn(move || {
            let mut reader = file
                .scan(ScanOptions::new().with_rows(Rows::row_groups([0, 1])))
                .unwrap();
            assert!(matches!(reader.poll_batch().unwrap(), ScanPoll::NeedIo));
            let mut reqs = Vec::new();
            reader.drain_requests(&mut reqs);
            assert!(!reqs.is_empty());
            barrier.wait();
            // Drop mid-read with unanswered requests still in flight.
            drop(reader);
        })
    };

    let failing_thread = {
        let file = file.clone();
        let barrier = Arc::clone(&barrier);
        std::thread::spawn(move || {
            let mut reader = file
                .scan(ScanOptions::new().with_rows(Rows::row_groups([2, 3])))
                .unwrap();
            assert!(matches!(reader.poll_batch().unwrap(), ScanPoll::NeedIo));
            let mut reqs = Vec::new();
            reader.drain_requests(&mut reqs);
            assert!(!reqs.is_empty());
            barrier.wait();
            reader.fail(reqs[0].id, std::io::Error::other("sibling disk error"));
            let err = reader.poll_batch().unwrap_err();
            assert!(matches!(
                err.kind(),
                par1_arrow::reader::ParquetErrorKind::Io(io_err)
                    if io_err.to_string() == "sibling disk error"
            ));
            assert!(reader.poll_batch().is_err());
        })
    };

    let healthy_thread = {
        let file = file.clone();
        let bytes = bytes.clone();
        let barrier = Arc::clone(&barrier);
        std::thread::spawn(move || {
            let mut reader = file.scan(ScanOptions::new().with_batch_size(20)).unwrap();
            let mut rng = StdRng::seed_from_u64(0x7777);
            let mut synced = false;
            let mut batches = Vec::new();
            loop {
                match reader.poll_batch().unwrap() {
                    ScanPoll::Ready(b) => batches.push(b),
                    ScanPoll::RowGroupSkipped { .. } => {}
                    ScanPoll::NeedIo => {
                        if !synced {
                            synced = true;
                            barrier.wait();
                        }
                        answer_all(&mut reader, &bytes, &mut rng);
                    }
                    ScanPoll::Finished => break,
                }
            }
            batches
        })
    };

    early_drop_thread.join().unwrap();
    failing_thread.join().unwrap();
    let healthy_batches = healthy_thread.join().unwrap();
    assert_same_rows(&healthy_batches, &single_all, &"healthy sibling reader");

    // Subsequent reads from the shared ParquetFile stay completely unaffected.
    let after_batches: Vec<RecordBatch> = file
        .scan(ScanOptions::default())
        .unwrap()
        .into_reader(bytes)
        .map(Result::unwrap)
        .collect();
    assert_same_rows(&after_batches, &single_all, &"post-fault ParquetFile read");
}

/// The offset and the limit from the footer alone: row groups outside them
/// are never requested, and reported.
#[test]
fn offset_and_limit_skip_row_groups_without_io() {
    // Row groups of 10 rows: 0..10, 10..20, ..., 40..50.
    let file = simple_file(50, 10);
    let meta = ParquetFile::open(&file, OpenOptions::default()).unwrap();
    let mut rng = StdRng::seed_from_u64(6);
    let mut decoder = meta
        .scan(ScanOptions::new().with_offset(15).with_limit(12))
        .unwrap();
    let (batches, skips, fetched_rgs) = all_batches(&mut decoder, &file, &mut rng);
    assert_eq!(fetched_rgs, [1, 2]);
    let sizes: Vec<usize> = batches.iter().map(RecordBatch::num_rows).collect();
    assert_eq!(sizes, [5, 7]);
    let (_, expected) = theirs(
        &file,
        &Read {
            offset: Some(15),
            limit: Some(12),
            ..Read::all(8192)
        },
    );
    assert_same_rows(&batches, &expected, &"offset 15 limit 12");
    assert_eq!(
        skips,
        [
            (0, SkipReason::OffsetSkipped),
            (3, SkipReason::LimitReached),
            (4, SkipReason::LimitReached)
        ]
    );
    assert_eq!(decoder.metrics().row_groups_pruned, 3);

    // A limit of 0 reads nothing.
    let mut decoder = meta.scan(ScanOptions::new().with_limit(0)).unwrap();
    let (batches, skips, fetched_rgs) = all_batches(&mut decoder, &file, &mut rng);
    assert!(batches.is_empty() && fetched_rgs.is_empty() && skips.len() == 5);

    // An offset past the end.
    let mut decoder = meta.scan(ScanOptions::new().with_offset(500)).unwrap();
    let (batches, skips, fetched_rgs) = all_batches(&mut decoder, &file, &mut rng);
    assert!(batches.is_empty() && fetched_rgs.is_empty());
    assert!(skips.iter().all(|s| s.1 == SkipReason::OffsetSkipped));
}

#[test]
fn skip_row_group_and_tighten_limit() {
    let file = simple_file(50, 10);
    let meta = ParquetFile::open(&file, OpenOptions::default()).unwrap();
    let mut rng = StdRng::seed_from_u64(7);

    // Skipping the row group being fetched drops its requests; the limit
    // goes on to the next row groups.
    let mut decoder = meta
        .scan(
            ScanOptions::new()
                .with_rows(Rows::row_groups([3, 1, 4, 0]))
                .with_limit(15),
        )
        .unwrap();
    assert_eq!(decoder.peek_row_group_index(), Some(3));
    assert!(matches!(decoder.poll_batch().unwrap(), ScanPoll::NeedIo));
    let mut requests = Vec::new();
    decoder.drain_requests(&mut requests);
    assert_eq!(requests.len(), 2);
    assert!(decoder.memory_usage().in_flight_request_bytes > 0);
    assert!(decoder.skip_row_group(3));
    assert!(!decoder.skip_row_group(3));
    assert!(decoder.skip_row_group(0));
    assert!(!decoder.skip_row_group(7));
    // The answers are dropped.
    for r in &requests {
        let data = file.slice(r.range.start as usize..r.range.end as usize);
        decoder.complete(r.id, data).unwrap();
    }
    assert_eq!(decoder.memory_usage(), MemoryUsage::default());
    assert!(matches!(
        decoder.poll_batch().unwrap(),
        ScanPoll::RowGroupSkipped {
            row_group: 3,
            reason: SkipReason::CallerSkipped
        }
    ));
    let (batches, skips, fetched_rgs) = all_batches(&mut decoder, &file, &mut rng);
    assert_eq!(fetched_rgs, [1, 4]);
    let sizes: Vec<usize> = batches.iter().map(RecordBatch::num_rows).collect();
    assert_eq!(sizes, [10, 5]);
    let (_, expected) = theirs(
        &file,
        &Read {
            row_groups: Some(vec![1, 4]),
            limit: Some(15),
            ..Read::all(8192)
        },
    );
    assert_same_rows(&batches, &expected, &"skip rg 3 and 0");
    assert_eq!(skips, [(0, SkipReason::CallerSkipped)]);

    // Tightening the limit mid row group, in place.
    let mut decoder = meta.scan(ScanOptions::new().with_batch_size(4)).unwrap();
    let mut rows = 0;
    let mut skips = Vec::new();
    loop {
        match decoder.poll_batch().unwrap() {
            ScanPoll::Ready(batch) => {
                rows += batch.num_rows();
                if rows == 4 {
                    decoder.tighten_limit(13);
                    // A limit never grows.
                    decoder.tighten_limit(100);
                }
            }
            ScanPoll::NeedIo => {
                answer_all(&mut decoder, &file, &mut rng);
            }
            ScanPoll::RowGroupSkipped { row_group, reason } => skips.push((row_group, reason)),
            ScanPoll::Finished => break,
        }
    }
    assert_eq!(rows, 17);
    assert_eq!(
        skips,
        [
            (2, SkipReason::LimitReached),
            (3, SkipReason::LimitReached),
            (4, SkipReason::LimitReached)
        ]
    );
    let metrics = decoder.metrics();
    assert_eq!((metrics.rows_emitted, metrics.row_groups_read), (17, 2));
    assert!(metrics.compressed_bytes_consumed > 0);

    // Tightening to 0 while a row group is fetched forgets its unanswered
    // requests once the read finishes, so late answers fail as unknown ids.
    let mut decoder = meta.scan(ScanOptions::default()).unwrap();
    assert!(matches!(decoder.poll_batch().unwrap(), ScanPoll::NeedIo));
    let mut unanswered = Vec::new();
    decoder.drain_requests(&mut unanswered);
    assert!(!unanswered.is_empty());
    decoder.tighten_limit(0);
    let (batches, skips, fetched_rgs) = all_batches(&mut decoder, &file, &mut rng);
    assert!(batches.is_empty() && fetched_rgs.is_empty());
    assert_eq!(skips.len(), 5);
    assert!(!decoder.set_row_group_filter_enabled(1, false));
    assert_eq!(decoder.memory_usage(), MemoryUsage::default());
    let r = &unanswered[0];
    let data = file.slice(r.range.start as usize..r.range.end as usize);
    assert!(decoder.complete(r.id, data).is_err());
    decoder.fail(r.id, std::io::Error::other("late"));
}

/// A plan that names a row group several times reads it each time, and a
/// skip applies to every occurrence still to come.
#[test]
fn duplicate_row_groups_in_a_plan() {
    let file = simple_file(30, 10);
    let meta = ParquetFile::open(&file, OpenOptions::default()).unwrap();
    let mut rng = StdRng::seed_from_u64(9);
    let plan = [1, 1, 2, 1, 0];
    let mut decoder = meta
        .scan(ScanOptions::new().with_rows(Rows::row_groups(plan)))
        .unwrap();
    let (batches, skips, fetched_rgs) = all_batches(&mut decoder, &file, &mut rng);
    assert!(skips.is_empty());
    assert_eq!(fetched_rgs, [1, 2, 1, 0]);
    let (_, expected) = theirs(&file, &Read::all(8192));
    let expected: Vec<RecordBatch> = plan
        .iter()
        .map(|&rg| expected[0].slice(rg * 10, 10))
        .collect();
    assert_same_rows(&batches, &expected, &"duplicates");

    // The first occurrence is fetched; skipping the row group skips it and
    // the later ones, once; the limit goes on to the others.
    let mut decoder = meta
        .scan(
            ScanOptions::new()
                .with_rows(Rows::row_groups(plan))
                .with_limit(15),
        )
        .unwrap();
    assert!(matches!(decoder.poll_batch().unwrap(), ScanPoll::NeedIo));
    assert!(decoder.skip_row_group(1));
    assert!(!decoder.skip_row_group(1));
    let (batches, skips, fetched_rgs) = all_batches(&mut decoder, &file, &mut rng);
    assert_eq!(fetched_rgs, [2, 0]);
    let sizes: Vec<usize> = batches.iter().map(RecordBatch::num_rows).collect();
    assert_eq!(sizes, [10, 5]);
    assert_eq!(
        skips,
        [
            (1, SkipReason::CallerSkipped),
            (1, SkipReason::CallerSkipped),
            (1, SkipReason::CallerSkipped)
        ]
    );
    assert!(!decoder.skip_row_group(2), "the read is over");
}

/// Skipping row groups one by one costs the same per call however long the
/// plan: a plan of many row groups (copies of one in the footer) is skipped
/// whole at once.
#[test]
fn skipping_every_row_group_of_a_long_plan() {
    let file = simple_file(10, 10);
    let meta = ParquetFile::open(&file, OpenOptions::default()).unwrap();
    let mut parquet = meta.footer().materialize().unwrap().as_ref().clone();
    let count = 50_000;
    let first = parquet.row_groups()[0].clone();
    parquet.set_row_groups(vec![first; count].into());
    let meta = ParquetFile::from_metadata(
        FileMetadata::from(Arc::new(parquet)),
        file.len() as u64,
        SchemaOptions::default(),
    )
    .unwrap();
    let mut decoder = meta.scan(ScanOptions::default()).unwrap();
    for rg in 0..count {
        assert!(decoder.skip_row_group(rg));
    }
    let mut skipped = 0;
    loop {
        match decoder.poll_batch().unwrap() {
            ScanPoll::RowGroupSkipped {
                reason: SkipReason::CallerSkipped,
                ..
            } => skipped += 1,
            ScanPoll::Finished => break,
            other => panic!("{other:?}"),
        }
    }
    assert_eq!(skipped, count);
}

#[test]
fn failed_and_declined_requests_end_the_read() {
    let file = simple_file(50, 10);
    let meta = ParquetFile::open(&file, OpenOptions::default()).unwrap();
    for decline in [false, true] {
        let mut decoder = meta.scan(ScanOptions::default()).unwrap();
        assert!(matches!(decoder.poll_batch().unwrap(), ScanPoll::NeedIo));
        let mut requests = Vec::new();
        decoder.drain_requests(&mut requests);
        let (first, second) = (&requests[0], &requests[1]);
        if decline {
            let e = decoder.decline(first.id).unwrap_err();
            assert!(e.to_string().contains("required"), "{e}");
        } else {
            decoder.fail(first.id, std::io::Error::other("disk on fire"));
        }
        // The other answer is dropped.
        let data = file.slice(second.range.start as usize..second.range.end as usize);
        decoder.complete(second.id, data).unwrap();
        let e = decoder.poll_batch().unwrap_err();
        match decline {
            true => assert!(e.to_string().contains("declined"), "{e}"),
            false => assert!(
                matches!(e.kind(), par1_arrow::reader::ParquetErrorKind::Io(e) if e.to_string() == "disk on fire")
            ),
        }
        assert!(decoder.poll_batch().is_err());
    }

    // Answers that do not fit.
    let mut decoder = meta.scan(ScanOptions::default()).unwrap();
    assert!(matches!(decoder.poll_batch().unwrap(), ScanPoll::NeedIo));
    let mut requests = Vec::new();
    decoder.drain_requests(&mut requests);
    let r = &requests[0];
    assert!(
        decoder
            .complete(r.id, Bytes::from_static(b"short"))
            .is_err()
    );
    assert!(decoder.complete(RequestId::fresh(), Bytes::new()).is_err());
    assert!(decoder.decline(RequestId::fresh()).is_err());
    decoder.fail(RequestId::fresh(), std::io::Error::other("ignored"));
    let data = file.slice(r.range.start as usize..r.range.end as usize);
    decoder.complete(r.id, data).unwrap();
    assert!(decoder.memory_usage().buffered_compressed_bytes > 0);
}

/// Polls `decoder` to the end with `poll_batch`, without I/O: the row
/// counts of its batches.
fn batch_rows_without_io(decoder: &mut ParquetScan) -> Vec<usize> {
    let mut rows = Vec::new();
    loop {
        match decoder.poll_batch().unwrap() {
            ScanPoll::Ready(batch) => {
                assert_eq!(batch.num_columns(), 0);
                rows.push(batch.num_rows());
            }
            ScanPoll::NeedIo => panic!("no I/O for no columns"),
            ScanPoll::RowGroupSkipped { .. } => {}
            ScanPoll::Finished => return rows,
        }
    }
}

/// A projection of no columns gives one batch of the row count per row
/// group, whatever the batch size, and reads nothing.
#[test]
fn no_columns_count_rows() {
    let file = simple_file(50, 10);
    let meta = ParquetFile::open(&file, OpenOptions::default()).unwrap();
    let mut decoder = meta
        .scan(
            ScanOptions::new()
                .with_columns(Columns::none())
                .with_batch_size(7)
                .with_offset(3)
                .with_limit(45),
        )
        .unwrap();
    assert_eq!(batch_rows_without_io(&mut decoder), [7, 10, 10, 10, 8]);
    assert_eq!(decoder.metrics().rows_emitted, 45);

    // A footer that claims `i64::MAX` rows in each row group: one batch
    // each, at once.
    let mut parquet = meta.footer().materialize().unwrap().as_ref().clone();
    let mut groups = parquet.row_groups().to_vec();
    for rg in &mut groups {
        rg.set_num_rows(i64::MAX);
    }
    parquet.set_row_groups(groups.into());
    let huge = ParquetFile::from_metadata(
        FileMetadata::from(Arc::new(parquet)),
        file.len() as u64,
        SchemaOptions::default(),
    )
    .unwrap();
    let mut decoder = huge
        .scan(
            ScanOptions::new()
                .with_columns(Columns::none())
                .with_batch_size(1),
        )
        .unwrap();
    let max = i64::MAX as usize;
    assert_eq!(batch_rows_without_io(&mut decoder), [max; 5]);
    // The counters saturate.
    assert_eq!(decoder.metrics().rows_emitted, u64::MAX);
    let mut decoder = huge
        .scan(
            ScanOptions::new()
                .with_columns(Columns::none())
                .with_offset(max - 5)
                .with_limit(max),
        )
        .unwrap();
    assert_eq!(batch_rows_without_io(&mut decoder), [5, max - 5]);
}

/// A reader over a source whose reads fail ends with the error, once.
#[test]
fn the_reader_yields_an_error_once() {
    struct Failing(Bytes);
    impl ReadAt for Failing {
        fn size(&self) -> std::io::Result<u64> {
            self.0.size()
        }

        fn read_at(&self, range: std::ops::Range<u64>) -> std::io::Result<Bytes> {
            // The footer reads work, the column chunks fail.
            if range.end + 1000 < self.0.len() as u64 {
                return Err(std::io::Error::other("unreadable"));
            }
            self.0.read_at(range)
        }
    }
    let file = simple_file(5000, 1000);
    let mut reader = ParquetReader::open(Failing(file)).unwrap();
    let first = reader.next().unwrap();
    assert!(
        matches!(
            (first).as_ref().map_err(|e| e.kind()),
            Err(par1_arrow::reader::ParquetErrorKind::Io(_))
        ),
        "{first:?}"
    );
    assert!(reader.next().is_none());
    let _: Failing = reader.into_inner();
}

/// Reads all of `file` with the par1 reader; whether it was read without an
/// error. A panic fails the test, naming `context`.
fn read_corrupt(file: Bytes, verify: bool, context: &dyn std::fmt::Debug) -> bool {
    let result = catch_unwind(AssertUnwindSafe(|| -> Result<()> {
        let metadata = ParquetFile::open(&file, OpenOptions::default())?;
        let reader = metadata
            .scan(
                ScanOptions::new()
                    .with_batch_size(100)
                    .with_verify_checksums(verify),
            )?
            .into_reader(file.clone());
        for batch in reader {
            batch?;
        }
        Ok(())
    }));
    match result {
        Ok(result) => result.is_ok(),
        Err(panic) => std::panic::resume_unwind(Box::new(format!(
            "a panic reading a corrupted file: {context:?}: {:?}",
            panic.downcast_ref::<String>()
        ))),
    }
}

#[test]
fn corrupted_files_fail_without_panics() {
    let mut rng = StdRng::seed_from_u64(0x5eed_0005);
    for case in 0..20 {
        let (file, settings) = match case < 12 {
            true => random_file(&mut rng),
            false => random_file_in_other_encodings(&mut rng),
        };
        if file.len() > 100_000 {
            continue;
        }
        let verify = rng.random_bool(0.5);
        // Bit flips anywhere, and in the footer (the last bytes).
        for flip in 0..300 {
            let mut bytes = file.to_vec();
            let at = match flip % 3 {
                0 => rng.random_range(bytes.len().saturating_sub(300)..bytes.len()),
                _ => rng.random_range(0..bytes.len()),
            };
            bytes[at] ^= 1 << rng.random_range(0..8);
            if rng.random_bool(0.3) {
                let at = rng.random_range(0..bytes.len());
                bytes[at] = rng.random();
            }
            read_corrupt(Bytes::from(bytes), verify, &(case, &settings, at));
        }
        // Truncated anywhere, and cut out of the middle.
        for _ in 0..100 {
            let len = rng.random_range(0..file.len());
            read_corrupt(file.slice(..len), verify, &(case, &settings, len));
            let mut cut = file.to_vec();
            let from = rng.random_range(0..cut.len());
            let to = rng.random_range(from..cut.len());
            cut.drain(from..to);
            read_corrupt(Bytes::from(cut), verify, &(case, &settings, from, to));
        }
    }
}

/// Footer claims that point the chunks out of the file, or give them the
/// wrong number of values, are errors before any I/O.
#[test]
fn chunk_claims_are_checked() {
    use par1_format::metadata::{DecodedFooter, RowGroupMetadata};

    let file = simple_file(30, 10);
    let meta = ParquetFile::open(&file, OpenOptions::default()).unwrap();
    let patched = |patch: &dyn Fn(&mut DecodedFooter)| {
        let mut parquet = meta.footer().materialize().unwrap().as_ref().clone();
        patch(&mut parquet);
        ParquetFile::from_metadata(
            FileMetadata::from(Arc::new(parquet)),
            file.len() as u64,
            SchemaOptions::default(),
        )
        .unwrap()
    };
    let groups = meta.footer().materialize().unwrap().row_groups().to_vec();
    type Edit = fn(&mut RowGroupMetadata);
    let cases: [(&str, Edit); 6] = [
        ("past the end", |rg| {
            rg.column_mut(0).set_total_compressed_size(1 << 40);
        }),
        ("negative", |rg| rg.column_mut(0).set_data_page_offset(-3)),
        ("values", |rg| {
            let n = rg.column(1).num_values() + 1;
            rg.column_mut(1).set_num_values(n);
        }),
        ("rows", |rg| rg.set_num_rows(-1)),
        ("no bytes", |rg| {
            rg.column_mut(0).set_total_compressed_size(0);
        }),
        ("column chunks", |rg| {
            let first = rg.column(0).to_owned();
            rg.set_columns([first]);
        }),
    ];
    for (name, edit) in cases {
        let mut edited = groups.clone();
        edit(&mut edited[1]);
        let metadata = patched(&|p| p.set_row_groups(edited.clone().into()));
        let mut decoder = metadata.scan(ScanOptions::default()).unwrap();
        let mut rng = StdRng::seed_from_u64(8);
        let mut error = None;
        for _ in 0..20 {
            match decoder.poll_batch() {
                Ok(ScanPoll::NeedIo) => {
                    let requests = answer_all(&mut decoder, &file, &mut rng);
                    assert!(requests.iter().all(|r| r.row_group == Some(0)), "{name}");
                }
                Ok(ScanPoll::Finished) => break,
                Ok(_) => {}
                Err(e) => {
                    error = Some(e);
                    break;
                }
            }
        }
        assert!(error.is_some(), "{name}");
    }

    // A dictionary page offset of 0, or after the data, is not used.
    let file = simple_file_with(30, 10, false);
    let meta = ParquetFile::open(&file, OpenOptions::default()).unwrap();
    let mut groups = meta.footer().materialize().unwrap().row_groups().to_vec();
    groups[1].column_mut(0).set_dictionary_page_offset(Some(0));
    let off = groups[2].column(1).data_page_offset() + 3;
    groups[2]
        .column_mut(1)
        .set_dictionary_page_offset(Some(off));
    let mut parquet = meta.footer().materialize().unwrap().as_ref().clone();
    parquet.set_row_groups(groups.into());
    let metadata = ParquetFile::from_metadata(
        FileMetadata::from(Arc::new(parquet)),
        file.len() as u64,
        SchemaOptions::default(),
    )
    .unwrap();
    assert_eq!(metadata.file_size(), file.len() as u64);
    let batches: Vec<RecordBatch> = metadata
        .scan(ScanOptions::default())
        .map(|r| r.into_reader(file.clone()))
        .unwrap()
        .map(Result::unwrap)
        .collect();
    let (_, expected) = theirs(&file, &Read::all(8192));
    assert_same_rows(&batches, &expected, &"dictionary page offsets");
}

/// Column chunks that each fit in the file but together claim more bytes
/// than it has (overlapping, shifted by a byte each so that no read can be
/// shared) fail before anything is requested.
#[test]
fn overlapping_chunk_claims_are_rejected() {
    use par1_format::metadata::DecodedFooter;

    let columns = 16;
    let rows = 2000;
    let batch = RecordBatch::try_from_iter((0..columns).map(|c| {
        let values: Int64Array = (0..rows).map(|i| i * 31 + c).collect();
        (format!("c{c}"), Arc::new(values) as ArrayRef)
    }))
    .unwrap();
    let props = WriterProperties::builder()
        .set_dictionary_enabled(false)
        .build();
    let mut out = Vec::new();
    let mut writer =
        parquet::arrow::ArrowWriter::try_new(&mut out, batch.schema(), Some(props)).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
    let file = Bytes::from(out);
    let meta = ParquetFile::open(&file, OpenOptions::default()).unwrap();
    let footer = meta.footer().materialize().unwrap();
    let rg = &footer.row_groups()[0];
    let data_end = rg
        .chunks()
        .map(|c| c.data_page_offset() + c.total_compressed_size())
        .max()
        .unwrap();
    let patched = |patch: &dyn Fn(&mut DecodedFooter)| {
        let mut parquet = meta.footer().materialize().unwrap().as_ref().clone();
        patch(&mut parquet);
        ParquetFile::from_metadata(
            FileMetadata::from(Arc::new(parquet)),
            file.len() as u64,
            SchemaOptions::default(),
        )
        .unwrap()
    };
    let overlapping = patched(&|p| {
        let mut groups = p.row_groups().to_vec();
        for i in 0..groups[0].num_columns() {
            let mut chunk = groups[0].column_mut(i);
            chunk.set_dictionary_page_offset(None);
            chunk.set_data_page_offset(4 + i as i64);
            chunk.set_total_compressed_size(data_end - 4 - i as i64);
        }
        p.set_row_groups(groups.into());
    });
    let mut decoder = overlapping.scan(ScanOptions::default()).unwrap();
    let e = decoder.poll_batch().unwrap_err();
    assert!(e.to_string().contains("claim more bytes"), "{e}");
    let mut requests = Vec::new();
    decoder.drain_requests(&mut requests);
    assert!(requests.is_empty());
    assert_eq!(decoder.memory_usage(), MemoryUsage::default());

    // Each chunk alone fits: a projection of one is requested (and fails
    // to decode, its claim being wrong).
    let mut decoder = overlapping
        .scan(ScanOptions::new().with_columns(Columns::roots([3])))
        .unwrap();
    assert!(matches!(decoder.poll_batch().unwrap(), ScanPoll::NeedIo));
    decoder.drain_requests(&mut requests);
    assert_eq!(requests.len(), 1);
    assert!(requests[0].range.end <= file.len() as u64);

    // A footer whose chunk sizes sum past 2^64 fails too, without
    // overflowing.
    let huge = patched(&|p| {
        let mut groups = p.row_groups().to_vec();
        for i in 0..groups[0].num_columns() {
            groups[0].column_mut(i).set_total_compressed_size(i64::MAX);
        }
        p.set_row_groups(groups.into());
    });
    let mut decoder = huge.scan(ScanOptions::default()).unwrap();
    assert!(decoder.poll_batch().is_err());
}

/// An old parquet-mr writer's chunks are padded, within the file.
#[test]
fn old_parquet_mr_chunks_are_padded() {
    let file = simple_file(30, 10);
    let meta = ParquetFile::open(&file, OpenOptions::default()).unwrap();
    let mut parquet = meta.footer().materialize().unwrap().as_ref().clone();
    parquet
        .properties_mut()
        .set_created_by(Some("parquet-mr version 1.2.8".into()));
    let old = ParquetFile::from_metadata(
        FileMetadata::from(Arc::new(parquet)),
        file.len() as u64,
        SchemaOptions::default(),
    )
    .unwrap();
    let ranges = |metadata: ParquetFile| {
        let mut decoder = metadata.scan(ScanOptions::default()).unwrap();
        assert!(matches!(decoder.poll_batch().unwrap(), ScanPoll::NeedIo));
        let mut requests = Vec::new();
        decoder.drain_requests(&mut requests);
        requests.into_iter().map(|r| r.range).collect::<Vec<_>>()
    };
    let exact = ranges(meta);
    let padded = ranges(old.clone());
    for (e, p) in exact.iter().zip(&padded) {
        assert_eq!(
            (p.start, p.end),
            (e.start, (e.end + 100).min(file.len() as u64))
        );
    }
    let batches: Vec<RecordBatch> = old
        .scan(ScanOptions::default())
        .map(|r| r.into_reader(file.clone()))
        .unwrap()
        .map(Result::unwrap)
        .collect();
    let (_, expected) = theirs(&file, &Read::all(8192));
    assert_same_rows(&batches, &expected, &"padded");

    // A chunk of no bytes is an error, not a 100-byte range of padding.
    let mut parquet = old.footer().materialize().unwrap().as_ref().clone();
    let mut groups = parquet.row_groups().to_vec();
    groups[0].column_mut(1).set_total_compressed_size(0);
    parquet.set_row_groups(groups.into());
    let empty = ParquetFile::from_metadata(
        FileMetadata::from(Arc::new(parquet)),
        file.len() as u64,
        SchemaOptions::default(),
    )
    .unwrap();
    let mut decoder = empty.scan(ScanOptions::default()).unwrap();
    let e = decoder.poll_batch().unwrap_err();
    assert!(e.to_string().contains("no bytes"), "{e}");
    let mut requests = Vec::new();
    decoder.drain_requests(&mut requests);
    assert!(requests.is_empty());
}

/// `ScanMetrics::{pages_decompressed, pages_skipped}` accurately distinguish
/// compressed vs uncompressed pages and whole-page skips.
#[cfg(feature = "snap")]
#[test]
fn decode_metrics_count_decompressed_and_skipped_pages() {
    use arrow_array::builder::{Int32Builder, ListBuilder};
    use par1_arrow::writer::{
        Compression as WCompression, DataPageVersion as WVer, ParquetWriter, WriteOptions as WOpts,
    };

    // Flat Int64 + nested List<Int32> with small page size limit so each column
    // spans several data pages inside one row group.
    let n = 400usize;
    let ids: Int64Array = (0..n as i64).map(|i| i * 17 + 3).collect();
    let mut list_builder = ListBuilder::new(Int32Builder::new());
    for i in 0..n {
        for j in 0..((i % 4) + 1) {
            list_builder.values().append_value((i * 10 + j) as i32);
        }
        list_builder.append(true);
    }
    let lists = list_builder.finish();
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new(
            "items",
            DataType::List(Arc::new(Field::new("item", DataType::Int32, true))),
            false,
        ),
    ]));
    let batch =
        RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(ids), Arc::new(lists)]).unwrap();

    let write_file = |codec: WCompression, version: WVer| -> Bytes {
        let options = WOpts::new()
            .with_data_page_version(version)
            .with_compression(codec)
            .with_dictionary(false)
            .with_data_page_bytes(256)
            .with_data_page_rows(40);
        let mut out = Vec::new();
        let mut w = ParquetWriter::try_new_with(&mut out, Arc::clone(&schema), options).unwrap();
        w.write(&batch).unwrap();
        w.finish().unwrap();
        Bytes::from(out)
    };

    // 1. Uncompressed V2 file: never increments `pages_decompressed`; offset
    //    skipping whole pages increments `pages_skipped`.
    let uncompressed = write_file(WCompression::UNCOMPRESSED, WVer::V2);
    let mut reader = ParquetReader::open(uncompressed.clone()).unwrap();
    let rows: usize = (&mut reader).map(|b| b.unwrap().num_rows()).sum();
    assert_eq!(rows, n);
    let m = reader.metrics();
    assert_eq!((m.pages_decompressed, m.pages_skipped), (0, 0));

    let meta_uncomp = ParquetFile::open(&uncompressed, OpenOptions::default()).unwrap();
    let mut skipped_reader = meta_uncomp
        .scan(ScanOptions::new().with_offset(300))
        .map(|r| r.into_reader(uncompressed))
        .unwrap();
    let rows: usize = (&mut skipped_reader).map(|b| b.unwrap().num_rows()).sum();
    assert_eq!(rows, n - 300);
    let m_skip = skipped_reader.metrics();
    assert_eq!(m_skip.pages_decompressed, 0);
    assert!(
        m_skip.pages_skipped > 0,
        "expected whole-page skips: {m_skip:?}"
    );

    // 2. Snappy-compressed V1 and V2 files: full read counts decompressed pages
    //    (> 0, 0 skipped) and offset skip counts skipped pages and decompresses fewer.
    for version in [WVer::V1, WVer::V2] {
        let compressed = write_file(WCompression::SNAPPY, version);
        let meta = ParquetFile::open(&compressed, OpenOptions::default()).unwrap();

        // Full read
        let mut full_reader = meta
            .scan(ScanOptions::new().with_batch_size(50))
            .map(|r| r.into_reader(compressed.clone()))
            .unwrap();
        let full_rows: usize = (&mut full_reader).map(|b| b.unwrap().num_rows()).sum();
        assert_eq!(full_rows, n);
        let full_m = full_reader.metrics();
        assert!(
            full_m.pages_decompressed >= 10,
            "{version:?}: expected many decompressed pages, got {full_m:?}"
        );
        assert_eq!(full_m.pages_skipped, 0, "{version:?}: {full_m:?}");

        // Offset skip over multiple whole pages (on flat column only for V1, and
        // both flat + nested V2 pages on V2)
        let mut off_reader = meta
            .scan(ScanOptions::new().with_offset(300).with_batch_size(50))
            .map(|r| r.into_reader(compressed.clone()))
            .unwrap();
        let off_rows: usize = (&mut off_reader).map(|b| b.unwrap().num_rows()).sum();
        assert_eq!(off_rows, n - 300);
        let off_m = off_reader.metrics();
        assert!(
            off_m.pages_skipped > 0,
            "{version:?}: expected skipped pages, got {off_m:?}"
        );
        assert!(
            off_m.pages_decompressed < full_m.pages_decompressed,
            "{version:?}: expected fewer decompressed pages ({}) than full ({})",
            off_m.pages_decompressed,
            full_m.pages_decompressed
        );
    }
}

#[test]
fn arrow_rows_api_sliced_masks_filters_offset_limit_and_errors() {
    use arrow_buffer::{BooleanBuffer, BooleanBufferBuilder};
    use par1_arrow::writer::{ParquetWriter, WriteOptions};

    use crate::common::reference_eval::{
        RefGroupEntry, ReferenceQuery, assert_batches_eq_exact, evaluate_file,
    };

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("bucket", DataType::Int32, false),
        Field::new("label", DataType::Utf8, false),
    ]));
    let rg_lens = [90usize, 110, 80];
    let total_rows: usize = rg_lens.iter().sum();

    let mut out = Vec::new();
    let mut writer = ParquetWriter::try_new_with(
        &mut out,
        Arc::clone(&schema),
        WriteOptions::new().with_dictionary(false),
    )
    .unwrap();
    let mut next_id = 0i32;
    for &len in &rg_lens {
        let ids: Int32Array = (next_id..next_id + len as i32).collect();
        let buckets: Int32Array = (next_id..next_id + len as i32).map(|x| x % 5).collect();
        let labels: StringArray = (next_id..next_id + len as i32)
            .map(|x| Some(format!("r{x}")))
            .collect();
        next_id += len as i32;
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(ids), Arc::new(buckets), Arc::new(labels)],
        )
        .unwrap();
        writer.write(&batch).unwrap();
        writer.flush_row_group().unwrap();
    }
    writer.finish().unwrap();
    let file = Bytes::from(out);
    let meta = ParquetFile::open(&file, OpenOptions::default()).unwrap();

    let sliced_bool_buf = |bits: &[bool], bit_offset: usize, outer_bit: bool| -> BooleanBuffer {
        let mut b = BooleanBufferBuilder::new(bit_offset + bits.len() + 65);
        b.append_n(bit_offset, outer_bit);
        for &bit in bits {
            b.append(bit);
        }
        b.append_n(65, outer_bit);
        b.finish().slice(bit_offset, bits.len())
    };

    let read_batches = |opts: ScanOptions| -> Vec<RecordBatch> {
        meta.scan(opts)
            .unwrap()
            .into_reader(file.clone())
            .map(Result::unwrap)
            .collect()
    };

    // 1. Sliced Arrow `BooleanBuffer` at offsets 1, 7, 63 with dirty 0/1 outer bits:
    // RG 1 is all-false so file-wide `Rows::mask` omits RG 1 from the plan.
    let sparse_bits: Vec<bool> = (0..total_rows)
        .map(|i| (i < 90 && (i % 7 == 0 || i == 89)) || (i >= 200 && (i % 6 == 1 || i == 279)))
        .collect();
    let sparse_indices: Vec<u64> = sparse_bits
        .iter()
        .enumerate()
        .filter_map(|(i, &b)| b.then_some(i as u64))
        .collect();
    let baseline = read_batches(
        ScanOptions::new()
            .with_columns(Columns::names(["id", "label"]))
            .with_rows(Rows::indices(sparse_indices))
            .with_batch_size(13),
    );

    for offset in [1usize, 7, 63] {
        for outer in [false, true] {
            let mask = sliced_bool_buf(&sparse_bits, offset, outer);
            let mut dec = meta
                .scan(
                    ScanOptions::new()
                        .with_columns(Columns::names(["id", "label"]))
                        .with_rows(Rows::mask(mask))
                        .with_batch_size(13),
                )
                .unwrap();
            let mut got = Vec::new();
            let mut skips = Vec::new();
            let mut reqs = Vec::new();
            loop {
                match dec.poll_batch().unwrap() {
                    ScanPoll::Ready(b) => got.push(b),
                    ScanPoll::NeedIo => {
                        dec.drain_requests(&mut reqs);
                        for r in std::mem::take(&mut reqs) {
                            let s = r.range.start as usize;
                            let e = r.range.end as usize;
                            dec.complete(r.id, file.slice(s..e)).unwrap();
                        }
                    }
                    ScanPoll::RowGroupSkipped { row_group, reason } => {
                        skips.push((row_group, reason))
                    }
                    ScanPoll::Finished => break,
                }
            }
            assert_batches_eq_exact(
                &got,
                &baseline,
                &format!("file mask offset={offset} outer={outer}"),
            );
            assert!(
                skips.is_empty(),
                "file-wide mask omits all-zero RG 1 without emitting RowGroupSkipped"
            );

            // Group-local masks via `Rows::builder()` + `reference_eval`.
            let m0 = sliced_bool_buf(&sparse_bits[..90], offset, outer);
            let m2 = sliced_bool_buf(&sparse_bits[200..280], offset, outer);
            let query = ReferenceQuery::new()
                .with_columns(Columns::names(["id", "label"]))
                .with_entries(vec![
                    RefGroupEntry::all(0).with_mask(m0.clone()),
                    RefGroupEntry::all(1).with_none(),
                    RefGroupEntry::all(2).with_mask(m2.clone()),
                ]);
            let expected = evaluate_file(&file, &meta, &query).unwrap();
            let got_group = read_batches(
                ScanOptions::new()
                    .with_columns(Columns::names(["id", "label"]))
                    .with_rows(
                        Rows::builder()
                            .row_group(0, m0)
                            .row_group(1, [])
                            .row_group(2, m2)
                            .build(),
                    )
                    .with_batch_size(13),
            );
            assert_batches_eq_exact(
                &got_group,
                &expected.batches,
                &format!("group mask offset={offset} outer={outer}"),
            );
        }
    }

    // 2. Order of operations: `Rows` -> `Filter` (bypassed on unfiltered entry) -> offset -> limit.
    let filter = Filter::Pred {
        column: ColumnSelector::Name("bucket".into()),
        pred: Predicate::Eq(ScalarValue::Int32(0)),
        null_allowed: false,
    };
    let entries = vec![
        RefGroupEntry::all(2).with_ranges([10..40, 60..75]),
        RefGroupEntry::all(0)
            .with_ranges(std::iter::once(5..20))
            .with_apply_filters(false),
        RefGroupEntry::all(1).with_ranges(std::iter::once(0..50)),
    ];
    let query = ReferenceQuery::new()
        .with_columns(Columns::names(["id", "bucket"]))
        .with_entries(entries)
        .with_filter(filter.clone())
        .with_offset(4)
        .with_limit(18);
    let expected = evaluate_file(&file, &meta, &query).unwrap();
    for bs in [5usize, 17, 64] {
        let got = read_batches(
            ScanOptions::new()
                .with_columns(Columns::names(["id", "bucket"]))
                .with_rows(
                    Rows::builder()
                        .row_group(2, [10..40, 60..75])
                        .row_group_unfiltered(0, 5..20)
                        .row_group(1, 0..50)
                        .build(),
                )
                .with_filter(filter.clone())
                .with_offset(4)
                .with_limit(18)
                .with_batch_size(bs),
        );
        assert_batches_eq_exact(
            &got,
            &expected.batches,
            &format!("rows+filter+off+lim bs={bs}"),
        );
    }

    // 3. Arrow ergonomic inference shapes & error validation.
    let range_batches = read_batches(ScanOptions::new().with_rows(Rows::range(80..120)));
    let range_rows: usize = range_batches.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(range_rows, 40);
    assert_eq!(
        read_batches(ScanOptions::new().with_rows(Rows::range(..50)))
            .iter()
            .map(RecordBatch::num_rows)
            .sum::<usize>(),
        50
    );
    assert_eq!(
        read_batches(ScanOptions::new().with_rows(Rows::range(200..)))
            .iter()
            .map(RecordBatch::num_rows)
            .sum::<usize>(),
        80
    );
    assert_eq!(
        read_batches(ScanOptions::new().with_rows(Rows::range(..)))
            .iter()
            .map(RecordBatch::num_rows)
            .sum::<usize>(),
        total_rows
    );
    assert_eq!(
        read_batches(ScanOptions::new().with_rows(Rows::range(0..=u64::MAX)))
            .iter()
            .map(RecordBatch::num_rows)
            .sum::<usize>(),
        total_rows
    );
    assert!(read_batches(ScanOptions::new().with_rows(Rows::ranges([]))).is_empty());
    assert!(read_batches(ScanOptions::new().with_rows(Rows::indices([]))).is_empty());
    assert_eq!(
        read_batches(ScanOptions::new().with_rows(Rows::row_group(1)))
            .iter()
            .map(RecordBatch::num_rows)
            .sum::<usize>(),
        110
    );
    assert_eq!(
        read_batches(ScanOptions::new().with_rows(Rows::row_groups([2, 0, 2])))
            .iter()
            .map(RecordBatch::num_rows)
            .sum::<usize>(),
        80 + 90 + 80
    );
    assert_eq!(
        read_batches(
            ScanOptions::new().with_rows(
                Rows::builder()
                    .row_group(0, ..)
                    .row_group(1, [])
                    .row_group(2, 0..=usize::MAX)
                    .build(),
            ),
        )
        .iter()
        .map(RecordBatch::num_rows)
        .sum::<usize>(),
        90 + 80
    );

    let assert_invalid = |rows: Rows, label: &str| {
        let err = meta
            .scan(ScanOptions::new().with_rows(rows))
            .expect_err(label);
        assert!(
            matches!(err.kind(), ParquetErrorKind::InvalidInput(_)),
            "{label}: expected InvalidInput, got {err:?}"
        );
    };
    assert_invalid(Rows::indices([total_rows as u64]), "arrow file index oob");
    assert_invalid(
        Rows::builder()
            .row_group(0, GroupRows::indices([90]))
            .build(),
        "arrow group index oob",
    );
    assert_invalid(Rows::row_group(3), "arrow row group oob");
    assert_invalid(
        Rows::mask(sliced_bool_buf(&vec![true; total_rows - 1], 3, true)),
        "arrow file mask length mismatch",
    );
    assert_invalid(
        Rows::builder()
            .row_group(0, sliced_bool_buf(&[true; 89], 5, true))
            .build(),
        "arrow group mask length mismatch",
    );
}

#[test]
fn interval_unsigned_millis_roundtrip_default_month_day_nano_and_day_time_hint() {
    use arrow_array::cast::AsArray;
    use arrow_array::types::{IntervalDayTimeType, IntervalMonthDayNanoType};
    use arrow_buffer::IntervalMonthDayNano;
    use parquet::basic::{ConvertedType, Repetition, Type as PType};
    use parquet::column::writer::ColumnWriter;
    use parquet::data_type::FixedLenByteArray;
    use parquet::file::properties::WriterProperties;
    use parquet::file::writer::SerializedFileWriter;
    use parquet::schema::types::Type as PSchemaType;

    let write_interval_file = |rows: &[(i32, i32, u32)], dict: bool| -> Bytes {
        let leaf = Arc::new(
            PSchemaType::primitive_type_builder("iv", PType::FIXED_LEN_BYTE_ARRAY)
                .with_repetition(Repetition::REQUIRED)
                .with_length(12)
                .with_converted_type(ConvertedType::INTERVAL)
                .build()
                .unwrap(),
        );
        let schema = Arc::new(
            PSchemaType::group_type_builder("root")
                .with_fields(vec![leaf])
                .build()
                .unwrap(),
        );
        let props = Arc::new(
            WriterProperties::builder()
                .set_dictionary_enabled(dict)
                .build(),
        );
        let mut buf = Vec::new();
        let mut writer = SerializedFileWriter::new(&mut buf, schema, props).unwrap();
        let mut rg = writer.next_row_group().unwrap();
        let mut col = rg.next_column().unwrap().unwrap();
        let values: Vec<FixedLenByteArray> = rows
            .iter()
            .map(|&(m, d, ms)| {
                let mut raw = [0u8; 12];
                raw[0..4].copy_from_slice(&m.to_le_bytes());
                raw[4..8].copy_from_slice(&d.to_le_bytes());
                raw[8..12].copy_from_slice(&ms.to_le_bytes());
                FixedLenByteArray::from(raw.to_vec())
            })
            .collect();
        match col.untyped() {
            ColumnWriter::FixedLenByteArrayColumnWriter(w) => {
                w.write_batch(&values, None, None).unwrap();
            }
            _ => unreachable!("expected FLBA writer"),
        }
        col.close().unwrap();
        rg.close().unwrap();
        writer.close().unwrap();
        Bytes::from(buf)
    };

    // File with non-zero months and unsigned u32 milliseconds >= 2^31.
    let samples = [
        (1i32, 2i32, 3_000u32),
        (0, 0, 2_520_000_000),
        (0, 0, 3_000_000_000),
        (0, 0, u32::MAX),
    ];
    let want_mdn: Vec<IntervalMonthDayNano> = samples
        .iter()
        .map(|&(m, d, ms)| IntervalMonthDayNano::new(m, d, i64::from(ms) * 1_000_000))
        .collect();
    for dict in [false, true] {
        let bytes = write_interval_file(&samples, dict);
        let file = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();
        assert_eq!(
            file.arrow_schema().field(0).data_type(),
            &DataType::Interval(IntervalUnit::MonthDayNano)
        );
        let batches: Vec<RecordBatch> = file
            .scan(ScanOptions::new())
            .unwrap()
            .into_reader(bytes)
            .map(Result::unwrap)
            .collect();
        let got: Vec<IntervalMonthDayNano> = batches
            .iter()
            .flat_map(|b| {
                b.column(0)
                    .as_primitive::<IntervalMonthDayNanoType>()
                    .values()
                    .iter()
                    .copied()
            })
            .collect();
        assert_eq!(got, want_mdn, "dict={dict}");
    }

    // Zero-month file: default MonthDayNano widens milliseconds as unsigned u32,
    // while an explicit Interval(DayTime) request keeps signed i32 milliseconds.
    let zero_month = [
        (0i32, 0i32, 0u32),
        (0, 1, i32::MAX as u32),
        (0, 0, i32::MAX as u32 + 1),
        (0, 0, u32::MAX),
    ];
    let bytes = write_interval_file(&zero_month, false);
    let file = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();
    let mdn_batches: Vec<RecordBatch> = file
        .scan(ScanOptions::new())
        .unwrap()
        .into_reader(bytes.clone())
        .map(Result::unwrap)
        .collect();
    let got_mdn: Vec<IntervalMonthDayNano> = mdn_batches
        .iter()
        .flat_map(|b| {
            b.column(0)
                .as_primitive::<IntervalMonthDayNanoType>()
                .values()
                .iter()
                .copied()
        })
        .collect();
    assert_eq!(
        got_mdn,
        vec![
            IntervalMonthDayNano::new(0, 0, 0),
            IntervalMonthDayNano::new(0, 1, i64::from(i32::MAX) * 1_000_000),
            IntervalMonthDayNano::new(0, 0, (i64::from(i32::MAX) + 1) * 1_000_000),
            IntervalMonthDayNano::new(0, 0, i64::from(u32::MAX) * 1_000_000),
        ]
    );

    let dt_schema = Arc::new(Schema::new(vec![Field::new(
        "iv",
        DataType::Interval(IntervalUnit::DayTime),
        false,
    )]));
    let dt_file = file.with_requested_schema(dt_schema).unwrap();
    let dt_batches: Vec<RecordBatch> = dt_file
        .scan(ScanOptions::new())
        .unwrap()
        .into_reader(bytes)
        .map(Result::unwrap)
        .collect();
    let got_dt: Vec<IntervalDayTime> = dt_batches
        .iter()
        .flat_map(|b| {
            b.column(0)
                .as_primitive::<IntervalDayTimeType>()
                .values()
                .iter()
                .copied()
        })
        .collect();
    assert_eq!(
        got_dt,
        vec![
            IntervalDayTime::new(0, 0),
            IntervalDayTime::new(1, i32::MAX),
            IntervalDayTime::new(0, i32::MIN),
            IntervalDayTime::new(0, -1),
        ]
    );
}

#[test]
fn arrow_rows_and_group_rows_exclusion_constructors_and_planned_row_range() {
    use arrow_buffer::{BooleanBuffer, BooleanBufferBuilder};
    use par1_arrow::reader::{FooterMode, GroupRows, ParquetErrorKind, Rows, SkipReason};
    use par1_arrow::writer::{ParquetWriter, WriteOptions};

    let rg_lens = [40usize, 50, 30];
    let total_rows: usize = rg_lens.iter().sum();
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("label", DataType::Utf8, false),
    ]));
    let mut out = Vec::new();
    let mut writer = ParquetWriter::try_new_with(
        &mut out,
        Arc::clone(&schema),
        WriteOptions::new().with_dictionary(false),
    )
    .unwrap();
    let mut next_id = 0i32;
    for &len in &rg_lens {
        let ids: Int32Array = (next_id..next_id + len as i32).collect();
        let labels: StringArray = (next_id..next_id + len as i32)
            .map(|x| Some(format!("r{x}")))
            .collect();
        next_id += len as i32;
        let batch =
            RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(ids), Arc::new(labels)])
                .unwrap();
        writer.write(&batch).unwrap();
        writer.flush_row_group().unwrap();
    }
    writer.finish().unwrap();
    let file = Bytes::from(out);
    let meta =
        ParquetFile::open(&file, OpenOptions::new().with_footer_mode(FooterMode::Lazy)).unwrap();

    let sliced_bool_buf = |bits: &[bool], bit_offset: usize, outer_bit: bool| -> BooleanBuffer {
        let mut b = BooleanBufferBuilder::new(bit_offset + bits.len() + 65);
        b.append_n(bit_offset, outer_bit);
        for &bit in bits {
            b.append(bit);
        }
        b.append_n(65, outer_bit);
        b.finish().slice(bit_offset, bits.len())
    };

    let collect_ids = |opts: ScanOptions| -> Vec<i32> {
        meta.scan(opts)
            .unwrap()
            .into_reader(file.clone())
            .flat_map(|b| {
                b.unwrap()
                    .column(0)
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .unwrap()
                    .values()
                    .to_vec()
            })
            .collect()
    };

    // 1. File-coordinate `Rows::exclude_indices` and `Rows::exclude_ranges`.
    let excluded_indices = vec![0u64, 5, 39, 40, 89, 119, 5];
    let want_after_indices: Vec<i32> = (0..total_rows as i32)
        .filter(|&id| !excluded_indices.contains(&(id as u64)))
        .collect();
    let scan_idx = meta
        .scan(ScanOptions::new().with_rows(Rows::exclude_indices(excluded_indices)))
        .unwrap();
    assert_eq!(scan_idx.planned_row_range().unwrap(), Some(1..119));
    assert_eq!(meta.footer().decoded_chunk_count(), Some(0));
    let got_idx: Vec<i32> = scan_idx
        .into_reader(file.clone())
        .flat_map(|b| {
            b.unwrap()
                .column(0)
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap()
                .values()
                .to_vec()
        })
        .collect();
    assert_eq!(got_idx, want_after_indices);

    // Excluding entire RG 0 (0..40) and part of RG 2 (105..150 clamped) leaves 40..105.
    let scan_ranges = meta
        .scan(ScanOptions::new().with_rows(Rows::exclude_ranges([0..40, 105..150])))
        .unwrap();
    assert_eq!(scan_ranges.planned_row_range().unwrap(), Some(40..105));
    let got_ranges: Vec<i32> = scan_ranges
        .into_reader(file.clone())
        .flat_map(|b| {
            b.unwrap()
                .column(0)
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap()
                .values()
                .to_vec()
        })
        .collect();
    assert_eq!(got_ranges, (40..105).collect::<Vec<i32>>());

    // 2. File-coordinate `Rows::exclude_mask` and per-RG `GroupRows::exclude_mask`
    //    with non-zero bit offsets and dirty 0/1 outer bits (excluding entire RG 1).
    let exclude_bits: Vec<bool> = (0..total_rows)
        .map(|i| (40..90).contains(&i) || i % 9 == 0)
        .collect();
    let want_after_mask: Vec<i32> = (0..total_rows)
        .filter(|&i| !exclude_bits[i])
        .map(|i| i as i32)
        .collect();

    for offset in [1usize, 7, 63] {
        for outer in [false, true] {
            let file_mask = sliced_bool_buf(&exclude_bits, offset, outer);
            let mut scan = meta
                .scan(
                    ScanOptions::new()
                        .with_rows(Rows::exclude_mask(file_mask))
                        .with_batch_size(11),
                )
                .unwrap();
            assert_eq!(scan.planned_row_range().unwrap(), Some(1..120));
            let mut got = Vec::new();
            let mut skips = Vec::new();
            let mut reqs = Vec::new();
            loop {
                match scan.poll_batch().unwrap() {
                    ScanPoll::Ready(b) => got.extend(
                        b.column(0)
                            .as_any()
                            .downcast_ref::<Int32Array>()
                            .unwrap()
                            .values()
                            .iter()
                            .copied(),
                    ),
                    ScanPoll::NeedIo => {
                        scan.drain_requests(&mut reqs);
                        for r in std::mem::take(&mut reqs) {
                            let s = r.range.start as usize;
                            let e = r.range.end as usize;
                            scan.complete(r.id, file.slice(s..e)).unwrap();
                        }
                    }
                    ScanPoll::RowGroupSkipped { row_group, reason } => {
                        skips.push((row_group, reason));
                    }
                    ScanPoll::Finished => break,
                }
            }
            assert_eq!(
                got, want_after_mask,
                "exclude_mask off={offset} outer={outer}"
            );
            assert!(
                skips.is_empty(),
                "file-wide exclude_mask omits all-excluded RG 1 without RowGroupSkipped"
            );

            // Group-local `GroupRows::exclude_mask` on RG 0, all-excluded RG 1 (`SkipReason::Empty`),
            // and `GroupRows::exclude_indices` / `GroupRows::exclude_ranges` on RG 2.
            let g0_mask = sliced_bool_buf(&exclude_bits[..40], offset, outer);
            let g1_mask = sliced_bool_buf(&exclude_bits[40..90], offset, outer);
            let mut g_scan = meta
                .scan(
                    ScanOptions::new().with_rows(
                        Rows::builder()
                            .row_group(0, GroupRows::exclude_mask(g0_mask))
                            .row_group(1, GroupRows::exclude_mask(g1_mask))
                            .row_group(2, GroupRows::exclude_ranges([0..10, 25..30]))
                            .build(),
                    ),
                )
                .unwrap();
            assert_eq!(g_scan.planned_row_range().unwrap(), Some(1..115));
            let mut g_got = Vec::new();
            let mut g_skips = Vec::new();
            loop {
                match g_scan.poll_batch().unwrap() {
                    ScanPoll::Ready(b) => g_got.extend(
                        b.column(0)
                            .as_any()
                            .downcast_ref::<Int32Array>()
                            .unwrap()
                            .values()
                            .iter()
                            .copied(),
                    ),
                    ScanPoll::NeedIo => {
                        g_scan.drain_requests(&mut reqs);
                        for r in std::mem::take(&mut reqs) {
                            let s = r.range.start as usize;
                            let e = r.range.end as usize;
                            g_scan.complete(r.id, file.slice(s..e)).unwrap();
                        }
                    }
                    ScanPoll::RowGroupSkipped { row_group, reason } => {
                        g_skips.push((row_group, reason));
                    }
                    ScanPoll::Finished => break,
                }
            }
            let want_group: Vec<i32> = (0..40)
                .filter(|&i| !exclude_bits[i])
                .map(|i| i as i32)
                .chain(100..115)
                .collect();
            assert_eq!(g_got, want_group);
            assert_eq!(g_skips, vec![(1, SkipReason::Empty)]);
        }
    }

    // GroupRows::exclude_indices smoke check.
    let got_g_idx = collect_ids(
        ScanOptions::new().with_rows(
            Rows::builder()
                .row_group(2, GroupRows::exclude_indices([0, 29, 15]))
                .build(),
        ),
    );
    let want_g_idx: Vec<i32> = (90..120)
        .filter(|&i| i != 90 && i != 105 && i != 119)
        .collect();
    assert_eq!(got_g_idx, want_g_idx);

    // 3. InvalidInput checks on exclusion constructors.
    for (rows, label) in [
        (
            Rows::exclude_indices([total_rows as u64]),
            "file exclude_indices oob",
        ),
        (
            Rows::exclude_mask(sliced_bool_buf(&vec![false; total_rows - 1], 3, true)),
            "file exclude_mask len mismatch",
        ),
        (
            Rows::builder()
                .row_group(0, GroupRows::exclude_indices([40]))
                .build(),
            "group exclude_indices oob",
        ),
        (
            Rows::builder()
                .row_group(
                    0,
                    GroupRows::exclude_mask(sliced_bool_buf(&[false; 39], 5, true)),
                )
                .build(),
            "group exclude_mask len mismatch",
        ),
    ] {
        let err = meta
            .scan(ScanOptions::new().with_rows(rows))
            .expect_err(label);
        assert!(
            matches!(err.kind(), ParquetErrorKind::InvalidInput(_)),
            "{label}: expected InvalidInput, got {err:?}"
        );
    }
}
