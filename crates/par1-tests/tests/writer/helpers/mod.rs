//! Shared writer test data, reference comparisons, and file checks.
//!
//! # Environment variables
//!
//! The default suite needs no environment variables. To customize a run,
//! set any of the following.
//!
//! - `PAR1_SEED` selects the first random seed.
//! - `PAR1_CASES` overrides the number of random cases.
//! - `PAR1_FULL_TESTS` enables longer sweeps, including every failure point
//!   of a sink or every combination in an encoding matrix.
//! - `PAR1_VERBOSE` prints details for successful cases as well as failures.
//!
//! # Specialized suites
//!
//! - Snapshots (`verification/snapshot.rs` and `verification/fuzz.rs`) use
//!   `PAR1_SNAPSHOT_DIR`, `PAR1_SNAPSHOT_FILES`, `PAR1_SNAPSHOT_PLAIN`, and
//!   `PAR1_SNAPSHOT_FUZZ_CASES`.
//! - DuckDB comparisons (`interop/duckdb.rs`) use `DUCKDB` and `PAR1_DUCKDB_DIR`.
//! - The representation corpus (`types/representation.rs`) uses `PAR1_REPR_CORPUS`,
//!   `PAR1_REPR_CORPUS_N`, `PAR1_REPR_CORPUS_CMP`, and `PAR1_REPR_FAM`.
//! - `verification/large_values.rs` stores its large file in `PAR1_SCRATCH_DIR`.
//! - The nested data generator uses `PAR1_RAW_SMALL`, `PAR1_RAW_STRUCTS`, and
//!   `PAR1_DUMP_DIR`. `verification/large_rows.rs` also uses `PAR1_LARGE_ROWS_CARD`.
//! - `PAR1_REPEAT` controls how often `types/byte_statistics.rs` repeats a seed.
//!
//! List resource-intensive tests with
//! `cargo test -p par1-tests --test writer -- --ignored --list`.
//! Check the module's prerequisites before running an ignored test.

#![allow(dead_code, unused_imports, reason = "each test binary uses a subset")]

pub mod bloom;
pub mod cases;
pub mod compare;
pub mod env;
pub mod flba;
pub mod invariants;
pub mod nested;
pub mod raw;
pub mod snapshot;

pub use cases::*;
pub use compare::*;
pub use env::*;

use std::sync::Arc;

use arrow::array::*;
use arrow::compute::concat_batches;
use arrow::datatypes::*;
use bytes::Bytes;
use par1_arrow::writer::{ParquetWriter, WriteOptions};
use par1_tests::reference::write_reference_file;
use parquet::arrow::arrow_reader::{ArrowReaderOptions, ParquetRecordBatchReaderBuilder};
use parquet::basic::{BoundaryOrder, Encoding, PageType, SortOrder};
use parquet::file::metadata::{
    ColumnChunkMetaData, PageIndexPolicy, ParquetMetaData, ParquetMetaDataOptions,
    ParquetMetaDataReader,
};
use parquet::file::page_index::column_index::ColumnIndexMetaData;
use parquet::file::statistics::Statistics;
use parquet::schema::types::ColumnDescriptor;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

pub fn rng(seed: u64) -> StdRng {
    StdRng::seed_from_u64(seed)
}

/// Every Arrow type the writer supports, with values that round trip.
pub fn supported_types() -> Vec<DataType> {
    use DataType::*;
    use TimeUnit::*;

    vec![
        Int8,
        Int16,
        Int32,
        Int64,
        UInt8,
        UInt16,
        UInt32,
        UInt64,
        Float32,
        Float64,
        Date32,
        Date64,
        Time32(Second),
        Time32(Millisecond),
        Time64(Microsecond),
        Time64(Nanosecond),
        Timestamp(Second, None),
        Timestamp(Millisecond, Some("+00:00".into())),
        Timestamp(Microsecond, None),
        Timestamp(Nanosecond, Some("+02:00".into())),
        Duration(Second),
        Duration(Millisecond),
        Duration(Microsecond),
        Duration(Nanosecond),
        Decimal32(9, 2),
        Decimal64(5, 1),
        Decimal64(18, 3),
        Decimal128(9, 2),
        Decimal128(18, 4),
        Decimal256(7, 0),
        Decimal256(18, 2),
        Utf8,
        LargeUtf8,
        Binary,
        LargeBinary,
        Utf8View,
        BinaryView,
    ]
}

/// The byte array types the writer supports.
pub fn byte_types() -> Vec<DataType> {
    use DataType::*;
    vec![Utf8, LargeUtf8, Binary, LargeBinary, Utf8View, BinaryView]
}

/// The fixed-width types the writer supports.
pub fn numeric_types() -> Vec<DataType> {
    let bytes = byte_types();
    supported_types()
        .into_iter()
        .filter(|t| !bytes.contains(t))
        .collect()
}

/// `len` values of `data_type` drawn from `cardinality` random ones, with
/// roughly `null_density` nulls.
pub fn drawn_array(
    data_type: &DataType,
    len: usize,
    null_density: f64,
    cardinality: usize,
    rng: &mut StdRng,
) -> ArrayRef {
    let cardinality = cardinality.max(1);
    let pool = random_array(data_type, cardinality, 0.0, rng);
    let indices: UInt32Array = (0..len)
        .map(|_| {
            let i = rng.random_range(0..cardinality) as u32;
            (!rng.random_bool(null_density)).then_some(i)
        })
        .collect();

    arrow::compute::take(&pool, &indices, None).unwrap()
}

/// An array of the fixed-width `data_type` whose values are `values`,
/// converted with `as` (so distinct values stay distinct unless the type is
/// narrower), and kept valid for the type: non-negative for times and
/// within the precision of decimals.
pub fn numeric_array(data_type: &DataType, values: &[Option<i64>]) -> ArrayRef {
    use DataType::*;
    use TimeUnit::*;
    macro_rules! prim {
        ($t:ty, $conv:expr) => {{
            let conv = $conv;
            values
                .iter()
                .map(|v| v.map(|v| conv(v)))
                .collect::<PrimitiveArray<$t>>()
        }};
    }

    let bound = |p: &u8| decimal_bound(*p) + 1;

    match data_type {
        Int8 => Arc::new(prim!(Int8Type, |v| v as i8)),
        Int16 => Arc::new(prim!(Int16Type, |v| v as i16)),
        Int32 => Arc::new(prim!(Int32Type, |v| v as i32)),
        Int64 => Arc::new(prim!(Int64Type, |v| v)),
        UInt8 => Arc::new(prim!(UInt8Type, |v| v as u8)),
        UInt16 => Arc::new(prim!(UInt16Type, |v| v as u16)),
        UInt32 => Arc::new(prim!(UInt32Type, |v| v as u32)),
        UInt64 => Arc::new(prim!(UInt64Type, |v| v as u64)),
        Float32 => Arc::new(prim!(Float32Type, |v| v as f32)),
        Float64 => Arc::new(prim!(Float64Type, |v| v as f64)),
        Date32 => Arc::new(prim!(Date32Type, |v| v as i32)),
        Date64 => Arc::new(prim!(Date64Type, |v| v * 86_400_000)),
        Time32(Second) => Arc::new(prim!(Time32SecondType, |v: i64| v.rem_euclid(86_400) as i32)),
        Time32(Millisecond) => Arc::new(prim!(Time32MillisecondType, |v: i64| v
            .rem_euclid(86_400_000)
            as i32)),
        Time64(Microsecond) => {
            Arc::new(prim!(Time64MicrosecondType, |v: i64| v.rem_euclid(86_400_000_000)))
        }
        Time64(Nanosecond) => Arc::new(prim!(Time64NanosecondType, |v: i64| v
            .rem_euclid(86_400_000_000_000))),
        Timestamp(..) | Duration(_) => {
            let data = prim!(Int64Type, |v| v)
                .into_data()
                .into_builder()
                .data_type(data_type.clone());
            make_array(data.build().unwrap())
        }
        Decimal32(p, s) => Arc::new(
            prim!(Decimal32Type, |v: i64| (v % bound(p)) as i32)
                .with_precision_and_scale(*p, *s)
                .unwrap(),
        ),
        Decimal64(p, s) => Arc::new(
            prim!(Decimal64Type, |v: i64| v % bound(p))
                .with_precision_and_scale(*p, *s)
                .unwrap(),
        ),
        Decimal128(p, s) => Arc::new(
            prim!(Decimal128Type, |v: i64| (v % bound(p)) as i128)
                .with_precision_and_scale(*p, *s)
                .unwrap(),
        ),
        Decimal256(p, s) => Arc::new(
            prim!(Decimal256Type, |v: i64| i256::from_i128(
                (v % bound(p)) as i128
            ))
            .with_precision_and_scale(*p, *s)
            .unwrap(),
        ),
        d => panic!("not a fixed-width type: {d}"),
    }
}

/// Characters of 1 to 4 bytes, including ones whose successor has another
/// width or is not a character, for truncation.
const CHARS: &[char] = &[
    'a',
    'b',
    'z',
    '0',
    '\0',
    '\u{7f}',
    'é',
    '\u{7ff}',
    '€',
    '\u{d7ff}',
    '\u{ffff}',
    '😀',
    '\u{10ffff}',
];

fn random_value(rng: &mut StdRng, utf8: bool, max_len: usize) -> Vec<u8> {
    let len = rng.random_range(0..=max_len);

    if utf8 {
        let mut s = String::new();
        while s.len() < len {
            s.push(CHARS[rng.random_range(0..CHARS.len())]);
        }
        s.into_bytes()
    } else {
        (0..len)
            .map(|_| match rng.random_range(0..4) {
                0 => 0,
                1 => 0xFF,
                _ => rng.random(),
            })
            .collect()
    }
}

/// Random byte array values: a random cardinality (sometimes all distinct)
/// and random lengths, some longer than the default truncation length.
pub fn random_byte_values(
    len: usize,
    null_density: f64,
    utf8: bool,
    rng: &mut StdRng,
) -> Vec<Option<Vec<u8>>> {
    let max_len = [0, 3, 12, 20, 100][rng.random_range(0..5)];
    let cardinality = [1, 5, 50, 1000, usize::MAX][rng.random_range(0..5)];
    let pool: Vec<Vec<u8>> = (0..cardinality.min(len))
        .map(|_| random_value(rng, utf8, max_len))
        .collect();

    (0..len)
        .map(|_| {
            let v = if cardinality == usize::MAX || pool.is_empty() {
                random_value(rng, utf8, max_len)
            } else {
                pool[rng.random_range(0..pool.len())].clone()
            };

            (!rng.random_bool(null_density)).then_some(v)
        })
        .collect()
}

/// An array of the byte array `data_type` holding `values`.
pub fn byte_array(data_type: &DataType, values: &[Option<Vec<u8>>]) -> ArrayRef {
    let strings = || {
        values
            .iter()
            .map(|v| v.as_ref().map(|v| std::str::from_utf8(v).unwrap()))
    };

    let bytes = || values.iter().map(|v| v.as_deref());

    match data_type {
        DataType::Utf8 => Arc::new(StringArray::from_iter(strings())),
        DataType::LargeUtf8 => Arc::new(LargeStringArray::from_iter(strings())),
        DataType::Utf8View => Arc::new(StringViewArray::from_iter(strings())),
        DataType::Binary => Arc::new(BinaryArray::from_iter(bytes())),
        DataType::LargeBinary => Arc::new(LargeBinaryArray::from_iter(bytes())),
        DataType::BinaryView => Arc::new(BinaryViewArray::from_iter(bytes())),
        d => panic!("not a byte array type: {d}"),
    }
}

pub fn is_utf8(data_type: &DataType) -> bool {
    matches!(
        data_type,
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
    )
}

fn prim<T: ArrowPrimitiveType>(
    len: usize,
    null_density: f64,
    rng: &mut StdRng,
    mut value: impl FnMut(&mut StdRng) -> T::Native,
) -> PrimitiveArray<T> {
    (0..len)
        .map(|_| {
            let v = value(rng);
            (!rng.random_bool(null_density)).then_some(v)
        })
        .collect()
}

fn float_value<F: Copy>(rng: &mut StdRng, specials: &[F], random: impl Fn(&mut StdRng) -> F) -> F {
    if rng.random_bool(0.05) {
        specials[rng.random_range(0..specials.len())]
    } else {
        random(rng)
    }
}

/// [`flba::decimal_bound`] of the precisions of 64-bit decimals.
fn decimal_bound(precision: u8) -> i64 {
    assert!(precision <= 18);
    flba::decimal_bound(precision) as i64
}

/// A random array of `data_type` with roughly `null_density` nulls.
pub fn random_array(
    data_type: &DataType,
    len: usize,
    null_density: f64,
    rng: &mut StdRng,
) -> ArrayRef {
    use DataType::*;
    use TimeUnit::*;
    let density = null_density;

    match data_type {
        Int8 => Arc::new(prim::<Int8Type>(len, density, rng, |r| r.random())),
        Int16 => Arc::new(prim::<Int16Type>(len, density, rng, |r| r.random())),
        Int32 => Arc::new(prim::<Int32Type>(len, density, rng, |r| r.random())),
        Int64 => Arc::new(prim::<Int64Type>(len, density, rng, |r| r.random())),
        UInt8 => Arc::new(prim::<UInt8Type>(len, density, rng, |r| r.random())),
        UInt16 => Arc::new(prim::<UInt16Type>(len, density, rng, |r| r.random())),
        UInt32 => Arc::new(prim::<UInt32Type>(len, density, rng, |r| r.random())),
        UInt64 => Arc::new(prim::<UInt64Type>(len, density, rng, |r| r.random())),
        Float32 => {
            let specials = [
                f32::NAN,
                -f32::NAN,
                0.0,
                -0.0,
                f32::INFINITY,
                f32::NEG_INFINITY,
            ];

            Arc::new(prim::<Float32Type>(len, density, rng, |r| {
                float_value(r, &specials, |r| r.random::<f32>() * 200.0 - 100.0)
            }))
        }
        Float64 => {
            let specials = [
                f64::NAN,
                -f64::NAN,
                0.0,
                -0.0,
                f64::INFINITY,
                f64::NEG_INFINITY,
            ];

            Arc::new(prim::<Float64Type>(len, density, rng, |r| {
                float_value(r, &specials, |r| r.random::<f64>() * 2e6 - 1e6)
            }))
        }
        Date32 => Arc::new(prim::<Date32Type>(len, density, rng, |r| {
            r.random_range(-100_000..100_000)
        })),
        Date64 => Arc::new(prim::<Date64Type>(len, density, rng, |r| r.random())),
        Time32(Second) => Arc::new(prim::<Time32SecondType>(len, density, rng, |r| {
            r.random_range(0..86_400)
        })),
        Time32(Millisecond) => Arc::new(prim::<Time32MillisecondType>(len, density, rng, |r| {
            r.random_range(0..86_400_000)
        })),
        Time64(Microsecond) => Arc::new(prim::<Time64MicrosecondType>(len, density, rng, |r| {
            r.random_range(0..86_400_000_000)
        })),
        Time64(Nanosecond) => Arc::new(prim::<Time64NanosecondType>(len, density, rng, |r| {
            r.random_range(0..86_400_000_000_000)
        })),
        Timestamp(..) | Duration(_) => {
            let values: Int64Array = prim::<Int64Type>(len, density, rng, |r| r.random());
            let data = values
                .into_data()
                .into_builder()
                .data_type(data_type.clone());

            make_array(data.build().unwrap())
        }
        Decimal32(p, s) => {
            let b = decimal_bound(*p) as i32;
            Arc::new(
                prim::<Decimal32Type>(len, density, rng, |r| r.random_range(-b..=b))
                    .with_precision_and_scale(*p, *s)
                    .unwrap(),
            )
        }
        Decimal64(p, s) => {
            let b = decimal_bound(*p);
            Arc::new(
                prim::<Decimal64Type>(len, density, rng, |r| r.random_range(-b..=b))
                    .with_precision_and_scale(*p, *s)
                    .unwrap(),
            )
        }
        Decimal128(p, s) => {
            let b = decimal_bound(*p) as i128;
            Arc::new(
                prim::<Decimal128Type>(len, density, rng, |r| r.random_range(-b..=b))
                    .with_precision_and_scale(*p, *s)
                    .unwrap(),
            )
        }
        Decimal256(p, s) => {
            let b = decimal_bound(*p);
            Arc::new(
                prim::<Decimal256Type>(len, density, rng, |r| {
                    i256::from_i128(r.random_range(-b..=b) as i128)
                })
                .with_precision_and_scale(*p, *s)
                .unwrap(),
            )
        }
        Utf8 | LargeUtf8 | Utf8View | Binary | LargeBinary | BinaryView => {
            let values = random_byte_values(len, density, is_utf8(data_type), rng);
            byte_array(data_type, &values)
        }
        d => panic!("unsupported test type {d}"),
    }
}

pub fn write_new(
    schema: &SchemaRef,
    batches: &[RecordBatch],
    options: Option<WriteOptions>,
) -> Bytes {
    let mut out = Vec::new();
    let mut writer =
        ParquetWriter::try_new_with(&mut out, Arc::clone(schema), options.unwrap_or_default())
            .unwrap();

    for batch in batches {
        writer.write(batch).unwrap();
    }

    writer.finish().unwrap();
    Bytes::from(out)
}

pub fn write_old(
    schema: &SchemaRef,
    batches: &[RecordBatch],
    options: Option<&WriteOptions>,
) -> Bytes {
    write_reference_file(schema, batches, options).unwrap()
}

/// Reads `file` with `parquet`'s reader into one batch, and its metadata
/// including the page index.
pub fn read(file: &Bytes) -> (RecordBatch, Arc<ParquetMetaData>) {
    try_read(file, None).unwrap()
}

/// [`read`], into `schema` if given rather than the embedded Arrow schema.
pub fn try_read(
    file: &Bytes,
    schema: Option<SchemaRef>,
) -> Result<(RecordBatch, Arc<ParquetMetaData>), String> {
    let mut options = ArrowReaderOptions::new().with_page_index_policy(PageIndexPolicy::Optional);

    if let Some(schema) = schema {
        options = options.with_schema(schema);
    }

    let e = |e: parquet::errors::ParquetError| e.to_string();
    let builder =
        ParquetRecordBatchReaderBuilder::try_new_with_options(file.clone(), options).map_err(e)?;
    let metadata = Arc::clone(builder.metadata());
    let schema = Arc::clone(builder.schema());
    let batches: Vec<_> = builder
        .with_batch_size(4096)
        .build()
        .map_err(e)?
        .collect::<Result<_, _>>()
        .map_err(|e| e.to_string())?;

    Ok((concat_batches(&schema, &batches).unwrap(), metadata))
}

/// Whether reading failed because a chunk's Parquet dictionary has more
/// entries than the key type of the Arrow dictionary type read into can
/// count: `parquet`'s reader refuses a dictionary of `n` entries unless `n`
/// itself fits the key type, so 128 entries do not fit `Int8` keys though
/// their largest index, 127, does.
pub fn dictionary_too_large<T>(read: &Result<T, String>) -> bool {
    matches!(read, Err(e) if e.contains("dictionary too large for index type"))
}

/// `data_type` with every dictionary type, at any depth, replaced by the
/// type of its values.
pub fn without_dictionaries(data_type: &DataType) -> DataType {
    let field = |f: &FieldRef| {
        Arc::new(
            f.as_ref()
                .clone()
                .with_data_type(without_dictionaries(f.data_type())),
        )
    };

    match data_type {
        DataType::Dictionary(_, values) => without_dictionaries(values),
        DataType::Struct(fields) => DataType::Struct(fields.iter().map(field).collect()),
        DataType::List(f) => DataType::List(field(f)),
        DataType::LargeList(f) => DataType::LargeList(field(f)),
        DataType::ListView(f) => DataType::ListView(field(f)),
        DataType::LargeListView(f) => DataType::LargeListView(field(f)),
        DataType::FixedSizeList(f, n) => DataType::FixedSizeList(field(f), *n),
        DataType::Map(f, sorted) => DataType::Map(field(f), *sorted),
        d => d.clone(),
    }
}

/// `schema` with [`without_dictionaries`] applied to each field.
pub fn schema_without_dictionaries(schema: &SchemaRef) -> SchemaRef {
    let fields: Vec<Field> = schema
        .fields()
        .iter()
        .map(|f| {
            f.as_ref()
                .clone()
                .with_data_type(without_dictionaries(f.data_type()))
        })
        .collect();

    Arc::new(Schema::new_with_metadata(fields, schema.metadata().clone()))
}

/// `batch` with its columns cast to the types of `schema`.
pub fn cast_batch(batch: &RecordBatch, schema: &SchemaRef) -> RecordBatch {
    let columns = batch
        .columns()
        .iter()
        .zip(schema.fields())
        .map(|(c, f)| arrow::compute::cast(c, f.data_type()).unwrap())
        .collect();

    RecordBatch::try_new(Arc::clone(schema), columns).unwrap()
}

/// The metadata of `file`, with page encoding stats in file order.
pub fn read_full_metadata(file: &Bytes) -> ParquetMetaData {
    let options = ParquetMetaDataOptions::new().with_encoding_stats_as_mask(false);
    ParquetMetaDataReader::new()
        .with_metadata_options(Some(options))
        .parse_and_finish(file)
        .unwrap()
}

/// The encodings of a column chunk, and its pages' types and encodings in
/// file order, without counts.
pub type EncodingShape = (Vec<Encoding>, Vec<(PageType, Encoding)>);

pub fn encoding_shape(column: &ColumnChunkMetaData) -> EncodingShape {
    let mut encodings: Vec<Encoding> = column.encodings().collect();
    encodings.sort_by_key(|e| *e as i32);
    let pages = column
        .page_encoding_stats()
        .unwrap()
        .iter()
        .map(|s| (s.page_type, s.encoding))
        .collect();

    (encodings, pages)
}

pub fn concat(schema: &SchemaRef, batches: &[RecordBatch]) -> RecordBatch {
    concat_batches(schema, batches).unwrap()
}

/// Writes `batches` with the new writer, reads the file back and checks the
/// data, the statistics and the page index. Returns the file.
pub fn check_roundtrip(
    schema: &SchemaRef,
    batches: &[RecordBatch],
    options: Option<WriteOptions>,
) -> Bytes {
    let file = write_new(schema, batches, options);
    let (actual, metadata) = read(&file);
    let expected = concat(schema, batches);
    assert_eq!(actual.schema(), *schema);
    assert_eq!(actual, expected);
    check_page_index(&metadata);
    file
}

/// Checks the column and offset indexes against the chunk metadata.
pub fn check_page_index(metadata: &ParquetMetaData) {
    for (rg_idx, rg) in metadata.row_groups().iter().enumerate() {
        let page_index = metadata.page_index_for_row_group(rg_idx);

        for (col_idx, col) in rg.columns().iter().enumerate() {
            let Some(offsets) = page_index.offset_index(col_idx) else {
                continue;
            };

            let locations = &offsets.page_locations;
            assert!(!locations.is_empty() || rg.num_rows() == 0);
            let mut next = col.data_page_offset();
            for (i, loc) in locations.iter().enumerate() {
                assert_eq!(loc.offset, next, "page {i} offset");
                next += loc.compressed_page_size as i64;

                if i > 0 {
                    assert!(loc.first_row_index > locations[i - 1].first_row_index);
                } else {
                    assert_eq!(loc.first_row_index, 0);
                }
            }

            let start = col
                .dictionary_page_offset()
                .unwrap_or_else(|| col.data_page_offset());

            assert!(start <= col.data_page_offset());
            assert_eq!(next, start + col.compressed_size());

            let Some(index) = page_index.column_index(col_idx) else {
                continue;
            };

            assert_eq!(index.num_pages() as usize, locations.len());
            let null_total: i64 = index.null_counts().unwrap().iter().sum();
            let stats = col.statistics().unwrap();
            assert_eq!(null_total as u64, stats.null_count_opt().unwrap());
            check_boundary_order(index, col.column_descr());
        }
    }
}

/// `a > b` for two values.
pub type Greater = fn(&[u8], &[u8]) -> bool;

/// `a > b` for the values of a `FIXED_LEN_BYTE_ARRAY` column index of
/// `descr`, or `None` if the column has no min / max (intervals).
pub fn flba_index_order(descr: &ColumnDescriptor) -> Option<Greater> {
    fn unsigned(a: &[u8], b: &[u8]) -> bool {
        a > b
    }

    fn signed(a: &[u8], b: &[u8]) -> bool {
        if a[0] != b[0] {
            (a[0] as i8) > (b[0] as i8)
        } else {
            a > b
        }
    }

    fn float16(a: &[u8], b: &[u8]) -> bool {
        let f = |v: &[u8]| flba::F16::from_le_bytes([v[0], v[1]]);
        f(a).total_cmp(&f(b)).is_gt()
    }

    match flba::flba_order(descr) {
        flba::FlbaOrder::Unsigned => Some(unsigned),
        flba::FlbaOrder::Signed => Some(signed),
        flba::FlbaOrder::Float16 => Some(float16),
        flba::FlbaOrder::Undefined => None,
    }
}

/// Checks the boundary order of `index`, a column index of the column
/// `descr`, against the order of its pages' min and max as stored.
pub fn check_boundary_order(index: &ColumnIndexMetaData, descr: &ColumnDescriptor) {
    fn order<T>(
        pages: impl Iterator<Item = Option<(T, T)>>,
        gt: impl Fn(&T, &T) -> bool,
    ) -> BoundaryOrder {
        let (mut ascending, mut descending) = (true, true);
        let mut last: Option<(T, T)> = None;
        for (min, max) in pages.flatten() {
            if let Some((last_min, last_max)) = &last {
                ascending &= !gt(last_min, &min) && !gt(last_max, &max);
                descending &= !gt(&min, last_min) && !gt(&max, last_max);
            }
            last = Some((min, max));
        }

        match (ascending, descending) {
            (true, _) => BoundaryOrder::ASCENDING,
            (false, true) => BoundaryOrder::DESCENDING,
            (false, false) => BoundaryOrder::UNORDERED,
        }
    }

    let actual = index.get_boundary_order().unwrap();
    let unsigned = descr.sort_order() == SortOrder::UNSIGNED;
    let n = index.num_pages() as usize;
    macro_rules! pages {
        ($i:expr) => {
            (0..n).map(|p| $i.min_value(p).zip($i.max_value(p)))
        };
    }

    let expected = match index {
        ColumnIndexMetaData::BOOLEAN(i) => order(pages!(i), |a, b| a > b),
        ColumnIndexMetaData::INT32(i) if unsigned => {
            order(pages!(i), |a, b| **a as u32 > **b as u32)
        }
        ColumnIndexMetaData::INT32(i) => order(pages!(i), |a, b| a > b),
        ColumnIndexMetaData::INT64(i) if unsigned => {
            order(pages!(i), |a, b| **a as u64 > **b as u64)
        }
        ColumnIndexMetaData::INT64(i) => order(pages!(i), |a, b| a > b),
        ColumnIndexMetaData::FLOAT(i) => order(pages!(i), |a, b| a.total_cmp(b).is_gt()),
        ColumnIndexMetaData::DOUBLE(i) => order(pages!(i), |a, b| a.total_cmp(b).is_gt()),
        ColumnIndexMetaData::BYTE_ARRAY(i) => {
            assert!(
                descr.sort_order() != SortOrder::UNDEFINED,
                "unexpected column index on unordered BYTE_ARRAY {}",
                descr.path()
            );
            order(pages!(i), |a, b| a > b)
        }
        ColumnIndexMetaData::FIXED_LEN_BYTE_ARRAY(i) => {
            let Some(gt) = flba_index_order(descr) else {
                // Intervals have a column index only if all pages are null
                assert!((0..n).all(|p| index.is_null_page(p)));
                return;
            };

            order(pages!(i), |a, b| gt(a, b))
        }
        ColumnIndexMetaData::INT96(_) => panic!("this writer does not write INT96"),
    };

    assert_eq!(actual, expected, "boundary order of {}", descr.path());
}

/// The parts of the column chunk metadata both writers must agree on.
#[derive(Debug, PartialEq)]
pub struct ChunkSummary {
    pub num_values: i64,
    pub unencoded_byte_array_data_bytes: Option<i64>,
    pub statistics: Option<StatsSummary>,
    pub def_histogram: Option<Vec<i64>>,
    pub rep_histogram: Option<Vec<i64>>,
}

/// [`Statistics`] with min and max as bytes, so that NaN compares equal.
#[derive(Debug, PartialEq)]
pub struct StatsSummary {
    pub physical_type: parquet::basic::Type,
    pub min: Option<Vec<u8>>,
    pub max: Option<Vec<u8>>,
    pub null_count: Option<u64>,
    pub nan_count: Option<u64>,
    pub distinct_count: Option<u64>,
    pub deprecated: bool,
    pub backwards_compatible: bool,
    pub exact: (bool, bool),
}

impl From<&Statistics> for StatsSummary {
    fn from(s: &Statistics) -> Self {
        Self {
            physical_type: s.physical_type(),
            min: s.min_bytes_opt().map(<[u8]>::to_vec),
            max: s.max_bytes_opt().map(<[u8]>::to_vec),
            null_count: s.null_count_opt(),
            nan_count: s.nan_count_opt(),
            distinct_count: s.distinct_count_opt(),
            deprecated: s.is_min_max_deprecated(),
            backwards_compatible: s.is_min_max_backwards_compatible(),
            exact: (s.min_is_exact(), s.max_is_exact()),
        }
    }
}

pub fn summarize(metadata: &ParquetMetaData) -> Vec<(i64, Vec<ChunkSummary>)> {
    metadata
        .row_groups()
        .iter()
        .map(|rg| {
            let chunks = rg
                .columns()
                .iter()
                .map(|c| ChunkSummary {
                    num_values: c.num_values(),
                    unencoded_byte_array_data_bytes: c.unencoded_byte_array_data_bytes(),
                    statistics: c.statistics().map(StatsSummary::from),
                    def_histogram: c.definition_level_histogram().map(|h| h.values().to_vec()),
                    rep_histogram: c.repetition_level_histogram().map(|h| h.values().to_vec()),
                })
                .collect();

            (rg.num_rows(), chunks)
        })
        .collect()
}
