//! Reading nested columns (structs, lists, maps, at any depth) against the
//! arrow-rs reader: random files of the arrow-rs writer with nulls at every
//! level, read at several batch sizes, offsets and limits; files whose rows
//! span pages (built by hand: arrow-rs does not write them); and corrupted
//! files, which must fail without a panic, or with the error of leaves that
//! disagree.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use arrow_array::types::*;
use arrow_array::*;
use arrow_buffer::{NullBuffer, OffsetBuffer, ScalarBuffer};
use arrow_schema::{DataType, Field, FieldRef, Fields, Schema, SchemaRef, TimeUnit};
use bytes::Bytes;
use par1_arrow::reader::*;
use par1_format::metadata::{FileMetadata, encode_footer};
use par1_format::page_header::{DataPageV1Header, encode_data_page_v1_header};
use par1_format::types::{CompressionCodec, Encoding as PEncoding};
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::{ArrowReaderOptions, ParquetRecordBatchReaderBuilder};
use parquet::basic::{Compression, Encoding, ZstdLevel};
use parquet::column::reader::ColumnReader;
use parquet::data_type::ByteArray;
use parquet::file::properties::{WriterProperties, WriterVersion};
use parquet::file::reader::{FileReader, SerializedFileReader};
use rand::prelude::*;

fn field(name: &str, data_type: DataType, nullable: bool) -> FieldRef {
    Arc::new(Field::new(name, data_type, nullable))
}

fn list_of(data_type: DataType, nullable: bool) -> DataType {
    DataType::List(field("item", data_type, nullable))
}

fn struct_of(fields: Vec<FieldRef>) -> DataType {
    DataType::Struct(Fields::from(fields))
}

fn map_of(key: DataType, value: DataType, value_nullable: bool) -> DataType {
    let entries = struct_of(vec![
        field("key", key, false),
        field("value", value, value_nullable),
    ]);
    DataType::Map(field("entries", entries, false), false)
}

/// The shapes of the columns of the random files: each a type and whether
/// the column is nullable.
fn shapes() -> Vec<(DataType, bool)> {
    use DataType::*;
    let point = struct_of(vec![field("x", Int64, false), field("y", Utf8, true)]);
    vec![
        (
            struct_of(vec![field("a", Int32, true), field("b", Utf8, true)]),
            true,
        ),
        (list_of(Int32, true), true),
        (list_of(point.clone(), true), true),
        (
            struct_of(vec![
                field("l", list_of(Int32, true), true),
                field("s", struct_of(vec![field("z", Boolean, true)]), true),
            ]),
            true,
        ),
        (list_of(list_of(Int32, true), true), true),
        (map_of(Utf8, Int32, true), true),
        (map_of(Int32, list_of(Utf8, true), true), false),
        (LargeList(field("item", Utf8, true)), true),
        (
            struct_of(vec![
                field("a", Int32, false),
                field("b", list_of(Int64, false), false),
            ]),
            false,
        ),
        (list_of(point, false), false),
        (FixedSizeList(field("item", Float64, true), 3), true),
        (list_of(map_of(Utf8, Float64, true), true), true),
        (
            struct_of(vec![field(
                "l",
                list_of(
                    struct_of(vec![field("m", list_of(Int32, true), true)]),
                    true,
                ),
                true,
            )]),
            true,
        ),
        (
            list_of(
                struct_of(vec![
                    field("d", Decimal128(12, 2), true),
                    field("f", FixedSizeBinary(4), true),
                    field("t", Timestamp(TimeUnit::Microsecond, None), true),
                ]),
                true,
            ),
            true,
        ),
        (
            struct_of(vec![field("v", Utf8View, true), field("n", Int16, true)]),
            true,
        ),
        // Required nodes under optional ones: their slots under a null
        // ancestor
        (
            struct_of(vec![field(
                "r",
                struct_of(vec![field("x", Int32, false), field("y", Utf8, true)]),
                false,
            )]),
            true,
        ),
        (
            list_of(
                struct_of(vec![
                    field("x", Int64, false),
                    field("l", list_of(Int32, false), false),
                ]),
                true,
            ),
            true,
        ),
        (
            struct_of(vec![
                field("l", list_of(Utf8, false), false),
                field("m", map_of(Int32, Int32, false), false),
            ]),
            true,
        ),
        (FixedSizeList(field("item", Int32, false), 2), true),
        (
            map_of(
                Utf8,
                struct_of(vec![
                    field("a", Int32, true),
                    field("b", list_of(Utf8, true), true),
                    field("c", struct_of(vec![field("d", Int64, false)]), true),
                ]),
                true,
            ),
            true,
        ),
    ]
}

/// A validity of `len` slots, null with probability `p`; `None` if not
/// `nullable`.
fn validity(rng: &mut StdRng, len: usize, nullable: bool, p: f64) -> Option<NullBuffer> {
    nullable.then(|| {
        (0..len)
            .map(|_| !rng.random_bool(p))
            .collect::<NullBuffer>()
    })
}

/// Offsets of `len` lists of 0 to 3 elements, the null ones empty.
fn offsets(rng: &mut StdRng, nulls: Option<&NullBuffer>, len: usize) -> Vec<i32> {
    let mut out = vec![0];
    for i in 0..len {
        let n = match nulls.is_some_and(|n| n.is_null(i)) {
            true => 0,
            false => rng.random_range(0..4),
        };
        out.push(out[i] + n);
    }
    out
}

/// A random array of `data_type` and `len` slots, with nulls (probability
/// `p`) at every nullable level.
fn array(rng: &mut StdRng, data_type: &DataType, len: usize, nullable: bool, p: f64) -> ArrayRef {
    use DataType as D;
    let nulls = validity(rng, len, nullable, p);
    let distinct = *[3, 1000].choose(rng).unwrap();
    macro_rules! prim {
        ($t:ty, $f:expr) => {{
            let f = $f;
            let values: Vec<_> = (0..len).map(|_| f(rng.random_range(0..distinct))).collect();
            Arc::new(
                PrimitiveArray::<$t>::try_new(values.into(), nulls)
                    .unwrap()
                    .with_data_type(data_type.clone()),
            ) as ArrayRef
        }};
    }
    match data_type {
        D::Int16 => prim!(Int16Type, |v: i64| v as i16),
        D::Int32 => prim!(Int32Type, |v: i64| v as i32 - 7),
        D::Int64 => prim!(Int64Type, |v: i64| v * 1_000_003),
        D::Float64 => prim!(Float64Type, |v: i64| v as f64 / 4.0),
        D::Decimal128(_, _) => prim!(Decimal128Type, |v: i64| i128::from(v) * 37),
        D::Timestamp(TimeUnit::Microsecond, _) => {
            prim!(TimestampMicrosecondType, |v: i64| v * 86_400_000)
        }
        D::Boolean => {
            let values: Vec<bool> = (0..len).map(|_| rng.random_bool(0.5)).collect();
            Arc::new(BooleanArray::new(values.into(), nulls))
        }
        D::Utf8 | D::Utf8View => {
            let values: Vec<Option<String>> = (0..len)
                .map(|i| {
                    let n = rng.random_range(0..distinct);
                    nulls
                        .as_ref()
                        .is_none_or(|v| v.is_valid(i))
                        .then(|| format!("value number {n}").repeat(n as usize % 3))
                })
                .collect();
            match data_type {
                D::Utf8 => Arc::new(StringArray::from(values)),
                _ => Arc::new(StringViewArray::from(values)),
            }
        }
        D::FixedSizeBinary(w) => {
            let values: Vec<Option<Vec<u8>>> = (0..len)
                .map(|i| {
                    nulls
                        .as_ref()
                        .is_none_or(|v| v.is_valid(i))
                        .then(|| (0..*w).map(|_| rng.random()).collect())
                })
                .collect();
            Arc::new(
                FixedSizeBinaryArray::try_from_sparse_iter_with_size(values.into_iter(), *w)
                    .unwrap(),
            )
        }
        D::Struct(fields) => {
            let children = fields
                .iter()
                .map(|f| array(rng, f.data_type(), len, f.is_nullable(), p))
                .collect();
            Arc::new(StructArray::try_new(fields.clone(), children, nulls).unwrap())
        }
        D::List(f) | D::LargeList(f) => {
            let offsets = offsets(rng, nulls.as_ref(), len);
            let total = *offsets.last().unwrap() as usize;
            let values = array(rng, f.data_type(), total, f.is_nullable(), p);
            match data_type {
                D::List(_) => Arc::new(
                    ListArray::try_new(f.clone(), OffsetBuffer::new(offsets.into()), values, nulls)
                        .unwrap(),
                ),
                _ => {
                    let wide: Vec<i64> = offsets.iter().map(|&o| i64::from(o)).collect();
                    Arc::new(
                        LargeListArray::try_new(
                            f.clone(),
                            OffsetBuffer::new(wide.into()),
                            values,
                            nulls,
                        )
                        .unwrap(),
                    )
                }
            }
        }
        D::FixedSizeList(f, size) => {
            let values = array(rng, f.data_type(), len * *size as usize, f.is_nullable(), p);
            Arc::new(FixedSizeListArray::try_new(f.clone(), *size, values, nulls).unwrap())
        }
        D::Map(entries, sorted) => {
            let D::Struct(kv) = entries.data_type() else {
                unreachable!()
            };
            let offsets = offsets(rng, nulls.as_ref(), len);
            let total = *offsets.last().unwrap() as usize;
            let keys = array(rng, kv[0].data_type(), total, false, p);
            let values = array(rng, kv[1].data_type(), total, kv[1].is_nullable(), p);
            let entries_array = StructArray::try_new(kv.clone(), vec![keys, values], None).unwrap();
            Arc::new(
                MapArray::try_new(
                    entries.clone(),
                    OffsetBuffer::new(ScalarBuffer::from(offsets)),
                    entries_array,
                    nulls,
                    *sorted,
                )
                .unwrap(),
            )
        }
        other => panic!("no generator for {other}"),
    }
}

/// A random batch of 1 to 4 nested columns and maybe a flat one.
fn random_batch(rng: &mut StdRng, rows: usize) -> RecordBatch {
    let shapes = shapes();
    let mut fields = Vec::new();
    let mut arrays = Vec::new();
    let p = *[0.0, 0.1, 0.4, 1.0].choose(rng).unwrap();
    for c in 0..rng.random_range(1..=4) {
        let (data_type, nullable) = shapes.choose(rng).unwrap().clone();
        arrays.push(array(rng, &data_type, rows, nullable, p));
        fields.push(Field::new(format!("c{c}"), data_type, nullable));
    }
    if rng.random_bool(0.3) {
        arrays.push(array(rng, &DataType::Int32, rows, true, p));
        fields.push(Field::new("flat", DataType::Int32, true));
    }
    RecordBatch::try_new(Arc::new(Schema::new(fields)), arrays).unwrap()
}

/// Writer settings, chosen at random.
#[derive(Debug, Clone)]
struct Settings {
    v2: bool,
    dictionary: bool,
    data_page_size: usize,
    page_rows: usize,
    row_group_rows: usize,
    zstd: bool,
    /// Each leaf in a DELTA encoding or BYTE_STREAM_SPLIT that its physical
    /// type allows, chosen at random, or PLAIN; with a dictionary (whose
    /// fallback it is) if `dictionary`, for some leaves.
    other_encodings: bool,
}

impl Settings {
    fn random(rng: &mut StdRng) -> Self {
        Self {
            v2: rng.random_bool(0.5),
            dictionary: rng.random_bool(0.5),
            data_page_size: *[64, 300, 4096, 1 << 20].choose(rng).unwrap(),
            page_rows: *[2, 7, 50, 20_000].choose(rng).unwrap(),
            row_group_rows: *[13, 300, 1 << 20].choose(rng).unwrap(),
            zstd: rng.random_bool(0.3),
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

/// `batch` written by the arrow-rs writer with `s`, in slices of random
/// lengths.
fn write_arrow_rs(batch: &RecordBatch, s: &Settings, rng: &mut StdRng) -> Bytes {
    let mut props = WriterProperties::builder()
        .set_writer_version(match s.v2 {
            true => WriterVersion::PARQUET_2_0,
            false => WriterVersion::PARQUET_1_0,
        })
        .set_dictionary_enabled(s.dictionary)
        .set_dictionary_page_size_limit(256)
        .set_data_page_size_limit(s.data_page_size)
        .set_data_page_row_count_limit(s.page_rows)
        .set_write_batch_size(*[3, 64, 1024].choose(rng).unwrap())
        .set_max_row_group_row_count(Some(s.row_group_rows))
        .set_compression(match s.zstd {
            true => Compression::ZSTD(ZstdLevel::default()),
            false => Compression::UNCOMPRESSED,
        })
        .set_encoding(Encoding::PLAIN);
    if s.other_encodings {
        let descriptor = parquet::arrow::ArrowSchemaConverter::new()
            .convert(&batch.schema())
            .unwrap();
        for leaf in descriptor.columns() {
            let others = other_encodings(leaf.physical_type());
            let encoding = match rng.random_bool(0.9) {
                true => others.choose(rng).copied().unwrap_or(Encoding::PLAIN),
                false => Encoding::PLAIN,
            };
            let dictionary = s.dictionary && rng.random_bool(0.3);
            props = props
                .set_column_encoding(leaf.path().clone(), encoding)
                .set_column_dictionary_enabled(leaf.path().clone(), dictionary);
        }
    }
    let props = props.build();
    let mut out = Vec::new();
    let mut writer =
        parquet::arrow::ArrowWriter::try_new(&mut out, batch.schema(), Some(props)).unwrap();
    let mut at = 0;
    while at < batch.num_rows() {
        let n = rng.random_range(1..=batch.num_rows() - at);
        writer.write(&batch.slice(at, n)).unwrap();
        at += n;
    }
    writer.close().unwrap();
    Bytes::from(out)
}

/// The settings of one read, given to both readers.
#[derive(Debug, Clone)]
struct Read {
    batch_size: usize,
    roots: Option<Vec<usize>>,
    /// Leaves to project, as par1 resolves them (a map keeps its key),
    /// which arrow-rs is given resolved.
    leaves: Option<Vec<usize>>,
    offset: Option<usize>,
    limit: Option<usize>,
    /// A schema to read the file as, the same for both readers.
    schema: Option<SchemaRef>,
}

impl Read {
    fn all(batch_size: usize) -> Self {
        Self {
            batch_size,
            roots: None,
            leaves: None,
            offset: None,
            limit: None,
            schema: None,
        }
    }

    fn random(rng: &mut StdRng, file: &Bytes, fields: usize, rows: usize) -> Self {
        let roots = rng
            .random_bool(0.3)
            .then(|| {
                (0..fields)
                    .filter(|_| rng.random_bool(0.6))
                    .collect::<Vec<_>>()
            })
            .filter(|roots| !roots.is_empty());
        let leaves = match roots {
            Some(_) => None,
            None => random_leaves(rng, file, 0.3),
        };
        let mut pick = |p| rng.random_bool(p).then(|| rng.random_range(0..=rows + 3));
        let (offset, limit) = (pick(0.5), pick(0.4));
        Self {
            batch_size: *[1, 2, 7, 64, 333, 8192].choose(rng).unwrap(),
            roots,
            leaves,
            offset,
            limit,
            schema: None,
        }
    }
}

/// With probability `p`, some leaves of `file`, each with probability one
/// half, resolved as par1 projects them.
fn random_leaves(rng: &mut StdRng, file: &Bytes, p: f64) -> Option<Vec<usize>> {
    if !rng.random_bool(p) {
        return None;
    }
    let metadata = ParquetFile::open(file, OpenOptions::default()).unwrap();
    let mapping = metadata.leaf_mapping();
    let all = mapping.resolve_columns(&Columns::All).unwrap();
    let picked: Vec<usize> = all.into_iter().filter(|_| rng.random_bool(0.5)).collect();
    if picked.is_empty() {
        return None;
    }
    Some(mapping.resolve_columns(&Columns::leaves(picked)).unwrap())
}

fn theirs(file: &Bytes, read: &Read) -> Vec<RecordBatch> {
    let mut options = ArrowReaderOptions::new();
    if let Some(schema) = &read.schema {
        options = options.with_schema(Arc::clone(schema));
    }
    let mut builder = ParquetRecordBatchReaderBuilder::try_new_with_options(file.clone(), options)
        .unwrap()
        .with_batch_size(read.batch_size);
    if let Some(roots) = &read.roots {
        let mask = ProjectionMask::roots(builder.parquet_schema(), roots.iter().copied());
        builder = builder.with_projection(mask);
    }
    if let Some(leaves) = &read.leaves {
        let mask = ProjectionMask::leaves(builder.parquet_schema(), leaves.iter().copied());
        builder = builder.with_projection(mask);
    }
    if let Some(offset) = read.offset {
        builder = builder.with_offset(offset);
    }
    if let Some(limit) = read.limit {
        builder = builder.with_limit(limit);
    }
    builder.build().unwrap().map(Result::unwrap).collect()
}

fn ours(file: &Bytes, read: &Read) -> Result<Vec<RecordBatch>> {
    let mut metadata = ParquetFile::open(file, OpenOptions::default())?;
    if let Some(schema) = &read.schema {
        metadata = metadata.with_requested_schema(Arc::clone(schema))?;
    }
    let mut options = ScanOptions::new().with_batch_size(read.batch_size);
    if let Some(roots) = &read.roots {
        options = options.with_columns(Columns::roots(roots.iter().copied()));
    }
    if let Some(leaves) = &read.leaves {
        options = options.with_columns(Columns::leaves(leaves.iter().copied()));
    }
    if let Some(offset) = read.offset {
        options = options.with_offset(offset);
    }
    if let Some(limit) = read.limit {
        options = options.with_limit(limit);
    }
    metadata.scan(options)?.into_reader(file.clone()).collect()
}

/// Asserts that the two sequences of batches hold the same rows, whatever
/// their batch boundaries.
fn assert_same_rows(ours: &[RecordBatch], theirs: &[RecordBatch], context: &dyn std::fmt::Debug) {
    let count = |b: &[RecordBatch]| b.iter().map(RecordBatch::num_rows).sum::<usize>();
    assert_eq!(count(ours), count(theirs), "row counts: {context:?}");
    let (mut i, mut at_i, mut j, mut at_j) = (0, 0, 0, 0);
    while i < ours.len() && j < theirs.len() {
        let (a, b) = (&ours[i], &theirs[j]);
        assert_eq!(a.schema().fields(), b.schema().fields(), "{context:?}");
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

fn compare(file: &Bytes, read: &Read, context: &dyn std::fmt::Debug) {
    let theirs = theirs(file, read);
    let ours = ours(file, read).unwrap_or_else(|e| panic!("{e}: {read:?} {context:?}"));
    for batch in &ours {
        assert!(batch.num_rows() > 0 && batch.num_rows() <= read.batch_size);
    }
    assert_same_rows(&ours, &theirs, &(read, context));
}

#[test]
fn random_nested_files_match_arrow_rs() {
    let mut rng = StdRng::seed_from_u64(0x5eed_0101);
    for case in 0..80 {
        let rows = *[0, 1, 17, 300, 1500].choose(&mut rng).unwrap();
        let batch = random_batch(&mut rng, rows);
        let settings = Settings::random(&mut rng);
        let file = write_arrow_rs(&batch, &settings, &mut rng);
        let context = (case, &settings, batch.schema());
        compare(
            &file,
            &Read::all(*[1, 5, 1024].choose(&mut rng).unwrap()),
            &context,
        );
        for _ in 0..3 {
            let read = Read::random(&mut rng, &file, batch.num_columns(), rows);
            compare(&file, &read, &context);
        }
    }
}

/// The type `data_type` with its lists as list views (or large ones).
fn as_views(data_type: &DataType, large: bool) -> DataType {
    use DataType as D;
    let f = |f: &FieldRef| field(f.name(), as_views(f.data_type(), large), f.is_nullable());
    match data_type {
        D::List(e) | D::LargeList(e) => match large {
            true => D::LargeListView(f(e)),
            false => D::ListView(f(e)),
        },
        D::Struct(fields) => D::Struct(fields.iter().map(f).collect()),
        D::Map(entries, sorted) => D::Map(f(entries), *sorted),
        other => other.clone(),
    }
}

#[test]
fn delta_and_split_leaves_match_arrow_rs() {
    let mut rng = StdRng::seed_from_u64(0x5eed_0103);
    let mut seen = std::collections::BTreeSet::new();
    for case in 0..60 {
        let rows = *[1, 17, 300, 1500].choose(&mut rng).unwrap();
        let batch = random_batch(&mut rng, rows);
        let settings = Settings {
            other_encodings: true,
            ..Settings::random(&mut rng)
        };
        let file = write_arrow_rs(&batch, &settings, &mut rng);
        let metadata = ParquetFile::open(&file, OpenOptions::default()).unwrap();
        let footer = metadata.footer().materialize().unwrap();
        for rg in footer.row_groups() {
            for c in rg.chunks() {
                seen.extend(c.encodings().map(|e| e.to_string()));
            }
        }
        let context = (case, &settings, batch.schema());
        compare(
            &file,
            &Read::all(*[1, 5, 1024].choose(&mut rng).unwrap()),
            &context,
        );
        for _ in 0..3 {
            let read = Read::random(&mut rng, &file, batch.num_columns(), rows);
            compare(&file, &read, &context);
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
fn list_views_and_large_lists_match_arrow_rs() {
    let mut rng = StdRng::seed_from_u64(0x5eed_0102);
    let shapes = shapes();
    for case in 0..12 {
        let rows = *[1, 40, 700].choose(&mut rng).unwrap();
        let (data_type, nullable) = shapes[[1, 2, 4, 7, 3][case % 5]].clone();
        let column = array(&mut rng, &data_type, rows, nullable, 0.2);
        let batch = RecordBatch::try_from_iter_with_nullable([("c", column, nullable)]).unwrap();
        let settings = Settings::random(&mut rng);
        let file = write_arrow_rs(&batch, &settings, &mut rng);
        let large = rng.random_bool(0.5);
        let target = match rng.random_bool(0.5) {
            true => as_views(&data_type, large),
            false => match &data_type {
                DataType::List(e) => DataType::LargeList(e.clone()),
                other => as_views(other, large),
            },
        };
        let schema = Arc::new(Schema::new(vec![Field::new("c", target, nullable)]));
        for batch_size in [1, 9, 4096] {
            let read = Read {
                schema: Some(Arc::clone(&schema)),
                offset: rng.random_bool(0.5).then(|| rng.random_range(0..rows)),
                ..Read::all(batch_size)
            };
            compare(&file, &read, &(case, &settings, &schema));
        }
    }
}

/// The type `data_type` with its leaves (but map keys) as dictionaries of
/// the types arrow-rs reads as dictionaries: integers, floats, timestamps
/// and byte arrays.
fn as_dictionaries(data_type: &DataType) -> DataType {
    use DataType as D;
    let f = |f: &FieldRef| field(f.name(), as_dictionaries(f.data_type()), f.is_nullable());
    let dict = |k: DataType| D::Dictionary(Box::new(k), Box::new(data_type.clone()));
    match data_type {
        D::List(e) => D::List(f(e)),
        D::LargeList(e) => D::LargeList(f(e)),
        D::FixedSizeList(e, size) => D::FixedSizeList(f(e), *size),
        D::Struct(fields) => D::Struct(fields.iter().map(f).collect()),
        D::Map(entries, sorted) => {
            let D::Struct(kv) = entries.data_type() else {
                unreachable!()
            };
            let kv = struct_of(vec![Arc::clone(&kv[0]), f(&kv[1])]);
            D::Map(field(entries.name(), kv, false), *sorted)
        }
        D::Utf8 => dict(D::Int32),
        D::Utf8View => dict(D::UInt16),
        D::FixedSizeBinary(_) => dict(D::Int64),
        D::Int16 | D::Int32 => dict(D::UInt16),
        D::Int64 | D::Timestamp(_, _) => dict(D::Int16),
        D::Float64 => dict(D::UInt32),
        other => other.clone(),
    }
}

#[test]
fn dictionary_leaves_match_arrow_rs() {
    let mut rng = StdRng::seed_from_u64(0x5eed_0104);
    for case in 0..40 {
        let rows = *[1, 17, 300, 1500].choose(&mut rng).unwrap();
        let batch = random_batch(&mut rng, rows);
        let settings = Settings {
            other_encodings: rng.random_bool(0.5),
            ..Settings::random(&mut rng)
        };
        let file = write_arrow_rs(&batch, &settings, &mut rng);
        let fields: Vec<Field> = batch
            .schema()
            .fields()
            .iter()
            .map(|f| Field::new(f.name(), as_dictionaries(f.data_type()), f.is_nullable()))
            .collect();
        let schema = Arc::new(Schema::new(fields));
        let context = (case, &settings, &schema);
        for _ in 0..3 {
            let read = Read {
                schema: Some(Arc::clone(&schema)),
                ..Read::random(&mut rng, &file, batch.num_columns(), rows)
            };
            compare(&file, &read, &context);
        }
    }
}

/// Strings of nested leaves that change from dictionary-encoded pages to
/// PLAIN (DELTA_BYTE_ARRAY in v2) ones within a batch, with null lists, empty lists, null elements
/// and a required leaf under null structs: read as dictionaries, the batch
/// interns the entries the keys select with the values after them, and
/// holds the values arrow-rs reads.
#[test]
fn dictionary_leaves_falling_back_within_a_batch_match_arrow_rs() {
    let mut rng = StdRng::seed_from_u64(0x5eed_0105);
    let rows = 600;
    // The first rows of few values (the dictionary), the others distinct
    let value = |rng: &mut StdRng, row: usize| match row < 150 {
        true => format!("few {}", rng.random_range(0..5)),
        false => format!("distinct {row} {}", rng.random_range(0..1000)),
    };
    let (mut offsets, mut list_valid, mut strings) = (vec![0i32], Vec::new(), Vec::new());
    let mut struct_valid = Vec::new();
    let mut required = Vec::new();
    for row in 0..rows {
        let valid = rng.random_bool(0.85);
        let n = match valid {
            true => rng.random_range(0..4),
            false => 0,
        };
        for _ in 0..n {
            strings.push(rng.random_bool(0.8).then(|| value(&mut rng, row)));
            let s = rng.random_bool(0.8);
            struct_valid.push(s);
            required.push(match s {
                true => value(&mut rng, row),
                false => String::new(),
            });
        }
        list_valid.push(valid);
        offsets.push(strings.len() as i32);
    }
    let offsets = OffsetBuffer::new(ScalarBuffer::from(offsets));
    let lists = Some(NullBuffer::from(list_valid));
    let item = field("item", DataType::Utf8, true);
    let a = ListArray::new(
        item,
        offsets.clone(),
        Arc::new(StringArray::from(strings)),
        lists.clone(),
    );
    let v = field("v", DataType::Utf8, false);
    let structs = StructArray::new(
        Fields::from(vec![v]),
        vec![Arc::new(StringArray::from(required))],
        Some(NullBuffer::from(struct_valid)),
    );
    let element = field("item", structs.data_type().clone(), true);
    let b = ListArray::new(element, offsets, Arc::new(structs), lists);
    let batch = RecordBatch::try_from_iter([
        ("a", Arc::new(a) as ArrayRef),
        ("b", Arc::new(b) as ArrayRef),
    ])
    .unwrap();

    for v2 in [false, true] {
        let props = WriterProperties::builder()
            .set_writer_version(match v2 {
                true => WriterVersion::PARQUET_2_0,
                false => WriterVersion::PARQUET_1_0,
            })
            .set_dictionary_page_size_limit(512)
            .set_data_page_row_count_limit(40)
            .set_write_batch_size(16)
            .build();
        let mut out = Vec::new();
        let mut writer =
            parquet::arrow::ArrowWriter::try_new(&mut out, batch.schema(), Some(props)).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        let file = Bytes::from(out);

        // Each leaf has pages of both kinds
        let reader = SerializedFileReader::new(file.clone()).unwrap();
        let rg = reader.get_row_group(0).unwrap();
        for leaf in 0..2 {
            let encodings: Vec<Encoding> = rg
                .get_column_page_reader(leaf)
                .unwrap()
                .map(Result::unwrap)
                .filter(|p| !matches!(p, parquet::column::page::Page::DictionaryPage { .. }))
                .map(|p| p.encoding())
                .collect();
            assert!(
                encodings.contains(&Encoding::RLE_DICTIONARY),
                "{encodings:?}"
            );
            let fallback = match v2 {
                true => Encoding::DELTA_BYTE_ARRAY,
                false => Encoding::PLAIN,
            };
            assert!(encodings.contains(&fallback), "{encodings:?}");
        }

        for key in [DataType::Int32, DataType::Int16, DataType::UInt64] {
            let dict = DataType::Dictionary(Box::new(key.clone()), Box::new(DataType::Utf8));
            let a = list_of(dict.clone(), true);
            let b = list_of(struct_of(vec![field("v", dict, false)]), true);
            let schema = Arc::new(Schema::new(vec![
                Field::new("a", a, true),
                Field::new("b", b, true),
            ]));
            for batch_size in [1, 7, 64, 8192] {
                let read = Read {
                    schema: Some(Arc::clone(&schema)),
                    ..Read::all(batch_size)
                };
                compare(&file, &read, &(v2, &key));
            }
        }
    }
}

/// `a`, of binaries in lists and structs, with its binaries as the strings
/// of `target` (`Utf8` or `Utf8View` for each), invalid UTF-8 replaced as
/// `String::from_utf8_lossy` does.
fn lossy_strings(a: &ArrayRef, target: &DataType) -> ArrayRef {
    use arrow_array::cast::AsArray;
    match (a.data_type(), target) {
        (DataType::Binary, _) => {
            let strings = a
                .as_binary::<i32>()
                .iter()
                .map(|v| v.map(|v| String::from_utf8_lossy(v).into_owned()));
            match target {
                DataType::Utf8View => Arc::new(strings.collect::<StringViewArray>()),
                _ => Arc::new(strings.collect::<StringArray>()),
            }
        }
        (DataType::List(_), DataType::List(f)) => {
            let l = a.as_list::<i32>();
            let values = lossy_strings(l.values(), f.data_type());
            Arc::new(
                ListArray::try_new(f.clone(), l.offsets().clone(), values, l.nulls().cloned())
                    .unwrap(),
            )
        }
        (DataType::Struct(_), DataType::Struct(fields)) => {
            let s = a.as_struct();
            let children = s
                .columns()
                .iter()
                .zip(fields)
                .map(|(c, f)| lossy_strings(c, f.data_type()))
                .collect();
            Arc::new(StructArray::try_new(fields.clone(), children, s.nulls().cloned()).unwrap())
        }
        _ => Arc::clone(a),
    }
}

#[test]
fn invalid_utf8_of_leaves_is_replaced() {
    let mut rng = StdRng::seed_from_u64(0x5eed_0105);
    let pieces: [&[u8]; 6] = [
        b"ok",
        b"\xFF",
        b"\xE6\xBC",
        "漢字".as_bytes(),
        b"\x80abc",
        b"a value of some length",
    ];
    let blob = |rng: &mut StdRng| -> Vec<u8> {
        (0..rng.random_range(0..4))
            .flat_map(|_| pieces.choose(rng).unwrap().to_vec())
            .collect()
    };
    for case in 0..12 {
        let rows = *[1, 50, 700].choose(&mut rng).unwrap();
        let mut offsets = vec![0i32];
        let mut items = Vec::new();
        let mut valid = Vec::new();
        for _ in 0..rows {
            let n = rng.random_range(0..4);
            for _ in 0..n {
                items.push(rng.random_bool(0.9).then(|| blob(&mut rng)));
            }
            offsets.push(items.len() as i32);
            valid.push(rng.random_bool(0.9));
        }
        let values: ArrayRef = Arc::new(BinaryArray::from_iter(items));
        let list = ListArray::try_new(
            field("item", DataType::Binary, true),
            OffsetBuffer::new(offsets.into()),
            values,
            Some(NullBuffer::from(valid)),
        )
        .unwrap();
        let flat: ArrayRef = Arc::new(BinaryArray::from_iter(
            (0..rows).map(|_| Some(blob(&mut rng))),
        ));
        let s = StructArray::try_new(
            vec![field("b", DataType::Binary, true)].into(),
            vec![flat],
            None,
        )
        .unwrap();
        let batch = RecordBatch::try_from_iter([
            ("l", Arc::new(list) as ArrayRef),
            ("s", Arc::new(s) as ArrayRef),
        ])
        .unwrap();
        let settings = Settings {
            other_encodings: rng.random_bool(0.5),
            ..Settings::random(&mut rng)
        };
        let file = write_arrow_rs(&batch, &settings, &mut rng);
        let string = [DataType::Utf8, DataType::Utf8View][case % 2].clone();
        let schema = Arc::new(Schema::new(vec![
            Field::new("l", list_of(string.clone(), true), true),
            Field::new("s", struct_of(vec![field("b", string, true)]), true),
        ]));
        let config =
            OpenOptions::new().with_schema(SchemaOptions::new().with_utf8_mode(Utf8Mode::Replace));
        let metadata = ParquetFile::open(&file, config)
            .unwrap()
            .with_requested_schema(Arc::clone(&schema))
            .unwrap();
        let want: Vec<RecordBatch> = ours(&file, &Read::all(100_000))
            .unwrap()
            .iter()
            .map(|b| {
                let columns = b
                    .columns()
                    .iter()
                    .zip(schema.fields())
                    .map(|(c, f)| lossy_strings(c, f.data_type()))
                    .collect();
                RecordBatch::try_new(Arc::clone(&schema), columns).unwrap()
            })
            .collect();
        for batch_size in [1, 7, 4096] {
            let got: Vec<RecordBatch> = metadata
                .scan(ScanOptions::new().with_batch_size(batch_size))
                .unwrap()
                .into_reader(file.clone())
                .collect::<Result<_>>()
                .unwrap();
            assert_same_rows(&got, &want, &(case, batch_size));
        }
    }
}

/// The levels and values of one column chunk, read by the arrow-rs column
/// reader.
struct ChunkLevels {
    def: Vec<i16>,
    rep: Vec<i16>,
    /// The PLAIN encoding of the values, one entry per value; for booleans
    /// (`bits`), 0 or 1.
    values: Vec<Vec<u8>>,
    bits: bool,
}

fn chunk_levels(file: &Bytes, row_group: usize, column: usize) -> ChunkLevels {
    let reader = SerializedFileReader::new(file.clone()).unwrap();
    let rg = reader.get_row_group(row_group).unwrap();
    let (mut def, mut rep) = (Vec::new(), Vec::new());
    let max = usize::MAX >> 1;
    let mut bits = false;
    let values: Vec<Vec<u8>> = match rg.get_column_reader(column).unwrap() {
        ColumnReader::Int32ColumnReader(mut r) => {
            let mut v: Vec<i32> = Vec::new();
            while r
                .read_records(max, Some(&mut def), Some(&mut rep), &mut v)
                .unwrap()
                .0
                > 0
            {}
            v.iter().map(|x| x.to_le_bytes().to_vec()).collect()
        }
        ColumnReader::Int64ColumnReader(mut r) => {
            let mut v: Vec<i64> = Vec::new();
            while r
                .read_records(max, Some(&mut def), Some(&mut rep), &mut v)
                .unwrap()
                .0
                > 0
            {}
            v.iter().map(|x| x.to_le_bytes().to_vec()).collect()
        }
        ColumnReader::ByteArrayColumnReader(mut r) => {
            let mut v: Vec<ByteArray> = Vec::new();
            while r
                .read_records(max, Some(&mut def), Some(&mut rep), &mut v)
                .unwrap()
                .0
                > 0
            {}
            v.iter()
                .map(|x| {
                    let mut out = (x.len() as u32).to_le_bytes().to_vec();
                    out.extend_from_slice(x.data());
                    out
                })
                .collect()
        }
        ColumnReader::FloatColumnReader(mut r) => {
            let mut v: Vec<f32> = Vec::new();
            while r
                .read_records(max, Some(&mut def), Some(&mut rep), &mut v)
                .unwrap()
                .0
                > 0
            {}
            v.iter().map(|x| x.to_le_bytes().to_vec()).collect()
        }
        ColumnReader::DoubleColumnReader(mut r) => {
            let mut v: Vec<f64> = Vec::new();
            while r
                .read_records(max, Some(&mut def), Some(&mut rep), &mut v)
                .unwrap()
                .0
                > 0
            {}
            v.iter().map(|x| x.to_le_bytes().to_vec()).collect()
        }
        ColumnReader::FixedLenByteArrayColumnReader(mut r) => {
            let mut v = Vec::new();
            while r
                .read_records(max, Some(&mut def), Some(&mut rep), &mut v)
                .unwrap()
                .0
                > 0
            {}
            v.iter().map(|x| x.data().to_vec()).collect()
        }
        ColumnReader::BoolColumnReader(mut r) => {
            let mut v: Vec<bool> = Vec::new();
            while r
                .read_records(max, Some(&mut def), Some(&mut rep), &mut v)
                .unwrap()
                .0
                > 0
            {}
            bits = true;
            v.iter().map(|&x| vec![u8::from(x)]).collect()
        }
        ColumnReader::Int96ColumnReader(_) => panic!("no PLAIN encoder for INT96"),
    };
    ChunkLevels {
        def,
        rep,
        values,
        bits,
    }
}

/// Levels as RLE / bit-packed hybrid runs behind their 4-byte length.
fn v1_levels(levels: &[i16], max: i16, out: &mut Vec<u8>) {
    if max == 0 {
        return;
    }
    let bits = (16 - max.leading_zeros()) as u8;
    let levels: Vec<u8> = levels.iter().map(|&l| l as u8).collect();
    let mut runs = Vec::new();
    par1_kernel::rle::encode_levels(&levels, bits, &mut runs).unwrap();
    out.extend_from_slice(&(runs.len() as u32).to_le_bytes());
    out.extend_from_slice(&runs);
}

/// `file` with the chunks of every row group rewritten as uncompressed
/// Data Pages v1 of PLAIN values cut at random levels, not at row starts,
/// and every page of `max_levels` levels at most; and the number of pages
/// that start inside a row.
fn repaged(file: &Bytes, rng: &mut StdRng, max_levels: usize) -> (Bytes, usize) {
    let meta = ParquetFile::open(file, OpenOptions::default()).unwrap();
    let parquet = meta.footer().materialize().unwrap();
    let schema = parquet.schema();
    let mut out = b"PAR1".to_vec();
    let mut row_groups = parquet.row_groups().to_vec();
    let mut cut_mid_row = 0;
    for (g, rg) in row_groups.iter_mut().enumerate() {
        for c in 0..rg.num_columns() {
            let descr = schema.column(c);
            let levels = chunk_levels(file, g, c);
            let (max_def, max_rep) = (descr.max_def_level(), descr.max_rep_level());
            let n = levels
                .def
                .len()
                .max(levels.rep.len())
                .max(levels.values.len());
            let start = out.len();
            let (mut at, mut value) = (0, 0);
            while at < n {
                let k = rng.random_range(1..=max_levels).min(n - at);
                cut_mid_row += usize::from(levels.rep.get(at).is_some_and(|&r| r > 0));
                let mut body = Vec::new();
                if max_rep > 0 {
                    v1_levels(&levels.rep[at..at + k], max_rep, &mut body);
                }
                let values = match max_def {
                    0 => k,
                    _ => {
                        let def = &levels.def[at..at + k];
                        v1_levels(def, max_def, &mut body);
                        def.iter().filter(|&&d| d == max_def).count()
                    }
                };
                let page_values = &levels.values[value..value + values];
                match levels.bits {
                    false => page_values.iter().for_each(|v| body.extend_from_slice(v)),
                    true => {
                        for byte in page_values.chunks(8) {
                            let b = byte.iter().enumerate().map(|(i, v)| v[0] << i).sum::<u8>();
                            body.push(b);
                        }
                    }
                }
                encode_data_page_v1_header(
                    &mut out,
                    &DataPageV1Header {
                        uncompressed_size: body.len(),
                        compressed_size: body.len(),
                        crc: None,
                        num_values: k as u32,
                        encoding: PEncoding::PLAIN,
                        def_level_encoding: PEncoding::RLE,
                        rep_level_encoding: PEncoding::RLE,
                        statistics: None,
                    },
                )
                .unwrap();
                out.extend_from_slice(&body);
                at += k;
                value += values;
            }
            let len = (out.len() - start) as i64;
            let mut chunk = rg.column_mut(c);
            chunk.set_compression(CompressionCodec::UNCOMPRESSED);
            chunk.set_data_page_offset(start as i64);
            chunk.set_dictionary_page_offset(None);
            chunk.set_index_page_offset(None);
            chunk.set_total_compressed_size(len);
            chunk.set_total_uncompressed_size(len);
            chunk.set_encoding_stats(None);
            chunk.set_bloom_filter_offset(None);
            chunk.set_bloom_filter_length(None);
            chunk.set_offset_index_offset(None);
            chunk.set_offset_index_length(None);
            chunk.set_column_index_offset(None);
            chunk.set_column_index_length(None);
        }
    }
    encode_footer(
        &mut out,
        parquet.properties(),
        parquet.schema(),
        &row_groups,
        true,
    )
    .unwrap();
    (Bytes::from(out), cut_mid_row)
}

#[test]
fn rows_spanning_pages_match_arrow_rs() {
    use DataType::*;
    let mut rng = StdRng::seed_from_u64(0x5eed_0103);
    let mut mid_row = 0;
    // Columns of INT32, INT64 and BYTE_ARRAY leaves only
    let shapes = [
        list_of(
            struct_of(vec![field("a", Int32, true), field("b", Utf8, true)]),
            true,
        ),
        list_of(list_of(Int64, true), true),
        map_of(Utf8, Int32, true),
        struct_of(vec![
            field("l", list_of(Int32, false), true),
            field("x", Int64, true),
        ]),
        list_of(Utf8, false),
    ];
    for case in 0..10 {
        let rows = *[1, 30, 400].choose(&mut rng).unwrap();
        let mut fields = Vec::new();
        let mut arrays = Vec::new();
        for (c, data_type) in shapes.iter().enumerate() {
            arrays.push(array(&mut rng, data_type, rows, true, 0.2));
            fields.push(Field::new(format!("c{c}"), data_type.clone(), true));
        }
        let batch = RecordBatch::try_new(Arc::new(Schema::new(fields)), arrays).unwrap();
        let settings = Settings::random(&mut rng);
        let file = write_arrow_rs(&batch, &settings, &mut rng);
        let max_levels = *[1, 3, 20].choose(&mut rng).unwrap();
        let (file, cuts) = repaged(&file, &mut rng, max_levels);
        mid_row += cuts;
        compare(
            &file,
            &Read::all(*[1, 4, 999].choose(&mut rng).unwrap()),
            &case,
        );
        for _ in 0..4 {
            let read = Read::random(&mut rng, &file, shapes.len(), rows);
            compare(&file, &read, &case);
        }
    }
    assert!(mid_row > 100, "{mid_row} pages start inside a row");
}

/// Reads all of `file` with the par1 reader; whether it read without an
/// error. A panic fails the test, naming `context`.
fn read_corrupt(file: Bytes, batch_size: usize, context: &dyn std::fmt::Debug) -> Result<()> {
    let result = catch_unwind(AssertUnwindSafe(|| -> Result<()> {
        let metadata = ParquetFile::open(&file, OpenOptions::default())?;
        let reader = metadata
            .scan(ScanOptions::new().with_batch_size(batch_size))?
            .into_reader(file.clone());
        for batch in reader {
            batch?;
        }
        Ok(())
    }));
    match result {
        Ok(result) => result,
        Err(panic) => std::panic::resume_unwind(Box::new(format!(
            "a panic reading a corrupted file: {context:?}: {:?}",
            panic.downcast_ref::<String>()
        ))),
    }
}

/// The byte ranges of the column chunks of `file`.
fn chunk_ranges(file: &Bytes) -> Vec<std::ops::Range<usize>> {
    let meta = ParquetFile::open(file, OpenOptions::default()).unwrap();
    let mut out = Vec::new();
    let footer = meta.footer().materialize().unwrap();
    for rg in footer.row_groups() {
        for c in rg.chunks() {
            let start = c
                .dictionary_page_offset()
                .filter(|&d| d > 0)
                .unwrap_or_else(|| c.data_page_offset()) as usize;
            out.push(start..start + c.total_compressed_size() as usize);
        }
    }
    out
}

#[test]
fn corrupted_nested_chunks_fail_without_panics() {
    let mut rng = StdRng::seed_from_u64(0x5eed_0104);
    for case in 0..16 {
        let rows = *[20, 300].choose(&mut rng).unwrap();
        let batch = random_batch(&mut rng, rows);
        let mut settings = Settings::random(&mut rng);
        settings.zstd = false;
        settings.other_encodings = case % 2 == 1;
        let file = write_arrow_rs(&batch, &settings, &mut rng);
        let file = match rng.random_bool(0.3) {
            true => repaged(&file, &mut rng, 7).0,
            false => file,
        };
        let ranges = chunk_ranges(&file);
        for flip in 0..200 {
            let mut bytes = file.to_vec();
            let range = ranges.choose(&mut rng).unwrap().clone();
            // Mostly the first bytes of a page body: headers and levels
            let at = match flip % 2 {
                0 => rng.random_range(range.start..range.end.min(range.start + 64)),
                _ => rng.random_range(range),
            };
            bytes[at] ^= 1 << rng.random_range(0..8);
            if rng.random_bool(0.3) {
                bytes[at] = rng.random();
            }
            let batch_size = *[1, 7, 1000].choose(&mut rng).unwrap();
            let _ = read_corrupt(Bytes::from(bytes), batch_size, &(case, &settings, at));
        }
        // Chunks cut short
        for _ in 0..40 {
            let range = ranges.choose(&mut rng).unwrap().clone();
            let mut cut = file.to_vec();
            let from = rng.random_range(range.clone());
            let to = rng.random_range(from..range.end);
            cut.drain(from..to);
            let _ = read_corrupt(Bytes::from(cut), 100, &(case, &settings, from, to));
        }
    }
}

/// `file` (of two columns of one shape) with the chunk of leaf `leaf` of the
/// first column and that of the same leaf of the second swapped in the
/// footer of the par1 reader.
fn swapped(file: &Bytes, leaves: usize, leaf: usize) -> ParquetFile {
    let meta = ParquetFile::open(file, OpenOptions::default()).unwrap();
    let mut parquet = meta.footer().materialize().unwrap().as_ref().clone();
    let mut groups = parquet.row_groups().to_vec();
    for rg in &mut groups {
        let (a, b) = (
            rg.column(leaf).to_owned(),
            rg.column(leaves + leaf).to_owned(),
        );
        for (to, from) in [(leaf, b), (leaves + leaf, a)] {
            let mut c = rg.column_mut(to);
            c.set_data_page_offset(from.data_page_offset());
            c.set_dictionary_page_offset(from.dictionary_page_offset());
            c.set_total_compressed_size(from.total_compressed_size());
            c.set_total_uncompressed_size(from.total_uncompressed_size());
            c.set_num_values(from.num_values());
            c.set_statistics(None);
        }
    }
    parquet.set_row_groups(groups.into());
    ParquetFile::from_metadata(
        FileMetadata::from(Arc::new(parquet)),
        file.len() as u64,
        SchemaOptions::default(),
    )
    .unwrap()
}

#[test]
fn leaves_that_disagree_are_an_error() {
    use DataType::*;
    let mut rng = StdRng::seed_from_u64(0x5eed_0105);
    let cases = [
        // Struct validity
        (
            struct_of(vec![field("a", Int32, true), field("b", Int32, true)]),
            2,
            "validity",
        ),
        // List lengths
        (
            list_of(
                struct_of(vec![field("a", Int32, true), field("b", Int32, true)]),
                true,
            ),
            2,
            "list lengths",
        ),
        // Map lengths
        (map_of(Int32, Int32, true), 2, "list lengths"),
    ];
    for (data_type, leaves, what) in cases {
        let rows = 200;
        let a = array(&mut rng, &data_type, rows, true, 0.3);
        let b = array(&mut rng, &data_type, rows, true, 0.3);
        let batch = RecordBatch::try_from_iter([("x", a), ("y", b)]).unwrap();
        let settings = Settings {
            v2: false,
            dictionary: false,
            data_page_size: 1 << 20,
            page_rows: 20_000,
            row_group_rows: 1 << 20,
            zstd: false,
            other_encodings: false,
        };
        let file = write_arrow_rs(&batch, &settings, &mut rng);
        let metadata = swapped(&file, leaves, 1);
        let read = metadata
            .scan(ScanOptions::new().with_batch_size(64))
            .unwrap()
            .into_reader(file.clone());
        let error = read
            .collect::<Result<Vec<_>>>()
            .expect_err("swapped leaves read without an error");
        let message = error.to_string();
        let want = format!("The leaves of field \"x\" disagree on its {what}");
        assert!(message.contains(&want), "{data_type}: {message}");
    }
}

/// A row group whose leaves hold different numbers of rows, and a nested
/// chunk with more rows than its row group, are errors.
#[test]
fn row_counts_of_leaves_are_checked() {
    use par1_format::metadata::DecodedFooter;
    let mut rng = StdRng::seed_from_u64(0x5eed_0106);
    let data_type = list_of(DataType::Int32, true);
    let column = array(&mut rng, &data_type, 100, true, 0.2);
    let batch = RecordBatch::try_from_iter([("l", column)]).unwrap();
    let settings = Settings {
        v2: false,
        dictionary: false,
        data_page_size: 1 << 20,
        page_rows: 20_000,
        row_group_rows: 40,
        zstd: false,
        other_encodings: false,
    };
    let file = write_arrow_rs(&batch, &settings, &mut rng);
    let meta = ParquetFile::open(&file, OpenOptions::default()).unwrap();
    let patched = |edit: &dyn Fn(&mut DecodedFooter)| {
        let mut parquet = meta.footer().materialize().unwrap().as_ref().clone();
        edit(&mut parquet);
        ParquetFile::from_metadata(
            FileMetadata::from(Arc::new(parquet)),
            file.len() as u64,
            SchemaOptions::default(),
        )
        .unwrap()
    };
    // Row group 0 claims fewer rows than its chunk holds, row group 1 more
    for (rows, offset) in [(39, None), (41, None), (39, Some(10)), (41, Some(39))] {
        let metadata = patched(&|p| {
            let mut groups = p.row_groups().to_vec();
            groups[0].set_num_rows(rows);
            p.set_row_groups(groups.into());
        });
        let mut options = ScanOptions::new().with_batch_size(7);
        if let Some(offset) = offset {
            options = options.with_offset(offset);
        }
        let read = metadata.scan(options).unwrap().into_reader(file.clone());
        let result = read.collect::<Result<Vec<_>>>();
        assert!(result.is_err(), "{rows} {offset:?}");
    }
}

/// A file of `batch`, as the arrow-rs writer writes it by default.
fn write_default(batch: &RecordBatch) -> Bytes {
    let mut out = Vec::new();
    let mut writer = parquet::arrow::ArrowWriter::try_new(&mut out, batch.schema(), None).unwrap();
    writer.write(batch).unwrap();
    writer.close().unwrap();
    Bytes::from(out)
}

#[test]
fn required_fields_under_optional_ones_match_arrow_rs() {
    use DataType::*;
    // optional group s { required group r { required int32 x } }, s null
    // in row 1: x has a slot there, not null, and r no validity
    let r = struct_of(vec![field("x", Int32, false)]);
    let DataType::Struct(r_fields) = &r else {
        unreachable!()
    };
    let s_fields = Fields::from(vec![field("r", r.clone(), false)]);
    let x: ArrayRef = Arc::new(Int32Array::from(vec![1, 0, 3]));
    let r_array: ArrayRef = Arc::new(StructArray::new(r_fields.clone(), vec![x], None));
    let s = StructArray::new(
        s_fields,
        vec![r_array],
        Some(NullBuffer::from(vec![true, false, true])),
    );
    let batch = RecordBatch::try_from_iter([("s", Arc::new(s) as ArrayRef)]).unwrap();
    let file = write_default(&batch);
    for batch_size in [1, 2, 1024] {
        compare(&file, &Read::all(batch_size), &"s.r.x");
    }
    let ours = ours(&file, &Read::all(16)).unwrap();
    let s = ours[0]
        .column(0)
        .as_any()
        .downcast_ref::<StructArray>()
        .unwrap();
    let r = s.column(0).as_any().downcast_ref::<StructArray>().unwrap();
    assert_eq!(r.nulls(), None);
    assert_eq!(r.column(0).nulls(), None);
    let x = r.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
    assert_eq!(x.values(), &[1, 0, 3]);

    // The shapes of required nodes under optional ones, nulls everywhere
    let mut rng = StdRng::seed_from_u64(0x5eed_0107);
    let shapes = shapes();
    for case in 0..30 {
        let (data_type, nullable) = shapes[15 + case % 5].clone();
        let rows = *[1, 50, 700].choose(&mut rng).unwrap();
        let p = *[0.3, 0.9].choose(&mut rng).unwrap();
        let column = array(&mut rng, &data_type, rows, nullable, p);
        let batch = RecordBatch::try_from_iter_with_nullable([("c", column, nullable)]).unwrap();
        let settings = Settings::random(&mut rng);
        let file = write_arrow_rs(&batch, &settings, &mut rng);
        for batch_size in [1, 7, 4096] {
            compare(
                &file,
                &Read::all(batch_size),
                &(case, &settings, &data_type),
            );
        }
    }
}

#[test]
fn leaf_projections_match_arrow_rs() {
    let mut rng = StdRng::seed_from_u64(0x5eed_0108);
    let shapes = shapes();
    for case in 0..12 {
        let rows = *[1, 40, 300].choose(&mut rng).unwrap();
        let mut fields = Vec::new();
        let mut arrays = Vec::new();
        for c in 0..3 {
            let (data_type, nullable) = shapes[(case * 3 + c) % shapes.len()].clone();
            arrays.push(array(&mut rng, &data_type, rows, nullable, 0.3));
            fields.push(Field::new(format!("c{c}"), data_type, nullable));
        }
        let batch = RecordBatch::try_new(Arc::new(Schema::new(fields)), arrays).unwrap();
        let settings = Settings::random(&mut rng);
        let file = write_arrow_rs(&batch, &settings, &mut rng);
        let metadata = ParquetFile::open(&file, OpenOptions::default()).unwrap();
        let mapping = metadata.leaf_mapping();
        let all = mapping.resolve_columns(&Columns::All).unwrap();
        // Every leaf alone, then random sets
        let mut sets: Vec<Vec<usize>> = all.iter().map(|&l| vec![l]).collect();
        for _ in 0..4 {
            sets.extend(random_leaves(&mut rng, &file, 1.0));
        }
        for set in sets {
            let leaves = mapping.resolve_columns(&Columns::leaves(set)).unwrap();
            let read = Read {
                leaves: Some(leaves),
                ..Read::all(*[1, 9, 1000].choose(&mut rng).unwrap())
            };
            compare(&file, &read, &(case, &settings, batch.schema()));
        }
    }
}

#[test]
fn partial_map_projections_match_arrow_rs() {
    use DataType::*;
    let mut rng = StdRng::seed_from_u64(0x5eed_0109);
    let value = struct_of(vec![
        field("a", Int32, true),
        field("b", list_of(Utf8, true), true),
        field("c", Int64, false),
    ]);
    let data_type = map_of(Utf8, value, true);
    let column = array(&mut rng, &data_type, 500, true, 0.2);
    let batch = RecordBatch::try_from_iter([("m", column)]).unwrap();
    let file = write_default(&batch);
    // Leaves: 0 key, 1 a, 2 b, 3 c. arrow-rs needs the key; par1 adds it
    for (named, read) in [
        (vec![0, 2], vec![0, 2]),
        (vec![1], vec![0, 1]),
        (vec![3, 1], vec![0, 1, 3]),
        (vec![0], vec![0, 1, 2, 3]),
    ] {
        let metadata = ParquetFile::open(&file, OpenOptions::default()).unwrap();
        let leaves = metadata
            .leaf_mapping()
            .resolve_columns(&Columns::leaves(named.clone()))
            .unwrap();
        assert_eq!(leaves, read, "{named:?}");
        let theirs = theirs(
            &file,
            &Read {
                leaves: Some(read.clone()),
                ..Read::all(100)
            },
        );
        let ours: Vec<RecordBatch> = metadata
            .scan(
                ScanOptions::new()
                    .with_batch_size(100)
                    .with_columns(Columns::leaves(named.clone())),
            )
            .unwrap()
            .into_reader(file.clone())
            .collect::<Result<_>>()
            .unwrap();
        assert_same_rows(&ours, &theirs, &named);
    }
}

/// `struct { a: list<bool>, b: list<bool> }` with `a` always empty and `b`
/// holding many elements per row: the batches are cut so that the levels
/// and values of every leaf stay within the batch budget, not paced by `a`.
#[test]
fn rows_of_many_elements_cut_batches() {
    use DataType::*;
    let (rows, per_row) = (900, 10_000);
    let item = field("item", Boolean, true);
    let empty = ListArray::new(
        item.clone(),
        OffsetBuffer::new(vec![0i32; rows + 1].into()),
        Arc::new(BooleanArray::from(Vec::<bool>::new())),
        None,
    );
    let offsets: Vec<i32> = (0..=rows).map(|r| (r * per_row) as i32).collect();
    let values: Vec<bool> = (0..rows * per_row).map(|i| i % 3 == 0).collect();
    let full = ListArray::new(
        item.clone(),
        OffsetBuffer::new(offsets.into()),
        Arc::new(BooleanArray::from(values)),
        None,
    );
    let list = list_of(Boolean, true);
    let fields = Fields::from(vec![field("a", list.clone(), true), field("b", list, true)]);
    let s = StructArray::new(fields, vec![Arc::new(empty), Arc::new(full)], None);
    let batch = RecordBatch::try_from_iter([("s", Arc::new(s) as ArrayRef)]).unwrap();
    let file = write_default(&batch);
    let read = Read::all(8192);
    let ours = ours(&file, &read).unwrap();
    // A level of `b` is estimated at its 2 bytes of levels and a few bits:
    // the default soft target of 16 MiB holds fewer than 840 rows
    assert!(ours.len() >= 2, "{} batches", ours.len());
    for batch in &ours {
        assert!(
            batch.num_rows() * per_row * 2 <= 16 << 20,
            "{}",
            batch.num_rows()
        );
    }
    assert_same_rows(&ours, &theirs(&file, &read), &"many elements");
}

#[test]
fn fixed_size_list_rejects_non_null_empty_lists_via_requested_schema() {
    let item = field("item", DataType::Int32, true);
    let make_file = |rows: &[Option<&[i32]>]| -> Bytes {
        let mut offsets = vec![0i32];
        let mut vals = Vec::new();
        let mut valid = Vec::with_capacity(rows.len());
        for row in rows {
            match row {
                Some(elems) => {
                    vals.extend_from_slice(elems);
                    valid.push(true);
                }
                None => valid.push(false),
            }
            offsets.push(vals.len() as i32);
        }
        let nulls = valid.iter().any(|&v| !v).then(|| NullBuffer::from(valid));
        let list = ListArray::new(
            item.clone(),
            OffsetBuffer::new(offsets.into()),
            Arc::new(Int32Array::from(vals)),
            nulls,
        );
        let batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new(
                "arr",
                list.data_type().clone(),
                true,
            )])),
            vec![Arc::new(list) as ArrayRef],
        )
        .unwrap();
        write_default(&batch)
    };

    // [[1, 2, 3], [], NULL] read as FixedSizeList(Int32, 3) must error on row 1.
    let bad = make_file(&[Some(&[1, 2, 3][..]), Some(&[][..]), None]);
    let fsl3 = Arc::new(Schema::new(vec![Field::new(
        "arr",
        DataType::FixedSizeList(item.clone(), 3),
        true,
    )]));
    let meta = ParquetFile::open(&bad, OpenOptions::default())
        .unwrap()
        .with_requested_schema(fsl3.clone())
        .unwrap();
    let err = meta
        .scan(ScanOptions::new())
        .unwrap()
        .into_reader(bad)
        .collect::<Result<Vec<_>>>()
        .unwrap_err()
        .to_string();
    assert!(err.contains("has 0 elements, not 3"), "{err}");

    // [[1, 2, 3], NULL] read as FixedSizeList(Int32, 3) succeeds.
    let ok = make_file(&[Some(&[1, 2, 3][..]), None]);
    let meta = ParquetFile::open(&ok, OpenOptions::default())
        .unwrap()
        .with_requested_schema(fsl3)
        .unwrap();
    let batches: Vec<RecordBatch> = meta
        .scan(ScanOptions::new())
        .unwrap()
        .into_reader(ok)
        .collect::<Result<_>>()
        .unwrap();
    let fsl = batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<FixedSizeListArray>()
        .unwrap();
    assert_eq!(fsl.len(), 2);
    assert!(fsl.is_valid(0) && fsl.is_null(1));
    assert_eq!(
        fsl.value(0)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap()
            .values(),
        &[1, 2, 3]
    );

    // [[], NULL, []] read as FixedSizeList(Int32, 0) succeeds.
    let zero = make_file(&[Some(&[][..]), None, Some(&[][..])]);
    let fsl0 = Arc::new(Schema::new(vec![Field::new(
        "arr",
        DataType::FixedSizeList(item, 0),
        true,
    )]));
    let meta = ParquetFile::open(&zero, OpenOptions::default())
        .unwrap()
        .with_requested_schema(fsl0)
        .unwrap();
    let batches: Vec<RecordBatch> = meta
        .scan(ScanOptions::new())
        .unwrap()
        .into_reader(zero)
        .collect::<Result<_>>()
        .unwrap();
    let fsl = batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<FixedSizeListArray>()
        .unwrap();
    assert_eq!(fsl.len(), 3);
    assert!(fsl.is_valid(0) && fsl.is_null(1) && fsl.is_valid(2));
}
