//! The public API as a caller sees it: the usage example of the crate's
//! documentation, and the shapes of the filter and evaluator types.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow_array::{Array, BooleanArray, RecordBatch};
use arrow_schema::DataType;
use bytes::Bytes;
use par1_arrow::reader::*;

/// Every column of every row.
fn read_all(path: &Path) -> Result<usize> {
    let mut rows = 0;
    for batch in ParquetReader::open(std::fs::File::open(path)?)? {
        let batch: RecordBatch = batch?;
        rows += batch.num_rows();
    }
    Ok(rows)
}

/// Two columns, from row 1 on, at most 1000 rows.
fn read_some(path: &Path) -> Result<usize> {
    let file = std::fs::File::open(path)?;
    let meta = ParquetFile::open(&file, OpenOptions::default())?; // reads the footer; cacheable
    let reader = meta
        .scan(
            ScanOptions::new()
                .with_projection(Projection::names(["id", "name"]))
                .with_offset(1)
                .with_limit(1000),
        )?
        .into_reader(file);
    let mut rows = 0;
    for batch in reader {
        rows += batch?.num_rows();
    }
    Ok(rows)
}

/// The rows with `id > 100`.
fn read_filtered(path: &Path) -> Result<usize> {
    let file = std::fs::File::open(path)?;
    let meta = ParquetFile::open(&file, OpenOptions::default())?;
    let reader = meta
        .scan(ScanOptions::new().with_filter(col("id").gt(100i64)))?
        .into_reader(file);
    let mut rows = 0;
    for batch in reader {
        rows += batch?.num_rows();
    }
    Ok(rows)
}

fn temp_file(data: &[u8]) -> PathBuf {
    let path = std::env::temp_dir().join(format!("par1-reader-api-{}", std::process::id()));
    std::fs::File::create(&path)
        .unwrap()
        .write_all(data)
        .unwrap();
    path
}

/// A file of an `id` and a `name` column, written by arrow-rs.
fn small_file() -> Vec<u8> {
    let batch = RecordBatch::try_from_iter([
        (
            "id",
            Arc::new(arrow_array::Int64Array::from(vec![1, 200])) as arrow_array::ArrayRef,
        ),
        (
            "name",
            Arc::new(arrow_array::StringArray::from(vec!["a", "b"])) as arrow_array::ArrayRef,
        ),
    ])
    .unwrap();
    let mut out = Vec::new();
    let mut writer = parquet::arrow::ArrowWriter::try_new(&mut out, batch.schema(), None).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
    out
}

#[test]
fn the_usage_example_runs() {
    let path = temp_file(&small_file());
    let all = read_all(&path);
    let some = read_some(&path);
    let filtered = read_filtered(&path);
    std::fs::remove_file(&path).unwrap();
    assert_eq!(all.unwrap(), 2);
    assert_eq!(some.unwrap(), 1);
    assert_eq!(filtered.unwrap(), 1);

    let missing = read_all(Path::new("/nonexistent/par1-reader"));
    assert!(
        matches!(missing.as_ref().map_err(|e| e.kind()), Err(par1_arrow::reader::ParquetErrorKind::Io(e)) if e.kind() == std::io::ErrorKind::NotFound),
        "{missing:?}"
    );
}

#[test]
fn metadata_opens_through_any_source() {
    let bytes = Bytes::from(small_file());
    let shared: Arc<dyn ReadAt> = Arc::new(bytes.clone());
    for source in [&bytes as &dyn ReadAt, &shared] {
        let meta = ParquetFile::open(source, OpenOptions::default()).unwrap();
        assert_eq!(meta.arrow_schema().fields().len(), 2);
    }
    let e = MetadataLoader::from_suffix(3, bytes.slice(..4), OpenOptions::default()).unwrap_err();
    assert!(
        matches!(
            e.kind(),
            par1_arrow::reader::ParquetErrorKind::InvalidInput(_)
        ),
        "{e}"
    );
}

struct Lowercase;

impl ArrayFilter for Lowercase {
    fn filter(&self, values: &dyn Array) -> Result<BooleanArray> {
        Ok(BooleanArray::from(vec![true; values.len()]))
    }
}

struct Bound(u64);

impl DynamicFilter for Bound {
    fn generation(&self) -> u64 {
        self.0
    }

    fn current(&self) -> Option<Predicate> {
        Some(Predicate::Eq(ScalarValue::Bytes(Bytes::from_static(b"x"))))
    }
}

#[test]
fn filters_take_evaluators_and_closures() {
    let filters = vec![
        Filter::Column {
            column: ColumnSelector::Path(vec!["a".into(), "b.c".into()]),
            filter: Arc::new(Lowercase),
        },
        Filter::Dynamic {
            column: ColumnSelector::FieldId(3),
            source: Arc::new(Bound(7)),
        },
        Filter::Batch {
            projection: Projection::leaves([0, 2]),
            filter: Arc::new(|batch: &RecordBatch| {
                Ok(BooleanArray::from(vec![false; batch.num_rows()]))
            }),
        },
        Filter::Pred {
            column: ColumnSelector::Leaf(1),
            pred: Predicate::In(Arc::from([ScalarValue::Int32(1), ScalarValue::Int32(2)])),
            null_allowed: true,
        },
    ];
    // Shared with another thread.
    let moved = filters.clone();
    std::thread::spawn(move || drop(moved)).join().unwrap();
    let text = format!("{filters:?}");
    assert!(
        text.contains("generation: 7") && text.contains("Leaf(1)"),
        "{text}"
    );
    assert!(!Lowercase.passes_null());
}

#[test]
fn settings_values() {
    assert_eq!(
        Projection::paths([["a", "b"]]),
        Projection::Paths(vec![vec!["a".to_string(), "b".to_string()]])
    );
    assert_eq!(Projection::all(), Projection::All);
    assert_eq!(Projection::none(), Projection::None);
    assert_eq!(Projection::field_ids([4]), Projection::FieldIds(vec![4]));
    assert_eq!(Projection::roots([1]), Projection::Roots(vec![1]));
    let VirtualColumn::RowNumber(field) = VirtualColumn::row_number("rn") else {
        panic!()
    };
    assert_eq!(
        (field.name().as_str(), field.data_type()),
        ("rn", &DataType::Int64)
    );
    let VirtualColumn::RowGroupIndex(field) = VirtualColumn::row_group_index("rg") else {
        panic!()
    };
    assert_eq!(field.data_type(), &DataType::Int32);
    let spec = RowGroupSpec::all(3);
    assert!(spec.apply_filters && spec.selection.is_none());
    assert_eq!(PruningOptions::default(), PruningOptions::ALL);
    const {
        assert!(
            PruningOptions::DECODE_ONLY.dictionary_pages && !PruningOptions::DECODE_ONLY.page_index
        )
    };
    assert_eq!(FetchPolicy::default(), FetchPolicy::Adaptive);
    assert_eq!(FilterOrder::default(), FilterOrder::Adaptive);
    let options = SchemaOptions::default();
    assert_eq!(options.utf8_mode(), Utf8Mode::Strict);
    assert_eq!(FooterMode::default(), FooterMode::Eager);
    assert_eq!(FooterOptions::default().footer_mode(), FooterMode::Eager);
    assert_eq!(OpenOptions::default().footer_mode(), FooterMode::Eager);
    assert_eq!(
        FooterOptions::new()
            .with_footer_mode(FooterMode::Lazy)
            .footer_mode(),
        FooterMode::Lazy
    );
    assert_eq!(
        OpenOptions::new()
            .with_footer_mode(FooterMode::Lazy)
            .footer_mode(),
        FooterMode::Lazy
    );
    assert_eq!(OpenOptions::default().page_index(), PageIndexPolicy::Skip);
    assert_eq!(IndexErrorPolicy::default(), IndexErrorPolicy::Fail);
    assert_eq!(FieldMatching::default(), FieldMatching::Name);
    assert_eq!(
        StatisticsTrustPolicy::default(),
        StatisticsTrustPolicy::SpecCompliant
    );
    let page_index = SparsePageIndex::default();
    assert!(!page_index.has_column_indexes() && page_index.offset_index(0, 0).is_none());
}

#[test]
fn reader_module_paths_and_signatures() {
    use std::fs::File;

    use arrow_array::ArrayRef;
    use arrow_buffer::BooleanBuffer;
    use arrow_schema::{FieldRef, SchemaRef};
    use par1_arrow::reader::{
        self, driver, file, filter, io, metadata, pruning, scan, selection, settings,
    };

    macro_rules! same_types {
        ($left:path, $right:path; $($name:ident),+ $(,)?) => {{
            use $left as left;
            use $right as right;
            $(let _: Option<left::$name> = None::<right::$name>;)+
        }};
    }
    macro_rules! same_traits {
        ($left:path, $right:path; $($name:ident),+ $(,)?) => {{
            use $left as left;
            use $right as right;
            $(let _: Option<&dyn left::$name> = None::<&dyn right::$name>;)+
        }};
    }

    let _: Option<reader::ParquetReader<File>> = None::<driver::ParquetReader<File>>;
    let _: Option<reader::AsyncParquetReader<Box<dyn reader::AsyncReadAt>>> =
        None::<driver::AsyncParquetReader<Box<dyn reader::AsyncReadAt>>>;
    same_types!(reader, scan;
        MemoryUsage, ParquetScan, ScanMetrics, ScanOptions, SkipReason,
    );
    let _: Option<reader::ScanPoll<()>> = None::<scan::ScanPoll<()>>;
    same_types!(reader, metadata;
        BloomFilterLoader, MetadataLoader, PageIndexLoader,
    );
    same_types!(reader, filter;
        ColumnCondition, ColumnSelector, Filter, FilterOrder, Predicate, ScalarValue,
    );
    let _: fn(&'static str) -> reader::ColumnSelector = reader::col;
    let _: fn(&'static str) -> filter::ColumnSelector = filter::col;
    same_traits!(reader, filter; ArrayFilter, BatchFilter, DynamicFilter);
    same_types!(reader, io;
        FetchId, IoBudget, IoFetch, IoHints, IoIntent, IoRequest, IoScheduler, RangeKind,
        RequestId,
    );
    same_traits!(reader, io; AsyncReadAt, ReadAt);
    let _: Option<reader::IoFuture<u64>> = None::<io::IoFuture<u64>>;
    same_types!(reader, file;
        LeafMapping, PageIndexKind, ParquetFile, ParquetFooter, SparsePageIndex,
    );
    let _: Option<reader::Column<'_>> = None::<file::Column<'_>>;
    let _: Option<reader::RowGroup<'_>> = None::<file::RowGroup<'_>>;
    let _: Option<reader::ColumnChunk<'_>> = None::<file::ColumnChunk<'_>>;
    let _: Option<reader::ColumnsIter<'_>> = None::<file::ColumnsIter<'_>>;
    let _: Option<reader::RowGroupsIter<'_>> = None::<file::RowGroupsIter<'_>>;
    let _: Option<reader::ColumnChunksIter<'_>> = None::<file::ColumnChunksIter<'_>>;
    let _: Option<reader::RowGroupChunksIter<'_>> = None::<file::RowGroupChunksIter<'_>>;
    same_traits!(reader, file; PageIndexProvider);
    let _: Option<reader::SharedPageIndex<()>> = None::<file::SharedPageIndex<()>>;
    same_types!(reader, pruning; StatisticsTrustPolicy);
    let _: Option<reader::StatisticsConverter<'_>> = None::<pruning::StatisticsConverter<'_>>;
    type BloomProbe = fn(
        &par1_format::bloom_filter::Sbbf,
        &reader::ScalarValue,
        &par1_format::schema::ColumnDescriptor,
    ) -> reader::Result<bool>;
    let _: BloomProbe = reader::check_bloom_filter;
    let _: BloomProbe = pruning::check_bloom_filter;
    same_types!(reader, selection; RowSelection, RowSelector);
    same_types!(reader, settings;
        FetchPolicy, FieldMatching, FooterMode, FooterOptions, IndexErrorPolicy, OpenOptions,
        PageIndexPolicy, Projection, PruningOptions, RowGroupSpec, SchemaOptions, Utf8Mode,
        VirtualColumn,
    );

    type Reader = reader::ParquetReader<File>;
    type AsyncSource = Box<dyn reader::AsyncReadAt>;
    type AsyncReader = reader::AsyncParquetReader<AsyncSource>;
    type DecodeBatch = reader::Result<reader::ScanPoll<RecordBatch>>;
    type NextBatch = Option<reader::Result<RecordBatch>>;
    let _: fn(&mut Reader) -> NextBatch = Reader::next;
    let _: fn(&mut reader::ParquetScan) -> DecodeBatch = reader::ParquetScan::poll_batch;
    let _: fn(reader::ParquetScan, File) -> Reader = reader::ParquetScan::into_reader;
    let _: fn(reader::ParquetScan, AsyncSource) -> AsyncReader =
        reader::ParquetScan::into_async_reader;
    let _: fn(&File, settings::FooterOptions) -> reader::Result<file::ParquetFooter> =
        file::ParquetFooter::open;
    let _: fn(file::ParquetFooter, settings::SchemaOptions) -> reader::Result<file::ParquetFile> =
        file::ParquetFile::from_footer;
    let _: fn(&file::ParquetFile) -> &file::ParquetFooter = file::ParquetFile::footer;
    let _: fn(u64, settings::OpenOptions) -> reader::MetadataLoader =
        file::ParquetFile::metadata_loader;
    let _: fn(u64, Bytes, settings::OpenOptions) -> reader::Result<reader::MetadataLoader> =
        file::ParquetFile::metadata_loader_from_suffix;
    let _: fn(&file::ParquetFile) -> &par1_format::metadata::FileProperties =
        file::ParquetFile::properties;
    let _: fn(&file::ParquetFile) -> usize = file::ParquetFile::num_columns;
    let _: for<'a> fn(&'a file::ParquetFile, &'static str) -> reader::Result<file::Column<'a>> =
        file::ParquetFile::column;
    let _: fn(&file::ParquetFile) -> file::ColumnsIter<'_> = file::ParquetFile::columns;
    let _: fn(&file::ParquetFile, usize) -> reader::Result<file::RowGroup<'_>> =
        file::ParquetFile::row_group;
    let _: fn(&file::ParquetFile) -> file::RowGroupsIter<'_> = file::ParquetFile::row_groups;
    let _: fn(settings::OpenOptions, settings::FooterOptions) -> settings::OpenOptions =
        settings::OpenOptions::with_footer;
    let _: fn(&settings::OpenOptions) -> &settings::FooterOptions = settings::OpenOptions::footer;
    let _: fn(&mut settings::OpenOptions) -> &mut settings::FooterOptions =
        settings::OpenOptions::footer_mut;
    let _: fn(settings::OpenOptions, settings::FooterMode) -> settings::OpenOptions =
        settings::OpenOptions::with_footer_mode;
    let _: fn(&settings::OpenOptions) -> settings::FooterMode = settings::OpenOptions::footer_mode;
    let _: fn(settings::FooterOptions, settings::FooterMode) -> settings::FooterOptions =
        settings::FooterOptions::with_footer_mode;
    let _: fn(&settings::FooterOptions) -> settings::FooterMode =
        settings::FooterOptions::footer_mode;
    let _: fn(Arc<par1_format::metadata::ThriftFooter>, u64) -> file::ParquetFooter =
        file::ParquetFooter::from_thrift;
    let _: fn(&file::ParquetFooter) -> bool = file::ParquetFooter::is_lazy;
    let _: fn(&file::ParquetFooter) -> Option<usize> = file::ParquetFooter::decoded_chunk_count;
    let _: fn(&reader::ParquetFile) -> &SchemaRef = file::ParquetFile::arrow_schema;
    let _: fn(&reader::ParquetFile, SchemaRef) -> reader::Result<reader::ParquetFile> =
        file::ParquetFile::with_requested_schema;
    let _: fn(&reader::LeafMapping, usize) -> Option<&FieldRef> =
        file::LeafMapping::arrow_field_for_leaf;
    let _: fn(BooleanBuffer) -> reader::RowSelection = selection::RowSelection::from_mask;
    let _: fn(&reader::RowSelection) -> BooleanBuffer = selection::RowSelection::to_mask;

    type ArrayFn = fn(&dyn filter::ArrayFilter, &dyn Array) -> reader::Result<BooleanArray>;
    type BatchFn = fn(&dyn filter::BatchFilter, &RecordBatch) -> reader::Result<BooleanArray>;
    let _: ArrayFn = |f, array| f.filter(array);
    let _: BatchFn = |f, batch| f.filter(batch);

    type Targets<'a> = &'a [(usize, usize)];
    let _: fn(&file::ParquetFile, Targets<'_>) -> reader::Result<metadata::BloomFilterLoader> =
        file::ParquetFile::bloom_filter_loader;
    type IndexTargets<'a> = &'a [(usize, usize, file::PageIndexKind)];
    let _: fn(
        &file::ParquetFile,
        IndexTargets<'_>,
        settings::IndexErrorPolicy,
    ) -> reader::Result<metadata::PageIndexLoader> = file::ParquetFile::page_index_loader;
    let _: fn(&pruning::StatisticsConverter<'_>, &[usize]) -> reader::Result<ArrayRef> =
        |stats, row_groups| stats.row_group_mins(row_groups);
    let _: Option<reader::FieldMatching> = None::<par1_arrow::schema::FieldMatching>;
}

#[test]
fn fluent_col_filters_and_mixed_columns_selectors() {
    use std::collections::HashMap;

    use arrow_array::{Int32Array, Int64Array, StringArray, StructArray};
    use arrow_schema::{Field, Fields, Schema};

    let meta_fields = Fields::from(vec![
        Field::new("score", DataType::Int32, false),
        Field::new("note", DataType::Utf8, true),
    ]);
    let id_field = Field::new("id", DataType::Int64, false).with_metadata(HashMap::from([(
        "PARQUET:field_id".to_string(),
        "10".to_string(),
    )]));
    let schema = Arc::new(Schema::new(vec![
        id_field,
        Field::new("name", DataType::Utf8, false),
        Field::new("tag", DataType::Utf8, true),
        Field::new("meta", DataType::Struct(meta_fields.clone()), false),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![1, 2, 3, 4, 5])),
            Arc::new(StringArray::from(vec![
                "alpha", "beta", "bravo", "charlie", "box",
            ])),
            Arc::new(StringArray::from(vec![
                Some("ok"),
                Some("ok"),
                None,
                Some("ok"),
                Some("skip"),
            ])),
            Arc::new(StructArray::new(
                meta_fields,
                vec![
                    Arc::new(Int32Array::from(vec![50, 20, 30, 40, 15])),
                    Arc::new(StringArray::from(vec![
                        Some("n1"),
                        Some("n2"),
                        Some("n3"),
                        None,
                        Some("n5"),
                    ])),
                ],
                None,
            )),
        ],
    )
    .unwrap();
    let mut out = Vec::new();
    let mut writer = parquet::arrow::ArrowWriter::try_new(&mut out, schema, None).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
    let bytes = Bytes::from(out);

    // Fluent `col(...)` filters via both `with_filter` and `with_filters`,
    // plus mixed `Projection::from([...])` selecting by name, path, field_id, and leaf.
    // Filter-only column `tag` is evaluated automatically without appearing in output.
    let options = ScanOptions::new()
        .with_projection(Projection::from([
            ColumnSelector::path(["meta", "score"]),
            col("name"),
            ColumnSelector::field_id(10),
            ColumnSelector::leaf(1),
        ]))
        .with_filters([col("id").ge(2i64), col("id").le(4i64)])
        .with_filter(col("name").starts_with("b"))
        .with_filter(col("tag").eq("ok").or_null())
        .with_filter(ColumnSelector::path(["meta", "score"]).gt(10i32));

    let batches: Vec<RecordBatch> = ParquetReader::open_with(bytes, options)
        .unwrap()
        .collect::<Result<_>>()
        .unwrap();
    assert_eq!(batches.len(), 1);
    let out = &batches[0];
    assert_eq!(out.num_rows(), 2);
    assert_eq!(out.num_columns(), 3);
    assert_eq!(out.schema().field(0).name(), "id");
    assert_eq!(out.schema().field(1).name(), "name");
    assert_eq!(out.schema().field(2).name(), "meta");

    let ids = out.column(0).as_any().downcast_ref::<Int64Array>().unwrap();
    assert_eq!(ids.values().as_ref(), &[2, 3]);
    let names = out
        .column(1)
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    assert_eq!(names.value(0), "beta");
    assert_eq!(names.value(1), "bravo");
    let meta = out
        .column(2)
        .as_any()
        .downcast_ref::<StructArray>()
        .unwrap();
    assert_eq!(meta.num_columns(), 1);
    let scores = meta
        .column(0)
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap();
    assert_eq!(scores.values().as_ref(), &[20, 30]);
}
