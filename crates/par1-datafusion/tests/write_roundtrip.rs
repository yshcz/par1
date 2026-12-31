//! Integration tests for [`Par1Sink`] and [`create_writer_physical_plan`],
//! verifying roundtrip writes against `par1_arrow::reader` and `object_store`.

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::builder::{Int32Builder, ListBuilder};
use arrow_array::cast::AsArray;
use arrow_array::types::{Int32Type, Int64Type, UInt64Type};
use arrow_array::{
    ArrayRef, BinaryArray, BooleanArray, Date32Array, Decimal128Array, FixedSizeBinaryArray,
    Float32Array, Float64Array, Int8Array, Int16Array, Int32Array, Int64Array, RecordBatch,
    StringArray, StringViewArray, StructArray, TimestampMicrosecondArray, UInt8Array, UInt16Array,
    UInt32Array, UInt64Array,
};
use arrow_schema::{DataType, Field, Fields, Schema, SchemaRef, SortOptions, TimeUnit};
use datafusion_common::config::{
    ConfigFileDecryptionProperties, ConfigFileEncryptionProperties, MaxRowGroupBytes,
    ParquetCdcOptions, ParquetColumnOptions, TableParquetOptions,
};
use datafusion_common::parquet_config::{
    DFParquetCompression, DFParquetEncoding, DFParquetStatistics, DFParquetWriterVersion,
};
use datafusion_common::{DataFusionError, ScalarValue};
use datafusion_datasource::ListingTableUrl;
use datafusion_datasource::file_groups::FileGroup;
use datafusion_datasource::file_sink_config::{FileOutputMode, FileSinkConfig};
use datafusion_datasource::memory::MemorySourceConfig;
use datafusion_datasource::sink::DataSink;
use datafusion_execution::config::SessionConfig;
use datafusion_execution::disk_manager::{DiskManagerBuilder, DiskManagerMode};
use datafusion_execution::memory_pool::{FairSpillPool, GreedyMemoryPool, MemoryPool};
use datafusion_execution::object_store::ObjectStoreUrl;
use datafusion_execution::runtime_env::RuntimeEnvBuilder;
use datafusion_execution::{SendableRecordBatchStream, TaskContext};
use datafusion_expr::dml::InsertOp;
use datafusion_physical_expr::expressions::{Column, Literal};
use datafusion_physical_expr_common::sort_expr::{LexRequirement, PhysicalSortRequirement};
use datafusion_physical_plan::stream::RecordBatchStreamAdapter;
use datafusion_physical_plan::{DisplayAs, DisplayFormatType, ExecutionPlan, displayable};
use futures_util::{StreamExt, TryStreamExt, stream};
use object_store::ObjectStore;
use object_store::memory::InMemory;
use object_store::path::Path;
use par1_arrow::reader::{
    AsyncParquetReader, ColumnPredicate, ColumnSelector, OpenOptions, PageIndexPolicy, ParquetFile,
    PruningOptions, ScalarValue as PredicateLiteral, ScanFilter, ScanOptions, ValuePredicate,
};
use par1_arrow::schema::ARROW_SCHEMA_META_KEY;
use par1_arrow::writer::{CompressionCodec, Encoding, SortingColumn};
use par1_datafusion::{Par1Sink, create_writer_physical_plan};
use par1_object_store::ObjectStoreReader;

fn make_context(store: Arc<dyn ObjectStore>) -> Arc<TaskContext> {
    make_context_with_config(store, SessionConfig::new())
}

fn make_context_with_config(
    store: Arc<dyn ObjectStore>,
    session_config: SessionConfig,
) -> Arc<TaskContext> {
    let runtime = Arc::new(RuntimeEnvBuilder::new().build().unwrap());
    runtime.register_object_store(ObjectStoreUrl::parse("memory://").unwrap().as_ref(), store);
    Arc::new(
        TaskContext::default()
            .with_session_config(session_config)
            .with_runtime(runtime),
    )
}

fn make_sink_config(
    url: &str,
    schema: SchemaRef,
    partition_cols: Vec<(String, DataType)>,
    keep_partition_by_columns: bool,
    file_output_mode: FileOutputMode,
) -> FileSinkConfig {
    FileSinkConfig {
        original_url: url.to_string(),
        object_store_url: ObjectStoreUrl::parse("memory://").unwrap(),
        file_group: FileGroup::default(),
        table_paths: vec![ListingTableUrl::parse(url).unwrap()],
        output_schema: schema,
        table_partition_cols: partition_cols,
        insert_op: InsertOp::Append,
        keep_partition_by_columns,
        file_extension: "parquet".to_string(),
        file_output_mode,
    }
}

async fn execute_plan_count(
    plan: Arc<dyn ExecutionPlan>,
    ctx: Arc<TaskContext>,
) -> datafusion_common::Result<u64> {
    let stream = plan.execute(0, ctx)?;
    let batches: Vec<RecordBatch> = stream.try_collect().await?;
    assert_eq!(batches.len(), 1);
    assert_eq!(batches[0].num_rows(), 1);
    Ok(batches[0].column(0).as_primitive::<UInt64Type>().value(0))
}

async fn read_back_all(
    store: &Arc<dyn ObjectStore>,
    path: &Path,
) -> (ParquetFile, Vec<RecordBatch>) {
    let source = ObjectStoreReader::new(Arc::clone(store), path.clone());
    let metadata = ParquetFile::open_async(
        &source,
        OpenOptions::new().with_page_index(PageIndexPolicy::Optional),
    )
    .await
    .unwrap();

    let mut reader = metadata
        .scan(ScanOptions::default())
        .unwrap()
        .into_async_reader(source);

    let mut batches = Vec::new();
    while let Some(batch) = reader.next_batch().await.unwrap() {
        batches.push(batch);
    }
    (metadata, batches)
}

async fn list_paths(store: &Arc<dyn ObjectStore>) -> Vec<Path> {
    let mut paths: Vec<Path> = store
        .list(None)
        .try_collect::<Vec<_>>()
        .await
        .unwrap()
        .into_iter()
        .map(|meta| meta.location)
        .collect();

    paths.sort();
    paths
}

fn concat_i64_column(batches: &[RecordBatch], col_idx: usize) -> Vec<i64> {
    batches
        .iter()
        .flat_map(|b| {
            b.column(col_idx)
                .as_primitive::<Int64Type>()
                .values()
                .iter()
        })
        .copied()
        .collect()
}

fn make_rich_batch() -> (SchemaRef, RecordBatch) {
    let struct_fields = Fields::from(vec![
        Field::new("score", DataType::Int32, false),
        Field::new("tag", DataType::Utf8, true),
    ]);

    let list_field = Arc::new(Field::new("item", DataType::Int32, true));

    let schema = Arc::new(Schema::new_with_metadata(
        vec![
            Field::new("b", DataType::Boolean, true),
            Field::new("i8", DataType::Int8, false),
            Field::new("i16", DataType::Int16, true),
            Field::new("i32", DataType::Int32, false),
            Field::new("i64", DataType::Int64, false),
            Field::new("u8", DataType::UInt8, false),
            Field::new("u16", DataType::UInt16, true),
            Field::new("u32", DataType::UInt32, false),
            Field::new("u64", DataType::UInt64, false),
            Field::new("f32", DataType::Float32, true),
            Field::new("f64", DataType::Float64, false),
            Field::new("str_col", DataType::Utf8, true),
            Field::new("str_view", DataType::Utf8View, true),
            Field::new("bin_col", DataType::Binary, true),
            Field::new("fsb_col", DataType::FixedSizeBinary(4), false),
            Field::new("date32", DataType::Date32, false),
            Field::new(
                "ts_utc",
                DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
                true,
            ),
            Field::new("dec128", DataType::Decimal128(10, 2), true),
            Field::new("user", DataType::Struct(struct_fields.clone()), true),
            Field::new("nums", DataType::List(Arc::clone(&list_field)), true),
        ],
        HashMap::from([("table_owner".to_string(), "analytics".to_string())]),
    ));

    let struct_arr = StructArray::new(
        struct_fields,
        vec![
            Arc::new(Int32Array::from(vec![10, 20, 30, 40])) as ArrayRef,
            Arc::new(StringArray::from(vec![
                Some("alpha"),
                None,
                Some("gamma"),
                Some("delta"),
            ])) as ArrayRef,
        ],
        None,
    );

    let mut list_builder = ListBuilder::new(Int32Builder::new());
    list_builder.values().append_value(1);
    list_builder.values().append_value(2);
    list_builder.append(true);
    list_builder.append(true); // empty list
    list_builder.append(false); // null list
    list_builder.values().append_value(9);
    list_builder.values().append_null();
    list_builder.append(true);
    let list_arr = list_builder.finish();

    let fsb = FixedSizeBinaryArray::try_from_iter([b"aaaa", b"bbbb", b"cccc", b"dddd"].into_iter())
        .unwrap();

    let dec = Decimal128Array::from(vec![Some(12345), None, Some(-999), Some(0)])
        .with_precision_and_scale(10, 2)
        .unwrap();

    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(BooleanArray::from(vec![
                Some(true),
                Some(false),
                None,
                Some(true),
            ])),
            Arc::new(Int8Array::from(vec![-1, 0, 1, 127])),
            Arc::new(Int16Array::from(vec![Some(-10), None, Some(10), Some(20)])),
            Arc::new(Int32Array::from(vec![1, 2, 3, 4])),
            Arc::new(Int64Array::from(vec![100, 200, 300, 400])),
            Arc::new(UInt8Array::from(vec![0, 1, 2, 255])),
            Arc::new(UInt16Array::from(vec![Some(1), None, Some(3), Some(65535)])),
            Arc::new(UInt32Array::from(vec![10, 20, 30, 40])),
            Arc::new(UInt64Array::from(vec![1, 2, u64::MAX - 1, u64::MAX])),
            Arc::new(Float32Array::from(vec![
                Some(1.5),
                None,
                Some(-0.25),
                Some(3.0),
            ])),
            Arc::new(Float64Array::from(vec![1.0, -2.5, 3.25, 4.5])),
            Arc::new(StringArray::from(vec![
                Some("hello"),
                Some(""),
                None,
                Some("world"),
            ])),
            Arc::new(StringViewArray::from(vec![
                Some("short"),
                Some("a_longer_string_for_view_roundtrip"),
                None,
                Some("ok"),
            ])),
            Arc::new(BinaryArray::from_opt_vec(vec![
                Some(b"\x00\x01"),
                None,
                Some(b""),
                Some(b"xyz"),
            ])),
            Arc::new(fsb),
            Arc::new(Date32Array::from(vec![0, 1, 19_000, -10])),
            Arc::new(
                TimestampMicrosecondArray::from(vec![
                    Some(1_000_000),
                    None,
                    Some(2_000_000),
                    Some(0),
                ])
                .with_timezone("UTC"),
            ),
            Arc::new(dec),
            Arc::new(struct_arr),
            Arc::new(list_arr),
        ],
    )
    .unwrap();

    (schema, batch)
}

#[tokio::test]
async fn single_file_rich_schema_roundtrip_sequential_and_parallel() {
    let (schema, batch) = make_rich_batch();

    for allow_parallel in [false, true] {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let ctx = make_context(Arc::clone(&store));

        let mut opts = TableParquetOptions::default();
        opts.global.allow_single_file_parallelism = allow_parallel;
        opts.global.created_by = format!("par1-df-test-parallel-{allow_parallel}");
        opts.key_value_metadata
            .insert("custom_key".into(), Some("custom_val".into()));

        let config = make_sink_config(
            "memory:///rich.parquet",
            Arc::clone(&schema),
            vec![],
            false,
            FileOutputMode::SingleFile,
        );

        let input =
            MemorySourceConfig::try_new_exec(&[vec![batch.clone()]], Arc::clone(&schema), None)
                .unwrap();

        let plan = create_writer_physical_plan(input, config, opts, None).unwrap();

        let written_rows = execute_plan_count(Arc::clone(&plan), ctx).await.unwrap();
        assert_eq!(written_rows, 4);

        let metrics = plan.metrics().expect("DataSinkExec should expose metrics");
        assert_eq!(metrics.sum_by_name("rows_written").unwrap().as_usize(), 4);
        assert!(metrics.sum_by_name("bytes_written").unwrap().as_usize() > 0);

        let path = Path::from("rich.parquet");
        let (meta, batches) = read_back_all(&store, &path).await;
        assert_eq!(meta.num_rows(), 4);
        assert_eq!(
            meta.properties().created_by(),
            Some(format!("par1-df-test-parallel-{allow_parallel}").as_str())
        );

        let kvs = meta.properties().key_value_metadata().unwrap_or_default();

        assert!(kvs.iter().any(|kv| kv.key() == ARROW_SCHEMA_META_KEY));
        assert!(
            kvs.iter()
                .any(|kv| kv.key() == "custom_key" && kv.value() == Some("custom_val"))
        );

        assert_eq!(meta.arrow_schema().fields(), schema.fields());
        assert_eq!(
            meta.arrow_schema()
                .metadata()
                .get("table_owner")
                .map(String::as_str),
            Some("analytics")
        );
        assert_eq!(
            meta.arrow_schema()
                .metadata()
                .get("custom_key")
                .map(String::as_str),
            Some("custom_val")
        );
        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].columns(), batch.columns());
    }
}

#[tokio::test]
async fn skip_arrow_metadata_omits_arrow_schema_key() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("label", DataType::Utf8, true),
    ]));

    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![1, 2, 3])),
            Arc::new(StringArray::from(vec![Some("a"), None, Some("c")])),
        ],
    )
    .unwrap();

    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let ctx = make_context(Arc::clone(&store));

    let mut opts = TableParquetOptions::default();
    opts.global.skip_arrow_metadata = true;
    opts.key_value_metadata
        .insert("app".into(), Some("par1".into()));

    let config = make_sink_config(
        "memory:///no_arrow_meta.parquet",
        Arc::clone(&schema),
        vec![],
        false,
        FileOutputMode::SingleFile,
    );

    let sink = Par1Sink::new(config, opts);
    let stream = Box::pin(RecordBatchStreamAdapter::new(
        Arc::clone(&schema),
        stream::iter(vec![Ok(batch.clone())]),
    ));

    let rows = sink.write_all(stream, &ctx).await.unwrap();
    assert_eq!(rows, 3);

    let (meta, batches) = read_back_all(&store, &Path::from("no_arrow_meta.parquet")).await;
    let kvs = meta.properties().key_value_metadata().unwrap_or_default();

    assert!(!kvs.iter().any(|kv| kv.key() == ARROW_SCHEMA_META_KEY));
    assert!(
        kvs.iter()
            .any(|kv| kv.key() == "app" && kv.value() == Some("par1"))
    );
    assert_eq!(meta.arrow_schema().fields(), schema.fields());
    assert_eq!(
        meta.arrow_schema()
            .metadata()
            .get("app")
            .map(String::as_str),
        Some("par1")
    );
    assert_eq!(batches.len(), 1);
    assert_eq!(batches[0].columns(), batch.columns());
}

#[tokio::test]
async fn multi_batch_row_group_splitting_sequential_parallel_and_byte_bounded() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("payload", DataType::Utf8, false),
    ]));

    // 5 batches of 7 rows each = 35 rows total.
    let batches: Vec<RecordBatch> = (0..5)
        .map(|b| {
            let start = b * 7;
            let ids: Vec<i64> = (start..start + 7).collect();
            let payloads: Vec<String> = ids
                .iter()
                .map(|id| format!("row-{id:04}-{}", "x".repeat(40)))
                .collect();

            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(ids)),
                    Arc::new(StringArray::from(payloads)),
                ],
            )
            .unwrap()
        })
        .collect();

    let expected_ids: Vec<i64> = (0..35).collect();

    // Row-bounded splitting in both sequential and parallel modes (max 10 rows/RG -> 10, 10, 10, 5).
    for allow_parallel in [false, true] {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let ctx = make_context(Arc::clone(&store));

        let mut opts = TableParquetOptions::default();
        opts.global.allow_single_file_parallelism = allow_parallel;
        opts.global.max_row_group_size = 10;
        opts.global.maximum_parallel_row_group_writers = 2;
        opts.global.maximum_buffered_record_batches_per_stream = 2;

        let config = make_sink_config(
            "memory:///split_rows.parquet",
            Arc::clone(&schema),
            vec![],
            false,
            FileOutputMode::SingleFile,
        );

        let sink = Par1Sink::new(config, opts);
        let stream = Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&schema),
            stream::iter(batches.clone().into_iter().map(Ok)),
        ));

        let count = sink.write_all(stream, &ctx).await.unwrap();
        assert_eq!(count, 35);

        let (meta, out) = read_back_all(&store, &Path::from("split_rows.parquet")).await;
        let rg_rows: Vec<i64> = meta.row_groups().map(|rg| rg.num_rows()).collect();

        assert_eq!(rg_rows, vec![10, 10, 10, 5], "parallel={allow_parallel}");
        assert_eq!(concat_i64_column(&out, 0), expected_ids);
    }

    // Exact multiple boundary (30 rows with max_row_group_size = 10 -> exactly 3 RGs, no empty trailing RG).
    {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let ctx = make_context(Arc::clone(&store));
        let exact_batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from((0..30).collect::<Vec<_>>())),
                Arc::new(StringArray::from(
                    (0..30).map(|i| format!("v{i}")).collect::<Vec<_>>(),
                )),
            ],
        )
        .unwrap();

        let mut opts = TableParquetOptions::default();
        opts.global.allow_single_file_parallelism = true;
        opts.global.max_row_group_size = 10;
        let config = make_sink_config(
            "memory:///exact_boundary.parquet",
            Arc::clone(&schema),
            vec![],
            false,
            FileOutputMode::SingleFile,
        );

        let sink = Par1Sink::new(config, opts);
        let stream = Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&schema),
            stream::iter(vec![Ok(exact_batch)]),
        ));

        assert_eq!(sink.write_all(stream, &ctx).await.unwrap(), 30);

        let (meta, out) = read_back_all(&store, &Path::from("exact_boundary.parquet")).await;
        let rg_rows: Vec<i64> = meta.row_groups().map(|rg| rg.num_rows()).collect();

        assert_eq!(rg_rows, vec![10, 10, 10]);
        assert_eq!(concat_i64_column(&out, 0), (0..30).collect::<Vec<_>>());
    }

    // Byte-bounded splitting routes cleanly through sequential writer and produces multiple row groups.
    {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let ctx = make_context(Arc::clone(&store));
        let mut opts = TableParquetOptions::default();
        opts.global.allow_single_file_parallelism = true;
        opts.global.compression = Some(DFParquetCompression::Uncompressed);
        opts.global.dictionary_enabled = Some(false);
        opts.global.max_row_group_bytes = Some(MaxRowGroupBytes::try_new(512).unwrap());

        let config = make_sink_config(
            "memory:///split_bytes.parquet",
            Arc::clone(&schema),
            vec![],
            false,
            FileOutputMode::SingleFile,
        );

        let sink = Par1Sink::new(config, opts);
        let stream = Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&schema),
            stream::iter(batches.clone().into_iter().map(Ok)),
        ));

        assert_eq!(sink.write_all(stream, &ctx).await.unwrap(), 35);

        let (meta, out) = read_back_all(&store, &Path::from("split_bytes.parquet")).await;
        assert!(
            meta.num_row_groups() > 1,
            "expected multiple row groups under 512B cap, got {}",
            meta.num_row_groups()
        );
        assert_eq!(concat_i64_column(&out, 0), expected_ids);
    }
}

#[tokio::test]
async fn hive_partitioned_writes_strip_or_keep_partition_columns() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("region", DataType::Utf8, false),
        Field::new("amount", DataType::Int32, false),
    ]));

    let b1 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![1, 2, 3])),
            Arc::new(StringArray::from(vec!["us", "eu", "us"])),
            Arc::new(Int32Array::from(vec![10, 20, 30])),
        ],
    )
    .unwrap();

    let b2 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![4, 5])),
            Arc::new(StringArray::from(vec!["apac", "eu"])),
            Arc::new(Int32Array::from(vec![40, 50])),
        ],
    )
    .unwrap();

    for keep_partition_cols in [false, true] {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let ctx = make_context(Arc::clone(&store));

        let config = make_sink_config(
            "memory:///warehouse/",
            Arc::clone(&schema),
            vec![("region".to_string(), DataType::Utf8)],
            keep_partition_cols,
            FileOutputMode::Directory,
        );

        let input = MemorySourceConfig::try_new_exec(
            &[vec![b1.clone(), b2.clone()]],
            Arc::clone(&schema),
            None,
        )
        .unwrap();

        let plan = create_writer_physical_plan(input, config, TableParquetOptions::default(), None)
            .unwrap();

        let count = execute_plan_count(plan, ctx).await.unwrap();
        assert_eq!(count, 5);

        let paths = list_paths(&store).await;
        assert_eq!(paths.len(), 3);

        let mut rows_by_region: HashMap<String, Vec<(i64, i32)>> = HashMap::new();
        for path in &paths {
            let path_str = path.as_ref();
            assert!(
                path_str.starts_with("warehouse/region=") && path_str.ends_with(".parquet"),
                "unexpected hive path: {path_str}"
            );
            let region = path_str
                .strip_prefix("warehouse/region=")
                .unwrap()
                .split('/')
                .next()
                .unwrap()
                .to_string();

            let (meta, batches) = read_back_all(&store, path).await;
            if keep_partition_cols {
                assert_eq!(meta.arrow_schema().fields().len(), 3);
                assert!(meta.arrow_schema().column_with_name("region").is_some());
            } else {
                assert_eq!(meta.arrow_schema().fields().len(), 2);
                assert!(meta.arrow_schema().column_with_name("region").is_none());
            }

            let amount_idx = meta.arrow_schema().index_of("amount").unwrap();
            let mut pairs = Vec::new();
            for batch in batches {
                let ids = batch.column(0).as_primitive::<Int64Type>();
                let amounts = batch.column(amount_idx).as_primitive::<Int32Type>();
                for row in 0..batch.num_rows() {
                    pairs.push((ids.value(row), amounts.value(row)));
                }
            }
            pairs.sort_unstable();
            rows_by_region.insert(region, pairs);
        }

        assert_eq!(rows_by_region.get("us"), Some(&vec![(1, 10), (3, 30)]));
        assert_eq!(rows_by_region.get("eu"), Some(&vec![(2, 20), (5, 50)]));
        assert_eq!(rows_by_region.get("apac"), Some(&vec![(4, 40)]));
    }
}

#[tokio::test]
async fn multi_file_directory_output_splits_across_parallel_files() {
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
    let batches: Vec<RecordBatch> = (0..6)
        .map(|i| {
            let start = i * 5;
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![Arc::new(Int64Array::from(
                    (start..start + 5).collect::<Vec<_>>(),
                ))],
            )
            .unwrap()
        })
        .collect();

    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let session_cfg = SessionConfig::new()
        .set_usize("datafusion.execution.minimum_parallel_output_files", 2)
        .set_usize("datafusion.execution.soft_max_rows_per_output_file", 10);

    let ctx = make_context_with_config(Arc::clone(&store), session_cfg);

    let config = make_sink_config(
        "memory:///parallel_dir/",
        Arc::clone(&schema),
        vec![],
        false,
        FileOutputMode::Directory,
    );

    let sink = Par1Sink::new(config, TableParquetOptions::default());
    let stream = Box::pin(RecordBatchStreamAdapter::new(
        Arc::clone(&schema),
        stream::iter(batches.into_iter().map(Ok)),
    ));

    let count = sink.write_all(stream, &ctx).await.unwrap();
    assert_eq!(count, 30);

    let paths = list_paths(&store).await;
    assert!(
        paths.len() >= 2,
        "expected multiple output files, got {paths:?}"
    );
    assert_eq!(sink.written().len(), paths.len());

    let mut all_ids = Vec::new();
    for path in &paths {
        let (_meta, file_batches) = read_back_all(&store, path).await;
        all_ids.extend(concat_i64_column(&file_batches, 0));
    }
    all_ids.sort_unstable();
    assert_eq!(all_ids, (0..30).collect::<Vec<_>>());
}

#[tokio::test]
async fn all_compression_codecs_and_data_page_versions_roundtrip() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("text", DataType::Utf8, false),
    ]));

    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from((0..200).collect::<Vec<_>>())),
            Arc::new(StringArray::from(
                (0..200)
                    .map(|i| format!("compressible-payload-{:03}-{}", i % 10, "abc".repeat(8)))
                    .collect::<Vec<_>>(),
            )),
        ],
    )
    .unwrap();

    let codecs = [
        (
            DFParquetCompression::Uncompressed,
            CompressionCodec::UNCOMPRESSED,
            DFParquetWriterVersion::V1_0,
        ),
        (
            DFParquetCompression::Snappy,
            CompressionCodec::SNAPPY,
            DFParquetWriterVersion::V1_0,
        ),
        (
            DFParquetCompression::Gzip(4),
            CompressionCodec::GZIP,
            DFParquetWriterVersion::V1_0,
        ),
        (
            DFParquetCompression::Brotli(3),
            CompressionCodec::BROTLI,
            DFParquetWriterVersion::V2_0,
        ),
        (
            DFParquetCompression::Lz4,
            CompressionCodec::LZ4,
            DFParquetWriterVersion::V1_0,
        ),
        (
            DFParquetCompression::Zstd(3),
            CompressionCodec::ZSTD,
            DFParquetWriterVersion::V2_0,
        ),
        (
            DFParquetCompression::Lz4Raw,
            CompressionCodec::LZ4_RAW,
            DFParquetWriterVersion::V2_0,
        ),
    ];

    for (idx, (df_codec, expected_wire, version)) in codecs.into_iter().enumerate() {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let ctx = make_context(Arc::clone(&store));

        let mut opts = TableParquetOptions::default();
        opts.global.compression = Some(df_codec);
        opts.global.writer_version = version;

        let url = format!("memory:///codec_{idx}.parquet");
        let config = make_sink_config(
            &url,
            Arc::clone(&schema),
            vec![],
            false,
            FileOutputMode::SingleFile,
        );

        let sink = Par1Sink::new(config, opts);
        let stream = Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&schema),
            stream::iter(vec![Ok(batch.clone())]),
        ));

        assert_eq!(sink.write_all(stream, &ctx).await.unwrap(), 200);

        let path = Path::from(format!("codec_{idx}.parquet"));
        let (meta, out) = read_back_all(&store, &path).await;
        let rg = meta.row_group(0).unwrap();
        for col_idx in 0..rg.num_columns() {
            assert_eq!(
                rg.column(ColumnSelector::Leaf(col_idx))
                    .unwrap()
                    .compression(),
                expected_wire
            );
        }
        assert_eq!(out.len(), 1);
        assert_eq!(out[0], batch);
    }
}

#[tokio::test]
async fn column_specific_options_encodings_bloom_filters_and_statistics() {
    let struct_fields = Fields::from(vec![Field::new("score", DataType::Int32, false)]);
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("metric", DataType::Float64, false),
        Field::new("name", DataType::Utf8, false),
        Field::new("no_stats", DataType::Utf8, false),
        Field::new("user", DataType::Struct(struct_fields.clone()), false),
    ]));

    let n = 120;
    let ids: Vec<i64> = (0..n).map(|i| i * 10).collect();
    let metrics: Vec<f64> = (0..n).map(|i| i as f64 * 0.5).collect();
    let names: Vec<String> = (0..n)
        .map(|i| format!("prefix_{i:04}_{}", "z".repeat(40)))
        .collect();

    let no_stats_vals: Vec<String> = (0..n).map(|i| format!("ns_{i:04}")).collect();
    let scores: Vec<i32> = (0..n).map(|i| i as i32).collect();

    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(ids)),
            Arc::new(Float64Array::from(metrics)),
            Arc::new(StringArray::from(names)),
            Arc::new(StringArray::from(no_stats_vals)),
            Arc::new(StructArray::new(
                struct_fields,
                vec![Arc::new(Int32Array::from(scores)) as ArrayRef],
                None,
            )),
        ],
    )
    .unwrap();

    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let ctx = make_context(Arc::clone(&store));

    let mut opts = TableParquetOptions::default();
    opts.global.compression = Some(DFParquetCompression::Snappy);
    opts.global.dictionary_enabled = Some(false);
    opts.global.data_page_row_count_limit = 40;
    opts.global.statistics_enabled = Some(DFParquetStatistics::Page);
    opts.global.statistics_truncate_length = Some(16);
    opts.global.column_index_truncate_length = Some(16);
    opts.global.bloom_filter_on_write = true;
    opts.global.bloom_filter_fpp = Some(0.01);
    opts.global.bloom_filter_ndv = Some(256);
    opts.global.write_row_group_number_distinct_values = true;

    opts.column_specific_options.insert(
        "id".into(),
        ParquetColumnOptions {
            encoding: Some("delta_binary_packed".into()),
            compression: Some("zstd(2)".into()),
            ..Default::default()
        },
    );
    opts.column_specific_options.insert(
        "metric".into(),
        ParquetColumnOptions {
            encoding: Some("byte_stream_split".into()),
            bloom_filter_enabled: Some(false),
            ..Default::default()
        },
    );
    opts.column_specific_options.insert(
        "name".into(),
        ParquetColumnOptions {
            encoding: Some("delta_length_byte_array".into()),
            ..Default::default()
        },
    );
    opts.column_specific_options.insert(
        "no_stats".into(),
        ParquetColumnOptions {
            statistics_enabled: Some("none".into()),
            bloom_filter_enabled: Some(false),
            ..Default::default()
        },
    );
    opts.column_specific_options.insert(
        "user.score".into(),
        ParquetColumnOptions {
            compression: Some("uncompressed".into()),
            statistics_enabled: Some("chunk".into()),
            ..Default::default()
        },
    );

    let config = make_sink_config(
        "memory:///column_opts.parquet",
        Arc::clone(&schema),
        vec![],
        false,
        FileOutputMode::SingleFile,
    );

    let sink = Par1Sink::new(config, opts);
    let stream = Box::pin(RecordBatchStreamAdapter::new(
        Arc::clone(&schema),
        stream::iter(vec![Ok(batch.clone())]),
    ));

    assert_eq!(sink.write_all(stream, &ctx).await.unwrap(), n as u64);

    let path = Path::from("column_opts.parquet");
    let (meta, out) = read_back_all(&store, &path).await;
    assert_eq!(out.len(), 1);
    assert_eq!(out[0], batch);

    let rg = meta.row_group(0).unwrap();
    // Leaf 0: id -> ZSTD + DELTA_BINARY_PACKED + Bloom filter + Page stats + distinct count
    let c_id = rg.column(ColumnSelector::Leaf(0)).unwrap();
    assert_eq!(c_id.compression(), CompressionCodec::ZSTD);
    assert!(c_id.encodings().any(|e| e == Encoding::DELTA_BINARY_PACKED));
    assert!(c_id.bloom_filter_offset().is_some());
    assert!(c_id.column_index_offset().is_some());
    assert!(c_id.offset_index_offset().is_some());
    assert_eq!(
        c_id.statistics().and_then(|s| s.distinct_count()),
        Some(n as u64)
    );

    // Leaf 1: metric -> Snappy + BYTE_STREAM_SPLIT + Bloom explicitly disabled
    let c_metric = rg.column(ColumnSelector::Leaf(1)).unwrap();
    assert_eq!(c_metric.compression(), CompressionCodec::SNAPPY);
    assert!(
        c_metric
            .encodings()
            .any(|e| e == Encoding::BYTE_STREAM_SPLIT)
    );
    assert!(c_metric.bloom_filter_offset().is_none());

    // Leaf 2: name -> DELTA_LENGTH_BYTE_ARRAY + truncated stats (<= 16 bytes)
    let c_name = rg.column(ColumnSelector::Leaf(2)).unwrap();
    assert!(
        c_name
            .encodings()
            .any(|e| e == Encoding::DELTA_LENGTH_BYTE_ARRAY)
    );
    let name_stats = c_name.statistics().expect("name should have chunk stats");
    assert!(name_stats.min_bytes().unwrap().len() <= 16);
    assert!(name_stats.max_bytes().unwrap().len() <= 16);
    assert!(c_name.column_index_offset().is_some());

    // Leaf 3: no_stats -> statistics disabled + Bloom disabled
    let c_no_stats = rg.column(ColumnSelector::Leaf(3)).unwrap();
    assert!(c_no_stats.statistics().is_none());
    assert!(c_no_stats.column_index_offset().is_none());
    assert!(c_no_stats.bloom_filter_offset().is_none());

    // Leaf 4: user.score -> UNCOMPRESSED + Chunk stats only (no Column Index)
    let c_score = rg.column(ColumnSelector::Leaf(4)).unwrap();
    assert_eq!(c_score.compression(), CompressionCodec::UNCOMPRESSED);
    assert!(c_score.statistics().is_some());
    assert!(c_score.column_index_offset().is_none());
    assert!(c_score.bloom_filter_offset().is_some());

    // Exercise the written Bloom filter via par1_arrow::reader pruning:
    // disable stats/page-index pruning so only the Bloom filter can skip the row group
    // for an in-range absent value (`id = 55`, between 0 and 1190).
    let reader_src = ObjectStoreReader::new(Arc::clone(&store), path);
    let mut pruning = PruningOptions::DECODE_ONLY;
    pruning.dictionary_pages = false;
    pruning.bloom_filters = true;
    let mut reader = AsyncParquetReader::open_with(
        reader_src,
        ScanOptions::new()
            .with_pruning(pruning)
            .with_filters(vec![ScanFilter::expr(ColumnPredicate::new(
                ColumnSelector::Name("id".into()),
                ValuePredicate::Eq(PredicateLiteral::Int64(55)),
            ))]),
    )
    .await
    .unwrap();

    let mut matched_rows = 0;
    while let Some(b) = reader.next_batch().await.unwrap() {
        matched_rows += b.num_rows();
    }
    assert_eq!(matched_rows, 0);
    assert_eq!(reader.metrics().row_groups_pruned, 1);
}

#[tokio::test]
async fn sorting_columns_written_to_footer_with_hive_partition_and_nested_column() {
    let struct_fields = Fields::from(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("b", DataType::Int32, false),
    ]);

    let schema = Arc::new(Schema::new(vec![
        Field::new("part", DataType::Utf8, false),
        Field::new("nested", DataType::Struct(struct_fields.clone()), false),
        Field::new("ts", DataType::Int64, false),
        Field::new("seq", DataType::Int32, true),
    ]));

    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(StringArray::from(vec!["p1", "p1", "p1"])),
            Arc::new(StructArray::new(
                struct_fields,
                vec![
                    Arc::new(Int32Array::from(vec![1, 2, 3])) as ArrayRef,
                    Arc::new(Int32Array::from(vec![4, 5, 6])) as ArrayRef,
                ],
                None,
            )),
            Arc::new(Int64Array::from(vec![300, 200, 100])),
            Arc::new(Int32Array::from(vec![None, Some(1), Some(2)])),
        ],
    )
    .unwrap();

    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let ctx = make_context(Arc::clone(&store));

    let config = make_sink_config(
        "memory:///sorted/",
        Arc::clone(&schema),
        vec![("part".to_string(), DataType::Utf8)],
        false,
        FileOutputMode::Directory,
    );

    let input =
        MemorySourceConfig::try_new_exec(&[vec![batch]], Arc::clone(&schema), None).unwrap();

    // Order by: part ASC (stripped partition col), ts DESC NULLS LAST, seq ASC NULLS FIRST.
    let order = LexRequirement::new(vec![
        PhysicalSortRequirement::new(
            Arc::new(Column::new("part", 0)),
            Some(SortOptions::new(false, false)),
        ),
        PhysicalSortRequirement::new(
            Arc::new(Column::new("ts", 2)),
            Some(SortOptions::new(true, false)),
        ),
        PhysicalSortRequirement::new(
            Arc::new(Column::new("seq", 3)),
            Some(SortOptions::new(false, true)),
        ),
    ])
    .unwrap();

    let plan =
        create_writer_physical_plan(input, config, TableParquetOptions::default(), Some(order))
            .unwrap();

    let count = execute_plan_count(plan, ctx).await.unwrap();
    assert_eq!(count, 3);

    let paths = list_paths(&store).await;
    assert_eq!(paths.len(), 1);

    let (meta, _) = read_back_all(&store, &paths[0]).await;
    // Writer leaves: nested.a (0), nested.b (1), ts (2), seq (3).
    assert_eq!(
        meta.row_group(0).unwrap().sorting_columns(),
        Some(
            [
                SortingColumn::new(2, true, false),
                SortingColumn::new(3, false, true),
            ]
            .as_slice()
        )
    );

    // Non-column sort expression (e.g. literal) skips sorting_columns gracefully.
    let store2: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let ctx2 = make_context(Arc::clone(&store2));
    let flat_schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int64, false)]));
    let flat_batch = RecordBatch::try_new(
        Arc::clone(&flat_schema),
        vec![Arc::new(Int64Array::from(vec![1, 2]))],
    )
    .unwrap();

    let non_col_order = LexRequirement::new(vec![PhysicalSortRequirement::new(
        Arc::new(Literal::new(ScalarValue::Int64(Some(1)))),
        Some(SortOptions::new(false, false)),
    )])
    .unwrap();

    let plan2 = create_writer_physical_plan(
        MemorySourceConfig::try_new_exec(&[vec![flat_batch]], Arc::clone(&flat_schema), None)
            .unwrap(),
        make_sink_config(
            "memory:///non_col_sort.parquet",
            flat_schema,
            vec![],
            false,
            FileOutputMode::SingleFile,
        ),
        TableParquetOptions::default(),
        Some(non_col_order),
    )
    .unwrap();

    assert_eq!(execute_plan_count(plan2, ctx2).await.unwrap(), 2);

    let (meta2, _) = read_back_all(&store2, &Path::from("non_col_sort.parquet")).await;
    assert_eq!(meta2.row_group(0).unwrap().sorting_columns(), None);
}

#[tokio::test]
async fn empty_input_stream_single_file_and_partitioned() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("part", DataType::Utf8, false),
    ]));

    // Single-file write with 0 batches produces 1 valid 0-row Parquet file in both modes.
    for allow_parallel in [false, true] {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let ctx = make_context(Arc::clone(&store));

        let mut opts = TableParquetOptions::default();
        opts.global.allow_single_file_parallelism = allow_parallel;

        let config = make_sink_config(
            "memory:///empty.parquet",
            Arc::clone(&schema),
            vec![],
            false,
            FileOutputMode::SingleFile,
        );

        let sink = Par1Sink::new(config, opts);
        let empty_stream = Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&schema),
            stream::iter(Vec::<datafusion_common::Result<RecordBatch>>::new()),
        ));

        let rows = sink.write_all(empty_stream, &ctx).await.unwrap();
        assert_eq!(rows, 0);
        assert_eq!(sink.written().len(), 1);

        let (meta, batches) = read_back_all(&store, &Path::from("empty.parquet")).await;
        assert_eq!(meta.num_rows(), 0);
        assert_eq!(meta.num_row_groups(), 0);
        assert_eq!(meta.arrow_schema().as_ref(), schema.as_ref());
        assert!(batches.is_empty());
    }

    // Hive-partitioned write with 0 batches produces 0 files.
    {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let ctx = make_context(Arc::clone(&store));
        let config = make_sink_config(
            "memory:///empty_hive/",
            Arc::clone(&schema),
            vec![("part".into(), DataType::Utf8)],
            false,
            FileOutputMode::Directory,
        );

        let sink = Par1Sink::new(config, TableParquetOptions::default());
        let empty_stream = Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&schema),
            stream::iter(Vec::<datafusion_common::Result<RecordBatch>>::new()),
        ));

        assert_eq!(sink.write_all(empty_stream, &ctx).await.unwrap(), 0);
        assert!(list_paths(&store).await.is_empty());
    }
}

#[tokio::test]
async fn rejects_unsupported_options_and_insert_ops_in_plan_creation() {
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
    let make_input =
        || MemorySourceConfig::try_new_exec(&[vec![]], Arc::clone(&schema), None).unwrap();

    let make_cfg = |insert_op| FileSinkConfig {
        insert_op,
        ..make_sink_config(
            "memory:///reject.parquet",
            Arc::clone(&schema),
            vec![],
            false,
            FileOutputMode::SingleFile,
        )
    };

    assert!(
        create_writer_physical_plan(
            make_input(),
            make_cfg(InsertOp::Overwrite),
            TableParquetOptions::default(),
            None,
        )
        .is_err()
    );
    assert!(
        create_writer_physical_plan(
            make_input(),
            make_cfg(InsertOp::Replace),
            TableParquetOptions::default(),
            None,
        )
        .is_err()
    );

    let mut enc = TableParquetOptions::default();
    enc.crypto.file_encryption = Some(ConfigFileEncryptionProperties::default());
    assert!(
        create_writer_physical_plan(make_input(), make_cfg(InsertOp::Append), enc, None).is_err()
    );

    let mut dec = TableParquetOptions::default();
    dec.crypto.file_decryption = Some(ConfigFileDecryptionProperties::default());
    assert!(
        create_writer_physical_plan(make_input(), make_cfg(InsertOp::Append), dec, None).is_err()
    );

    let mut factory = TableParquetOptions::default();
    factory.crypto.factory_id = Some("test-kms".into());
    assert!(
        create_writer_physical_plan(make_input(), make_cfg(InsertOp::Append), factory, None)
            .is_err()
    );

    let mut cdc = TableParquetOptions::default();
    cdc.global.content_defined_chunking = ParquetCdcOptions {
        enabled: true,
        ..Default::default()
    };
    assert!(
        create_writer_physical_plan(make_input(), make_cfg(InsertOp::Append), cdc, None).is_err()
    );

    for bad_enc in [
        DFParquetEncoding::Alp,
        DFParquetEncoding::BitPacked,
        DFParquetEncoding::Rle,
        DFParquetEncoding::PlainDictionary,
        DFParquetEncoding::RleDictionary,
    ] {
        let mut opts = TableParquetOptions::default();
        opts.global.encoding = Some(bad_enc);
        assert!(
            create_writer_physical_plan(make_input(), make_cfg(InsertOp::Append), opts, None)
                .is_err(),
            "expected error for encoding {bad_enc}"
        );
    }
}

#[tokio::test]
async fn write_failure_aborts_without_publishing_partial_file() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("data", DataType::Utf8, false),
    ]));

    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from((0..500).collect::<Vec<_>>())),
            Arc::new(StringArray::from(
                (0..500)
                    .map(|i| format!("payload-{i:06}-{}", "q".repeat(64)))
                    .collect::<Vec<_>>(),
            )),
        ],
    )
    .unwrap();

    // Exhaust a tiny memory pool in both sequential and parallel modes.
    for allow_parallel in [false, true] {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let runtime = Arc::new(
            RuntimeEnvBuilder::new()
                .with_memory_pool(Arc::new(GreedyMemoryPool::new(16)))
                .build()
                .unwrap(),
        );

        runtime.register_object_store(
            ObjectStoreUrl::parse("memory://").unwrap().as_ref(),
            Arc::clone(&store),
        );
        let ctx = Arc::new(TaskContext::default().with_runtime(runtime));

        let mut opts = TableParquetOptions::default();
        opts.global.allow_single_file_parallelism = allow_parallel;

        let config = make_sink_config(
            "memory:///oom.parquet",
            Arc::clone(&schema),
            vec![],
            false,
            FileOutputMode::SingleFile,
        );

        let sink = Par1Sink::new(config, opts);
        let stream = Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&schema),
            stream::iter(vec![Ok(batch.clone())]),
        ));

        let err = sink.write_all(stream, &ctx).await.unwrap_err();
        assert!(
            matches!(
                err,
                datafusion_common::DataFusionError::ResourcesExhausted(_)
            ),
            "expected ResourcesExhausted, got {err}"
        );
        assert!(
            list_paths(&store).await.is_empty(),
            "failed write must not publish partial object (parallel={allow_parallel})"
        );
        assert!(sink.written().is_empty());
    }
    // Non-nullable violation in a batch aborts write in both sequential and parallel modes.
    for allow_parallel in [false, true] {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let ctx = make_context(Arc::clone(&store));
        let mut opts = TableParquetOptions::default();
        opts.global.allow_single_file_parallelism = allow_parallel;

        let target_schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
        let nullable_schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, true)]));
        let bad_batch = RecordBatch::try_new(
            nullable_schema,
            vec![Arc::new(Int64Array::from(vec![Some(1), None, Some(3)]))],
        )
        .unwrap();

        let config = make_sink_config(
            "memory:///bad_null.parquet",
            Arc::clone(&target_schema),
            vec![],
            false,
            FileOutputMode::SingleFile,
        );

        let sink = Par1Sink::new(config, opts);
        let stream = Box::pin(RecordBatchStreamAdapter::new(
            target_schema,
            stream::iter(vec![Ok(bad_batch)]),
        ));

        assert!(sink.write_all(stream, &ctx).await.is_err());
        assert!(
            list_paths(&store).await.is_empty(),
            "non-nullable write failure must not publish partial object (parallel={allow_parallel})"
        );
        assert!(sink.written().is_empty());
    }
}

#[tokio::test]
async fn interspersed_empty_batches_roundtrip_sequential_and_parallel() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("v", DataType::Utf8, true),
    ]));

    let empty = RecordBatch::new_empty(Arc::clone(&schema));
    let b1 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![1, 2])),
            Arc::new(StringArray::from(vec![Some("a"), None])),
        ],
    )
    .unwrap();

    let b2 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![3, 4])),
            Arc::new(StringArray::from(vec![Some("c"), Some("d")])),
        ],
    )
    .unwrap();

    for allow_parallel in [false, true] {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let ctx = make_context(Arc::clone(&store));
        let mut opts = TableParquetOptions::default();
        opts.global.allow_single_file_parallelism = allow_parallel;

        let config = make_sink_config(
            "memory:///interspersed.parquet",
            Arc::clone(&schema),
            vec![],
            false,
            FileOutputMode::SingleFile,
        );

        let sink = Par1Sink::new(config, opts);
        let stream = Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&schema),
            stream::iter(vec![
                Ok(empty.clone()),
                Ok(b1.clone()),
                Ok(empty.clone()),
                Ok(b2.clone()),
                Ok(empty.clone()),
            ]),
        ));

        assert_eq!(sink.write_all(stream, &ctx).await.unwrap(), 4);

        let (meta, batches) = read_back_all(&store, &Path::from("interspersed.parquet")).await;
        assert_eq!(meta.num_rows(), 4);
        assert_eq!(concat_i64_column(&batches, 0), vec![1, 2, 3, 4]);
    }
}

#[test]
fn display_formats_include_par1_sink_name() {
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
    let config = make_sink_config(
        "memory:///display.parquet",
        Arc::clone(&schema),
        vec![],
        false,
        FileOutputMode::SingleFile,
    );

    let sink = Par1Sink::new(config.clone(), TableParquetOptions::default());

    struct Wrap<'a>(&'a Par1Sink, DisplayFormatType);
    impl std::fmt::Display for Wrap<'_> {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            self.0.fmt_as(self.1, f)
        }
    }

    let default_str = Wrap(&sink, DisplayFormatType::Default).to_string();
    assert!(default_str.starts_with("Par1Sink(file_groups="));
    assert_eq!(Wrap(&sink, DisplayFormatType::TreeRender).to_string(), "");

    let plan = create_writer_physical_plan(
        MemorySourceConfig::try_new_exec(&[vec![]], schema, None).unwrap(),
        config,
        TableParquetOptions::default(),
        None,
    )
    .unwrap();

    let rendered = displayable(plan.as_ref()).indent(true).to_string();
    assert!(rendered.contains("DataSinkExec: sink=Par1Sink("));
}

fn delayed_error_stream(
    schema: SchemaRef,
    batches: Vec<RecordBatch>,
    error_message: &'static str,
) -> SendableRecordBatchStream {
    let iter = batches.into_iter();
    let s = stream::unfold((iter, false), move |(mut iter, errored)| async move {
        if errored {
            return None;
        }
        if let Some(batch) = iter.next() {
            return Some((Ok(batch), (iter, false)));
        }
        // Yield several times so already-opened or rotated file writers drain
        // their channels before the upstream error arrives.
        for _ in 0..16 {
            tokio::task::yield_now().await;
        }
        Some((
            Err(DataFusionError::Execution(error_message.to_string())),
            (iter, true),
        ))
    });
    Box::pin(RecordBatchStreamAdapter::new(schema, s))
}

#[tokio::test]
async fn upstream_stream_error_aborts_single_file_write_without_publishing() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("name", DataType::Utf8, true),
    ]));

    let valid_batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![1, 2, 3])),
            Arc::new(StringArray::from(vec![Some("a"), None, Some("c")])),
        ],
    )
    .unwrap();

    for allow_parallel in [false, true] {
        // Error after a valid 3-row batch.
        {
            let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
            let ctx = make_context(Arc::clone(&store));

            let mut opts = TableParquetOptions::default();
            opts.global.allow_single_file_parallelism = allow_parallel;

            let config = make_sink_config(
                "memory:///single_upstream_err.parquet",
                Arc::clone(&schema),
                vec![],
                false,
                FileOutputMode::Automatic,
            );

            let sink = Par1Sink::new(config, opts);
            let stream = delayed_error_stream(
                Arc::clone(&schema),
                vec![valid_batch.clone()],
                "upstream single-file failure",
            );

            let err = sink.write_all(stream, &ctx).await.unwrap_err();
            assert!(
                err.to_string().contains("upstream single-file failure"),
                "expected upstream error, got {err} (parallel={allow_parallel})"
            );
            assert!(
                list_paths(&store).await.is_empty(),
                "upstream error must not publish partial file (parallel={allow_parallel})"
            );
            assert!(sink.written().is_empty());
        }

        // Immediate error before any valid batch must not publish an empty file.
        {
            let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
            let ctx = make_context(Arc::clone(&store));

            let mut opts = TableParquetOptions::default();
            opts.global.allow_single_file_parallelism = allow_parallel;

            let config = make_sink_config(
                "memory:///single_immediate_err.parquet",
                Arc::clone(&schema),
                vec![],
                false,
                FileOutputMode::SingleFile,
            );

            let sink = Par1Sink::new(config, opts);
            let stream =
                delayed_error_stream(Arc::clone(&schema), vec![], "immediate single-file failure");

            let err = sink.write_all(stream, &ctx).await.unwrap_err();
            assert!(
                err.to_string().contains("immediate single-file failure"),
                "expected upstream error, got {err} (parallel={allow_parallel})"
            );
            assert!(
                list_paths(&store).await.is_empty(),
                "immediate upstream error must not publish empty file (parallel={allow_parallel})"
            );
            assert!(sink.written().is_empty());
        }
    }
}

#[tokio::test]
async fn upstream_stream_error_aborts_hive_partitioned_writes_without_publishing() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("region", DataType::Utf8, false),
        Field::new("amount", DataType::Int32, false),
    ]));

    let valid_batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![1, 2, 3])),
            Arc::new(StringArray::from(vec!["us", "eu", "apac"])),
            Arc::new(Int32Array::from(vec![10, 20, 30])),
        ],
    )
    .unwrap();

    for allow_parallel in [false, true] {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let ctx = make_context(Arc::clone(&store));

        let mut opts = TableParquetOptions::default();
        opts.global.allow_single_file_parallelism = allow_parallel;

        let config = make_sink_config(
            "memory:///hive_upstream_err/",
            Arc::clone(&schema),
            vec![("region".to_string(), DataType::Utf8)],
            false,
            FileOutputMode::Directory,
        );

        let sink = Par1Sink::new(config, opts);
        let stream = delayed_error_stream(
            Arc::clone(&schema),
            vec![valid_batch.clone()],
            "upstream hive failure",
        );

        let err = sink.write_all(stream, &ctx).await.unwrap_err();
        assert!(
            err.to_string().contains("upstream hive failure"),
            "expected upstream error, got {err} (parallel={allow_parallel})"
        );
        assert!(
            list_paths(&store).await.is_empty(),
            "upstream error must not publish partial hive files (parallel={allow_parallel})"
        );
        assert!(sink.written().is_empty());
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rotated_files_are_visible_before_eof_and_recorded_on_later_error() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("payload", DataType::Utf8, false),
    ]));

    let batch0 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![0, 1, 2])),
            Arc::new(StringArray::from(vec!["r0", "r1", "r2"])),
        ],
    )
    .unwrap();

    let batch1 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![3, 4, 5])),
            Arc::new(StringArray::from(vec!["r3", "r4", "r5"])),
        ],
    )
    .unwrap();

    for allow_parallel in [false, true] {
        for part_size in [32, 10 * 1024 * 1024] {
            let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
            // With `minimum_parallel_output_files = 1` and
            // `soft_max_rows_per_output_file = 3`, `batch0` fills file 0 and
            // `batch1` rotates file 0 (closing its channel) before the next poll
            // returns an upstream error.
            let session_cfg = SessionConfig::new()
                .set_usize("datafusion.execution.minimum_parallel_output_files", 1)
                .set_usize(
                    "datafusion.execution.objectstore_writer_buffer_size",
                    part_size,
                )
                .set_usize("datafusion.execution.soft_max_rows_per_output_file", 3);
            let ctx = make_context_with_config(Arc::clone(&store), session_cfg);

            let mut opts = TableParquetOptions::default();
            opts.global.allow_single_file_parallelism = allow_parallel;

            let config = make_sink_config(
                "memory:///rotate_upstream_err/",
                Arc::clone(&schema),
                vec![],
                false,
                FileOutputMode::Directory,
            );

            let sink = Par1Sink::new(config, opts);
            // Keep the input open until the first file has actually been published.
            let check_store = Arc::clone(&store);
            let batches = stream::iter([Ok(batch0.clone()), Ok(batch1.clone())]);
            let error = stream::once(async move {
                tokio::time::timeout(std::time::Duration::from_secs(5), async {
                    while list_paths(&check_store).await.is_empty() {
                        tokio::task::yield_now().await;
                    }
                })
                .await
                .expect("rotated file should not wait for end of input");
                Err(DataFusionError::Execution(
                    "upstream rotation failure".into(),
                ))
            });
            let stream = Box::pin(RecordBatchStreamAdapter::new(
                Arc::clone(&schema),
                batches.chain(error),
            ));
            let err = sink.write_all(stream, &ctx).await.unwrap_err();
            assert!(err.to_string().contains("upstream rotation failure"));
            let paths = list_paths(&store).await;
            let written = sink.written();
            assert!(!paths.is_empty());
            assert_eq!(written.len(), paths.len());
            let mut ids = Vec::new();
            for path in &paths {
                assert_eq!(written[path].num_rows(), 3);
                let (_, batches) = read_back_all(&store, path).await;
                for batch in batches {
                    ids.extend_from_slice(batch.column(0).as_primitive::<Int64Type>().values());
                }
            }
            ids.sort_unstable();
            assert!(ids == [0, 1, 2] || ids == [0, 1, 2, 3, 4, 5]);
        }
    }
}

fn make_sized_batch(
    schema: &SchemaRef,
    start_id: i64,
    rows: usize,
    payload_len: usize,
) -> RecordBatch {
    let ids: Vec<i64> = (start_id..start_id + rows as i64).collect();
    let payloads: Vec<String> = (0..rows)
        .map(|i| {
            let mut s = format!("{:08x}", start_id as usize + i);
            while s.len() < payload_len {
                s.push_str("0123456789abcdef");
            }
            s.truncate(payload_len);
            s
        })
        .collect();
    RecordBatch::try_new(
        Arc::clone(schema),
        vec![
            Arc::new(Int64Array::from(ids)),
            Arc::new(StringArray::from(payloads)),
        ],
    )
    .unwrap()
}

#[tokio::test]
async fn rotated_files_release_memory_without_disk_spill() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("payload", DataType::Utf8, false),
    ]));

    // 32 batches x 1024 rows x ~256 B (~256 KiB each, ~8 MiB total) rotated into
    // ~16 small (< 10 MiB part_size) files under a 4 MiB pool.
    let batch_count = 32usize;
    let rows_per_batch = 1024usize;
    let batches: Vec<RecordBatch> = (0..batch_count)
        .map(|b| make_sized_batch(&schema, (b * rows_per_batch) as i64, rows_per_batch, 256))
        .collect();
    let expected_rows = (batch_count * rows_per_batch) as u64;
    let expected_id_sum: i64 = (0..expected_rows as i64).sum();

    for allow_parallel in [false, true] {
        for multipart in [false, true] {
            for use_fair_pool in [false, true] {
                let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
                let pool: Arc<dyn MemoryPool> = if use_fair_pool {
                    Arc::new(FairSpillPool::new(4 * 1024 * 1024))
                } else {
                    Arc::new(GreedyMemoryPool::new(4 * 1024 * 1024))
                };
                let runtime = Arc::new(
                    RuntimeEnvBuilder::new()
                        .with_memory_pool(Arc::clone(&pool))
                        .with_disk_manager_builder(
                            DiskManagerBuilder::default().with_mode(DiskManagerMode::Disabled),
                        )
                        .build()
                        .unwrap(),
                );
                runtime.register_object_store(
                    ObjectStoreUrl::parse("memory://").unwrap().as_ref(),
                    Arc::clone(&store),
                );
                let session_cfg = SessionConfig::new()
                    .set_usize("datafusion.execution.minimum_parallel_output_files", 2)
                    .set_usize(
                        "datafusion.execution.objectstore_writer_buffer_size",
                        if multipart {
                            64 * 1024
                        } else {
                            10 * 1024 * 1024
                        },
                    )
                    .set_usize(
                        "datafusion.execution.soft_max_rows_per_output_file",
                        rows_per_batch * 2,
                    );
                let ctx = Arc::new(
                    TaskContext::default()
                        .with_session_config(session_cfg)
                        .with_runtime(Arc::clone(&runtime)),
                );

                let mut opts = TableParquetOptions::default();
                opts.global.allow_single_file_parallelism = allow_parallel;
                opts.global.compression = Some(DFParquetCompression::Uncompressed);
                opts.global.max_row_group_size = rows_per_batch;

                let config = make_sink_config(
                    "memory:///bounded_rotation/",
                    Arc::clone(&schema),
                    vec![],
                    false,
                    FileOutputMode::Directory,
                );

                let sink = Par1Sink::new(config, opts);
                let stream = Box::pin(RecordBatchStreamAdapter::new(
                    Arc::clone(&schema),
                    stream::iter(batches.clone().into_iter().map(Ok)),
                ));

                let written_rows = sink.write_all(stream, &ctx).await.unwrap();
                assert_eq!(written_rows, expected_rows);
                assert_eq!(
                    pool.reserved(),
                    0,
                    "pool reservations must drain to zero (parallel={allow_parallel}, fair={use_fair_pool})"
                );
                let paths = list_paths(&store).await;
                assert!(
                    paths.len() >= 8,
                    "expected multiple rotated files, got {}",
                    paths.len()
                );
                assert_eq!(sink.written().len(), paths.len());

                let mut read_rows = 0u64;
                let mut id_sum = 0i64;
                for path in &paths {
                    let (_, file_batches) = read_back_all(&store, path).await;
                    for batch in file_batches {
                        read_rows += batch.num_rows() as u64;
                        let ids = batch.column(0).as_primitive::<Int64Type>();
                        for i in 0..ids.len() {
                            id_sum += ids.value(i);
                        }
                    }
                }
                assert_eq!(read_rows, expected_rows);
                assert_eq!(id_sum, expected_id_sum);
            }
        }
    }
}
