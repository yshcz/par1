//! Unit tests for morsel planning, pruning, and decode execution.

use arrow_array::{Date64Array, Int32Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use datafusion_common::Statistics;
use datafusion_common::stats::Precision;
use datafusion_execution::cache::cache_manager::{
    CachedFileMetadataEntry, DEFAULT_METADATA_CACHE_LIMIT,
};
use datafusion_execution::cache::default_cache::DefaultCache;
use datafusion_expr::Operator;
use datafusion_physical_expr::expressions::{BinaryExpr, DynamicFilterPhysicalExpr, col, lit};
use datafusion_physical_expr_adapter::DefaultPhysicalExprAdapterFactory;
use datafusion_physical_expr_common::sort_expr::{LexOrdering, PhysicalSortExpr};
use object_store::memory::InMemory;
use object_store::path::Path;
use object_store::{ObjectStore, ObjectStoreExt};
use par1_arrow::writer::{BloomFilterOptions, ParquetWriter, WriteOptions};
use par1_format::metadata::{
    ColumnChunkMetadata, DecodedFooter, FileMetadata, FileProperties, RowGroupMetadata,
};
use par1_format::schema::{GroupType, PrimitiveType, SchemaDescriptor, SchemaType};
use par1_format::types::Repetition;

use std::ops::Range;
use std::sync::{Arc, Mutex};

use bytes::Bytes;
use datafusion_common::parquet_config::RowGroupRangeAssignment;
use datafusion_datasource::morsel::Morselizer;
use datafusion_datasource::{FileRange, PartitionedFile, TableSchema};
use datafusion_physical_expr::projection::ProjectionExprs;
use datafusion_physical_plan::metrics::{ExecutionPlanMetricsSet, MetricValue};
use futures::StreamExt;
use futures::stream::BoxStream;
use object_store::ObjectMeta;
use par1_arrow::reader::{
    AdaptiveFeedback, ColumnSelector, OpenOptions, ParquetFile, SchemaOptions,
};
use par1_format::types::PhysicalType;

use crate::options::Par1Options;
use crate::reader::metadata::InFlightMetadataLoads;

use super::*;

fn write_test_parquet(batches: &[RecordBatch], max_rg_rows: usize) -> Bytes {
    let opts = WriteOptions::new().with_max_row_group_rows(Some(max_rg_rows));
    write_test_parquet_with_options(batches, opts)
}

fn write_test_parquet_with_options(batches: &[RecordBatch], opts: WriteOptions) -> Bytes {
    let schema = batches[0].schema();
    let mut buf = Vec::new();
    let mut writer = ParquetWriter::try_new_with(&mut buf, schema, opts).unwrap();
    for batch in batches {
        writer.write(batch).unwrap();
    }

    writer.finish().unwrap();

    Bytes::from(buf)
}

async fn put_file(store: &Arc<dyn ObjectStore>, name: &str, data: Bytes) -> PartitionedFile {
    let size = data.len() as u64;
    store.put(&Path::from(name), data.into()).await.unwrap();
    PartitionedFile::new(name.to_string(), size)
}

async fn drive_morselizer(
    morselizer: &Par1Morselizer,
    file: PartitionedFile,
) -> Result<Vec<RecordBatch>> {
    let mut planners = vec![morselizer.plan_file(file)?];
    let mut batches = Vec::new();
    while let Some(planner) = planners.pop() {
        let Some(mut plan) = planner.plan()? else {
            continue;
        };

        for morsel in plan.take_morsels() {
            let mut stream = morsel.into_stream();
            while let Some(batch) = stream.next().await {
                batches.push(batch?);
            }
        }
        for child in plan.take_ready_planners().into_iter().rev() {
            planners.push(child);
        }

        if let Some(pending) = plan.take_pending_planner() {
            planners.push(pending.await?);
        }
    }
    Ok(batches)
}

fn make_morselizer(
    store: Arc<dyn ObjectStore>,
    schema: SchemaRef,
    options: Par1Options,
) -> Par1Morselizer {
    let table_schema = TableSchema::from(Arc::clone(&schema));
    let indices: Vec<usize> = (0..schema.fields().len()).collect();
    let projection = ProjectionExprs::from_indices(&indices, &schema);
    Par1Morselizer {
        partition_index: 0,
        config: Arc::new(ScanConfig {
            table_schema,
            projection,
            predicate: None,
            batch_size: 1024,
            limit: None,
            options,
            metadata_size_hint: None,
            expr_adapter_factory: Arc::new(DefaultPhysicalExprAdapterFactory),
            reverse_row_groups: false,
            sort_order_for_reorder: None,
        }),
        shared: Arc::new(ScanSharedState {
            object_store: store,
            file_metadata_cache: None,
            inflight_metadata: Arc::new(InFlightMetadataLoads::new()),
            adaptive_feedback: Arc::new(Mutex::new(AdaptiveFeedback::new())),
        }),
        metrics: ExecutionPlanMetricsSet::new(),
    }
}

fn config_mut(m: &mut Par1Morselizer) -> &mut ScanConfig {
    Arc::make_mut(&mut m.config)
}

fn shared_mut(m: &mut Par1Morselizer) -> &mut ScanSharedState {
    Arc::make_mut(&mut m.shared)
}

fn make_rg_file(data_off: i64, dict_off: Option<i64>, compressed_size: i64) -> ParquetFile {
    let leaf = SchemaType::Primitive(Arc::new(
        PrimitiveType::builder("c", PhysicalType::INT32)
            .with_repetition(Repetition::REQUIRED)
            .build()
            .unwrap(),
    ));
    let root = GroupType::builder("root")
        .with_fields(vec![leaf])
        .build()
        .unwrap();
    let schema = Arc::new(SchemaDescriptor::new(root));

    let col = ColumnChunkMetadata::default()
        .with_data_page_offset(data_off)
        .with_dictionary_page_offset(dict_off)
        .with_total_compressed_size(compressed_size);

    let mut rg = RowGroupMetadata::default();
    rg.push_column(col);

    let props = FileProperties::new(2, 0, None, None, None);
    let footer = DecodedFooter::new(props, schema, Arc::from([rg]));
    ParquetFile::from_metadata(FileMetadata::from(footer), 10_000, SchemaOptions::new()).unwrap()
}

#[test]
fn row_group_in_range_start_offset_and_midpoint_partition_cleanly() {
    // Normal layout: dict precedes data page.
    let file_normal = make_rg_file(200, Some(100), 400);
    let rg_normal = file_normal.row_group(0).unwrap();
    // StartOffset = 100; Midpoint = min(100, 200) + 200 = 300.
    assert!(row_group_in_range(
        &rg_normal,
        &FileRange { start: 0, end: 250 },
        RowGroupRangeAssignment::StartOffset
    ));
    assert!(!row_group_in_range(
        &rg_normal,
        &FileRange { start: 0, end: 250 },
        RowGroupRangeAssignment::Midpoint
    ));
    assert!(row_group_in_range(
        &rg_normal,
        &FileRange {
            start: 250,
            end: 500
        },
        RowGroupRangeAssignment::Midpoint
    ));

    // Dictionary page placed AFTER first data page:
    // StartOffset keeps dict offset (350); Midpoint ignores it and uses min(350, 100) + 200 = 300.
    let file_dict_after = make_rg_file(100, Some(350), 400);
    let rg_dict_after = file_dict_after.row_group(0).unwrap();
    assert!(row_group_in_range(
        &rg_dict_after,
        &FileRange {
            start: 320,
            end: 500
        },
        RowGroupRangeAssignment::StartOffset
    ));
    assert!(row_group_in_range(
        &rg_dict_after,
        &FileRange { start: 0, end: 320 },
        RowGroupRangeAssignment::Midpoint
    ));
    assert!(!row_group_in_range(
        &rg_dict_after,
        &FileRange {
            start: 320,
            end: 500
        },
        RowGroupRangeAssignment::Midpoint
    ));

    // Adjacent ranges cover every RG exactly once (no gaps, no overlap).
    let split = 300;
    let r0 = FileRange {
        start: 0,
        end: split,
    };

    let r1 = FileRange {
        start: split,
        end: 1000,
    };

    for assignment in [
        RowGroupRangeAssignment::StartOffset,
        RowGroupRangeAssignment::Midpoint,
    ] {
        for rg in [&rg_normal, &rg_dict_after] {
            let in_r0 = row_group_in_range(rg, &r0, assignment);
            let in_r1 = row_group_in_range(rg, &r1, assignment);
            assert_ne!(in_r0, in_r1, "RG must belong to exactly one adjacent range");
        }
    }
}

#[tokio::test]
async fn morselizer_reads_reordered_reversed_limited_and_projection_none() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("tag", DataType::Utf8, false),
    ]));

    let rg0 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![20, 21, 22, 23])),
            Arc::new(StringArray::from(vec!["b", "b", "b", "b"])),
        ],
    )
    .unwrap();

    let rg1 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![10, 11, 12, 13])),
            Arc::new(StringArray::from(vec!["a", "a", "a", "a"])),
        ],
    )
    .unwrap();

    let rg2 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![30, 31, 32, 33])),
            Arc::new(StringArray::from(vec!["c", "c", "c", "c"])),
        ],
    )
    .unwrap();

    let data = write_test_parquet(&[rg0, rg1, rg2], 4);
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let file = put_file(&store, "multi_rg.parquet", data).await;
    let file_size = file.object_meta.size as usize;

    // 1. Reorder by id ASC -> RG order [1, 0, 2] -> ids [10..13, 20..23, 30..33].
    let mut m = make_morselizer(Arc::clone(&store), Arc::clone(&schema), Par1Options::new());
    config_mut(&mut m).sort_order_for_reorder = LexOrdering::new(vec![PhysicalSortExpr {
        expr: col("id", &schema).unwrap(),
        options: arrow_schema::SortOptions {
            descending: false,
            nulls_first: false,
        },
    }]);
    let batches = drive_morselizer(&m, file.clone()).await.unwrap();
    let ids: Vec<i32> = batches
        .iter()
        .flat_map(|b| {
            b.column(0)
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap()
                .values()
                .iter()
                .copied()
        })
        .collect();

    assert_eq!(ids, vec![10, 11, 12, 13, 20, 21, 22, 23, 30, 31, 32, 33]);
    assert_eq!(
        m.metrics
            .clone_inner()
            .sum_by_name("bytes_processed")
            .map(|v| v.as_usize()),
        Some(file_size)
    );
    assert!(
        m.metrics
            .clone_inner()
            .sum_by_name("bytes_scanned")
            .map(|v| v.as_usize())
            .unwrap_or(0)
            > 0
    );

    // 2. Reorder DESC + reverse_row_groups -> RG order [2, 0, 1] -> [30..33, 20..23, 10..13].
    let mut m_desc = make_morselizer(Arc::clone(&store), Arc::clone(&schema), Par1Options::new());
    config_mut(&mut m_desc).sort_order_for_reorder = LexOrdering::new(vec![PhysicalSortExpr {
        expr: col("id", &schema).unwrap(),
        options: arrow_schema::SortOptions {
            descending: true,
            nulls_first: false,
        },
    }]);
    config_mut(&mut m_desc).reverse_row_groups = true;
    let batches_desc = drive_morselizer(&m_desc, file.clone()).await.unwrap();
    let ids_desc: Vec<i32> = batches_desc
        .iter()
        .flat_map(|b| {
            b.column(0)
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap()
                .values()
                .iter()
                .copied()
        })
        .collect();

    assert_eq!(
        ids_desc,
        vec![30, 31, 32, 33, 20, 21, 22, 23, 10, 11, 12, 13]
    );

    // 3. Limit = 5 -> stops after 5 rows, prunes RG 2 via LimitReached, credits full bytes_processed.
    let mut m_lim = make_morselizer(Arc::clone(&store), Arc::clone(&schema), Par1Options::new());
    config_mut(&mut m_lim).limit = Some(5);
    let batches_lim = drive_morselizer(&m_lim, file.clone()).await.unwrap();
    let total_rows: usize = batches_lim.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(total_rows, 5);
    assert_eq!(
        m_lim
            .metrics
            .clone_inner()
            .sum_by_name("bytes_processed")
            .map(|v| v.as_usize()),
        Some(file_size)
    );

    // 4. Columns::None (COUNT(*)): empty projection still yields 12 total rows.
    let mut m_count = make_morselizer(Arc::clone(&store), Arc::clone(&schema), Par1Options::new());
    config_mut(&mut m_count).projection = ProjectionExprs::from_indices(&[], &schema);
    let batches_count = drive_morselizer(&m_count, file).await.unwrap();
    let counted_rows: usize = batches_count.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(counted_rows, 12);
    assert!(batches_count.iter().all(|b| b.num_columns() == 0));
}

#[tokio::test]
async fn morselizer_handles_zero_row_file_and_metadata_cache_hit() {
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
    let empty = RecordBatch::new_empty(Arc::clone(&schema));
    let data = write_test_parquet(&[empty], 16);
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let file = put_file(&store, "empty.parquet", data).await;
    let file_size = file.object_meta.size as usize;

    let cache: Arc<FileMetadataCache> = Arc::new(
        DefaultCache::<Path, CachedFileMetadataEntry>::new(DEFAULT_METADATA_CACHE_LIMIT),
    );

    let mut m = make_morselizer(Arc::clone(&store), Arc::clone(&schema), Par1Options::new());
    shared_mut(&mut m).file_metadata_cache = Some(Arc::clone(&cache));

    let batches = drive_morselizer(&m, file.clone()).await.unwrap();
    assert!(batches.is_empty());
    assert_eq!(cache.len(), 1, "metadata cache must be populated on miss");
    assert_eq!(
        m.metrics
            .clone_inner()
            .sum_by_name("bytes_processed")
            .map(|v| v.as_usize()),
        Some(file_size)
    );

    // Second plan hits FileMetadataCache synchronously (no pending I/O future).
    let planner = m.plan_file(file).unwrap();
    let plan = planner.plan().unwrap().expect("PruneFile -> PrepareScan");
    assert!(
        !plan.has_io_future(),
        "cache hit must transition synchronously without scheduling I/O"
    );
}

#[tokio::test]
async fn morselizer_dynamic_filter_pruning_and_adaptive_feedback_handoff() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int32, false),
        Field::new("v", DataType::Int32, false),
    ]));

    let rg0 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from((0..64).collect::<Vec<_>>())),
            Arc::new(Int32Array::from(vec![1; 64])),
        ],
    )
    .unwrap();

    let rg1 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from((1000..1064).collect::<Vec<_>>())),
            Arc::new(Int32Array::from(vec![2; 64])),
        ],
    )
    .unwrap();

    let data = write_test_parquet(&[rg0, rg1], 64);
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let file1 = put_file(&store, "f1.parquet", data.clone()).await;
    let file2 = put_file(&store, "f2.parquet", data).await;

    // Dynamic filter tightened to `k < 10`: RG 1 (min 1000) is pruned dynamically.
    let col_k = col("k", &schema).unwrap();
    let dyn_expr = Arc::new(DynamicFilterPhysicalExpr::new(
        vec![Arc::clone(&col_k)],
        lit(true),
    ));

    dyn_expr
        .update(Arc::new(BinaryExpr::new(
            Arc::clone(&col_k),
            Operator::Lt,
            lit(10i32),
        )))
        .unwrap();

    let shared_fb = Arc::new(Mutex::new(AdaptiveFeedback::new()));
    let mut m = make_morselizer(Arc::clone(&store), Arc::clone(&schema), Par1Options::new());
    config_mut(&mut m).predicate = Some(Arc::clone(&dyn_expr) as Arc<dyn PhysicalExpr>);
    shared_mut(&mut m).adaptive_feedback = Arc::clone(&shared_fb);

    let batches1 = drive_morselizer(&m, file1).await.unwrap();
    let rows1: usize = batches1.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(rows1, 10);

    // AdaptiveFeedback was merged back after file 1 completed.
    assert!(
        !shared_fb.lock().unwrap().is_empty(),
        "adaptive feedback must be captured after filtered file scan"
    );

    // File 2 consumes the warm AdaptiveFeedback snapshot cleanly.
    let batches2 = drive_morselizer(&m, file2).await.unwrap();
    let rows2: usize = batches2.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(rows2, 10);

    // File-level statistics pruning: FilePruner skips file before footer I/O.
    let mut pruned_file = PartitionedFile::new("pruned_by_stats.parquet", 4096);
    let mut stats = Statistics::new_unknown(&schema);
    stats.column_statistics[0].min_value = Precision::Exact(ScalarValue::Int32(Some(500)));
    stats.column_statistics[0].max_value = Precision::Exact(ScalarValue::Int32(Some(600)));
    pruned_file.statistics = Some(Arc::new(stats));

    // Even though the object does not exist in `store`, FilePruner skips it
    // cleanly without opening the footer and credits full bytes_processed.
    let mut m_pruned = make_morselizer(Arc::clone(&store), Arc::clone(&schema), Par1Options::new());
    config_mut(&mut m_pruned).predicate = Some(Arc::new(BinaryExpr::new(
        col("k", &schema).unwrap(),
        Operator::Lt,
        lit(10i32),
    )));

    let batches_pruned = drive_morselizer(&m_pruned, pruned_file).await.unwrap();
    assert!(batches_pruned.is_empty());
    assert_eq!(
        m_pruned
            .metrics
            .clone_inner()
            .sum_by_name("bytes_processed")
            .map(|v| v.as_usize()),
        Some(4096)
    );
}

#[tokio::test]
async fn all_pruned_row_groups_yield_cooperatively_and_credit_progress() {
    let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int32, false)]));
    let rgs: Vec<RecordBatch> = (0..16)
        .map(|i| {
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![Arc::new(Int32Array::from(vec![i * 10, i * 10 + 1]))],
            )
            .unwrap()
        })
        .collect();

    let data = write_test_parquet(&rgs, 2);
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let file = put_file(&store, "all_pruned.parquet", data).await;
    let file_size = file.object_meta.size as usize;

    let mut m = make_morselizer(Arc::clone(&store), Arc::clone(&schema), Par1Options::new());
    config_mut(&mut m).predicate = Some(Arc::new(BinaryExpr::new(
        col("x", &schema).unwrap(),
        Operator::Gt,
        lit(10_000i32),
    )));

    let batches = drive_morselizer(&m, file).await.unwrap();
    assert!(batches.is_empty());
    assert_eq!(
        m.metrics
            .clone_inner()
            .sum_by_name("bytes_processed")
            .map(|v| v.as_usize()),
        Some(file_size)
    );
    assert_eq!(
        m.metrics
            .clone_inner()
            .sum_by_name("bytes_scanned")
            .map(|v| v.as_usize()),
        Some(0),
        "fully stats-pruned file should scan 0 data bytes"
    );
}

#[tokio::test]
async fn file_range_split_scans_cover_all_rows_without_overlap() {
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
    let rgs: Vec<RecordBatch> = (0..6)
        .map(|rg| {
            let start = rg * 100;
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![Arc::new(Int32Array::from(
                    (start..start + 100).collect::<Vec<_>>(),
                ))],
            )
            .unwrap()
        })
        .collect();

    let data = write_test_parquet(&rgs, 100);
    let size = data.len() as i64;
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let base_file = put_file(&store, "split.parquet", data).await;
    let mid = size / 2;

    for assignment in [
        RowGroupRangeAssignment::StartOffset,
        RowGroupRangeAssignment::Midpoint,
    ] {
        let mut table = datafusion_common::config::TableParquetOptions::default();
        table.global.pushdown_filters = true;
        table.global.reorder_filters = true;
        table.global.row_group_range_assignment = assignment;
        let opts = Par1Options::try_from_table_options(table).unwrap();
        let m = make_morselizer(Arc::clone(&store), Arc::clone(&schema), opts);

        let mut f0 = base_file.clone();
        f0.range = Some(FileRange { start: 0, end: mid });
        let mut f1 = base_file.clone();
        f1.range = Some(FileRange {
            start: mid,
            end: size,
        });

        let b0 = drive_morselizer(&m, f0).await.unwrap();
        let b1 = drive_morselizer(&m, f1).await.unwrap();
        let mut values: Vec<i32> = b0
            .into_iter()
            .chain(b1)
            .flat_map(|b| {
                b.column(0)
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .unwrap()
                    .values()
                    .iter()
                    .copied()
                    .collect::<Vec<_>>()
            })
            .collect();

        values.sort_unstable();
        assert_eq!(values, (0..600).collect::<Vec<i32>>());
        assert_eq!(
            m.metrics
                .clone_inner()
                .sum_by_name("bytes_processed")
                .map(|v| v.as_usize()),
            Some(size as usize)
        );
    }
}

#[tokio::test]
async fn mid_scan_dynamic_tightening_and_early_drop_credit_metrics() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int32, false),
        Field::new("v", DataType::Int32, false),
    ]));

    let rg0 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from((0..32).collect::<Vec<_>>())),
            Arc::new(Int32Array::from(vec![1; 32])),
        ],
    )
    .unwrap();

    let rg1 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from((500..532).collect::<Vec<_>>())),
            Arc::new(Int32Array::from(vec![2; 32])),
        ],
    )
    .unwrap();

    let rg2 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from((1000..1032).collect::<Vec<_>>())),
            Arc::new(Int32Array::from(vec![3; 32])),
        ],
    )
    .unwrap();

    let data = write_test_parquet(&[rg0, rg1, rg2], 32);
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let file = put_file(&store, "dyn_mid.parquet", data).await;
    let file_size = file.object_meta.size as usize;

    // 1. Mid-scan tightening with pushdown_filters = true (native DynamicFilterPruned)
    //    and pushdown_filters = false (boundary DynamicRgPruner).
    for pushdown in [true, false] {
        let col_k = col("k", &schema).unwrap();
        let dyn_expr = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![Arc::clone(&col_k)],
            lit(true),
        ));

        let opts = Par1Options::new().with_pushdown_filters(pushdown);
        let mut m = make_morselizer(Arc::clone(&store), Arc::clone(&schema), opts);
        config_mut(&mut m).predicate = Some(Arc::clone(&dyn_expr) as Arc<dyn PhysicalExpr>);

        // Drive planner until we get the Par1Morsel stream.
        let mut planner = m.plan_file(file.clone()).unwrap();
        let stream = loop {
            let mut plan = planner.plan().unwrap().expect("morsel plan");
            let mut morsels = plan.take_morsels();
            if let Some(morsel) = morsels.pop() {
                break morsel.into_stream();
            }

            if let Some(pending) = plan.take_pending_planner() {
                planner = pending.await.unwrap();
            } else {
                planner = plan.take_ready_planners().pop().unwrap();
            }
        };

        let mut stream = stream;

        // Read first batch (RG 0), then tighten dynamic filter so RG 1 & RG 2 are pruned.
        let first = stream.next().await.unwrap().unwrap();
        assert_eq!(first.num_rows(), 32);
        dyn_expr
            .update(Arc::new(BinaryExpr::new(
                Arc::clone(&col_k),
                Operator::Lt,
                lit(100i32),
            )))
            .unwrap();

        let mut remaining_rows = 0usize;
        while let Some(batch) = stream.next().await {
            remaining_rows += batch.unwrap().num_rows();
        }
        assert_eq!(
            remaining_rows, 0,
            "pushdown={pushdown}: RG 1 & 2 must be pruned"
        );
        assert_eq!(
            m.metrics
                .clone_inner()
                .sum_by_name("row_groups_pruned_dynamic_filter")
                .map(|v| v.as_usize()),
            Some(2),
            "pushdown={pushdown}: both pruned RGs must increment row_groups_pruned_dynamic_filter"
        );
        assert_eq!(
            m.metrics
                .clone_inner()
                .sum_by_name("bytes_processed")
                .map(|v| v.as_usize()),
            Some(file_size)
        );
    }

    // 2. Early drop after 1 batch still credits full bytes_processed and records efficiency.
    let m_drop = make_morselizer(Arc::clone(&store), Arc::clone(&schema), Par1Options::new());
    let mut planner = m_drop.plan_file(file.clone()).unwrap();
    let mut stream = loop {
        let mut plan = planner.plan().unwrap().expect("morsel plan");
        let mut morsels = plan.take_morsels();
        if let Some(morsel) = morsels.pop() {
            break morsel.into_stream();
        }

        if let Some(pending) = plan.take_pending_planner() {
            planner = pending.await.unwrap();
        } else {
            planner = plan.take_ready_planners().pop().unwrap();
        }
    };

    let first = stream.next().await.unwrap().unwrap();
    assert_eq!(first.num_rows(), 32);
    drop(stream);
    assert_eq!(
        m_drop
            .metrics
            .clone_inner()
            .sum_by_name("bytes_processed")
            .map(|v| v.as_usize()),
        Some(file_size)
    );
}

#[tokio::test]
async fn bloom_pruning_checks_date64_literals_against_stored_days() {
    const DAY: i64 = 86_400_000;

    // Both groups span days 0 through 3. Only the second contains day 1.
    let schema = Arc::new(Schema::new(vec![Field::new("d", DataType::Date64, false)]));
    let dates = Date64Array::from(vec![0, 2 * DAY, 3 * DAY, 0, DAY, 3 * DAY]);
    let batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(dates)]).unwrap();
    let options = WriteOptions::new()
        .with_coerce_types(true)
        .with_max_row_group_rows(Some(3))
        .with_bloom_filter(Some(BloomFilterOptions::new()));

    let data = write_test_parquet_with_options(std::slice::from_ref(&batch), options);
    let metadata = ParquetFile::open(&data, OpenOptions::new()).unwrap();
    assert_eq!(
        metadata.parquet_schema().column(0).physical_type(),
        PhysicalType::INT32
    );
    assert_eq!(
        metadata.arrow_schema().field(0).data_type(),
        &DataType::Date64
    );

    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let file = put_file(&store, "dates.parquet", data).await;
    let predicate = Arc::new(BinaryExpr::new(
        col("d", &schema).unwrap(),
        Operator::Eq,
        lit(ScalarValue::Date64(Some(DAY))),
    ));

    for (enabled, expected_pruned) in [(false, 0), (true, 1)] {
        let options = Par1Options::new().with_bloom_filter_on_read(enabled);
        let mut scan = make_morselizer(Arc::clone(&store), Arc::clone(&schema), options);
        config_mut(&mut scan).predicate = Some(predicate.clone());

        let batches = drive_morselizer(&scan, file.clone()).await.unwrap();
        assert_eq!(batches, vec![batch.slice(4, 1)]);

        let metrics = scan.metrics.clone_inner();
        let Some(MetricValue::PruningMetrics {
            pruning_metrics, ..
        }) = metrics.sum_by_name("row_groups_pruned_bloom_filter")
        else {
            panic!("missing Bloom pruning metric");
        };

        assert_eq!(pruning_metrics.pruned(), expected_pruned);
    }
}

#[tokio::test]
async fn batch_filter_fallback_and_pushdown_disabled_semantics() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("b", DataType::Int32, false),
    ]));

    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![1, 5, 10, 2])),
            Arc::new(Int32Array::from(vec![2, 6, 1, 9])),
        ],
    )
    .unwrap();

    let data = write_test_parquet(&[batch], 16);
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let file = put_file(&store, "fallback.parquet", data).await;

    // Multi-column predicate `a + b > 10` cannot lower to single-column ValuePredicate:
    // with pushdown_filters = true, ScanFilter::Batch fallback enforces exact rows [5+6=11, 10+1=11, 2+9=11].
    let sum_expr: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        col("a", &schema).unwrap(),
        Operator::Plus,
        col("b", &schema).unwrap(),
    ));

    let pred: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(sum_expr, Operator::Gt, lit(10i32)));

    let mut m_on = make_morselizer(Arc::clone(&store), Arc::clone(&schema), Par1Options::new());
    config_mut(&mut m_on).predicate = Some(Arc::clone(&pred));
    let out_on = drive_morselizer(&m_on, file.clone()).await.unwrap();
    let rows_on: usize = out_on.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(rows_on, 3);
    assert_eq!(
        m_on.metrics
            .clone_inner()
            .sum_by_name("pushdown_rows_pruned")
            .map(|v| v.as_usize()),
        Some(1)
    );

    // With pushdown_filters = false, surviving row group emits all 4 rows for upstream FilterExec.
    let opts_off = Par1Options::new().with_pushdown_filters(false);
    let mut m_off = make_morselizer(Arc::clone(&store), Arc::clone(&schema), opts_off);
    config_mut(&mut m_off).predicate = Some(pred);
    let out_off = drive_morselizer(&m_off, file).await.unwrap();
    let rows_off: usize = out_off.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(rows_off, 4);
    assert_eq!(
        m_off
            .metrics
            .clone_inner()
            .sum_by_name("pushdown_rows_pruned")
            .map(|v| v.as_usize()),
        Some(0)
    );
}

#[tokio::test]
async fn pruning_disabled_bypasses_file_pruner() {
    let schema = Arc::new(Schema::new(vec![Field::new("k", DataType::Int32, false)]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(Int32Array::from(vec![1, 2, 3]))],
    )
    .unwrap();

    let data = write_test_parquet(&[batch], 16);
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let mut file = put_file(&store, "pruning_off.parquet", data).await;

    // Attach contradicting file-level statistics that would cause
    // FilePruner to skip the file when `global.pruning` is enabled.
    let mut stats = Statistics::new_unknown(&schema);
    stats.column_statistics[0].min_value = Precision::Exact(ScalarValue::Int32(Some(100)));
    stats.column_statistics[0].max_value = Precision::Exact(ScalarValue::Int32(Some(200)));
    file.statistics = Some(Arc::new(stats));

    let pred: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        col("k", &schema).unwrap(),
        Operator::Lt,
        lit(10i32),
    ));

    // With `pruning = false`, FilePruner is bypassed and the real rows are read.
    let opts_off = Par1Options::new().with_pruning(false);
    let mut m_off = make_morselizer(Arc::clone(&store), Arc::clone(&schema), opts_off);
    config_mut(&mut m_off).predicate = Some(Arc::clone(&pred));
    let out_off = drive_morselizer(&m_off, file.clone()).await.unwrap();
    let rows_off: usize = out_off.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(
        rows_off, 3,
        "pruning=false must bypass FilePruner and read the file"
    );

    // With `pruning = true`, FilePruner prunes the file before opening.
    let mut m_on = make_morselizer(Arc::clone(&store), Arc::clone(&schema), Par1Options::new());
    config_mut(&mut m_on).predicate = Some(pred);
    let out_on = drive_morselizer(&m_on, file).await.unwrap();
    assert!(out_on.is_empty(), "pruning=true must prune via FilePruner");
}

#[derive(Debug)]
struct RpcCountingStore {
    inner: Arc<InMemory>,
    get_opts_calls: Arc<std::sync::atomic::AtomicUsize>,
    get_ranges_calls: Arc<std::sync::atomic::AtomicUsize>,
}

impl fmt::Display for RpcCountingStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("RpcCountingStore")
    }
}

#[async_trait::async_trait]
impl ObjectStore for RpcCountingStore {
    async fn put_opts(
        &self,
        location: &object_store::path::Path,
        payload: object_store::PutPayload,
        opts: object_store::PutOptions,
    ) -> object_store::Result<object_store::PutResult> {
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &object_store::path::Path,
        opts: object_store::PutMultipartOptions,
    ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(
        &self,
        location: &object_store::path::Path,
        options: object_store::GetOptions,
    ) -> object_store::Result<object_store::GetResult> {
        self.get_opts_calls
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        self.inner.get_opts(location, options).await
    }

    async fn get_ranges(
        &self,
        location: &object_store::path::Path,
        ranges: &[Range<u64>],
    ) -> object_store::Result<Vec<Bytes>> {
        self.get_ranges_calls
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        self.inner.get_ranges(location, ranges).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<object_store::path::Path>>,
    ) -> BoxStream<'static, object_store::Result<object_store::path::Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(
        &self,
        prefix: Option<&object_store::path::Path>,
    ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.inner.list(prefix)
    }

    async fn list_with_delimiter(
        &self,
        prefix: Option<&object_store::path::Path>,
    ) -> object_store::Result<object_store::ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &object_store::path::Path,
        to: &object_store::path::Path,
        options: object_store::CopyOptions,
    ) -> object_store::Result<()> {
        self.inner.copy_opts(from, to, options).await
    }
}

#[tokio::test]
async fn morsel_reuses_tail_page_index_zero_rpc_and_batches_disjoint_ranges() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use arrow_array::BinaryArray;
    use datafusion_execution::cache::cache_manager::{CacheManager, CacheManagerConfig};

    // Build a 1-RG file with `a` (small i32), `pad` (~1.2 MiB uncompressed binary
    // creating a > 1 MiB gap), and `b` (small i32), with page index enabled.
    let schema = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("pad", DataType::Binary, false),
        Field::new("b", DataType::Int32, false),
    ]));

    let pad_chunk = vec![0xABu8; 4096];
    let rows = 320usize; // ~1.3 MiB of incompressible-style padding in `pad`
    let pad_vals: Vec<Vec<u8>> = (0..rows)
        .map(|i| {
            let mut v = pad_chunk.clone();
            v[0] = (i & 0xff) as u8;
            v[1] = ((i >> 8) & 0xff) as u8;
            v
        })
        .collect();

    let pad_refs: Vec<&[u8]> = pad_vals.iter().map(Vec::as_slice).collect();
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from((0..rows as i32).collect::<Vec<_>>())),
            Arc::new(BinaryArray::from(pad_refs)),
            Arc::new(Int32Array::from(
                (1000..1000 + rows as i32).collect::<Vec<_>>(),
            )),
        ],
    )
    .unwrap();

    let mut buf = Vec::new();
    let write_opts = WriteOptions::new()
        .with_max_row_group_rows(Some(rows))
        .with_statistics(par1_arrow::writer::StatisticsLevel::Page);

    let mut writer =
        ParquetWriter::try_new_with(&mut buf, Arc::clone(&schema), write_opts).unwrap();

    writer.write(&batch).unwrap();
    writer.finish().unwrap();

    let inner = Arc::new(InMemory::new());
    let path = object_store::path::Path::from("wide_gap.parquet");
    inner
        .put(&path, object_store::PutPayload::from_bytes(buf.into()))
        .await
        .unwrap();
    let object_meta = inner.head(&path).await.unwrap();
    let file = PartitionedFile::from(object_meta.clone());

    let get_opts_calls = Arc::new(AtomicUsize::new(0));
    let get_ranges_calls = Arc::new(AtomicUsize::new(0));
    let store: Arc<dyn ObjectStore> = Arc::new(RpcCountingStore {
        inner: Arc::clone(&inner),
        get_opts_calls: Arc::clone(&get_opts_calls),
        get_ranges_calls: Arc::clone(&get_ranges_calls),
    });

    let cache_manager = CacheManager::try_new(
        &CacheManagerConfig::default().with_metadata_cache_limit(16 * 1024 * 1024),
    )
    .unwrap();

    let cache = cache_manager.get_file_metadata_cache();

    // 1. Prime cache via footer-only `load_metadata` (infer_stats path) -> 1 RPC.
    let opts = Par1Options::new();
    crate::reader::metadata::load_metadata(
        Arc::clone(&store),
        &object_meta,
        &opts,
        Some(&cache),
        false,
    )
    .await
    .unwrap();
    assert_eq!(get_opts_calls.load(Ordering::Acquire), 1);

    // 2. Scan projecting ONLY `a` and `b` (> 1 MiB gap across `pad`) with a
    //    filter on `a`: planner upgrades the retained tail page index with
    //    ZERO extra metadata RPCs, and data reads batch disjoint `a` + `b`
    //    through `get_ranges` instead of issuing separate `get_opts` calls.
    let mut m = make_morselizer(Arc::clone(&store), Arc::clone(&schema), opts);
    config_mut(&mut m).projection = ProjectionExprs::from_indices(&[0, 2], &schema);
    config_mut(&mut m).predicate = Some(Arc::new(BinaryExpr::new(
        col("a", &schema).unwrap(),
        Operator::Lt,
        lit(1000i32),
    )));
    shared_mut(&mut m).file_metadata_cache = Some(Arc::clone(&cache));

    get_opts_calls.store(0, Ordering::Release);
    get_ranges_calls.store(0, Ordering::Release);

    // Verify the planner finishes synchronously (no pending metadata I/O future!).
    let planner = m.plan_file(file.clone()).unwrap();
    let mut plan = planner.plan().unwrap().expect("sync plan");
    assert!(
        plan.take_pending_planner().is_none(),
        "retained tail page index must upgrade synchronously without async I/O"
    );
    assert_eq!(get_opts_calls.load(Ordering::Acquire), 0);

    // Now drive the full morselizer and verify all 320 rows come back in 1 batched RPC.
    let out = drive_morselizer(&m, file).await.unwrap();
    let total_rows: usize = out.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(total_rows, rows);
    assert_eq!(
        get_opts_calls.load(Ordering::Acquire) + get_ranges_calls.load(Ordering::Acquire),
        1,
        "disjoint columns in one RG must be fetched in a single batched RPC"
    );
    assert_eq!(
        get_ranges_calls.load(Ordering::Acquire),
        1,
        "multi-span RG fetch must use ObjectStore::get_ranges"
    );
}

#[tokio::test]
async fn page_index_metrics_distinguish_page_index_pruning_from_other_page_skips() {
    use par1_arrow::writer::StatisticsLevel;

    let rows = 1024usize;
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int32, false),
        Field::new("payload", DataType::Int32, false),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from((0..rows as i32).collect::<Vec<_>>())),
            Arc::new(Int32Array::from(
                (10_000..10_000 + rows as i32).collect::<Vec<_>>(),
            )),
        ],
    )
    .unwrap();

    let chunk_opts = WriteOptions::new()
        .with_dictionary(false)
        .with_max_row_group_rows(Some(rows))
        .with_data_page_rows(64)
        .with_data_page_bytes(256)
        .with_statistics(StatisticsLevel::Chunk);
    let chunk_data = write_test_parquet_with_options(std::slice::from_ref(&batch), chunk_opts);

    let chunk_meta = ParquetFile::open(&chunk_data, OpenOptions::new()).unwrap();
    let chunk_rg0 = chunk_meta.row_group(0).unwrap();
    assert!(
        chunk_rg0
            .column(ColumnSelector::Leaf(0))
            .unwrap()
            .column_index_offset()
            .is_none(),
        "StatisticsLevel::Chunk must not emit a ColumnIndex"
    );

    let page_opts = WriteOptions::new()
        .with_dictionary(false)
        .with_max_row_group_rows(Some(rows))
        .with_data_page_rows(64)
        .with_data_page_bytes(256)
        .with_statistics(StatisticsLevel::Page);
    let page_data = write_test_parquet_with_options(std::slice::from_ref(&batch), page_opts);

    let page_meta = ParquetFile::open(&page_data, OpenOptions::new()).unwrap();
    let page_rg0 = page_meta.row_group(0).unwrap();
    let page_col0 = page_rg0.column(ColumnSelector::Leaf(0)).unwrap();
    assert!(
        page_col0.column_index_offset().is_some() && page_col0.offset_index_offset().is_some(),
        "StatisticsLevel::Page must emit both ColumnIndex and OffsetIndex"
    );

    let mut gap_k = Vec::with_capacity(128);
    gap_k.extend(0..64i32);
    gap_k.extend(1000..1064i32);
    let gap_batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(gap_k)),
            Arc::new(Int32Array::from((0..128i32).collect::<Vec<_>>())),
        ],
    )
    .unwrap();
    let gap_opts = WriteOptions::new()
        .with_dictionary(false)
        .with_max_row_group_rows(Some(128))
        .with_data_page_rows(64)
        .with_data_page_bytes(256)
        .with_statistics(StatisticsLevel::Page);
    let gap_data = write_test_parquet_with_options(std::slice::from_ref(&gap_batch), gap_opts);

    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let chunk_file = put_file(&store, "chunk_stats.parquet", chunk_data).await;
    let page_file = put_file(&store, "page_stats.parquet", page_data).await;
    let gap_file = put_file(&store, "gap_page_stats.parquet", gap_data).await;

    let read_page_index_pruning = |metrics: &ExecutionPlanMetricsSet| -> (usize, usize) {
        let snapshot = metrics.clone_inner();
        let Some(MetricValue::PruningMetrics {
            pruning_metrics, ..
        }) = snapshot.sum_by_name("page_index_pages_pruned")
        else {
            panic!("missing page_index_pages_pruned metric");
        };
        (pruning_metrics.pruned(), pruning_metrics.matched())
    };

    let selective_pred: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        col("k", &schema).unwrap(),
        Operator::Lt,
        lit(10i32),
    ));

    // 1a. Multi-page file without ColumnIndex (StatisticsLevel::Chunk) and a
    //     selective row filter skipping payload pages via late materialization:
    //     page_index_pages_pruned must remain 0.
    let opts = Par1Options::new().with_enable_page_index(true);
    let mut m_chunk = make_morselizer(Arc::clone(&store), Arc::clone(&schema), opts.clone());
    config_mut(&mut m_chunk).predicate = Some(Arc::clone(&selective_pred));

    let out_chunk = drive_morselizer(&m_chunk, chunk_file).await.unwrap();
    let rows_chunk: usize = out_chunk.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(rows_chunk, 10);
    let (chunk_pruned, chunk_matched) = read_page_index_pruning(&m_chunk.metrics);
    assert_eq!(
        (chunk_pruned, chunk_matched),
        (0, 0),
        "late-materialization skipped pages without ColumnIndex must not report page-index pruning"
    );

    // 1b. Multi-page file with page indexes and a LIMIT (no predicate): early
    //     termination skips remaining pages via limit, not page-index pruning.
    let mut m_limit = make_morselizer(Arc::clone(&store), Arc::clone(&schema), opts.clone());
    config_mut(&mut m_limit).limit = Some(10);

    let out_limit = drive_morselizer(&m_limit, page_file.clone()).await.unwrap();
    let rows_limit: usize = out_limit.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(rows_limit, 10);
    let (limit_pruned, limit_matched) = read_page_index_pruning(&m_limit.metrics);
    assert_eq!(
        (limit_pruned, limit_matched),
        (0, 0),
        "limit-skipped pages must not report page-index pruning"
    );

    // 2a. Multi-page file with ColumnIndex/OffsetIndex (StatisticsLevel::Page)
    //     and a selective range predicate prunes data pages and reports both
    //     pruned > 0 and matched > 0.
    let mut m_page = make_morselizer(Arc::clone(&store), Arc::clone(&schema), opts.clone());
    config_mut(&mut m_page).predicate = Some(selective_pred);

    let out_page = drive_morselizer(&m_page, page_file).await.unwrap();
    let rows_page: usize = out_page.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(rows_page, 10);
    let (page_pruned, page_matched) = read_page_index_pruning(&m_page.metrics);
    assert!(
        page_pruned > 0,
        "expected selective predicate to prune pages via page index, got pruned={page_pruned}"
    );
    assert!(
        page_matched > 0,
        "expected selective predicate to retain matching pages via page index, got matched={page_matched}"
    );

    // 2b. ValuePredicate falling in the gap between page ranges survives row-group
    //     statistics pruning and excludes every evaluated page via page indexes.
    let gap_pred: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::new(BinaryExpr::new(
            col("k", &schema).unwrap(),
            Operator::GtEq,
            lit(200i32),
        )),
        Operator::And,
        Arc::new(BinaryExpr::new(
            col("k", &schema).unwrap(),
            Operator::Lt,
            lit(300i32),
        )),
    ));
    let mut m_gap = make_morselizer(Arc::clone(&store), Arc::clone(&schema), opts);
    config_mut(&mut m_gap).predicate = Some(gap_pred);

    let out_gap = drive_morselizer(&m_gap, gap_file).await.unwrap();
    assert!(out_gap.is_empty());
    let (gap_pruned, gap_matched) = read_page_index_pruning(&m_gap.metrics);
    assert!(
        gap_pruned > 0,
        "expected AllExcluded page-index pruning to report pruned > 0, got pruned={gap_pruned}"
    );
    assert_eq!(
        gap_matched, 0,
        "expected AllExcluded page-index pruning to report matched == 0, got matched={gap_matched}"
    );
}
