use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex};

use arrow_array::{
    Array, BooleanArray, Date64Array, Decimal128Array, Float32Array, Int32Array, StringArray,
    UInt8Array, UInt32Array, UInt64Array,
};
use arrow_schema::{DataType, Field, Schema};
use bytes::Bytes;
use par1_format::metadata::{
    ColumnChunkMetaData, ColumnIndex, ColumnIndexBuilder, FileMetaData, OffsetIndex,
    OffsetIndexBuilder, ParquetMetaData, RowGroupMetaData,
};
use par1_format::schema::{SchemaDescriptor, Type as SchemaType};
use par1_format::statistics::{MinMaxEncoding, StatValue, Statistics};
use par1_format::types::{
    ColumnOrder, ConvertedType, DecimalType, IntType, LogicalType, Repetition, SortOrder,
    Type as PhysicalType,
};

use super::stats::{
    PruningResult, RowGroupStatsOutcome, eval_row_group_stats, eval_stats_predicate, next_prefix,
};
use super::trust::{resolve_page_stats, resolve_row_group_stats};
use super::{StatisticsConverter, StatisticsTrustPolicy};
use crate::filter::compile::{CompileContext, CompiledFilter, CompiledFilters, F16};
use crate::filter::{
    ColumnPredicate, ColumnTarget, DynamicColumnFilter, Filter, FilterOrder, ScalarValue,
};
use crate::metadata::{PageIndexProvider, ReaderMetadata, SchemaOptions, Utf8Mode};
use crate::settings::Projection;

// ---------------------------------------------------------------------------
// Test metadata fixtures

#[derive(Debug, Default)]
struct TestPageIndex {
    col: HashMap<(usize, usize), Arc<ColumnIndex>>,
    off: HashMap<(usize, usize), Arc<OffsetIndex>>,
}

impl PageIndexProvider for TestPageIndex {
    fn has_column_indexes(&self) -> bool {
        !self.col.is_empty()
    }

    fn has_offset_indexes(&self) -> bool {
        !self.off.is_empty()
    }

    fn column_index(&self, row_group: usize, column: usize) -> Option<Arc<ColumnIndex>> {
        self.col.get(&(row_group, column)).cloned()
    }

    fn offset_index(&self, row_group: usize, column: usize) -> Option<Arc<OffsetIndex>> {
        self.off.get(&(row_group, column)).cloned()
    }

    fn memory_size(&self) -> usize {
        0
    }
}

struct TestDynamicFilter {
    generation: AtomicU64,
    pred: Mutex<Option<ColumnPredicate>>,
}

impl TestDynamicFilter {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            generation: AtomicU64::new(0),
            pred: Mutex::new(None),
        })
    }

    fn update(&self, pred: ColumnPredicate) {
        *self.pred.lock().unwrap() = Some(pred);
        self.generation.fetch_add(1, AtomicOrdering::Release);
    }
}

impl DynamicColumnFilter for TestDynamicFilter {
    fn generation(&self) -> u64 {
        self.generation.load(AtomicOrdering::Acquire)
    }

    fn current(&self) -> Option<ColumnPredicate> {
        self.pred.lock().unwrap().clone()
    }
}

fn schema_with_fields(fields: Vec<SchemaType>) -> Arc<SchemaDescriptor> {
    let root = SchemaType::group_builder("root")
        .with_fields(fields)
        .build()
        .unwrap();
    Arc::new(SchemaDescriptor::new(root))
}

fn prim_field(
    name: &str,
    physical: PhysicalType,
    logical: Option<LogicalType>,
    converted: Option<ConvertedType>,
    length: Option<i32>,
    precision_scale: Option<(i32, i32)>,
) -> SchemaType {
    let mut b = SchemaType::primitive_builder(name, physical).with_repetition(Repetition::OPTIONAL);
    if let Some(l) = logical {
        b = b.with_logical_type(Some(l));
    }
    if let Some(c) = converted {
        b = b.with_converted_type(Some(c));
    }
    if let Some(len) = length {
        b = b.with_length(len);
    }
    if let Some((p, s)) = precision_scale {
        b = b.with_precision(p).with_scale(s);
    }
    SchemaType::Primitive(Arc::new(b.build().unwrap()))
}

fn chunk_with_stats(num_values: i64, stats: Option<Statistics>) -> ColumnChunkMetaData {
    let mut c = ColumnChunkMetaData::default();
    c.num_values = num_values;
    c.statistics = stats;
    c
}

fn make_reader_metadata(
    schema: Arc<SchemaDescriptor>,
    created_by: Option<&str>,
    column_orders: Option<Vec<ColumnOrder>>,
    row_groups: Vec<RowGroupMetaData>,
    options: SchemaOptions,
) -> ReaderMetadata {
    let total_rows: i64 = row_groups.iter().map(|rg| rg.num_rows).sum();
    let file_meta = FileMetaData::new(
        2,
        total_rows,
        created_by.map(str::to_owned),
        None,
        schema,
        column_orders,
    );
    let parquet = Arc::new(ParquetMetaData::new(file_meta, row_groups.into()));
    ReaderMetadata::try_new(parquet, 1024, options).unwrap()
}

fn single_col_rg(num_rows: i64, stats: Option<Statistics>) -> RowGroupMetaData {
    let mut rg = RowGroupMetaData::default();
    rg.num_rows = num_rows;
    rg.columns = vec![chunk_with_stats(num_rows, stats)];
    rg
}

fn compile_for_meta(
    meta: &ReaderMetadata,
    filters: &[Filter],
    utf8_replace: bool,
) -> CompiledFilters {
    let ctx = CompileContext {
        parquet_schema: meta.parquet_schema(),
        arrow_mapping: meta.leaf_mapping().arrow_mapping(),
        utf8_replace,
    };
    CompiledFilters::compile(&ctx, filters, FilterOrder::Fixed).unwrap()
}

fn eval_single_predicate(
    meta: &ReaderMetadata,
    rg_idx: usize,
    predicate: ColumnPredicate,
    null_allowed: bool,
    utf8_replace: bool,
    policy: StatisticsTrustPolicy,
) -> PruningResult {
    let filters = vec![Filter::Column {
        target: ColumnTarget::Leaf(0),
        predicate,
        null_allowed,
    }];
    let compiled = compile_for_meta(meta, &filters, utf8_replace);
    let parquet = meta.parquet_metadata();
    let descr = meta.parquet_schema().column(0);
    let chunk = &parquet.row_groups[rg_idx].columns[0];
    let resolved = resolve_row_group_stats(&parquet.file_metadata, 0, descr, chunk, policy);
    let CompiledFilter::Column { compiled, .. } = &compiled.filters()[0] else {
        panic!("expected compiled column filter");
    };
    eval_stats_predicate(compiled, &resolved)
}

// ---------------------------------------------------------------------------
// 1. PARQUET-686, PARQUET-251/297, PARQUET-1026, and footer column_orders

#[test]
fn parquet_686_legacy_decimal_flba_distrusted() {
    // 2-byte big-endian signed decimal: [00 7f] = 127, [00 80] = 128, [01 00] = 256.
    // Signed byte-by-byte comparison treats 0x80 < 0x7f, breaking min/max.
    let schema = schema_with_fields(vec![prim_field(
        "d",
        PhysicalType::FIXED_LEN_BYTE_ARRAY,
        Some(LogicalType::Decimal(DecimalType {
            precision: 4,
            scale: 0,
        })),
        Some(ConvertedType::DECIMAL),
        Some(2),
        Some((4, 0)),
    )]);
    let stats = Statistics::new(
        Some(StatValue::new(&[0x00, 0x7f])),
        Some(StatValue::new(&[0x01, 0x00])),
    )
    .with_null_count(Some(0))
    .with_min_max_encoding(MinMaxEncoding::DeprecatedOnly);

    let meta = make_reader_metadata(
        schema,
        Some("parquet-mr version 1.8.0"),
        None,
        vec![single_col_rg(3, Some(stats))],
        SchemaOptions::default(),
    );

    let conv = StatisticsConverter::try_new(&meta, 0).unwrap();
    assert!(!conv.min_max_trusted());
    let mins = conv.row_group_mins(&[0]).unwrap();
    let maxes = conv.row_group_maxes(&[0]).unwrap();
    assert_eq!(mins.null_count(), 1);
    assert_eq!(maxes.null_count(), 1);

    // Pruning must stay Partial (never exclude based on distrusted legacy decimal bounds).
    let res = eval_single_predicate(
        &meta,
        0,
        ColumnPredicate::Eq(ScalarValue::Int128(128)),
        false,
        false,
        StatisticsTrustPolicy::SpecCompliant,
    );
    assert_eq!(res, PruningResult::Partial);
}

#[test]
fn parquet_686_legacy_signed_int32_trusted_while_unsigned_requires_eq() {
    let schema = schema_with_fields(vec![
        prim_field("s", PhysicalType::INT32, None, None, None, None),
        prim_field(
            "u",
            PhysicalType::INT32,
            Some(LogicalType::Integer(IntType {
                bit_width: 32,
                is_signed: false,
            })),
            Some(ConvertedType::UINT_32),
            None,
            None,
        ),
    ]);

    let s_stats = Statistics::new(Some(StatValue::from(10i32)), Some(StatValue::from(20i32)))
        .with_null_count(Some(0))
        .with_min_max_encoding(MinMaxEncoding::DeprecatedOnly);
    let u_diff = Statistics::new(Some(StatValue::from(1u32)), Some(StatValue::from(10u32)))
        .with_null_count(Some(0))
        .with_min_max_encoding(MinMaxEncoding::DeprecatedOnly);
    let u_eq = Statistics::new(Some(StatValue::from(42u32)), Some(StatValue::from(42u32)))
        .with_null_count(Some(0))
        .with_min_max_encoding(MinMaxEncoding::DeprecatedOnly);

    let mut rg0 = RowGroupMetaData::default();
    rg0.num_rows = 5;
    rg0.columns = vec![
        chunk_with_stats(5, Some(s_stats.clone())),
        chunk_with_stats(5, Some(u_diff)),
    ];
    let mut rg1 = RowGroupMetaData::default();
    rg1.num_rows = 5;
    rg1.columns = vec![
        chunk_with_stats(5, Some(s_stats)),
        chunk_with_stats(5, Some(u_eq)),
    ];

    let meta = make_reader_metadata(
        schema,
        Some("parquet-mr version 1.8.0"),
        None,
        vec![rg0, rg1],
        SchemaOptions::default(),
    );

    let s_conv = StatisticsConverter::for_name(&meta, "s").unwrap();
    assert!(s_conv.min_max_trusted());
    let s_mins = s_conv.row_group_mins(&[0, 1]).unwrap();
    assert_eq!(
        s_mins.as_any().downcast_ref::<Int32Array>().unwrap(),
        &Int32Array::from(vec![Some(10), Some(10)])
    );

    // Unsigned deprecated stats: RG 0 (`min != max`) is NULL, RG 1 (`min == max`) is trusted (PARQUET-1026).
    let u_conv = StatisticsConverter::for_name(&meta, "u").unwrap();
    assert!(u_conv.min_max_trusted());
    let u_mins = u_conv.row_group_mins(&[0, 1]).unwrap();
    let u_mins = u_mins.as_any().downcast_ref::<UInt32Array>().unwrap();
    assert!(u_mins.is_null(0));
    assert_eq!(u_mins.value(1), 42);
}

#[test]
fn parquet_251_blocks_corrupt_writer_before_parquet_1026_and_preserves_null_count() {
    let schema = schema_with_fields(vec![prim_field(
        "s",
        PhysicalType::BYTE_ARRAY,
        Some(LogicalType::String),
        Some(ConvertedType::UTF8),
        None,
        None,
    )]);
    // Even with `min == max`, parquet-mr 1.5.0 buffer-reuse bug can corrupt them.
    let eq_stats = Statistics::new(Some(StatValue::new(b"same")), Some(StatValue::new(b"same")))
        .with_null_count(Some(0))
        .with_min_max_encoding(MinMaxEncoding::DeprecatedOnly);

    // 1.5.0 -> corrupt under SpecCompliant, allowed under IgnoreWriterWorkarounds.
    let corrupt_meta = make_reader_metadata(
        Arc::clone(&schema),
        Some("parquet-mr version 1.5.0"),
        None,
        vec![single_col_rg(4, Some(eq_stats.clone()))],
        SchemaOptions::default(),
    );
    let conv_spec = StatisticsConverter::try_new(&corrupt_meta, 0).unwrap();
    assert!(!conv_spec.min_max_trusted());
    assert_eq!(conv_spec.row_group_mins(&[0]).unwrap().null_count(), 1);
    // Null count is preserved even when min/max are dropped.
    assert_eq!(
        conv_spec.row_group_null_counts(&[0]).unwrap(),
        UInt64Array::from(vec![Some(0)])
    );
    assert_eq!(
        eval_single_predicate(
            &corrupt_meta,
            0,
            ColumnPredicate::Eq(ScalarValue::Bytes(Bytes::from_static(b"other"))),
            false,
            false,
            StatisticsTrustPolicy::SpecCompliant,
        ),
        PruningResult::Partial
    );
    assert_eq!(
        eval_single_predicate(
            &corrupt_meta,
            0,
            ColumnPredicate::IsNotNull,
            false,
            false,
            StatisticsTrustPolicy::SpecCompliant,
        ),
        PruningResult::AllMatched
    );

    // IgnoreWriterWorkarounds bypasses created_by check and allows PARQUET-1026 min == max.
    let conv_ignore = conv_spec.with_trust_policy(StatisticsTrustPolicy::IgnoreWriterWorkarounds);
    assert!(conv_ignore.min_max_trusted());
    assert_eq!(
        conv_ignore
            .row_group_mins(&[0])
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap()
            .value(0),
        "same"
    );
    assert_eq!(
        eval_single_predicate(
            &corrupt_meta,
            0,
            ColumnPredicate::Eq(ScalarValue::Bytes(Bytes::from_static(b"other"))),
            false,
            false,
            StatisticsTrustPolicy::IgnoreWriterWorkarounds,
        ),
        PruningResult::AllExcluded
    );

    // CDH 5.5.0 exception and 1.8.0 pass PARQUET-251, so PARQUET-1026 applies under SpecCompliant.
    for writer in [
        Some("parquet-mr version 1.5.0-cdh5.5.0"),
        Some("parquet-mr version 1.8.0"),
    ] {
        let ok_meta = make_reader_metadata(
            Arc::clone(&schema),
            writer,
            None,
            vec![single_col_rg(4, Some(eq_stats.clone()))],
            SchemaOptions::default(),
        );
        let conv = StatisticsConverter::try_new(&ok_meta, 0).unwrap();
        assert!(conv.min_max_trusted(), "expected trusted for {writer:?}");
        assert_eq!(
            eval_single_predicate(
                &ok_meta,
                0,
                ColumnPredicate::Eq(ScalarValue::Bytes(Bytes::from_static(b"other"))),
                false,
                false,
                StatisticsTrustPolicy::SpecCompliant,
            ),
            PruningResult::AllExcluded
        );
    }

    // Missing created_by is conservatively treated as potentially corrupt under SpecCompliant.
    let missing_cb_meta = make_reader_metadata(
        schema,
        None,
        None,
        vec![single_col_rg(4, Some(eq_stats))],
        SchemaOptions::default(),
    );
    assert!(
        !StatisticsConverter::try_new(&missing_cb_meta, 0)
            .unwrap()
            .min_max_trusted()
    );
}

#[test]
fn parquet_1026_never_trusts_undefined_sort_order_columns() {
    // INTERVAL (FLBA(12)) and GEOMETRY (BYTE_ARRAY) have UNDEFINED sort order.
    let schema = schema_with_fields(vec![
        prim_field(
            "geom",
            PhysicalType::BYTE_ARRAY,
            Some(LogicalType::Geometry(par1_format::types::GeometryType {
                crs: None,
            })),
            None,
            None,
            None,
        ),
        prim_field(
            "iv",
            PhysicalType::FIXED_LEN_BYTE_ARRAY,
            None,
            Some(ConvertedType::INTERVAL),
            Some(12),
            None,
        ),
    ]);
    let eq_geom = Statistics::new(Some(StatValue::new(b"abc")), Some(StatValue::new(b"abc")))
        .with_min_max_encoding(MinMaxEncoding::DeprecatedOnly);
    let eq_iv = Statistics::new(
        Some(StatValue::new(&[1u8; 12])),
        Some(StatValue::new(&[1u8; 12])),
    )
    .with_min_max_encoding(MinMaxEncoding::DeprecatedOnly);

    let mut rg = RowGroupMetaData::default();
    rg.num_rows = 2;
    rg.columns = vec![
        chunk_with_stats(2, Some(eq_geom)),
        chunk_with_stats(2, Some(eq_iv)),
    ];
    let meta = make_reader_metadata(
        schema,
        Some("parquet-mr version 1.12.0"),
        Some(vec![
            ColumnOrder::TYPE_DEFINED_ORDER(SortOrder::UNDEFINED),
            ColumnOrder::TYPE_DEFINED_ORDER(SortOrder::UNDEFINED),
        ]),
        vec![rg],
        SchemaOptions::default(),
    );

    for leaf in [0, 1] {
        let conv = StatisticsConverter::try_new(&meta, leaf)
            .unwrap()
            .with_trust_policy(StatisticsTrustPolicy::IgnoreWriterWorkarounds);
        assert!(!conv.min_max_trusted());
        assert_eq!(conv.row_group_mins(&[0]).unwrap().null_count(), 1);
    }
}

#[test]
fn footer_column_orders_required_for_modern_stats_and_column_index() {
    let schema = schema_with_fields(vec![prim_field(
        "u",
        PhysicalType::INT32,
        Some(LogicalType::Integer(IntType {
            bit_width: 32,
            is_signed: false,
        })),
        Some(ConvertedType::UINT_32),
        None,
        None,
    )]);
    let stats = Statistics::new(Some(StatValue::from(10u32)), Some(StatValue::from(20u32)))
        .with_null_count(Some(0))
        .with_min_max_encoding(MinMaxEncoding::Current);

    let mut cib = ColumnIndexBuilder::new(PhysicalType::INT32);
    cib.append(
        false,
        &10u32.to_le_bytes(),
        &20u32.to_le_bytes(),
        Some(0),
        None,
    );
    let ci = Arc::new(cib.build().unwrap());
    let mut pi = TestPageIndex::default();
    pi.col.insert((0, 0), ci);
    let pi: Arc<dyn PageIndexProvider> = Arc::new(pi);

    // Absent, _Unknown, and mismatched SIGNED order must all distrust modern stats & ColumnIndex.
    for orders in [
        None,
        Some(vec![ColumnOrder::_Unknown]),
        Some(vec![ColumnOrder::TYPE_DEFINED_ORDER(SortOrder::SIGNED)]),
    ] {
        let meta = make_reader_metadata(
            Arc::clone(&schema),
            Some("par1"),
            orders,
            vec![single_col_rg(5, Some(stats.clone()))],
            SchemaOptions::default(),
        )
        .with_page_index(Arc::clone(&pi));

        let conv = StatisticsConverter::try_new(&meta, 0).unwrap();
        assert!(!conv.min_max_trusted());
        assert_eq!(conv.row_group_mins(&[0]).unwrap().null_count(), 1);
        assert_eq!(conv.page_mins(0).unwrap().unwrap().null_count(), 1);
        assert_eq!(
            eval_single_predicate(
                &meta,
                0,
                ColumnPredicate::Eq(ScalarValue::Int64(99)),
                false,
                false,
                StatisticsTrustPolicy::SpecCompliant,
            ),
            PruningResult::Partial
        );
    }

    // Matching TYPE_DEFINED_ORDER(UNSIGNED) trusts both modern RG stats and ColumnIndex.
    let ok_meta = make_reader_metadata(
        schema,
        Some("par1"),
        Some(vec![ColumnOrder::TYPE_DEFINED_ORDER(SortOrder::UNSIGNED)]),
        vec![single_col_rg(5, Some(stats))],
        SchemaOptions::default(),
    )
    .with_page_index(pi);
    let conv = StatisticsConverter::try_new(&ok_meta, 0).unwrap();
    assert!(conv.min_max_trusted());
    assert_eq!(conv.row_group_mins(&[0]).unwrap().null_count(), 0);
    assert_eq!(conv.page_mins(0).unwrap().unwrap().null_count(), 0);
    assert_eq!(
        eval_single_predicate(
            &ok_meta,
            0,
            ColumnPredicate::Eq(ScalarValue::Int64(99)),
            false,
            false,
            StatisticsTrustPolicy::SpecCompliant,
        ),
        PruningResult::AllExcluded
    );
}

// ---------------------------------------------------------------------------
// 2. FLBA length validation, min > max discard, empty BYTE_ARRAY decimal

#[test]
fn invalid_flba_length_and_inverted_min_max_are_discarded() {
    let schema = schema_with_fields(vec![
        prim_field(
            "flba",
            PhysicalType::FIXED_LEN_BYTE_ARRAY,
            None,
            None,
            Some(4),
            None,
        ),
        prim_field("x", PhysicalType::INT32, None, None, None, None),
    ]);
    let bad_flba = Statistics::new(
        Some(StatValue::new(b"abc")), // 3 bytes != 4
        Some(StatValue::new(b"abcd")),
    )
    .with_null_count(Some(0));
    let inverted_int = Statistics::new(Some(StatValue::from(50i32)), Some(StatValue::from(10i32)))
        .with_null_count(Some(0));

    let mut rg = RowGroupMetaData::default();
    rg.num_rows = 3;
    rg.columns = vec![
        chunk_with_stats(3, Some(bad_flba)),
        chunk_with_stats(3, Some(inverted_int)),
    ];
    let orders = FileMetaData::column_orders_for(&schema);
    let meta = make_reader_metadata(
        schema,
        Some("par1"),
        Some(orders),
        vec![rg],
        SchemaOptions::default(),
    );

    let flba_conv = StatisticsConverter::for_name(&meta, "flba").unwrap();
    assert_eq!(flba_conv.row_group_mins(&[0]).unwrap().null_count(), 1);
    assert_eq!(flba_conv.row_group_maxes(&[0]).unwrap().null_count(), 1);

    let x_conv = StatisticsConverter::for_name(&meta, "x").unwrap();
    assert_eq!(x_conv.row_group_mins(&[0]).unwrap().null_count(), 1);
    assert_eq!(x_conv.row_group_maxes(&[0]).unwrap().null_count(), 1);
}

#[test]
fn empty_byte_array_decimal_decodes_as_zero_without_panic() {
    let schema = schema_with_fields(vec![prim_field(
        "dec",
        PhysicalType::BYTE_ARRAY,
        Some(LogicalType::Decimal(DecimalType {
            precision: 10,
            scale: 2,
        })),
        Some(ConvertedType::DECIMAL),
        None,
        Some((10, 2)),
    )]);
    // Empty slice encodes decimal 0; `[0x05]` encodes 5.
    let stats = Statistics::new(Some(StatValue::new(&[])), Some(StatValue::new(&[0x05])))
        .with_null_count(Some(0));
    let orders = FileMetaData::column_orders_for(&schema);
    let meta = make_reader_metadata(
        schema,
        Some("par1"),
        Some(orders),
        vec![single_col_rg(2, Some(stats))],
        SchemaOptions::default(),
    );

    let conv = StatisticsConverter::try_new(&meta, 0).unwrap();
    let mins = conv.row_group_mins(&[0]).unwrap();
    let maxes = conv.row_group_maxes(&[0]).unwrap();
    assert_eq!(
        mins.as_any()
            .downcast_ref::<Decimal128Array>()
            .unwrap()
            .value(0),
        0
    );
    assert_eq!(
        maxes
            .as_any()
            .downcast_ref::<Decimal128Array>()
            .unwrap()
            .value(0),
        5
    );
    assert_eq!(
        eval_single_predicate(
            &meta,
            0,
            ColumnPredicate::Eq(ScalarValue::Int128(-1)),
            false,
            false,
            StatisticsTrustPolicy::SpecCompliant,
        ),
        PruningResult::AllExcluded
    );
}

// ---------------------------------------------------------------------------
// 3. Float NaN & ±0.0 rules (TYPE_DEFINED_ORDER and IEEE_754_TOTAL_ORDER)

#[test]
fn float_nan_not_eq_and_not_in_require_known_zero_nan_count() {
    let schema = schema_with_fields(vec![prim_field(
        "f",
        PhysicalType::FLOAT,
        None,
        None,
        None,
        None,
    )]);
    // TYPE_DEFINED_ORDER excludes NaN from min/max, so nan_count == None leaves
    // NaN presence unknown even when min == max == 5.0.
    let orders = vec![ColumnOrder::TYPE_DEFINED_ORDER(SortOrder::SIGNED)];

    // RG 0: min == max == 5.0, null_count == 0, nan_count == None (unknown).
    let stats_unknown_nan =
        Statistics::new(Some(StatValue::from(5.0f32)), Some(StatValue::from(5.0f32)))
            .with_null_count(Some(0));
    // RG 1: min == max == 5.0, null_count == 0, nan_count == Some(0).
    let stats_zero_nan =
        Statistics::new(Some(StatValue::from(5.0f32)), Some(StatValue::from(5.0f32)))
            .with_null_count(Some(0))
            .with_nan_count(Some(0));

    let meta = make_reader_metadata(
        schema,
        Some("par1"),
        Some(orders),
        vec![
            single_col_rg(4, Some(stats_unknown_nan)),
            single_col_rg(4, Some(stats_zero_nan)),
        ],
        SchemaOptions::default(),
    );

    let not_eq_5 = ColumnPredicate::NotEq(ScalarValue::Float32(5.0));
    let not_in_5 = ColumnPredicate::NotIn(Arc::from([ScalarValue::Float32(5.0)]));

    // Unknown nan_count -> MUST stay Partial (NaN satisfies != 5.0).
    assert_eq!(
        eval_single_predicate(
            &meta,
            0,
            not_eq_5.clone(),
            false,
            false,
            StatisticsTrustPolicy::SpecCompliant
        ),
        PruningResult::Partial
    );
    assert_eq!(
        eval_single_predicate(
            &meta,
            0,
            not_in_5.clone(),
            false,
            false,
            StatisticsTrustPolicy::SpecCompliant
        ),
        PruningResult::Partial
    );

    // Known nan_count == 0 -> AllExcluded!
    assert_eq!(
        eval_single_predicate(
            &meta,
            1,
            not_eq_5,
            false,
            false,
            StatisticsTrustPolicy::SpecCompliant
        ),
        PruningResult::AllExcluded
    );
    assert_eq!(
        eval_single_predicate(
            &meta,
            1,
            not_in_5,
            false,
            false,
            StatisticsTrustPolicy::SpecCompliant
        ),
        PruningResult::AllExcluded
    );
}

#[test]
fn float_ieee_total_order_neg_zero_matches_pos_zero_and_all_nan_handled() {
    let schema = schema_with_fields(vec![prim_field(
        "f",
        PhysicalType::FLOAT,
        None,
        None,
        None,
        None,
    )]);

    // RG 0: IEEE_754_TOTAL_ORDER with min = -0.0, max = -0.0, nan_count omitted.
    let neg_zero_stats = Statistics::new(
        Some(StatValue::from(-0.0f32)),
        Some(StatValue::from(-0.0f32)),
    )
    .with_null_count(Some(0));
    // RG 1: IEEE_754_TOTAL_ORDER with min = +NaN, max = +NaN (every non-null is NaN).
    let pos_nan = f32::from_bits(0x7fc0_0000);
    let all_pos_nan_stats = Statistics::new(
        Some(StatValue::from(pos_nan)),
        Some(StatValue::from(pos_nan)),
    )
    .with_null_count(Some(0));

    let meta = make_reader_metadata(
        schema,
        Some("par1"),
        Some(vec![ColumnOrder::IEEE_754_TOTAL_ORDER]),
        vec![
            single_col_rg(3, Some(neg_zero_stats)),
            single_col_rg(3, Some(all_pos_nan_stats)),
        ],
        SchemaOptions::default(),
    );

    // -0.0 == +0.0 in SQL -> AllMatched (NEVER AllExcluded!).
    assert_eq!(
        eval_single_predicate(
            &meta,
            0,
            ColumnPredicate::Eq(ScalarValue::Float32(0.0)),
            false,
            false,
            StatisticsTrustPolicy::SpecCompliant,
        ),
        PruningResult::AllMatched
    );
    assert_eq!(
        eval_single_predicate(
            &meta,
            0,
            ColumnPredicate::Range {
                lower: Some((ScalarValue::Float32(0.0), false)),
                upper: None,
            },
            false,
            false,
            StatisticsTrustPolicy::SpecCompliant,
        ),
        PruningResult::AllExcluded
    );

    // RG 1: all values are +NaN, zero nulls -> Eq(5.0) is AllExcluded, NotEq(5.0) is AllMatched.
    assert_eq!(
        eval_single_predicate(
            &meta,
            1,
            ColumnPredicate::Eq(ScalarValue::Float32(5.0)),
            false,
            false,
            StatisticsTrustPolicy::SpecCompliant,
        ),
        PruningResult::AllExcluded
    );
    assert_eq!(
        eval_single_predicate(
            &meta,
            1,
            ColumnPredicate::NotEq(ScalarValue::Float32(5.0)),
            false,
            false,
            StatisticsTrustPolicy::SpecCompliant,
        ),
        PruningResult::AllMatched
    );
}

#[test]
fn float_type_defined_order_zero_widening_exactness_and_nan_discard() {
    let schema = schema_with_fields(vec![prim_field(
        "f",
        PhysicalType::FLOAT,
        None,
        None,
        None,
        None,
    )]);
    let orders = vec![ColumnOrder::TYPE_DEFINED_ORDER(SortOrder::SIGNED)];

    // RG 0: min = +0.0 (explicit exact), max = -0.0 (absent exactness wire flag).
    let zero_stats = Statistics::new(
        Some(StatValue::from(0.0f32)),
        Some(StatValue::from(-0.0f32)),
    )
    .with_min_is_exact(true)
    .with_max_is_exact(true)
    .with_raw_max_is_exact(None)
    .with_null_count(Some(0));

    // RG 1: NaN in min under TYPE_DEFINED_ORDER -> both bounds discarded.
    let nan_bound_stats = Statistics::new(
        Some(StatValue::from(f32::NAN)),
        Some(StatValue::from(10.0f32)),
    )
    .with_null_count(Some(0));

    // RG 2: [NaN, NULL] (num_values=2, null_count=1, nan_count=1)
    let nan_and_null = Statistics::new(None, None)
        .with_null_count(Some(1))
        .with_nan_count(Some(1));

    // RG 3: [NaN, NaN] (num_values=2, null_count=0, nan_count=2)
    let all_nans = Statistics::new(None, None)
        .with_null_count(Some(0))
        .with_nan_count(Some(2));

    let meta = make_reader_metadata(
        schema,
        Some("par1"),
        Some(orders),
        vec![
            single_col_rg(2, Some(zero_stats)),
            single_col_rg(2, Some(nan_bound_stats)),
            single_col_rg(2, Some(nan_and_null)),
            single_col_rg(2, Some(all_nans)),
        ],
        SchemaOptions::default(),
    );

    let conv = StatisticsConverter::try_new(&meta, 0).unwrap();
    let mins = conv.row_group_mins(&[0, 1]).unwrap();
    let maxes = conv.row_group_maxes(&[0, 1]).unwrap();
    let mins = mins.as_any().downcast_ref::<Float32Array>().unwrap();
    let maxes = maxes.as_any().downcast_ref::<Float32Array>().unwrap();

    // +0.0 min widened to -0.0; -0.0 max widened to +0.0.
    assert!(mins.value(0).is_sign_negative() && mins.value(0) == 0.0);
    assert!(maxes.value(0).is_sign_positive() && maxes.value(0) == 0.0);
    // NaN bound discarded.
    assert!(mins.is_null(1));
    assert!(maxes.is_null(1));

    // Exactness: synthesized min demotes Some(true) -> Some(false); absent raw max stays NULL.
    let min_exact = conv.row_group_is_min_exact(&[0, 1]).unwrap();
    let max_exact = conv.row_group_is_max_exact(&[0, 1]).unwrap();
    assert_eq!(min_exact, BooleanArray::from(vec![Some(false), None]));
    assert_eq!(max_exact, BooleanArray::from(vec![None, None]));

    // [NaN, NULL] + IsNotNull -> Partial; Eq(5.0) -> AllExcluded; NotEq(5.0) -> Partial.
    assert_eq!(
        eval_single_predicate(
            &meta,
            2,
            ColumnPredicate::IsNotNull,
            false,
            false,
            StatisticsTrustPolicy::SpecCompliant
        ),
        PruningResult::Partial
    );
    assert_eq!(
        eval_single_predicate(
            &meta,
            2,
            ColumnPredicate::Eq(ScalarValue::Float32(5.0)),
            false,
            false,
            StatisticsTrustPolicy::SpecCompliant
        ),
        PruningResult::AllExcluded
    );
    assert_eq!(
        eval_single_predicate(
            &meta,
            2,
            ColumnPredicate::NotEq(ScalarValue::Float32(5.0)),
            false,
            false,
            StatisticsTrustPolicy::SpecCompliant
        ),
        PruningResult::Partial
    );
    assert_eq!(
        eval_single_predicate(
            &meta,
            2,
            ColumnPredicate::NotEq(ScalarValue::Float32(5.0)),
            true,
            false,
            StatisticsTrustPolicy::SpecCompliant
        ),
        PruningResult::AllMatched
    );

    // [NaN, NaN] + IsNotNull -> AllMatched; Eq(5.0) -> AllExcluded; NotEq(5.0) -> AllMatched.
    assert_eq!(
        eval_single_predicate(
            &meta,
            3,
            ColumnPredicate::IsNotNull,
            false,
            false,
            StatisticsTrustPolicy::SpecCompliant
        ),
        PruningResult::AllMatched
    );
    assert_eq!(
        eval_single_predicate(
            &meta,
            3,
            ColumnPredicate::Eq(ScalarValue::Float32(5.0)),
            false,
            false,
            StatisticsTrustPolicy::SpecCompliant
        ),
        PruningResult::AllExcluded
    );
    assert_eq!(
        eval_single_predicate(
            &meta,
            3,
            ColumnPredicate::NotEq(ScalarValue::Float32(5.0)),
            false,
            false,
            StatisticsTrustPolicy::SpecCompliant
        ),
        PruningResult::AllMatched
    );
}

// ---------------------------------------------------------------------------
// 4. Open range, Utf8Mode::Replace, UInt8 Eq(-1), FLOAT16, INT32->UInt8, StartsWith

#[test]
fn open_range_bound_is_partial_not_all_matched() {
    let schema = schema_with_fields(vec![prim_field(
        "x",
        PhysicalType::INT32,
        None,
        None,
        None,
        None,
    )]);
    let orders = FileMetaData::column_orders_for(&schema);
    let stats = Statistics::new(Some(StatValue::from(10i32)), Some(StatValue::from(20i32)))
        .with_null_count(Some(0));
    let meta = make_reader_metadata(
        schema,
        Some("par1"),
        Some(orders),
        vec![single_col_rg(5, Some(stats))],
        SchemaOptions::default(),
    );

    // (10, 20] with min == 10: row with 10 fails -> Partial (NOT AllMatched).
    assert_eq!(
        eval_single_predicate(
            &meta,
            0,
            ColumnPredicate::Range {
                lower: Some((ScalarValue::Int32(10), false)),
                upper: Some((ScalarValue::Int32(20), true)),
            },
            false,
            false,
            StatisticsTrustPolicy::SpecCompliant,
        ),
        PruningResult::Partial
    );

    // [10, 20] with min == 10, max == 20, null_count == 0 -> AllMatched.
    assert_eq!(
        eval_single_predicate(
            &meta,
            0,
            ColumnPredicate::Range {
                lower: Some((ScalarValue::Int32(10), true)),
                upper: Some((ScalarValue::Int32(20), true)),
            },
            false,
            false,
            StatisticsTrustPolicy::SpecCompliant,
        ),
        PruningResult::AllMatched
    );
}

#[test]
fn utf8_replace_mode_disables_order_pruning_and_replacement_char_eq() {
    let schema = schema_with_fields(vec![prim_field(
        "s",
        PhysicalType::BYTE_ARRAY,
        Some(LogicalType::String),
        Some(ConvertedType::UTF8),
        None,
        None,
    )]);
    let orders = FileMetaData::column_orders_for(&schema);
    // Invalid byte [F1] sits between F0 90 80 80 (U+10000) and F2 80 80 80,
    // and replaces to U+FFFD (< U+10000).
    let stats = Statistics::new(
        Some(StatValue::new(&[0xF0, 0x90, 0x80, 0x80])),
        Some(StatValue::new(&[0xF2, 0x80, 0x80, 0x80])),
    )
    .with_null_count(Some(0));

    let opts = SchemaOptions {
        utf8_mode: Utf8Mode::Replace,
        ..Default::default()
    };
    let meta = make_reader_metadata(
        schema,
        Some("par1"),
        Some(orders),
        vec![single_col_rg(3, Some(stats))],
        opts,
    );

    // Order predicate `s < U+10000` must NOT exclude (invalid byte replaces to U+FFFD < U+10000).
    assert_eq!(
        eval_single_predicate(
            &meta,
            0,
            ColumnPredicate::Range {
                lower: None,
                upper: Some((
                    ScalarValue::Bytes(Bytes::from("\u{10000}".as_bytes().to_vec())),
                    false
                )),
            },
            false,
            true,
            StatisticsTrustPolicy::SpecCompliant,
        ),
        PruningResult::Partial
    );

    // Eq("abc") contains no U+FFFD and lies outside [F0..., F2...] -> AllExcluded.
    assert_eq!(
        eval_single_predicate(
            &meta,
            0,
            ColumnPredicate::Eq(ScalarValue::Bytes(Bytes::from_static(b"abc"))),
            false,
            true,
            StatisticsTrustPolicy::SpecCompliant,
        ),
        PruningResult::AllExcluded
    );

    // Eq("\u{FFFD}") must NOT exclude (an invalid byte could replace to U+FFFD).
    assert_eq!(
        eval_single_predicate(
            &meta,
            0,
            ColumnPredicate::Eq(ScalarValue::Bytes(Bytes::from(
                "\u{FFFD}".as_bytes().to_vec()
            ))),
            false,
            true,
            StatisticsTrustPolicy::SpecCompliant,
        ),
        PruningResult::Partial
    );
}

#[test]
fn uint8_out_of_range_null_allowed_folds_to_is_null() {
    let schema = schema_with_fields(vec![prim_field(
        "u",
        PhysicalType::INT32,
        Some(LogicalType::Integer(IntType {
            bit_width: 8,
            is_signed: false,
        })),
        Some(ConvertedType::UINT_8),
        None,
        None,
    )]);
    let orders = FileMetaData::column_orders_for(&schema);

    let rg_no_nulls = Statistics::new(Some(StatValue::from(1u32)), Some(StatValue::from(5u32)))
        .with_null_count(Some(0));
    let rg_unknown_nulls =
        Statistics::new(Some(StatValue::from(1u32)), Some(StatValue::from(5u32)));
    let rg_all_null = Statistics::new(None, None).with_null_count(Some(4));

    let meta = make_reader_metadata(
        schema,
        Some("par1"),
        Some(orders),
        vec![
            single_col_rg(4, Some(rg_no_nulls)),
            single_col_rg(4, Some(rg_unknown_nulls)),
            single_col_rg(4, Some(rg_all_null)),
        ],
        SchemaOptions::default(),
    );

    let pred = ColumnPredicate::Eq(ScalarValue::Int64(-1));
    assert_eq!(
        eval_single_predicate(
            &meta,
            0,
            pred.clone(),
            true,
            false,
            StatisticsTrustPolicy::SpecCompliant
        ),
        PruningResult::AllExcluded
    );
    assert_eq!(
        eval_single_predicate(
            &meta,
            1,
            pred.clone(),
            true,
            false,
            StatisticsTrustPolicy::SpecCompliant
        ),
        PruningResult::Partial
    );
    assert_eq!(
        eval_single_predicate(
            &meta,
            2,
            pred,
            true,
            false,
            StatisticsTrustPolicy::SpecCompliant
        ),
        PruningResult::AllMatched
    );
}

#[test]
fn float16_non_representable_and_int32_wrapping_to_uint8() {
    // 1) FLOAT16 with non-representable f32 scalar `1.0001_f32`.
    let f16_schema = schema_with_fields(vec![prim_field(
        "h",
        PhysicalType::FIXED_LEN_BYTE_ARRAY,
        Some(LogicalType::Float16),
        None,
        Some(2),
        None,
    )]);
    let f16_orders = FileMetaData::column_orders_for(&f16_schema);
    let f16_stats = Statistics::new(
        Some(StatValue::new(&F16::from_f32(1.0).to_le_bytes())),
        Some(StatValue::new(&F16::from_f32(2.0).to_le_bytes())),
    )
    .with_null_count(Some(0));
    let f16_meta = make_reader_metadata(
        f16_schema,
        Some("par1"),
        Some(f16_orders),
        vec![single_col_rg(3, Some(f16_stats))],
        SchemaOptions::default(),
    );
    assert_eq!(
        eval_single_predicate(
            &f16_meta,
            0,
            ColumnPredicate::Eq(ScalarValue::Float32(1.0001)),
            false,
            false,
            StatisticsTrustPolicy::SpecCompliant,
        ),
        PruningResult::AllExcluded
    );

    // 2) INT32 UINT_8 column (narrow-int wrapping `v as u8` decode):
    //    out-of-range value 256 wraps to 0 on decode, so stats pruning MUST stay Partial
    //    and StatisticsConverter returns NULL for out-of-range max=256 instead of wrapping.
    let int_schema = schema_with_fields(vec![prim_field(
        "x",
        PhysicalType::INT32,
        Some(LogicalType::Integer(IntType {
            bit_width: 8,
            is_signed: false,
        })),
        Some(ConvertedType::UINT_8),
        None,
        None,
    )]);
    let int_orders = FileMetaData::column_orders_for(&int_schema);
    let int_stats = Statistics::new(Some(StatValue::from(1u32)), Some(StatValue::from(256u32)))
        .with_null_count(Some(0));
    let wrapped_meta = make_reader_metadata(
        int_schema,
        Some("par1"),
        Some(int_orders),
        vec![single_col_rg(2, Some(int_stats))],
        SchemaOptions::default(),
    );

    assert_eq!(
        eval_single_predicate(
            &wrapped_meta,
            0,
            ColumnPredicate::Eq(ScalarValue::Int32(0)),
            false,
            false,
            StatisticsTrustPolicy::SpecCompliant,
        ),
        PruningResult::Partial
    );
    let conv = StatisticsConverter::try_new(&wrapped_meta, 0).unwrap();
    let maxes = conv.row_group_maxes(&[0]).unwrap();
    assert_eq!(maxes.data_type(), &DataType::UInt8);
    assert!(
        maxes
            .as_any()
            .downcast_ref::<UInt8Array>()
            .unwrap()
            .is_null(0)
    );
}

#[test]
fn starts_with_pruning_and_all_ff_prefix() {
    assert_eq!(next_prefix(b"ab"), Some(b"ac".to_vec()));
    assert_eq!(next_prefix(b"a\xff"), Some(b"b".to_vec()));
    assert_eq!(next_prefix(b"\xff\xff"), None);

    let schema = schema_with_fields(vec![prim_field(
        "b",
        PhysicalType::BYTE_ARRAY,
        None,
        None,
        None,
        None,
    )]);
    let orders = FileMetaData::column_orders_for(&schema);

    // RG 0: ["aa", "ab"] -> max < "foo" -> AllExcluded
    let rg0 = Statistics::new(Some(StatValue::new(b"aa")), Some(StatValue::new(b"ab")))
        .with_null_count(Some(0));
    // RG 1: ["fop", "fz"] -> min >= "fop" = next_prefix("foo") -> AllExcluded
    let rg1 = Statistics::new(Some(StatValue::new(b"fop")), Some(StatValue::new(b"fz")))
        .with_null_count(Some(0));
    // RG 2: ["foo1", "foo9"] -> both start with "foo", null_count == 0 -> AllMatched
    let rg2 = Statistics::new(Some(StatValue::new(b"foo1")), Some(StatValue::new(b"foo9")))
        .with_null_count(Some(0));
    // RG 3: [b"\xff\xff\x01", b"\xff\xff\x99"] -> StartsWith(b"\xff\xff") AllMatched without panic
    let rg3 = Statistics::new(
        Some(StatValue::new(b"\xff\xff\x01")),
        Some(StatValue::new(b"\xff\xff\x99")),
    )
    .with_null_count(Some(0));

    let meta = make_reader_metadata(
        schema,
        Some("par1"),
        Some(orders),
        vec![
            single_col_rg(2, Some(rg0)),
            single_col_rg(2, Some(rg1)),
            single_col_rg(2, Some(rg2)),
            single_col_rg(2, Some(rg3)),
        ],
        SchemaOptions::default(),
    );

    let foo = ColumnPredicate::StartsWith(Bytes::from_static(b"foo"));
    assert_eq!(
        eval_single_predicate(
            &meta,
            0,
            foo.clone(),
            false,
            false,
            StatisticsTrustPolicy::SpecCompliant
        ),
        PruningResult::AllExcluded
    );
    assert_eq!(
        eval_single_predicate(
            &meta,
            1,
            foo.clone(),
            false,
            false,
            StatisticsTrustPolicy::SpecCompliant
        ),
        PruningResult::AllExcluded
    );
    assert_eq!(
        eval_single_predicate(
            &meta,
            2,
            foo,
            false,
            false,
            StatisticsTrustPolicy::SpecCompliant
        ),
        PruningResult::AllMatched
    );

    let ff = ColumnPredicate::StartsWith(Bytes::from_static(b"\xff\xff"));
    assert_eq!(
        eval_single_predicate(
            &meta,
            0,
            ff.clone(),
            false,
            false,
            StatisticsTrustPolicy::SpecCompliant
        ),
        PruningResult::AllExcluded
    );
    assert_eq!(
        eval_single_predicate(
            &meta,
            3,
            ff,
            false,
            false,
            StatisticsTrustPolicy::SpecCompliant
        ),
        PruningResult::AllMatched
    );
}

// ---------------------------------------------------------------------------
// 5. StatisticsConverter API (dictionary unwrap, Date64, exactness, page index)

#[test]
fn statistics_converter_rg_and_page_arrays() {
    let schema = schema_with_fields(vec![
        prim_field(
            "dict_str",
            PhysicalType::BYTE_ARRAY,
            Some(LogicalType::String),
            Some(ConvertedType::UTF8),
            None,
            None,
        ),
        prim_field(
            "d",
            PhysicalType::INT32,
            Some(LogicalType::Date),
            Some(ConvertedType::DATE),
            None,
            None,
        ),
    ]);
    let orders = FileMetaData::column_orders_for(&schema);

    let s0 = Statistics::new(
        Some(StatValue::new(b"alpha")),
        Some(StatValue::new(b"beta")),
    )
    .with_null_count(Some(2))
    .with_distinct_count(Some(5))
    .with_min_is_exact(true)
    .with_max_is_exact(false);
    let s1 = Statistics::new(
        Some(StatValue::new(b"gamma")),
        Some(StatValue::new(b"omega")),
    )
    .with_min_is_exact(false)
    .with_raw_min_is_exact(None)
    .with_max_is_exact(false)
    .with_raw_max_is_exact(None);

    let d0 = Statistics::new(Some(StatValue::from(1i32)), Some(StatValue::from(2i32)))
        .with_null_count(Some(0));
    let d1 = Statistics::new(Some(StatValue::from(10i32)), Some(StatValue::from(20i32)));

    let mut rg0 = RowGroupMetaData::default();
    rg0.num_rows = 10;
    rg0.columns = vec![
        chunk_with_stats(10, Some(s0)),
        chunk_with_stats(10, Some(d0)),
    ];
    let mut rg1 = RowGroupMetaData::default();
    rg1.num_rows = 8;
    rg1.columns = vec![chunk_with_stats(8, Some(s1)), chunk_with_stats(8, Some(d1))];

    let base_meta = make_reader_metadata(
        schema,
        Some("par1"),
        Some(orders),
        vec![rg0, rg1],
        SchemaOptions::default(),
    );
    let requested = Arc::new(Schema::new(vec![
        Field::new(
            "dict_str",
            DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
            true,
        ),
        Field::new("d", DataType::Date64, true),
    ]));
    let meta = base_meta.with_requested_schema(requested).unwrap();

    // Error handling for invalid leaf / name / row group.
    assert!(StatisticsConverter::try_new(&meta, 99).is_err());
    assert!(StatisticsConverter::for_name(&meta, "missing").is_err());
    let dict_conv = StatisticsConverter::for_name(&meta, "dict_str").unwrap();
    assert_eq!(dict_conv.leaf_index(), 0);
    assert!(dict_conv.row_group_mins(&[5]).is_err());
    assert!(dict_conv.page_mins(5).is_err());
    assert!(dict_conv.page_mins(0).unwrap().is_none());
    assert!(dict_conv.page_row_counts(0).unwrap().is_none());

    // Dictionary unwrapping to Utf8.
    let mins = dict_conv.row_group_mins(&[1, 0]).unwrap();
    assert_eq!(mins.data_type(), &DataType::Utf8);
    assert_eq!(
        mins.as_any().downcast_ref::<StringArray>().unwrap(),
        &StringArray::from(vec![Some("gamma"), Some("alpha")])
    );

    // Null counts: default NULL for missing vs 0 with `missing_null_counts_as_zero`.
    assert_eq!(
        dict_conv.row_group_null_counts(&[0, 1]).unwrap(),
        UInt64Array::from(vec![Some(2), None])
    );
    assert_eq!(
        dict_conv
            .with_missing_null_counts_as_zero(true)
            .row_group_null_counts(&[0, 1])
            .unwrap(),
        UInt64Array::from(vec![Some(2), Some(0)])
    );

    // Distinct counts & raw exactness (NULL where Thrift flag absent).
    assert_eq!(
        dict_conv.row_group_distinct_counts(&[0, 1]).unwrap(),
        UInt64Array::from(vec![Some(5), None])
    );
    assert_eq!(
        dict_conv.row_group_is_min_exact(&[0, 1]).unwrap(),
        BooleanArray::from(vec![Some(true), None])
    );
    assert_eq!(
        dict_conv.row_group_is_max_exact(&[0, 1]).unwrap(),
        BooleanArray::from(vec![Some(false), None])
    );

    // Date32 -> Date64 scaling by 86_400_000 ms/day.
    let date_conv = StatisticsConverter::for_name(&meta, "d").unwrap();
    let d_mins = date_conv.row_group_mins(&[0, 1]).unwrap();
    assert_eq!(
        d_mins.as_any().downcast_ref::<Date64Array>().unwrap(),
        &Date64Array::from(vec![Some(86_400_000), Some(864_000_000)])
    );

    // Attach page indexes and verify page_* accessors (including a null page).
    let mut cib = ColumnIndexBuilder::new(PhysicalType::BYTE_ARRAY);
    cib.append(false, b"aa", b"az", Some(1), None);
    cib.append(true, b"", b"", Some(4), None);
    cib.append(false, b"ba", b"bz", Some(0), None);
    let mut oib = OffsetIndexBuilder::new();
    oib.append(100, 50, 3, None);
    oib.append(150, 20, 4, None);
    oib.append(170, 50, 3, None);

    let mut pi = TestPageIndex::default();
    pi.col.insert((0, 0), Arc::new(cib.build().unwrap()));
    pi.off.insert((0, 0), Arc::new(oib.build()));
    let meta_with_pi = meta.with_page_index(Arc::new(pi));

    let p_conv = StatisticsConverter::for_name(&meta_with_pi, "dict_str").unwrap();
    let p_mins = p_conv.page_mins(0).unwrap().unwrap();
    let p_maxes = p_conv.page_maxes(0).unwrap().unwrap();
    assert_eq!(
        p_mins.as_any().downcast_ref::<StringArray>().unwrap(),
        &StringArray::from(vec![Some("aa"), None, Some("ba")])
    );
    assert_eq!(
        p_maxes.as_any().downcast_ref::<StringArray>().unwrap(),
        &StringArray::from(vec![Some("az"), None, Some("bz")])
    );
    assert_eq!(
        p_conv.page_null_counts(0).unwrap().unwrap(),
        UInt64Array::from(vec![Some(1), Some(4), Some(0)])
    );
    assert_eq!(
        p_conv.page_row_counts(0).unwrap().unwrap(),
        UInt64Array::from(vec![Some(3), Some(4), Some(3)])
    );

    // Direct resolve_page_stats check on null page.
    let parquet = meta_with_pi.parquet_metadata();
    let ci = meta_with_pi
        .page_index()
        .unwrap()
        .column_index(0, 0)
        .unwrap();
    let p1 = resolve_page_stats(
        &parquet.file_metadata,
        0,
        meta_with_pi.parquet_schema().column(0),
        &ci,
        1,
        Some(4),
    );
    assert!(p1.all_null);
    assert!(p1.min.is_none());
}

// ---------------------------------------------------------------------------
// 6. Row-group conjunction (`eval_row_group_stats`) & `AllMatched` gating

#[test]
fn eval_row_group_stats_all_matched_and_opaque_dynamic_gating() {
    let schema = schema_with_fields(vec![
        prim_field("a", PhysicalType::INT32, None, None, None, None),
        prim_field("b", PhysicalType::INT32, None, None, None, None),
    ]);
    let orders = FileMetaData::column_orders_for(&schema);

    let mut rg = RowGroupMetaData::default();
    rg.num_rows = 10;
    rg.columns = vec![
        chunk_with_stats(
            10,
            Some(
                Statistics::new(Some(StatValue::from(10i32)), Some(StatValue::from(20i32)))
                    .with_null_count(Some(0)),
            ),
        ),
        chunk_with_stats(
            10,
            Some(
                Statistics::new(Some(StatValue::from(100i32)), Some(StatValue::from(200i32)))
                    .with_null_count(Some(0)),
            ),
        ),
    ];
    let meta = make_reader_metadata(
        schema,
        Some("par1"),
        Some(orders),
        vec![rg],
        SchemaOptions::default(),
    );
    let parquet = meta.parquet_metadata();

    // 1) All static filters AllMatched -> RowGroupStatsOutcome::AllMatched.
    let all_match_filters = vec![
        Filter::Column {
            target: ColumnTarget::Name("a".to_owned()),
            predicate: ColumnPredicate::Range {
                lower: Some((ScalarValue::Int32(0), true)),
                upper: Some((ScalarValue::Int32(30), true)),
            },
            null_allowed: false,
        },
        Filter::Column {
            target: ColumnTarget::Name("b".to_owned()),
            predicate: ColumnPredicate::Range {
                lower: Some((ScalarValue::Int32(50), true)),
                upper: None,
            },
            null_allowed: false,
        },
    ];
    let compiled = compile_for_meta(&meta, &all_match_filters, false);
    let eval = eval_row_group_stats(
        &parquet.file_metadata,
        &parquet.row_groups[0],
        &compiled,
        StatisticsTrustPolicy::SpecCompliant,
    );
    assert_eq!(eval.outcome, RowGroupStatsOutcome::AllMatched);
    assert_eq!(eval.matched_filters, vec![true, true]);

    // 2) Mixed AllMatched + Partial -> Partial with per-filter matched mask.
    let mixed_filters = vec![
        all_match_filters[0].clone(),
        Filter::Column {
            target: ColumnTarget::Name("b".to_owned()),
            predicate: ColumnPredicate::Eq(ScalarValue::Int32(150)),
            null_allowed: false,
        },
    ];
    let compiled_mixed = compile_for_meta(&meta, &mixed_filters, false);
    let eval_mixed = eval_row_group_stats(
        &parquet.file_metadata,
        &parquet.row_groups[0],
        &compiled_mixed,
        StatisticsTrustPolicy::SpecCompliant,
    );
    assert_eq!(eval_mixed.outcome, RowGroupStatsOutcome::Partial);
    assert_eq!(eval_mixed.matched_filters, vec![true, false]);

    // 3) DynamicColumn blocks AllMatched even when its snapshot matches,
    //    but excludes the row group when its snapshot proves AllExcluded.
    let dyn_source = TestDynamicFilter::new();
    dyn_source.update(ColumnPredicate::Range {
        lower: Some((ScalarValue::Int32(0), true)),
        upper: Some((ScalarValue::Int32(30), true)),
    });
    let dyn_filters = vec![
        all_match_filters[0].clone(),
        Filter::DynamicColumn {
            target: ColumnTarget::Name("a".to_owned()),
            source: dyn_source.clone(),
        },
    ];
    let compiled_dyn = compile_for_meta(&meta, &dyn_filters, false);
    let eval_dyn = eval_row_group_stats(
        &parquet.file_metadata,
        &parquet.row_groups[0],
        &compiled_dyn,
        StatisticsTrustPolicy::SpecCompliant,
    );
    assert_eq!(eval_dyn.outcome, RowGroupStatsOutcome::Partial);
    assert_eq!(eval_dyn.matched_filters, vec![true, false]);

    // Tighten dynamic filter past RG max -> Excluded.
    dyn_source.update(ColumnPredicate::Range {
        lower: Some((ScalarValue::Int32(100), true)),
        upper: None,
    });
    let eval_dyn_excluded = eval_row_group_stats(
        &parquet.file_metadata,
        &parquet.row_groups[0],
        &compiled_dyn,
        StatisticsTrustPolicy::SpecCompliant,
    );
    assert_eq!(
        eval_dyn_excluded.outcome,
        RowGroupStatsOutcome::DynamicExcluded
    );

    // 4) Opaque Batch filter blocks AllMatched.
    let opaque_filters = vec![
        all_match_filters[0].clone(),
        Filter::Batch {
            projection: Projection::names(["b"]),
            evaluator: Arc::new(|batch: &arrow_array::RecordBatch| {
                Ok(BooleanArray::from(vec![true; batch.num_rows()]))
            }),
        },
    ];
    let compiled_opaque = compile_for_meta(&meta, &opaque_filters, false);
    let eval_opaque = eval_row_group_stats(
        &parquet.file_metadata,
        &parquet.row_groups[0],
        &compiled_opaque,
        StatisticsTrustPolicy::SpecCompliant,
    );
    assert_eq!(eval_opaque.outcome, RowGroupStatsOutcome::Partial);
    assert_eq!(eval_opaque.matched_filters, vec![true, false]);

    // 5) Merged contradictory same-leaf filters (`a >= 25 AND a <= 15`) -> Excluded.
    let contradictory = vec![
        Filter::Column {
            target: ColumnTarget::Name("a".to_owned()),
            predicate: ColumnPredicate::Range {
                lower: Some((ScalarValue::Int32(25), true)),
                upper: None,
            },
            null_allowed: false,
        },
        Filter::Column {
            target: ColumnTarget::Name("a".to_owned()),
            predicate: ColumnPredicate::Range {
                lower: None,
                upper: Some((ScalarValue::Int32(15), true)),
            },
            null_allowed: false,
        },
    ];
    let compiled_contradictory = compile_for_meta(&meta, &contradictory, false);
    let eval_contradictory = eval_row_group_stats(
        &parquet.file_metadata,
        &parquet.row_groups[0],
        &compiled_contradictory,
        StatisticsTrustPolicy::SpecCompliant,
    );
    assert_eq!(eval_contradictory.outcome, RowGroupStatsOutcome::Excluded);
}

// ---------------------------------------------------------------------------
// 7. Linear Page Index pruning (`pruning/page_index.rs`)

fn chunk_with_range(
    num_values: i64,
    data_offset: i64,
    compressed_size: i64,
    stats: Option<Statistics>,
) -> ColumnChunkMetaData {
    let mut c = ColumnChunkMetaData::default();
    c.num_values = num_values;
    c.data_page_offset = data_offset;
    c.total_compressed_size = compressed_size;
    c.statistics = stats;
    c
}

#[test]
fn page_index_null_allowed_retains_null_and_mixed_pages() {
    let schema = schema_with_fields(vec![prim_field(
        "x",
        PhysicalType::INT32,
        None,
        None,
        None,
        None,
    )]);
    let orders = FileMetaData::column_orders_for(&schema);

    // 4 pages of 5 rows each (20 rows total):
    // Page 0: all-null (`null_pages[0] = true`, `null_count = 5`)
    // Page 1: [1..5] with `null_count = 1` (mixed, out of `Eq(50)` range!)
    // Page 2: [1..5] with `null_count = 0` (no nulls, out of `Eq(50)` range!)
    // Page 3: [40..60] with `null_count = 0` (in `Eq(50)` range!)
    let mut cib = ColumnIndexBuilder::new(PhysicalType::INT32);
    cib.append(true, &[], &[], Some(5), None);
    cib.append(
        false,
        &1i32.to_le_bytes(),
        &5i32.to_le_bytes(),
        Some(1),
        None,
    );
    cib.append(
        false,
        &1i32.to_le_bytes(),
        &5i32.to_le_bytes(),
        Some(0),
        None,
    );
    cib.append(
        false,
        &40i32.to_le_bytes(),
        &60i32.to_le_bytes(),
        Some(0),
        None,
    );
    let mut oib = OffsetIndexBuilder::new();
    oib.append(100, 50, 5, None);
    oib.append(150, 50, 5, None);
    oib.append(200, 50, 5, None);
    oib.append(250, 50, 5, None);

    let mut pi = TestPageIndex::default();
    pi.col.insert((0, 0), Arc::new(cib.build().unwrap()));
    pi.off.insert((0, 0), Arc::new(oib.build()));

    let mut rg = RowGroupMetaData::default();
    rg.num_rows = 20;
    rg.columns = vec![chunk_with_range(20, 100, 250, None)];

    let meta = make_reader_metadata(
        Arc::clone(&schema),
        Some("par1"),
        Some(orders.clone()),
        vec![rg.clone()],
        SchemaOptions::default(),
    )
    .with_page_index(Arc::new(pi));

    // Eq(50) with null_allowed = true: retains page 0 (all-null), page 1 (mixed, null_count=1),
    // and page 3 (in range); skips ONLY page 2 (out of range AND null_count == 0).
    let f_null_allowed = vec![Filter::Column {
        target: ColumnTarget::Name("x".into()),
        predicate: ColumnPredicate::Eq(ScalarValue::Int32(50)),
        null_allowed: true,
    }];
    let compiled = compile_for_meta(&meta, &f_null_allowed, false);
    let res = super::page_index::eval_page_index(&meta, 0, &compiled, &[false], None, false);
    assert_eq!(
        res,
        super::page_index::PageIndexPruning::Selection {
            selection: crate::selection::RowSelection::from_ranges(20, [0..10, 15..20]),
            pages_skipped: 1,
        }
    );

    // Same predicate when `null_counts` is ABSENT on ColumnIndex:
    // MUST retain ALL pages (pages 1 & 2 have unknown null_count, so cannot prune under null_allowed!).
    let mut cib_no_nc = ColumnIndexBuilder::new(PhysicalType::INT32);
    cib_no_nc.append(true, &[], &[], None, None);
    cib_no_nc.append(false, &1i32.to_le_bytes(), &5i32.to_le_bytes(), None, None);
    cib_no_nc.append(false, &1i32.to_le_bytes(), &5i32.to_le_bytes(), None, None);
    cib_no_nc.append(
        false,
        &40i32.to_le_bytes(),
        &60i32.to_le_bytes(),
        None,
        None,
    );
    let mut oib2 = OffsetIndexBuilder::new();
    oib2.append(100, 50, 5, None);
    oib2.append(150, 50, 5, None);
    oib2.append(200, 50, 5, None);
    oib2.append(250, 50, 5, None);
    let mut pi2 = TestPageIndex::default();
    pi2.col.insert((0, 0), Arc::new(cib_no_nc.build().unwrap()));
    pi2.off.insert((0, 0), Arc::new(oib2.build()));
    let meta_no_nc = make_reader_metadata(
        schema,
        Some("par1"),
        Some(orders),
        vec![rg],
        SchemaOptions::default(),
    )
    .with_page_index(Arc::new(pi2));
    let res2 = super::page_index::eval_page_index(&meta_no_nc, 0, &compiled, &[false], None, false);
    assert_eq!(
        res2,
        super::page_index::PageIndexPruning::Selection {
            selection: crate::selection::RowSelection::all(20),
            pages_skipped: 0,
        }
    );
}

#[test]
fn page_index_float_nan_neg_zero_utf8_replace_and_partial_degradation() {
    // A) Float NotEq(5.0) on [5.0, 5.0] page + IEEE_754_TOTAL_ORDER -0.0-only page + Eq(+0.0).
    let f_schema = schema_with_fields(vec![prim_field(
        "f",
        PhysicalType::FLOAT,
        None,
        None,
        None,
        None,
    )]);
    let mut cib = ColumnIndexBuilder::new(PhysicalType::FLOAT);
    // Page 0: [5.0, 5.0], null_count = 0, nan_count = None
    cib.append(
        false,
        &5.0f32.to_le_bytes(),
        &5.0f32.to_le_bytes(),
        Some(0),
        None,
    );
    // Page 1: [-0.0, -0.0], null_count = 0, nan_count = None
    cib.append(
        false,
        &(-0.0f32).to_le_bytes(),
        &(-0.0f32).to_le_bytes(),
        Some(0),
        None,
    );
    let ci = Arc::new(cib.build().unwrap());
    let mut oib = OffsetIndexBuilder::new();
    oib.append(100, 50, 4, None);
    oib.append(150, 50, 4, None);
    let oi = Arc::new(oib.build());
    let mut pi = TestPageIndex::default();
    pi.col.insert((0, 0), ci);
    pi.off.insert((0, 0), oi);
    let pi: Arc<dyn PageIndexProvider> = Arc::new(pi);

    let mut rg = RowGroupMetaData::default();
    rg.num_rows = 8;
    rg.columns = vec![chunk_with_range(8, 100, 150, None)];

    // Under TYPE_DEFINED_ORDER (no per-page nan_count): NotEq(5.0) MUST NOT prune page 0!
    let td_meta = make_reader_metadata(
        Arc::clone(&f_schema),
        Some("par1"),
        Some(vec![ColumnOrder::TYPE_DEFINED_ORDER(SortOrder::SIGNED)]),
        vec![rg.clone()],
        SchemaOptions::default(),
    )
    .with_page_index(Arc::clone(&pi));
    let not_eq_5 = vec![Filter::Column {
        target: ColumnTarget::Name("f".into()),
        predicate: ColumnPredicate::NotEq(ScalarValue::Float32(5.0)),
        null_allowed: false,
    }];
    let compiled_td = compile_for_meta(&td_meta, &not_eq_5, false);
    assert_eq!(
        super::page_index::eval_page_index(&td_meta, 0, &compiled_td, &[false], None, false),
        super::page_index::PageIndexPruning::Selection {
            selection: crate::selection::RowSelection::all(8),
            pages_skipped: 0,
        }
    );

    // Under IEEE_754_TOTAL_ORDER:
    // 1) Non-NaN [5.0, 5.0] proves 0 NaNs -> NotEq(5.0) DOES prune page 0 (keeps page 1)!
    // 2) -0.0-only page 1 + Eq(+0.0) MUST NOT prune page 1 (prunes page 0 only)!
    let ieee_meta = make_reader_metadata(
        f_schema,
        Some("par1"),
        Some(vec![ColumnOrder::IEEE_754_TOTAL_ORDER]),
        vec![rg],
        SchemaOptions::default(),
    )
    .with_page_index(pi);
    let compiled_ieee_neq = compile_for_meta(&ieee_meta, &not_eq_5, false);
    assert_eq!(
        super::page_index::eval_page_index(
            &ieee_meta,
            0,
            &compiled_ieee_neq,
            &[false],
            None,
            false
        ),
        super::page_index::PageIndexPruning::Selection {
            selection: crate::selection::RowSelection::from_ranges(8, std::iter::once(4..8)),
            pages_skipped: 1,
        }
    );
    let eq_pos_zero = vec![Filter::Column {
        target: ColumnTarget::Name("f".into()),
        predicate: ColumnPredicate::Eq(ScalarValue::Float32(0.0)),
        null_allowed: false,
    }];
    let compiled_ieee_eq = compile_for_meta(&ieee_meta, &eq_pos_zero, false);
    assert_eq!(
        super::page_index::eval_page_index(&ieee_meta, 0, &compiled_ieee_eq, &[false], None, false),
        super::page_index::PageIndexPruning::Selection {
            selection: crate::selection::RowSelection::from_ranges(8, std::iter::once(4..8)),
            pages_skipped: 1,
        }
    );

    // B) Utf8Mode::Replace on [F0 90 80 80 .. F2 80 80 80] + x < U+10000 MUST NOT prune!
    let s_schema = schema_with_fields(vec![prim_field(
        "s",
        PhysicalType::BYTE_ARRAY,
        Some(LogicalType::String),
        Some(ConvertedType::UTF8),
        None,
        None,
    )]);
    let s_orders = FileMetaData::column_orders_for(&s_schema);
    let mut cib_s = ColumnIndexBuilder::new(PhysicalType::BYTE_ARRAY);
    cib_s.append(
        false,
        &[0xF0, 0x90, 0x80, 0x80],
        &[0xF2, 0x80, 0x80, 0x80],
        Some(0),
        None,
    );
    let mut oib_s = OffsetIndexBuilder::new();
    oib_s.append(100, 60, 3, None);
    let mut pi_s = TestPageIndex::default();
    pi_s.col.insert((0, 0), Arc::new(cib_s.build().unwrap()));
    pi_s.off.insert((0, 0), Arc::new(oib_s.build()));
    let mut rg_s = RowGroupMetaData::default();
    rg_s.num_rows = 3;
    rg_s.columns = vec![chunk_with_range(3, 100, 60, None)];
    let s_meta = make_reader_metadata(
        s_schema,
        Some("par1"),
        Some(s_orders),
        vec![rg_s],
        SchemaOptions {
            utf8_mode: Utf8Mode::Replace,
            ..Default::default()
        },
    )
    .with_page_index(Arc::new(pi_s));
    let lt_u10000 = vec![Filter::Column {
        target: ColumnTarget::Name("s".into()),
        predicate: ColumnPredicate::Range {
            lower: None,
            upper: Some((
                ScalarValue::Bytes(Bytes::from("\u{10000}".as_bytes().to_vec())),
                false,
            )),
        },
        null_allowed: false,
    }];
    let compiled_s = compile_for_meta(&s_meta, &lt_u10000, true);
    assert_eq!(
        super::page_index::eval_page_index(&s_meta, 0, &compiled_s, &[false], None, false),
        super::page_index::PageIndexPruning::Selection {
            selection: crate::selection::RowSelection::all(3),
            pages_skipped: 0,
        }
    );

    // C) Partial / corrupt OffsetIndex graceful degradation:
    // Col 0 (`a`) has a valid 2-page index pruning page 0;
    // Col 1 (`b`) has a corrupt 0-row repeated continuation OffsetIndex -> ignored.
    let two_schema = schema_with_fields(vec![
        prim_field("a", PhysicalType::INT32, None, None, None, None),
        prim_field("b", PhysicalType::INT32, None, None, None, None),
    ]);
    let two_orders = FileMetaData::column_orders_for(&two_schema);
    let mut cib_a = ColumnIndexBuilder::new(PhysicalType::INT32);
    cib_a.append(
        false,
        &1i32.to_le_bytes(),
        &5i32.to_le_bytes(),
        Some(0),
        None,
    );
    cib_a.append(
        false,
        &10i32.to_le_bytes(),
        &20i32.to_le_bytes(),
        Some(0),
        None,
    );
    let mut oib_a = OffsetIndexBuilder::new();
    oib_a.append(100, 40, 5, None);
    oib_a.append(140, 40, 5, None);

    // Corrupt OffsetIndex on col 1 (`b`): duplicate first_row_index = 0.
    let mut cib_b = ColumnIndexBuilder::new(PhysicalType::INT32);
    cib_b.append(
        false,
        &1i32.to_le_bytes(),
        &2i32.to_le_bytes(),
        Some(0),
        None,
    );
    cib_b.append(
        false,
        &1i32.to_le_bytes(),
        &2i32.to_le_bytes(),
        Some(0),
        None,
    );
    let mut bad_oi_b = OffsetIndex::default();
    let mut l0 = par1_format::metadata::PageLocation::default();
    l0.offset = 200;
    l0.compressed_page_size = 40;
    l0.first_row_index = 0;
    let mut l1 = par1_format::metadata::PageLocation::default();
    l1.offset = 240;
    l1.compressed_page_size = 40;
    l1.first_row_index = 0; // invalid 0-row continuation
    bad_oi_b.page_locations = vec![l0, l1];

    let mut pi_two = TestPageIndex::default();
    pi_two.col.insert((0, 0), Arc::new(cib_a.build().unwrap()));
    pi_two.off.insert((0, 0), Arc::new(oib_a.build()));
    pi_two.col.insert((0, 1), Arc::new(cib_b.build().unwrap()));
    pi_two.off.insert((0, 1), Arc::new(bad_oi_b));

    let mut rg_two = RowGroupMetaData::default();
    rg_two.num_rows = 10;
    rg_two.columns = vec![
        chunk_with_range(10, 100, 100, None),
        chunk_with_range(10, 200, 100, None),
    ];
    let two_meta = make_reader_metadata(
        two_schema,
        Some("par1"),
        Some(two_orders),
        vec![rg_two],
        SchemaOptions::default(),
    )
    .with_page_index(Arc::new(pi_two));

    let filters_two = vec![
        Filter::Column {
            target: ColumnTarget::Name("a".into()),
            predicate: ColumnPredicate::Eq(ScalarValue::Int32(15)),
            null_allowed: false,
        },
        Filter::Column {
            target: ColumnTarget::Name("b".into()),
            predicate: ColumnPredicate::Eq(ScalarValue::Int32(999)), // would exclude all if bad_oi_b were trusted!
            null_allowed: false,
        },
    ];
    let compiled_two = compile_for_meta(&two_meta, &filters_two, false);
    assert_eq!(
        super::page_index::eval_page_index(
            &two_meta,
            0,
            &compiled_two,
            &[false, false],
            None,
            false
        ),
        super::page_index::PageIndexPruning::Selection {
            selection: crate::selection::RowSelection::from_ranges(10, std::iter::once(5..10)),
            pages_skipped: 1,
        }
    );
}

// ---------------------------------------------------------------------------
// 8. Whole-SBBF Bloom filter probing (`check_bloom_filter` & `eval_bloom_filters`)

#[test]
fn check_bloom_filter_plain_types_signed_zero_dual_probe_nan_and_errors() {
    use par1_format::bloom_filter::Sbbf;
    use par1_kernel::bloom::hash_bytes;

    let schema = schema_with_fields(vec![
        prim_field("i32", PhysicalType::INT32, None, None, None, None),
        prim_field("i64", PhysicalType::INT64, None, None, None, None),
        prim_field("f32", PhysicalType::FLOAT, None, None, None, None),
        prim_field("f64", PhysicalType::DOUBLE, None, None, None, None),
        prim_field(
            "f16",
            PhysicalType::FIXED_LEN_BYTE_ARRAY,
            Some(LogicalType::Float16),
            None,
            Some(2),
            None,
        ),
        prim_field("ba", PhysicalType::BYTE_ARRAY, None, None, None, None),
        prim_field(
            "flba4",
            PhysicalType::FIXED_LEN_BYTE_ARRAY,
            None,
            None,
            Some(4),
            None,
        ),
        prim_field("i96", PhysicalType::INT96, None, None, None, None),
        prim_field("b", PhysicalType::BOOLEAN, None, None, None, None),
        prim_field(
            "dec_flba8",
            PhysicalType::FIXED_LEN_BYTE_ARRAY,
            Some(LogicalType::Decimal(DecimalType {
                precision: 10,
                scale: 2,
            })),
            Some(ConvertedType::DECIMAL),
            Some(8),
            Some((10, 2)),
        ),
    ]);

    let make_sbbf = |items: &[&[u8]]| {
        let mut f = Sbbf::new_with_ndv_fpp(100, 0.001).unwrap();
        for item in items {
            f.insert_hash(hash_bytes(item));
        }
        f
    };

    // INT32 & INT64
    let f_i32 = make_sbbf(&[&42i32.to_le_bytes()]);
    assert!(super::check_bloom_filter(&f_i32, &ScalarValue::Int32(42), schema.column(0)).unwrap());
    assert!(!super::check_bloom_filter(&f_i32, &ScalarValue::Int32(7), schema.column(0)).unwrap());
    assert!(
        super::check_bloom_filter(&f_i32, &ScalarValue::Float32(42.0), schema.column(0)).is_err()
    );

    let f_i64 = make_sbbf(&[&99i64.to_le_bytes()]);
    assert!(super::check_bloom_filter(&f_i64, &ScalarValue::Int64(99), schema.column(1)).unwrap());
    assert!(!super::check_bloom_filter(&f_i64, &ScalarValue::Int64(1), schema.column(1)).unwrap());

    // FLOAT, DOUBLE, FLOAT16: insert ONLY -0.0, probe +0.0 (MUST hit via dual-probe!) & NaN (Ok(true))!
    let f_f32 = make_sbbf(&[&(-0.0f32).to_le_bytes()]);
    assert!(
        super::check_bloom_filter(&f_f32, &ScalarValue::Float32(0.0), schema.column(2)).unwrap()
    );
    assert!(
        super::check_bloom_filter(&f_f32, &ScalarValue::Float32(f32::NAN), schema.column(2))
            .unwrap()
    );
    assert!(
        !super::check_bloom_filter(&f_f32, &ScalarValue::Float32(3.5), schema.column(2)).unwrap()
    );

    let f_f64 = make_sbbf(&[&(-0.0f64).to_le_bytes()]);
    assert!(
        super::check_bloom_filter(&f_f64, &ScalarValue::Float64(0.0), schema.column(3)).unwrap()
    );
    assert!(
        super::check_bloom_filter(&f_f64, &ScalarValue::Float64(f64::NAN), schema.column(3))
            .unwrap()
    );
    assert!(
        !super::check_bloom_filter(&f_f64, &ScalarValue::Float64(3.5), schema.column(3)).unwrap()
    );

    let f_f16 = make_sbbf(&[
        &F16::NEG_ZERO.to_le_bytes(),
        &F16::from_f32(1.5).to_le_bytes(),
    ]);
    assert!(
        super::check_bloom_filter(&f_f16, &ScalarValue::Float32(0.0), schema.column(4)).unwrap()
    );
    assert!(
        super::check_bloom_filter(&f_f16, &ScalarValue::Float32(f32::NAN), schema.column(4))
            .unwrap()
    );
    assert!(
        !super::check_bloom_filter(&f_f16, &ScalarValue::Float32(1.0001), schema.column(4))
            .unwrap()
    );
    // Float64 scalar acceptance on FLOAT16: dual-probe 0.0, NaN -> true, exact hit, non-representable -> false.
    assert!(
        super::check_bloom_filter(&f_f16, &ScalarValue::Float64(0.0), schema.column(4)).unwrap()
    );
    assert!(
        super::check_bloom_filter(&f_f16, &ScalarValue::Float64(f64::NAN), schema.column(4))
            .unwrap()
    );
    assert!(
        super::check_bloom_filter(&f_f16, &ScalarValue::Float64(1.5), schema.column(4)).unwrap()
    );
    assert!(
        !super::check_bloom_filter(&f_f16, &ScalarValue::Float64(1.0001), schema.column(4))
            .unwrap()
    );

    // BYTE_ARRAY (raw bytes, no length prefix) & FLBA(4) & INT96 (12 raw bytes)
    let f_ba = make_sbbf(&[b"hello"]);
    assert!(
        super::check_bloom_filter(
            &f_ba,
            &ScalarValue::Bytes(Bytes::from_static(b"hello")),
            schema.column(5)
        )
        .unwrap()
    );
    assert!(
        !super::check_bloom_filter(
            &f_ba,
            &ScalarValue::Bytes(Bytes::from_static(b"world")),
            schema.column(5)
        )
        .unwrap()
    );

    let f_flba = make_sbbf(&[b"abcd"]);
    assert!(
        super::check_bloom_filter(
            &f_flba,
            &ScalarValue::Bytes(Bytes::from_static(b"abcd")),
            schema.column(6)
        )
        .unwrap()
    );
    assert!(
        super::check_bloom_filter(
            &f_flba,
            &ScalarValue::Bytes(Bytes::from_static(b"ab")),
            schema.column(6)
        )
        .is_err()
    );

    let i96_val = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
    let f_i96 = make_sbbf(&[&i96_val]);
    assert!(
        super::check_bloom_filter(
            &f_i96,
            &ScalarValue::Bytes(Bytes::copy_from_slice(&i96_val)),
            schema.column(7)
        )
        .unwrap()
    );
    assert!(
        super::check_bloom_filter(
            &f_i96,
            &ScalarValue::Bytes(Bytes::from_static(b"short")),
            schema.column(7)
        )
        .is_err()
    );

    // BOOLEAN rejected with InvalidInput.
    let f_bool = Sbbf::new_with_ndv_fpp(10, 0.01).unwrap();
    assert!(matches!(
        super::check_bloom_filter(&f_bool, &ScalarValue::Bool(true), schema.column(8)),
        Err(par1_format::errors::ParquetError::InvalidInput(_))
    ));

    // FLBA DECIMAL accepts Int32, Int64, and Int128 scalars encoded as signed big-endian.
    let f_dec_flba = make_sbbf(&[&12345i64.to_be_bytes(), &(-50i64).to_be_bytes()]);
    assert!(
        super::check_bloom_filter(&f_dec_flba, &ScalarValue::Int32(12345), schema.column(9))
            .unwrap()
    );
    assert!(
        super::check_bloom_filter(&f_dec_flba, &ScalarValue::Int64(-50), schema.column(9)).unwrap()
    );
    assert!(
        super::check_bloom_filter(&f_dec_flba, &ScalarValue::Int128(12345), schema.column(9))
            .unwrap()
    );
    assert!(
        !super::check_bloom_filter(&f_dec_flba, &ScalarValue::Int64(999), schema.column(9))
            .unwrap()
    );
}

#[test]
fn eval_bloom_filters_in_conjunct_null_allowed_and_capability_guards() {
    use par1_format::bloom_filter::Sbbf;
    use par1_kernel::bloom::hash_bytes;

    let schema = schema_with_fields(vec![
        prim_field("x", PhysicalType::INT32, None, None, None, None),
        prim_field(
            "u8",
            PhysicalType::INT32,
            Some(LogicalType::Integer(IntType {
                bit_width: 8,
                is_signed: false,
            })),
            Some(ConvertedType::UINT_8),
            None,
            None,
        ),
        prim_field(
            "dec_ba",
            PhysicalType::BYTE_ARRAY,
            Some(LogicalType::Decimal(DecimalType {
                precision: 10,
                scale: 2,
            })),
            Some(ConvertedType::DECIMAL),
            None,
            Some((10, 2)),
        ),
        prim_field("flag", PhysicalType::BOOLEAN, None, None, None, None),
    ]);
    let orders = FileMetaData::column_orders_for(&schema);

    let mut sbbf_x = Sbbf::new_with_ndv_fpp(100, 0.001).unwrap();
    sbbf_x.insert_hash(hash_bytes(&2i32.to_le_bytes()));
    let empty_sbbf = Sbbf::new_with_ndv_fpp(100, 0.001).unwrap();

    let mut rg0 = RowGroupMetaData::default();
    rg0.num_rows = 10;
    let mut c0 = chunk_with_stats(
        10,
        Some(Statistics::new(None, None).with_null_count(Some(0))),
    );
    c0.bloom_filter_offset = Some(64);
    let mut c1 = chunk_with_stats(
        10,
        Some(Statistics::new(None, None).with_null_count(Some(0))),
    );
    c1.bloom_filter_offset = Some(128);
    let mut c2 = chunk_with_stats(
        10,
        Some(Statistics::new(None, None).with_null_count(Some(0))),
    );
    c2.bloom_filter_offset = Some(192);
    let mut c3 = chunk_with_stats(
        10,
        Some(Statistics::new(None, None).with_null_count(Some(0))),
    );
    c3.bloom_filter_offset = Some(256);
    rg0.columns = vec![c0, c1, c2, c3];

    let mut rg1 = rg0.clone();
    rg1.columns[0].statistics = Some(Statistics::new(None, None).with_null_count(Some(1)));

    let meta = make_reader_metadata(
        Arc::clone(&schema),
        Some("par1"),
        Some(orders),
        vec![rg0, rg1],
        SchemaOptions::default(),
    );
    let parquet = meta.parquet_metadata();

    let mut by_leaf = HashMap::new();
    by_leaf.insert(0, sbbf_x);
    by_leaf.insert(1, empty_sbbf.clone());
    by_leaf.insert(2, empty_sbbf.clone());
    by_leaf.insert(3, empty_sbbf);

    // 1) IN(1, 2) with 1 miss and 2 hit -> MUST NOT prune (Keep)!
    let in_partial = compile_for_meta(
        &meta,
        &[Filter::Column {
            target: ColumnTarget::Name("x".into()),
            predicate: ColumnPredicate::In(Arc::from([
                ScalarValue::Int32(1),
                ScalarValue::Int32(2),
            ])),
            null_allowed: false,
        }],
        false,
    );
    assert_eq!(
        super::bloom::bloom_probe_targets(&parquet.row_groups[0], &in_partial, &[false]),
        vec![0]
    );
    assert_eq!(
        super::bloom::eval_bloom_filters(
            &parquet.row_groups[0],
            &schema,
            &in_partial,
            &[false],
            &by_leaf,
        ),
        super::bloom::BloomPruningResult::Keep
    );

    // 2) IN(1, 99) with ALL missing -> Excluded!
    let in_all_miss = compile_for_meta(
        &meta,
        &[Filter::Column {
            target: ColumnTarget::Name("x".into()),
            predicate: ColumnPredicate::In(Arc::from([
                ScalarValue::Int32(1),
                ScalarValue::Int32(99),
            ])),
            null_allowed: false,
        }],
        false,
    );
    assert_eq!(
        super::bloom::eval_bloom_filters(
            &parquet.row_groups[0],
            &schema,
            &in_all_miss,
            &[false],
            &by_leaf,
        ),
        super::bloom::BloomPruningResult::Excluded
    );
    // Skipped (AllMatched) filter neither requests a Bloom probe nor excludes.
    assert!(
        super::bloom::bloom_probe_targets(&parquet.row_groups[0], &in_all_miss, &[true]).is_empty()
    );
    assert_eq!(
        super::bloom::eval_bloom_filters(
            &parquet.row_groups[0],
            &schema,
            &in_all_miss,
            &[true],
            &by_leaf,
        ),
        super::bloom::BloomPruningResult::Keep
    );

    // 3) null_allowed = true: excluded on RG 0 (null_count == Some(0)), kept on RG 1 (null_count == Some(1)).
    let eq_null_allowed = compile_for_meta(
        &meta,
        &[Filter::Column {
            target: ColumnTarget::Name("x".into()),
            predicate: ColumnPredicate::Eq(ScalarValue::Int32(99)),
            null_allowed: true,
        }],
        false,
    );
    assert_eq!(
        super::bloom::eval_bloom_filters(
            &parquet.row_groups[0],
            &schema,
            &eq_null_allowed,
            &[false],
            &by_leaf,
        ),
        super::bloom::BloomPruningResult::Excluded
    );
    assert!(
        super::bloom::bloom_probe_targets(&parquet.row_groups[1], &eq_null_allowed, &[false])
            .is_empty()
    );
    assert_eq!(
        super::bloom::eval_bloom_filters(
            &parquet.row_groups[1],
            &schema,
            &eq_null_allowed,
            &[false],
            &by_leaf,
        ),
        super::bloom::BloomPruningResult::Keep
    );

    // 4) Excluded types (wrapping UINT_8, variable BYTE_ARRAY DECIMAL, BOOLEAN) -> NEVER probed or excluded!
    let excluded_filters = compile_for_meta(
        &meta,
        &[
            Filter::Column {
                target: ColumnTarget::Name("u8".into()),
                predicate: ColumnPredicate::Eq(ScalarValue::Int32(5)),
                null_allowed: false,
            },
            Filter::Column {
                target: ColumnTarget::Name("dec_ba".into()),
                predicate: ColumnPredicate::Eq(ScalarValue::Int128(50)),
                null_allowed: false,
            },
            Filter::Column {
                target: ColumnTarget::Name("flag".into()),
                predicate: ColumnPredicate::Eq(ScalarValue::Bool(true)),
                null_allowed: false,
            },
        ],
        false,
    );
    assert!(
        super::bloom::bloom_probe_targets(
            &parquet.row_groups[0],
            &excluded_filters,
            &[false, false, false]
        )
        .is_empty()
    );
    assert_eq!(
        super::bloom::eval_bloom_filters(
            &parquet.row_groups[0],
            &schema,
            &excluded_filters,
            &[false, false, false],
            &by_leaf,
        ),
        super::bloom::BloomPruningResult::Keep
    );

    // 5) IN list larger than 100 entries is skipped by Bloom probing.
    let large_in: Arc<[ScalarValue]> = (1000..1101).map(ScalarValue::Int32).collect();
    let large_in_compiled = compile_for_meta(
        &meta,
        &[Filter::Column {
            target: ColumnTarget::Name("x".into()),
            predicate: ColumnPredicate::In(large_in),
            null_allowed: false,
        }],
        false,
    );
    assert!(
        super::bloom::bloom_probe_targets(&parquet.row_groups[0], &large_in_compiled, &[false])
            .is_empty()
    );
    assert_eq!(
        super::bloom::eval_bloom_filters(
            &parquet.row_groups[0],
            &schema,
            &large_in_compiled,
            &[false],
            &by_leaf,
        ),
        super::bloom::BloomPruningResult::Keep
    );

    // 6) DynamicColumn bloom miss -> DynamicExcluded!
    let dyn_src = TestDynamicFilter::new();
    dyn_src.update(ColumnPredicate::Eq(ScalarValue::Int32(777)));
    let dyn_compiled = compile_for_meta(
        &meta,
        &[Filter::DynamicColumn {
            target: ColumnTarget::Name("x".into()),
            source: dyn_src,
        }],
        false,
    );
    assert_eq!(
        super::bloom::eval_bloom_filters(
            &parquet.row_groups[0],
            &schema,
            &dyn_compiled,
            &[false],
            &by_leaf,
        ),
        super::bloom::BloomPruningResult::DynamicExcluded
    );

    // 7) PhysicalType::INT32 retargeted to DataType::Timestamp(Second, None) compiles to
    //    TypedPredicate::Int64, and MUST hash 4-byte INT32 PLAIN bytes (not 8-byte INT64).
    let ts_schema = schema_with_fields(vec![prim_field(
        "ts",
        PhysicalType::INT32,
        None,
        None,
        None,
        None,
    )]);
    let ts_orders = FileMetaData::column_orders_for(&ts_schema);
    let mut ts_rg = RowGroupMetaData::default();
    ts_rg.num_rows = 4;
    let mut ts_chunk = chunk_with_stats(
        4,
        Some(Statistics::new(None, None).with_null_count(Some(0))),
    );
    ts_chunk.bloom_filter_offset = Some(64);
    ts_rg.columns = vec![ts_chunk];
    let ts_meta = make_reader_metadata(
        Arc::clone(&ts_schema),
        Some("par1"),
        Some(ts_orders),
        vec![ts_rg],
        SchemaOptions::default(),
    );
    let requested_ts_schema = Arc::new(arrow_schema::Schema::new(vec![arrow_schema::Field::new(
        "ts",
        arrow_schema::DataType::Timestamp(arrow_schema::TimeUnit::Second, None),
        true,
    )]));
    let ts_meta = ts_meta.with_requested_schema(requested_ts_schema).unwrap();
    let ts_parquet = ts_meta.parquet_metadata();

    let mut ts_sbbf = Sbbf::new_with_ndv_fpp(100, 0.001).unwrap();
    ts_sbbf.insert_hash(hash_bytes(&42i32.to_le_bytes()));
    let mut ts_by_leaf = HashMap::new();
    ts_by_leaf.insert(0, ts_sbbf);

    // Value 42 exists in 4B INT32 bloom -> MUST Keep (no false pruning!).
    let ts_hit = compile_for_meta(
        &ts_meta,
        &[Filter::Column {
            target: ColumnTarget::Name("ts".into()),
            predicate: ColumnPredicate::Eq(ScalarValue::Int64(42)),
            null_allowed: false,
        }],
        false,
    );
    assert_eq!(
        super::bloom::eval_bloom_filters(
            &ts_parquet.row_groups[0],
            &ts_schema,
            &ts_hit,
            &[false],
            &ts_by_leaf,
        ),
        super::bloom::BloomPruningResult::Keep
    );

    // Value 99 (in i32 range, absent) -> Excluded.
    let ts_miss = compile_for_meta(
        &ts_meta,
        &[Filter::Column {
            target: ColumnTarget::Name("ts".into()),
            predicate: ColumnPredicate::Eq(ScalarValue::Int64(99)),
            null_allowed: false,
        }],
        false,
    );
    assert_eq!(
        super::bloom::eval_bloom_filters(
            &ts_parquet.row_groups[0],
            &ts_schema,
            &ts_miss,
            &[false],
            &ts_by_leaf,
        ),
        super::bloom::BloomPruningResult::Excluded
    );

    // Value outside i32 range (cannot equal any widened INT32 value) -> Excluded.
    let ts_oob = compile_for_meta(
        &ts_meta,
        &[Filter::Column {
            target: ColumnTarget::Name("ts".into()),
            predicate: ColumnPredicate::In(Arc::from([
                ScalarValue::Int64(i64::from(i32::MAX) + 1),
                ScalarValue::Int64(i64::from(i32::MIN) - 1),
            ])),
            null_allowed: false,
        }],
        false,
    );
    assert_eq!(
        super::bloom::eval_bloom_filters(
            &ts_parquet.row_groups[0],
            &ts_schema,
            &ts_oob,
            &[false],
            &ts_by_leaf,
        ),
        super::bloom::BloomPruningResult::Excluded
    );
}
