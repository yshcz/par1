use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex};

use arrow_schema::{DataType, Field, Schema};
use bytes::Bytes;
use par1_format::metadata::{
    ColumnChunkMetaData, ColumnIndex, ColumnIndexBuilder, FileMetaData, OffsetIndex,
    OffsetIndexBuilder, ParquetMetaData, RowGroupMetaData,
};
use par1_format::schema::{SchemaDescriptor, Type as SchemaType};
use par1_format::statistics::{MinMaxEncoding, StatValue, Statistics};
use par1_format::types::{
    BoundaryOrder, ColumnOrder, ConvertedType, DecimalType, IntType, LogicalType, Repetition,
    SortOrder, Type as PhysicalType,
};
use par1_ir::IrColumn;
use par1_ir::column::ColumnData as C;

use super::stats::{
    PruningResult, RowGroupStatsOutcome, eval_row_group_stats, eval_stats_predicate, next_prefix,
};
use super::trust::{resolve_page_stats, resolve_row_group_stats};
use super::{StatisticsConverter, StatisticsTrustPolicy};

fn stat_slots<T>(column: &IrColumn, value: impl Fn(usize) -> T) -> Vec<Option<T>> {
    let valid = column.nulls().map(par1_ir::IrNulls::mask);
    (0..column.len())
        .map(|i| {
            valid
                .is_none_or(|m| m.is_valid(i))
                .then(|| value(column.offset() + i))
        })
        .collect()
}

macro_rules! stat_lanes {
    ($column:expr, $variant:ident) => {{
        let col = &$column;
        let C::$variant(values) = col.data() else {
            panic!("wrong statistics storage")
        };
        let values = values.as_slice().unwrap();
        stat_slots(col, |i| values[i])
    }};
}

fn stat_flags(column: &IrColumn) -> Vec<Option<bool>> {
    let C::Boolean(bits) = column.data() else {
        panic!("wrong Boolean storage")
    };
    stat_slots(column, |i| par1_ir::bit::get_bit(bits.bytes(), i))
}

fn stat_strings(column: &IrColumn) -> Vec<Option<&str>> {
    let C::Binary { offsets, values } = column.data() else {
        panic!("wrong UTF-8 storage")
    };
    stat_slots(column, |i| {
        let start = offsets.get(i).unwrap().unwrap();
        let end = offsets.get(i + 1).unwrap().unwrap();
        std::str::from_utf8(&values.bytes()[start..end]).unwrap()
    })
}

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
        mapping: meta.leaf_mapping().mapping(),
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
    assert_eq!(crate::gather::null_count(&mins), 1);
    assert_eq!(crate::gather::null_count(&maxes), 1);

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
    assert_eq!(stat_lanes!(s_mins, Int32), [Some(10), Some(10)]);

    // Unsigned deprecated stats: RG 0 (`min != max`) is NULL, RG 1 (`min == max`) is trusted (PARQUET-1026).
    let u_conv = StatisticsConverter::for_name(&meta, "u").unwrap();
    assert!(u_conv.min_max_trusted());
    let u_mins = u_conv.row_group_mins(&[0, 1]).unwrap();
    assert_eq!(stat_lanes!(u_mins, UInt32), [None, Some(42)]);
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
    assert_eq!(
        crate::gather::null_count(&conv_spec.row_group_mins(&[0]).unwrap()),
        1
    );
    // Null count is preserved even when min/max are dropped.
    assert_eq!(
        stat_lanes!(conv_spec.row_group_null_counts(&[0]).unwrap(), UInt64),
        [Some(0)]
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
        stat_strings(&conv_ignore.row_group_mins(&[0]).unwrap()),
        [Some("same")]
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
        assert_eq!(
            crate::gather::null_count(&conv.row_group_mins(&[0]).unwrap()),
            1
        );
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
        assert_eq!(
            crate::gather::null_count(&conv.row_group_mins(&[0]).unwrap()),
            1
        );
        assert_eq!(
            crate::gather::null_count(&conv.page_mins(0).unwrap().unwrap()),
            1
        );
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
    assert_eq!(
        crate::gather::null_count(&conv.row_group_mins(&[0]).unwrap()),
        0
    );
    assert_eq!(
        crate::gather::null_count(&conv.page_mins(0).unwrap().unwrap()),
        0
    );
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
    assert_eq!(
        crate::gather::null_count(&flba_conv.row_group_mins(&[0]).unwrap()),
        1
    );
    assert_eq!(
        crate::gather::null_count(&flba_conv.row_group_maxes(&[0]).unwrap()),
        1
    );

    let x_conv = StatisticsConverter::for_name(&meta, "x").unwrap();
    assert_eq!(
        crate::gather::null_count(&x_conv.row_group_mins(&[0]).unwrap()),
        1
    );
    assert_eq!(
        crate::gather::null_count(&x_conv.row_group_maxes(&[0]).unwrap()),
        1
    );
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
    assert_eq!(stat_lanes!(mins, Decimal128), [Some(0)]);
    assert_eq!(stat_lanes!(maxes, Decimal128), [Some(5)]);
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
    let mins = stat_lanes!(mins, Float32);
    let maxes = stat_lanes!(maxes, Float32);

    // +0.0 min widened to -0.0; -0.0 max widened to +0.0.
    assert!(mins[0].is_some_and(|v| v.is_sign_negative() && v == 0.0));
    assert!(maxes[0].is_some_and(|v| v.is_sign_positive() && v == 0.0));
    // NaN bound discarded.
    assert!(mins[1].is_none());
    assert!(maxes[1].is_none());

    // Exactness: synthesized min demotes Some(true) -> Some(false); absent raw max stays NULL.
    let min_exact = conv.row_group_is_min_exact(&[0, 1]).unwrap();
    let max_exact = conv.row_group_is_max_exact(&[0, 1]).unwrap();
    assert_eq!(stat_flags(&min_exact), [Some(false), None]);
    assert_eq!(stat_flags(&max_exact), [None, None]);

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
    assert_eq!(stat_lanes!(maxes, UInt8), [None]);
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
    let meta = base_meta
        .with_requested_schema(&par1_arrow::schema_from_arrow(&requested).unwrap())
        .unwrap();

    // Error handling for invalid leaf / name / row group.
    assert!(StatisticsConverter::try_new(&meta, 99).is_err());
    assert!(StatisticsConverter::for_name(&meta, "missing").is_err());
    let dict_conv = StatisticsConverter::for_name(&meta, "dict_str").unwrap();
    assert_eq!(dict_conv.leaf_index(), 0);
    assert!(matches!(
        dict_conv.field().data_type(),
        par1_ir::schema::DataType::Dictionary(..)
    ));
    assert!(dict_conv.row_group_mins(&[5]).is_err());
    assert!(dict_conv.page_mins(5).is_err());
    assert!(dict_conv.page_mins(0).unwrap().is_none());
    assert!(dict_conv.page_row_counts(0).unwrap().is_none());

    // Dictionary unwrapping to Utf8.
    let mins = dict_conv.row_group_mins(&[1, 0]).unwrap();
    mins.validate_layout(&par1_ir::schema::DataType::Utf8)
        .unwrap();
    assert_eq!(stat_strings(&mins), [Some("gamma"), Some("alpha")]);

    // Null counts: default NULL for missing vs 0 with `missing_null_counts_as_zero`.
    assert_eq!(
        stat_lanes!(dict_conv.row_group_null_counts(&[0, 1]).unwrap(), UInt64),
        [Some(2), None]
    );
    assert_eq!(
        stat_lanes!(
            dict_conv
                .with_missing_null_counts_as_zero(true)
                .row_group_null_counts(&[0, 1])
                .unwrap(),
            UInt64
        ),
        [Some(2), Some(0)]
    );

    // Distinct counts & raw exactness (NULL where Thrift flag absent).
    assert_eq!(
        stat_lanes!(
            dict_conv.row_group_distinct_counts(&[0, 1]).unwrap(),
            UInt64
        ),
        [Some(5), None]
    );
    assert_eq!(
        stat_flags(&dict_conv.row_group_is_min_exact(&[0, 1]).unwrap()),
        [Some(true), None]
    );
    assert_eq!(
        stat_flags(&dict_conv.row_group_is_max_exact(&[0, 1]).unwrap()),
        [Some(false), None]
    );

    // Date32 -> Date64 scaling by 86_400_000 ms/day.
    let date_conv = StatisticsConverter::for_name(&meta, "d").unwrap();
    let d_mins = date_conv.row_group_mins(&[0, 1]).unwrap();
    assert_eq!(
        stat_lanes!(d_mins, Int64),
        [Some(86_400_000), Some(864_000_000)]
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
    assert_eq!(stat_strings(&p_mins), [Some("aa"), None, Some("ba")]);
    assert_eq!(stat_strings(&p_maxes), [Some("az"), None, Some("bz")]);
    assert_eq!(
        stat_lanes!(p_conv.page_null_counts(0).unwrap().unwrap(), UInt64),
        [Some(1), Some(4), Some(0)]
    );
    assert_eq!(
        stat_lanes!(p_conv.page_row_counts(0).unwrap().unwrap(), UInt64),
        [Some(3), Some(4), Some(3)]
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
            evaluator: Arc::new(|batch: &par1_ir::IrBatch| {
                let mut mask = par1_ir::bitmap::BitBufferBuilder::new(batch.row_count());
                mask.append_n(batch.row_count(), true);
                Ok(mask.finish_bitmap())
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
        super::bloom::bloom_probe_targets(
            &parquet.file_metadata,
            &parquet.row_groups[0],
            &in_partial,
            &[false],
            StatisticsTrustPolicy::SpecCompliant,
        ),
        vec![0]
    );
    assert_eq!(
        super::bloom::eval_bloom_filters(
            &parquet.file_metadata,
            &parquet.row_groups[0],
            &in_partial,
            &[false],
            &by_leaf,
            StatisticsTrustPolicy::SpecCompliant,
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
            &parquet.file_metadata,
            &parquet.row_groups[0],
            &in_all_miss,
            &[false],
            &by_leaf,
            StatisticsTrustPolicy::SpecCompliant,
        ),
        super::bloom::BloomPruningResult::Excluded
    );
    // Skipped (AllMatched) filter neither requests a Bloom probe nor excludes.
    assert!(
        super::bloom::bloom_probe_targets(
            &parquet.file_metadata,
            &parquet.row_groups[0],
            &in_all_miss,
            &[true],
            StatisticsTrustPolicy::SpecCompliant,
        )
        .is_empty()
    );
    assert_eq!(
        super::bloom::eval_bloom_filters(
            &parquet.file_metadata,
            &parquet.row_groups[0],
            &in_all_miss,
            &[true],
            &by_leaf,
            StatisticsTrustPolicy::SpecCompliant,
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
            &parquet.file_metadata,
            &parquet.row_groups[0],
            &eq_null_allowed,
            &[false],
            &by_leaf,
            StatisticsTrustPolicy::SpecCompliant,
        ),
        super::bloom::BloomPruningResult::Excluded
    );
    assert!(
        super::bloom::bloom_probe_targets(
            &parquet.file_metadata,
            &parquet.row_groups[1],
            &eq_null_allowed,
            &[false],
            StatisticsTrustPolicy::SpecCompliant,
        )
        .is_empty()
    );
    assert_eq!(
        super::bloom::eval_bloom_filters(
            &parquet.file_metadata,
            &parquet.row_groups[1],
            &eq_null_allowed,
            &[false],
            &by_leaf,
            StatisticsTrustPolicy::SpecCompliant,
        ),
        super::bloom::BloomPruningResult::Keep
    );

    // 4) Excluded types (UINT_8 without min/max domain proof, variable BYTE_ARRAY DECIMAL, BOOLEAN) -> NEVER probed or excluded!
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
            &parquet.file_metadata,
            &parquet.row_groups[0],
            &excluded_filters,
            &[false, false, false],
            StatisticsTrustPolicy::SpecCompliant,
        )
        .is_empty()
    );
    assert_eq!(
        super::bloom::eval_bloom_filters(
            &parquet.file_metadata,
            &parquet.row_groups[0],
            &excluded_filters,
            &[false, false, false],
            &by_leaf,
            StatisticsTrustPolicy::SpecCompliant,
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
        super::bloom::bloom_probe_targets(
            &parquet.file_metadata,
            &parquet.row_groups[0],
            &large_in_compiled,
            &[false],
            StatisticsTrustPolicy::SpecCompliant,
        )
        .is_empty()
    );
    assert_eq!(
        super::bloom::eval_bloom_filters(
            &parquet.file_metadata,
            &parquet.row_groups[0],
            &large_in_compiled,
            &[false],
            &by_leaf,
            StatisticsTrustPolicy::SpecCompliant,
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
            &parquet.file_metadata,
            &parquet.row_groups[0],
            &dyn_compiled,
            &[false],
            &by_leaf,
            StatisticsTrustPolicy::SpecCompliant,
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
    let ts_meta = ts_meta
        .with_requested_schema(&par1_arrow::schema_from_arrow(&requested_ts_schema).unwrap())
        .unwrap();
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
            &ts_parquet.file_metadata,
            &ts_parquet.row_groups[0],
            &ts_hit,
            &[false],
            &ts_by_leaf,
            StatisticsTrustPolicy::SpecCompliant,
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
            &ts_parquet.file_metadata,
            &ts_parquet.row_groups[0],
            &ts_miss,
            &[false],
            &ts_by_leaf,
            StatisticsTrustPolicy::SpecCompliant,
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
            &ts_parquet.file_metadata,
            &ts_parquet.row_groups[0],
            &ts_oob,
            &[false],
            &ts_by_leaf,
            StatisticsTrustPolicy::SpecCompliant,
        ),
        super::bloom::BloomPruningResult::Excluded
    );
}

// ---------------------------------------------------------------------------
// BoundaryOrder full-column validation & overlapping binary search tests

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn range_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }

    fn range_i32(&mut self, lo: i32, hi: i32) -> i32 {
        let span = (i64::from(hi) - i64::from(lo) + 1) as u64;
        (i64::from(lo) + (self.next_u64() % span) as i64) as i32
    }

    fn coin(&mut self, num: u64, den: u64) -> bool {
        (self.next_u64() % den) < num
    }
}

struct PageSpec {
    null_page: bool,
    min: Vec<u8>,
    max: Vec<u8>,
    null_count: Option<i64>,
    nan_count: Option<i64>,
    rows: usize,
}

fn build_single_leaf_page_index_meta(
    field: SchemaType,
    column_order: ColumnOrder,
    schema_opts: SchemaOptions,
    boundary_order: BoundaryOrder,
    pages: &[PageSpec],
) -> (
    ReaderMetadata,
    Arc<ColumnIndex>,
    crate::metadata::validate::ValidatedOffsetIndex,
) {
    let schema = schema_with_fields(vec![field]);
    let phys = schema.column(0).physical_type();
    let mut cib = ColumnIndexBuilder::new(phys);
    cib.set_boundary_order(boundary_order);
    let mut oib = OffsetIndexBuilder::new();
    let mut offset = 100i64;
    let mut total_rows = 0usize;
    for p in pages {
        cib.append(p.null_page, &p.min, &p.max, p.null_count, p.nan_count);
        oib.append(offset, 50, p.rows as i64, None);
        offset += 50;
        total_rows += p.rows;
    }
    let ci = Arc::new(cib.build().unwrap());
    let oi = Arc::new(oib.build());
    let chunk_end = (offset as u64).max(150);
    let mut rg = RowGroupMetaData::default();
    rg.num_rows = total_rows as i64;
    rg.columns = vec![chunk_with_range(
        total_rows as i64,
        100,
        (chunk_end - 100) as i64,
        None,
    )];

    let mut pi = TestPageIndex::default();
    pi.col.insert((0, 0), Arc::clone(&ci));
    pi.off.insert((0, 0), Arc::clone(&oi));

    let meta = make_reader_metadata(
        schema,
        Some("par1"),
        Some(vec![column_order]),
        vec![rg],
        schema_opts,
    )
    .with_page_index(Arc::new(pi));

    let validated_oi = if pages.is_empty() {
        crate::metadata::validate::ValidatedOffsetIndex {
            pages: Vec::new(),
            rg_num_rows: 0,
        }
    } else {
        crate::metadata::validate::validate_offset_index(&oi, 100..chunk_end, total_rows as i64)
            .expect("valid test OffsetIndex")
    };

    (meta, ci, validated_oi)
}

fn resolve_all_pages<'a>(
    meta: &'a ReaderMetadata,
    validated_oi: &crate::metadata::validate::ValidatedOffsetIndex,
    ci: &'a ColumnIndex,
) -> Vec<super::trust::ResolvedStats<'a>> {
    let fm = &meta.parquet_metadata().file_metadata;
    let descr = fm.schema_descr.column(0);
    validated_oi
        .pages
        .iter()
        .enumerate()
        .map(|(page_idx, page)| {
            let page_value_count = (descr.max_rep_level() == 0).then_some(page.row_count as u64);
            resolve_page_stats(fm, 0, descr, ci, page_idx, page_value_count)
        })
        .collect()
}

#[expect(
    clippy::too_many_arguments,
    reason = "test helper comparing binary search against linear baseline"
)]
fn assert_bsearch_matches_linear(
    meta: &ReaderMetadata,
    validated_oi: &crate::metadata::validate::ValidatedOffsetIndex,
    ci: &ColumnIndex,
    static_filters: &[Filter],
    dynamic_filters: &[Filter],
    utf8_replace: bool,
    expect_ordered: bool,
    expect_first_pred_bsearch: Option<bool>,
) {
    let fm = &meta.parquet_metadata().file_metadata;
    let descr = fm.schema_descr.column(0);
    let resolved = resolve_all_pages(meta, validated_oi, ci);
    let ordered = super::page_index::validate_ordered_column(ci.boundary_order(), &resolved);
    assert_eq!(
        ordered.is_some(),
        expect_ordered,
        "unexpected validate_ordered_column result for boundary_order={:?}",
        ci.boundary_order()
    );

    let static_compiled = compile_for_meta(meta, static_filters, utf8_replace);
    let dynamic_compiled = compile_for_meta(meta, dynamic_filters, utf8_replace);
    let static_preds: Vec<_> = static_compiled
        .filters()
        .iter()
        .filter_map(|f| match f {
            CompiledFilter::Column { compiled, .. } => Some(compiled.clone()),
            _ => None,
        })
        .collect();
    let dynamic_preds: Vec<_> = dynamic_compiled
        .filters()
        .iter()
        .filter_map(|f| match f {
            CompiledFilter::Column { compiled, .. } => Some(compiled.clone()),
            _ => None,
        })
        .collect();

    if let (Some(want_bsearch), Some(ord), Some(first)) = (
        expect_first_pred_bsearch,
        ordered.as_ref(),
        static_preds.first(),
    ) {
        let got_bsearch = super::page_index::try_eval_predicate_binary_search(
            ord,
            first,
            validated_oi.pages.len(),
        );
        assert_eq!(
            got_bsearch.is_some(),
            want_bsearch,
            "unexpected binary-search eligibility for {:?}",
            first.predicate
        );
    }

    let got = super::page_index::eval_leaf_pages(
        fm,
        0,
        descr,
        validated_oi,
        ci,
        &static_preds,
        &dynamic_preds,
    );
    let expected = super::page_index::eval_leaf_pages_linear(
        fm,
        0,
        descr,
        validated_oi,
        ci,
        &static_preds,
        &dynamic_preds,
    );
    assert_eq!(
        got,
        expected,
        "binary search disagreed with linear baseline (order={:?}, pages={})",
        ci.boundary_order(),
        validated_oi.pages.len()
    );
}

#[test]
fn page_index_boundary_order_overlapping_binary_search_core() {
    // 1) Overlapping ASCENDING and DESCENDING pages with duplicates, interleaved
    //    all-null pages, and mixed null_counts (0, >0, and absent).
    let asc_pages = vec![
        PageSpec {
            null_page: true,
            min: vec![],
            max: vec![],
            null_count: Some(5),
            nan_count: None,
            rows: 5,
        },
        PageSpec {
            null_page: false,
            min: 0i32.to_le_bytes().to_vec(),
            max: 20i32.to_le_bytes().to_vec(),
            null_count: Some(0),
            nan_count: None,
            rows: 5,
        },
        // Overlapping with previous page (max[1] = 20 > min[2] = 10), mixed nulls.
        PageSpec {
            null_page: false,
            min: 10i32.to_le_bytes().to_vec(),
            max: 30i32.to_le_bytes().to_vec(),
            null_count: Some(2),
            nan_count: None,
            rows: 5,
        },
        // Duplicate bounds with previous page.
        PageSpec {
            null_page: false,
            min: 10i32.to_le_bytes().to_vec(),
            max: 30i32.to_le_bytes().to_vec(),
            null_count: Some(0),
            nan_count: None,
            rows: 5,
        },
        PageSpec {
            null_page: true,
            min: vec![],
            max: vec![],
            null_count: Some(5),
            nan_count: None,
            rows: 5,
        },
        PageSpec {
            null_page: false,
            min: 25i32.to_le_bytes().to_vec(),
            max: 50i32.to_le_bytes().to_vec(),
            null_count: Some(0),
            nan_count: None,
            rows: 5,
        },
        PageSpec {
            null_page: false,
            min: 50i32.to_le_bytes().to_vec(),
            max: 100i32.to_le_bytes().to_vec(),
            null_count: Some(1),
            nan_count: None,
            rows: 5,
        },
    ];
    let desc_pages: Vec<PageSpec> = asc_pages
        .iter()
        .rev()
        .map(|p| PageSpec {
            null_page: p.null_page,
            min: p.min.clone(),
            max: p.max.clone(),
            null_count: p.null_count,
            nan_count: p.nan_count,
            rows: p.rows,
        })
        .collect();
    let asc_no_nc: Vec<PageSpec> = asc_pages
        .iter()
        .map(|p| PageSpec {
            null_page: p.null_page,
            min: p.min.clone(),
            max: p.max.clone(),
            null_count: None,
            nan_count: None,
            rows: p.rows,
        })
        .collect();

    let int_preds = vec![
        (ColumnPredicate::Eq(ScalarValue::Int32(-5)), true),
        (ColumnPredicate::Eq(ScalarValue::Int32(0)), true),
        (ColumnPredicate::Eq(ScalarValue::Int32(15)), true),
        (ColumnPredicate::Eq(ScalarValue::Int32(25)), true),
        (ColumnPredicate::Eq(ScalarValue::Int32(50)), true),
        (ColumnPredicate::Eq(ScalarValue::Int32(105)), true),
        (
            ColumnPredicate::Range {
                lower: Some((ScalarValue::Int32(10), true)),
                upper: Some((ScalarValue::Int32(25), true)),
            },
            true,
        ),
        (
            ColumnPredicate::Range {
                lower: Some((ScalarValue::Int32(10), false)),
                upper: Some((ScalarValue::Int32(25), false)),
            },
            true,
        ),
        (
            ColumnPredicate::Range {
                lower: Some((ScalarValue::Int32(30), false)),
                upper: None,
            },
            true,
        ),
        (
            ColumnPredicate::Range {
                lower: None,
                upper: Some((ScalarValue::Int32(10), false)),
            },
            true,
        ),
        (
            ColumnPredicate::In(Arc::from([
                ScalarValue::Int32(-1),
                ScalarValue::Int32(15),
                ScalarValue::Int32(99),
            ])),
            true,
        ),
        // |S| == 16 -> binary search eligible.
        (
            ColumnPredicate::In((0..16).map(|v| ScalarValue::Int32(v * 5)).collect()),
            true,
        ),
        // |S| == 17 -> exceeds threshold, falls back to linear.
        (
            ColumnPredicate::In((0..17).map(|v| ScalarValue::Int32(v * 5)).collect()),
            false,
        ),
        (ColumnPredicate::NotEq(ScalarValue::Int32(15)), false),
        (
            ColumnPredicate::NotIn(Arc::from([ScalarValue::Int32(15), ScalarValue::Int32(50)])),
            false,
        ),
    ];

    for (order, pages) in [
        (BoundaryOrder::ASCENDING, &asc_pages),
        (BoundaryOrder::DESCENDING, &desc_pages),
        (BoundaryOrder::ASCENDING, &asc_no_nc),
    ] {
        let (meta, ci, voi) = build_single_leaf_page_index_meta(
            prim_field("x", PhysicalType::INT32, None, None, None, None),
            ColumnOrder::TYPE_DEFINED_ORDER(SortOrder::SIGNED),
            SchemaOptions::default(),
            order,
            pages,
        );
        for (pred, want_bsearch) in &int_preds {
            for null_allowed in [false, true] {
                let f = vec![Filter::Column {
                    target: ColumnTarget::Name("x".into()),
                    predicate: pred.clone(),
                    null_allowed,
                }];
                assert_bsearch_matches_linear(
                    &meta,
                    &voi,
                    &ci,
                    &f,
                    &[],
                    false,
                    true,
                    Some(*want_bsearch),
                );
            }
        }

        // Verify `AllExcluded { by_dynamic }` matches static vs dynamic elimination.
        let dyn_src = TestDynamicFilter::new();
        dyn_src.update(ColumnPredicate::Eq(ScalarValue::Int32(999)));
        let compiled_dyn = compile_for_meta(
            &meta,
            &[
                Filter::Column {
                    target: ColumnTarget::Name("x".into()),
                    predicate: ColumnPredicate::Range {
                        lower: Some((ScalarValue::Int32(10), true)),
                        upper: Some((ScalarValue::Int32(60), true)),
                    },
                    null_allowed: false,
                },
                Filter::DynamicColumn {
                    target: ColumnTarget::Name("x".into()),
                    source: dyn_src,
                },
            ],
            false,
        );
        assert_eq!(
            super::page_index::eval_page_index(
                &meta,
                0,
                &compiled_dyn,
                &[false, false],
                None,
                false
            ),
            super::page_index::PageIndexPruning::AllExcluded { by_dynamic: true }
        );
    }

    // 2) Edge page counts: 0, 1, 2, 3, 64, 257 (ASCENDING and DESCENDING).
    for count in [0usize, 1, 2, 3, 64, 257] {
        for order in [BoundaryOrder::ASCENDING, BoundaryOrder::DESCENDING] {
            let mut pages: Vec<PageSpec> = (0..count)
                .map(|i| {
                    let lo = (i as i32) * 10;
                    let hi = lo + 15; // overlaps next page by 5
                    PageSpec {
                        null_page: false,
                        min: lo.to_le_bytes().to_vec(),
                        max: hi.to_le_bytes().to_vec(),
                        null_count: Some(i64::from(i % 7 == 0)),
                        nan_count: None,
                        rows: 4,
                    }
                })
                .collect();
            if order == BoundaryOrder::DESCENDING {
                pages.reverse();
            }
            let (meta, ci, voi) = build_single_leaf_page_index_meta(
                prim_field("x", PhysicalType::INT32, None, None, None, None),
                ColumnOrder::TYPE_DEFINED_ORDER(SortOrder::SIGNED),
                SchemaOptions::default(),
                order,
                &pages,
            );
            for probe in [-5, 0, 12, (count as i32) * 5, (count as i32) * 10 + 100] {
                let f = vec![Filter::Column {
                    target: ColumnTarget::Name("x".into()),
                    predicate: ColumnPredicate::Eq(ScalarValue::Int32(probe)),
                    null_allowed: false,
                }];
                assert_bsearch_matches_linear(&meta, &voi, &ci, &f, &[], false, true, Some(true));
            }
        }
    }

    // 3) Bytes/StartsWith including all-0xFF prefix and EndsWith fallback.
    let byte_pages_asc = vec![
        PageSpec {
            null_page: false,
            min: b"aa".to_vec(),
            max: b"ba".to_vec(),
            null_count: Some(0),
            nan_count: None,
            rows: 4,
        },
        PageSpec {
            null_page: false,
            min: b"az".to_vec(),
            max: b"foo9".to_vec(),
            null_count: Some(1),
            nan_count: None,
            rows: 4,
        },
        PageSpec {
            null_page: false,
            min: b"fop".to_vec(),
            max: b"\xff\xfe".to_vec(),
            null_count: Some(0),
            nan_count: None,
            rows: 4,
        },
        PageSpec {
            null_page: false,
            min: b"\xff\xff\x00".to_vec(),
            max: b"\xff\xff\x99".to_vec(),
            null_count: Some(0),
            nan_count: None,
            rows: 4,
        },
    ];
    let byte_pages_desc: Vec<PageSpec> = byte_pages_asc
        .iter()
        .rev()
        .map(|p| PageSpec {
            null_page: p.null_page,
            min: p.min.clone(),
            max: p.max.clone(),
            null_count: p.null_count,
            nan_count: p.nan_count,
            rows: p.rows,
        })
        .collect();
    for (order, pages) in [
        (BoundaryOrder::ASCENDING, &byte_pages_asc),
        (BoundaryOrder::DESCENDING, &byte_pages_desc),
    ] {
        let (meta, ci, voi) = build_single_leaf_page_index_meta(
            prim_field("b", PhysicalType::BYTE_ARRAY, None, None, None, None),
            ColumnOrder::TYPE_DEFINED_ORDER(SortOrder::UNSIGNED),
            SchemaOptions::default(),
            order,
            pages,
        );
        for (pred, want_bsearch) in [
            (
                ColumnPredicate::StartsWith(Bytes::from_static(b"foo")),
                true,
            ),
            (
                ColumnPredicate::StartsWith(Bytes::from_static(b"\xff\xff")),
                true,
            ),
            (ColumnPredicate::StartsWith(Bytes::from_static(b"")), false),
            (
                ColumnPredicate::Range {
                    lower: Some((ScalarValue::Bytes(Bytes::from_static(b"az")), false)),
                    upper: Some((ScalarValue::Bytes(Bytes::from_static(b"fop")), false)),
                },
                true,
            ),
            (ColumnPredicate::EndsWith(Bytes::from_static(b"oo")), false),
        ] {
            for null_allowed in [false, true] {
                let f = vec![Filter::Column {
                    target: ColumnTarget::Name("b".into()),
                    predicate: pred.clone(),
                    null_allowed,
                }];
                assert_bsearch_matches_linear(
                    &meta,
                    &voi,
                    &ci,
                    &f,
                    &[],
                    false,
                    true,
                    Some(want_bsearch),
                );
            }
        }
    }
}

#[test]
fn page_index_boundary_order_floats_and_ieee_total_order() {
    // 1) Float64 with -inf, -0.0-only page, +0.0, +inf under BOTH
    //    TYPE_DEFINED_ORDER and IEEE_754_TOTAL_ORDER (ASCENDING & DESCENDING).
    let f64_asc = vec![
        PageSpec {
            null_page: false,
            min: f64::NEG_INFINITY.to_le_bytes().to_vec(),
            max: (-1.0f64).to_le_bytes().to_vec(),
            null_count: Some(0),
            nan_count: Some(0),
            rows: 4,
        },
        PageSpec {
            null_page: false,
            min: (-0.0f64).to_le_bytes().to_vec(),
            max: (-0.0f64).to_le_bytes().to_vec(),
            null_count: Some(0),
            nan_count: Some(0),
            rows: 4,
        },
        PageSpec {
            null_page: false,
            min: 0.0f64.to_le_bytes().to_vec(),
            max: 2.5f64.to_le_bytes().to_vec(),
            null_count: Some(1),
            nan_count: Some(0),
            rows: 4,
        },
        PageSpec {
            null_page: false,
            min: 1.5f64.to_le_bytes().to_vec(),
            max: f64::INFINITY.to_le_bytes().to_vec(),
            null_count: Some(0),
            nan_count: Some(0),
            rows: 4,
        },
    ];
    let f64_desc: Vec<PageSpec> = f64_asc
        .iter()
        .rev()
        .map(|p| PageSpec {
            null_page: p.null_page,
            min: p.min.clone(),
            max: p.max.clone(),
            null_count: p.null_count,
            nan_count: p.nan_count,
            rows: p.rows,
        })
        .collect();

    let f64_preds = vec![
        ColumnPredicate::Eq(ScalarValue::Float64(0.0)),
        ColumnPredicate::Eq(ScalarValue::Float64(-0.0)),
        ColumnPredicate::Eq(ScalarValue::Float64(f64::NEG_INFINITY)),
        ColumnPredicate::Eq(ScalarValue::Float64(f64::INFINITY)),
        ColumnPredicate::Range {
            lower: Some((ScalarValue::Float64(0.0), false)),
            upper: None,
        },
        ColumnPredicate::Range {
            lower: Some((ScalarValue::Float64(0.0), true)),
            upper: None,
        },
        ColumnPredicate::Range {
            lower: None,
            upper: Some((ScalarValue::Float64(0.0), false)),
        },
        ColumnPredicate::Range {
            lower: None,
            upper: Some((ScalarValue::Float64(0.0), true)),
        },
        ColumnPredicate::In(Arc::from([
            ScalarValue::Float64(0.0),
            ScalarValue::Float64(2.0),
        ])),
    ];

    for col_order in [
        ColumnOrder::TYPE_DEFINED_ORDER(SortOrder::SIGNED),
        ColumnOrder::IEEE_754_TOTAL_ORDER,
    ] {
        for (border, pages) in [
            (BoundaryOrder::ASCENDING, &f64_asc),
            (BoundaryOrder::DESCENDING, &f64_desc),
        ] {
            let (meta, ci, voi) = build_single_leaf_page_index_meta(
                prim_field("f", PhysicalType::DOUBLE, None, None, None, None),
                col_order,
                SchemaOptions::default(),
                border,
                pages,
            );
            for pred in &f64_preds {
                for null_allowed in [false, true] {
                    let f = vec![Filter::Column {
                        target: ColumnTarget::Name("f".into()),
                        predicate: pred.clone(),
                        null_allowed,
                    }];
                    assert_bsearch_matches_linear(
                        &meta,
                        &voi,
                        &ci,
                        &f,
                        &[],
                        false,
                        true,
                        Some(true),
                    );
                }
            }
            // Specifically verify -0.0-only page is retained for Eq(+0.0) under IEEE_754_TOTAL_ORDER!
            if col_order == ColumnOrder::IEEE_754_TOTAL_ORDER && border == BoundaryOrder::ASCENDING
            {
                let compiled = compile_for_meta(
                    &meta,
                    &[Filter::Column {
                        target: ColumnTarget::Name("f".into()),
                        predicate: ColumnPredicate::Eq(ScalarValue::Float64(0.0)),
                        null_allowed: false,
                    }],
                    false,
                );
                let fm = &meta.parquet_metadata().file_metadata;
                let descr = fm.schema_descr.column(0);
                let CompiledFilter::Column { compiled: cp, .. } = &compiled.filters()[0] else {
                    unreachable!();
                };
                let (keep, _) = super::page_index::eval_leaf_pages(
                    fm,
                    0,
                    descr,
                    &voi,
                    &ci,
                    std::slice::from_ref(cp),
                    &[],
                );
                assert_eq!(keep, vec![false, true, true, false]);
            }
        }
    }

    // 2) Float32 and Float16 with -0.0-only page under IEEE_754_TOTAL_ORDER.
    let f32_pages = vec![
        PageSpec {
            null_page: false,
            min: (-2.0f32).to_le_bytes().to_vec(),
            max: (-1.0f32).to_le_bytes().to_vec(),
            null_count: Some(0),
            nan_count: Some(0),
            rows: 4,
        },
        PageSpec {
            null_page: false,
            min: (-0.0f32).to_le_bytes().to_vec(),
            max: (-0.0f32).to_le_bytes().to_vec(),
            null_count: Some(0),
            nan_count: Some(0),
            rows: 4,
        },
        PageSpec {
            null_page: false,
            min: 0.0f32.to_le_bytes().to_vec(),
            max: 1.0f32.to_le_bytes().to_vec(),
            null_count: Some(0),
            nan_count: Some(0),
            rows: 4,
        },
    ];
    let (f32_meta, f32_ci, f32_voi) = build_single_leaf_page_index_meta(
        prim_field("f32", PhysicalType::FLOAT, None, None, None, None),
        ColumnOrder::IEEE_754_TOTAL_ORDER,
        SchemaOptions::default(),
        BoundaryOrder::ASCENDING,
        &f32_pages,
    );
    assert_bsearch_matches_linear(
        &f32_meta,
        &f32_voi,
        &f32_ci,
        &[Filter::Column {
            target: ColumnTarget::Name("f32".into()),
            predicate: ColumnPredicate::Eq(ScalarValue::Float32(0.0)),
            null_allowed: false,
        }],
        &[],
        false,
        true,
        Some(true),
    );

    let f16_pages = vec![
        PageSpec {
            null_page: false,
            min: F16::from_f32(-2.0).to_le_bytes().to_vec(),
            max: F16::from_f32(-1.0).to_le_bytes().to_vec(),
            null_count: Some(0),
            nan_count: Some(0),
            rows: 4,
        },
        PageSpec {
            null_page: false,
            min: F16::NEG_ZERO.to_le_bytes().to_vec(),
            max: F16::NEG_ZERO.to_le_bytes().to_vec(),
            null_count: Some(0),
            nan_count: Some(0),
            rows: 4,
        },
        PageSpec {
            null_page: false,
            min: F16::ZERO.to_le_bytes().to_vec(),
            max: F16::from_f32(3.0).to_le_bytes().to_vec(),
            null_count: Some(0),
            nan_count: Some(0),
            rows: 4,
        },
    ];
    let (f16_meta, f16_ci, f16_voi) = build_single_leaf_page_index_meta(
        prim_field(
            "f16",
            PhysicalType::FIXED_LEN_BYTE_ARRAY,
            Some(LogicalType::Float16),
            None,
            Some(2),
            None,
        ),
        ColumnOrder::IEEE_754_TOTAL_ORDER,
        SchemaOptions::default(),
        BoundaryOrder::ASCENDING,
        &f16_pages,
    );
    assert_bsearch_matches_linear(
        &f16_meta,
        &f16_voi,
        &f16_ci,
        &[Filter::Column {
            target: ColumnTarget::Name("f16".into()),
            predicate: ColumnPredicate::Eq(ScalarValue::Float32(0.0)),
            null_allowed: false,
        }],
        &[],
        false,
        true,
        Some(true),
    );

    // 3) NaN bound / all-NaN page forces full-column validation fallback to linear
    //    with exact agreement and zero false pruning.
    let nan_pages = vec![
        PageSpec {
            null_page: false,
            min: 1.0f64.to_le_bytes().to_vec(),
            max: 2.0f64.to_le_bytes().to_vec(),
            null_count: Some(0),
            nan_count: Some(0),
            rows: 4,
        },
        PageSpec {
            null_page: false,
            min: f64::NAN.to_le_bytes().to_vec(),
            max: f64::NAN.to_le_bytes().to_vec(),
            null_count: Some(0),
            nan_count: Some(4),
            rows: 4,
        },
        PageSpec {
            null_page: false,
            min: 3.0f64.to_le_bytes().to_vec(),
            max: 4.0f64.to_le_bytes().to_vec(),
            null_count: Some(0),
            nan_count: Some(0),
            rows: 4,
        },
    ];
    for col_order in [
        ColumnOrder::TYPE_DEFINED_ORDER(SortOrder::SIGNED),
        ColumnOrder::IEEE_754_TOTAL_ORDER,
    ] {
        let (nan_meta, nan_ci, nan_voi) = build_single_leaf_page_index_meta(
            prim_field("f", PhysicalType::DOUBLE, None, None, None, None),
            col_order,
            SchemaOptions::default(),
            BoundaryOrder::ASCENDING,
            &nan_pages,
        );
        assert_bsearch_matches_linear(
            &nan_meta,
            &nan_voi,
            &nan_ci,
            &[Filter::Column {
                target: ColumnTarget::Name("f".into()),
                predicate: ColumnPredicate::Eq(ScalarValue::Float64(3.5)),
                null_allowed: false,
            }],
            &[],
            false,
            false,
            None,
        );
    }
}

#[test]
fn page_index_boundary_order_corrupt_and_guard_fallbacks() {
    // 1) Corrupt ASCENDING claims:
    //    (a) middle page violates min[k] < min[k-1] while max is ascending.
    //    (b) middle page violates max[k] < max[k-1] while min is ascending.
    let corrupt_asc_min = vec![
        PageSpec {
            null_page: false,
            min: 10i32.to_le_bytes().to_vec(),
            max: 20i32.to_le_bytes().to_vec(),
            null_count: Some(0),
            nan_count: None,
            rows: 4,
        },
        PageSpec {
            null_page: false,
            min: 50i32.to_le_bytes().to_vec(),
            max: 60i32.to_le_bytes().to_vec(),
            null_count: Some(0),
            nan_count: None,
            rows: 4,
        },
        // Out-of-order min=5 (hidden behind page 1 min=50): would be falsely pruned
        // by an unvalidated binary search for Eq(7)!
        PageSpec {
            null_page: false,
            min: 5i32.to_le_bytes().to_vec(),
            max: 70i32.to_le_bytes().to_vec(),
            null_count: Some(0),
            nan_count: None,
            rows: 4,
        },
        PageSpec {
            null_page: false,
            min: 80i32.to_le_bytes().to_vec(),
            max: 90i32.to_le_bytes().to_vec(),
            null_count: Some(0),
            nan_count: None,
            rows: 4,
        },
    ];
    let corrupt_asc_max = vec![
        PageSpec {
            null_page: false,
            min: 10i32.to_le_bytes().to_vec(),
            max: 80i32.to_le_bytes().to_vec(),
            null_count: Some(0),
            nan_count: None,
            rows: 4,
        },
        PageSpec {
            null_page: false,
            min: 20i32.to_le_bytes().to_vec(),
            max: 30i32.to_le_bytes().to_vec(),
            null_count: Some(0),
            nan_count: None,
            rows: 4,
        },
        PageSpec {
            null_page: false,
            min: 40i32.to_le_bytes().to_vec(),
            max: 90i32.to_le_bytes().to_vec(),
            null_count: Some(0),
            nan_count: None,
            rows: 4,
        },
    ];
    for pages in [&corrupt_asc_min, &corrupt_asc_max] {
        let (meta, ci, voi) = build_single_leaf_page_index_meta(
            prim_field("x", PhysicalType::INT32, None, None, None, None),
            ColumnOrder::TYPE_DEFINED_ORDER(SortOrder::SIGNED),
            SchemaOptions::default(),
            BoundaryOrder::ASCENDING,
            pages,
        );
        for probe in [7, 25, 55, 75, 85] {
            assert_bsearch_matches_linear(
                &meta,
                &voi,
                &ci,
                &[Filter::Column {
                    target: ColumnTarget::Name("x".into()),
                    predicate: ColumnPredicate::Eq(ScalarValue::Int32(probe)),
                    null_allowed: false,
                }],
                &[],
                false,
                false,
                None,
            );
        }
    }

    // 2) Corrupt DESCENDING claims: min violation and max violation.
    let corrupt_desc_min = vec![
        PageSpec {
            null_page: false,
            min: 80i32.to_le_bytes().to_vec(),
            max: 90i32.to_le_bytes().to_vec(),
            null_count: Some(0),
            nan_count: None,
            rows: 4,
        },
        PageSpec {
            null_page: false,
            min: 20i32.to_le_bytes().to_vec(),
            max: 85i32.to_le_bytes().to_vec(),
            null_count: Some(0),
            nan_count: None,
            rows: 4,
        },
        // Violates DESCENDING min (50 > 20).
        PageSpec {
            null_page: false,
            min: 50i32.to_le_bytes().to_vec(),
            max: 70i32.to_le_bytes().to_vec(),
            null_count: Some(0),
            nan_count: None,
            rows: 4,
        },
    ];
    let corrupt_desc_max = vec![
        PageSpec {
            null_page: false,
            min: 50i32.to_le_bytes().to_vec(),
            max: 60i32.to_le_bytes().to_vec(),
            null_count: Some(0),
            nan_count: None,
            rows: 4,
        },
        // Violates DESCENDING max (95 > 60): Eq(90) MUST retain page 1!
        PageSpec {
            null_page: false,
            min: 40i32.to_le_bytes().to_vec(),
            max: 95i32.to_le_bytes().to_vec(),
            null_count: Some(0),
            nan_count: None,
            rows: 4,
        },
        PageSpec {
            null_page: false,
            min: 10i32.to_le_bytes().to_vec(),
            max: 20i32.to_le_bytes().to_vec(),
            null_count: Some(0),
            nan_count: None,
            rows: 4,
        },
    ];
    for pages in [&corrupt_desc_min, &corrupt_desc_max] {
        let (meta, ci, voi) = build_single_leaf_page_index_meta(
            prim_field("x", PhysicalType::INT32, None, None, None, None),
            ColumnOrder::TYPE_DEFINED_ORDER(SortOrder::SIGNED),
            SchemaOptions::default(),
            BoundaryOrder::DESCENDING,
            pages,
        );
        for probe in [15, 55, 65, 90] {
            assert_bsearch_matches_linear(
                &meta,
                &voi,
                &ci,
                &[Filter::Column {
                    target: ColumnTarget::Name("x".into()),
                    predicate: ColumnPredicate::Eq(ScalarValue::Int32(probe)),
                    null_allowed: false,
                }],
                &[],
                false,
                false,
                None,
            );
        }
    }

    // 3) Utf8Mode::Replace must NOT binary-search even when BoundaryOrder::ASCENDING is valid.
    let utf8_pages = vec![
        PageSpec {
            null_page: false,
            min: vec![0xF0, 0x90, 0x80, 0x80],
            max: vec![0xF1, 0x80, 0x80, 0x80],
            null_count: Some(0),
            nan_count: None,
            rows: 4,
        },
        PageSpec {
            null_page: false,
            min: vec![0xF1, 0x90, 0x80, 0x80],
            max: vec![0xF2, 0x80, 0x80, 0x80],
            null_count: Some(0),
            nan_count: None,
            rows: 4,
        },
    ];
    let (utf8_meta, utf8_ci, utf8_voi) = build_single_leaf_page_index_meta(
        prim_field(
            "s",
            PhysicalType::BYTE_ARRAY,
            Some(LogicalType::String),
            Some(ConvertedType::UTF8),
            None,
            None,
        ),
        ColumnOrder::TYPE_DEFINED_ORDER(SortOrder::UNSIGNED),
        SchemaOptions {
            utf8_mode: Utf8Mode::Replace,
            ..Default::default()
        },
        BoundaryOrder::ASCENDING,
        &utf8_pages,
    );
    assert_bsearch_matches_linear(
        &utf8_meta,
        &utf8_voi,
        &utf8_ci,
        &[Filter::Column {
            target: ColumnTarget::Name("s".into()),
            predicate: ColumnPredicate::Range {
                lower: None,
                upper: Some((
                    ScalarValue::Bytes(Bytes::from("\u{10000}".as_bytes().to_vec())),
                    false,
                )),
            },
            null_allowed: false,
        }],
        &[],
        true,
        true,
        Some(false),
    );

    // 4) Wrapping narrow integer (INT32 UINT_8) falls back and does not prune.
    let u8_pages = vec![
        PageSpec {
            null_page: false,
            min: 1u32.to_le_bytes().to_vec(),
            max: 10u32.to_le_bytes().to_vec(),
            null_count: Some(0),
            nan_count: None,
            rows: 4,
        },
        PageSpec {
            null_page: false,
            min: 20u32.to_le_bytes().to_vec(),
            max: 256u32.to_le_bytes().to_vec(),
            null_count: Some(0),
            nan_count: None,
            rows: 4,
        },
    ];
    let (u8_meta, u8_ci, u8_voi) = build_single_leaf_page_index_meta(
        prim_field(
            "u",
            PhysicalType::INT32,
            Some(LogicalType::Integer(IntType {
                bit_width: 8,
                is_signed: false,
            })),
            Some(ConvertedType::UINT_8),
            None,
            None,
        ),
        ColumnOrder::TYPE_DEFINED_ORDER(SortOrder::UNSIGNED),
        SchemaOptions::default(),
        BoundaryOrder::ASCENDING,
        &u8_pages,
    );
    assert_bsearch_matches_linear(
        &u8_meta,
        &u8_voi,
        &u8_ci,
        &[Filter::Column {
            target: ColumnTarget::Name("u".into()),
            predicate: ColumnPredicate::Eq(ScalarValue::Int32(0)),
            null_allowed: false,
        }],
        &[],
        false,
        true,
        Some(false),
    );

    // 5) Decimal32 (FLBA 8 bytes): in-range uses binary search, overflowing endpoint
    //    falls back to linear with exact agreement.
    let dec_field = prim_field(
        "d",
        PhysicalType::FIXED_LEN_BYTE_ARRAY,
        Some(LogicalType::Decimal(DecimalType {
            scale: 2,
            precision: 9,
        })),
        None,
        Some(8),
        Some((9, 2)),
    );
    let dec_req_schema = Arc::new(Schema::new(vec![Field::new(
        "d",
        DataType::Decimal32(9, 2),
        true,
    )]));
    let dec_in_range = vec![
        PageSpec {
            null_page: false,
            min: 100i64.to_be_bytes().to_vec(),
            max: 500i64.to_be_bytes().to_vec(),
            null_count: Some(0),
            nan_count: None,
            rows: 4,
        },
        PageSpec {
            null_page: false,
            min: 400i64.to_be_bytes().to_vec(),
            max: 900i64.to_be_bytes().to_vec(),
            null_count: Some(0),
            nan_count: None,
            rows: 4,
        },
    ];
    let (dec_meta, dec_ci, dec_voi) = build_single_leaf_page_index_meta(
        dec_field.clone(),
        ColumnOrder::TYPE_DEFINED_ORDER(SortOrder::SIGNED),
        SchemaOptions::default(),
        BoundaryOrder::ASCENDING,
        &dec_in_range,
    );
    let dec_meta = dec_meta
        .with_requested_schema(&par1_arrow::schema_from_arrow(&dec_req_schema).unwrap())
        .unwrap();
    assert_bsearch_matches_linear(
        &dec_meta,
        &dec_voi,
        &dec_ci,
        &[Filter::Column {
            target: ColumnTarget::Name("d".into()),
            predicate: ColumnPredicate::Eq(ScalarValue::Int128(450)),
            null_allowed: false,
        }],
        &[],
        false,
        true,
        Some(true),
    );

    let dec_overflow = vec![
        PageSpec {
            null_page: false,
            min: 100i64.to_be_bytes().to_vec(),
            max: 500i64.to_be_bytes().to_vec(),
            null_count: Some(0),
            nan_count: None,
            rows: 4,
        },
        PageSpec {
            null_page: false,
            min: 400i64.to_be_bytes().to_vec(),
            max: (i64::from(i32::MAX) + 10).to_be_bytes().to_vec(),
            null_count: Some(0),
            nan_count: None,
            rows: 4,
        },
    ];
    let (dec_ov_meta, dec_ov_ci, dec_ov_voi) = build_single_leaf_page_index_meta(
        dec_field,
        ColumnOrder::TYPE_DEFINED_ORDER(SortOrder::SIGNED),
        SchemaOptions::default(),
        BoundaryOrder::ASCENDING,
        &dec_overflow,
    );
    let dec_ov_meta = dec_ov_meta
        .with_requested_schema(&par1_arrow::schema_from_arrow(&dec_req_schema).unwrap())
        .unwrap();
    assert_bsearch_matches_linear(
        &dec_ov_meta,
        &dec_ov_voi,
        &dec_ov_ci,
        &[Filter::Column {
            target: ColumnTarget::Name("d".into()),
            predicate: ColumnPredicate::Eq(ScalarValue::Int128(450)),
            null_allowed: false,
        }],
        &[],
        false,
        true,
        Some(false),
    );
}

#[test]
fn page_index_boundary_order_randomized_differential() {
    let mut rng = SplitMix64::new(0x5EED_CAFE_BEEF_1337);

    // A) Randomized Int32 overlapping ASCENDING & DESCENDING layouts.
    for _trial in 0..40 {
        let num_pages = 1 + rng.range_usize(68);
        let order = if rng.coin(1, 2) {
            BoundaryOrder::ASCENDING
        } else {
            BoundaryOrder::DESCENDING
        };
        let mut cur_min = -200i32;
        let mut cur_max = -200i32;
        let has_null_counts = rng.coin(3, 4);
        let mut pages = Vec::with_capacity(num_pages);
        for _ in 0..num_pages {
            if rng.coin(1, 8) {
                pages.push(PageSpec {
                    null_page: true,
                    min: vec![],
                    max: vec![],
                    null_count: has_null_counts.then_some(4),
                    nan_count: None,
                    rows: 4,
                });
                continue;
            }
            let min_step = rng.range_i32(0, 12);
            cur_min += min_step;
            let raw_max = cur_min + rng.range_i32(0, 30);
            cur_max = cur_max.max(raw_max);
            let nc = has_null_counts.then(|| i64::from(rng.coin(1, 3)));
            pages.push(PageSpec {
                null_page: false,
                min: cur_min.to_le_bytes().to_vec(),
                max: cur_max.to_le_bytes().to_vec(),
                null_count: nc,
                nan_count: None,
                rows: 4,
            });
        }
        if order == BoundaryOrder::DESCENDING {
            pages.reverse();
        }
        let (meta, ci, voi) = build_single_leaf_page_index_meta(
            prim_field("x", PhysicalType::INT32, None, None, None, None),
            ColumnOrder::TYPE_DEFINED_ORDER(SortOrder::SIGNED),
            SchemaOptions::default(),
            order,
            &pages,
        );
        for _q in 0..25 {
            let null_allowed = rng.coin(1, 3);
            let pred = match rng.range_usize(4) {
                0 => ColumnPredicate::Eq(ScalarValue::Int32(rng.range_i32(-220, cur_max + 20))),
                1 => {
                    let lo = rng.coin(3, 4).then(|| {
                        (
                            ScalarValue::Int32(rng.range_i32(-220, cur_max + 20)),
                            rng.coin(1, 2),
                        )
                    });
                    let hi = rng.coin(3, 4).then(|| {
                        (
                            ScalarValue::Int32(rng.range_i32(-220, cur_max + 20)),
                            rng.coin(1, 2),
                        )
                    });
                    ColumnPredicate::Range {
                        lower: lo,
                        upper: hi,
                    }
                }
                2 => {
                    let len = rng.range_usize(21);
                    let vals: Arc<[ScalarValue]> = (0..len)
                        .map(|_| ScalarValue::Int32(rng.range_i32(-220, cur_max + 20)))
                        .collect();
                    ColumnPredicate::In(vals)
                }
                _ => ColumnPredicate::NotEq(ScalarValue::Int32(rng.range_i32(-220, cur_max + 20))),
            };
            assert_bsearch_matches_linear(
                &meta,
                &voi,
                &ci,
                &[Filter::Column {
                    target: ColumnTarget::Name("x".into()),
                    predicate: pred,
                    null_allowed,
                }],
                &[],
                false,
                true,
                None,
            );
        }
    }

    // B) Randomized Float64 with -0.0/+0.0/±inf under both column orders.
    let f64_pool: [f64; 12] = [
        f64::NEG_INFINITY,
        -100.0,
        -10.5,
        -1.0,
        -0.0,
        0.0,
        0.5,
        1.0,
        2.5,
        10.0,
        100.0,
        f64::INFINITY,
    ];
    for _trial in 0..20 {
        let num_pages = 1 + rng.range_usize(24);
        let order = if rng.coin(1, 2) {
            BoundaryOrder::ASCENDING
        } else {
            BoundaryOrder::DESCENDING
        };
        let col_order = if rng.coin(1, 2) {
            ColumnOrder::IEEE_754_TOTAL_ORDER
        } else {
            ColumnOrder::TYPE_DEFINED_ORDER(SortOrder::SIGNED)
        };
        let mut lo_idx = 0usize;
        let mut hi_idx = 0usize;
        let mut pages = Vec::with_capacity(num_pages);
        for _ in 0..num_pages {
            if rng.coin(1, 7) {
                pages.push(PageSpec {
                    null_page: true,
                    min: vec![],
                    max: vec![],
                    null_count: Some(4),
                    nan_count: Some(0),
                    rows: 4,
                });
                continue;
            }
            lo_idx = (lo_idx + rng.range_usize(3)).min(f64_pool.len() - 1);
            hi_idx = hi_idx.max((lo_idx + rng.range_usize(4)).min(f64_pool.len() - 1));
            pages.push(PageSpec {
                null_page: false,
                min: f64_pool[lo_idx].to_le_bytes().to_vec(),
                max: f64_pool[hi_idx].to_le_bytes().to_vec(),
                null_count: Some(i64::from(rng.coin(1, 3))),
                nan_count: Some(0),
                rows: 4,
            });
        }
        if order == BoundaryOrder::DESCENDING {
            pages.reverse();
        }
        let (meta, ci, voi) = build_single_leaf_page_index_meta(
            prim_field("f", PhysicalType::DOUBLE, None, None, None, None),
            col_order,
            SchemaOptions::default(),
            order,
            &pages,
        );
        for _q in 0..20 {
            let null_allowed = rng.coin(1, 3);
            let pred = match rng.range_usize(3) {
                0 => {
                    let v = f64_pool[rng.range_usize(f64_pool.len())];
                    ColumnPredicate::Eq(ScalarValue::Float64(v))
                }
                1 => {
                    let lo = rng.coin(3, 4).then(|| {
                        (
                            ScalarValue::Float64(f64_pool[rng.range_usize(f64_pool.len())]),
                            rng.coin(1, 2),
                        )
                    });
                    let hi = rng.coin(3, 4).then(|| {
                        (
                            ScalarValue::Float64(f64_pool[rng.range_usize(f64_pool.len())]),
                            rng.coin(1, 2),
                        )
                    });
                    ColumnPredicate::Range {
                        lower: lo,
                        upper: hi,
                    }
                }
                _ => {
                    let len = rng.range_usize(18);
                    let vals: Arc<[ScalarValue]> = (0..len)
                        .map(|_| ScalarValue::Float64(f64_pool[rng.range_usize(f64_pool.len())]))
                        .collect();
                    ColumnPredicate::In(vals)
                }
            };
            assert_bsearch_matches_linear(
                &meta,
                &voi,
                &ci,
                &[Filter::Column {
                    target: ColumnTarget::Name("f".into()),
                    predicate: pred,
                    null_allowed,
                }],
                &[],
                false,
                true,
                None,
            );
        }
    }

    // C) Randomized ByteArray with StartsWith (including 0xFF prefixes) and Range.
    let byte_pool: [&[u8]; 12] = [
        b"",
        b"a",
        b"aa",
        b"ab",
        b"b",
        b"foo",
        b"foo0",
        b"foo9",
        b"fop",
        b"z",
        b"\xff\xfe",
        b"\xff\xff\x01",
    ];
    for _trial in 0..20 {
        let num_pages = 1 + rng.range_usize(20);
        let order = if rng.coin(1, 2) {
            BoundaryOrder::ASCENDING
        } else {
            BoundaryOrder::DESCENDING
        };
        let mut lo_idx = 0usize;
        let mut hi_idx = 0usize;
        let mut pages = Vec::with_capacity(num_pages);
        for _ in 0..num_pages {
            lo_idx = (lo_idx + rng.range_usize(3)).min(byte_pool.len() - 1);
            hi_idx = hi_idx.max((lo_idx + rng.range_usize(4)).min(byte_pool.len() - 1));
            pages.push(PageSpec {
                null_page: false,
                min: byte_pool[lo_idx].to_vec(),
                max: byte_pool[hi_idx].to_vec(),
                null_count: Some(i64::from(rng.coin(1, 3))),
                nan_count: None,
                rows: 4,
            });
        }
        if order == BoundaryOrder::DESCENDING {
            pages.reverse();
        }
        let (meta, ci, voi) = build_single_leaf_page_index_meta(
            prim_field("b", PhysicalType::BYTE_ARRAY, None, None, None, None),
            ColumnOrder::TYPE_DEFINED_ORDER(SortOrder::UNSIGNED),
            SchemaOptions::default(),
            order,
            &pages,
        );
        for _q in 0..20 {
            let null_allowed = rng.coin(1, 3);
            let pred = match rng.range_usize(3) {
                0 => {
                    let b = byte_pool[rng.range_usize(byte_pool.len())];
                    ColumnPredicate::StartsWith(Bytes::copy_from_slice(b))
                }
                1 => {
                    let lo = rng.coin(3, 4).then(|| {
                        let b = byte_pool[rng.range_usize(byte_pool.len())];
                        (
                            ScalarValue::Bytes(Bytes::copy_from_slice(b)),
                            rng.coin(1, 2),
                        )
                    });
                    let hi = rng.coin(3, 4).then(|| {
                        let b = byte_pool[rng.range_usize(byte_pool.len())];
                        (
                            ScalarValue::Bytes(Bytes::copy_from_slice(b)),
                            rng.coin(1, 2),
                        )
                    });
                    ColumnPredicate::Range {
                        lower: lo,
                        upper: hi,
                    }
                }
                _ => {
                    let b = byte_pool[rng.range_usize(byte_pool.len())];
                    ColumnPredicate::Eq(ScalarValue::Bytes(Bytes::copy_from_slice(b)))
                }
            };
            assert_bsearch_matches_linear(
                &meta,
                &voi,
                &ci,
                &[Filter::Column {
                    target: ColumnTarget::Name("b".into()),
                    predicate: pred,
                    null_allowed,
                }],
                &[],
                false,
                true,
                None,
            );
        }
    }
}

#[test]
fn narrow_int_domain_proven_stats_page_index_and_bloom() {
    use par1_format::bloom_filter::Sbbf;
    use par1_kernel::bloom::hash_bytes;

    struct NarrowSpec {
        name: &'static str,
        bit_width: i8,
        is_signed: bool,
        converted: ConvertedType,
        dom_lo: i32,
        dom_hi: i32,
        in_lo: i32,
        in_hi: i32,
        present: i32,
        absent_low: i32,
        absent_high: i32,
        oob_high_u32: u32,
        oob_low_raw: i32,
    }

    let specs = [
        NarrowSpec {
            name: "i8",
            bit_width: 8,
            is_signed: true,
            converted: ConvertedType::INT_8,
            dom_lo: i32::from(i8::MIN),
            dom_hi: i32::from(i8::MAX),
            in_lo: -50,
            in_hi: 50,
            present: -12,
            absent_low: -100,
            absent_high: 100,
            oob_high_u32: 128,
            oob_low_raw: -129,
        },
        NarrowSpec {
            name: "i16",
            bit_width: 16,
            is_signed: true,
            converted: ConvertedType::INT_16,
            dom_lo: i32::from(i16::MIN),
            dom_hi: i32::from(i16::MAX),
            in_lo: -5_000,
            in_hi: 5_000,
            present: -1_234,
            absent_low: -20_000,
            absent_high: 20_000,
            oob_high_u32: 32_768,
            oob_low_raw: -32_769,
        },
        NarrowSpec {
            name: "u8",
            bit_width: 8,
            is_signed: false,
            converted: ConvertedType::UINT_8,
            dom_lo: 0,
            dom_hi: i32::from(u8::MAX),
            in_lo: 20,
            in_hi: 200,
            present: 150,
            absent_low: 5,
            absent_high: 240,
            oob_high_u32: 256,
            oob_low_raw: -1, // 0xFFFF_FFFF -> u32::MAX > 255
        },
        NarrowSpec {
            name: "u16",
            bit_width: 16,
            is_signed: false,
            converted: ConvertedType::UINT_16,
            dom_lo: 0,
            dom_hi: i32::from(u16::MAX),
            in_lo: 1_000,
            in_hi: 50_000,
            present: 42_000,
            absent_low: 100,
            absent_high: 60_000,
            oob_high_u32: 65_536,
            oob_low_raw: -1, // 0xFFFF_FFFF -> u32::MAX > 65535
        },
    ];

    let stat_val = |is_signed: bool, v: i32| -> StatValue {
        if is_signed {
            StatValue::from(v)
        } else {
            StatValue::from(v as u32)
        }
    };
    let stat_bytes = |is_signed: bool, v: i32| -> Vec<u8> {
        if is_signed {
            v.to_le_bytes().to_vec()
        } else {
            (v as u32).to_le_bytes().to_vec()
        }
    };

    for s in &specs {
        let schema = schema_with_fields(vec![prim_field(
            s.name,
            PhysicalType::INT32,
            Some(LogicalType::Integer(IntType {
                bit_width: s.bit_width,
                is_signed: s.is_signed,
            })),
            Some(s.converted),
            None,
            None,
        )]);
        let orders = FileMetaData::column_orders_for(&schema);

        // 1. Row-group stats: in-domain proves AllExcluded / AllMatched / Partial.
        let in_dom_stats = Statistics::new(
            Some(stat_val(s.is_signed, s.in_lo)),
            Some(stat_val(s.is_signed, s.in_hi)),
        )
        .with_null_count(Some(0));
        let singleton_stats = Statistics::new(
            Some(stat_val(s.is_signed, s.present)),
            Some(stat_val(s.is_signed, s.present)),
        )
        .with_null_count(Some(0));
        let oob_high_stats = Statistics::new(
            Some(stat_val(s.is_signed, s.in_lo)),
            Some(StatValue::from(s.oob_high_u32)),
        )
        .with_null_count(Some(0));
        let oob_low_stats = if s.is_signed {
            Statistics::new(
                Some(StatValue::from(s.oob_low_raw)),
                Some(StatValue::from(s.in_hi)),
            )
        } else {
            // Under UNSIGNED order, -1i32 (u32::MAX) is the maximum.
            Statistics::new(
                Some(StatValue::from(s.in_lo as u32)),
                Some(StatValue::from(s.oob_low_raw as u32)),
            )
        }
        .with_null_count(Some(0));
        let one_sided_min =
            Statistics::new(Some(stat_val(s.is_signed, s.in_lo)), None).with_null_count(Some(0));
        let one_sided_max =
            Statistics::new(None, Some(stat_val(s.is_signed, s.in_hi))).with_null_count(Some(0));

        let mut rg_in = single_col_rg(10, Some(in_dom_stats));
        rg_in.columns[0].bloom_filter_offset = Some(64);
        let rg_single = single_col_rg(10, Some(singleton_stats));
        let mut rg_oob_hi = single_col_rg(10, Some(oob_high_stats));
        rg_oob_hi.columns[0].bloom_filter_offset = Some(64);
        let mut rg_oob_lo = single_col_rg(10, Some(oob_low_stats));
        rg_oob_lo.columns[0].bloom_filter_offset = Some(64);
        let mut rg_one_min = single_col_rg(10, Some(one_sided_min));
        rg_one_min.columns[0].bloom_filter_offset = Some(64);
        let mut rg_one_max = single_col_rg(10, Some(one_sided_max));
        rg_one_max.columns[0].bloom_filter_offset = Some(64);

        let meta = make_reader_metadata(
            Arc::clone(&schema),
            Some("par1"),
            Some(orders.clone()),
            vec![
                rg_in, rg_single, rg_oob_hi, rg_oob_lo, rg_one_min, rg_one_max,
            ],
            SchemaOptions::default(),
        );

        let eval_rg = |rg: usize, pred: ColumnPredicate| {
            eval_single_predicate(
                &meta,
                rg,
                pred,
                false,
                false,
                StatisticsTrustPolicy::SpecCompliant,
            )
        };

        // Conforming RG 0: Eq, NotEq, Range, In, NotIn all prune accurately.
        assert_eq!(
            eval_rg(0, ColumnPredicate::Eq(ScalarValue::Int32(s.absent_low))),
            PruningResult::AllExcluded,
            "{} Eq low miss",
            s.name
        );
        assert_eq!(
            eval_rg(0, ColumnPredicate::Eq(ScalarValue::Int32(s.absent_high))),
            PruningResult::AllExcluded,
            "{} Eq high miss",
            s.name
        );
        assert_eq!(
            eval_rg(0, ColumnPredicate::NotEq(ScalarValue::Int32(s.absent_high))),
            PruningResult::AllMatched,
            "{} NotEq miss -> AllMatched",
            s.name
        );
        assert_eq!(
            eval_rg(
                0,
                ColumnPredicate::Range {
                    lower: Some((ScalarValue::Int32(s.dom_lo), true)),
                    upper: Some((ScalarValue::Int32(s.dom_hi), true)),
                }
            ),
            PruningResult::AllMatched,
            "{} full-domain Range -> AllMatched",
            s.name
        );
        assert_eq!(
            eval_rg(
                0,
                ColumnPredicate::Range {
                    lower: Some((ScalarValue::Int32(s.absent_high), true)),
                    upper: None,
                }
            ),
            PruningResult::AllExcluded,
            "{} high Range -> AllExcluded",
            s.name
        );
        assert_eq!(
            eval_rg(
                0,
                ColumnPredicate::In(Arc::from([
                    ScalarValue::Int32(s.absent_low),
                    ScalarValue::Int32(s.absent_high),
                ]))
            ),
            PruningResult::AllExcluded,
            "{} In miss -> AllExcluded",
            s.name
        );
        assert_eq!(
            eval_rg(
                0,
                ColumnPredicate::NotIn(Arc::from([
                    ScalarValue::Int32(s.absent_low),
                    ScalarValue::Int32(s.absent_high),
                ]))
            ),
            PruningResult::AllMatched,
            "{} NotIn miss -> AllMatched",
            s.name
        );

        // Conforming singleton RG 1: Eq == present -> AllMatched, NotEq == present -> AllExcluded.
        assert_eq!(
            eval_rg(1, ColumnPredicate::Eq(ScalarValue::Int32(s.present))),
            PruningResult::AllMatched,
            "{} singleton Eq -> AllMatched",
            s.name
        );
        assert_eq!(
            eval_rg(1, ColumnPredicate::NotEq(ScalarValue::Int32(s.present))),
            PruningResult::AllExcluded,
            "{} singleton NotEq -> AllExcluded",
            s.name
        );

        // Adversarial out-of-domain & one-sided RGs (2, 3, 4, 5): MUST ALWAYS stay Partial!
        for bad_rg in [2usize, 3, 4, 5] {
            for pred in [
                ColumnPredicate::Eq(ScalarValue::Int32(s.absent_low)),
                ColumnPredicate::Eq(ScalarValue::Int32(s.absent_high)),
                ColumnPredicate::NotEq(ScalarValue::Int32(s.absent_high)),
                ColumnPredicate::Range {
                    lower: Some((ScalarValue::Int32(s.absent_high), true)),
                    upper: None,
                },
                ColumnPredicate::In(Arc::from([
                    ScalarValue::Int32(s.absent_low),
                    ScalarValue::Int32(s.absent_high),
                ])),
            ] {
                assert_eq!(
                    eval_rg(bad_rg, pred.clone()),
                    PruningResult::Partial,
                    "{} rg={bad_rg} must stay Partial for {pred:?}",
                    s.name
                );
            }
        }

        // 2. ColumnIndex + BoundaryOrder: ASCENDING, DESCENDING, and mixed-domain fallback.
        let p_ranges_asc = [
            (s.dom_lo, s.in_lo - 1),
            (s.in_lo, s.present),
            (s.present + 1, s.in_hi),
            (s.in_hi + 1, s.dom_hi),
        ];
        let col_order = if s.is_signed {
            ColumnOrder::TYPE_DEFINED_ORDER(SortOrder::SIGNED)
        } else {
            ColumnOrder::TYPE_DEFINED_ORDER(SortOrder::UNSIGNED)
        };
        for order in [BoundaryOrder::ASCENDING, BoundaryOrder::DESCENDING] {
            let mut ranges = p_ranges_asc.to_vec();
            if order == BoundaryOrder::DESCENDING {
                ranges.reverse();
            }
            let page_specs: Vec<PageSpec> = ranges
                .iter()
                .map(|&(lo, hi)| PageSpec {
                    null_page: false,
                    min: stat_bytes(s.is_signed, lo),
                    max: stat_bytes(s.is_signed, hi),
                    null_count: Some(0),
                    nan_count: None,
                    rows: 10,
                })
                .collect();
            let (pi_meta, ci, voi) = build_single_leaf_page_index_meta(
                prim_field(
                    s.name,
                    PhysicalType::INT32,
                    Some(LogicalType::Integer(IntType {
                        bit_width: s.bit_width,
                        is_signed: s.is_signed,
                    })),
                    Some(s.converted),
                    None,
                    None,
                ),
                col_order,
                SchemaOptions::default(),
                order,
                &page_specs,
            );
            for pred in [
                ColumnPredicate::Eq(ScalarValue::Int32(s.present)),
                ColumnPredicate::Range {
                    lower: Some((ScalarValue::Int32(s.in_lo), true)),
                    upper: Some((ScalarValue::Int32(s.in_hi), true)),
                },
                ColumnPredicate::In(Arc::from([
                    ScalarValue::Int32(s.dom_lo),
                    ScalarValue::Int32(s.dom_hi),
                ])),
            ] {
                let filters = [Filter::Column {
                    target: ColumnTarget::Name(s.name.into()),
                    predicate: pred.clone(),
                    null_allowed: false,
                }];
                assert_bsearch_matches_linear(
                    &pi_meta,
                    &voi,
                    &ci,
                    &filters,
                    &[],
                    false,
                    true,
                    Some(true),
                );
                let compiled = compile_for_meta(&pi_meta, &filters, false);
                let res = super::page_index::eval_page_index(
                    &pi_meta,
                    0,
                    &compiled,
                    &[false],
                    None,
                    false,
                );
                let super::page_index::PageIndexPruning::Selection {
                    selection,
                    pages_skipped,
                } = res
                else {
                    panic!("{} {order:?} {pred:?} expected Selection", s.name);
                };
                assert!(
                    pages_skipped >= 2 && selection.selected_rows() < 40,
                    "{} {order:?} {pred:?} should prune at least two pages (skipped={pages_skipped}, rows={})",
                    s.name,
                    selection.selected_rows()
                );
            }
        }

        // Mixed-domain ColumnIndex: pages 0..3 are in-domain, page 3 has out-of-domain max.
        // Binary search must bail out (`Some(false)`), while linear fallback still prunes
        // non-matching in-domain pages 0 & 2 and keeps pages 1 & 3!
        let mixed_specs = [
            PageSpec {
                null_page: false,
                min: stat_bytes(s.is_signed, s.dom_lo),
                max: stat_bytes(s.is_signed, s.in_lo - 1),
                null_count: Some(0),
                nan_count: None,
                rows: 10,
            },
            PageSpec {
                null_page: false,
                min: stat_bytes(s.is_signed, s.in_lo),
                max: stat_bytes(s.is_signed, s.present),
                null_count: Some(0),
                nan_count: None,
                rows: 10,
            },
            PageSpec {
                null_page: false,
                min: stat_bytes(s.is_signed, s.present + 1),
                max: stat_bytes(s.is_signed, s.in_hi),
                null_count: Some(0),
                nan_count: None,
                rows: 10,
            },
            PageSpec {
                null_page: false,
                min: stat_bytes(s.is_signed, s.in_hi + 1),
                max: s.oob_high_u32.to_le_bytes().to_vec(),
                null_count: Some(0),
                nan_count: None,
                rows: 10,
            },
        ];
        let (mixed_meta, mixed_ci, mixed_voi) = build_single_leaf_page_index_meta(
            prim_field(
                s.name,
                PhysicalType::INT32,
                Some(LogicalType::Integer(IntType {
                    bit_width: s.bit_width,
                    is_signed: s.is_signed,
                })),
                Some(s.converted),
                None,
                None,
            ),
            col_order,
            SchemaOptions::default(),
            BoundaryOrder::ASCENDING,
            &mixed_specs,
        );
        let eq_present_filters = [Filter::Column {
            target: ColumnTarget::Name(s.name.into()),
            predicate: ColumnPredicate::Eq(ScalarValue::Int32(s.present)),
            null_allowed: false,
        }];
        assert_bsearch_matches_linear(
            &mixed_meta,
            &mixed_voi,
            &mixed_ci,
            &eq_present_filters,
            &[],
            false,
            true,
            Some(false),
        );
        let eq_present_compiled = compile_for_meta(&mixed_meta, &eq_present_filters, false);
        let super::page_index::PageIndexPruning::Selection {
            selection: mixed_sel,
            pages_skipped,
        } = super::page_index::eval_page_index(
            &mixed_meta,
            0,
            &eq_present_compiled,
            &[false],
            None,
            false,
        )
        else {
            panic!("{} mixed-domain expected Selection", s.name);
        };
        assert_eq!(pages_skipped, 2, "{} pages 0 and 2 pruned", s.name);
        assert_eq!(
            mixed_sel,
            crate::selection::RowSelection::from_ranges(40, [10..20, 30..40]),
            "{} mixed-domain linear fallback must prune pages 0,2 and keep 1,3",
            s.name
        );

        let parquet = meta.parquet_metadata();

        // 3. Bloom filter pruning: in-domain probes & excludes on miss, keeps on hit;
        //    out-of-domain / one-sided RGs never probe and always keep!
        let mut sbbf = Sbbf::new_with_ndv_fpp(100, 0.001).unwrap();
        sbbf.insert_hash(hash_bytes(&stat_bytes(s.is_signed, s.present)));
        let mut by_leaf = HashMap::new();
        by_leaf.insert(0, sbbf);

        let bloom_hit = compile_for_meta(
            &meta,
            &[Filter::Column {
                target: ColumnTarget::Name(s.name.into()),
                predicate: ColumnPredicate::Eq(ScalarValue::Int32(s.present)),
                null_allowed: false,
            }],
            false,
        );
        let bloom_miss = compile_for_meta(
            &meta,
            &[Filter::Column {
                target: ColumnTarget::Name(s.name.into()),
                predicate: ColumnPredicate::In(Arc::from([
                    ScalarValue::Int32(s.in_lo + 1),
                    ScalarValue::Int32(s.in_hi - 1),
                ])),
                null_allowed: false,
            }],
            false,
        );

        assert_eq!(
            super::bloom::bloom_probe_targets(
                &parquet.file_metadata,
                &parquet.row_groups[0],
                &bloom_miss,
                &[false],
                StatisticsTrustPolicy::SpecCompliant,
            ),
            vec![0],
            "{} in-domain RG must be Bloom-eligible",
            s.name
        );
        assert_eq!(
            super::bloom::eval_bloom_filters(
                &parquet.file_metadata,
                &parquet.row_groups[0],
                &bloom_hit,
                &[false],
                &by_leaf,
                StatisticsTrustPolicy::SpecCompliant,
            ),
            super::bloom::BloomPruningResult::Keep,
            "{} present value must hit Bloom",
            s.name
        );
        assert_eq!(
            super::bloom::eval_bloom_filters(
                &parquet.file_metadata,
                &parquet.row_groups[0],
                &bloom_miss,
                &[false],
                &by_leaf,
                StatisticsTrustPolicy::SpecCompliant,
            ),
            super::bloom::BloomPruningResult::Excluded,
            "{} absent values in domain-proven RG must be Excluded by Bloom",
            s.name
        );

        // Out-of-domain and one-sided RGs (2, 3, 4, 5): NEVER probed and ALWAYS Keep!
        for bad_rg in [2usize, 3, 4, 5] {
            assert!(
                super::bloom::bloom_probe_targets(
                    &parquet.file_metadata,
                    &parquet.row_groups[bad_rg],
                    &bloom_miss,
                    &[false],
                    StatisticsTrustPolicy::SpecCompliant,
                )
                .is_empty(),
                "{} bad_rg={bad_rg} must not be Bloom-probed",
                s.name
            );
            assert_eq!(
                super::bloom::eval_bloom_filters(
                    &parquet.file_metadata,
                    &parquet.row_groups[bad_rg],
                    &bloom_miss,
                    &[false],
                    &by_leaf,
                    StatisticsTrustPolicy::SpecCompliant,
                ),
                super::bloom::BloomPruningResult::Keep,
                "{} bad_rg={bad_rg} must not be excluded by Bloom",
                s.name
            );
        }
    }
}
