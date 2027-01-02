use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex};

use arrow_schema::{DataType, Field, Schema};
use bytes::Bytes;
use par1_format::metadata::{
    ColumnChunkMetadata, ColumnIndex, ColumnIndexBuilder, DecodedFooter, FileMetadata,
    FileProperties, OffsetIndex, OffsetIndexBuilder, RowGroupMetadata,
};
use par1_format::schema::{SchemaDescriptor, SchemaType};
use par1_format::statistics::{MinMaxEncoding, StatValue, Statistics};
use par1_format::types::{
    BoundaryOrder, ColumnOrder, ConvertedType, DecimalType, IntType, LogicalType, PhysicalType,
    Repetition, SortOrder,
};
use par1_ir::{ColumnPredicate, IrColumn, IrData};

use super::row_group::{StatsPruneDecision, prune_row_group};
use super::stats::{PruneDecision, next_prefix, prune_stats_pred};
use super::trust::{resolve_page_stats, resolve_row_group_stats};
use super::{StatisticsConverter, StatisticsTrustPolicy};

fn stat_slots<T>(column: &IrColumn, value: impl Fn(usize) -> T) -> Vec<Option<T>> {
    let valid = column.mask();
    (0..column.len())
        .map(|i| valid.is_none_or(|m| m.is_valid(i)).then(|| value(i)))
        .collect()
}

macro_rules! stat_lanes {
    ($column:expr, Int8) => {
        stat_lanes!(@raw $column, i8)
    };
    ($column:expr, Int16) => {
        stat_lanes!(@raw $column, i16)
    };
    ($column:expr, Int32) => {
        stat_lanes!(@raw $column, i32)
    };
    ($column:expr, Int64) => {
        stat_lanes!(@raw $column, i64)
    };
    ($column:expr, Int128) => {
        stat_lanes!(@raw $column, i128)
    };
    ($column:expr, Int256) => {
        stat_lanes!(@raw $column, par1_ir::column::Int256)
    };
    ($column:expr, UInt8) => {
        stat_lanes!(@raw $column, u8)
    };
    ($column:expr, UInt16) => {
        stat_lanes!(@raw $column, u16)
    };
    ($column:expr, UInt32) => {
        stat_lanes!(@raw $column, u32)
    };
    ($column:expr, UInt64) => {
        stat_lanes!(@raw $column, u64)
    };
    ($column:expr, Float32) => {
        stat_lanes!(@raw $column, f32)
    };
    ($column:expr, Float64) => {
        stat_lanes!(@raw $column, f64)
    };
    ($column:expr, DayTime) => {
        stat_lanes!(@raw $column, par1_ir::column::DayTime)
    };
    ($column:expr, MonthDayNano) => {
        stat_lanes!(@raw $column, par1_ir::column::MonthDayNano)
    };
    ($column:expr, Date32) => {
        stat_lanes!(@raw $column, i32)
    };
    ($column:expr, Date64) => {
        stat_lanes!(@raw $column, i64)
    };
    ($column:expr, Timestamp) => {
        stat_lanes!(@raw $column, i64)
    };
    ($column:expr, Float16) => {
        stat_lanes!(@raw $column, u16)
    };
    (@raw $column:expr, $ty:ty) => {{
        let col = &$column;
        let Some(values) = col.as_scalar_slice::<$ty>() else {
            panic!("wrong statistics storage: {:?}", col.data());
        };
        stat_slots(col, |i| values[i])
    }};
}

fn stat_flags(column: &IrColumn) -> Vec<Option<bool>> {
    let IrData::Boolean { values: bits, .. } = column.data() else {
        panic!("wrong Boolean storage")
    };
    let bytes = bits.as_slice();
    let off = column.offset();
    stat_slots(column, |i| par1_ir::bit::get_bit(bytes, off + i))
}

fn stat_strings(column: &IrColumn) -> Vec<Option<&str>> {
    let IrData::Utf8(view) = column.data() else {
        panic!("wrong UTF-8 storage")
    };
    stat_slots(column, |i| view.value(i))
}

use crate::file::{PageIndexProvider, ParquetFile, SharedPageIndex};
use crate::filter::compile::{CompiledFilter, ScanFilterPlan};
use crate::filter::predicate::{CompileContext, F16, FloatOrder};
use crate::filter::{
    ColumnSelector, DynamicPredicateSource, FilterOrder, PredicateSnapshot, ScalarValue,
    ScanFilter, ValuePredicate,
};
use crate::settings::{Columns, SchemaOptions, Utf8Mode};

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

    fn column_index(
        &self,
        row_group: usize,
        column: usize,
    ) -> Option<SharedPageIndex<ColumnIndex>> {
        self.col
            .get(&(row_group, column))
            .map(|idx| SharedPageIndex::new(Arc::clone(idx)))
    }

    fn offset_index(
        &self,
        row_group: usize,
        column: usize,
    ) -> Option<SharedPageIndex<OffsetIndex>> {
        self.off
            .get(&(row_group, column))
            .map(|idx| SharedPageIndex::new(Arc::clone(idx)))
    }

    fn memory_size(&self) -> usize {
        0
    }
}

struct TestDynamicFilter {
    generation: AtomicU64,
    state: Mutex<(Option<ValuePredicate>, bool)>,
}

impl TestDynamicFilter {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            generation: AtomicU64::new(0),
            state: Mutex::new((None, false)),
        })
    }

    fn update(&self, pred: ValuePredicate) {
        self.update_with_null_allowed(pred, false);
    }

    fn update_with_null_allowed(&self, pred: ValuePredicate, null_allowed: bool) {
        // Bump under the lock so `snapshot` never pairs a stale generation
        // with the new predicate or null_allowed flag.
        let mut slot = self.state.lock().unwrap();
        *slot = (Some(pred), null_allowed);
        self.generation.fetch_add(1, AtomicOrdering::Release);
    }
}

impl DynamicPredicateSource for TestDynamicFilter {
    fn snapshot(&self) -> PredicateSnapshot {
        let state = self.state.lock().unwrap();
        PredicateSnapshot::new(
            self.generation.load(AtomicOrdering::Acquire),
            state.0.clone(),
        )
        .with_null_allowed(state.1)
    }

    fn generation(&self) -> u64 {
        self.generation.load(AtomicOrdering::Acquire)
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

fn chunk_with_stats(num_values: i64, stats: Option<Statistics>) -> ColumnChunkMetadata {
    let mut c = ColumnChunkMetadata::default();
    c.set_num_values(num_values);
    c.set_statistics(stats);
    c
}

fn make_reader_metadata(
    schema: Arc<SchemaDescriptor>,
    created_by: Option<&str>,
    column_orders: Option<Vec<ColumnOrder>>,
    row_groups: Vec<RowGroupMetadata>,
    options: SchemaOptions,
) -> ParquetFile {
    let total_rows: i64 = row_groups.iter().map(RowGroupMetadata::num_rows).sum();
    let props = FileProperties::new(
        2,
        total_rows,
        created_by.map(str::to_owned),
        None,
        column_orders,
    );
    let parquet = Arc::new(DecodedFooter::new(props, schema, row_groups.into()));
    ParquetFile::from_metadata(FileMetadata::from(parquet), 1024, options).unwrap()
}

fn single_col_rg(num_rows: i64, stats: Option<Statistics>) -> RowGroupMetadata {
    let mut rg = RowGroupMetadata::from_columns([chunk_with_stats(num_rows, stats)]);
    rg.set_num_rows(num_rows);
    rg
}

fn compile_for_meta(
    meta: &ParquetFile,
    filters: &[ScanFilter],
    utf8_replace: bool,
) -> ScanFilterPlan {
    let ctx = CompileContext {
        parquet_schema: meta.parquet_schema(),
        mapping: meta.leaf_mapping().mapping(),
        virtual_columns: &[],
        utf8_replace,
        semantics: crate::settings::PredicateSemantics::new(),
    };
    ScanFilterPlan::compile(&ctx, filters, FilterOrder::Fixed).unwrap()
}

fn eval_single_predicate(
    meta: &ParquetFile,
    rg_idx: usize,
    pred: ValuePredicate,
    null_allowed: bool,
    utf8_replace: bool,
    policy: StatisticsTrustPolicy,
) -> PruneDecision {
    let filters = vec![
        crate::filter::ColumnPredicate::new(ColumnSelector::Leaf(0), pred)
            .with_null_allowed(null_allowed)
            .into(),
    ];
    let compiled = compile_for_meta(meta, &filters, utf8_replace);
    let parquet = meta.footer_view();
    let descr = meta.parquet_schema().column(0);
    let chunk = parquet.try_column(rg_idx, 0).unwrap();
    let resolved = resolve_row_group_stats(parquet.properties(), 0, descr, &chunk, policy);
    let CompiledFilter::Predicate { pred: compiled, .. } = &compiled.filters()[0] else {
        panic!("expected compiled column filter");
    };
    prune_stats_pred(compiled, &resolved)
}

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
        ValuePredicate::Eq(ScalarValue::Int128(128)),
        false,
        false,
        StatisticsTrustPolicy::SpecCompliant,
    );
    assert_eq!(res, PruneDecision::MayMatch);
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

    let mut rg0 = RowGroupMetadata::from_columns([
        chunk_with_stats(5, Some(s_stats.clone())),
        chunk_with_stats(5, Some(u_diff)),
    ]);
    rg0.set_num_rows(5);
    let mut rg1 = RowGroupMetadata::from_columns([
        chunk_with_stats(5, Some(s_stats)),
        chunk_with_stats(5, Some(u_eq)),
    ]);
    rg1.set_num_rows(5);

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
    assert_eq!(conv_spec.row_group_mins(&[0]).unwrap().null_count(), 1);
    // Null count is preserved even when min/max are dropped.
    assert_eq!(
        stat_lanes!(conv_spec.row_group_null_counts(&[0]).unwrap(), UInt64),
        [Some(0)]
    );
    assert_eq!(
        eval_single_predicate(
            &corrupt_meta,
            0,
            ValuePredicate::Eq(ScalarValue::Bytes(Bytes::from_static(b"other"))),
            false,
            false,
            StatisticsTrustPolicy::SpecCompliant,
        ),
        PruneDecision::MayMatch
    );
    assert_eq!(
        eval_single_predicate(
            &corrupt_meta,
            0,
            ValuePredicate::IsNotNull,
            false,
            false,
            StatisticsTrustPolicy::SpecCompliant,
        ),
        PruneDecision::AllMatch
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
            ValuePredicate::Eq(ScalarValue::Bytes(Bytes::from_static(b"other"))),
            false,
            false,
            StatisticsTrustPolicy::IgnoreWriterWorkarounds,
        ),
        PruneDecision::NoMatch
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
                ValuePredicate::Eq(ScalarValue::Bytes(Bytes::from_static(b"other"))),
                false,
                false,
                StatisticsTrustPolicy::SpecCompliant,
            ),
            PruneDecision::NoMatch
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

    let mut rg = RowGroupMetadata::from_columns([
        chunk_with_stats(2, Some(eq_geom)),
        chunk_with_stats(2, Some(eq_iv)),
    ]);
    rg.set_num_rows(2);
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
                ValuePredicate::Eq(ScalarValue::Int64(99)),
                false,
                false,
                StatisticsTrustPolicy::SpecCompliant,
            ),
            PruneDecision::MayMatch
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
            ValuePredicate::Eq(ScalarValue::Int64(99)),
            false,
            false,
            StatisticsTrustPolicy::SpecCompliant,
        ),
        PruneDecision::NoMatch
    );
}

#[test]
fn invalid_flba_length_and_inverted_min_max_are_discarded() {
    let schema = schema_with_fields(vec![
        prim_field(
            "flba_over",
            PhysicalType::FIXED_LEN_BYTE_ARRAY,
            None,
            None,
            Some(4),
            None,
        ),
        prim_field(
            "flba_eq_trunc",
            PhysicalType::FIXED_LEN_BYTE_ARRAY,
            None,
            None,
            Some(4),
            None,
        ),
        prim_field(
            "flba_zero_max",
            PhysicalType::FIXED_LEN_BYTE_ARRAY,
            None,
            None,
            Some(4),
            None,
        ),
        prim_field(
            "uuid_trunc",
            PhysicalType::FIXED_LEN_BYTE_ARRAY,
            Some(LogicalType::Uuid),
            None,
            Some(16),
            None,
        ),
        prim_field("x", PhysicalType::INT32, None, None, None, None),
    ]);
    let over_flba = Statistics::new(
        Some(StatValue::new(b"abcde")), // 5 bytes > 4
        Some(StatValue::new(b"abcd")),
    )
    .with_null_count(Some(0));
    let eq_trunc_flba = Statistics::new(
        Some(StatValue::new(b"abc")), // truncated min == max is impossible for FLBA(4)
        Some(StatValue::new(b"abc")),
    )
    .with_null_count(Some(0));
    let zero_max_flba =
        Statistics::new(None, Some(StatValue::new(b"\x00\x00"))).with_null_count(Some(0));
    let trunc_uuid = Statistics::new(
        Some(StatValue::new(&[1u8; 8])), // 8 bytes != 16 on UUID
        Some(StatValue::new(&[2u8; 8])),
    )
    .with_null_count(Some(0));
    let inverted_int = Statistics::new(Some(StatValue::from(50i32)), Some(StatValue::from(10i32)))
        .with_null_count(Some(0));

    let mut rg = RowGroupMetadata::from_columns([
        chunk_with_stats(3, Some(over_flba)),
        chunk_with_stats(3, Some(eq_trunc_flba)),
        chunk_with_stats(3, Some(zero_max_flba)),
        chunk_with_stats(3, Some(trunc_uuid)),
        chunk_with_stats(3, Some(inverted_int)),
    ]);
    rg.set_num_rows(3);
    let orders = FileProperties::column_orders_for(&schema);
    let meta = make_reader_metadata(
        schema,
        Some("par1"),
        Some(orders),
        vec![rg],
        SchemaOptions::default(),
    );

    for col in [
        "flba_over",
        "flba_eq_trunc",
        "flba_zero_max",
        "uuid_trunc",
        "x",
    ] {
        let conv = StatisticsConverter::for_name(&meta, col).unwrap();
        assert_eq!(
            conv.row_group_mins(&[0]).unwrap().null_count(),
            1,
            "{col} min"
        );
        assert_eq!(
            conv.row_group_maxes(&[0]).unwrap().null_count(),
            1,
            "{col} max"
        );
    }
}

#[test]
fn truncated_plain_flba_bounds_prune_soundly_and_expose_exactness() {
    use crate::stat_bounds::StatValueRef;

    let schema = schema_with_fields(vec![prim_field(
        "f",
        PhysicalType::FIXED_LEN_BYTE_ARRAY,
        None,
        None,
        Some(4),
        None,
    )]);
    // RG 0: values in [0x10_00_00_01 .. 0x10_00_FF_FF], truncated to 2B:
    // min = [0x10, 0x00], max = [0x10, 0x01]. Also set bogus is_exact = true
    // to verify truncated FLBA bounds are always forced inexact.
    let rg0_stats = Statistics::new(
        Some(StatValue::new(&[0x10, 0x00])),
        Some(StatValue::new(&[0x10, 0x01])),
    )
    .with_null_count(Some(0))
    .with_min_is_exact(true)
    .with_max_is_exact(true);
    // RG 1: truncated min = [0xFF, 0xFF], untruncated max = [0xFF; 4]
    // (cannot increment 0xFF prefix).
    let rg1_stats = Statistics::new(
        Some(StatValue::new(&[0xFF, 0xFF])),
        Some(StatValue::new(&[0xFF, 0xFF, 0xFF, 0xFF])),
    )
    .with_null_count(Some(0))
    .with_min_is_exact(false)
    .with_max_is_exact(true);

    let mut rg0 = RowGroupMetadata::from_columns([chunk_with_stats(5, Some(rg0_stats))]);
    rg0.set_num_rows(5);
    let mut rg1 = RowGroupMetadata::from_columns([chunk_with_stats(5, Some(rg1_stats))]);
    rg1.set_num_rows(5);
    let orders = FileProperties::column_orders_for(&schema);
    let meta = make_reader_metadata(
        schema,
        Some("par1"),
        Some(orders),
        vec![rg0, rg1],
        SchemaOptions::default(),
    );

    let parquet = meta.footer_view();
    let descr = meta.parquet_schema().column(0);
    let chunk0 = parquet.try_column(0, 0).unwrap();
    let chunk1 = parquet.try_column(1, 0).unwrap();
    let r0 = resolve_row_group_stats(
        parquet.properties(),
        0,
        descr,
        &chunk0,
        StatisticsTrustPolicy::SpecCompliant,
    );
    let r1 = resolve_row_group_stats(
        parquet.properties(),
        0,
        descr,
        &chunk1,
        StatisticsTrustPolicy::SpecCompliant,
    );
    assert_eq!(r0.min, Some(StatValueRef::Bytes(&[0x10, 0x00])));
    assert_eq!(r0.max, Some(StatValueRef::Bytes(&[0x10, 0x01])));
    assert!(r0.min_synthesized);
    assert!(r0.max_synthesized);
    assert_eq!(r1.min, Some(StatValueRef::Bytes(&[0xFF, 0xFF])));
    assert_eq!(r1.max, Some(StatValueRef::Bytes(&[0xFF; 4])));
    assert!(r1.min_synthesized);
    assert!(!r1.max_synthesized);

    let eval_rg0 = |pred: ValuePredicate| {
        let filter = ScanFilter::expr(ColumnPredicate::new(ColumnSelector::Name("f".into()), pred));
        let compiled = compile_for_meta(&meta, &[filter], false);
        let CompiledFilter::Predicate { pred: compiled, .. } = &compiled.filters()[0] else {
            panic!("expected compiled column filter");
        };
        prune_stats_pred(compiled, &r0)
    };

    // Boundary checks on RG 0 (min = [0x10, 0x00], max = [0x10, 0x01]):
    // Strictly below min prefix -> excluded.
    assert_eq!(
        eval_rg0(ValuePredicate::Eq(ScalarValue::Bytes(Bytes::from_static(
            &[0x0F, 0xFF, 0xFF, 0xFF]
        )))),
        PruneDecision::NoMatch
    );
    // Shares min prefix with trailing zeros -> strictly > [0x10, 0x00], must NOT be excluded!
    assert_eq!(
        eval_rg0(ValuePredicate::Eq(ScalarValue::Bytes(Bytes::from_static(
            &[0x10, 0x00, 0x00, 0x00]
        )))),
        PruneDecision::MayMatch
    );
    // Interior value -> Partial (never AllMatched on truncated bounds).
    assert_eq!(
        eval_rg0(ValuePredicate::Eq(ScalarValue::Bytes(Bytes::from_static(
            &[0x10, 0x00, 0xFF, 0xFF]
        )))),
        PruneDecision::MayMatch
    );
    // Shares max prefix with trailing zeros -> strictly > [0x10, 0x01] -> excluded!
    assert_eq!(
        eval_rg0(ValuePredicate::Eq(ScalarValue::Bytes(Bytes::from_static(
            &[0x10, 0x01, 0x00, 0x00]
        )))),
        PruneDecision::NoMatch
    );
    // Range: >= [0x10, 0x01, 0x00, 0x00] -> excluded; < [0x10, 0x01, 0x00, 0x00] -> AllMatched!
    assert_eq!(
        eval_rg0(ValuePredicate::Range {
            lower: Some((
                ScalarValue::Bytes(Bytes::from_static(&[0x10, 0x01, 0x00, 0x00])),
                true,
            )),
            upper: None,
        }),
        PruneDecision::NoMatch
    );
    assert_eq!(
        eval_rg0(ValuePredicate::Range {
            lower: None,
            upper: Some((
                ScalarValue::Bytes(Bytes::from_static(&[0x10, 0x01, 0x00, 0x00])),
                false,
            )),
        }),
        PruneDecision::AllMatch
    );
    // Range: >= [0x10, 0x00, 0x00, 0x00] -> Partial (not falsely AllMatched because min is [0x10, 0x00]).
    assert_eq!(
        eval_rg0(ValuePredicate::Range {
            lower: Some((
                ScalarValue::Bytes(Bytes::from_static(&[0x10, 0x00, 0x00, 0x00])),
                true,
            )),
            upper: None,
        }),
        PruneDecision::MayMatch
    );
    // Range: > [0x0F, 0xFF, 0xFF, 0xFF] -> AllMatched!
    assert_eq!(
        eval_rg0(ValuePredicate::Range {
            lower: Some((
                ScalarValue::Bytes(Bytes::from_static(&[0x0F, 0xFF, 0xFF, 0xFF])),
                false,
            )),
            upper: None,
        }),
        PruneDecision::AllMatch
    );
    // StartsWith([0x10, 0x00]) -> Partial (not falsely AllMatched), StartsWith([0x10, 0x02]) -> AllExcluded.
    assert_eq!(
        eval_rg0(ValuePredicate::StartsWith(Bytes::from_static(&[
            0x10, 0x00
        ]))),
        PruneDecision::MayMatch
    );
    assert_eq!(
        eval_rg0(ValuePredicate::StartsWith(Bytes::from_static(&[
            0x10, 0x02
        ]))),
        PruneDecision::NoMatch
    );

    // StatisticsConverter as FixedSizeBinary(4): truncated bounds cannot fit
    // 4-byte storage -> NULL, while RG 1's untruncated 4-byte max materializes!
    let fsb_conv = StatisticsConverter::for_name(&meta, "f").unwrap();
    let mins = fsb_conv.row_group_mins(&[0, 1]).unwrap();
    let maxes = fsb_conv.row_group_maxes(&[0, 1]).unwrap();
    assert_eq!(mins.null_count(), 2);
    assert_eq!(maxes.null_count(), 1);
    assert!(maxes.mask().unwrap().is_valid(1));
    assert_eq!(
        fsb_conv
            .row_group_is_min_exact(&[0, 1])
            .unwrap()
            .null_count(),
        2
    );
    let max_exact = fsb_conv.row_group_is_max_exact(&[0, 1]).unwrap();
    assert_eq!(max_exact.null_count(), 1);
    assert!(max_exact.mask().unwrap().is_valid(1));
    let IrData::Boolean {
        values: max_bits, ..
    } = max_exact.data()
    else {
        panic!("expected boolean");
    };
    assert!(par1_ir::bit::get_bit(max_bits.as_slice(), 1));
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
    let orders = FileProperties::column_orders_for(&schema);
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
    assert_eq!(stat_lanes!(mins, Int128), [Some(0)]);
    assert_eq!(stat_lanes!(maxes, Int128), [Some(5)]);
    assert_eq!(
        eval_single_predicate(
            &meta,
            0,
            ValuePredicate::Eq(ScalarValue::Int128(-1)),
            false,
            false,
            StatisticsTrustPolicy::SpecCompliant,
        ),
        PruneDecision::NoMatch
    );
}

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

    let not_eq_5 = ValuePredicate::NotEq(ScalarValue::Float32(5.0));
    let not_in_5 = ValuePredicate::NotIn(Arc::from([ScalarValue::Float32(5.0)]));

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
        PruneDecision::MayMatch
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
        PruneDecision::MayMatch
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
        PruneDecision::NoMatch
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
        PruneDecision::NoMatch
    );
}

#[test]
fn float_ieee_total_order_neg_zero_matches_pos_zero_and_all_nan_handled() {
    struct FloatCase {
        label: &'static str,
        phys: PhysicalType,
        logical: Option<LogicalType>,
        len: Option<i32>,
        neg_zero: StatValue,
        one: StatValue,
        five: StatValue,
        neg_nan: StatValue,
        pos_nan: StatValue,
        scalar_zero: ScalarValue,
        scalar_one: ScalarValue,
        scalar_five: ScalarValue,
    }

    let cases = [
        FloatCase {
            label: "f16",
            phys: PhysicalType::FIXED_LEN_BYTE_ARRAY,
            logical: Some(LogicalType::Float16),
            len: Some(2),
            neg_zero: StatValue::from(par1_format::F16::NEG_ZERO.to_le_bytes().to_vec()),
            one: StatValue::from(par1_format::F16::from_f32(1.0).to_le_bytes().to_vec()),
            five: StatValue::from(par1_format::F16::from_f32(5.0).to_le_bytes().to_vec()),
            neg_nan: StatValue::from(par1_format::F16::from_bits(0xfe00).to_le_bytes().to_vec()),
            pos_nan: StatValue::from(par1_format::F16::from_bits(0x7e00).to_le_bytes().to_vec()),
            scalar_zero: ScalarValue::Float32(0.0),
            scalar_one: ScalarValue::Float32(1.0),
            scalar_five: ScalarValue::Float32(5.0),
        },
        FloatCase {
            label: "f32",
            phys: PhysicalType::FLOAT,
            logical: None,
            len: None,
            neg_zero: StatValue::from(-0.0f32),
            one: StatValue::from(1.0f32),
            five: StatValue::from(5.0f32),
            neg_nan: StatValue::from(f32::from_bits(0xffc0_0000)),
            pos_nan: StatValue::from(f32::from_bits(0x7fc0_0000)),
            scalar_zero: ScalarValue::Float32(0.0),
            scalar_one: ScalarValue::Float32(1.0),
            scalar_five: ScalarValue::Float32(5.0),
        },
        FloatCase {
            label: "f64",
            phys: PhysicalType::DOUBLE,
            logical: None,
            len: None,
            neg_zero: StatValue::from(-0.0f64),
            one: StatValue::from(1.0f64),
            five: StatValue::from(5.0f64),
            neg_nan: StatValue::from(f64::from_bits(0xfff8_0000_0000_0000)),
            pos_nan: StatValue::from(f64::from_bits(0x7ff8_0000_0000_0000)),
            scalar_zero: ScalarValue::Float64(0.0),
            scalar_one: ScalarValue::Float64(1.0),
            scalar_five: ScalarValue::Float64(5.0),
        },
    ];

    for c in cases {
        let schema =
            schema_with_fields(vec![prim_field("f", c.phys, c.logical, None, c.len, None)]);

        // RG 0: min = -0.0, max = -0.0, nan_count omitted (NaNs may exist!).
        let rg0_unknown_nan = Statistics::new(Some(c.neg_zero.clone()), Some(c.neg_zero.clone()))
            .with_null_count(Some(0));
        // RG 1: min = -0.0, max = -0.0, explicit nan_count = Some(0).
        let rg1_zero_nan = Statistics::new(Some(c.neg_zero.clone()), Some(c.neg_zero.clone()))
            .with_null_count(Some(0))
            .with_nan_count(Some(0));
        // RG 2: all-NaN (+NaN, +NaN), nan_count omitted.
        let rg2_pos_nan = Statistics::new(Some(c.pos_nan.clone()), Some(c.pos_nan.clone()))
            .with_null_count(Some(0));
        // RG 3: all-NaN mixed signs (-NaN, +NaN), nan_count omitted.
        let rg3_mixed_nan = Statistics::new(Some(c.neg_nan.clone()), Some(c.pos_nan.clone()))
            .with_null_count(Some(0));
        // RG 4: all-NaN (-NaN, -NaN), explicit nan_count = Some(3).
        let rg4_neg_nan = Statistics::new(Some(c.neg_nan.clone()), Some(c.neg_nan.clone()))
            .with_null_count(Some(0))
            .with_nan_count(Some(3));
        // RG 5: contradictory mixed (-NaN, 5.0), nan_count = Some(0).
        let rg5_bad_mixed_lo = Statistics::new(Some(c.neg_nan.clone()), Some(c.five.clone()))
            .with_null_count(Some(0))
            .with_nan_count(Some(0));
        // RG 6: contradictory mixed (1.0, +NaN), nan_count = None.
        let rg6_bad_mixed_hi =
            Statistics::new(Some(c.one.clone()), Some(c.pos_nan.clone())).with_null_count(Some(0));
        // RG 7: inverted NaN bounds (+NaN, -NaN).
        let rg7_inverted_nan = Statistics::new(Some(c.pos_nan.clone()), Some(c.neg_nan.clone()))
            .with_null_count(Some(0));
        // RG 8: all-NaN (-NaN, +NaN) contradicted by nan_count = Some(0).
        let rg8_nan_bounds_zero_count =
            Statistics::new(Some(c.neg_nan.clone()), Some(c.pos_nan.clone()))
                .with_null_count(Some(0))
                .with_nan_count(Some(0));
        // RG 9: all-NaN (-NaN, +NaN) contradicted by nan_count = Some(1) < 3 non-null.
        let rg9_nan_bounds_partial_count =
            Statistics::new(Some(c.neg_nan.clone()), Some(c.pos_nan.clone()))
                .with_null_count(Some(0))
                .with_nan_count(Some(1));
        // RG 10: non-NaN (1.0, 1.0) contradicted by nan_count = Some(3) == num_values.
        let rg10_non_nan_bounds_all_nan_count =
            Statistics::new(Some(c.one.clone()), Some(c.one.clone()))
                .with_null_count(Some(0))
                .with_nan_count(Some(3));

        let meta = make_reader_metadata(
            schema,
            Some("par1"),
            Some(vec![ColumnOrder::IEEE_754_TOTAL_ORDER]),
            vec![
                single_col_rg(3, Some(rg0_unknown_nan)),
                single_col_rg(3, Some(rg1_zero_nan)),
                single_col_rg(3, Some(rg2_pos_nan)),
                single_col_rg(3, Some(rg3_mixed_nan)),
                single_col_rg(3, Some(rg4_neg_nan)),
                single_col_rg(3, Some(rg5_bad_mixed_lo)),
                single_col_rg(3, Some(rg6_bad_mixed_hi)),
                single_col_rg(3, Some(rg7_inverted_nan)),
                single_col_rg(3, Some(rg8_nan_bounds_zero_count)),
                single_col_rg(3, Some(rg9_nan_bounds_partial_count)),
                single_col_rg(3, Some(rg10_non_nan_bounds_all_nan_count)),
            ],
            SchemaOptions::default(),
        );

        let eval = |rg: usize, pred: ValuePredicate| {
            eval_single_predicate(
                &meta,
                rg,
                pred,
                false,
                false,
                StatisticsTrustPolicy::SpecCompliant,
            )
        };

        // RG 0 (min = max = -0.0, nan_count = None): NaNs may exist, so Eq/NotEq/<=
        // MUST stay Partial, while > +0.0 and == 5.0 still exclude and != 5.0 still matches.
        assert_eq!(
            eval(0, ValuePredicate::Eq(c.scalar_zero.clone())),
            PruneDecision::MayMatch,
            "{}: RG 0 Eq(+0.0)",
            c.label
        );
        assert_eq!(
            eval(0, ValuePredicate::NotEq(c.scalar_zero.clone())),
            PruneDecision::MayMatch,
            "{}: RG 0 NotEq(+0.0)",
            c.label
        );
        assert_eq!(
            eval(
                0,
                ValuePredicate::Range {
                    lower: None,
                    upper: Some((c.scalar_zero.clone(), true)),
                }
            ),
            PruneDecision::MayMatch,
            "{}: RG 0 <= +0.0",
            c.label
        );
        assert_eq!(
            eval(
                0,
                ValuePredicate::Range {
                    lower: Some((c.scalar_zero.clone(), false)),
                    upper: None,
                }
            ),
            PruneDecision::NoMatch,
            "{}: RG 0 > +0.0",
            c.label
        );
        assert_eq!(
            eval(0, ValuePredicate::Eq(c.scalar_five.clone())),
            PruneDecision::NoMatch,
            "{}: RG 0 Eq(5.0)",
            c.label
        );
        assert_eq!(
            eval(0, ValuePredicate::NotEq(c.scalar_five.clone())),
            PruneDecision::AllMatch,
            "{}: RG 0 NotEq(5.0)",
            c.label
        );

        // RG 1 (min = max = -0.0, explicit nan_count = Some(0)): -0.0 == +0.0 in SQL -> AllMatched!
        assert_eq!(
            eval(1, ValuePredicate::Eq(c.scalar_zero.clone())),
            PruneDecision::AllMatch,
            "{}: RG 1 Eq(+0.0)",
            c.label
        );
        assert_eq!(
            eval(1, ValuePredicate::NotEq(c.scalar_zero.clone())),
            PruneDecision::NoMatch,
            "{}: RG 1 NotEq(+0.0)",
            c.label
        );
        assert_eq!(
            eval(
                1,
                ValuePredicate::Range {
                    lower: Some((c.scalar_zero.clone(), false)),
                    upper: None,
                }
            ),
            PruneDecision::NoMatch,
            "{}: RG 1 > +0.0",
            c.label
        );

        // RGs 2..=4: all-NaN (+NaN..+NaN, -NaN..+NaN, -NaN..-NaN) with zero nulls.
        for rg in 2..=4 {
            assert_eq!(
                eval(rg, ValuePredicate::Eq(c.scalar_five.clone())),
                PruneDecision::NoMatch,
                "{}: RG {rg} Eq(5.0)",
                c.label
            );
            assert_eq!(
                eval(rg, ValuePredicate::NotEq(c.scalar_five.clone())),
                PruneDecision::AllMatch,
                "{}: RG {rg} NotEq(5.0)",
                c.label
            );
            assert_eq!(
                eval(rg, ValuePredicate::IsNotNull),
                PruneDecision::AllMatch,
                "{}: RG {rg} IsNotNull",
                c.label
            );
        }

        // RGs 5..=10: contradictory / inverted bounds must fall back to Partial
        // and drop converter bounds.
        let footer = meta.footer_view();
        let descr = meta.parquet_schema().column(0);
        for rg in 5..=10 {
            let chunk = footer.try_column(rg, 0).unwrap();
            let resolved = resolve_row_group_stats(
                footer.properties(),
                0,
                descr,
                &chunk,
                StatisticsTrustPolicy::SpecCompliant,
            );
            assert_eq!(resolved.min, None, "{}: RG {rg} min", c.label);
            assert_eq!(resolved.max, None, "{}: RG {rg} max", c.label);
            assert_eq!(
                resolved.converter_min, None,
                "{}: RG {rg} converter_min",
                c.label
            );
            assert_eq!(
                resolved.converter_max, None,
                "{}: RG {rg} converter_max",
                c.label
            );
            assert_eq!(resolved.nan_count, None, "{}: RG {rg} nan_count", c.label);
            assert!(
                !resolved.all_non_null_are_nan,
                "{}: RG {rg} all_non_null_are_nan",
                c.label
            );
            assert_eq!(
                eval(rg, ValuePredicate::Eq(c.scalar_one.clone())),
                PruneDecision::MayMatch,
                "{}: RG {rg} Eq(1.0)",
                c.label
            );
            assert_eq!(
                eval(rg, ValuePredicate::NotEq(c.scalar_one.clone())),
                PruneDecision::MayMatch,
                "{}: RG {rg} NotEq(1.0)",
                c.label
            );
        }
    }
}

#[test]
fn float_type_defined_and_ieee_contradictory_or_oversized_nan_counts() {
    let schema = schema_with_fields(vec![prim_field(
        "f",
        PhysicalType::DOUBLE,
        None,
        None,
        None,
        None,
    )]);
    let one = StatValue::from(1.0f64);
    let two = StatValue::from(2.0f64);
    let five = StatValue::from(5.0f64);
    let neg_nan = StatValue::from(f64::from_bits(0xfff8_0000_0000_0001));
    let pos_nan = StatValue::from(f64::from_bits(0x7ff8_0000_0000_0002));

    let all_finite = ValuePredicate::Range {
        lower: Some((ScalarValue::Float64(f64::NEG_INFINITY), true)),
        upper: Some((ScalarValue::Float64(f64::INFINITY), true)),
    };
    let eq_1 = ValuePredicate::Eq(ScalarValue::Float64(1.0));
    let ne_1 = ValuePredicate::NotEq(ScalarValue::Float64(1.0));

    // A) TYPE_DEFINED_ORDER edge cases:
    // RG 0: non-NaN bounds contradicting all_non_null_are_nan (nv=3, null=1, nan=2).
    // RG 1: non-NaN bounds with null_count=None and nan_count == num_values (3).
    // RG 2: NaN bound paired with nan_count=Some(0) -> must clear nan_count.
    // RG 3: inverted (5.0, 1.0) paired with nan_count=Some(0) -> must clear nan_count.
    // RG 4: oversized nan_count > non_null (nv=3, null=1, nan=3), no bounds.
    // RG 5: oversized nan_count > non_null (nv=3, null=1, nan=3), non-NaN bounds.
    // RG 6: oversized nan_count > num_values (nv=3, null=None, nan=4), no bounds.
    // RG 7: oversized nan_count > num_values (nv=3, null=None, nan=4), non-NaN bounds.
    let td_rgs = vec![
        single_col_rg(
            3,
            Some(
                Statistics::new(Some(one.clone()), Some(two.clone()))
                    .with_null_count(Some(1))
                    .with_nan_count(Some(2)),
            ),
        ),
        single_col_rg(
            3,
            Some(Statistics::new(Some(one.clone()), Some(two.clone())).with_nan_count(Some(3))),
        ),
        single_col_rg(
            3,
            Some(
                Statistics::new(Some(pos_nan.clone()), Some(five.clone()))
                    .with_null_count(Some(0))
                    .with_nan_count(Some(0)),
            ),
        ),
        single_col_rg(
            3,
            Some(
                Statistics::new(Some(five.clone()), Some(one.clone()))
                    .with_null_count(Some(0))
                    .with_nan_count(Some(0)),
            ),
        ),
        single_col_rg(
            3,
            Some(
                Statistics::new(None, None)
                    .with_null_count(Some(1))
                    .with_nan_count(Some(3)),
            ),
        ),
        single_col_rg(
            3,
            Some(
                Statistics::new(Some(one.clone()), Some(two.clone()))
                    .with_null_count(Some(1))
                    .with_nan_count(Some(3)),
            ),
        ),
        single_col_rg(3, Some(Statistics::new(None, None).with_nan_count(Some(4)))),
        single_col_rg(
            3,
            Some(Statistics::new(Some(one.clone()), Some(two.clone())).with_nan_count(Some(4))),
        ),
    ];
    let td_meta = make_reader_metadata(
        Arc::clone(&schema),
        Some("par1"),
        Some(vec![ColumnOrder::TYPE_DEFINED_ORDER(SortOrder::SIGNED)]),
        td_rgs,
        SchemaOptions::default(),
    );
    let td_footer = td_meta.footer_view();
    let descr = schema.column(0);
    for rg in 0..8 {
        let chunk = td_footer.try_column(rg, 0).unwrap();
        let resolved = resolve_row_group_stats(
            td_footer.properties(),
            0,
            descr,
            &chunk,
            StatisticsTrustPolicy::SpecCompliant,
        );
        assert_eq!(resolved.min, None, "TD rg {rg} min");
        assert_eq!(resolved.max, None, "TD rg {rg} max");
        assert_eq!(resolved.converter_min, None, "TD rg {rg} converter_min");
        assert_eq!(resolved.converter_max, None, "TD rg {rg} converter_max");
        assert_eq!(resolved.nan_count, None, "TD rg {rg} nan_count");
        assert!(
            !resolved.all_non_null_are_nan,
            "TD rg {rg} all_non_null_are_nan"
        );
        for (tag, pred) in [("[-inf,+inf]", &all_finite), ("eq1", &eq_1), ("ne1", &ne_1)] {
            assert_eq!(
                eval_single_predicate(
                    &td_meta,
                    rg,
                    pred.clone(),
                    false,
                    false,
                    StatisticsTrustPolicy::SpecCompliant
                ),
                PruneDecision::MayMatch,
                "TD rg {rg} {tag}"
            );
        }
    }

    // B) IEEE_754_TOTAL_ORDER oversized / null-omitted count contradictions:
    // RG 0: non-NaN (1.0, 2.0) with null_count=None, nan_count == num_values (3).
    // RG 1: all-NaN (-NaN, +NaN) with oversized nan_count > non_null (nv=3, null=1, nan=3).
    // RG 2: all-NaN (-NaN, +NaN) with oversized nan_count > num_values (nv=3, null=None, nan=4).
    // RG 3: oversized nan_count > non_null with no bounds (nv=3, null=1, nan=3).
    let ieee_rgs = vec![
        single_col_rg(
            3,
            Some(Statistics::new(Some(one.clone()), Some(two.clone())).with_nan_count(Some(3))),
        ),
        single_col_rg(
            3,
            Some(
                Statistics::new(Some(neg_nan.clone()), Some(pos_nan.clone()))
                    .with_null_count(Some(1))
                    .with_nan_count(Some(3)),
            ),
        ),
        single_col_rg(
            3,
            Some(
                Statistics::new(Some(neg_nan.clone()), Some(pos_nan.clone()))
                    .with_nan_count(Some(4)),
            ),
        ),
        single_col_rg(
            3,
            Some(
                Statistics::new(None, None)
                    .with_null_count(Some(1))
                    .with_nan_count(Some(3)),
            ),
        ),
    ];
    let ieee_meta = make_reader_metadata(
        Arc::clone(&schema),
        Some("par1"),
        Some(vec![ColumnOrder::IEEE_754_TOTAL_ORDER]),
        ieee_rgs,
        SchemaOptions::default(),
    );
    let ieee_footer = ieee_meta.footer_view();
    for rg in 0..4 {
        let chunk = ieee_footer.try_column(rg, 0).unwrap();
        let resolved = resolve_row_group_stats(
            ieee_footer.properties(),
            0,
            descr,
            &chunk,
            StatisticsTrustPolicy::SpecCompliant,
        );
        assert_eq!(resolved.min, None, "IEEE rg {rg} min");
        assert_eq!(resolved.max, None, "IEEE rg {rg} max");
        assert_eq!(resolved.converter_min, None, "IEEE rg {rg} converter_min");
        assert_eq!(resolved.converter_max, None, "IEEE rg {rg} converter_max");
        assert_eq!(resolved.nan_count, None, "IEEE rg {rg} nan_count");
        assert!(
            !resolved.all_non_null_are_nan,
            "IEEE rg {rg} all_non_null_are_nan"
        );
        for (tag, pred) in [("[-inf,+inf]", &all_finite), ("eq1", &eq_1), ("ne1", &ne_1)] {
            assert_eq!(
                eval_single_predicate(
                    &ieee_meta,
                    rg,
                    pred.clone(),
                    false,
                    false,
                    StatisticsTrustPolicy::SpecCompliant
                ),
                PruneDecision::MayMatch,
                "IEEE rg {rg} {tag}"
            );
        }
    }

    // C) Page-level resolve_page_stats with oversized nan_count > non_null / > page_value_count.
    let mut cib_with_nulls = ColumnIndexBuilder::new(PhysicalType::DOUBLE);
    cib_with_nulls.append(
        false,
        &f64::from_bits(0xfff8_0000_0000_0001).to_le_bytes(),
        &f64::from_bits(0x7ff8_0000_0000_0002).to_le_bytes(),
        Some(1),
        Some(3),
    );
    let ci_with_nulls = cib_with_nulls.build().unwrap();
    assert_eq!(ci_with_nulls.null_counts(), Some(&[1][..]));

    let mut cib_no_nulls = ColumnIndexBuilder::new(PhysicalType::DOUBLE);
    cib_no_nulls.append(
        false,
        &1.0f64.to_le_bytes(),
        &2.0f64.to_le_bytes(),
        None,
        Some(4),
    );
    let ci_no_nulls = cib_no_nulls.build().unwrap();
    assert_eq!(ci_no_nulls.null_counts(), None);

    for (label, ci) in [
        ("with-nulls", &ci_with_nulls),
        ("without-nulls", &ci_no_nulls),
    ] {
        let resolved = resolve_page_stats(ieee_footer.properties(), 0, descr, ci, 0, Some(3));
        assert_eq!(resolved.min, None, "page {label} min");
        assert_eq!(resolved.max, None, "page {label} max");
        assert_eq!(resolved.converter_min, None, "page {label} converter_min");
        assert_eq!(resolved.converter_max, None, "page {label} converter_max");
        assert_eq!(resolved.nan_count, None, "page {label} nan_count");
        assert!(
            !resolved.all_non_null_are_nan,
            "page {label} all_non_null_are_nan"
        );
    }
}

#[test]
fn float_ieee_total_order_unpaired_nan_bounds_and_statistics_converter_bits() {
    let f64_schema = schema_with_fields(vec![prim_field(
        "f",
        PhysicalType::DOUBLE,
        None,
        None,
        None,
        None,
    )]);
    let neg_nan_bits = 0xfff8_0000_0000_0015u64;
    let pos_nan_bits = 0x7ff8_0000_0000_002au64;
    let neg_nan = StatValue::from(f64::from_bits(neg_nan_bits));
    let pos_nan = StatValue::from(f64::from_bits(pos_nan_bits));

    // RG 0: (Some(+NaN), None), nan_count = None -> proves all_non_null_are_nan.
    // RG 1: (None, Some(-NaN)), nan_count = None -> proves all_non_null_are_nan.
    // RG 2: (Some(-NaN), None), nan_count = None -> stays conservative (false).
    // RG 3: (None, Some(+NaN)), nan_count = None -> stays conservative (false).
    // RG 4: (Some(-NaN), None), nan_count = Some(3) (== nv) -> proven via counts.
    // RG 5: (None, Some(+NaN)), nan_count = Some(3) (== nv) -> proven via counts.
    // RG 6: (Some(+NaN), None), nan_count = Some(0) -> contradicted, cleared.
    // RG 7: (None, Some(-NaN)), nan_count = Some(1) (< 3) -> contradicted, cleared.
    // RG 8: (Some(-NaN), None), nan_count = Some(1) (< 3) -> contradicted, cleared.
    let meta = make_reader_metadata(
        Arc::clone(&f64_schema),
        Some("par1"),
        Some(vec![ColumnOrder::IEEE_754_TOTAL_ORDER]),
        vec![
            single_col_rg(
                3,
                Some(Statistics::new(Some(pos_nan.clone()), None).with_null_count(Some(0))),
            ),
            single_col_rg(
                3,
                Some(Statistics::new(None, Some(neg_nan.clone())).with_null_count(Some(0))),
            ),
            single_col_rg(
                3,
                Some(Statistics::new(Some(neg_nan.clone()), None).with_null_count(Some(0))),
            ),
            single_col_rg(
                3,
                Some(Statistics::new(None, Some(pos_nan.clone())).with_null_count(Some(0))),
            ),
            single_col_rg(
                3,
                Some(
                    Statistics::new(Some(neg_nan.clone()), None)
                        .with_null_count(Some(0))
                        .with_nan_count(Some(3)),
                ),
            ),
            single_col_rg(
                3,
                Some(
                    Statistics::new(None, Some(pos_nan.clone()))
                        .with_null_count(Some(0))
                        .with_nan_count(Some(3)),
                ),
            ),
            single_col_rg(
                3,
                Some(
                    Statistics::new(Some(pos_nan.clone()), None)
                        .with_null_count(Some(0))
                        .with_nan_count(Some(0)),
                ),
            ),
            single_col_rg(
                3,
                Some(
                    Statistics::new(None, Some(neg_nan.clone()))
                        .with_null_count(Some(0))
                        .with_nan_count(Some(1)),
                ),
            ),
            single_col_rg(
                3,
                Some(
                    Statistics::new(Some(neg_nan.clone()), None)
                        .with_null_count(Some(0))
                        .with_nan_count(Some(1)),
                ),
            ),
        ],
        SchemaOptions::default(),
    );

    let footer = meta.footer_view();
    let descr = f64_schema.column(0);
    let eval = |rg: usize, pred: ValuePredicate| {
        eval_single_predicate(
            &meta,
            rg,
            pred,
            false,
            false,
            StatisticsTrustPolicy::SpecCompliant,
        )
    };

    for (rg, want_all_nan, want_min_bits, want_max_bits) in [
        (0, true, Some(pos_nan_bits), None),
        (1, true, None, Some(neg_nan_bits)),
        (2, false, Some(neg_nan_bits), None),
        (3, false, None, Some(pos_nan_bits)),
        (4, true, Some(neg_nan_bits), None),
        (5, true, None, Some(pos_nan_bits)),
        (6, false, None, None),
        (7, false, None, None),
        (8, false, None, None),
    ] {
        let chunk = footer.try_column(rg, 0).unwrap();
        let resolved = resolve_row_group_stats(
            footer.properties(),
            0,
            descr,
            &chunk,
            StatisticsTrustPolicy::SpecCompliant,
        );
        assert_eq!(resolved.min, None, "RG {rg} pruning min");
        assert_eq!(resolved.max, None, "RG {rg} pruning max");
        assert_eq!(
            resolved.all_non_null_are_nan, want_all_nan,
            "RG {rg} all_non_null_are_nan"
        );
        assert_eq!(
            resolved
                .converter_min
                .and_then(|v| v.as_f64())
                .map(f64::to_bits),
            want_min_bits,
            "RG {rg} converter_min bits"
        );
        assert_eq!(
            resolved
                .converter_max
                .and_then(|v| v.as_f64())
                .map(f64::to_bits),
            want_max_bits,
            "RG {rg} converter_max bits"
        );
        if want_all_nan {
            assert_eq!(
                eval(rg, ValuePredicate::Eq(ScalarValue::Float64(5.0))),
                PruneDecision::NoMatch,
                "RG {rg} Eq(5.0)"
            );
            assert_eq!(
                eval(rg, ValuePredicate::NotEq(ScalarValue::Float64(5.0))),
                PruneDecision::AllMatch,
                "RG {rg} NotEq(5.0)"
            );
        } else {
            assert_eq!(
                eval(rg, ValuePredicate::Eq(ScalarValue::Float64(5.0))),
                PruneDecision::MayMatch,
                "RG {rg} Eq(5.0)"
            );
            assert_eq!(
                eval(rg, ValuePredicate::NotEq(ScalarValue::Float64(5.0))),
                PruneDecision::MayMatch,
                "RG {rg} NotEq(5.0)"
            );
        }
        if rg >= 6 {
            assert_eq!(resolved.nan_count, None, "RG {rg} contradicted nan_count");
        }
    }

    // Verify StatisticsConverter preserves exact (-NaN, +NaN) bit patterns on
    // valid all-NaN RGs and pages (and NULL on contradictory mixed bounds)
    // across Float16, Float32, and Float64.
    let f16_neg_bits = 0xfe05u16;
    let f16_pos_bits = 0x7e0au16;
    let f16_one_bytes = par1_format::F16::from_f32(1.0).to_le_bytes().to_vec();
    let f16_schema = schema_with_fields(vec![prim_field(
        "h",
        PhysicalType::FIXED_LEN_BYTE_ARRAY,
        Some(LogicalType::Float16),
        None,
        Some(2),
        None,
    )]);
    let mut f16_cib = ColumnIndexBuilder::new(PhysicalType::FIXED_LEN_BYTE_ARRAY);
    f16_cib.append(
        false,
        &f16_neg_bits.to_le_bytes(),
        &f16_pos_bits.to_le_bytes(),
        Some(0),
        None,
    );
    f16_cib.append(
        false,
        &f16_neg_bits.to_le_bytes(),
        &f16_one_bytes,
        Some(0),
        None,
    );
    let mut f16_pi = TestPageIndex::default();
    f16_pi
        .col
        .insert((0, 0), Arc::new(f16_cib.build().unwrap()));
    let f16_meta = make_reader_metadata(
        f16_schema,
        Some("par1"),
        Some(vec![ColumnOrder::IEEE_754_TOTAL_ORDER]),
        vec![
            single_col_rg(
                2,
                Some(
                    Statistics::new(
                        Some(StatValue::from(f16_neg_bits.to_le_bytes().to_vec())),
                        Some(StatValue::from(f16_pos_bits.to_le_bytes().to_vec())),
                    )
                    .with_null_count(Some(0)),
                ),
            ),
            single_col_rg(
                2,
                Some(
                    Statistics::new(
                        Some(StatValue::from(f16_neg_bits.to_le_bytes().to_vec())),
                        Some(StatValue::from(f16_one_bytes)),
                    )
                    .with_null_count(Some(0)),
                ),
            ),
        ],
        SchemaOptions::default(),
    )
    .with_page_index(Arc::new(f16_pi));
    let f16_conv = StatisticsConverter::try_new(&f16_meta, 0).unwrap();
    assert_eq!(
        stat_lanes!(f16_conv.row_group_mins(&[0, 1]).unwrap(), UInt16),
        vec![Some(f16_neg_bits), None]
    );
    assert_eq!(
        stat_lanes!(f16_conv.row_group_maxes(&[0, 1]).unwrap(), UInt16),
        vec![Some(f16_pos_bits), None]
    );
    assert_eq!(
        stat_lanes!(f16_conv.page_mins(0).unwrap().unwrap(), UInt16),
        vec![Some(f16_neg_bits), None]
    );
    assert_eq!(
        stat_lanes!(f16_conv.page_maxes(0).unwrap().unwrap(), UInt16),
        vec![Some(f16_pos_bits), None]
    );

    let f32_neg_bits = 0xffc0_0011u32;
    let f32_pos_bits = 0x7fc0_0022u32;
    let f32_schema = schema_with_fields(vec![prim_field(
        "f32",
        PhysicalType::FLOAT,
        None,
        None,
        None,
        None,
    )]);
    let mut f32_cib = ColumnIndexBuilder::new(PhysicalType::FLOAT);
    f32_cib.append(
        false,
        &f32_neg_bits.to_le_bytes(),
        &f32_pos_bits.to_le_bytes(),
        Some(0),
        None,
    );
    f32_cib.append(
        false,
        &1.0f32.to_le_bytes(),
        &f32_pos_bits.to_le_bytes(),
        Some(0),
        None,
    );
    let mut f32_pi = TestPageIndex::default();
    f32_pi
        .col
        .insert((0, 0), Arc::new(f32_cib.build().unwrap()));
    let f32_meta = make_reader_metadata(
        f32_schema,
        Some("par1"),
        Some(vec![ColumnOrder::IEEE_754_TOTAL_ORDER]),
        vec![
            single_col_rg(
                2,
                Some(
                    Statistics::new(
                        Some(StatValue::from(f32::from_bits(f32_neg_bits))),
                        Some(StatValue::from(f32::from_bits(f32_pos_bits))),
                    )
                    .with_null_count(Some(0)),
                ),
            ),
            single_col_rg(
                2,
                Some(
                    Statistics::new(
                        Some(StatValue::from(1.0f32)),
                        Some(StatValue::from(f32::from_bits(f32_pos_bits))),
                    )
                    .with_null_count(Some(0)),
                ),
            ),
        ],
        SchemaOptions::default(),
    )
    .with_page_index(Arc::new(f32_pi));
    let f32_conv = StatisticsConverter::try_new(&f32_meta, 0).unwrap();
    let f32_bits = |col: par1_ir::IrColumn| {
        stat_lanes!(col, Float32)
            .into_iter()
            .map(|v| v.map(f32::to_bits))
            .collect::<Vec<_>>()
    };
    assert_eq!(
        f32_bits(f32_conv.row_group_mins(&[0, 1]).unwrap()),
        vec![Some(f32_neg_bits), None]
    );
    assert_eq!(
        f32_bits(f32_conv.row_group_maxes(&[0, 1]).unwrap()),
        vec![Some(f32_pos_bits), None]
    );
    assert_eq!(
        f32_bits(f32_conv.page_mins(0).unwrap().unwrap()),
        vec![Some(f32_neg_bits), None]
    );
    assert_eq!(
        f32_bits(f32_conv.page_maxes(0).unwrap().unwrap()),
        vec![Some(f32_pos_bits), None]
    );

    let mut f64_cib = ColumnIndexBuilder::new(PhysicalType::DOUBLE);
    f64_cib.append(
        false,
        &neg_nan_bits.to_le_bytes(),
        &pos_nan_bits.to_le_bytes(),
        Some(0),
        None,
    );
    f64_cib.append(
        false,
        &neg_nan_bits.to_le_bytes(),
        &1.0f64.to_le_bytes(),
        Some(0),
        None,
    );
    let mut f64_pi = TestPageIndex::default();
    f64_pi
        .col
        .insert((0, 0), Arc::new(f64_cib.build().unwrap()));
    let f64_conv_meta = make_reader_metadata(
        f64_schema,
        Some("par1"),
        Some(vec![ColumnOrder::IEEE_754_TOTAL_ORDER]),
        vec![
            single_col_rg(
                2,
                Some(Statistics::new(Some(neg_nan), Some(pos_nan)).with_null_count(Some(0))),
            ),
            single_col_rg(
                2,
                Some(
                    Statistics::new(
                        Some(StatValue::from(f64::from_bits(neg_nan_bits))),
                        Some(StatValue::from(1.0f64)),
                    )
                    .with_null_count(Some(0)),
                ),
            ),
        ],
        SchemaOptions::default(),
    )
    .with_page_index(Arc::new(f64_pi));
    let f64_conv = StatisticsConverter::try_new(&f64_conv_meta, 0).unwrap();
    let f64_bits = |col: par1_ir::IrColumn| {
        stat_lanes!(col, Float64)
            .into_iter()
            .map(|v| v.map(f64::to_bits))
            .collect::<Vec<_>>()
    };
    assert_eq!(
        f64_bits(f64_conv.row_group_mins(&[0, 1]).unwrap()),
        vec![Some(neg_nan_bits), None]
    );
    assert_eq!(
        f64_bits(f64_conv.row_group_maxes(&[0, 1]).unwrap()),
        vec![Some(pos_nan_bits), None]
    );
    assert_eq!(
        f64_bits(f64_conv.page_mins(0).unwrap().unwrap()),
        vec![Some(neg_nan_bits), None]
    );
    assert_eq!(
        f64_bits(f64_conv.page_maxes(0).unwrap().unwrap()),
        vec![Some(pos_nan_bits), None]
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
            ValuePredicate::IsNotNull,
            false,
            false,
            StatisticsTrustPolicy::SpecCompliant
        ),
        PruneDecision::MayMatch
    );
    assert_eq!(
        eval_single_predicate(
            &meta,
            2,
            ValuePredicate::Eq(ScalarValue::Float32(5.0)),
            false,
            false,
            StatisticsTrustPolicy::SpecCompliant
        ),
        PruneDecision::NoMatch
    );
    assert_eq!(
        eval_single_predicate(
            &meta,
            2,
            ValuePredicate::NotEq(ScalarValue::Float32(5.0)),
            false,
            false,
            StatisticsTrustPolicy::SpecCompliant
        ),
        PruneDecision::MayMatch
    );
    assert_eq!(
        eval_single_predicate(
            &meta,
            2,
            ValuePredicate::NotEq(ScalarValue::Float32(5.0)),
            true,
            false,
            StatisticsTrustPolicy::SpecCompliant
        ),
        PruneDecision::AllMatch
    );

    // [NaN, NaN] + IsNotNull -> AllMatched; Eq(5.0) -> AllExcluded; NotEq(5.0) -> AllMatched.
    assert_eq!(
        eval_single_predicate(
            &meta,
            3,
            ValuePredicate::IsNotNull,
            false,
            false,
            StatisticsTrustPolicy::SpecCompliant
        ),
        PruneDecision::AllMatch
    );
    assert_eq!(
        eval_single_predicate(
            &meta,
            3,
            ValuePredicate::Eq(ScalarValue::Float32(5.0)),
            false,
            false,
            StatisticsTrustPolicy::SpecCompliant
        ),
        PruneDecision::NoMatch
    );
    assert_eq!(
        eval_single_predicate(
            &meta,
            3,
            ValuePredicate::NotEq(ScalarValue::Float32(5.0)),
            false,
            false,
            StatisticsTrustPolicy::SpecCompliant
        ),
        PruneDecision::AllMatch
    );
}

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
    let orders = FileProperties::column_orders_for(&schema);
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
            ValuePredicate::Range {
                lower: Some((ScalarValue::Int32(10), false)),
                upper: Some((ScalarValue::Int32(20), true)),
            },
            false,
            false,
            StatisticsTrustPolicy::SpecCompliant,
        ),
        PruneDecision::MayMatch
    );

    // [10, 20] with min == 10, max == 20, null_count == 0 -> AllMatched.
    assert_eq!(
        eval_single_predicate(
            &meta,
            0,
            ValuePredicate::Range {
                lower: Some((ScalarValue::Int32(10), true)),
                upper: Some((ScalarValue::Int32(20), true)),
            },
            false,
            false,
            StatisticsTrustPolicy::SpecCompliant,
        ),
        PruneDecision::AllMatch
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
    let orders = FileProperties::column_orders_for(&schema);
    // Invalid byte [F1] sits between F0 90 80 80 (U+10000) and F2 80 80 80,
    // and replaces to U+FFFD (< U+10000).
    let stats = Statistics::new(
        Some(StatValue::new(&[0xF0, 0x90, 0x80, 0x80])),
        Some(StatValue::new(&[0xF2, 0x80, 0x80, 0x80])),
    )
    .with_null_count(Some(0));

    let opts = SchemaOptions::new().with_utf8_mode(Utf8Mode::Replace);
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
            ValuePredicate::Range {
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
        PruneDecision::MayMatch
    );

    // Eq("abc") contains no U+FFFD and lies outside [F0..., F2...] -> AllExcluded.
    assert_eq!(
        eval_single_predicate(
            &meta,
            0,
            ValuePredicate::Eq(ScalarValue::Bytes(Bytes::from_static(b"abc"))),
            false,
            true,
            StatisticsTrustPolicy::SpecCompliant,
        ),
        PruneDecision::NoMatch
    );

    // Eq("\u{FFFD}") must NOT exclude (an invalid byte could replace to U+FFFD).
    assert_eq!(
        eval_single_predicate(
            &meta,
            0,
            ValuePredicate::Eq(ScalarValue::Bytes(Bytes::from(
                "\u{FFFD}".as_bytes().to_vec()
            ))),
            false,
            true,
            StatisticsTrustPolicy::SpecCompliant,
        ),
        PruneDecision::MayMatch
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
    let orders = FileProperties::column_orders_for(&schema);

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

    let pred = ValuePredicate::Eq(ScalarValue::Int64(-1));
    assert_eq!(
        eval_single_predicate(
            &meta,
            0,
            pred.clone(),
            true,
            false,
            StatisticsTrustPolicy::SpecCompliant
        ),
        PruneDecision::NoMatch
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
        PruneDecision::MayMatch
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
        PruneDecision::AllMatch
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
    let f16_orders = FileProperties::column_orders_for(&f16_schema);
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
            ValuePredicate::Eq(ScalarValue::Float32(1.0001)),
            false,
            false,
            StatisticsTrustPolicy::SpecCompliant,
        ),
        PruneDecision::NoMatch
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
    let int_orders = FileProperties::column_orders_for(&int_schema);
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
            ValuePredicate::Eq(ScalarValue::Int32(0)),
            false,
            false,
            StatisticsTrustPolicy::SpecCompliant,
        ),
        PruneDecision::MayMatch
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
    let orders = FileProperties::column_orders_for(&schema);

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

    let foo = ValuePredicate::StartsWith(Bytes::from_static(b"foo"));
    assert_eq!(
        eval_single_predicate(
            &meta,
            0,
            foo.clone(),
            false,
            false,
            StatisticsTrustPolicy::SpecCompliant
        ),
        PruneDecision::NoMatch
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
        PruneDecision::NoMatch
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
        PruneDecision::AllMatch
    );

    let ff = ValuePredicate::StartsWith(Bytes::from_static(b"\xff\xff"));
    assert_eq!(
        eval_single_predicate(
            &meta,
            0,
            ff.clone(),
            false,
            false,
            StatisticsTrustPolicy::SpecCompliant
        ),
        PruneDecision::NoMatch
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
        PruneDecision::AllMatch
    );
}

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
    let orders = FileProperties::column_orders_for(&schema);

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

    let mut rg0 = RowGroupMetadata::from_columns([
        chunk_with_stats(10, Some(s0)),
        chunk_with_stats(10, Some(d0)),
    ]);
    rg0.set_num_rows(10);
    let mut rg1 = RowGroupMetadata::from_columns([
        chunk_with_stats(8, Some(s1)),
        chunk_with_stats(8, Some(d1)),
    ]);
    rg1.set_num_rows(8);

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
        par1_ir::schema::IrType::Dict { .. }
    ));
    assert!(dict_conv.row_group_mins(&[5]).is_err());
    assert!(dict_conv.page_mins(5).is_err());
    assert!(dict_conv.page_mins(0).unwrap().is_none());
    assert!(dict_conv.page_row_counts(0).unwrap().is_none());

    // Dictionary unwrapping to Utf8.
    let mins = dict_conv.row_group_mins(&[1, 0]).unwrap();
    assert!(matches!(mins.data(), IrData::Utf8(_)));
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
        stat_lanes!(d_mins, Date64),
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
    let parquet = meta_with_pi.footer();
    let ci = meta_with_pi
        .page_index()
        .unwrap()
        .column_index(0, 0)
        .unwrap();
    let p1 = resolve_page_stats(
        parquet.properties(),
        0,
        meta_with_pi.parquet_schema().column(0),
        &ci,
        1,
        Some(4),
    );
    assert!(p1.all_null);
    assert!(p1.min.is_none());
}

#[test]
fn eval_row_group_stats_all_matched_and_opaque_dynamic_gating() {
    let schema = schema_with_fields(vec![
        prim_field("a", PhysicalType::INT32, None, None, None, None),
        prim_field("b", PhysicalType::INT32, None, None, None, None),
    ]);
    let orders = FileProperties::column_orders_for(&schema);

    let mut rg = RowGroupMetadata::from_columns([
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
    ]);
    rg.set_num_rows(10);
    let meta = make_reader_metadata(
        schema,
        Some("par1"),
        Some(orders),
        vec![rg],
        SchemaOptions::default(),
    );
    let parquet = meta.footer_view();

    // 1) All static filters AllMatched -> StatsPruneDecision::AllMatched.
    let all_match_filters = vec![
        ScanFilter::expr(ColumnPredicate::new(
            ColumnSelector::Name("a".to_owned()),
            ValuePredicate::Range {
                lower: Some((ScalarValue::Int32(0), true)),
                upper: Some((ScalarValue::Int32(30), true)),
            },
        )),
        ScanFilter::expr(ColumnPredicate::new(
            ColumnSelector::Name("b".to_owned()),
            ValuePredicate::Range {
                lower: Some((ScalarValue::Int32(50), true)),
                upper: None,
            },
        )),
    ];
    let mut rg_chunks = crate::file::footer::RowGroupChunkCache::new();
    let compiled = compile_for_meta(&meta, &all_match_filters, false);
    let eval = prune_row_group(
        parquet,
        0,
        &mut rg_chunks,
        &compiled,
        StatisticsTrustPolicy::SpecCompliant,
    )
    .unwrap();
    assert_eq!(eval.outcome, StatsPruneDecision::AllMatched);
    assert_eq!(eval.matched_filters, vec![true, true]);

    // 2) Mixed AllMatched + Partial -> Partial with per-filter matched mask.
    let mixed_filters = vec![
        all_match_filters[0].clone(),
        ScanFilter::expr(ColumnPredicate::new(
            ColumnSelector::Name("b".to_owned()),
            ValuePredicate::Eq(ScalarValue::Int32(150)),
        )),
    ];
    let compiled_mixed = compile_for_meta(&meta, &mixed_filters, false);
    let eval_mixed = prune_row_group(
        parquet,
        0,
        &mut rg_chunks,
        &compiled_mixed,
        StatisticsTrustPolicy::SpecCompliant,
    )
    .unwrap();
    assert_eq!(eval_mixed.outcome, StatsPruneDecision::Partial);
    assert_eq!(eval_mixed.matched_filters, vec![true, false]);

    // 3) DynamicColumn blocks AllMatched even when its snapshot matches,
    //    but excludes the row group when its snapshot proves AllExcluded.
    let dyn_source = TestDynamicFilter::new();
    dyn_source.update(ValuePredicate::Range {
        lower: Some((ScalarValue::Int32(0), true)),
        upper: Some((ScalarValue::Int32(30), true)),
    });
    let dyn_filters = vec![
        all_match_filters[0].clone(),
        ScanFilter::dynamic(ColumnSelector::Name("a".to_owned()), dyn_source.clone()),
    ];
    let compiled_dyn = compile_for_meta(&meta, &dyn_filters, false);
    let eval_dyn = prune_row_group(
        parquet,
        0,
        &mut rg_chunks,
        &compiled_dyn,
        StatisticsTrustPolicy::SpecCompliant,
    )
    .unwrap();
    assert_eq!(eval_dyn.outcome, StatsPruneDecision::Partial);
    assert_eq!(eval_dyn.matched_filters, vec![true, false]);

    // Tighten dynamic filter past RG max -> Excluded.
    dyn_source.update(ValuePredicate::Range {
        lower: Some((ScalarValue::Int32(100), true)),
        upper: None,
    });
    let eval_dyn_excluded = prune_row_group(
        parquet,
        0,
        &mut rg_chunks,
        &compiled_dyn,
        StatisticsTrustPolicy::SpecCompliant,
    )
    .unwrap();
    assert_eq!(
        eval_dyn_excluded.outcome,
        StatsPruneDecision::DynamicExcluded
    );

    // 4) Opaque Batch filter blocks AllMatched.
    let opaque_filters = vec![
        all_match_filters[0].clone(),
        ScanFilter::Batch {
            columns: Columns::names(["b"]),
            filter: Arc::new(|batch: &par1_ir::IrBatch| {
                let mut mask = par1_ir::bitmap::BitBuilder::new(batch.num_rows());
                mask.append_n(batch.num_rows(), true);
                Ok(mask.finish_bit_buf())
            }),
        },
    ];
    let compiled_opaque = compile_for_meta(&meta, &opaque_filters, false);
    let eval_opaque = prune_row_group(
        parquet,
        0,
        &mut rg_chunks,
        &compiled_opaque,
        StatisticsTrustPolicy::SpecCompliant,
    )
    .unwrap();
    assert_eq!(eval_opaque.outcome, StatsPruneDecision::Partial);
    assert_eq!(eval_opaque.matched_filters, vec![true, false]);

    // 5) Merged contradictory same-leaf filters (`a >= 25 AND a <= 15`) -> Excluded.
    let contradictory = vec![
        ScanFilter::expr(ColumnPredicate::new(
            ColumnSelector::Name("a".to_owned()),
            ValuePredicate::Range {
                lower: Some((ScalarValue::Int32(25), true)),
                upper: None,
            },
        )),
        ScanFilter::expr(ColumnPredicate::new(
            ColumnSelector::Name("a".to_owned()),
            ValuePredicate::Range {
                lower: None,
                upper: Some((ScalarValue::Int32(15), true)),
            },
        )),
    ];
    let compiled_contradictory = compile_for_meta(&meta, &contradictory, false);
    let eval_contradictory = prune_row_group(
        parquet,
        0,
        &mut rg_chunks,
        &compiled_contradictory,
        StatisticsTrustPolicy::SpecCompliant,
    )
    .unwrap();
    assert_eq!(eval_contradictory.outcome, StatsPruneDecision::Excluded);
}

fn chunk_with_range(
    num_values: i64,
    data_offset: i64,
    compressed_size: i64,
    stats: Option<Statistics>,
) -> ColumnChunkMetadata {
    let mut c = ColumnChunkMetadata::default();
    c.set_num_values(num_values);
    c.set_data_page_offset(data_offset);
    c.set_total_compressed_size(compressed_size);
    c.set_statistics(stats);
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
    let orders = FileProperties::column_orders_for(&schema);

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

    let mut rg = RowGroupMetadata::from_columns([chunk_with_range(20, 100, 250, None)]);
    rg.set_num_rows(20);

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
    let f_null_allowed: Vec<ScanFilter> = vec![
        ColumnPredicate::new(
            ColumnSelector::Name("x".into()),
            ValuePredicate::Eq(ScalarValue::Int32(50)),
        )
        .or_null()
        .into(),
    ];
    let compiled = compile_for_meta(&meta, &f_null_allowed, false);
    let res = super::page_index::prune_pages_attached(&meta, 0, &compiled, &[false], None, false);
    assert_eq!(
        res,
        super::page_index::PagePruneDecision::Selection {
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
    let res2 =
        super::page_index::prune_pages_attached(&meta_no_nc, 0, &compiled, &[false], None, false);
    assert_eq!(
        res2,
        super::page_index::PagePruneDecision::Selection {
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
    pi.off.insert((0, 0), Arc::clone(&oi));
    let pi: Arc<dyn PageIndexProvider> = Arc::new(pi);

    let mut rg = RowGroupMetadata::from_columns([chunk_with_range(8, 100, 150, None)]);
    rg.set_num_rows(8);

    // Under TYPE_DEFINED_ORDER (no per-page nan_count): NotEq(5.0) MUST NOT prune page 0!
    let td_meta = make_reader_metadata(
        Arc::clone(&f_schema),
        Some("par1"),
        Some(vec![ColumnOrder::TYPE_DEFINED_ORDER(SortOrder::SIGNED)]),
        vec![rg.clone()],
        SchemaOptions::default(),
    )
    .with_page_index(Arc::clone(&pi));
    let not_eq_5 = vec![ScanFilter::expr(ColumnPredicate::new(
        ColumnSelector::Name("f".into()),
        ValuePredicate::NotEq(ScalarValue::Float32(5.0)),
    ))];
    let compiled_td = compile_for_meta(&td_meta, &not_eq_5, false);
    assert_eq!(
        super::page_index::prune_pages_attached(&td_meta, 0, &compiled_td, &[false], None, false),
        super::page_index::PagePruneDecision::Selection {
            selection: crate::selection::RowSelection::all(8),
            pages_skipped: 0,
        }
    );

    // Under IEEE_754_TOTAL_ORDER with omitted per-page `nan_counts`:
    // 1) Non-NaN [5.0, 5.0] does NOT prove 0 NaNs (writers exclude NaN from min/max)
    //    -> NotEq(5.0) MUST NOT prune page 0!
    // 2) -0.0-only page 1 + Eq(+0.0) MUST NOT prune page 1 (prunes page 0 only)!
    let ieee_meta_no_nans = make_reader_metadata(
        Arc::clone(&f_schema),
        Some("par1"),
        Some(vec![ColumnOrder::IEEE_754_TOTAL_ORDER]),
        vec![rg.clone()],
        SchemaOptions::default(),
    )
    .with_page_index(pi);
    let compiled_ieee_neq = compile_for_meta(&ieee_meta_no_nans, &not_eq_5, false);
    assert_eq!(
        super::page_index::prune_pages_attached(
            &ieee_meta_no_nans,
            0,
            &compiled_ieee_neq,
            &[false],
            None,
            false
        ),
        super::page_index::PagePruneDecision::Selection {
            selection: crate::selection::RowSelection::all(8),
            pages_skipped: 0,
        }
    );
    let eq_pos_zero = vec![ScanFilter::expr(ColumnPredicate::new(
        ColumnSelector::Name("f".into()),
        ValuePredicate::Eq(ScalarValue::Float32(0.0)),
    ))];
    let compiled_ieee_eq = compile_for_meta(&ieee_meta_no_nans, &eq_pos_zero, false);
    assert_eq!(
        super::page_index::prune_pages_attached(
            &ieee_meta_no_nans,
            0,
            &compiled_ieee_eq,
            &[false],
            None,
            false
        ),
        super::page_index::PagePruneDecision::Selection {
            selection: crate::selection::RowSelection::from_ranges(8, std::iter::once(4..8)),
            pages_skipped: 1,
        }
    );

    // Under IEEE_754_TOTAL_ORDER with explicit `nan_counts = Some([0, 0])`:
    // NotEq(5.0) DOES prune page 0 (keeping page 1).
    let mut cib_zero_nans = ColumnIndexBuilder::new(PhysicalType::FLOAT);
    cib_zero_nans.append(
        false,
        &5.0f32.to_le_bytes(),
        &5.0f32.to_le_bytes(),
        Some(0),
        Some(0),
    );
    cib_zero_nans.append(
        false,
        &(-0.0f32).to_le_bytes(),
        &(-0.0f32).to_le_bytes(),
        Some(0),
        Some(0),
    );
    let mut pi_zero_nans = TestPageIndex::default();
    pi_zero_nans
        .col
        .insert((0, 0), Arc::new(cib_zero_nans.build().unwrap()));
    pi_zero_nans.off.insert((0, 0), oi);
    let ieee_meta_zero_nans = make_reader_metadata(
        f_schema,
        Some("par1"),
        Some(vec![ColumnOrder::IEEE_754_TOTAL_ORDER]),
        vec![rg],
        SchemaOptions::default(),
    )
    .with_page_index(Arc::new(pi_zero_nans));
    let compiled_ieee_zero_neq = compile_for_meta(&ieee_meta_zero_nans, &not_eq_5, false);
    assert_eq!(
        super::page_index::prune_pages_attached(
            &ieee_meta_zero_nans,
            0,
            &compiled_ieee_zero_neq,
            &[false],
            None,
            false
        ),
        super::page_index::PagePruneDecision::Selection {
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
    let s_orders = FileProperties::column_orders_for(&s_schema);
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
    let mut rg_s = RowGroupMetadata::from_columns([chunk_with_range(3, 100, 60, None)]);
    rg_s.set_num_rows(3);
    let s_meta = make_reader_metadata(
        s_schema,
        Some("par1"),
        Some(s_orders),
        vec![rg_s],
        SchemaOptions::new().with_utf8_mode(Utf8Mode::Replace),
    )
    .with_page_index(Arc::new(pi_s));
    let lt_u10000 = vec![ScanFilter::expr(ColumnPredicate::new(
        ColumnSelector::Name("s".into()),
        ValuePredicate::Range {
            lower: None,
            upper: Some((
                ScalarValue::Bytes(Bytes::from("\u{10000}".as_bytes().to_vec())),
                false,
            )),
        },
    ))];
    let compiled_s = compile_for_meta(&s_meta, &lt_u10000, true);
    assert_eq!(
        super::page_index::prune_pages_attached(&s_meta, 0, &compiled_s, &[false], None, false),
        super::page_index::PagePruneDecision::Selection {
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
    let two_orders = FileProperties::column_orders_for(&two_schema);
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
    let bad_oi_b = OffsetIndex::new(
        vec![
            par1_format::metadata::PageLocation::new(200, 40, 0),
            par1_format::metadata::PageLocation::new(240, 40, 0), // invalid 0-row continuation
        ],
        None,
    );

    let mut pi_two = TestPageIndex::default();
    pi_two.col.insert((0, 0), Arc::new(cib_a.build().unwrap()));
    pi_two.off.insert((0, 0), Arc::new(oib_a.build()));
    pi_two.col.insert((0, 1), Arc::new(cib_b.build().unwrap()));
    pi_two.off.insert((0, 1), Arc::new(bad_oi_b));

    let mut rg_two = RowGroupMetadata::from_columns([
        chunk_with_range(10, 100, 100, None),
        chunk_with_range(10, 200, 100, None),
    ]);
    rg_two.set_num_rows(10);
    let two_meta = make_reader_metadata(
        two_schema,
        Some("par1"),
        Some(two_orders),
        vec![rg_two],
        SchemaOptions::default(),
    )
    .with_page_index(Arc::new(pi_two));

    let filters_two = vec![
        ScanFilter::expr(ColumnPredicate::new(
            ColumnSelector::Name("a".into()),
            ValuePredicate::Eq(ScalarValue::Int32(15)),
        )),
        ScanFilter::expr(ColumnPredicate::new(
            ColumnSelector::Name("b".into()),
            ValuePredicate::Eq(ScalarValue::Int32(999)),
        )),
    ];
    let compiled_two = compile_for_meta(&two_meta, &filters_two, false);
    assert_eq!(
        super::page_index::prune_pages_attached(
            &two_meta,
            0,
            &compiled_two,
            &[false, false],
            None,
            false
        ),
        super::page_index::PagePruneDecision::Selection {
            selection: crate::selection::RowSelection::from_ranges(10, std::iter::once(5..10)),
            pages_skipped: 1,
        }
    );
}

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
        super::check_bloom_filter(&f_bool, &ScalarValue::Bool(true), schema.column(8))
            .map_err(par1_format::errors::ParquetError::into_kind),
        Err(par1_format::errors::ParquetErrorKind::InvalidInput(_))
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
    let orders = FileProperties::column_orders_for(&schema);

    let mut sbbf_x = Sbbf::new_with_ndv_fpp(100, 0.001).unwrap();
    sbbf_x.insert_hash(hash_bytes(&2i32.to_le_bytes()));
    let empty_sbbf = Sbbf::new_with_ndv_fpp(100, 0.001).unwrap();

    let mut rg0 = RowGroupMetadata::default();
    rg0.set_num_rows(10);
    let mut c0 = chunk_with_stats(
        10,
        Some(Statistics::new(None, None).with_null_count(Some(0))),
    );
    c0.set_bloom_filter_offset(Some(64));
    let mut c1 = chunk_with_stats(
        10,
        Some(Statistics::new(None, None).with_null_count(Some(0))),
    );
    c1.set_bloom_filter_offset(Some(128));
    let mut c2 = chunk_with_stats(
        10,
        Some(Statistics::new(None, None).with_null_count(Some(0))),
    );
    c2.set_bloom_filter_offset(Some(192));
    let mut c3 = chunk_with_stats(
        10,
        Some(Statistics::new(None, None).with_null_count(Some(0))),
    );
    c3.set_bloom_filter_offset(Some(256));
    rg0.set_columns([c0, c1, c2, c3]);

    let mut rg1 = rg0.clone();
    rg1.column_mut(0)
        .set_statistics(Some(Statistics::new(None, None).with_null_count(Some(1))));

    let meta = make_reader_metadata(
        Arc::clone(&schema),
        Some("par1"),
        Some(orders),
        vec![rg0, rg1],
        SchemaOptions::default(),
    );
    let parquet = meta.footer_view();

    let mut by_leaf = HashMap::new();
    by_leaf.insert(0, sbbf_x);
    by_leaf.insert(1, empty_sbbf.clone());
    by_leaf.insert(2, empty_sbbf.clone());
    by_leaf.insert(3, empty_sbbf);

    // 1) IN(1, 2) with 1 miss and 2 hit -> MUST NOT prune (Keep)!
    let in_partial = compile_for_meta(
        &meta,
        &[ScanFilter::expr(ColumnPredicate::new(
            ColumnSelector::Name("x".into()),
            ValuePredicate::In(Arc::from([ScalarValue::Int32(1), ScalarValue::Int32(2)])),
        ))],
        false,
    );
    let mut rg_chunks = crate::file::footer::RowGroupChunkCache::new();
    assert_eq!(
        super::row_group::bloom_probe_targets(
            parquet,
            0,
            &mut rg_chunks,
            &in_partial,
            &[false],
            StatisticsTrustPolicy::SpecCompliant,
        )
        .unwrap(),
        vec![0]
    );
    assert_eq!(
        super::row_group::probe_bloom(
            parquet,
            0,
            &mut rg_chunks,
            &in_partial,
            &[false],
            &by_leaf,
            StatisticsTrustPolicy::SpecCompliant,
        )
        .unwrap(),
        super::row_group::BloomPruneDecision::Keep
    );

    // 2) IN(1, 99) with ALL missing -> Excluded!
    let in_all_miss = compile_for_meta(
        &meta,
        &[ScanFilter::expr(ColumnPredicate::new(
            ColumnSelector::Name("x".into()),
            ValuePredicate::In(Arc::from([ScalarValue::Int32(1), ScalarValue::Int32(99)])),
        ))],
        false,
    );
    assert_eq!(
        super::row_group::probe_bloom(
            parquet,
            0,
            &mut rg_chunks,
            &in_all_miss,
            &[false],
            &by_leaf,
            StatisticsTrustPolicy::SpecCompliant,
        )
        .unwrap(),
        super::row_group::BloomPruneDecision::Excluded
    );
    // Skipped (AllMatched) filter neither requests a Bloom probe nor excludes.
    assert!(
        super::row_group::bloom_probe_targets(
            parquet,
            0,
            &mut rg_chunks,
            &in_all_miss,
            &[true],
            StatisticsTrustPolicy::SpecCompliant,
        )
        .unwrap()
        .is_empty()
    );
    assert_eq!(
        super::row_group::probe_bloom(
            parquet,
            0,
            &mut rg_chunks,
            &in_all_miss,
            &[true],
            &by_leaf,
            StatisticsTrustPolicy::SpecCompliant,
        )
        .unwrap(),
        super::row_group::BloomPruneDecision::Keep
    );

    // 3) null_allowed = true: excluded on RG 0 (null_count == Some(0)), kept on RG 1 (null_count == Some(1)).
    let eq_null_allowed = compile_for_meta(
        &meta,
        &[ColumnPredicate::new(
            ColumnSelector::Name("x".into()),
            ValuePredicate::Eq(ScalarValue::Int32(99)),
        )
        .or_null()
        .into()],
        false,
    );
    assert_eq!(
        super::row_group::probe_bloom(
            parquet,
            0,
            &mut rg_chunks,
            &eq_null_allowed,
            &[false],
            &by_leaf,
            StatisticsTrustPolicy::SpecCompliant,
        )
        .unwrap(),
        super::row_group::BloomPruneDecision::Excluded
    );
    assert!(
        super::row_group::bloom_probe_targets(
            parquet,
            1,
            &mut rg_chunks,
            &eq_null_allowed,
            &[false],
            StatisticsTrustPolicy::SpecCompliant,
        )
        .unwrap()
        .is_empty()
    );
    assert_eq!(
        super::row_group::probe_bloom(
            parquet,
            1,
            &mut rg_chunks,
            &eq_null_allowed,
            &[false],
            &by_leaf,
            StatisticsTrustPolicy::SpecCompliant,
        )
        .unwrap(),
        super::row_group::BloomPruneDecision::Keep
    );

    // 4) Excluded types (UINT_8 without min/max domain proof, variable BYTE_ARRAY DECIMAL, BOOLEAN) -> NEVER probed or excluded!
    let excluded_filters = compile_for_meta(
        &meta,
        &[
            ScanFilter::expr(ColumnPredicate::new(
                ColumnSelector::Name("u8".into()),
                ValuePredicate::Eq(ScalarValue::Int32(5)),
            )),
            ScanFilter::expr(ColumnPredicate::new(
                ColumnSelector::Name("dec_ba".into()),
                ValuePredicate::Eq(ScalarValue::Int128(50)),
            )),
            ScanFilter::expr(ColumnPredicate::new(
                ColumnSelector::Name("flag".into()),
                ValuePredicate::Eq(ScalarValue::Bool(true)),
            )),
        ],
        false,
    );
    assert!(
        super::row_group::bloom_probe_targets(
            parquet,
            0,
            &mut rg_chunks,
            &excluded_filters,
            &[false, false, false],
            StatisticsTrustPolicy::SpecCompliant,
        )
        .unwrap()
        .is_empty()
    );
    assert_eq!(
        super::row_group::probe_bloom(
            parquet,
            0,
            &mut rg_chunks,
            &excluded_filters,
            &[false, false, false],
            &by_leaf,
            StatisticsTrustPolicy::SpecCompliant,
        )
        .unwrap(),
        super::row_group::BloomPruneDecision::Keep
    );

    // 5) IN list larger than 100 entries is skipped by Bloom probing.
    let large_in: Arc<[ScalarValue]> = (1000..1101).map(ScalarValue::Int32).collect();
    let large_in_compiled = compile_for_meta(
        &meta,
        &[ScanFilter::expr(ColumnPredicate::new(
            ColumnSelector::Name("x".into()),
            ValuePredicate::In(large_in),
        ))],
        false,
    );
    assert!(
        super::row_group::bloom_probe_targets(
            parquet,
            0,
            &mut rg_chunks,
            &large_in_compiled,
            &[false],
            StatisticsTrustPolicy::SpecCompliant,
        )
        .unwrap()
        .is_empty()
    );
    assert_eq!(
        super::row_group::probe_bloom(
            parquet,
            0,
            &mut rg_chunks,
            &large_in_compiled,
            &[false],
            &by_leaf,
            StatisticsTrustPolicy::SpecCompliant,
        )
        .unwrap(),
        super::row_group::BloomPruneDecision::Keep
    );

    // 6) DynamicColumn bloom miss -> DynamicExcluded!
    let dyn_src = TestDynamicFilter::new();
    dyn_src.update(ValuePredicate::Eq(ScalarValue::Int32(777)));
    let dyn_compiled = compile_for_meta(
        &meta,
        &[ScanFilter::dynamic(
            ColumnSelector::Name("x".into()),
            dyn_src,
        )],
        false,
    );
    assert_eq!(
        super::row_group::probe_bloom(
            parquet,
            0,
            &mut rg_chunks,
            &dyn_compiled,
            &[false],
            &by_leaf,
            StatisticsTrustPolicy::SpecCompliant,
        )
        .unwrap(),
        super::row_group::BloomPruneDecision::DynamicExcluded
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
    let ts_orders = FileProperties::column_orders_for(&ts_schema);
    let mut ts_rg = RowGroupMetadata::default();
    ts_rg.set_num_rows(4);
    let mut ts_chunk = chunk_with_stats(
        4,
        Some(Statistics::new(None, None).with_null_count(Some(0))),
    );
    ts_chunk.set_bloom_filter_offset(Some(64));
    ts_rg.set_columns([ts_chunk]);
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
    let ts_parquet = ts_meta.footer_view();

    let mut ts_sbbf = Sbbf::new_with_ndv_fpp(100, 0.001).unwrap();
    ts_sbbf.insert_hash(hash_bytes(&42i32.to_le_bytes()));
    let mut ts_by_leaf = HashMap::new();
    ts_by_leaf.insert(0, ts_sbbf);

    // Value 42 exists in 4B INT32 bloom -> MUST Keep (no false pruning!).
    let ts_hit = compile_for_meta(
        &ts_meta,
        &[ScanFilter::expr(ColumnPredicate::new(
            ColumnSelector::Name("ts".into()),
            ValuePredicate::Eq(ScalarValue::Int64(42)),
        ))],
        false,
    );
    assert_eq!(
        super::row_group::probe_bloom(
            ts_parquet,
            0,
            &mut rg_chunks,
            &ts_hit,
            &[false],
            &ts_by_leaf,
            StatisticsTrustPolicy::SpecCompliant,
        )
        .unwrap(),
        super::row_group::BloomPruneDecision::Keep
    );

    // Value 99 (in i32 range, absent) -> Excluded.
    let ts_miss = compile_for_meta(
        &ts_meta,
        &[ScanFilter::expr(ColumnPredicate::new(
            ColumnSelector::Name("ts".into()),
            ValuePredicate::Eq(ScalarValue::Int64(99)),
        ))],
        false,
    );
    assert_eq!(
        super::row_group::probe_bloom(
            ts_parquet,
            0,
            &mut rg_chunks,
            &ts_miss,
            &[false],
            &ts_by_leaf,
            StatisticsTrustPolicy::SpecCompliant,
        )
        .unwrap(),
        super::row_group::BloomPruneDecision::Excluded
    );

    // Value outside i32 range (cannot equal any widened INT32 value) -> Excluded.
    let ts_oob = compile_for_meta(
        &ts_meta,
        &[ScanFilter::expr(ColumnPredicate::new(
            ColumnSelector::Name("ts".into()),
            ValuePredicate::In(Arc::from([
                ScalarValue::Int64(i64::from(i32::MAX) + 1),
                ScalarValue::Int64(i64::from(i32::MIN) - 1),
            ])),
        ))],
        false,
    );
    assert_eq!(
        super::row_group::probe_bloom(
            ts_parquet,
            0,
            &mut rg_chunks,
            &ts_oob,
            &[false],
            &ts_by_leaf,
            StatisticsTrustPolicy::SpecCompliant,
        )
        .unwrap(),
        super::row_group::BloomPruneDecision::Excluded
    );
}

struct TestPage {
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
    pages: &[TestPage],
) -> (
    ParquetFile,
    Arc<ColumnIndex>,
    crate::file::validate::ValidatedOffsetIndex,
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
    let mut rg = RowGroupMetadata::from_columns([chunk_with_range(
        total_rows as i64,
        100,
        (chunk_end - 100) as i64,
        None,
    )]);
    rg.set_num_rows(total_rows as i64);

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
        crate::file::validate::ValidatedOffsetIndex {
            pages: Vec::new(),
            rg_num_rows: 0,
        }
    } else {
        crate::file::validate::validate_offset_index(&oi, 100..chunk_end, total_rows as i64)
            .expect("valid test OffsetIndex")
    };

    (meta, ci, validated_oi)
}

#[test]
fn page_index_overlapping_dynamic_all_excluded_and_f64_neg_zero() {
    let asc_pages = vec![
        TestPage {
            null_page: true,
            min: vec![],
            max: vec![],
            null_count: Some(5),
            nan_count: None,
            rows: 5,
        },
        TestPage {
            null_page: false,
            min: 0i32.to_le_bytes().to_vec(),
            max: 20i32.to_le_bytes().to_vec(),
            null_count: Some(0),
            nan_count: None,
            rows: 5,
        },
        TestPage {
            null_page: false,
            min: 10i32.to_le_bytes().to_vec(),
            max: 30i32.to_le_bytes().to_vec(),
            null_count: Some(2),
            nan_count: None,
            rows: 5,
        },
        TestPage {
            null_page: false,
            min: 50i32.to_le_bytes().to_vec(),
            max: 100i32.to_le_bytes().to_vec(),
            null_count: Some(1),
            nan_count: None,
            rows: 5,
        },
    ];
    let desc_pages: Vec<TestPage> = asc_pages
        .iter()
        .rev()
        .map(|p| TestPage {
            null_page: p.null_page,
            min: p.min.clone(),
            max: p.max.clone(),
            null_count: p.null_count,
            nan_count: p.nan_count,
            rows: p.rows,
        })
        .collect();
    for (order, pages) in [
        (BoundaryOrder::ASCENDING, &asc_pages),
        (BoundaryOrder::DESCENDING, &desc_pages),
    ] {
        let (meta, _, _) = build_single_leaf_page_index_meta(
            prim_field("x", PhysicalType::INT32, None, None, None, None),
            ColumnOrder::TYPE_DEFINED_ORDER(SortOrder::SIGNED),
            SchemaOptions::default(),
            order,
            pages,
        );
        let dyn_src = TestDynamicFilter::new();
        dyn_src.update(ValuePredicate::Eq(ScalarValue::Int32(999)));
        let compiled_dyn = compile_for_meta(
            &meta,
            &[
                ScanFilter::expr(ColumnPredicate::new(
                    ColumnSelector::Name("x".into()),
                    ValuePredicate::Range {
                        lower: Some((ScalarValue::Int32(10), true)),
                        upper: Some((ScalarValue::Int32(60), true)),
                    },
                )),
                ScanFilter::dynamic(ColumnSelector::Name("x".into()), dyn_src),
            ],
            false,
        );
        assert_eq!(
            super::page_index::prune_pages_attached(
                &meta,
                0,
                &compiled_dyn,
                &[false, false],
                None,
                false
            ),
            super::page_index::PagePruneDecision::AllExcluded { by_dynamic: true }
        );
    }

    // Verify a -0.0-only page is retained for Eq(+0.0) under IEEE_754_TOTAL_ORDER.
    let f64_asc = vec![
        TestPage {
            null_page: false,
            min: f64::NEG_INFINITY.to_le_bytes().to_vec(),
            max: (-1.0f64).to_le_bytes().to_vec(),
            null_count: Some(0),
            nan_count: Some(0),
            rows: 4,
        },
        TestPage {
            null_page: false,
            min: (-0.0f64).to_le_bytes().to_vec(),
            max: (-0.0f64).to_le_bytes().to_vec(),
            null_count: Some(0),
            nan_count: Some(0),
            rows: 4,
        },
        TestPage {
            null_page: false,
            min: 0.0f64.to_le_bytes().to_vec(),
            max: 2.5f64.to_le_bytes().to_vec(),
            null_count: Some(1),
            nan_count: Some(0),
            rows: 4,
        },
        TestPage {
            null_page: false,
            min: 1.5f64.to_le_bytes().to_vec(),
            max: f64::INFINITY.to_le_bytes().to_vec(),
            null_count: Some(0),
            nan_count: Some(0),
            rows: 4,
        },
    ];
    let (meta, ci, voi) = build_single_leaf_page_index_meta(
        prim_field("f", PhysicalType::DOUBLE, None, None, None, None),
        ColumnOrder::IEEE_754_TOTAL_ORDER,
        SchemaOptions::default(),
        BoundaryOrder::ASCENDING,
        &f64_asc,
    );
    let compiled = compile_for_meta(
        &meta,
        &[ScanFilter::expr(ColumnPredicate::new(
            ColumnSelector::Name("f".into()),
            ValuePredicate::Eq(ScalarValue::Float64(0.0)),
        ))],
        false,
    );
    let fm = meta.footer().properties();
    let descr = meta.parquet_schema().column(0);
    let CompiledFilter::Predicate { pred: cp, .. } = &compiled.filters()[0] else {
        unreachable!();
    };
    let (keep, _) =
        super::page_index::prune_leaf_pages(fm, 0, descr, &voi, &ci, std::slice::from_ref(cp), &[]);
    assert_eq!(keep, vec![false, true, true, false]);
}

#[test]
fn narrow_int_domain_proven_stats_page_index_and_bloom() {
    use par1_format::bloom_filter::Sbbf;
    use par1_kernel::bloom::hash_bytes;

    struct TestNarrow {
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
        TestNarrow {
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
        TestNarrow {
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
        TestNarrow {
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
        TestNarrow {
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
        let orders = FileProperties::column_orders_for(&schema);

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
        rg_in.column_mut(0).set_bloom_filter_offset(Some(64));
        let rg_single = single_col_rg(10, Some(singleton_stats));
        let mut rg_oob_hi = single_col_rg(10, Some(oob_high_stats));
        rg_oob_hi.column_mut(0).set_bloom_filter_offset(Some(64));
        let mut rg_oob_lo = single_col_rg(10, Some(oob_low_stats));
        rg_oob_lo.column_mut(0).set_bloom_filter_offset(Some(64));
        let mut rg_one_min = single_col_rg(10, Some(one_sided_min));
        rg_one_min.column_mut(0).set_bloom_filter_offset(Some(64));
        let mut rg_one_max = single_col_rg(10, Some(one_sided_max));
        rg_one_max.column_mut(0).set_bloom_filter_offset(Some(64));

        let meta = make_reader_metadata(
            Arc::clone(&schema),
            Some("par1"),
            Some(orders.clone()),
            vec![
                rg_in, rg_single, rg_oob_hi, rg_oob_lo, rg_one_min, rg_one_max,
            ],
            SchemaOptions::default(),
        );

        let eval_rg = |rg: usize, pred: ValuePredicate| {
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
            eval_rg(0, ValuePredicate::Eq(ScalarValue::Int32(s.absent_low))),
            PruneDecision::NoMatch,
            "{} Eq low miss",
            s.name
        );
        assert_eq!(
            eval_rg(0, ValuePredicate::Eq(ScalarValue::Int32(s.absent_high))),
            PruneDecision::NoMatch,
            "{} Eq high miss",
            s.name
        );
        assert_eq!(
            eval_rg(0, ValuePredicate::NotEq(ScalarValue::Int32(s.absent_high))),
            PruneDecision::AllMatch,
            "{} NotEq miss -> AllMatched",
            s.name
        );
        assert_eq!(
            eval_rg(
                0,
                ValuePredicate::Range {
                    lower: Some((ScalarValue::Int32(s.dom_lo), true)),
                    upper: Some((ScalarValue::Int32(s.dom_hi), true)),
                }
            ),
            PruneDecision::AllMatch,
            "{} full-domain Range -> AllMatched",
            s.name
        );
        assert_eq!(
            eval_rg(
                0,
                ValuePredicate::Range {
                    lower: Some((ScalarValue::Int32(s.absent_high), true)),
                    upper: None,
                }
            ),
            PruneDecision::NoMatch,
            "{} high Range -> AllExcluded",
            s.name
        );
        assert_eq!(
            eval_rg(
                0,
                ValuePredicate::In(Arc::from([
                    ScalarValue::Int32(s.absent_low),
                    ScalarValue::Int32(s.absent_high),
                ]))
            ),
            PruneDecision::NoMatch,
            "{} In miss -> AllExcluded",
            s.name
        );
        assert_eq!(
            eval_rg(
                0,
                ValuePredicate::NotIn(Arc::from([
                    ScalarValue::Int32(s.absent_low),
                    ScalarValue::Int32(s.absent_high),
                ]))
            ),
            PruneDecision::AllMatch,
            "{} NotIn miss -> AllMatched",
            s.name
        );

        // Conforming singleton RG 1: Eq == present -> AllMatched, NotEq == present -> AllExcluded.
        assert_eq!(
            eval_rg(1, ValuePredicate::Eq(ScalarValue::Int32(s.present))),
            PruneDecision::AllMatch,
            "{} singleton Eq -> AllMatched",
            s.name
        );
        assert_eq!(
            eval_rg(1, ValuePredicate::NotEq(ScalarValue::Int32(s.present))),
            PruneDecision::NoMatch,
            "{} singleton NotEq -> AllExcluded",
            s.name
        );

        // Adversarial out-of-domain & one-sided RGs (2, 3, 4, 5): MUST ALWAYS stay Partial!
        for bad_rg in [2usize, 3, 4, 5] {
            for pred in [
                ValuePredicate::Eq(ScalarValue::Int32(s.absent_low)),
                ValuePredicate::Eq(ScalarValue::Int32(s.absent_high)),
                ValuePredicate::NotEq(ScalarValue::Int32(s.absent_high)),
                ValuePredicate::Range {
                    lower: Some((ScalarValue::Int32(s.absent_high), true)),
                    upper: None,
                },
                ValuePredicate::In(Arc::from([
                    ScalarValue::Int32(s.absent_low),
                    ScalarValue::Int32(s.absent_high),
                ])),
            ] {
                assert_eq!(
                    eval_rg(bad_rg, pred.clone()),
                    PruneDecision::MayMatch,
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
            let page_specs: Vec<TestPage> = ranges
                .iter()
                .map(|&(lo, hi)| TestPage {
                    null_page: false,
                    min: stat_bytes(s.is_signed, lo),
                    max: stat_bytes(s.is_signed, hi),
                    null_count: Some(0),
                    nan_count: None,
                    rows: 10,
                })
                .collect();
            let (pi_meta, _, _) = build_single_leaf_page_index_meta(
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
                ValuePredicate::Eq(ScalarValue::Int32(s.present)),
                ValuePredicate::Range {
                    lower: Some((ScalarValue::Int32(s.in_lo), true)),
                    upper: Some((ScalarValue::Int32(s.in_hi), true)),
                },
                ValuePredicate::In(Arc::from([
                    ScalarValue::Int32(s.dom_lo),
                    ScalarValue::Int32(s.dom_hi),
                ])),
            ] {
                let filters = [ScanFilter::expr(ColumnPredicate::new(
                    ColumnSelector::Name(s.name.into()),
                    pred.clone(),
                ))];
                let compiled = compile_for_meta(&pi_meta, &filters, false);
                let res = super::page_index::prune_pages_attached(
                    &pi_meta,
                    0,
                    &compiled,
                    &[false],
                    None,
                    false,
                );
                let super::page_index::PagePruneDecision::Selection {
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
        // Per-page evaluation still prunes non-matching in-domain pages 0 & 2 and keeps pages 1 & 3.
        let mixed_specs = [
            TestPage {
                null_page: false,
                min: stat_bytes(s.is_signed, s.dom_lo),
                max: stat_bytes(s.is_signed, s.in_lo - 1),
                null_count: Some(0),
                nan_count: None,
                rows: 10,
            },
            TestPage {
                null_page: false,
                min: stat_bytes(s.is_signed, s.in_lo),
                max: stat_bytes(s.is_signed, s.present),
                null_count: Some(0),
                nan_count: None,
                rows: 10,
            },
            TestPage {
                null_page: false,
                min: stat_bytes(s.is_signed, s.present + 1),
                max: stat_bytes(s.is_signed, s.in_hi),
                null_count: Some(0),
                nan_count: None,
                rows: 10,
            },
            TestPage {
                null_page: false,
                min: stat_bytes(s.is_signed, s.in_hi + 1),
                max: s.oob_high_u32.to_le_bytes().to_vec(),
                null_count: Some(0),
                nan_count: None,
                rows: 10,
            },
        ];
        let (mixed_meta, _, _) = build_single_leaf_page_index_meta(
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
        let eq_present_filters = [ScanFilter::expr(ColumnPredicate::new(
            ColumnSelector::Name(s.name.into()),
            ValuePredicate::Eq(ScalarValue::Int32(s.present)),
        ))];
        let eq_present_compiled = compile_for_meta(&mixed_meta, &eq_present_filters, false);
        let super::page_index::PagePruneDecision::Selection {
            selection: mixed_sel,
            pages_skipped,
        } = super::page_index::prune_pages_attached(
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

        let parquet = meta.footer_view();

        // 3. Bloom filter pruning: in-domain probes & excludes on miss, keeps on hit;
        //    out-of-domain / one-sided RGs never probe and always keep!
        let mut sbbf = Sbbf::new_with_ndv_fpp(100, 0.001).unwrap();
        sbbf.insert_hash(hash_bytes(&stat_bytes(s.is_signed, s.present)));
        let mut by_leaf = HashMap::new();
        by_leaf.insert(0, sbbf);

        let bloom_hit = compile_for_meta(
            &meta,
            &[ScanFilter::expr(ColumnPredicate::new(
                ColumnSelector::Name(s.name.into()),
                ValuePredicate::Eq(ScalarValue::Int32(s.present)),
            ))],
            false,
        );
        let bloom_miss = compile_for_meta(
            &meta,
            &[ScanFilter::expr(ColumnPredicate::new(
                ColumnSelector::Name(s.name.into()),
                ValuePredicate::In(Arc::from([
                    ScalarValue::Int32(s.in_lo + 1),
                    ScalarValue::Int32(s.in_hi - 1),
                ])),
            ))],
            false,
        );

        let mut rg_chunks = crate::file::footer::RowGroupChunkCache::new();
        assert_eq!(
            super::row_group::bloom_probe_targets(
                parquet,
                0,
                &mut rg_chunks,
                &bloom_miss,
                &[false],
                StatisticsTrustPolicy::SpecCompliant,
            )
            .unwrap(),
            vec![0],
            "{} in-domain RG must be Bloom-eligible",
            s.name
        );
        assert_eq!(
            super::row_group::probe_bloom(
                parquet,
                0,
                &mut rg_chunks,
                &bloom_hit,
                &[false],
                &by_leaf,
                StatisticsTrustPolicy::SpecCompliant,
            )
            .unwrap(),
            super::row_group::BloomPruneDecision::Keep,
            "{} present value must hit Bloom",
            s.name
        );
        assert_eq!(
            super::row_group::probe_bloom(
                parquet,
                0,
                &mut rg_chunks,
                &bloom_miss,
                &[false],
                &by_leaf,
                StatisticsTrustPolicy::SpecCompliant,
            )
            .unwrap(),
            super::row_group::BloomPruneDecision::Excluded,
            "{} absent values in domain-proven RG must be Excluded by Bloom",
            s.name
        );

        // Out-of-domain and one-sided RGs (2, 3, 4, 5): NEVER probed and ALWAYS Keep!
        for bad_rg in [2usize, 3, 4, 5] {
            assert!(
                super::row_group::bloom_probe_targets(
                    parquet,
                    bad_rg,
                    &mut rg_chunks,
                    &bloom_miss,
                    &[false],
                    StatisticsTrustPolicy::SpecCompliant,
                )
                .unwrap()
                .is_empty(),
                "{} bad_rg={bad_rg} must not be Bloom-probed",
                s.name
            );
            assert_eq!(
                super::row_group::probe_bloom(
                    parquet,
                    bad_rg,
                    &mut rg_chunks,
                    &bloom_miss,
                    &[false],
                    &by_leaf,
                    StatisticsTrustPolicy::SpecCompliant,
                )
                .unwrap(),
                super::row_group::BloomPruneDecision::Keep,
                "{} bad_rg={bad_rg} must not be excluded by Bloom",
                s.name
            );
        }
    }
}

#[test]
fn page_index_partial_selection_edge_cases() {
    use crate::selection::RowSelection;

    let run = |meta: &ParquetFile, filters: &[ScanFilter]| {
        let compiled = compile_for_meta(meta, filters, false);
        let skip = vec![false; filters.len()];
        let mut rg_chunks = crate::file::footer::RowGroupChunkCache::new();
        super::page_index::prune_pages(
            meta,
            meta.page_index().unwrap().as_ref(),
            0,
            &mut rg_chunks,
            &compiled,
            &skip,
            None,
            false,
        )
        .unwrap()
    };
    let page =
        |min: Vec<u8>, max: Vec<u8>, null_count: Option<i64>, nan_count: Option<i64>| TestPage {
            null_page: false,
            min,
            max,
            null_count,
            nan_count,
            rows: 10,
        };

    // 1. Sorted Int64: excluded, AllMatched, and boundary Partial pages.
    let i64_specs = [
        page(
            0i64.to_le_bytes().to_vec(),
            9i64.to_le_bytes().to_vec(),
            Some(0),
            None,
        ),
        page(
            10i64.to_le_bytes().to_vec(),
            19i64.to_le_bytes().to_vec(),
            Some(0),
            None,
        ),
        page(
            20i64.to_le_bytes().to_vec(),
            29i64.to_le_bytes().to_vec(),
            Some(0),
            None,
        ),
    ];
    let (i64_meta, _, _) = build_single_leaf_page_index_meta(
        prim_field("k", PhysicalType::INT64, None, None, None, None),
        ColumnOrder::TYPE_DEFINED_ORDER(SortOrder::SIGNED),
        SchemaOptions::default(),
        BoundaryOrder::ASCENDING,
        &i64_specs,
    );
    let partial_res = run(
        &i64_meta,
        &[ScanFilter::expr(ColumnPredicate::new(
            ColumnSelector::Name("k".into()),
            ValuePredicate::Range {
                lower: Some((ScalarValue::Int64(10), true)),
                upper: Some((ScalarValue::Int64(25), false)),
            },
        ))],
    );
    assert_eq!(
        partial_res.outcome,
        super::page_index::PagePruneDecision::Selection {
            selection: RowSelection::from_ranges(30, std::iter::once(10..30)),
            pages_skipped: 1,
        }
    );
    assert_eq!(
        partial_res.partial_selection,
        Some(RowSelection::from_ranges(30, std::iter::once(20..30)))
    );

    // Page-aligned range: all surviving pages are statically AllMatched.
    let aligned_res = run(
        &i64_meta,
        &[ScanFilter::expr(ColumnPredicate::new(
            ColumnSelector::Name("k".into()),
            ValuePredicate::Range {
                lower: Some((ScalarValue::Int64(10), true)),
                upper: None,
            },
        ))],
    );
    assert_eq!(aligned_res.partial_selection, Some(RowSelection::none(30)));

    // 2. Nullability: present null_counts (0, 1, all-null page) and absent null_counts.
    let null_specs = [
        page(
            10i64.to_le_bytes().to_vec(),
            15i64.to_le_bytes().to_vec(),
            Some(0),
            None,
        ),
        page(
            10i64.to_le_bytes().to_vec(),
            15i64.to_le_bytes().to_vec(),
            Some(1),
            None,
        ),
        TestPage {
            null_page: true,
            min: Vec::new(),
            max: Vec::new(),
            null_count: Some(10),
            nan_count: None,
            rows: 10,
        },
    ];
    let (null_meta, _, _) = build_single_leaf_page_index_meta(
        prim_field("n", PhysicalType::INT64, None, None, None, None),
        ColumnOrder::TYPE_DEFINED_ORDER(SortOrder::SIGNED),
        SchemaOptions::default(),
        BoundaryOrder::UNORDERED,
        &null_specs,
    );
    let range_pred = ValuePredicate::Range {
        lower: Some((ScalarValue::Int64(10), true)),
        upper: Some((ScalarValue::Int64(20), true)),
    };
    let reject_nulls = run(
        &null_meta,
        &[ScanFilter::expr(ColumnPredicate::new(
            ColumnSelector::Name("n".into()),
            range_pred.clone(),
        ))],
    );
    assert_eq!(
        reject_nulls.partial_selection,
        Some(RowSelection::from_ranges(30, std::iter::once(10..20)))
    );
    let allow_nulls = run(
        &null_meta,
        &[crate::filter::ColumnPredicate::new(
            ColumnSelector::Name("n".into()),
            range_pred.clone(),
        )
        .or_null()
        .into()],
    );
    assert_eq!(allow_nulls.partial_selection, Some(RowSelection::none(30)));

    let unknown_null_specs = [page(
        10i64.to_le_bytes().to_vec(),
        15i64.to_le_bytes().to_vec(),
        None,
        None,
    )];
    let (unknown_null_meta, _, _) = build_single_leaf_page_index_meta(
        prim_field("n", PhysicalType::INT64, None, None, None, None),
        ColumnOrder::TYPE_DEFINED_ORDER(SortOrder::SIGNED),
        SchemaOptions::default(),
        BoundaryOrder::UNORDERED,
        &unknown_null_specs,
    );
    assert_eq!(
        run(
            &unknown_null_meta,
            &[ScanFilter::expr(ColumnPredicate::new(
                ColumnSelector::Name("n".into()),
                range_pred.clone()
            ))],
        )
        .partial_selection,
        Some(RowSelection::all(10))
    );
    assert_eq!(
        run(
            &unknown_null_meta,
            &[
                crate::filter::ColumnPredicate::new(ColumnSelector::Name("n".into()), range_pred)
                    .or_null()
                    .into()
            ],
        )
        .partial_selection,
        Some(RowSelection::none(10))
    );

    // 3. Float64 present/absent NaN counts and -0.0 / +0.0 equivalence.
    let f64_specs = [
        page(
            1.0f64.to_le_bytes().to_vec(),
            5.0f64.to_le_bytes().to_vec(),
            Some(0),
            Some(0),
        ),
        page(
            1.0f64.to_le_bytes().to_vec(),
            5.0f64.to_le_bytes().to_vec(),
            Some(0),
            Some(1),
        ),
        page(
            20.0f64.to_le_bytes().to_vec(),
            30.0f64.to_le_bytes().to_vec(),
            Some(0),
            Some(0),
        ),
    ];
    let (f64_meta, _, _) = build_single_leaf_page_index_meta(
        prim_field("f", PhysicalType::DOUBLE, None, None, None, None),
        ColumnOrder::TYPE_DEFINED_ORDER(SortOrder::SIGNED),
        SchemaOptions::default(),
        BoundaryOrder::UNORDERED,
        &f64_specs,
    );
    let f64_filter = [ScanFilter::expr(ColumnPredicate::new(
        ColumnSelector::Name("f".into()),
        ValuePredicate::Range {
            lower: Some((ScalarValue::Float64(0.0), true)),
            upper: Some((ScalarValue::Float64(10.0), true)),
        },
    ))];
    assert_eq!(
        run(&f64_meta, &f64_filter).partial_selection,
        Some(RowSelection::from_ranges(30, std::iter::once(10..20)))
    );
    let unknown_nan_specs = [page(
        1.0f64.to_le_bytes().to_vec(),
        5.0f64.to_le_bytes().to_vec(),
        Some(0),
        None,
    )];
    let (unknown_nan_meta, _, _) = build_single_leaf_page_index_meta(
        prim_field("f", PhysicalType::DOUBLE, None, None, None, None),
        ColumnOrder::TYPE_DEFINED_ORDER(SortOrder::SIGNED),
        SchemaOptions::default(),
        BoundaryOrder::UNORDERED,
        &unknown_nan_specs,
    );
    assert_eq!(
        run(&unknown_nan_meta, &f64_filter).partial_selection,
        Some(RowSelection::all(10))
    );
    let (ieee_unknown_nan_meta, _, _) = build_single_leaf_page_index_meta(
        prim_field("f", PhysicalType::DOUBLE, None, None, None, None),
        ColumnOrder::IEEE_754_TOTAL_ORDER,
        SchemaOptions::default(),
        BoundaryOrder::UNORDERED,
        &unknown_nan_specs,
    );
    assert_eq!(
        run(&ieee_unknown_nan_meta, &f64_filter).partial_selection,
        Some(RowSelection::all(10))
    );
    let ieee_known_zero_nan_specs = [page(
        1.0f64.to_le_bytes().to_vec(),
        5.0f64.to_le_bytes().to_vec(),
        Some(0),
        Some(0),
    )];
    let (ieee_known_zero_nan_meta, _, _) = build_single_leaf_page_index_meta(
        prim_field("f", PhysicalType::DOUBLE, None, None, None, None),
        ColumnOrder::IEEE_754_TOTAL_ORDER,
        SchemaOptions::default(),
        BoundaryOrder::UNORDERED,
        &ieee_known_zero_nan_specs,
    );
    assert_eq!(
        run(&ieee_known_zero_nan_meta, &f64_filter).partial_selection,
        Some(RowSelection::none(10))
    );

    let zero_specs = [
        page(
            (-0.0f64).to_le_bytes().to_vec(),
            0.0f64.to_le_bytes().to_vec(),
            Some(0),
            Some(0),
        ),
        page(
            (-0.0f64).to_le_bytes().to_vec(),
            1.0f64.to_le_bytes().to_vec(),
            Some(0),
            Some(0),
        ),
    ];
    let (zero_meta, _, _) = build_single_leaf_page_index_meta(
        prim_field("z", PhysicalType::DOUBLE, None, None, None, None),
        ColumnOrder::TYPE_DEFINED_ORDER(SortOrder::SIGNED),
        SchemaOptions::default(),
        BoundaryOrder::UNORDERED,
        &zero_specs,
    );
    let zero_res = run(
        &zero_meta,
        &[ScanFilter::expr(ColumnPredicate::new(
            ColumnSelector::Name("z".into()),
            ValuePredicate::Eq(ScalarValue::Float64(0.0)),
        ))],
    );
    assert_eq!(
        zero_res.partial_selection,
        Some(RowSelection::from_ranges(20, std::iter::once(10..20)))
    );

    // 4. UTF-8 enclosing bounds (truncated bounds widen outward, preserving AllMatched).
    let str_specs = [
        page(b"b".to_vec(), b"d".to_vec(), Some(0), None),
        page(b"b".to_vec(), b"f".to_vec(), Some(0), None),
        page(b"g".to_vec(), b"z".to_vec(), Some(0), None),
    ];
    let (str_meta, _, _) = build_single_leaf_page_index_meta(
        prim_field(
            "s",
            PhysicalType::BYTE_ARRAY,
            Some(LogicalType::String),
            Some(ConvertedType::UTF8),
            None,
            None,
        ),
        ColumnOrder::TYPE_DEFINED_ORDER(SortOrder::UNSIGNED),
        SchemaOptions::default(),
        BoundaryOrder::UNORDERED,
        &str_specs,
    );
    let str_res = run(
        &str_meta,
        &[ScanFilter::expr(ColumnPredicate::new(
            ColumnSelector::Name("s".into()),
            ValuePredicate::Range {
                lower: Some((ScalarValue::Bytes(Bytes::from_static(b"a")), true)),
                upper: Some((ScalarValue::Bytes(Bytes::from_static(b"e")), true)),
            },
        ))],
    );
    assert_eq!(
        str_res.partial_selection,
        Some(RowSelection::from_ranges(30, std::iter::once(10..20)))
    );

    // 5. Unsigned UInt32 ordering: TYPE_DEFINED_ORDER classifies accurately; UNDEFINED stays partial.
    let u32_specs = [
        page(
            10u32.to_le_bytes().to_vec(),
            20u32.to_le_bytes().to_vec(),
            Some(0),
            None,
        ),
        page(
            20u32.to_le_bytes().to_vec(),
            u32::MAX.to_le_bytes().to_vec(),
            Some(0),
            None,
        ),
    ];
    let u32_filter = [ScanFilter::expr(ColumnPredicate::new(
        ColumnSelector::Name("u".into()),
        ValuePredicate::Range {
            lower: Some((ScalarValue::Int32(0), true)),
            upper: Some((ScalarValue::Int32(100), true)),
        },
    ))];
    let u32_field = prim_field(
        "u",
        PhysicalType::INT32,
        Some(LogicalType::Integer(IntType {
            bit_width: 32,
            is_signed: false,
        })),
        Some(ConvertedType::UINT_32),
        None,
        None,
    );
    let (u32_typed, _, _) = build_single_leaf_page_index_meta(
        u32_field.clone(),
        ColumnOrder::TYPE_DEFINED_ORDER(SortOrder::UNSIGNED),
        SchemaOptions::default(),
        BoundaryOrder::ASCENDING,
        &u32_specs,
    );
    assert_eq!(
        run(&u32_typed, &u32_filter).partial_selection,
        Some(RowSelection::from_ranges(20, std::iter::once(10..20)))
    );
    let (u32_undef, _, _) = build_single_leaf_page_index_meta(
        u32_field,
        ColumnOrder::_Unknown,
        SchemaOptions::default(),
        BoundaryOrder::UNORDERED,
        &u32_specs,
    );
    let undef_partial = run(&u32_undef, &u32_filter).partial_selection;
    assert!(undef_partial.is_none() || undef_partial == Some(RowSelection::all(20)));

    // 6. Dynamic filters remain conservatively unproved (`partial_selection = None`).
    struct ConstDynamic;
    impl crate::filter::DynamicPredicateSource for ConstDynamic {
        fn snapshot(&self) -> PredicateSnapshot {
            PredicateSnapshot::new(
                1,
                Some(ValuePredicate::Range {
                    lower: Some((ScalarValue::Int64(10), true)),
                    upper: None,
                }),
            )
        }
    }
    let dyn_res = run(
        &i64_meta,
        &[ScanFilter::dynamic(
            ColumnSelector::Name("k".into()),
            Arc::new(ConstDynamic),
        )],
    );
    assert_eq!(dyn_res.partial_selection, None);
}

#[test]
fn required_column_corrupt_null_count_and_null_pages_are_distrusted() {
    use crate::file::footer::RowGroupChunkCache;
    use crate::filter::col;
    use crate::pruning::page_index::{PagePruneDecision, prune_pages_attached};

    let req_leaf = SchemaType::Primitive(Arc::new(
        SchemaType::primitive_builder("x", PhysicalType::INT32)
            .with_repetition(Repetition::REQUIRED)
            .build()
            .unwrap(),
    ));
    let req_schema = schema_with_fields(vec![req_leaf]);
    assert_eq!(req_schema.column(0).max_def_level(), 0);
    let orders = vec![ColumnOrder::TYPE_DEFINED_ORDER(SortOrder::SIGNED)];

    // RG 0: corrupt null_count == num_values (10) with bogus bounds [50, 60]
    // and exactness flags set true.
    let rg_all_corrupt =
        Statistics::new(Some(StatValue::from(50i32)), Some(StatValue::from(60i32)))
            .with_null_count(Some(10))
            .with_raw_min_is_exact(Some(true))
            .with_raw_max_is_exact(Some(true));
    // RG 1: corrupt partial null_count (3) with bogus bounds [50, 60]
    // and exactness flags set true.
    let rg_partial_corrupt =
        Statistics::new(Some(StatValue::from(50i32)), Some(StatValue::from(60i32)))
            .with_null_count(Some(3))
            .with_raw_min_is_exact(Some(true))
            .with_raw_max_is_exact(Some(true));
    // RG 2: no statistics at all (schema alone still proves null_count == 0).
    // RG 3: valid statistics (null_count omitted, bounds [1, 10], exact).
    let rg_valid_omitted =
        Statistics::new(Some(StatValue::from(1i32)), Some(StatValue::from(10i32)))
            .with_raw_min_is_exact(Some(true))
            .with_raw_max_is_exact(Some(true));

    let meta = make_reader_metadata(
        Arc::clone(&req_schema),
        Some("par1"),
        Some(orders.clone()),
        vec![
            single_col_rg(10, Some(rg_all_corrupt)),
            single_col_rg(10, Some(rg_partial_corrupt)),
            single_col_rg(10, None),
            single_col_rg(10, Some(rg_valid_omitted)),
        ],
        SchemaOptions::default(),
    );

    // StatisticsConverter never surfaces corrupt non-zero null_counts, bogus
    // bounds, or exactness flags for discarded bounds.
    let conv = StatisticsConverter::try_new(&meta, 0).unwrap();
    assert_eq!(
        stat_lanes!(conv.row_group_null_counts(&[0, 1, 2, 3]).unwrap(), UInt64),
        [Some(0), Some(0), Some(0), Some(0)]
    );
    assert_eq!(
        stat_lanes!(conv.row_group_mins(&[0, 1, 2, 3]).unwrap(), Int32),
        [None, None, None, Some(1)]
    );
    assert_eq!(
        stat_lanes!(conv.row_group_maxes(&[0, 1, 2, 3]).unwrap(), Int32),
        [None, None, None, Some(10)]
    );
    assert_eq!(
        stat_flags(&conv.row_group_is_min_exact(&[0, 1, 2, 3]).unwrap()),
        [None, None, None, Some(true)]
    );
    assert_eq!(
        stat_flags(&conv.row_group_is_max_exact(&[0, 1, 2, 3]).unwrap()),
        [None, None, None, Some(true)]
    );

    // On RG 0 and RG 1 (corrupt null_count > 0):
    // - IsNull -> AllExcluded (never AllMatched!)
    // - IsNotNull -> AllMatched
    // - Eq(1) / Eq(1) OR IS NULL -> Partial (bogus bounds dropped, never AllExcluded!)
    for rg in [0usize, 1] {
        assert_eq!(
            eval_single_predicate(
                &meta,
                rg,
                ValuePredicate::IsNull,
                false,
                false,
                StatisticsTrustPolicy::SpecCompliant,
            ),
            PruneDecision::NoMatch
        );
        assert_eq!(
            eval_single_predicate(
                &meta,
                rg,
                ValuePredicate::IsNotNull,
                false,
                false,
                StatisticsTrustPolicy::SpecCompliant,
            ),
            PruneDecision::AllMatch
        );
        for null_allowed in [false, true] {
            assert_eq!(
                eval_single_predicate(
                    &meta,
                    rg,
                    ValuePredicate::Eq(ScalarValue::Int32(1)),
                    null_allowed,
                    false,
                    StatisticsTrustPolicy::SpecCompliant,
                ),
                PruneDecision::MayMatch
            );
        }
    }

    // RG 2 (no stats) & RG 3 (valid bounds, omitted null_count):
    // schema proves 0 nulls so IsNull excludes and IsNotNull matches.
    for rg in [2usize, 3] {
        assert_eq!(
            eval_single_predicate(
                &meta,
                rg,
                ValuePredicate::IsNull,
                false,
                false,
                StatisticsTrustPolicy::SpecCompliant,
            ),
            PruneDecision::NoMatch
        );
        assert_eq!(
            eval_single_predicate(
                &meta,
                rg,
                ValuePredicate::IsNotNull,
                false,
                false,
                StatisticsTrustPolicy::SpecCompliant,
            ),
            PruneDecision::AllMatch
        );
    }
    assert_eq!(
        eval_single_predicate(
            &meta,
            3,
            ValuePredicate::Eq(ScalarValue::Int32(99)),
            true,
            false,
            StatisticsTrustPolicy::SpecCompliant,
        ),
        PruneDecision::NoMatch
    );

    // Corrupt page-level ColumnIndex on a REQUIRED column:
    // - Page 0: null_pages = true, empty bounds, null_count = 10
    // - Page 1: null_pages = false, bogus bounds [50, 60], null_count = 3 (> 0)
    // - Page 2: null_pages = false, bogus bounds [50, 60], null_count = -1 (< 0)
    // - Page 3: null_pages = false, valid bounds [1, 10], null_count = 0
    // Direct resolve_page_stats and StatisticsConverter must discard bounds on
    // pages 0..=2 while keeping page 3, and validate_column_index must reject
    // the ColumnIndex as a whole so prune_pages_attached returns Unchanged.
    let mut pi_chunk = chunk_with_stats(40, None);
    pi_chunk.set_data_page_offset(100);
    pi_chunk.set_total_compressed_size(256);
    let mut pi_rg = RowGroupMetadata::from_columns([pi_chunk]);
    pi_rg.set_num_rows(40);
    let pi_base = make_reader_metadata(
        Arc::clone(&req_schema),
        Some("par1"),
        Some(orders.clone()),
        vec![pi_rg],
        SchemaOptions::default(),
    );
    let mut oib = OffsetIndexBuilder::new();
    for page in 0..4i64 {
        oib.append(100 + page * 64, 64, 10, None);
    }
    let oi = Arc::new(oib.build());

    // Sanity check: the OffsetIndex is valid and a clean ColumnIndex actually
    // prunes pages under prune_pages_attached.
    let mut valid_cib = ColumnIndexBuilder::new(PhysicalType::INT32);
    for (lo, hi) in [(1i32, 10i32), (11, 20), (21, 30), (31, 40)] {
        valid_cib.append(false, &lo.to_le_bytes(), &hi.to_le_bytes(), Some(0), None);
    }
    let mut valid_pi = TestPageIndex::default();
    valid_pi
        .col
        .insert((0, 0), Arc::new(valid_cib.build().unwrap()));
    valid_pi.off.insert((0, 0), Arc::clone(&oi));
    let meta_valid_pi = pi_base.clone().with_page_index(Arc::new(valid_pi));
    let plan_eq1_valid = compile_for_meta(&meta_valid_pi, &[col("x").eq(1i32).into()], false);
    assert!(matches!(
        prune_pages_attached(&meta_valid_pi, 0, &plan_eq1_valid, &[false], None, false),
        PagePruneDecision::Selection {
            pages_skipped: 3,
            ..
        }
    ));

    let mut cib = ColumnIndexBuilder::new(PhysicalType::INT32);
    cib.append(true, &[], &[], Some(10), None);
    cib.append(
        false,
        &50i32.to_le_bytes(),
        &60i32.to_le_bytes(),
        Some(3),
        None,
    );
    cib.append(
        false,
        &50i32.to_le_bytes(),
        &60i32.to_le_bytes(),
        Some(-1),
        None,
    );
    cib.append(
        false,
        &1i32.to_le_bytes(),
        &10i32.to_le_bytes(),
        Some(0),
        None,
    );
    let ci = Arc::new(cib.build().unwrap());
    let mut pi = TestPageIndex::default();
    pi.col.insert((0, 0), Arc::clone(&ci));
    pi.off.insert((0, 0), oi);
    let meta_pi = pi_base.with_page_index(Arc::new(pi));

    for page_idx in 0..3usize {
        let resolved_page = resolve_page_stats(
            meta_pi.footer().properties(),
            0,
            req_schema.column(0),
            &ci,
            page_idx,
            Some(10),
        );
        assert!(!resolved_page.all_null, "page {page_idx}");
        assert_eq!(resolved_page.null_count, Some(0), "page {page_idx}");
        assert_eq!(resolved_page.min, None, "page {page_idx}");
        assert_eq!(resolved_page.max, None, "page {page_idx}");
        assert_eq!(resolved_page.converter_min, None, "page {page_idx}");
        assert_eq!(resolved_page.converter_max, None, "page {page_idx}");
    }
    let resolved_clean = resolve_page_stats(
        meta_pi.footer().properties(),
        0,
        req_schema.column(0),
        &ci,
        3,
        Some(10),
    );
    assert!(!resolved_clean.all_null);
    assert_eq!(resolved_clean.null_count, Some(0));
    assert_eq!(
        resolved_clean.min,
        Some(crate::stat_bounds::StatValueRef::Int32(1))
    );
    assert_eq!(
        resolved_clean.max,
        Some(crate::stat_bounds::StatValueRef::Int32(10))
    );

    let pi_conv = StatisticsConverter::try_new(&meta_pi, 0).unwrap();
    assert_eq!(
        stat_lanes!(pi_conv.page_null_counts(0).unwrap().unwrap(), UInt64),
        [Some(0), Some(0), Some(0), Some(0)]
    );
    assert_eq!(
        stat_lanes!(pi_conv.page_mins(0).unwrap().unwrap(), Int32),
        [None, None, None, Some(1)]
    );
    assert_eq!(
        stat_lanes!(pi_conv.page_maxes(0).unwrap().unwrap(), Int32),
        [None, None, None, Some(10)]
    );

    let plan_eq1 = compile_for_meta(&meta_pi, &[col("x").eq(1i32).into()], false);
    assert_eq!(
        prune_pages_attached(&meta_pi, 0, &plan_eq1, &[false], None, false),
        PagePruneDecision::Unchanged
    );
    let plan_is_null = compile_for_meta(&meta_pi, &[col("x").is_null().into()], false);
    assert_eq!(
        prune_pages_attached(&meta_pi, 0, &plan_is_null, &[false], None, false),
        PagePruneDecision::Unchanged
    );

    // Control: REQUIRED leaf inside an OPTIONAL struct has max_def_level == 1,
    // so legitimate all-null row groups (`null_count == num_values`) still prune!
    let opt_struct = SchemaType::Group(
        SchemaType::group_builder("s")
            .with_repetition(Repetition::OPTIONAL)
            .with_fields(vec![SchemaType::Primitive(Arc::new(
                SchemaType::primitive_builder("x", PhysicalType::INT32)
                    .with_repetition(Repetition::REQUIRED)
                    .build()
                    .unwrap(),
            ))])
            .build()
            .unwrap(),
    );
    let nested_schema = schema_with_fields(vec![opt_struct]);
    assert_eq!(nested_schema.column(0).max_def_level(), 1);
    let nested_meta = make_reader_metadata(
        nested_schema,
        Some("par1"),
        Some(orders),
        vec![single_col_rg(
            10,
            Some(Statistics::new(None, None).with_null_count(Some(10))),
        )],
        SchemaOptions::default(),
    );
    let nested_is_null = compile_for_meta(
        &nested_meta,
        &[ColumnSelector::path(["s", "x"]).is_null().into()],
        false,
    );
    let nested_eq1 = compile_for_meta(
        &nested_meta,
        &[ColumnSelector::path(["s", "x"]).eq(1i32).into()],
        false,
    );
    let mut cache = RowGroupChunkCache::new();
    let res_null = prune_row_group(
        nested_meta.footer_view(),
        0,
        &mut cache,
        &nested_is_null,
        StatisticsTrustPolicy::SpecCompliant,
    )
    .unwrap();
    assert_eq!(res_null.outcome, StatsPruneDecision::AllMatched);
    let res_eq1 = prune_row_group(
        nested_meta.footer_view(),
        0,
        &mut cache,
        &nested_eq1,
        StatisticsTrustPolicy::SpecCompliant,
    )
    .unwrap();
    assert_eq!(res_eq1.outcome, StatsPruneDecision::Excluded);
}

#[test]
fn required_float_corrupt_null_count_discards_nan_count_and_bounds() {
    for is_f64 in [false, true] {
        let phys = if is_f64 {
            PhysicalType::DOUBLE
        } else {
            PhysicalType::FLOAT
        };
        let req_leaf = SchemaType::Primitive(Arc::new(
            SchemaType::primitive_builder("f", phys)
                .with_repetition(Repetition::REQUIRED)
                .build()
                .unwrap(),
        ));
        let schema = schema_with_fields(vec![req_leaf]);
        assert_eq!(schema.column(0).max_def_level(), 0);
        let orders = vec![ColumnOrder::IEEE_754_TOTAL_ORDER];

        let (one_stat, nan_stat, one_scalar, neg_inf_scalar, one_bytes, nan_bytes) = if is_f64 {
            (
                StatValue::from(1.0f64),
                StatValue::from(f64::NAN),
                ScalarValue::Float64(1.0),
                ScalarValue::Float64(f64::NEG_INFINITY),
                1.0f64.to_le_bytes().to_vec(),
                f64::NAN.to_le_bytes().to_vec(),
            )
        } else {
            (
                StatValue::from(1.0f32),
                StatValue::from(f32::NAN),
                ScalarValue::Float32(1.0),
                ScalarValue::Float32(f32::NEG_INFINITY),
                1.0f32.to_le_bytes().to_vec(),
                f32::NAN.to_le_bytes().to_vec(),
            )
        };

        // RG 0: corrupt null_count = 1 paired with nan_count = 0 and min = max = 1.0.
        let rg_zero_nan = Statistics::new(Some(one_stat.clone()), Some(one_stat))
            .with_null_count(Some(1))
            .with_nan_count(Some(0));
        // RG 1: corrupt null_count = 1 paired with nan_count = num_values (10).
        let rg_all_nan = Statistics::new(Some(nan_stat.clone()), Some(nan_stat))
            .with_null_count(Some(1))
            .with_nan_count(Some(10));

        let meta = make_reader_metadata(
            Arc::clone(&schema),
            Some("par1"),
            Some(orders),
            vec![
                single_col_rg(10, Some(rg_zero_nan)),
                single_col_rg(10, Some(rg_all_nan)),
            ],
            SchemaOptions::default(),
        );
        let footer = meta.footer_view();
        let descr = schema.column(0);

        for rg in [0usize, 1] {
            let chunk = footer.try_column(rg, 0).unwrap();
            let resolved = resolve_row_group_stats(
                footer.properties(),
                0,
                descr,
                &chunk,
                StatisticsTrustPolicy::SpecCompliant,
            );
            assert!(!resolved.all_null, "is_f64={is_f64} rg={rg}");
            assert_eq!(resolved.null_count, Some(0), "is_f64={is_f64} rg={rg}");
            assert_eq!(resolved.nan_count, None, "is_f64={is_f64} rg={rg}");
            assert!(!resolved.all_non_null_are_nan, "is_f64={is_f64} rg={rg}");
            assert_eq!(resolved.min, None, "is_f64={is_f64} rg={rg}");
            assert_eq!(resolved.max, None, "is_f64={is_f64} rg={rg}");

            assert_eq!(
                eval_single_predicate(
                    &meta,
                    rg,
                    ValuePredicate::IsNull,
                    false,
                    false,
                    StatisticsTrustPolicy::SpecCompliant,
                ),
                PruneDecision::NoMatch
            );
            assert_eq!(
                eval_single_predicate(
                    &meta,
                    rg,
                    ValuePredicate::IsNotNull,
                    false,
                    false,
                    StatisticsTrustPolicy::SpecCompliant,
                ),
                PruneDecision::AllMatch
            );
        }

        // RG 0 (`nan_count = 0, min = max = 1.0` with corrupt `null_count = 1`):
        // `!= 1.0` must not fold to AllExcluded and `>= -inf` must not fold to AllMatched.
        assert_eq!(
            eval_single_predicate(
                &meta,
                0,
                ValuePredicate::NotEq(one_scalar.clone()),
                false,
                false,
                StatisticsTrustPolicy::SpecCompliant,
            ),
            PruneDecision::MayMatch
        );
        assert_eq!(
            eval_single_predicate(
                &meta,
                0,
                ValuePredicate::Range {
                    lower: Some((neg_inf_scalar.clone(), true)),
                    upper: None,
                },
                false,
                false,
                StatisticsTrustPolicy::SpecCompliant,
            ),
            PruneDecision::MayMatch
        );

        // RG 1 (`nan_count = num_values` with corrupt `null_count = 1`):
        // `== 1.0` must not fold to AllExcluded via `all_non_null_are_nan`.
        assert_eq!(
            eval_single_predicate(
                &meta,
                1,
                ValuePredicate::Eq(one_scalar.clone()),
                false,
                false,
                StatisticsTrustPolicy::SpecCompliant,
            ),
            PruneDecision::MayMatch
        );

        // Page-level ColumnIndex with corrupt null_count (> 0, < 0, and null_page)
        // paired with nan_count = 0 and nan_count = num_values.
        let mut cib = ColumnIndexBuilder::new(phys);
        cib.append(false, &one_bytes, &one_bytes, Some(1), Some(0));
        cib.append(false, &nan_bytes, &nan_bytes, Some(1), Some(10));
        cib.append(false, &one_bytes, &one_bytes, Some(-1), Some(0));
        cib.append(true, &[], &[], Some(10), Some(10));
        let ci = cib.build().unwrap();

        let compile_pred = |pred: ValuePredicate| {
            let plan = compile_for_meta(
                &meta,
                &[ScanFilter::expr(ColumnPredicate::new(
                    ColumnSelector::Leaf(0),
                    pred,
                ))],
                false,
            );
            let CompiledFilter::Predicate { pred: compiled, .. } = &plan.filters()[0] else {
                panic!("expected compiled predicate");
            };
            compiled.clone()
        };
        let compiled_eq1 = compile_pred(ValuePredicate::Eq(one_scalar));
        let compiled_neq1 = compile_pred(ValuePredicate::NotEq(if is_f64 {
            ScalarValue::Float64(1.0)
        } else {
            ScalarValue::Float32(1.0)
        }));
        let compiled_ge_neginf = compile_pred(ValuePredicate::Range {
            lower: Some((neg_inf_scalar, true)),
            upper: None,
        });

        for page_idx in 0..4usize {
            let resolved =
                resolve_page_stats(footer.properties(), 0, descr, &ci, page_idx, Some(10));
            assert!(!resolved.all_null, "is_f64={is_f64} page={page_idx}");
            assert_eq!(
                resolved.null_count,
                Some(0),
                "is_f64={is_f64} page={page_idx}"
            );
            assert_eq!(resolved.nan_count, None, "is_f64={is_f64} page={page_idx}");
            assert!(
                !resolved.all_non_null_are_nan,
                "is_f64={is_f64} page={page_idx}"
            );
            assert_eq!(resolved.min, None, "is_f64={is_f64} page={page_idx}");
            assert_eq!(resolved.max, None, "is_f64={is_f64} page={page_idx}");

            assert_eq!(
                prune_stats_pred(&compiled_neq1, &resolved),
                PruneDecision::MayMatch
            );
            assert_eq!(
                prune_stats_pred(&compiled_ge_neginf, &resolved),
                PruneDecision::MayMatch
            );
            assert_eq!(
                prune_stats_pred(&compiled_eq1, &resolved),
                PruneDecision::MayMatch
            );
        }
    }
}

#[test]
fn required_column_bloom_eligibility_with_absent_or_corrupt_null_count() {
    use crate::file::footer::RowGroupChunkCache;
    use par1_format::bloom_filter::Sbbf;
    use par1_kernel::bloom::hash_bytes;

    let bloom_rg = |num_rows: i64, stats: Option<Statistics>| {
        let mut c = chunk_with_stats(num_rows, stats);
        c.set_bloom_filter_offset(Some(200));
        let mut rg = RowGroupMetadata::from_columns([c]);
        rg.set_num_rows(num_rows);
        rg
    };

    // (a) REQUIRED INT32 with Bloom filter containing `1`: absent stats and
    // corrupt `null_count > 0` both stay Bloom-eligible even when
    // `null_allowed = true`, because schema proves 0 nulls.
    let req_leaf = SchemaType::Primitive(Arc::new(
        SchemaType::primitive_builder("x", PhysicalType::INT32)
            .with_repetition(Repetition::REQUIRED)
            .build()
            .unwrap(),
    ));
    let req_schema = schema_with_fields(vec![req_leaf]);
    let orders = vec![ColumnOrder::TYPE_DEFINED_ORDER(SortOrder::SIGNED)];
    let req_meta = make_reader_metadata(
        Arc::clone(&req_schema),
        Some("par1"),
        Some(orders.clone()),
        vec![
            bloom_rg(10, None),
            bloom_rg(
                10,
                Some(
                    Statistics::new(Some(StatValue::from(1i32)), Some(StatValue::from(10i32)))
                        .with_null_count(Some(10)),
                ),
            ),
            bloom_rg(
                10,
                Some(
                    Statistics::new(Some(StatValue::from(1i32)), Some(StatValue::from(10i32)))
                        .with_null_count(Some(3)),
                ),
            ),
        ],
        SchemaOptions::default(),
    );

    let mut sbbf = Sbbf::new_with_ndv_fpp(100, 0.001).unwrap();
    sbbf.insert_hash(hash_bytes(&1i32.to_le_bytes()));
    let mut by_leaf = HashMap::new();
    by_leaf.insert(0, sbbf);

    let eq99_or_null = compile_for_meta(
        &req_meta,
        &[ColumnPredicate::new(
            ColumnSelector::Leaf(0),
            ValuePredicate::Eq(ScalarValue::Int32(99)),
        )
        .or_null()
        .into()],
        false,
    );
    let eq1_or_null = compile_for_meta(
        &req_meta,
        &[ColumnPredicate::new(
            ColumnSelector::Leaf(0),
            ValuePredicate::Eq(ScalarValue::Int32(1)),
        )
        .or_null()
        .into()],
        false,
    );
    let mut rg_chunks = RowGroupChunkCache::new();
    for rg in 0..3usize {
        assert_eq!(
            super::row_group::bloom_probe_targets(
                req_meta.footer_view(),
                rg,
                &mut rg_chunks,
                &eq99_or_null,
                &[false],
                StatisticsTrustPolicy::SpecCompliant,
            )
            .unwrap(),
            vec![0],
            "REQUIRED rg {rg} must be Bloom-eligible for Eq(99) OR IS NULL"
        );
        assert_eq!(
            super::row_group::probe_bloom(
                req_meta.footer_view(),
                rg,
                &mut rg_chunks,
                &eq99_or_null,
                &[false],
                &by_leaf,
                StatisticsTrustPolicy::SpecCompliant,
            )
            .unwrap(),
            super::row_group::BloomPruneDecision::Excluded,
            "REQUIRED rg {rg} must prune Eq(99) OR IS NULL via Bloom"
        );
        assert_eq!(
            super::row_group::probe_bloom(
                req_meta.footer_view(),
                rg,
                &mut rg_chunks,
                &eq1_or_null,
                &[false],
                &by_leaf,
                StatisticsTrustPolicy::SpecCompliant,
            )
            .unwrap(),
            super::row_group::BloomPruneDecision::Keep
        );
    }

    // Control: OPTIONAL INT32 with absent stats or non-zero null_count cannot
    // prune `Eq(99) OR IS NULL` via Bloom.
    let opt_leaf = SchemaType::Primitive(Arc::new(
        SchemaType::primitive_builder("x", PhysicalType::INT32)
            .with_repetition(Repetition::OPTIONAL)
            .build()
            .unwrap(),
    ));
    let opt_schema = schema_with_fields(vec![opt_leaf]);
    let opt_meta = make_reader_metadata(
        opt_schema,
        Some("par1"),
        Some(orders.clone()),
        vec![
            bloom_rg(10, None),
            bloom_rg(
                10,
                Some(Statistics::new(None, None).with_null_count(Some(1))),
            ),
        ],
        SchemaOptions::default(),
    );
    let opt_eq99_or_null = compile_for_meta(
        &opt_meta,
        &[ColumnPredicate::new(
            ColumnSelector::Leaf(0),
            ValuePredicate::Eq(ScalarValue::Int32(99)),
        )
        .or_null()
        .into()],
        false,
    );
    let mut opt_chunks = RowGroupChunkCache::new();
    for rg in 0..2usize {
        assert!(
            super::row_group::bloom_probe_targets(
                opt_meta.footer_view(),
                rg,
                &mut opt_chunks,
                &opt_eq99_or_null,
                &[false],
                StatisticsTrustPolicy::SpecCompliant,
            )
            .unwrap()
            .is_empty()
        );
        assert_eq!(
            super::row_group::probe_bloom(
                opt_meta.footer_view(),
                rg,
                &mut opt_chunks,
                &opt_eq99_or_null,
                &[false],
                &by_leaf,
                StatisticsTrustPolicy::SpecCompliant,
            )
            .unwrap(),
            super::row_group::BloomPruneDecision::Keep
        );
    }

    // (b) Narrowed INT32 -> Int8 REQUIRED column: corrupt `null_count > 0`
    // paired with bogus in-domain bounds [0, 10] discards the bounds, so
    // `domain_guard` blocks Bloom pruning (unlike the clean control RG).
    let narrow_leaf = SchemaType::Primitive(Arc::new(
        SchemaType::primitive_builder("n", PhysicalType::INT32)
            .with_repetition(Repetition::REQUIRED)
            .with_logical_type(Some(LogicalType::Integer(IntType {
                bit_width: 8,
                is_signed: true,
            })))
            .build()
            .unwrap(),
    ));
    let narrow_schema = schema_with_fields(vec![narrow_leaf]);
    assert_eq!(narrow_schema.column(0).max_def_level(), 0);
    let narrow_meta = make_reader_metadata(
        narrow_schema,
        Some("par1"),
        Some(orders),
        vec![
            // RG 0: corrupt null_count = 3 with bogus in-domain bounds [0, 10].
            bloom_rg(
                10,
                Some(
                    Statistics::new(Some(StatValue::from(0i32)), Some(StatValue::from(10i32)))
                        .with_null_count(Some(3)),
                ),
            ),
            // RG 1: clean null_count = 0 with valid in-domain bounds [0, 10].
            bloom_rg(
                10,
                Some(
                    Statistics::new(Some(StatValue::from(0i32)), Some(StatValue::from(10i32)))
                        .with_null_count(Some(0)),
                ),
            ),
        ],
        SchemaOptions::default(),
    );

    let mut narrow_chunks = RowGroupChunkCache::new();
    for null_allowed in [false, true] {
        let narrow_eq99 = compile_for_meta(
            &narrow_meta,
            &[ColumnPredicate::new(
                ColumnSelector::Leaf(0),
                ValuePredicate::Eq(ScalarValue::Int32(99)),
            )
            .with_null_allowed(null_allowed)
            .into()],
            false,
        );
        assert!(
            super::row_group::bloom_probe_targets(
                narrow_meta.footer_view(),
                0,
                &mut narrow_chunks,
                &narrow_eq99,
                &[false],
                StatisticsTrustPolicy::SpecCompliant,
            )
            .unwrap()
            .is_empty(),
            "corrupt REQUIRED narrow-int RG must fail domain_guard (null_allowed={null_allowed})"
        );
        assert_eq!(
            super::row_group::probe_bloom(
                narrow_meta.footer_view(),
                0,
                &mut narrow_chunks,
                &narrow_eq99,
                &[false],
                &by_leaf,
                StatisticsTrustPolicy::SpecCompliant,
            )
            .unwrap(),
            super::row_group::BloomPruneDecision::Keep,
            "corrupt REQUIRED narrow-int RG must not prune via Bloom (null_allowed={null_allowed})"
        );

        assert_eq!(
            super::row_group::bloom_probe_targets(
                narrow_meta.footer_view(),
                1,
                &mut narrow_chunks,
                &narrow_eq99,
                &[false],
                StatisticsTrustPolicy::SpecCompliant,
            )
            .unwrap(),
            vec![0],
            "clean REQUIRED narrow-int RG must be Bloom-eligible (null_allowed={null_allowed})"
        );
        assert_eq!(
            super::row_group::probe_bloom(
                narrow_meta.footer_view(),
                1,
                &mut narrow_chunks,
                &narrow_eq99,
                &[false],
                &by_leaf,
                StatisticsTrustPolicy::SpecCompliant,
            )
            .unwrap(),
            super::row_group::BloomPruneDecision::Excluded,
            "clean REQUIRED narrow-int RG must prune via Bloom (null_allowed={null_allowed})"
        );
    }
}

#[test]
fn row_selection_selected_bounds_all_representations_and_unaligned_bitmaps() {
    use par1_ir::bitmap::BitBuilder;

    use crate::selection::RowSelection;

    assert_eq!(RowSelection::none(0).selected_bounds(), None);
    assert_eq!(RowSelection::none(100).selected_bounds(), None);
    assert_eq!(RowSelection::all(0).selected_bounds(), None);
    assert_eq!(RowSelection::all(10).selected_bounds(), Some(0..10));
    assert_eq!(
        RowSelection::from_range(20, 4..12).selected_bounds(),
        Some(4..12)
    );
    assert_eq!(
        RowSelection::from_ranges(30, [2..5, 10..12, 20..25]).selected_bounds(),
        Some(2..25)
    );

    // Unverified bitmaps with non-zero bit offsets (3 and 7) across 64-bit word boundaries.
    for bit_offset in [0usize, 3, 7] {
        let len = 140usize;
        let total = bit_offset + len;
        let mut all_zero = BitBuilder::new(total);
        all_zero.append_n(bit_offset, true); // set bits outside the slice must be ignored
        all_zero.append_n(len, false);
        let z_raw = all_zero.finish_bit_buf();
        let z_unverified = par1_ir::BitBuf::try_new(z_raw.bits().clone(), bit_offset, len).unwrap();
        assert_eq!(
            RowSelection::from_bit_buf(z_unverified).selected_bounds(),
            None
        );

        let mut all_one = BitBuilder::new(total);
        all_one.append_n(bit_offset, false);
        all_one.append_n(len, true);
        let o_raw = all_one.finish_bit_buf();
        let o_unverified = par1_ir::BitBuf::try_new(o_raw.bits().clone(), bit_offset, len).unwrap();
        assert_eq!(
            RowSelection::from_bit_buf(o_unverified).selected_bounds(),
            Some(0..len)
        );

        for (first, last) in [(0, 0), (63, 63), (64, 64), (len - 1, len - 1), (5, 130)] {
            let mut b = BitBuilder::new(total);
            b.append_n(bit_offset, true); // garbage before offset
            for i in 0..len {
                b.append(i == first || i == last);
            }
            let raw = b.finish_bit_buf();
            let unverified = par1_ir::BitBuf::try_new(raw.bits().clone(), bit_offset, len).unwrap();
            let sel = RowSelection::from_bit_buf(unverified);
            assert_eq!(
                sel.selected_bounds(),
                Some(first..last + 1),
                "offset={bit_offset}, first={first}, last={last}"
            );
        }
    }
}

#[test]
fn virtual_pruning_static_dynamic_cross_offset_and_bounds_edge_cases() {
    use std::sync::Mutex;

    use super::row_group::prune_row_group_with_matched;
    use super::virtual_cols::{VirtualPruneOutcome, prune_virtual_row_group};
    use crate::file::footer::RowGroupChunkCache;
    use crate::filter::{col, row_group_index, row_number};
    use crate::selection::{RowSelection, SelectionRepr};
    use crate::settings::VirtualColumn;

    let schema = schema_with_fields(vec![prim_field(
        "x",
        PhysicalType::INT64,
        None,
        None,
        None,
        None,
    )]);
    let meta = make_reader_metadata(
        schema,
        None,
        None,
        vec![single_col_rg(100, None), single_col_rg(100, None)],
        SchemaOptions::default(),
    );

    let vcols = vec![
        VirtualColumn::row_number_with_offset("off_pos", 1_000),
        VirtualColumn::row_number_with_offset("off_neg", -100),
    ];
    let compile = |filters: &[ScanFilter]| {
        let ctl = CompileContext {
            parquet_schema: meta.parquet_schema(),
            mapping: meta.leaf_mapping().mapping(),
            virtual_columns: &vcols,
            utf8_replace: false,
            semantics: crate::settings::PredicateSemantics::new(),
        };
        ScanFilterPlan::compile(&ctl, filters, FilterOrder::Fixed).unwrap()
    };

    // 1. RowGroupIndex pruning across Eq/NotEq/Range/In/NotIn + rg_rows == 0 + usize::MAX.
    let rg_plan = compile(&[row_group_index().is_in([1_i64, 3_i64]).into()]);
    let mut matched = vec![false; 1];
    assert_eq!(
        prune_virtual_row_group(&rg_plan, 0, 0, 50, &mut matched),
        VirtualPruneOutcome::Excluded
    );
    assert_eq!(
        prune_virtual_row_group(&rg_plan, 1, 50, 0, &mut matched),
        VirtualPruneOutcome::Excluded
    );
    assert_eq!(
        prune_virtual_row_group(&rg_plan, usize::MAX, 0, 50, &mut matched),
        VirtualPruneOutcome::Excluded
    );
    assert_eq!(
        prune_virtual_row_group(&rg_plan, 1, 50, 50, &mut matched),
        VirtualPruneOutcome::Keep {
            static_selection: None,
            dynamic_selection: None,
        }
    );
    assert_eq!(matched, vec![true]);

    // 2. RowNumber Eq / NotEq / Range / In / NotIn with negative & positive offsets + spill.
    let neg_plan = compile(&[col("off_neg").between(-95_i64, -90_i64).into()]);
    let mut matched = vec![false; 1];
    assert_eq!(
        prune_virtual_row_group(&neg_plan, 0, 0, 20, &mut matched),
        VirtualPruneOutcome::Keep {
            static_selection: Some(RowSelection::from_range(20, 5..11)),
            dynamic_selection: None,
        }
    );
    assert_eq!(matched, vec![true]);

    // Single-row RG Eq hit -> AllMatched (`static_selection: None`); NotEq hit -> Excluded.
    let eq_plan = compile(&[row_number().eq(50_i64).into()]);
    assert_eq!(
        prune_virtual_row_group(&eq_plan, 1, 50, 1, &mut [false]),
        VirtualPruneOutcome::Keep {
            static_selection: None,
            dynamic_selection: None,
        }
    );
    let ne_plan = compile(&[row_number().ne(50_i64).into()]);
    assert_eq!(
        prune_virtual_row_group(&ne_plan, 1, 50, 1, &mut [false]),
        VirtualPruneOutcome::Excluded
    );
    assert_eq!(
        prune_virtual_row_group(&ne_plan, 1, 48, 5, &mut [false]),
        VirtualPruneOutcome::Keep {
            static_selection: Some(RowSelection::from_ranges(5, [0..2, 3..5])),
            dynamic_selection: None,
        }
    );

    // In/NotIn full RG match and dense bitmap spill.
    let full_in = compile(&[row_number().is_in([10_i64, 11, 12]).into()]);
    assert_eq!(
        prune_virtual_row_group(&full_in, 1, 10, 3, &mut [false]),
        VirtualPruneOutcome::Keep {
            static_selection: None,
            dynamic_selection: None,
        }
    );
    let full_not_in = compile(&[row_number().not_in([10_i64, 11, 12]).into()]);
    assert_eq!(
        prune_virtual_row_group(&full_not_in, 1, 10, 3, &mut [false]),
        VirtualPruneOutcome::Excluded
    );

    // Dense alternating In / NotIn over 512 rows spills to Bitmap cleanly.
    let evens: Vec<i64> = (0..512_i64).step_by(2).collect();
    let dense_in = compile(&[row_number().is_in(evens.clone()).into()]);
    let VirtualPruneOutcome::Keep {
        static_selection: Some(sel),
        ..
    } = prune_virtual_row_group(&dense_in, 0, 0, 512, &mut [false])
    else {
        panic!("expected dense selection");
    };
    assert!(matches!(sel.repr(), SelectionRepr::Bitmap(_)));
    assert_eq!(sel.selected_rows(), 256);

    let dense_not_in = compile(&[row_number().not_in(evens).into()]);
    let VirtualPruneOutcome::Keep {
        static_selection: Some(sel),
        ..
    } = prune_virtual_row_group(&dense_not_in, 0, 0, 512, &mut [false])
    else {
        panic!("expected dense complement selection");
    };
    assert!(matches!(sel.repr(), SelectionRepr::Bitmap(_)));
    assert_eq!(sel.selected_rows(), 256);

    // Direct-call i128 clamping when [rg_min, rg_max] exceeds i64::MAX.
    let clamp_in = compile(&[col("off_pos").is_in([i64::MAX - 1, i64::MAX]).into()]);
    assert_eq!(
        prune_virtual_row_group(&clamp_in, 0, i64::MAX - 500, 100, &mut [false]),
        VirtualPruneOutcome::Excluded
    );
    let clamp_not_in = compile(&[col("off_pos").not_in([i64::MAX - 1, i64::MAX]).into()]);
    assert_eq!(
        prune_virtual_row_group(&clamp_not_in, 0, i64::MAX - 500, 100, &mut [false]),
        VirtualPruneOutcome::Keep {
            static_selection: None,
            dynamic_selection: None,
        }
    );

    // 3. Cross-offset VirtualPredicate intersection & contradiction short-circuiting.
    let cross_ok = compile(&[
        col("off_pos").ge(1_010_i64).into(),
        row_number().le(15_i64).into(),
    ]);
    let mut matched = vec![false; 2];
    assert_eq!(
        prune_virtual_row_group(&cross_ok, 0, 0, 50, &mut matched),
        VirtualPruneOutcome::Keep {
            static_selection: Some(RowSelection::from_range(50, 10..16)),
            dynamic_selection: None,
        }
    );
    assert_eq!(matched, vec![true, true]);

    let cross_contra = compile(&[
        col("off_pos").eq(1_005_i64).into(),
        row_number().ge(15_i64).into(),
    ]);
    assert_eq!(
        prune_virtual_row_group(&cross_contra, 0, 0, 50, &mut [false, false]),
        VirtualPruneOutcome::Excluded
    );

    // 4. Dynamic virtual filters: never marked in `matched_filters`, and
    //    3-way static + dyn1 + dyn2 disjointness returns `DynamicExcluded`.
    struct BoxDyn(Mutex<Option<ValuePredicate>>);
    impl DynamicPredicateSource for BoxDyn {
        fn snapshot(&self) -> PredicateSnapshot {
            PredicateSnapshot::new(1, self.0.lock().unwrap().clone())
        }
    }
    let dyn1 = Arc::new(BoxDyn(Mutex::new(Some(ValuePredicate::In(Arc::from([
        ScalarValue::Int64(0),
        ScalarValue::Int64(1),
    ]))))));
    let dyn2 = Arc::new(BoxDyn(Mutex::new(Some(ValuePredicate::In(Arc::from([
        ScalarValue::Int64(1),
        ScalarValue::Int64(5),
    ]))))));
    let three_way = compile(&[
        row_number().is_in([0_i64, 5_i64]).into(),
        ScanFilter::dynamic(row_number(), dyn1),
        ScanFilter::dynamic(row_number(), dyn2),
    ]);
    let mut matched = vec![false; 3];
    assert_eq!(
        prune_virtual_row_group(&three_way, 0, 0, 10, &mut matched),
        VirtualPruneOutcome::DynamicExcluded
    );

    // Surviving dynamic snapshot narrows `dynamic_selection` without setting `matched_filters`.
    let dyn_keep = Arc::new(BoxDyn(Mutex::new(Some(ValuePredicate::Range {
        lower: Some((ScalarValue::Int64(4), true)),
        upper: Some((ScalarValue::Int64(8), true)),
    }))));
    let dyn_plan = compile(&[
        row_number().ge(2_i64).into(),
        ScanFilter::dynamic(row_number(), dyn_keep),
    ]);
    let mut matched = vec![false; 2];
    assert_eq!(
        prune_virtual_row_group(&dyn_plan, 0, 0, 10, &mut matched),
        VirtualPruneOutcome::Keep {
            static_selection: Some(RowSelection::from_range(10, 2..10)),
            dynamic_selection: Some(RowSelection::from_range(10, 4..9)),
        }
    );
    assert_eq!(matched, vec![true, false]);

    // 5. `prune_row_group_with_matched` honors `pre_matched` for static VirtualPredicate
    //    and reports AllMatched when all filters are static virtual.
    let mut cache = RowGroupChunkCache::new();
    let static_only = compile(&[row_number().between(5_i64, 15_i64).into()]);
    let pruned_matched = prune_row_group_with_matched(
        meta.footer_view(),
        0,
        &mut cache,
        &static_only,
        StatisticsTrustPolicy::SpecCompliant,
        &[true],
    )
    .unwrap();
    assert_eq!(pruned_matched.outcome, StatsPruneDecision::AllMatched);
    assert_eq!(pruned_matched.matched_filters, vec![true]);

    let pruned_unmatched = prune_row_group_with_matched(
        meta.footer_view(),
        0,
        &mut cache,
        &static_only,
        StatisticsTrustPolicy::SpecCompliant,
        &[false],
    )
    .unwrap();
    assert_eq!(pruned_unmatched.outcome, StatsPruneDecision::Partial);
    assert_eq!(pruned_unmatched.matched_filters, vec![false]);
}

#[test]
fn nullable_corrupt_null_and_nan_counts_fail_closed() {
    // 1) Row-group level: OPTIONAL INT32 with `null_count > num_values` (11 > 10)
    //    must fail closed on bounds, null_count, and all_null.
    let int_schema = schema_with_fields(vec![prim_field(
        "x",
        PhysicalType::INT32,
        None,
        None,
        None,
        None,
    )]);
    let int_orders = FileProperties::column_orders_for(&int_schema);
    let rg0_corrupt = Statistics::new(Some(StatValue::from(1i32)), Some(StatValue::from(5i32)))
        .with_null_count(Some(11));
    let int_meta = make_reader_metadata(
        Arc::clone(&int_schema),
        Some("par1"),
        Some(int_orders),
        vec![single_col_rg(10, Some(rg0_corrupt))],
        SchemaOptions::default(),
    );
    let int_descr = int_meta.parquet_schema().column(0);
    let c0 = int_meta.footer_view().row_group(0).try_column(0).unwrap();
    let r0 = resolve_row_group_stats(
        int_meta.footer().properties(),
        0,
        int_descr,
        &c0,
        StatisticsTrustPolicy::SpecCompliant,
    );
    assert_eq!(r0.null_count, None);
    assert!(!r0.all_null);
    assert!(r0.min.is_none());
    assert!(r0.max.is_none());
    for pred in [
        ValuePredicate::IsNull,
        ValuePredicate::IsNotNull,
        ValuePredicate::Eq(ScalarValue::Int32(99)),
    ] {
        assert_eq!(
            eval_single_predicate(
                &int_meta,
                0,
                pred,
                false,
                false,
                StatisticsTrustPolicy::SpecCompliant,
            ),
            PruneDecision::MayMatch
        );
    }

    // 2) Row-group level: OPTIONAL DOUBLE with `nan_count > num_values - null_count`
    //    must fail closed instead of setting `all_non_null_are_nan = true`.
    let dbl_schema = schema_with_fields(vec![prim_field(
        "f",
        PhysicalType::DOUBLE,
        None,
        None,
        None,
        None,
    )]);
    let dbl_orders = FileProperties::column_orders_for(&dbl_schema);
    let rg_bad_nan = Statistics::new(Some(StatValue::from(1.0f64)), Some(StatValue::from(2.0f64)))
        .with_null_count(Some(3))
        .with_nan_count(Some(8)); // 3 + 8 = 11 > 10
    let dbl_meta = make_reader_metadata(
        Arc::clone(&dbl_schema),
        Some("par1"),
        Some(dbl_orders),
        vec![single_col_rg(10, Some(rg_bad_nan))],
        SchemaOptions::default(),
    );
    let dbl_descr = dbl_meta.parquet_schema().column(0);
    let cf0 = dbl_meta.footer_view().row_group(0).try_column(0).unwrap();
    let rf0 = resolve_row_group_stats(
        dbl_meta.footer().properties(),
        0,
        dbl_descr,
        &cf0,
        StatisticsTrustPolicy::SpecCompliant,
    );
    assert_eq!(rf0.null_count, None);
    assert_eq!(rf0.nan_count, None);
    assert!(!rf0.all_non_null_are_nan);
    assert!(rf0.min.is_none());
    assert_eq!(
        eval_single_predicate(
            &dbl_meta,
            0,
            ValuePredicate::Eq(ScalarValue::Float64(1.5)),
            false,
            false,
            StatisticsTrustPolicy::SpecCompliant,
        ),
        PruneDecision::MayMatch
    );

    // 3) Page level: corrupt `null_count > page_value_count`, negative `null_count`,
    //    `is_null_page = true` with `null_count < page_value_count`, and
    //    `nan_count > page_value_count - null_count` all fail closed.
    let mut cib = ColumnIndexBuilder::new(PhysicalType::DOUBLE);
    // Page 0: null_count (6) > page_value_count (5)
    cib.append(
        false,
        &1.0f64.to_le_bytes(),
        &2.0f64.to_le_bytes(),
        Some(6),
        None,
    );
    // Page 1: negative null_count (-1)
    cib.append(
        false,
        &1.0f64.to_le_bytes(),
        &2.0f64.to_le_bytes(),
        Some(-1),
        None,
    );
    // Page 2: is_null_page = true contradicts null_count = 2 < page_value_count = 5
    cib.append(true, &[], &[], Some(2), None);
    // Page 3: nan_count (4) > page_value_count (5) - null_count (2) = 3
    cib.append(
        false,
        &1.0f64.to_le_bytes(),
        &2.0f64.to_le_bytes(),
        Some(2),
        Some(4),
    );
    // Page 4: is_null_page = true contradicts nan_count = 1
    cib.append(true, &[], &[], Some(5), Some(1));
    let ci = cib.build().unwrap();

    for page_idx in 0..5 {
        let p = resolve_page_stats(
            dbl_meta.footer().properties(),
            0,
            dbl_descr,
            &ci,
            page_idx,
            Some(5),
        );
        assert_eq!(p.null_count, None, "page {page_idx}");
        assert!(!p.all_null, "page {page_idx}");
        assert_eq!(p.nan_count, None, "page {page_idx}");
        assert!(!p.all_non_null_are_nan, "page {page_idx}");
        assert!(p.min.is_none(), "page {page_idx}");
        assert!(p.max.is_none(), "page {page_idx}");
    }
}

#[test]
fn float_compare_mode_stats_and_bloom_pruning_soundness_matrix() {
    use super::trust::{ResolvedStats, StatValueRef};
    use crate::file::footer::RowGroupChunkCache;
    use crate::filter::bind::target::{compile_pred_with_semantics, resolve_target};
    use par1_format::bloom_filter::Sbbf;
    use par1_kernel::bloom::hash_bytes;

    let f64_col: SchemaType = SchemaType::primitive_builder("x", PhysicalType::DOUBLE)
        .with_repetition(Repetition::OPTIONAL)
        .build()
        .unwrap()
        .into();
    let f32_col: SchemaType = SchemaType::primitive_builder("y", PhysicalType::FLOAT)
        .with_repetition(Repetition::OPTIONAL)
        .build()
        .unwrap()
        .into();
    let f16_col: SchemaType =
        SchemaType::primitive_builder("z", PhysicalType::FIXED_LEN_BYTE_ARRAY)
            .with_repetition(Repetition::OPTIONAL)
            .with_length(2)
            .with_logical_type(LogicalType::Float16)
            .build()
            .unwrap()
            .into();
    let schema = SchemaDescriptor::new(
        SchemaType::group_builder("root")
            .with_fields(vec![f64_col, f32_col, f16_col])
            .build()
            .unwrap(),
    );
    let mapping = par1_ir::schema::read::parquet_to_schema(
        &schema,
        None,
        &par1_ir::schema::read::ReadSchemaOptions::default(),
        None,
    )
    .unwrap();
    let ctl = CompileContext {
        parquet_schema: &schema,
        mapping: &mapping,
        virtual_columns: &[],
        utf8_replace: false,
        semantics: Default::default(),
    };
    let t64 = resolve_target(&ctl, &ColumnSelector::Name("x".into())).unwrap();
    let t32 = resolve_target(&ctl, &ColumnSelector::Name("y".into())).unwrap();
    let t16 = resolve_target(&ctl, &ColumnSelector::Name("z".into())).unwrap();

    let stats_f64 = |min: f64, max: f64, nan_count: Option<u64>, all_nans: bool| ResolvedStats {
        num_values: Some(10),
        null_count: Some(0),
        all_null: false,
        nan_count,
        all_non_null_are_nan: all_nans,
        min: (!all_nans).then_some(StatValueRef::Float64(min)),
        max: (!all_nans).then_some(StatValueRef::Float64(max)),
        converter_min: (!all_nans).then_some(StatValueRef::Float64(min)),
        converter_max: (!all_nans).then_some(StatValueRef::Float64(max)),
        min_synthesized: false,
        max_synthesized: false,
        geo_stats: None,
    };
    let eval = |mode: FloatOrder, pred: &ValuePredicate, st: &ResolvedStats<'_>| {
        let compiled = compile_pred_with_semantics(
            &t64,
            schema.column(0),
            false,
            mode.semantics(),
            pred,
            false,
        )
        .unwrap();
        prune_stats_pred(&compiled, st)
    };

    // Row 1: Finite Eq(v) / In(S) -> AllExcluded sound without nan_count in ALL 3 modes;
    // AllMatched requires nan_count == Some(0).
    let eq_100 = ValuePredicate::Eq(ScalarValue::Float64(100.0));
    let in_100 = ValuePredicate::In(Arc::from([
        ScalarValue::Float64(100.0),
        ScalarValue::Float64(200.0),
    ]));
    let eq_42 = ValuePredicate::Eq(ScalarValue::Float64(42.0));
    for mode in [
        FloatOrder::Ieee,
        FloatOrder::TotalOrder,
        FloatOrder::NanGreatest,
    ] {
        for pred in [&eq_100, &in_100] {
            assert_eq!(
                eval(mode, pred, &stats_f64(10.0, 50.0, None, false)),
                PruneDecision::NoMatch
            );
            assert_eq!(
                eval(mode, pred, &stats_f64(10.0, 50.0, Some(3), false)),
                PruneDecision::NoMatch
            );
            assert_eq!(
                eval(mode, pred, &stats_f64(0.0, 0.0, Some(10), true)),
                PruneDecision::NoMatch
            );
        }
        assert_eq!(
            eval(mode, &eq_42, &stats_f64(42.0, 42.0, None, false)),
            PruneDecision::MayMatch
        );
        assert_eq!(
            eval(mode, &eq_42, &stats_f64(42.0, 42.0, Some(0), false)),
            PruneDecision::AllMatch
        );
    }

    // Row 2: Finite NotEq(v) / NotIn(S) -> AllMatched sound without nan_count in ALL 3 modes;
    // AllExcluded requires nan_count == Some(0).
    let neq_100 = ValuePredicate::NotEq(ScalarValue::Float64(100.0));
    let neq_42 = ValuePredicate::NotEq(ScalarValue::Float64(42.0));
    for mode in [
        FloatOrder::Ieee,
        FloatOrder::TotalOrder,
        FloatOrder::NanGreatest,
    ] {
        assert_eq!(
            eval(mode, &neq_100, &stats_f64(10.0, 50.0, None, false)),
            PruneDecision::AllMatch
        );
        assert_eq!(
            eval(mode, &neq_42, &stats_f64(42.0, 42.0, None, false)),
            PruneDecision::MayMatch
        );
        assert_eq!(
            eval(mode, &neq_42, &stats_f64(42.0, 42.0, Some(0), false)),
            PruneDecision::NoMatch
        );
    }

    // Row 3: Bounded 2-sided Range [lo, hi] -> AllExcluded sound without nan_count in ALL 3 modes!
    let between = ValuePredicate::Range {
        lower: Some((ScalarValue::Float64(100.0), true)),
        upper: Some((ScalarValue::Float64(200.0), true)),
    };
    let inside = ValuePredicate::Range {
        lower: Some((ScalarValue::Float64(0.0), true)),
        upper: Some((ScalarValue::Float64(100.0), true)),
    };
    for mode in [
        FloatOrder::Ieee,
        FloatOrder::TotalOrder,
        FloatOrder::NanGreatest,
    ] {
        assert_eq!(
            eval(mode, &between, &stats_f64(10.0, 50.0, None, false)),
            PruneDecision::NoMatch
        );
        assert_eq!(
            eval(mode, &between, &stats_f64(10.0, 50.0, Some(2), false)),
            PruneDecision::NoMatch
        );
        assert_eq!(
            eval(mode, &inside, &stats_f64(10.0, 50.0, None, false)),
            PruneDecision::MayMatch
        );
        assert_eq!(
            eval(mode, &inside, &stats_f64(10.0, 50.0, Some(0), false)),
            PruneDecision::AllMatch
        );
    }

    // Row 4: Lower-only x >= 100.0 (excluded finites: [10, 50]; matched finites: [150, 200]).
    let ge_100 = ValuePredicate::Range {
        lower: Some((ScalarValue::Float64(100.0), true)),
        upper: None,
    };
    assert_eq!(
        eval(
            FloatOrder::Ieee,
            &ge_100,
            &stats_f64(10.0, 50.0, None, false)
        ),
        PruneDecision::NoMatch
    );
    assert_eq!(
        eval(
            FloatOrder::Ieee,
            &ge_100,
            &stats_f64(150.0, 200.0, None, false)
        ),
        PruneDecision::MayMatch
    );
    assert_eq!(
        eval(
            FloatOrder::Ieee,
            &ge_100,
            &stats_f64(150.0, 200.0, Some(0), false)
        ),
        PruneDecision::AllMatch
    );
    assert_eq!(
        eval(
            FloatOrder::TotalOrder,
            &ge_100,
            &stats_f64(10.0, 50.0, None, false)
        ),
        PruneDecision::MayMatch
    );
    assert_eq!(
        eval(
            FloatOrder::TotalOrder,
            &ge_100,
            &stats_f64(10.0, 50.0, Some(0), false)
        ),
        PruneDecision::NoMatch
    );
    assert_eq!(
        eval(
            FloatOrder::TotalOrder,
            &ge_100,
            &stats_f64(150.0, 200.0, None, false)
        ),
        PruneDecision::MayMatch
    );
    assert_eq!(
        eval(
            FloatOrder::TotalOrder,
            &ge_100,
            &stats_f64(150.0, 200.0, Some(0), false)
        ),
        PruneDecision::AllMatch
    );
    assert_eq!(
        eval(
            FloatOrder::NanGreatest,
            &ge_100,
            &stats_f64(10.0, 50.0, None, false)
        ),
        PruneDecision::MayMatch
    );
    assert_eq!(
        eval(
            FloatOrder::NanGreatest,
            &ge_100,
            &stats_f64(10.0, 50.0, Some(0), false)
        ),
        PruneDecision::NoMatch
    );
    assert_eq!(
        eval(
            FloatOrder::NanGreatest,
            &ge_100,
            &stats_f64(150.0, 200.0, None, false)
        ),
        PruneDecision::AllMatch
    );

    // Row 5: Upper-only x <= 1e308 (including the [42.0, +NaN] case!).
    let le_1e308 = ValuePredicate::Range {
        lower: None,
        upper: Some((ScalarValue::Float64(1e308), true)),
    };
    let le_5 = ValuePredicate::Range {
        lower: None,
        upper: Some((ScalarValue::Float64(5.0), true)),
    };
    assert_eq!(
        eval(FloatOrder::Ieee, &le_5, &stats_f64(10.0, 50.0, None, false)),
        PruneDecision::NoMatch
    );
    assert_eq!(
        eval(
            FloatOrder::Ieee,
            &le_1e308,
            &stats_f64(42.0, 42.0, None, false)
        ),
        PruneDecision::MayMatch
    );
    assert_eq!(
        eval(
            FloatOrder::Ieee,
            &le_1e308,
            &stats_f64(42.0, 42.0, Some(0), false)
        ),
        PruneDecision::AllMatch
    );
    assert_eq!(
        eval(
            FloatOrder::TotalOrder,
            &le_5,
            &stats_f64(10.0, 50.0, None, false)
        ),
        PruneDecision::MayMatch
    );
    assert_eq!(
        eval(
            FloatOrder::TotalOrder,
            &le_5,
            &stats_f64(10.0, 50.0, Some(0), false)
        ),
        PruneDecision::NoMatch
    );
    assert_eq!(
        eval(
            FloatOrder::TotalOrder,
            &le_1e308,
            &stats_f64(42.0, 42.0, None, false)
        ),
        PruneDecision::MayMatch
    );
    assert_eq!(
        eval(
            FloatOrder::TotalOrder,
            &le_1e308,
            &stats_f64(42.0, 42.0, Some(1), false)
        ),
        PruneDecision::MayMatch
    );
    assert_eq!(
        eval(
            FloatOrder::TotalOrder,
            &le_1e308,
            &stats_f64(42.0, 42.0, Some(0), false)
        ),
        PruneDecision::AllMatch
    );
    assert_eq!(
        eval(
            FloatOrder::NanGreatest,
            &le_5,
            &stats_f64(10.0, 50.0, None, false)
        ),
        PruneDecision::NoMatch
    );
    assert_eq!(
        eval(
            FloatOrder::NanGreatest,
            &le_1e308,
            &stats_f64(42.0, 42.0, None, false)
        ),
        PruneDecision::MayMatch
    );
    assert_eq!(
        eval(
            FloatOrder::NanGreatest,
            &le_1e308,
            &stats_f64(42.0, 42.0, Some(0), false)
        ),
        PruneDecision::AllMatch
    );

    // Row 6 & 7: Eq(NaN) and NotEq(NaN).
    let eq_nan = ValuePredicate::Eq(ScalarValue::Float64(f64::NAN));
    let neq_nan = ValuePredicate::NotEq(ScalarValue::Float64(f64::NAN));
    assert_eq!(
        eval(
            FloatOrder::TotalOrder,
            &eq_nan,
            &stats_f64(1.0, 2.0, Some(0), false)
        ),
        PruneDecision::NoMatch
    );
    assert_eq!(
        eval(
            FloatOrder::TotalOrder,
            &eq_nan,
            &stats_f64(1.0, 2.0, None, false)
        ),
        PruneDecision::MayMatch
    );
    assert_eq!(
        eval(
            FloatOrder::TotalOrder,
            &eq_nan,
            &stats_f64(0.0, 0.0, Some(10), true)
        ),
        PruneDecision::MayMatch
    );
    assert_eq!(
        eval(
            FloatOrder::TotalOrder,
            &neq_nan,
            &stats_f64(1.0, 2.0, Some(0), false)
        ),
        PruneDecision::AllMatch
    );
    assert_eq!(
        eval(
            FloatOrder::TotalOrder,
            &neq_nan,
            &stats_f64(0.0, 0.0, Some(10), true)
        ),
        PruneDecision::MayMatch
    );
    assert_eq!(
        eval(
            FloatOrder::NanGreatest,
            &eq_nan,
            &stats_f64(1.0, 2.0, Some(0), false)
        ),
        PruneDecision::NoMatch
    );
    assert_eq!(
        eval(
            FloatOrder::NanGreatest,
            &eq_nan,
            &stats_f64(0.0, 0.0, Some(10), true)
        ),
        PruneDecision::AllMatch
    );
    assert_eq!(
        eval(
            FloatOrder::NanGreatest,
            &neq_nan,
            &stats_f64(1.0, 2.0, Some(0), false)
        ),
        PruneDecision::AllMatch
    );
    assert_eq!(
        eval(
            FloatOrder::NanGreatest,
            &neq_nan,
            &stats_f64(0.0, 0.0, Some(10), true)
        ),
        PruneDecision::NoMatch
    );

    // Row 8: In([100.0, NaN]) / NotIn([100.0, NaN]).
    let in_with_nan = ValuePredicate::In(Arc::from([
        ScalarValue::Float64(100.0),
        ScalarValue::Float64(f64::NAN),
    ]));
    let not_in_with_nan = ValuePredicate::NotIn(Arc::from([
        ScalarValue::Float64(100.0),
        ScalarValue::Float64(f64::NAN),
    ]));
    assert_eq!(
        eval(
            FloatOrder::TotalOrder,
            &in_with_nan,
            &stats_f64(1.0, 2.0, Some(0), false)
        ),
        PruneDecision::NoMatch
    );
    assert_eq!(
        eval(
            FloatOrder::TotalOrder,
            &in_with_nan,
            &stats_f64(1.0, 2.0, None, false)
        ),
        PruneDecision::MayMatch
    );
    assert_eq!(
        eval(
            FloatOrder::NanGreatest,
            &in_with_nan,
            &stats_f64(100.0, 100.0, None, false)
        ),
        PruneDecision::AllMatch
    );
    assert_eq!(
        eval(
            FloatOrder::NanGreatest,
            &not_in_with_nan,
            &stats_f64(100.0, 100.0, None, false)
        ),
        PruneDecision::NoMatch
    );
    assert_eq!(
        eval(
            FloatOrder::NanGreatest,
            &not_in_with_nan,
            &stats_f64(1.0, 2.0, Some(0), false)
        ),
        PruneDecision::AllMatch
    );

    // Row 9: NaN-bounded Ranges under TotalOrder (f32 and f16 too).
    let gt_pos_inf_f32 = compile_pred_with_semantics(
        &t32,
        schema.column(1),
        false,
        FloatOrder::TotalOrder.semantics(),
        &ValuePredicate::Range {
            lower: Some((ScalarValue::Float32(f32::INFINITY), false)),
            upper: None,
        },
        false,
    )
    .unwrap();
    let f32_no_nan = ResolvedStats {
        num_values: Some(4),
        null_count: Some(0),
        all_null: false,
        nan_count: Some(0),
        all_non_null_are_nan: false,
        min: Some(StatValueRef::Float32(-1.0)),
        max: Some(StatValueRef::Float32(f32::INFINITY)),
        converter_min: Some(StatValueRef::Float32(-1.0)),
        converter_max: Some(StatValueRef::Float32(f32::INFINITY)),
        min_synthesized: false,
        max_synthesized: false,
        geo_stats: None,
    };
    let f32_maybe_nan = ResolvedStats {
        nan_count: None,
        ..f32_no_nan
    };
    assert_eq!(
        prune_stats_pred(&gt_pos_inf_f32, &f32_no_nan),
        PruneDecision::NoMatch
    );
    assert_eq!(
        prune_stats_pred(&gt_pos_inf_f32, &f32_maybe_nan),
        PruneDecision::MayMatch
    );

    let lt_pos_nan_f16 = compile_pred_with_semantics(
        &t16,
        schema.column(2),
        false,
        FloatOrder::TotalOrder.semantics(),
        &ValuePredicate::Range {
            lower: None,
            upper: Some((
                ScalarValue::Bytes(Bytes::copy_from_slice(
                    &F16::from_bits(0x7e01).to_le_bytes(),
                )),
                false,
            )),
        },
        false,
    )
    .unwrap();
    let f16_no_nan = ResolvedStats {
        num_values: Some(4),
        null_count: Some(0),
        all_null: false,
        nan_count: Some(0),
        all_non_null_are_nan: false,
        min: Some(StatValueRef::Float16(F16::from_f64(-1.0))),
        max: Some(StatValueRef::Float16(F16::from_f64(1.0))),
        converter_min: Some(StatValueRef::Float16(F16::from_f64(-1.0))),
        converter_max: Some(StatValueRef::Float16(F16::from_f64(1.0))),
        min_synthesized: false,
        max_synthesized: false,
        geo_stats: None,
    };
    let f16_maybe_nan = ResolvedStats {
        nan_count: None,
        ..f16_no_nan
    };
    assert_eq!(
        prune_stats_pred(&lt_pos_nan_f16, &f16_no_nan),
        PruneDecision::AllMatch
    );
    assert_eq!(
        prune_stats_pred(&lt_pos_nan_f16, &f16_maybe_nan),
        PruneDecision::MayMatch
    );

    // Bloom filter soundness across all 3 modes: finite Eq/In (±0.0 included) prunes;
    // Eq(NaN) / In([1.0, NaN]) never prunes.
    let mut sbbf = Sbbf::new_with_ndv_fpp(16, 0.01).unwrap();
    sbbf.insert_hash(hash_bytes(&(-0.0f64).to_le_bytes()));
    sbbf.insert_hash(hash_bytes(&42.0f64.to_le_bytes()));
    let mut rg = RowGroupMetadata::from_columns([
        {
            let mut c = ColumnChunkMetadata::new();
            c.set_num_values(2);
            c.set_bloom_filter_offset(Some(100));
            c.set_bloom_filter_length(Some(64));
            c
        },
        ColumnChunkMetadata::new(),
        ColumnChunkMetadata::new(),
    ]);
    rg.set_num_rows(2);
    let meta = make_reader_metadata(
        Arc::new(schema.clone()),
        Some("par1"),
        Some(vec![
            ColumnOrder::TYPE_DEFINED_ORDER(SortOrder::SIGNED),
            ColumnOrder::TYPE_DEFINED_ORDER(SortOrder::SIGNED),
            ColumnOrder::TYPE_DEFINED_ORDER(SortOrder::SIGNED),
        ]),
        vec![rg],
        SchemaOptions::default(),
    );
    let parquet = meta.footer_view();
    let mut rg_chunks = RowGroupChunkCache::new();
    let mut by_leaf = HashMap::new();
    by_leaf.insert(0usize, sbbf);

    for mode in [
        FloatOrder::Ieee,
        FloatOrder::TotalOrder,
        FloatOrder::NanGreatest,
    ] {
        let mctl = CompileContext {
            semantics: mode.semantics(),
            ..ctl
        };
        // +0.0 hits because -0.0 was inserted (dual probe).
        let plan_zero = ScanFilterPlan::compile(
            &mctl,
            &[ScanFilter::expr(ColumnPredicate::new(
                ColumnSelector::Name("x".into()),
                ValuePredicate::Eq(ScalarValue::Float64(0.0)),
            ))],
            FilterOrder::Fixed,
        )
        .unwrap();
        assert_eq!(
            super::row_group::probe_bloom(
                parquet,
                0,
                &mut rg_chunks,
                &plan_zero,
                &[false],
                &by_leaf,
                StatisticsTrustPolicy::SpecCompliant,
            )
            .unwrap(),
            super::row_group::BloomPruneDecision::Keep
        );
        // 999.0 misses -> Excluded in all 3 modes.
        let plan_miss = ScanFilterPlan::compile(
            &mctl,
            &[ScanFilter::expr(ColumnPredicate::new(
                ColumnSelector::Name("x".into()),
                ValuePredicate::Eq(ScalarValue::Float64(999.0)),
            ))],
            FilterOrder::Fixed,
        )
        .unwrap();
        assert_eq!(
            super::row_group::probe_bloom(
                parquet,
                0,
                &mut rg_chunks,
                &plan_miss,
                &[false],
                &by_leaf,
                StatisticsTrustPolicy::SpecCompliant,
            )
            .unwrap(),
            super::row_group::BloomPruneDecision::Excluded
        );
        // Eq(NaN) and In([999.0, NaN]) must NOT be bloom-pruned in TotalOrder or NanGreatest.
        if mode != FloatOrder::Ieee {
            for pred in [
                ValuePredicate::Eq(ScalarValue::Float64(f64::NAN)),
                ValuePredicate::In(Arc::from([
                    ScalarValue::Float64(999.0),
                    ScalarValue::Float64(f64::NAN),
                ])),
            ] {
                let plan_nan = ScanFilterPlan::compile(
                    &mctl,
                    &[ScanFilter::expr(ColumnPredicate::new(
                        ColumnSelector::Name("x".into()),
                        pred,
                    ))],
                    FilterOrder::Fixed,
                )
                .unwrap();
                assert!(
                    super::row_group::bloom_probe_targets(
                        parquet,
                        0,
                        &mut rg_chunks,
                        &plan_nan,
                        &[false],
                        StatisticsTrustPolicy::SpecCompliant,
                    )
                    .unwrap()
                    .is_empty(),
                    "NaN Eq/In must disable bloom targets in {mode:?}"
                );
                assert_eq!(
                    super::row_group::probe_bloom(
                        parquet,
                        0,
                        &mut rg_chunks,
                        &plan_nan,
                        &[false],
                        &by_leaf,
                        StatisticsTrustPolicy::SpecCompliant,
                    )
                    .unwrap(),
                    super::row_group::BloomPruneDecision::Keep,
                    "NaN Eq/In must never bloom-prune in {mode:?}"
                );
            }
        }
    }
}

#[test]
fn ieee_total_order_omitted_nan_count_never_infers_nan_free_under_total_order() {
    use crate::file::footer::RowGroupChunkCache;

    let schema = schema_with_fields(vec![prim_field(
        "f",
        PhysicalType::DOUBLE,
        None,
        None,
        None,
        None,
    )]);

    // RG 0: min = max = 42.0, null_count = 0, nan_count omitted (e.g. mixed [42.0, +NaN]).
    // RG 1: min = 1000.0, max = 2000.0, null_count = 0, nan_count omitted (e.g. [1000.0, -NaN]).
    // RG 2: min = 1000.0, max = 2000.0, null_count = 0, explicit nan_count = 0.
    let rg0_stats = Statistics::new(
        Some(StatValue::from(42.0f64)),
        Some(StatValue::from(42.0f64)),
    )
    .with_null_count(Some(0));
    let rg1_stats = Statistics::new(
        Some(StatValue::from(1000.0f64)),
        Some(StatValue::from(2000.0f64)),
    )
    .with_null_count(Some(0));
    let rg2_stats = Statistics::new(
        Some(StatValue::from(1000.0f64)),
        Some(StatValue::from(2000.0f64)),
    )
    .with_null_count(Some(0))
    .with_nan_count(Some(0));

    let mut cib = ColumnIndexBuilder::new(PhysicalType::DOUBLE);
    // Page 0: [42.0, 42.0], nan_counts omitted.
    cib.append(
        false,
        &42.0f64.to_le_bytes(),
        &42.0f64.to_le_bytes(),
        Some(0),
        None,
    );
    // Page 1: [1000.0, 2000.0], nan_counts omitted.
    cib.append(
        false,
        &1000.0f64.to_le_bytes(),
        &2000.0f64.to_le_bytes(),
        Some(0),
        None,
    );
    let mut oib = OffsetIndexBuilder::new();
    oib.append(100, 64, 4, None);
    oib.append(164, 64, 4, None);
    let mut pi = TestPageIndex::default();
    pi.col.insert((0, 0), Arc::new(cib.build().unwrap()));
    pi.off.insert((0, 0), Arc::new(oib.build()));

    let mut rg0 = RowGroupMetadata::from_columns([chunk_with_range(8, 100, 128, Some(rg0_stats))]);
    rg0.set_num_rows(8);
    let meta = make_reader_metadata(
        schema,
        Some("par1"),
        Some(vec![ColumnOrder::IEEE_754_TOTAL_ORDER]),
        vec![
            rg0,
            single_col_rg(4, Some(rg1_stats)),
            single_col_rg(4, Some(rg2_stats)),
        ],
        SchemaOptions::default(),
    )
    .with_page_index(Arc::new(pi));

    let ctl = CompileContext {
        parquet_schema: meta.parquet_schema(),
        mapping: meta.leaf_mapping().mapping(),
        virtual_columns: &[],
        utf8_replace: false,
        semantics: FloatOrder::TotalOrder.semantics(),
    };

    let parquet = meta.footer_view();
    let mut rg_chunks = RowGroupChunkCache::new();

    // 1. RG-level: f <= 1e308 on RG 0 ([42.0, 42.0], nan_count = None) MUST stay Partial
    //    (never AllMatched, because +NaN may be present and fails <= 1e308).
    let plan_le_1e308 = ScanFilterPlan::compile(
        &ctl,
        &[ScanFilter::expr(ColumnPredicate::new(
            ColumnSelector::Name("f".into()),
            ValuePredicate::Range {
                lower: None,
                upper: Some((ScalarValue::Float64(1e308), true)),
            },
        ))],
        FilterOrder::Fixed,
    )
    .unwrap();
    let p_rg0 = prune_row_group(
        parquet,
        0,
        &mut rg_chunks,
        &plan_le_1e308,
        StatisticsTrustPolicy::SpecCompliant,
    )
    .unwrap();
    assert_eq!(p_rg0.outcome, StatsPruneDecision::Partial);
    assert_eq!(p_rg0.matched_filters, vec![false]);

    // 2. RG-level: f <= 50.0 on RG 1 ([1000, 2000], nan_count = None) MUST stay Partial
    //    (because -NaN may be present and passes <= 50.0), whereas RG 2 (nan_count = 0)
    //    IS Excluded.
    let plan_le_50 = ScanFilterPlan::compile(
        &ctl,
        &[ScanFilter::expr(ColumnPredicate::new(
            ColumnSelector::Name("f".into()),
            ValuePredicate::Range {
                lower: None,
                upper: Some((ScalarValue::Float64(50.0), true)),
            },
        ))],
        FilterOrder::Fixed,
    )
    .unwrap();
    assert_eq!(
        prune_row_group(
            parquet,
            1,
            &mut rg_chunks,
            &plan_le_50,
            StatisticsTrustPolicy::SpecCompliant,
        )
        .unwrap()
        .outcome,
        StatsPruneDecision::Partial
    );
    assert_eq!(
        prune_row_group(
            parquet,
            2,
            &mut rg_chunks,
            &plan_le_50,
            StatisticsTrustPolicy::SpecCompliant,
        )
        .unwrap()
        .outcome,
        StatsPruneDecision::Excluded
    );

    // 3. Page-index level: omitted ColumnIndex::nan_counts under IEEE_754_TOTAL_ORDER
    //    MUST NOT prune page 1 ([1000, 2000]) for f <= 50.0 under TotalOrder, and MUST
    //    keep page 0 ([42, 42]) partial for f <= 1e308 (partial_selection covers all rows).
    assert_eq!(
        super::page_index::prune_pages_attached(&meta, 0, &plan_le_50, &[false], None, false),
        super::page_index::PagePruneDecision::Selection {
            selection: crate::selection::RowSelection::all(8),
            pages_skipped: 0,
        }
    );
    let page_res_1e308 = super::page_index::prune_pages(
        &meta,
        meta.page_index().unwrap().as_ref(),
        0,
        &mut rg_chunks,
        &plan_le_1e308,
        &[false],
        None,
        false,
    )
    .unwrap();
    assert_eq!(
        page_res_1e308.partial_selection,
        Some(crate::selection::RowSelection::all(8))
    );
}

#[test]
fn dynamic_filter_null_allowed_pruning_soundness() {
    use crate::file::footer::RowGroupChunkCache;
    use crate::selection::RowSelection;
    use par1_format::bloom_filter::Sbbf;
    use par1_kernel::bloom::hash_bytes;

    // 1. Row-group statistics pruning:
    //    RG 0: all-null (null_count = 10, no min/max)
    //    RG 1: mixed nulls + out-of-range values [50, 100] (null_count = 2)
    //    RG 2: unknown null_count + out-of-range values [50, 100]
    //    RG 3: zero nulls + out-of-range values [50, 100] (null_count = 0)
    let schema = schema_with_fields(vec![prim_field(
        "x",
        PhysicalType::INT32,
        None,
        None,
        None,
        None,
    )]);
    let orders = FileProperties::column_orders_for(&schema);
    let make_rg = |stats: Statistics, bloom_offset: Option<i64>| {
        let mut chunk = chunk_with_stats(10, Some(stats));
        chunk.set_bloom_filter_offset(bloom_offset);
        let mut rg = RowGroupMetadata::from_columns([chunk]);
        rg.set_num_rows(10);
        rg
    };
    let sv = |v: i32| StatValue::from_vec(v.to_le_bytes().to_vec());
    let stats_rg = vec![
        make_rg(Statistics::new(None, None).with_null_count(Some(10)), None),
        make_rg(
            Statistics::new(Some(sv(50)), Some(sv(100))).with_null_count(Some(2)),
            Some(64),
        ),
        make_rg(Statistics::new(Some(sv(50)), Some(sv(100))), Some(64)),
        make_rg(
            Statistics::new(Some(sv(50)), Some(sv(100))).with_null_count(Some(0)),
            Some(64),
        ),
    ];
    let meta = make_reader_metadata(
        Arc::clone(&schema),
        Some("par1"),
        Some(orders),
        stats_rg,
        SchemaOptions::default(),
    );
    let parquet = meta.footer_view();
    let mut rg_chunks = RowGroupChunkCache::new();

    let dyn_src = TestDynamicFilter::new();
    let lt_10 = ValuePredicate::Range {
        lower: None,
        upper: Some((ScalarValue::Int32(10), false)),
    };
    dyn_src.update_with_null_allowed(lt_10.clone(), true);
    let compiled = compile_for_meta(
        &meta,
        &[ScanFilter::dynamic(
            ColumnSelector::Name("x".into()),
            Arc::clone(&dyn_src) as Arc<dyn DynamicPredicateSource>,
        )],
        false,
    );

    // TopK `x ASC NULLS FIRST`: only RG 3 (proven zero nulls) may be pruned.
    for rg_idx in 0..3 {
        let res = prune_row_group(
            parquet,
            rg_idx,
            &mut rg_chunks,
            &compiled,
            StatisticsTrustPolicy::SpecCompliant,
        )
        .unwrap();
        assert_eq!(
            res.outcome,
            StatsPruneDecision::Partial,
            "RG {rg_idx} must not be pruned when dynamic snapshot has null_allowed=true"
        );
    }
    let rg3 = prune_row_group(
        parquet,
        3,
        &mut rg_chunks,
        &compiled,
        StatisticsTrustPolicy::SpecCompliant,
    )
    .unwrap();
    assert_eq!(rg3.outcome, StatsPruneDecision::DynamicExcluded);

    // Tighten null_allowed true -> false: all four RGs now prune cleanly.
    dyn_src.update_with_null_allowed(lt_10, false);
    for rg_idx in 0..4 {
        let res = prune_row_group(
            parquet,
            rg_idx,
            &mut rg_chunks,
            &compiled,
            StatisticsTrustPolicy::SpecCompliant,
        )
        .unwrap();
        assert_eq!(
            res.outcome,
            StatsPruneDecision::DynamicExcluded,
            "RG {rg_idx} must prune once null_allowed tightens to false"
        );
    }

    // 2. Page-index pruning with dynamic null_allowed = true vs false.
    //    2a) ColumnIndex WITH null_counts: all-null page 0 and mixed page 1 are
    //        retained under null_allowed=true, while zero-null page 2 is skipped.
    let pages_with_null_counts = vec![
        TestPage {
            null_page: true,
            min: vec![],
            max: vec![],
            null_count: Some(4),
            nan_count: None,
            rows: 4,
        },
        TestPage {
            null_page: false,
            min: 50i32.to_le_bytes().to_vec(),
            max: 100i32.to_le_bytes().to_vec(),
            null_count: Some(1),
            nan_count: None,
            rows: 4,
        },
        TestPage {
            null_page: false,
            min: 50i32.to_le_bytes().to_vec(),
            max: 100i32.to_le_bytes().to_vec(),
            null_count: Some(0),
            nan_count: None,
            rows: 4,
        },
    ];
    let (pi_meta, _, _) = build_single_leaf_page_index_meta(
        prim_field("x", PhysicalType::INT32, None, None, None, None),
        ColumnOrder::TYPE_DEFINED_ORDER(SortOrder::SIGNED),
        SchemaOptions::default(),
        BoundaryOrder::UNORDERED,
        &pages_with_null_counts,
    );
    let pi_dyn = TestDynamicFilter::new();
    let lt_10 = ValuePredicate::Range {
        lower: None,
        upper: Some((ScalarValue::Int32(10), false)),
    };
    pi_dyn.update_with_null_allowed(lt_10.clone(), true);
    let pi_compiled = compile_for_meta(
        &pi_meta,
        &[ScanFilter::dynamic(
            ColumnSelector::Name("x".into()),
            Arc::clone(&pi_dyn) as Arc<dyn DynamicPredicateSource>,
        )],
        false,
    );
    let pi_allow_null =
        super::page_index::prune_pages_attached(&pi_meta, 0, &pi_compiled, &[false], None, false);
    match pi_allow_null {
        super::page_index::PagePruneDecision::Selection {
            selection,
            pages_skipped,
        } => {
            assert_eq!(pages_skipped, 1);
            assert_eq!(
                selection,
                RowSelection::from_ranges(12, std::iter::once(0..8))
            );
        }
        other => panic!("expected pages 0..2 retained, got {other:?}"),
    }

    pi_dyn.update_with_null_allowed(lt_10.clone(), false);
    assert_eq!(
        super::page_index::prune_pages_attached(&pi_meta, 0, &pi_compiled, &[false], None, false),
        super::page_index::PagePruneDecision::AllExcluded { by_dynamic: true }
    );

    //    2b) ColumnIndex WITHOUT null_counts: null_allowed=true must retain
    //        all pages conservatively, while null_allowed=false prunes all.
    let pages_without_null_counts = vec![
        TestPage {
            null_page: false,
            min: 50i32.to_le_bytes().to_vec(),
            max: 100i32.to_le_bytes().to_vec(),
            null_count: None,
            nan_count: None,
            rows: 4,
        },
        TestPage {
            null_page: false,
            min: 50i32.to_le_bytes().to_vec(),
            max: 100i32.to_le_bytes().to_vec(),
            null_count: None,
            nan_count: None,
            rows: 4,
        },
    ];
    let (pi_unk_meta, _, _) = build_single_leaf_page_index_meta(
        prim_field("x", PhysicalType::INT32, None, None, None, None),
        ColumnOrder::TYPE_DEFINED_ORDER(SortOrder::SIGNED),
        SchemaOptions::default(),
        BoundaryOrder::UNORDERED,
        &pages_without_null_counts,
    );
    let pi_unk_dyn = TestDynamicFilter::new();
    pi_unk_dyn.update_with_null_allowed(lt_10.clone(), true);
    let pi_unk_compiled = compile_for_meta(
        &pi_unk_meta,
        &[ScanFilter::dynamic(
            ColumnSelector::Name("x".into()),
            Arc::clone(&pi_unk_dyn) as Arc<dyn DynamicPredicateSource>,
        )],
        false,
    );
    assert_eq!(
        super::page_index::prune_pages_attached(
            &pi_unk_meta,
            0,
            &pi_unk_compiled,
            &[false],
            None,
            false
        ),
        super::page_index::PagePruneDecision::Selection {
            selection: RowSelection::all(8),
            pages_skipped: 0,
        }
    );
    pi_unk_dyn.update_with_null_allowed(lt_10, false);
    assert_eq!(
        super::page_index::prune_pages_attached(
            &pi_unk_meta,
            0,
            &pi_unk_compiled,
            &[false],
            None,
            false
        ),
        super::page_index::PagePruneDecision::AllExcluded { by_dynamic: true }
    );

    // 3. Bloom filter pruning with dynamic Eq + null_allowed = true vs false.
    let mut sbbf = Sbbf::new_with_ndv_fpp(100, 0.001).unwrap();
    sbbf.insert_hash(hash_bytes(&50i32.to_le_bytes()));
    let mut by_leaf = HashMap::new();
    by_leaf.insert(0usize, sbbf);

    let bloom_dyn = TestDynamicFilter::new();
    let eq_missing = ValuePredicate::Eq(ScalarValue::Int32(777));
    bloom_dyn.update_with_null_allowed(eq_missing.clone(), true);
    let bloom_compiled = compile_for_meta(
        &meta,
        &[ScanFilter::dynamic(
            ColumnSelector::Name("x".into()),
            Arc::clone(&bloom_dyn) as Arc<dyn DynamicPredicateSource>,
        )],
        false,
    );

    // RG 1 (null_count = 2) and RG 2 (null_count = None): NOT eligible / Keep.
    for rg_idx in [1usize, 2] {
        assert!(
            super::row_group::bloom_probe_targets(
                parquet,
                rg_idx,
                &mut rg_chunks,
                &bloom_compiled,
                &[false],
                StatisticsTrustPolicy::SpecCompliant,
            )
            .unwrap()
            .is_empty()
        );
        assert_eq!(
            super::row_group::probe_bloom(
                parquet,
                rg_idx,
                &mut rg_chunks,
                &bloom_compiled,
                &[false],
                &by_leaf,
                StatisticsTrustPolicy::SpecCompliant,
            )
            .unwrap(),
            super::row_group::BloomPruneDecision::Keep
        );
    }
    // RG 3 (null_count = 0): eligible and DynamicExcluded despite null_allowed.
    assert_eq!(
        super::row_group::bloom_probe_targets(
            parquet,
            3,
            &mut rg_chunks,
            &bloom_compiled,
            &[false],
            StatisticsTrustPolicy::SpecCompliant,
        )
        .unwrap(),
        vec![0]
    );
    assert_eq!(
        super::row_group::probe_bloom(
            parquet,
            3,
            &mut rg_chunks,
            &bloom_compiled,
            &[false],
            &by_leaf,
            StatisticsTrustPolicy::SpecCompliant,
        )
        .unwrap(),
        super::row_group::BloomPruneDecision::DynamicExcluded
    );

    // Tightening null_allowed true -> false makes RG 1 and RG 2 bloom-prunable.
    bloom_dyn.update_with_null_allowed(eq_missing, false);
    for rg_idx in [1usize, 2, 3] {
        assert_eq!(
            super::row_group::probe_bloom(
                parquet,
                rg_idx,
                &mut rg_chunks,
                &bloom_compiled,
                &[false],
                &by_leaf,
                StatisticsTrustPolicy::SpecCompliant,
            )
            .unwrap(),
            super::row_group::BloomPruneDecision::DynamicExcluded
        );
    }
}

#[derive(Clone)]
struct IntervalTestPage {
    null_page: bool,
    min: i32,
    max: i32,
    null_count: Option<i64>,
    rows: i64,
}

fn build_multi_col_i32_page_index_meta(
    names: &[&str],
    col_pages: &[&[IntervalTestPage]],
) -> ParquetFile {
    assert_eq!(names.len(), col_pages.len());
    let total_rows: i64 = col_pages[0].iter().map(|p| p.rows).sum();
    let fields: Vec<SchemaType> = names
        .iter()
        .map(|name| prim_field(name, PhysicalType::INT32, None, None, None, None))
        .collect();
    let schema = schema_with_fields(fields);
    let orders = vec![ColumnOrder::TYPE_DEFINED_ORDER(SortOrder::SIGNED); names.len()];

    let mut chunks = Vec::with_capacity(names.len());
    let mut pi = TestPageIndex::default();
    let mut next_offset: i64 = 100;
    for (leaf, pages) in col_pages.iter().enumerate() {
        assert_eq!(pages.iter().map(|p| p.rows).sum::<i64>(), total_rows);
        let chunk_start = next_offset;
        let mut cib = ColumnIndexBuilder::new(PhysicalType::INT32);
        let mut oib = OffsetIndexBuilder::new();
        for p in *pages {
            if p.null_page {
                cib.append(true, &[], &[], p.null_count, None);
            } else {
                cib.append(
                    false,
                    &p.min.to_le_bytes(),
                    &p.max.to_le_bytes(),
                    p.null_count,
                    None,
                );
            }
            oib.append(next_offset, 64, p.rows, None);
            next_offset += 64;
        }
        let chunk_len = next_offset - chunk_start;
        let mut chunk = ColumnChunkMetadata::default();
        chunk.set_num_values(total_rows);
        chunk.set_data_page_offset(chunk_start);
        chunk.set_total_compressed_size(chunk_len);
        chunks.push(chunk);
        pi.col.insert((0, leaf), Arc::new(cib.build().unwrap()));
        pi.off.insert((0, leaf), Arc::new(oib.build()));
    }
    let mut rg = RowGroupMetadata::from_columns(chunks);
    rg.set_num_rows(total_rows);

    let props = FileProperties::new(2, total_rows, Some("par1".to_owned()), None, Some(orders));
    let parquet = Arc::new(DecodedFooter::new(props, schema, vec![rg].into()));
    let file_size = (next_offset as u64).saturating_add(256);
    ParquetFile::from_metadata(
        FileMetadata::from(parquet),
        file_size,
        SchemaOptions::default(),
    )
    .unwrap()
    .with_page_index(Arc::new(pi))
}

#[test]
fn page_index_interval_residuals_deduplicate_misaligned_and_coalesce_nullability() {
    use super::page_index::{IntervalAction, IntervalSpan, PagePruneDecision};
    use crate::file::footer::RowGroupChunkCache;
    use crate::filter::{FilterExpr, col};
    use crate::selection::RowSelection;

    // Misaligned pages across 40 rows:
    // `a`: [0..10) {T,F}, [10..20) {T,F,U}, [20..30) {F}, [30..40) {F}
    // `b`: [0..15) {F,U}, [15..25) {T,F}, [25..40) {T}
    let a_pages = [
        IntervalTestPage {
            null_page: false,
            min: 0,
            max: 10,
            null_count: Some(0),
            rows: 10,
        },
        IntervalTestPage {
            null_page: false,
            min: 0,
            max: 10,
            null_count: Some(2),
            rows: 10,
        },
        IntervalTestPage {
            null_page: false,
            min: 20,
            max: 30,
            null_count: Some(0),
            rows: 10,
        },
        IntervalTestPage {
            null_page: false,
            min: 20,
            max: 30,
            null_count: Some(0),
            rows: 10,
        },
    ];
    let b_pages = [
        IntervalTestPage {
            null_page: false,
            min: 20,
            max: 30,
            null_count: Some(3),
            rows: 15,
        },
        IntervalTestPage {
            null_page: false,
            min: 0,
            max: 20,
            null_count: Some(0),
            rows: 10,
        },
        IntervalTestPage {
            null_page: false,
            min: 10,
            max: 10,
            null_count: Some(0),
            rows: 15,
        },
    ];
    let meta = build_multi_col_i32_page_index_meta(&["a", "b"], &[&a_pages, &b_pages]);
    let expr: FilterExpr = col("a").eq(5_i32).or(col("b").eq(10_i32));
    let plan = compile_for_meta(&meta, &[ScanFilter::Expr(expr)], false);
    let mut chunks = RowGroupChunkCache::new();
    let res = super::page_index::prune_pages(
        &meta,
        meta.page_index().unwrap().as_ref(),
        0,
        &mut chunks,
        &plan,
        &[false],
        None,
        false,
    )
    .unwrap();

    assert!(matches!(
        res.outcome,
        PagePruneDecision::Selection {
            ref selection,
            ..
        } if *selection == RowSelection::all(40)
    ));
    assert_eq!(res.matched_expr_ids, Vec::<usize>::new());
    assert_eq!(res.interval_residuals.len(), 1);
    let iv = &res.interval_residuals[0];
    assert_eq!(iv.filter_id, 0);
    // Only 2 deduplicated residual states (`OnlyA`, `OnlyB`) despite 4 spans
    // and mixed nullable/non-nullable pages in [0..10) vs [10..15).
    assert_eq!(iv.variants.len(), 2);
    assert_eq!(
        iv.spans,
        vec![
            IntervalSpan {
                range: 0..15,
                variant: IntervalAction::EvaluateResidual(0),
            },
            IntervalSpan {
                range: 15..20,
                variant: IntervalAction::EvaluateFull,
            },
            IntervalSpan {
                range: 20..25,
                variant: IntervalAction::EvaluateResidual(1),
            },
            IntervalSpan {
                range: 25..40,
                variant: IntervalAction::AcceptAll,
            },
        ]
    );

    // Narrowing initial_selection to [25..40) marks the whole expression AllMatched.
    let init_matched = RowSelection::from_range(40, 25..40);
    let res_matched = super::page_index::prune_pages(
        &meta,
        meta.page_index().unwrap().as_ref(),
        0,
        &mut chunks,
        &plan,
        &[false],
        Some(&init_matched),
        false,
    )
    .unwrap();
    assert_eq!(res_matched.partial_selection, Some(RowSelection::none(40)));

    // Narrowing initial_selection to [0..15) yields a single-span Residual plan
    // (promoted to RG-level override with zero window splits).
    let init_only_a = RowSelection::from_range(40, 0..15);
    let res_only_a = super::page_index::prune_pages(
        &meta,
        meta.page_index().unwrap().as_ref(),
        0,
        &mut chunks,
        &plan,
        &[false],
        Some(&init_only_a),
        false,
    )
    .unwrap();
    assert_eq!(res_only_a.interval_residuals.len(), 1);
    assert_eq!(res_only_a.interval_residuals[0].variants.len(), 1);
    assert_eq!(
        res_only_a.interval_residuals[0].spans,
        vec![IntervalSpan {
            range: 0..15,
            variant: IntervalAction::EvaluateResidual(0),
        }]
    );
}

#[test]
fn page_index_interval_residuals_preserve_three_valued_not_with_nulls() {
    use super::page_index::{IntervalAction, IntervalSpan};
    use crate::file::footer::RowGroupChunkCache;
    use crate::filter::optimize::collect_expr_physical_leaves;
    use crate::filter::{FilterExpr, col};

    // 5 aligned 10-row pages testing `NOT(a = 5 AND b = 10)`:
    // Page 0: a={F} (non-null), b={T,F,U} -> AllMatched!
    // Page 1: a={F,U} (nullable!), b={T,F,U} -> MUST stay Full under NOT!
    // Page 2: a={T} (non-null [5,5]), b={T,F,U} -> Residual dropping `a`!
    // Page 3: a={U} (all-null page), b={T,F} -> Residual dropping `a`!
    // Page 4: a={T,F,U}, b={T,F,U} -> Full!
    let a_pages = [
        IntervalTestPage {
            null_page: false,
            min: 20,
            max: 30,
            null_count: Some(0),
            rows: 10,
        },
        IntervalTestPage {
            null_page: false,
            min: 20,
            max: 30,
            null_count: Some(2),
            rows: 10,
        },
        IntervalTestPage {
            null_page: false,
            min: 5,
            max: 5,
            null_count: Some(0),
            rows: 10,
        },
        IntervalTestPage {
            null_page: true,
            min: 0,
            max: 0,
            null_count: Some(10),
            rows: 10,
        },
        IntervalTestPage {
            null_page: false,
            min: 0,
            max: 10,
            null_count: Some(1),
            rows: 10,
        },
    ];
    let b_pages = [
        IntervalTestPage {
            null_page: false,
            min: 0,
            max: 20,
            null_count: Some(1),
            rows: 10,
        },
        IntervalTestPage {
            null_page: false,
            min: 0,
            max: 20,
            null_count: Some(1),
            rows: 10,
        },
        IntervalTestPage {
            null_page: false,
            min: 0,
            max: 20,
            null_count: Some(1),
            rows: 10,
        },
        IntervalTestPage {
            null_page: false,
            min: 0,
            max: 20,
            null_count: Some(0),
            rows: 10,
        },
        IntervalTestPage {
            null_page: false,
            min: 0,
            max: 20,
            null_count: Some(1),
            rows: 10,
        },
    ];
    let meta = build_multi_col_i32_page_index_meta(&["a", "b"], &[&a_pages, &b_pages]);
    let expr: FilterExpr = !(col("a").eq(5_i32).and(col("b").eq(10_i32)));
    let plan = compile_for_meta(&meta, &[ScanFilter::Expr(expr)], false);
    let mut chunks = RowGroupChunkCache::new();
    let res = super::page_index::prune_pages(
        &meta,
        meta.page_index().unwrap().as_ref(),
        0,
        &mut chunks,
        &plan,
        &[false],
        None,
        false,
    )
    .unwrap();

    assert_eq!(res.interval_residuals.len(), 1);
    let iv = &res.interval_residuals[0];
    assert_eq!(iv.variants.len(), 2);
    assert_eq!(
        iv.spans,
        vec![
            IntervalSpan {
                range: 0..10,
                variant: IntervalAction::AcceptAll,
            },
            IntervalSpan {
                range: 10..20,
                variant: IntervalAction::EvaluateFull,
            },
            IntervalSpan {
                range: 20..30,
                variant: IntervalAction::EvaluateResidual(0),
            },
            IntervalSpan {
                range: 30..40,
                variant: IntervalAction::EvaluateResidual(1),
            },
            IntervalSpan {
                range: 40..50,
                variant: IntervalAction::EvaluateFull,
            },
        ]
    );
    // Both residual variants (`a={T}` and `a={U}`) drop leaf 0 (`a`) and keep only leaf 1 (`b`).
    for v in &iv.variants {
        let mut leaves = Vec::new();
        collect_expr_physical_leaves(v.simplified(), &mut leaves);
        assert_eq!(leaves, vec![1]);
    }
}

#[test]
fn page_index_interval_residuals_fallback_on_zero_dead_pages_and_fragmentation() {
    use super::page_index::PagePruneDecision;
    use crate::file::footer::RowGroupChunkCache;
    use crate::filter::{FilterExpr, col, row_number};
    use crate::selection::RowSelection;

    // 1. Single-page `a` with `row_number() < 5 OR a == 5`:
    //    [0..5) is AllMatched and [5..20) is OnlyA, but `a`'s only page still
    //    overlaps [5..20) so zero dead pages would be skipped -> falls back cleanly.
    let single_page = [IntervalTestPage {
        null_page: false,
        min: 0,
        max: 10,
        null_count: Some(0),
        rows: 20,
    }];
    let meta_zero = build_multi_col_i32_page_index_meta(&["a"], &[&single_page]);
    let expr_zero: FilterExpr = row_number().lt(5_i64).or(col("a").eq(5_i32));
    let plan_zero = compile_for_meta(&meta_zero, &[ScanFilter::Expr(expr_zero)], false);
    let mut chunks = RowGroupChunkCache::new();
    let res_zero = super::page_index::prune_pages_with_static_selection(
        &meta_zero,
        meta_zero.page_index().unwrap().as_ref(),
        0,
        &mut chunks,
        &plan_zero,
        &[false],
        &[],
        None,
        None,
        Some((0, 20)),
        false,
    )
    .unwrap();
    assert!(res_zero.interval_residuals.is_empty());

    // 2. Exceeding MAX_EXPR_INTERVAL_VARIANTS (16): 5 columns with 32 pages
    //    covering all 32 subsets of {T,F} vs {F} (30 non-full simplified
    //    subsets > 16) -> falls back cleanly while still pruning page 0.
    let mut cols: Vec<Vec<IntervalTestPage>> = vec![Vec::new(); 5];
    for mask in 0u32..32 {
        for (bit, col_vec) in cols.iter_mut().enumerate() {
            let hot = ((mask >> bit) & 1) != 0;
            col_vec.push(IntervalTestPage {
                null_page: false,
                min: if hot { 0 } else { 100 },
                max: if hot { 10 } else { 200 },
                null_count: Some(0),
                rows: 4,
            });
        }
    }
    let slices: Vec<&[IntervalTestPage]> = cols.iter().map(Vec::as_slice).collect();
    let meta_frag = build_multi_col_i32_page_index_meta(&["c0", "c1", "c2", "c3", "c4"], &slices);
    let expr_frag: FilterExpr = col("c0")
        .eq(5_i32)
        .or(col("c1").eq(5_i32))
        .or(col("c2").eq(5_i32))
        .or(col("c3").eq(5_i32))
        .or(col("c4").eq(5_i32));
    let plan_frag = compile_for_meta(&meta_frag, &[ScanFilter::Expr(expr_frag)], false);
    let res_frag = super::page_index::prune_pages(
        &meta_frag,
        meta_frag.page_index().unwrap().as_ref(),
        0,
        &mut chunks,
        &plan_frag,
        &[false],
        None,
        false,
    )
    .unwrap();
    assert!(res_frag.interval_residuals.is_empty());
    assert!(matches!(
        res_frag.outcome,
        PagePruneDecision::Selection {
            ref selection,
            ..
        } if *selection == RowSelection::from_range(128, 4..128)
    ));
}
