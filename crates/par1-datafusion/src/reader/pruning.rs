//! Row group statistics and cast safety checks for DataFusion pruning.

use std::collections::HashSet;
use std::fmt::{self, Display};
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{Float16Type, Float32Type, Float64Type};
use arrow_array::{Array, ArrayRef, BooleanArray, PrimitiveArray, UInt64Array};
use arrow_buffer::NullBuffer;
use arrow_schema::{DataType, Schema, SchemaRef};
use datafusion_common::pruning::PruningStatistics;
use datafusion_common::tree_node::{Transformed, TreeNode};
use datafusion_common::{Column, Result, ScalarValue as DfScalarValue};
use datafusion_expr::ColumnarValue;
use datafusion_physical_expr::expressions::{CastExpr, TryCastExpr};
use datafusion_physical_expr_common::physical_expr::PhysicalExpr;
use datafusion_pruning::{PruningPredicate, PruningPredicateBuilder};
use par1_arrow::reader::{ColumnSelector, ParquetFile, StatisticsConverter, StatisticsTrustPolicy};

use crate::reader::cast::classify_cast;

/// Row group statistics for deciding which parts of a file a scan can skip.
///
/// For example, a group with a trustworthy minimum of 20 cannot satisfy
/// `id < 10`. A minimum of 5 leaves the group in the scan. The decoder
/// still has to check individual rows.
///
/// Each entry in this [`PruningStatistics`] view represents a row group in
/// [`Self::row_groups`] order. Use [`Self::for_row_groups`] for a file range.
/// For whole-file estimates, see [`crate::statistics_from_prepared_metadata`].
///
/// This view supplies bounds and counts from metadata. During a scan,
/// the decoder checks Bloom filters for eligible predicates on the
/// remaining row groups. See [`crate::Par1Options::with_bloom_filter_on_read`].
///
/// # When a bound is unknown
///
/// The default [`StatisticsTrustPolicy`] excludes unreliable bounds. Omitted
/// null counts stay unknown. A Parquet minimum or maximum can exclude NaNs
/// that participate in DataFusion comparisons, so floating-point bounds
/// require evidence that the group contains no NaNs. Row counts and null
/// counts remain usable independently.
#[derive(Debug)]
pub struct Par1PruningStatistics<'a> {
    metadata: &'a ParquetFile,
    row_groups: Vec<usize>,
    trust_policy: StatisticsTrustPolicy,
}

impl<'a> Par1PruningStatistics<'a> {
    /// Creates pruning statistics covering every row group of `metadata`.
    #[must_use]
    pub fn new(metadata: &'a ParquetFile) -> Self {
        let num_row_groups = metadata.num_row_groups();
        Self::for_row_groups(metadata, (0..num_row_groups).collect())
    }

    /// Creates pruning statistics covering the explicit `row_groups` slice, in
    /// that order.
    #[must_use]
    pub fn for_row_groups(metadata: &'a ParquetFile, row_groups: Vec<usize>) -> Self {
        Self {
            metadata,
            row_groups,
            trust_policy: StatisticsTrustPolicy::SpecCompliant,
        }
    }

    /// Configures the [`StatisticsTrustPolicy`] used by [`StatisticsConverter`].
    #[must_use]
    pub fn with_trust_policy(mut self, policy: StatisticsTrustPolicy) -> Self {
        self.trust_policy = policy;
        self
    }

    /// Returns the row-group indices represented by this statistics view.
    #[must_use]
    pub fn row_groups(&self) -> &[usize] {
        &self.row_groups
    }

    fn converter(&self, column: &Column) -> Option<StatisticsConverter<'a>> {
        StatisticsConverter::for_name(self.metadata, &column.name)
            .ok()
            .map(|c| {
                c.with_trust_policy(self.trust_policy)
                    .with_missing_null_counts_as_zero(false)
            })
    }

    /// Returns whether `row_group` is proven to contain zero `NaN` values for
    /// float leaf `leaf`, making its min/max bounds sound under Arrow's
    /// `total_cmp` float order.
    fn float_row_group_is_nan_free(&self, row_group: usize, leaf: usize) -> bool {
        if let Some(ci) = self
            .metadata
            .page_index()
            .and_then(|pi| pi.column_index(row_group, leaf))
            && let Some(nan_counts) = ci.nan_counts()
            && nan_counts.len() == ci.num_pages()
        {
            return nan_counts.iter().all(|&count| count == 0);
        }

        // Per PARQUET-2249, both `TYPE_DEFINED_ORDER` and
        // `IEEE_754_TOTAL_ORDER` exclude `NaN` from `min`/`max` when finite
        // values exist; omitted `nan_count` must never be treated as zero.
        self.metadata
            .row_group(row_group)
            .ok()
            .and_then(|rg| rg.column(ColumnSelector::Leaf(leaf)).ok())
            .and_then(|chunk| chunk.statistics()?.nan_count())
            == Some(0)
    }

    /// Returns trusted row-group minimums (`mins = true`) or maximums for
    /// `column`, with float bounds sanitized by [`Self::sanitize_float_bounds`].
    fn bounds(&self, column: &Column, mins: bool) -> Option<ArrayRef> {
        let conv = self.converter(column)?;
        if !conv.min_max_trusted() {
            return None;
        }

        let values = if mins {
            conv.row_group_mins(&self.row_groups)
        } else {
            conv.row_group_maxes(&self.row_groups)
        };

        self.sanitize_float_bounds(conv.leaf_index(), values.ok()?)
    }

    /// Masks float bounds to `NULL` for any row group whose bound is `NaN` or
    /// that is not proven NaN-free, returning `None` if no row group retains a
    /// known bound.
    fn sanitize_float_bounds(&self, leaf: usize, values: ArrayRef) -> Option<ArrayRef> {
        let must_mask = |pos: usize| -> bool {
            let rg = self.row_groups[pos];
            !self.float_row_group_is_nan_free(rg, leaf)
        };

        let sanitized = match values.data_type() {
            DataType::Float16 => mask_float_array(
                values.as_primitive::<Float16Type>(),
                |v| v.is_nan(),
                must_mask,
            ),
            DataType::Float32 => {
                mask_float_array(values.as_primitive::<Float32Type>(), f32::is_nan, must_mask)
            }
            DataType::Float64 => {
                mask_float_array(values.as_primitive::<Float64Type>(), f64::is_nan, must_mask)
            }
            _ => return Some(values),
        }
        .unwrap_or(values);

        (sanitized.null_count() < sanitized.len()).then_some(sanitized)
    }
}

fn mask_float_array<T>(
    arr: &PrimitiveArray<T>,
    is_nan: impl Fn(T::Native) -> bool,
    extra_mask: impl Fn(usize) -> bool,
) -> Option<ArrayRef>
where
    T: arrow_array::ArrowPrimitiveType,
{
    let needs_mask =
        (0..arr.len()).any(|i| arr.is_valid(i) && (is_nan(arr.value(i)) || extra_mask(i)));

    if !needs_mask {
        return None;
    }

    let nulls = NullBuffer::from_iter(
        (0..arr.len()).map(|i| arr.is_valid(i) && !is_nan(arr.value(i)) && !extra_mask(i)),
    );

    let masked = PrimitiveArray::<T>::new(arr.values().clone(), Some(nulls));
    Some(Arc::new(masked))
}

impl PruningStatistics for Par1PruningStatistics<'_> {
    fn min_values(&self, column: &Column) -> Option<ArrayRef> {
        self.bounds(column, true)
    }

    fn max_values(&self, column: &Column) -> Option<ArrayRef> {
        self.bounds(column, false)
    }

    fn num_containers(&self) -> usize {
        self.row_groups.len()
    }

    fn null_counts(&self, column: &Column) -> Option<ArrayRef> {
        let conv = self.converter(column)?;
        let counts = conv.row_group_null_counts(&self.row_groups).ok()?;
        Some(Arc::new(counts))
    }

    fn row_counts(&self) -> Option<ArrayRef> {
        let counts: UInt64Array = self
            .row_groups
            .iter()
            .map(|&rg| {
                self.metadata
                    .row_group(rg)
                    .ok()
                    .map(|m| m.num_rows() as u64)
            })
            .collect();

        Some(Arc::new(counts))
    }

    fn contained(
        &self,
        _column: &Column,
        _values: &HashSet<DfScalarValue>,
    ) -> Option<BooleanArray> {
        None
    }
}

/// Returns whether casting `from_type` to `to_type` is provably order-preserving
/// and overflow-free for min/max pruning.
///
/// Float widening is allowed because [`Par1PruningStatistics`] (and file-level
/// statistics from [`crate::statistics_from_prepared_metadata`]) mask float
/// min/max bounds unless the row group is proven NaN-free.
///
/// Guards against DataFusion `56.0.0`'s overly permissive cast pruning check,
/// which permits non-order-preserving casts such as `Int -> Boolean`,
/// `Int -> Binary`, and `Timestamp(tz) -> Date32`.
#[must_use]
pub(crate) fn is_order_preserving_cast_for_pruning(
    from_type: &DataType,
    to_type: &DataType,
) -> bool {
    // `Par1PruningStatistics` masks float bounds unless the row group is proven
    // NaN-free, so NaN-free float widening preserves order for pruning.
    classify_cast(from_type, to_type).preserves_order_with_nan_free(true)
}

/// Rewrites `expr` so any [`CastExpr`] or [`TryCastExpr`] that fails
/// [`is_order_preserving_cast_for_pruning`] is wrapped in an opaque marker
/// expression before passing to DataFusion `56.0.0`'s [`PruningPredicate`].
///
/// Wrapping only unsafe casts keeps `PruningPredicate` sound inside `AND`,
/// `OR`, and `NOT` trees while preserving pruning on all sibling conjuncts.
pub(crate) fn sanitize_expr_for_pruning(
    expr: Arc<dyn PhysicalExpr>,
    schema: &Schema,
) -> Result<Arc<dyn PhysicalExpr>> {
    let transformed = expr.transform_up(|node| {
        let cast = match node.downcast_ref::<CastExpr>() {
            Some(cast) => Some((cast.expr(), cast.cast_type())),
            None => node
                .downcast_ref::<TryCastExpr>()
                .map(|try_cast| (try_cast.expr(), try_cast.cast_type())),
        };

        if let Some((input, cast_type)) = cast
            && !is_order_preserving_cast_for_pruning(&input.data_type(schema)?, cast_type)
        {
            return Ok(Transformed::yes(
                Arc::new(OpaqueCastForPruning { inner: node }) as Arc<dyn PhysicalExpr>,
            ));
        }

        Ok(Transformed::no(node))
    })?;

    Ok(transformed.data)
}

/// Builds a DataFusion [`PruningPredicate`] after applying
/// [`sanitize_expr_for_pruning`] and configuring `max_in_list_size`.
pub(crate) fn build_pruning_predicate(
    expr: Arc<dyn PhysicalExpr>,
    schema: SchemaRef,
    max_in_list_size: usize,
) -> Result<PruningPredicate> {
    let sanitized = sanitize_expr_for_pruning(expr, schema.as_ref())?;
    PruningPredicateBuilder::new()
        .with_file_schema(schema)
        .with_max_in_list_size(max_in_list_size)
        .try_build(sanitized)
}

/// Wrapper expression that prevents DataFusion `56.0.0`'s `PruningPredicate`
/// from matching an unsafe `CastExpr`/`TryCastExpr` via downcast while keeping
/// its type and evaluation intact.
#[derive(Debug, Eq)]
struct OpaqueCastForPruning {
    inner: Arc<dyn PhysicalExpr>,
}

impl PartialEq for OpaqueCastForPruning {
    fn eq(&self, other: &Self) -> bool {
        self.inner.as_ref() == other.inner.as_ref()
    }
}

impl Hash for OpaqueCastForPruning {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.inner.hash(state);
    }
}

impl Display for OpaqueCastForPruning {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "opaque_cast({})", self.inner)
    }
}

impl PhysicalExpr for OpaqueCastForPruning {
    fn data_type(&self, input_schema: &Schema) -> Result<DataType> {
        self.inner.data_type(input_schema)
    }

    fn nullable(&self, input_schema: &Schema) -> Result<bool> {
        self.inner.nullable(input_schema)
    }

    fn evaluate(&self, batch: &arrow_array::RecordBatch) -> Result<ColumnarValue> {
        self.inner.evaluate(batch)
    }

    fn children(&self) -> Vec<&Arc<dyn PhysicalExpr>> {
        vec![&self.inner]
    }

    fn with_new_children(
        self: Arc<Self>,
        mut children: Vec<Arc<dyn PhysicalExpr>>,
    ) -> Result<Arc<dyn PhysicalExpr>> {
        let inner = children.pop().expect("OpaqueCastForPruning has one child");
        Ok(Arc::new(Self { inner }))
    }

    fn fmt_sql(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.inner.fmt_sql(f)
    }
}

#[cfg(all(test, feature = "writer"))]
mod tests {
    use arrow_array::{
        Decimal128Array, Float64Array, Int32Array, RecordBatch, StringArray,
        TimestampMicrosecondArray,
    };
    use arrow_schema::{Field, TimeUnit};
    use bytes::Bytes;
    use datafusion_expr::Operator;
    use datafusion_physical_expr::expressions::{BinaryExpr, Column as PhysColumn, Literal};
    use par1_arrow::reader::{OpenOptions, PageIndexPolicy, SchemaOptions};
    use par1_arrow::writer::{ParquetWriter, StatisticsLevel, WriteOptions};
    use par1_format::metadata::{DecodedFooter, FileMetadata, RowGroupMetadata};
    use par1_format::statistics::Statistics;
    use par1_format::types::{ColumnOrder, SortOrder};

    use super::*;

    fn write_two_rg_file(batches: &[RecordBatch], opts: WriteOptions) -> (Bytes, ParquetFile) {
        let schema = batches[0].schema();
        let mut buf = Vec::new();
        let mut writer = ParquetWriter::try_new_with(&mut buf, schema, opts).unwrap();
        for batch in batches {
            writer.write(batch).unwrap();
        }
        writer.finish().unwrap();

        let bytes = Bytes::from(buf);
        let open =
            OpenOptions::new().with_schema(SchemaOptions::new().with_force_view_types(false));

        let prepared = ParquetFile::open(&bytes, open).unwrap();
        (bytes, prepared)
    }

    #[test]
    fn prunes_int_and_decimal_row_groups() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("amount", DataType::Decimal128(10, 2), true),
        ]));

        let b1 = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(vec![1, 2, 3])),
                Arc::new(
                    Decimal128Array::from(vec![Some(100), Some(250), None])
                        .with_precision_and_scale(10, 2)
                        .unwrap(),
                ),
            ],
        )
        .unwrap();

        let b2 = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(vec![100, 200, 300])),
                Arc::new(
                    Decimal128Array::from(vec![Some(10_000), Some(20_000), Some(30_000)])
                        .with_precision_and_scale(10, 2)
                        .unwrap(),
                ),
            ],
        )
        .unwrap();

        let opts = WriteOptions::new()
            .with_max_row_group_rows(Some(3))
            .with_statistics(StatisticsLevel::Chunk);

        let (_, meta) = write_two_rg_file(&[b1, b2], opts);
        assert_eq!(meta.num_row_groups(), 2);

        let stats = Par1PruningStatistics::new(&meta);
        assert_eq!(stats.num_containers(), 2);

        // Decimal predicate: amount >= 50.00 (unscaled 5000) prunes RG 0, keeps RG 1.
        let expr: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            Arc::new(PhysColumn::new("amount", 1)),
            Operator::GtEq,
            Arc::new(Literal::new(DfScalarValue::Decimal128(Some(5000), 10, 2))),
        ));

        let pred = build_pruning_predicate(expr, Arc::clone(&schema), 20).unwrap();
        assert_eq!(pred.prune(&stats).unwrap(), vec![false, true]);
    }

    #[test]
    fn handles_float_neg_zero_and_nan_soundly() {
        let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Float64, true)]));
        // RG 0 has -0.0; RG 1 has finite values plus NaN; RG 2 has [10.0, 20.0] without NaN.
        let b0 = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Float64Array::from(vec![Some(-0.0), Some(-1.0)]))],
        )
        .unwrap();

        let b1 = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Float64Array::from(vec![
                Some(1.0),
                Some(2.0),
                Some(f64::NAN),
            ]))],
        )
        .unwrap();

        let b2 = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Float64Array::from(vec![Some(10.0), Some(20.0)]))],
        )
        .unwrap();

        let opts = WriteOptions::new()
            .with_max_row_group_rows(Some(3))
            .with_statistics(StatisticsLevel::Page);

        let (bytes, meta_no_pi) = write_two_rg_file(&[b0, b1, b2], opts);
        assert_eq!(meta_no_pi.num_row_groups(), 3);

        // When a writer omits `nan_count` (like pre-2.11 Parquet writers) and
        // no page-index `nan_counts` are loaded, float min/max return `None` so
        // NaN rows can never be falsely pruned or marked fully matched, while
        // `null_counts` and `row_counts` stay active.
        let stripped_rgs: Vec<RowGroupMetadata> = meta_no_pi
            .row_groups()
            .map(|rg| {
                let mut chunk = rg.column(ColumnSelector::Leaf(0)).unwrap().into_owned();
                let stats = chunk.statistics().unwrap().clone().with_nan_count(None);
                chunk.set_statistics(Some(stats));
                let mut out = RowGroupMetadata::new();
                out.set_num_rows(rg.num_rows());
                out.set_total_byte_size(rg.total_byte_size());
                out.set_columns(vec![chunk]);
                out
            })
            .collect();

        for column_order in [
            ColumnOrder::TYPE_DEFINED_ORDER(SortOrder::SIGNED),
            ColumnOrder::IEEE_754_TOTAL_ORDER,
        ] {
            let props_no_nan = meta_no_pi
                .properties()
                .clone()
                .with_column_orders(Some(vec![column_order]));

            let footer = DecodedFooter::new(
                props_no_nan,
                Arc::clone(meta_no_pi.footer().schema_ptr()),
                Arc::from(stripped_rgs.clone()),
            );
            let meta_without_nan_counts = ParquetFile::from_metadata(
                FileMetadata::from(footer),
                meta_no_pi.file_size(),
                SchemaOptions::new(),
            )
            .unwrap();

            let stats_unknown_nan = Par1PruningStatistics::new(&meta_without_nan_counts);
            assert!(
                stats_unknown_nan
                    .min_values(&Column::from_name("x"))
                    .is_none(),
                "missing nan_count must mask min_values under {column_order:?}"
            );
            assert!(
                stats_unknown_nan
                    .max_values(&Column::from_name("x"))
                    .is_none(),
                "missing nan_count must mask max_values under {column_order:?}"
            );
            assert!(
                stats_unknown_nan
                    .null_counts(&Column::from_name("x"))
                    .is_some()
            );
            assert!(stats_unknown_nan.row_counts().is_some());
        }

        // When `nan_count` / page-index `nan_counts` prove RG 0 and RG 2 have
        // zero NaNs while RG 1 has 1 NaN, RG 0 and RG 2 retain bounds and RG 1
        // is masked to NULL.
        let open_with_pi = OpenOptions::new()
            .with_page_index(PageIndexPolicy::Optional)
            .with_schema(SchemaOptions::new().with_force_view_types(false));

        let meta_with_pi = ParquetFile::open(&bytes, open_with_pi).unwrap();
        for stats in [
            Par1PruningStatistics::new(&meta_no_pi),
            Par1PruningStatistics::new(&meta_with_pi),
        ] {
            // `x = +0.0` MUST NOT prune RG 0 containing `-0.0` (max widened from -0.0 to +0.0).
            let eq_zero: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
                Arc::new(PhysColumn::new("x", 0)),
                Operator::Eq,
                Arc::new(Literal::new(DfScalarValue::Float64(Some(0.0)))),
            ));

            let pred = build_pruning_predicate(eq_zero, Arc::clone(&schema), 20).unwrap();
            // RG 0 kept (-0.0 == +0.0), RG 1 kept (nan_count > 0 masks bounds), RG 2 pruned.
            assert_eq!(pred.prune(&stats).unwrap(), vec![true, true, false]);

            // `x > 5.0` MUST NOT prune RG 1 because +NaN > 5.0 in DataFusion totalOrder.
            let gt_five: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
                Arc::new(PhysColumn::new("x", 0)),
                Operator::Gt,
                Arc::new(Literal::new(DfScalarValue::Float64(Some(5.0)))),
            ));

            let pred = build_pruning_predicate(gt_five, Arc::clone(&schema), 20).unwrap();
            assert_eq!(pred.prune(&stats).unwrap(), vec![false, true, true]);
        }
    }

    #[test]
    fn truncated_string_stats_prune_outside_and_keep_inside() {
        let schema = Arc::new(Schema::new(vec![Field::new("s", DataType::Utf8, false)]));
        let long_a = format!("{}_tail1", "a".repeat(80));
        let long_a2 = format!("{}_tail2", "a".repeat(80));
        let long_z = format!("{}_tail9", "z".repeat(80));
        let b0 = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(StringArray::from(vec![
                long_a.as_str(),
                long_a2.as_str(),
            ]))],
        )
        .unwrap();

        let b1 = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(StringArray::from(vec![long_z.as_str()]))],
        )
        .unwrap();

        let opts = WriteOptions::new()
            .with_max_row_group_rows(Some(2))
            .with_statistics(StatisticsLevel::Chunk)
            .with_statistics_truncate_length(Some(16));

        let (_, meta) = write_two_rg_file(&[b0, b1], opts);
        let stats = Par1PruningStatistics::new(&meta);

        let expr: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            Arc::new(PhysColumn::new("s", 0)),
            Operator::Eq,
            Arc::new(Literal::new(DfScalarValue::Utf8(Some(long_a2)))),
        ));

        let pred = build_pruning_predicate(expr, Arc::clone(&schema), 20).unwrap();
        assert_eq!(pred.prune(&stats).unwrap(), vec![true, false]);
    }

    #[test]
    fn missing_null_counts_remain_unknown_not_zero() {
        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, true)]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int32Array::from(vec![Some(1), Some(5), Some(10)]))],
        )
        .unwrap();

        let (_, meta) = write_two_rg_file(
            &[batch],
            WriteOptions::new().with_statistics(StatisticsLevel::Chunk),
        );

        // Strip `null_count` from the written row group's column statistics.
        let orig_rg = meta.row_group(0).unwrap();
        let mut stripped_chunk = orig_rg
            .column(ColumnSelector::Leaf(0))
            .unwrap()
            .into_owned();
        let orig_stats = stripped_chunk.statistics().unwrap();
        let stats_without_null_count =
            Statistics::new(orig_stats.min().cloned(), orig_stats.max().cloned());

        stripped_chunk.set_statistics(Some(stats_without_null_count));
        let mut stripped_rg = RowGroupMetadata::new();
        stripped_rg.set_num_rows(orig_rg.num_rows());
        stripped_rg.set_total_byte_size(orig_rg.total_byte_size());
        stripped_rg.set_columns(vec![stripped_chunk]);

        let footer = DecodedFooter::new(
            meta.properties().clone(),
            Arc::clone(meta.footer().schema_ptr()),
            Arc::from([stripped_rg]),
        );

        let prepared = ParquetFile::from_metadata(
            FileMetadata::from(footer),
            meta.file_size(),
            SchemaOptions::new(),
        )
        .unwrap();

        let pruning_stats = Par1PruningStatistics::new(&prepared);
        let nulls = pruning_stats.null_counts(&Column::from_name("a")).unwrap();
        let nulls = nulls.as_any().downcast_ref::<UInt64Array>().unwrap();
        assert_eq!(nulls.len(), 1);
        assert!(nulls.is_null(0));

        // `a IS NULL` MUST NOT prune the row group when null_count is missing!
        let is_null: Arc<dyn PhysicalExpr> =
            Arc::new(datafusion_physical_expr::expressions::IsNullExpr::new(
                Arc::new(PhysColumn::new("a", 0)),
            ));

        let pred =
            build_pruning_predicate(is_null, Arc::clone(prepared.arrow_schema()), 20).unwrap();

        assert_eq!(pred.prune(&pruning_stats).unwrap(), vec![true]);
    }

    #[test]
    fn guards_datafusion_56_unsafe_cast_pruning_bugs() {
        // 1. `CAST(i AS BOOLEAN) = false` on [-1, 0, 1] MUST NOT prune (min=-1 -> true, max=1 -> true!).
        let int_schema = Arc::new(Schema::new(vec![Field::new("i", DataType::Int32, false)]));
        let b = RecordBatch::try_new(
            Arc::clone(&int_schema),
            vec![Arc::new(Int32Array::from(vec![-1, 0, 1]))],
        )
        .unwrap();

        let (_, meta) = write_two_rg_file(
            &[b],
            WriteOptions::new().with_statistics(StatisticsLevel::Chunk),
        );

        let stats = Par1PruningStatistics::new(&meta);

        let cast_to_bool: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            Arc::new(CastExpr::new(
                Arc::new(PhysColumn::new("i", 0)),
                DataType::Boolean,
                None,
            )),
            Operator::Eq,
            Arc::new(Literal::new(DfScalarValue::Boolean(Some(false)))),
        ));

        let pred = build_pruning_predicate(cast_to_bool, Arc::clone(&int_schema), 20).unwrap();
        assert_eq!(pred.prune(&stats).unwrap(), vec![true]);

        // 2. `Timestamp(us, Some("America/New_York")) -> Date32` is blocked as non-order-preserving.
        assert!(!is_order_preserving_cast_for_pruning(
            &DataType::Timestamp(TimeUnit::Microsecond, Some("America/New_York".into())),
            &DataType::Date32,
        ));
        assert!(!is_order_preserving_cast_for_pruning(
            &DataType::Int32,
            &DataType::Boolean,
        ));
        assert!(!is_order_preserving_cast_for_pruning(
            &DataType::Int32,
            &DataType::Binary,
        ));
        assert!(!is_order_preserving_cast_for_pruning(
            &DataType::Int64,
            &DataType::Int32,
        ));
        assert!(!is_order_preserving_cast_for_pruning(
            &DataType::Date32,
            &DataType::Timestamp(TimeUnit::Nanosecond, None),
        ));

        // 3. Widening Int32 -> Int64 IS safe and still prunes!
        let cast_to_i64: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            Arc::new(CastExpr::new(
                Arc::new(PhysColumn::new("i", 0)),
                DataType::Int64,
                None,
            )),
            Operator::Gt,
            Arc::new(Literal::new(DfScalarValue::Int64(Some(10)))),
        ));

        let pred = build_pruning_predicate(cast_to_i64, Arc::clone(&int_schema), 20).unwrap();
        assert_eq!(pred.prune(&stats).unwrap(), vec![false]);

        // 4. Timestamp(TZ) -> Date32 does not falsely prune when wrapped.
        let ts_schema = Arc::new(Schema::new(vec![Field::new(
            "ts",
            DataType::Timestamp(TimeUnit::Microsecond, Some("America/New_York".into())),
            false,
        )]));

        let ts_batch = RecordBatch::try_new(
            Arc::clone(&ts_schema),
            vec![Arc::new(
                TimestampMicrosecondArray::from(vec![1_700_000_000_000_000])
                    .with_timezone("America/New_York"),
            )],
        )
        .unwrap();

        let (_, ts_meta) = write_two_rg_file(
            &[ts_batch],
            WriteOptions::new().with_statistics(StatisticsLevel::Chunk),
        );

        let ts_stats = Par1PruningStatistics::new(&ts_meta);
        let ts_cast: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            Arc::new(CastExpr::new(
                Arc::new(PhysColumn::new("ts", 0)),
                DataType::Date32,
                None,
            )),
            Operator::Eq,
            Arc::new(Literal::new(DfScalarValue::Date32(Some(0)))),
        ));

        let pred = build_pruning_predicate(ts_cast, Arc::clone(&ts_schema), 20).unwrap();
        assert_eq!(pred.prune(&ts_stats).unwrap(), vec![true]);

        // 5. Float widening is allowed for pruning because `Par1PruningStatistics`
        // masks float bounds unless a row group is proven NaN-free.
        assert!(is_order_preserving_cast_for_pruning(
            &DataType::Float16,
            &DataType::Float32,
        ));
        assert!(is_order_preserving_cast_for_pruning(
            &DataType::Float16,
            &DataType::Float64,
        ));
        assert!(is_order_preserving_cast_for_pruning(
            &DataType::Float32,
            &DataType::Float64,
        ));

        let f32_schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Float32, false)]));
        let f32_rg0 = RecordBatch::try_new(
            Arc::clone(&f32_schema),
            vec![Arc::new(arrow_array::Float32Array::from(vec![
                1.0_f32, 2.0_f32,
            ]))],
        )
        .unwrap();
        let f32_rg1 = RecordBatch::try_new(
            Arc::clone(&f32_schema),
            vec![Arc::new(arrow_array::Float32Array::from(vec![
                1.0_f32,
                f32::NAN,
            ]))],
        )
        .unwrap();
        let (_, f32_meta) = write_two_rg_file(
            &[f32_rg0, f32_rg1],
            WriteOptions::new()
                .with_max_row_group_rows(Some(2))
                .with_statistics(StatisticsLevel::Chunk),
        );
        let f32_stats = Par1PruningStatistics::new(&f32_meta);
        let cast_f32_gt_ten: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            Arc::new(CastExpr::new(
                Arc::new(PhysColumn::new("x", 0)),
                DataType::Float64,
                None,
            )),
            Operator::Gt,
            Arc::new(Literal::new(DfScalarValue::Float64(Some(10.0)))),
        ));
        let pred = build_pruning_predicate(cast_f32_gt_ten, f32_schema, 20).unwrap();
        // RG0 is NaN-free with max 2.0 -> pruned; RG1 contains NaN -> kept.
        assert_eq!(pred.prune(&f32_stats).unwrap(), vec![false, true]);
    }
}
