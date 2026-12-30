//! File-level statistics and sort-ordering inference from [`ParquetFile`].

use std::sync::Arc;

use arrow_array::{Array, ArrayRef};
use arrow_schema::{DataType, SchemaRef, SortOptions};
use datafusion_common::{ColumnStatistics, Result, ScalarValue, Statistics, stats::Precision};
use datafusion_physical_expr::expressions::Column;
use datafusion_physical_expr_common::sort_expr::{LexOrdering, PhysicalSortExpr};
use par1_arrow::reader::{ColumnSelector, ParquetFile, StatisticsConverter};

use crate::options::Par1Options;
use crate::reader::cast::{CastProperties, classify_cast};
use crate::reader::schema::unwrap_dictionary_type;

/// Computes whole-file [`Statistics`] in table column order.
///
/// Pass the result of [`crate::load_metadata`] to reuse a parsed footer.
/// Missing columns contribute nulls. For pruning individual row groups,
/// use [`crate::Par1PruningStatistics`].
pub fn statistics_from_prepared_metadata(
    prepared: &ParquetFile,
    table_schema: &SchemaRef,
    options: &Par1Options,
) -> Result<Statistics> {
    let num_rgs = prepared.num_row_groups();
    let rg_indices: Vec<usize> = (0..num_rgs).collect();
    let total_rows = usize::try_from(prepared.num_rows()).unwrap_or(usize::MAX);
    let total_uncompressed: usize = prepared
        .row_groups()
        .map(|rg| usize::try_from(rg.total_byte_size()).unwrap_or(0))
        .fold(0_usize, usize::saturating_add);

    let mut column_statistics = Vec::with_capacity(table_schema.fields().len());
    for field in table_schema.fields() {
        let col_stats = if let Ok(conv) = StatisticsConverter::for_name(prepared, field.name()) {
            let conv = conv
                .with_trust_policy(options.statistics_trust_policy())
                .with_missing_null_counts_as_zero(false);

            extract_column_statistics(prepared, &conv, &rg_indices, field.data_type(), total_rows)?
        } else if prepared
            .arrow_schema()
            .field_with_name(field.name())
            .is_ok()
        {
            // Column is present in this file as a non-primitive (nested) type
            // such as List, Struct, or Map; leaf statistics do not describe
            // top-level null counts or bounds.
            ColumnStatistics::new_unknown()
        } else {
            // Column absent from this file: every row materializes as NULL.
            ColumnStatistics {
                null_count: Precision::Exact(total_rows),
                ..ColumnStatistics::new_unknown()
            }
        };

        column_statistics.push(col_stats);
    }

    Ok(Statistics {
        num_rows: Precision::Exact(total_rows),
        total_byte_size: Precision::Inexact(total_uncompressed),
        column_statistics,
    })
}

fn extract_column_statistics(
    prepared: &ParquetFile,
    conv: &StatisticsConverter<'_>,
    rg_indices: &[usize],
    target_type: &DataType,
    total_rows: usize,
) -> Result<ColumnStatistics> {
    if rg_indices.is_empty() {
        return Ok(ColumnStatistics {
            null_count: Precision::Exact(0),
            byte_size: Precision::Exact(0),
            ..ColumnStatistics::new_unknown()
        });
    }

    // Null counts: exact sum only if every row group records null_count.
    let null_count = match conv.row_group_null_counts(rg_indices) {
        Ok(counts) if counts.null_count() == 0 => {
            let sum: u64 = counts.values().iter().copied().sum();
            usize::try_from(sum).map_or(Precision::Absent, Precision::Exact)
        }
        _ => Precision::Absent,
    };

    // Distinct count: single-RG metadata is reported as Inexact because
    // Parquet distinct_count is not guaranteed exact across writers, float
    // canonicalization, or table-schema type coercions.
    let distinct_count = if rg_indices.len() == 1
        && let Ok(counts) = conv.row_group_distinct_counts(rg_indices)
        && counts.is_valid(0)
    {
        usize::try_from(counts.value(0)).map_or(Precision::Absent, Precision::Inexact)
    } else {
        Precision::Absent
    };

    // Min/max bounds: require trusted order, matching Arrow type (no cast
    // needed), and NaN-free proof for floating-point columns.
    let leaf = conv.leaf_index();
    let leaf_type = unwrap_dictionary_type(conv.arrow_field().data_type());
    let types_match = leaf_type == unwrap_dictionary_type(target_type);
    let float_safe =
        !leaf_type.is_floating() || all_row_groups_nan_free(prepared, leaf, rg_indices);

    let assume_exact_when_absent = matches!(
        prepared.parquet_schema().column(leaf).physical_type(),
        par1_format::types::PhysicalType::BOOLEAN
            | par1_format::types::PhysicalType::INT32
            | par1_format::types::PhysicalType::INT64
    );

    let (min_value, max_value) = if conv.min_max_trusted() && types_match && float_safe {
        let min_val = aggregate_extremum(
            prepared,
            leaf,
            rg_indices,
            conv.row_group_mins(rg_indices).ok().as_ref(),
            conv.row_group_is_min_exact(rg_indices).ok().as_ref(),
            assume_exact_when_absent,
            true,
        );

        let max_val = aggregate_extremum(
            prepared,
            leaf,
            rg_indices,
            conv.row_group_maxes(rg_indices).ok().as_ref(),
            conv.row_group_is_max_exact(rg_indices).ok().as_ref(),
            assume_exact_when_absent,
            false,
        );

        (min_val, max_val)
    } else {
        (Precision::Absent, Precision::Absent)
    };

    let byte_size = if let Some(width) = target_type.primitive_width() {
        width
            .checked_mul(total_rows)
            .map_or(Precision::Absent, Precision::Exact)
    } else {
        let uncompressed: usize = rg_indices
            .iter()
            .filter_map(|&rg| {
                let rg_meta = prepared.row_group(rg).ok()?;
                rg_meta.column(ColumnSelector::Leaf(leaf)).ok()
            })
            .map(|c| usize::try_from(c.total_uncompressed_size()).unwrap_or(0))
            .fold(0_usize, usize::saturating_add);

        if uncompressed > 0 {
            Precision::Inexact(uncompressed)
        } else {
            Precision::Absent
        }
    };

    Ok(ColumnStatistics {
        null_count,
        max_value,
        min_value,
        sum_value: Precision::Absent,
        distinct_count,
        byte_size,
    })
}

fn all_row_groups_nan_free(prepared: &ParquetFile, leaf: usize, rg_indices: &[usize]) -> bool {
    rg_indices.iter().all(|&rg| {
        if let Some(ci) = prepared
            .page_index()
            .and_then(|pi| pi.column_index(rg, leaf))
            && let Some(nans) = ci.nan_counts()
            && nans.len() == ci.num_pages()
        {
            return nans.iter().all(|&c| c == 0);
        }

        // Both `TYPE_DEFINED_ORDER` and `IEEE_754_TOTAL_ORDER` exclude `NaN`
        // from `min`/`max` when finite values exist; omitted `nan_count` must
        // never be treated as zero.
        prepared
            .row_group(rg)
            .ok()
            .and_then(|r| r.column(ColumnSelector::Leaf(leaf)).ok())
            .and_then(|c| c.statistics()?.nan_count())
            == Some(0)
    })
}

fn row_group_is_empty_or_all_null(prepared: &ParquetFile, rg: usize, leaf: usize) -> bool {
    let Ok(rg_meta) = prepared.row_group(rg) else {
        return false;
    };

    if rg_meta.num_rows() == 0 {
        return true;
    }

    let Ok(col) = rg_meta.column(ColumnSelector::Leaf(leaf)) else {
        return false;
    };

    let Ok(num_values) = u64::try_from(col.num_values()) else {
        return false;
    };

    col.statistics()
        .and_then(|s| s.null_count())
        .is_some_and(|nulls| nulls >= num_values)
}

fn aggregate_extremum(
    prepared: &ParquetFile,
    leaf: usize,
    rg_indices: &[usize],
    values: Option<&ArrayRef>,
    exact_flags: Option<&arrow_array::BooleanArray>,
    assume_exact_when_absent: bool,
    is_min: bool,
) -> Precision<ScalarValue> {
    let Some(arr) = values else {
        return Precision::Absent;
    };

    if arr.is_empty() || arr.len() != rg_indices.len() {
        return Precision::Absent;
    }

    let mut best: Option<(ScalarValue, bool)> = None;
    for (i, &rg) in rg_indices.iter().enumerate() {
        if arr.is_null(i) {
            if row_group_is_empty_or_all_null(prepared, rg, leaf) {
                continue;
            }

            return Precision::Absent;
        }

        let Ok(scalar) = ScalarValue::try_from_array(arr.as_ref(), i) else {
            return Precision::Absent;
        };

        if scalar.is_null() {
            if row_group_is_empty_or_all_null(prepared, rg, leaf) {
                continue;
            }

            return Precision::Absent;
        }

        if matches!(
            scalar,
            ScalarValue::Float16(Some(v)) if v.is_nan()
        ) || matches!(
            scalar,
            ScalarValue::Float32(Some(v)) if v.is_nan()
        ) || matches!(
            scalar,
            ScalarValue::Float64(Some(v)) if v.is_nan()
        ) {
            return Precision::Absent;
        }

        let rg_exact = match exact_flags {
            Some(flags) if i < flags.len() && flags.is_valid(i) => flags.value(i),
            _ => assume_exact_when_absent,
        };

        best = Some(match best {
            None => (scalar, rg_exact),
            Some((cur, cur_exact)) => match scalar.partial_cmp(&cur) {
                Some(std::cmp::Ordering::Less) if is_min => (scalar, rg_exact),
                Some(std::cmp::Ordering::Greater) if !is_min => (scalar, rg_exact),
                Some(std::cmp::Ordering::Equal) => (cur, cur_exact || rg_exact),
                Some(_) => (cur, cur_exact),
                None => return Precision::Absent,
            },
        });
    }

    match best {
        Some((val, true)) => Precision::Exact(val),
        Some((val, false)) => Precision::Inexact(val),
        None => Precision::Absent,
    }
}

/// Extracts a file-level [`LexOrdering`] from Parquet row-group
/// `sorting_columns` when every row group agrees and (for multi-row-group
/// files) row-group boundaries do not overlap out of order.
#[must_use]
pub fn ordering_from_prepared_metadata(
    prepared: &ParquetFile,
    table_schema: &SchemaRef,
) -> Option<LexOrdering> {
    let num_rgs = prepared.num_row_groups();
    let first_rg = prepared.row_group(0).ok()?;
    let first_sc = first_rg.sorting_columns()?;
    if first_sc.is_empty() {
        return None;
    }

    // Every row group must carry the same sorting_columns specification.
    if prepared
        .row_groups()
        .skip(1)
        .any(|rg| rg.sorting_columns() != Some(first_sc))
    {
        return None;
    }

    let schema_descr = prepared.parquet_schema();
    let all_rg_indices: Vec<usize> = (0..num_rgs).collect();
    let mut sort_exprs = Vec::with_capacity(first_sc.len());
    for sc in first_sc {
        let leaf = usize::try_from(sc.column_idx()).ok()?;
        let col_descr = schema_descr.columns().get(leaf)?;
        // Only top-level flat columns map directly to `Column` sort exprs.
        if col_descr.path().parts().len() != 1 || col_descr.max_rep_level() > 0 {
            break;
        }

        let col_name = col_descr.path().parts()[0].as_str();
        let Ok(table_idx) = table_schema.index_of(col_name) else {
            break;
        };
        let table_field_type = table_schema.field(table_idx).data_type();
        let leaf_type = prepared
            .leaf_mapping()
            .arrow_field_for_leaf(leaf)?
            .data_type();

        let cast_props = classify_cast(leaf_type, table_field_type);
        let nan_free = matches!(cast_props, CastProperties::StrictlyMonotonicWhenNanFree)
            && all_row_groups_nan_free(prepared, leaf, &all_rg_indices);
        if !cast_props.preserves_order_with_nan_free(nan_free) {
            break;
        }

        sort_exprs.push(PhysicalSortExpr::new(
            Arc::new(Column::new(col_name, table_idx)),
            SortOptions {
                descending: sc.descending(),
                nulls_first: sc.nulls_first(),
            },
        ));

        // Weakly monotonic casts (for example timestamp coarsening or naive
        // timestamp to date) can map distinct physical values to the same
        // logical value, breaking the ordering of any subsequent tie-breaker
        // keys.
        if !cast_props.is_strictly_monotonic_with_nan_free(nan_free) {
            break;
        }
    }

    if sort_exprs.is_empty() {
        return None;
    }

    // For multi-row-group files, verify adjacent row groups are non-overlapping
    // on the leading sort column before advertising file-wide ordering.
    // Non-strict equality at any boundary (`prev_max == cur_min`) proves the
    // leading column is ordered but does not prove secondary tie-breaker columns
    // are ordered across row groups, so truncate to the leading column.
    if num_rgs > 1 {
        let lead = &first_sc[0];
        let leaf = usize::try_from(lead.column_idx()).ok()?;
        match row_groups_monotone_on_leaf(prepared, leaf, lead.descending()) {
            CrossRgOrder::NotOrdered => return None,
            CrossRgOrder::Weak => sort_exprs.truncate(1),
            CrossRgOrder::Strict => {}
        }
    }

    LexOrdering::new(sort_exprs)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CrossRgOrder {
    NotOrdered,
    Weak,
    Strict,
}

fn row_groups_monotone_on_leaf(
    prepared: &ParquetFile,
    leaf: usize,
    descending: bool,
) -> CrossRgOrder {
    let Ok(conv) = StatisticsConverter::try_new(prepared, leaf) else {
        return CrossRgOrder::NotOrdered;
    };

    if !conv.min_max_trusted() {
        return CrossRgOrder::NotOrdered;
    }

    let rg_indices: Vec<usize> = (0..prepared.num_row_groups()).collect();
    // Parquet min/max omit NaN unless proven NaN-free, so unsorted NaNs could
    // violate DataFusion's TotalOrder across row groups.
    if unwrap_dictionary_type(conv.arrow_field().data_type()).is_floating()
        && !all_row_groups_nan_free(prepared, leaf, &rg_indices)
    {
        return CrossRgOrder::NotOrdered;
    }

    let (Ok(mins), Ok(maxes), Ok(nulls)) = (
        conv.row_group_mins(&rg_indices),
        conv.row_group_maxes(&rg_indices),
        conv.row_group_null_counts(&rg_indices),
    ) else {
        return CrossRgOrder::NotOrdered;
    };

    // Require zero nulls across row groups when proving cross-RG monotonicity
    // from min/max alone.
    if nulls.null_count() > 0 || nulls.values().iter().any(|&n| n > 0) {
        return CrossRgOrder::NotOrdered;
    }

    if mins.null_count() > 0 || maxes.null_count() > 0 {
        return CrossRgOrder::NotOrdered;
    }

    let mut all_strict = true;
    for i in 1..rg_indices.len() {
        // Ascending requires `prev_max <= cur_min`; descending requires
        // `cur_max <= prev_min`.
        let (upper_rg, lower_rg) = if descending { (i, i - 1) } else { (i - 1, i) };
        let (Ok(upper), Ok(lower)) = (
            ScalarValue::try_from_array(maxes.as_ref(), upper_rg),
            ScalarValue::try_from_array(mins.as_ref(), lower_rg),
        ) else {
            return CrossRgOrder::NotOrdered;
        };

        if upper > lower {
            return CrossRgOrder::NotOrdered;
        }

        if upper == lower {
            all_strict = false;
        }
    }

    if all_strict {
        CrossRgOrder::Strict
    } else {
        CrossRgOrder::Weak
    }
}

#[cfg(all(test, feature = "writer"))]
mod tests {
    use arrow_array::{Int64Array, RecordBatch, StringArray};
    use arrow_schema::{DataType, Field, Schema};
    use datafusion_common::{ScalarValue, stats::Precision};
    use par1_arrow::reader::ParquetFile;
    use par1_arrow::writer::{ParquetWriter, SortingColumn, StatisticsLevel, WriteOptions};

    use super::*;

    fn write_parquet_bytes(batch: &RecordBatch, opts: WriteOptions) -> Vec<u8> {
        let mut buf = Vec::new();
        let mut writer = ParquetWriter::try_new_with(&mut buf, batch.schema(), opts).unwrap();
        writer.write(batch).unwrap();
        writer.finish().unwrap();

        buf
    }

    #[test]
    fn statistics_and_ordering_extracted_from_prepared_metadata() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("ts", DataType::Int64, false),
            Field::new("tag", DataType::Utf8, true),
        ]));

        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(vec![10, 20, 30])),
                Arc::new(StringArray::from(vec![Some("a"), None, Some("z")])),
            ],
        )
        .unwrap();

        let opts = WriteOptions::new()
            .with_statistics(StatisticsLevel::Chunk)
            .with_sorting_columns(vec![SortingColumn::new(0, false, false)]);

        let bytes = bytes::Bytes::from(write_parquet_bytes(&batch, opts));
        let open = par1_arrow::reader::OpenOptions::new()
            .with_schema(par1_arrow::reader::SchemaOptions::new().with_force_view_types(false));

        let prepared = ParquetFile::open(&bytes, open).unwrap();

        let table_schema = Arc::new(Schema::new(vec![
            Field::new("ts", DataType::Int64, false),
            Field::new("tag", DataType::Utf8, true),
            Field::new("missing", DataType::Int32, true),
        ]));

        let stats =
            statistics_from_prepared_metadata(&prepared, &table_schema, &Par1Options::new())
                .unwrap();

        assert_eq!(stats.num_rows, Precision::Exact(3));
        assert_eq!(stats.column_statistics[0].null_count, Precision::Exact(0));
        assert_eq!(
            stats.column_statistics[0].min_value,
            Precision::Exact(ScalarValue::Int64(Some(10)))
        );
        assert_eq!(
            stats.column_statistics[0].max_value,
            Precision::Exact(ScalarValue::Int64(Some(30)))
        );
        assert_eq!(stats.column_statistics[1].null_count, Precision::Exact(1));
        assert_eq!(stats.column_statistics[2].null_count, Precision::Exact(3));

        let ordering = ordering_from_prepared_metadata(&prepared, &table_schema).unwrap();
        assert_eq!(ordering.len(), 1);
        assert!(!ordering[0].options.descending);
        assert!(!ordering[0].options.nulls_first);
    }

    #[test]
    fn multi_rg_ordering_handles_tie_breaks_float_nan_and_schema_evolution() {
        // Multi-RG equal boundary: RG0 has (5, 100), RG1 has (5, 1) -> NOT sorted
        // by `(a, b)` across row groups, so ordering must truncate to `[a ASC]`.
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int32, false),
            Field::new("b", DataType::Int32, false),
        ]));

        let b_tie = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(arrow_array::Int32Array::from(vec![1, 5, 5, 9])),
                Arc::new(arrow_array::Int32Array::from(vec![10, 100, 1, 2])),
            ],
        )
        .unwrap();

        let tie_opts = WriteOptions::new()
            .with_max_row_group_rows(Some(2))
            .with_statistics(StatisticsLevel::Chunk)
            .with_sorting_columns(vec![
                SortingColumn::new(0, false, false),
                SortingColumn::new(1, false, false),
            ]);

        let tie_bytes = bytes::Bytes::from(write_parquet_bytes(&b_tie, tie_opts));
        let tie_meta =
            ParquetFile::open(&tie_bytes, par1_arrow::reader::OpenOptions::new()).unwrap();

        assert_eq!(tie_meta.num_row_groups(), 2);
        let tie_ord = ordering_from_prepared_metadata(&tie_meta, &schema).unwrap();
        assert_eq!(tie_ord.len(), 1);
        assert_eq!(tie_ord[0].expr.to_string(), "a@0");

        // Multi-RG strict boundary: RG0 max(a)=2 < RG1 min(a)=5 -> keeps `[a ASC, b ASC]`.
        let b_strict = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(arrow_array::Int32Array::from(vec![1, 2, 5, 9])),
                Arc::new(arrow_array::Int32Array::from(vec![10, 100, 1, 2])),
            ],
        )
        .unwrap();

        let strict_opts = WriteOptions::new()
            .with_max_row_group_rows(Some(2))
            .with_statistics(StatisticsLevel::Chunk)
            .with_sorting_columns(vec![
                SortingColumn::new(0, false, false),
                SortingColumn::new(1, false, false),
            ]);

        let strict_bytes = bytes::Bytes::from(write_parquet_bytes(&b_strict, strict_opts));
        let strict_meta =
            ParquetFile::open(&strict_bytes, par1_arrow::reader::OpenOptions::new()).unwrap();

        let strict_ord = ordering_from_prepared_metadata(&strict_meta, &schema).unwrap();
        assert_eq!(strict_ord.len(), 2);

        // Schema evolution: lossless widening `Int32 -> Int64` preserves ordering,
        // while non-order-preserving `Int32 -> Utf8` rejects ordering.
        let widened_schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int64, false),
            Field::new("b", DataType::Utf8, false),
        ]));

        let evolved_ord = ordering_from_prepared_metadata(&strict_meta, &widened_schema).unwrap();
        // `a` widened losslessly (`Int32 -> Int64`), `b` (`Int32 -> Utf8`) stops prefix!
        assert_eq!(evolved_ord.len(), 1);
        assert_eq!(evolved_ord[0].expr.to_string(), "a@0");

        let stringified_schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Utf8, false),
            Field::new("b", DataType::Int32, false),
        ]));

        assert!(ordering_from_prepared_metadata(&strict_meta, &stringified_schema).is_none());

        // Multi-RG float column without NaN-free proof (legacy column order +
        // omitted `nan_count`) must NOT advertise ordering across row groups.
        let f_schema = Arc::new(Schema::new(vec![Field::new("f", DataType::Float64, false)]));
        let f_batch = RecordBatch::try_new(
            Arc::clone(&f_schema),
            vec![Arc::new(arrow_array::Float64Array::from(vec![
                1.0,
                f64::NAN,
                2.0,
                3.0,
            ]))],
        )
        .unwrap();

        let f_opts = WriteOptions::new()
            .with_max_row_group_rows(Some(2))
            .with_statistics(StatisticsLevel::Chunk)
            .with_sorting_columns(vec![SortingColumn::new(0, false, false)]);

        let f_bytes = bytes::Bytes::from(write_parquet_bytes(&f_batch, f_opts));
        let f_meta = ParquetFile::open(&f_bytes, par1_arrow::reader::OpenOptions::new()).unwrap();

        // Strip modern total-order metadata & nan_count to simulate legacy writer.
        let stripped_rgs: Vec<par1_format::metadata::RowGroupMetadata> = f_meta
            .row_groups()
            .map(|rg| {
                let mut chunk = rg.chunks().next().unwrap().unwrap().into_owned();
                let stats = chunk.statistics().unwrap().clone().with_nan_count(None);
                chunk.set_statistics(Some(stats));
                let mut out = par1_format::metadata::RowGroupMetadata::new();
                out.set_num_rows(rg.num_rows());
                out.set_total_byte_size(rg.total_byte_size());
                out.set_columns(vec![chunk]);
                if let Some(sc) = rg.sorting_columns() {
                    out.set_sorting_columns(Some(sc.to_vec()));
                }

                out
            })
            .collect();

        for column_order in [
            par1_format::types::ColumnOrder::TYPE_DEFINED_ORDER(
                par1_format::types::SortOrder::SIGNED,
            ),
            par1_format::types::ColumnOrder::IEEE_754_TOTAL_ORDER,
        ] {
            let props = f_meta
                .properties()
                .clone()
                .with_column_orders(Some(vec![column_order]));

            let footer = par1_format::metadata::DecodedFooter::new(
                props,
                Arc::clone(f_meta.footer().schema_ptr()),
                Arc::from(stripped_rgs.clone()),
            );
            let prepared_no_nan = ParquetFile::from_metadata(
                par1_format::metadata::FileMetadata::from(footer),
                f_meta.file_size(),
                par1_arrow::reader::SchemaOptions::new(),
            )
            .unwrap();

            assert!(
                ordering_from_prepared_metadata(&prepared_no_nan, &f_schema).is_none(),
                "omitted nan_count must suppress multi-RG float ordering under {column_order:?}"
            );
        }
    }

    #[test]
    fn absent_exactness_flags_promote_fixed_integers_and_booleans_only() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("i32_col", DataType::Int32, true),
            Field::new("u16_col", DataType::UInt16, false),
            Field::new("i64_col", DataType::Int64, false),
            Field::new("bool_col", DataType::Boolean, false),
            Field::new("f64_col", DataType::Float64, false),
            Field::new("str_col", DataType::Utf8, false),
            Field::new("explicit_inexact_i32", DataType::Int32, false),
        ]));

        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(arrow_array::Int32Array::from(vec![
                    None,
                    None,
                    Some(10),
                    Some(30),
                ])),
                Arc::new(arrow_array::UInt16Array::from(vec![
                    15888, 15890, 15900, 15917,
                ])),
                Arc::new(Int64Array::from(vec![-5, 0, 7, 42])),
                Arc::new(arrow_array::BooleanArray::from(vec![
                    false, false, true, true,
                ])),
                Arc::new(arrow_array::Float64Array::from(vec![1.0, 2.0, 3.0, 4.0])),
                Arc::new(StringArray::from(vec!["alpha", "beta", "gamma", "zeta"])),
                Arc::new(arrow_array::Int32Array::from(vec![1, 2, 3, 4])),
            ],
        )
        .unwrap();

        let opts = WriteOptions::new()
            .with_max_row_group_rows(Some(2))
            .with_statistics(StatisticsLevel::Chunk);

        let bytes = bytes::Bytes::from(write_parquet_bytes(&batch, opts));
        let open = par1_arrow::reader::OpenOptions::new()
            .with_schema(par1_arrow::reader::SchemaOptions::new().with_force_view_types(false));

        let base = ParquetFile::open(&bytes, open).unwrap();

        // Strip `is_min_value_exact` / `is_max_value_exact` on columns 0..=5
        // (matching legacy Parquet files) and mark column 6 explicitly inexact.
        let rgs: Vec<par1_format::metadata::RowGroupMetadata> = base
            .row_groups()
            .map(|rg| {
                let cols: Vec<_> = rg
                    .chunks()
                    .enumerate()
                    .map(|(col_idx, col)| {
                        let mut chunk = col.unwrap().into_owned();
                        if let Some(stats) = chunk.statistics() {
                            let updated = if col_idx == 6 {
                                stats
                                    .clone()
                                    .with_min_is_exact(false)
                                    .with_max_is_exact(false)
                            } else {
                                stats
                                    .clone()
                                    .with_raw_min_is_exact(None)
                                    .with_raw_max_is_exact(None)
                            };

                            chunk.set_statistics(Some(updated));
                        }

                        chunk
                    })
                    .collect();

                let mut out = par1_format::metadata::RowGroupMetadata::new();
                out.set_num_rows(rg.num_rows());
                out.set_total_byte_size(rg.total_byte_size());
                out.set_columns(cols);
                out
            })
            .collect();

        let footer = par1_format::metadata::DecodedFooter::new(
            base.properties().clone(),
            Arc::clone(base.footer().schema_ptr()),
            Arc::from(rgs),
        );
        let prepared = ParquetFile::from_metadata(
            par1_format::metadata::FileMetadata::from(footer),
            base.file_size(),
            par1_arrow::reader::SchemaOptions::new().with_force_view_types(false),
        )
        .unwrap();

        let stats =
            statistics_from_prepared_metadata(&prepared, &schema, &Par1Options::new()).unwrap();

        // RG0 is proven all-null and RG1 has omitted exactness flags -> Exact.
        assert_eq!(
            stats.column_statistics[0].min_value,
            Precision::Exact(ScalarValue::Int32(Some(10)))
        );
        assert_eq!(
            stats.column_statistics[0].max_value,
            Precision::Exact(ScalarValue::Int32(Some(30)))
        );
        // Physical INT32 / INT64 / BOOLEAN with omitted exactness flags -> Exact.
        assert_eq!(
            stats.column_statistics[1].min_value,
            Precision::Exact(ScalarValue::UInt16(Some(15888)))
        );
        assert_eq!(
            stats.column_statistics[1].max_value,
            Precision::Exact(ScalarValue::UInt16(Some(15917)))
        );
        assert_eq!(
            stats.column_statistics[2].min_value,
            Precision::Exact(ScalarValue::Int64(Some(-5)))
        );
        assert_eq!(
            stats.column_statistics[2].max_value,
            Precision::Exact(ScalarValue::Int64(Some(42)))
        );
        assert_eq!(
            stats.column_statistics[3].min_value,
            Precision::Exact(ScalarValue::Boolean(Some(false)))
        );
        assert_eq!(
            stats.column_statistics[3].max_value,
            Precision::Exact(ScalarValue::Boolean(Some(true)))
        );
        // Float and byte-array columns stay Inexact when exactness is omitted.
        assert_eq!(
            stats.column_statistics[4].min_value,
            Precision::Inexact(ScalarValue::Float64(Some(1.0)))
        );
        assert_eq!(
            stats.column_statistics[4].max_value,
            Precision::Inexact(ScalarValue::Float64(Some(4.0)))
        );
        assert_eq!(
            stats.column_statistics[5].min_value,
            Precision::Inexact(ScalarValue::Utf8(Some("alpha".to_string())))
        );
        assert_eq!(
            stats.column_statistics[5].max_value,
            Precision::Inexact(ScalarValue::Utf8(Some("zeta".to_string())))
        );
        // Explicit `Some(false)` on INT32 is respected as Inexact.
        assert_eq!(
            stats.column_statistics[6].min_value,
            Precision::Inexact(ScalarValue::Int32(Some(1)))
        );
        assert_eq!(
            stats.column_statistics[6].max_value,
            Precision::Inexact(ScalarValue::Int32(Some(4)))
        );
    }

    #[test]
    fn nested_columns_report_unknown_stats_while_absent_columns_report_all_null() {
        use arrow_array::{Int32Array, ListArray, MapArray, StructArray};
        use arrow_buffer::OffsetBuffer;
        use arrow_schema::Fields;

        let struct_fields = Fields::from(vec![Field::new("x", DataType::Int32, true)]);
        let map_entries_field = Arc::new(Field::new(
            "entries",
            DataType::Struct(Fields::from(vec![
                Field::new("keys", DataType::Utf8, false),
                Field::new("values", DataType::Int32, true),
            ])),
            false,
        ));

        let file_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new(
                "tags",
                DataType::List(Arc::new(Field::new("item", DataType::Int32, true))),
                true,
            ),
            Field::new("st", DataType::Struct(struct_fields.clone()), true),
            Field::new(
                "mp",
                DataType::Map(Arc::clone(&map_entries_field), false),
                true,
            ),
        ]));

        let list_col = ListArray::new(
            Arc::new(Field::new("item", DataType::Int32, true)),
            OffsetBuffer::new(vec![0, 1, 2, 3].into()),
            Arc::new(Int32Array::from(vec![10, 20, 30])),
            None,
        );
        let struct_col = StructArray::new(
            struct_fields.clone(),
            vec![Arc::new(Int32Array::from(vec![Some(1), Some(2), None])) as ArrayRef],
            None,
        );
        let map_entries = StructArray::new(
            Fields::from(vec![
                Field::new("keys", DataType::Utf8, false),
                Field::new("values", DataType::Int32, true),
            ]),
            vec![
                Arc::new(StringArray::from(vec!["a", "b", "c"])) as ArrayRef,
                Arc::new(Int32Array::from(vec![Some(1), Some(2), Some(3)])) as ArrayRef,
            ],
            None,
        );
        let map_col = MapArray::new(
            Arc::clone(&map_entries_field),
            OffsetBuffer::new(vec![0, 1, 2, 3].into()),
            map_entries,
            None,
            false,
        );

        let batch = RecordBatch::try_new(
            Arc::clone(&file_schema),
            vec![
                Arc::new(Int32Array::from(vec![1, 2, 3])),
                Arc::new(list_col),
                Arc::new(struct_col),
                Arc::new(map_col),
            ],
        )
        .unwrap();

        let bytes = bytes::Bytes::from(write_parquet_bytes(
            &batch,
            WriteOptions::new().with_statistics(StatisticsLevel::Chunk),
        ));
        let open = par1_arrow::reader::OpenOptions::new()
            .with_schema(par1_arrow::reader::SchemaOptions::new().with_force_view_types(false));
        let prepared = ParquetFile::open(&bytes, open).unwrap();

        let table_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new(
                "tags",
                DataType::List(Arc::new(Field::new("item", DataType::Int32, true))),
                true,
            ),
            Field::new("st", DataType::Struct(struct_fields), true),
            Field::new("mp", DataType::Map(map_entries_field, false), true),
            Field::new("absent_prim", DataType::Int32, true),
            Field::new(
                "absent_list",
                DataType::List(Arc::new(Field::new("item", DataType::Int32, true))),
                true,
            ),
        ]));

        let stats =
            statistics_from_prepared_metadata(&prepared, &table_schema, &Par1Options::new())
                .unwrap();

        assert_eq!(stats.num_rows, Precision::Exact(3));
        assert_eq!(stats.column_statistics[0].null_count, Precision::Exact(0));

        // Present nested columns must report unknown statistics (not Exact(3) nulls).
        for idx in [1, 2, 3] {
            assert_eq!(
                stats.column_statistics[idx],
                ColumnStatistics::new_unknown(),
                "nested column {} must report unknown statistics",
                table_schema.field(idx).name()
            );
            assert_eq!(stats.column_statistics[idx].null_count, Precision::Absent);
        }

        // Genuinely absent columns materialize as all NULL.
        assert_eq!(stats.column_statistics[4].null_count, Precision::Exact(3));
        assert_eq!(stats.column_statistics[5].null_count, Precision::Exact(3));
    }

    #[test]
    fn single_rg_distinct_count_is_reported_as_inexact() {
        use arrow_array::{Int32Array, TimestampMicrosecondArray};
        use arrow_schema::TimeUnit;

        let file_schema = Arc::new(Schema::new(vec![
            Field::new(
                "ts",
                DataType::Timestamp(TimeUnit::Microsecond, None),
                false,
            ),
            Field::new("k", DataType::Int32, false),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&file_schema),
            vec![
                Arc::new(TimestampMicrosecondArray::from(vec![1001_i64, 1002_i64])),
                Arc::new(Int32Array::from(vec![10, 20])),
            ],
        )
        .unwrap();

        let opts = WriteOptions::new()
            .with_statistics(StatisticsLevel::Chunk)
            .with_row_group_distinct_counts(true);
        let bytes = bytes::Bytes::from(write_parquet_bytes(&batch, opts));
        let open = par1_arrow::reader::OpenOptions::new()
            .with_schema(par1_arrow::reader::SchemaOptions::new().with_force_view_types(false));
        let prepared = ParquetFile::open(&bytes, open).unwrap();

        // Matching schema: single-RG distinct_count is Inexact, never Exact.
        let stats = statistics_from_prepared_metadata(&prepared, &file_schema, &Par1Options::new())
            .unwrap();
        assert_eq!(
            stats.column_statistics[0].distinct_count,
            Precision::Inexact(2)
        );
        assert_eq!(
            stats.column_statistics[1].distinct_count,
            Precision::Inexact(2)
        );

        // Coarsened cast schema (`Timestamp(us) -> Timestamp(ms)`): still Inexact.
        let cast_schema = Arc::new(Schema::new(vec![
            Field::new(
                "ts",
                DataType::Timestamp(TimeUnit::Millisecond, None),
                false,
            ),
            Field::new("k", DataType::Int32, false),
        ]));
        let cast_stats =
            statistics_from_prepared_metadata(&prepared, &cast_schema, &Par1Options::new())
                .unwrap();
        assert_eq!(
            cast_stats.column_statistics[0].distinct_count,
            Precision::Inexact(2)
        );
        assert_eq!(
            cast_stats.column_statistics[1].distinct_count,
            Precision::Inexact(2)
        );

        // Multi-RG files keep distinct_count as Absent.
        let multi_batch = RecordBatch::try_new(
            Arc::clone(&file_schema),
            vec![
                Arc::new(TimestampMicrosecondArray::from(vec![
                    1001_i64, 1002_i64, 2001_i64, 2002_i64,
                ])),
                Arc::new(Int32Array::from(vec![10, 20, 30, 40])),
            ],
        )
        .unwrap();
        let multi_opts = WriteOptions::new()
            .with_max_row_group_rows(Some(2))
            .with_statistics(StatisticsLevel::Chunk)
            .with_row_group_distinct_counts(true);
        let multi_bytes = bytes::Bytes::from(write_parquet_bytes(&multi_batch, multi_opts));
        let multi_meta =
            ParquetFile::open(&multi_bytes, par1_arrow::reader::OpenOptions::new()).unwrap();
        assert_eq!(multi_meta.num_row_groups(), 2);
        let multi_stats =
            statistics_from_prepared_metadata(&multi_meta, &file_schema, &Par1Options::new())
                .unwrap();
        assert_eq!(
            multi_stats.column_statistics[0].distinct_count,
            Precision::Absent
        );
    }

    #[test]
    fn weakly_monotonic_cast_truncates_composite_ordering_while_strict_widening_keeps_suffix() {
        use arrow_array::{Int32Array, TimestampMicrosecondArray};
        use arrow_schema::TimeUnit;

        // 1. Composite `(ts_us ASC, k ASC)` cast to `(ts_ms, k)` or `(Date32, k)`
        // must truncate to `[ts ASC]` in both single-RG and multi-RG files.
        let ts_schema = Arc::new(Schema::new(vec![
            Field::new(
                "ts",
                DataType::Timestamp(TimeUnit::Microsecond, None),
                false,
            ),
            Field::new("k", DataType::Int32, false),
        ]));
        let ts_ms_schema = Arc::new(Schema::new(vec![
            Field::new(
                "ts",
                DataType::Timestamp(TimeUnit::Millisecond, None),
                false,
            ),
            Field::new("k", DataType::Int32, false),
        ]));
        let ts_date_schema = Arc::new(Schema::new(vec![
            Field::new("ts", DataType::Date32, false),
            Field::new("k", DataType::Int32, false),
        ]));

        // Single-RG: (1001us, 9), (1002us, 1) -> both collapse to 1ms.
        let single_batch = RecordBatch::try_new(
            Arc::clone(&ts_schema),
            vec![
                Arc::new(TimestampMicrosecondArray::from(vec![1001_i64, 1002_i64])),
                Arc::new(Int32Array::from(vec![9, 1])),
            ],
        )
        .unwrap();
        let single_opts = WriteOptions::new()
            .with_statistics(StatisticsLevel::Chunk)
            .with_sorting_columns(vec![
                SortingColumn::new(0, false, false),
                SortingColumn::new(1, false, false),
            ]);
        let single_bytes = bytes::Bytes::from(write_parquet_bytes(&single_batch, single_opts));
        let single_meta =
            ParquetFile::open(&single_bytes, par1_arrow::reader::OpenOptions::new()).unwrap();
        assert_eq!(single_meta.num_row_groups(), 1);

        let single_exact = ordering_from_prepared_metadata(&single_meta, &ts_schema).unwrap();
        assert_eq!(single_exact.len(), 2);

        let single_ms = ordering_from_prepared_metadata(&single_meta, &ts_ms_schema).unwrap();
        assert_eq!(single_ms.len(), 1);
        assert_eq!(single_ms[0].expr.to_string(), "ts@0");
        assert!(!single_ms[0].options.descending);

        let single_date = ordering_from_prepared_metadata(&single_meta, &ts_date_schema).unwrap();
        assert_eq!(single_date.len(), 1);
        assert_eq!(single_date[0].expr.to_string(), "ts@0");

        // Multi-RG with strictly increasing physical boundaries on `ts_us`:
        // RG0 has [1001us, 1002us], RG1 has [1003us, 1004us]. All 4 collapse to 1ms,
        // so casting to `ts_ms` must still truncate to `[ts ASC]`.
        let multi_batch = RecordBatch::try_new(
            Arc::clone(&ts_schema),
            vec![
                Arc::new(TimestampMicrosecondArray::from(vec![
                    1001_i64, 1002_i64, 1003_i64, 1004_i64,
                ])),
                Arc::new(Int32Array::from(vec![9, 1, 8, 2])),
            ],
        )
        .unwrap();
        let multi_opts = WriteOptions::new()
            .with_max_row_group_rows(Some(2))
            .with_statistics(StatisticsLevel::Chunk)
            .with_sorting_columns(vec![
                SortingColumn::new(0, false, false),
                SortingColumn::new(1, false, false),
            ]);
        let multi_bytes = bytes::Bytes::from(write_parquet_bytes(&multi_batch, multi_opts));
        let multi_meta =
            ParquetFile::open(&multi_bytes, par1_arrow::reader::OpenOptions::new()).unwrap();
        assert_eq!(multi_meta.num_row_groups(), 2);

        let multi_exact = ordering_from_prepared_metadata(&multi_meta, &ts_schema).unwrap();
        assert_eq!(multi_exact.len(), 2);

        let multi_ms = ordering_from_prepared_metadata(&multi_meta, &ts_ms_schema).unwrap();
        assert_eq!(multi_ms.len(), 1);
        assert_eq!(multi_ms[0].expr.to_string(), "ts@0");

        let multi_date = ordering_from_prepared_metadata(&multi_meta, &ts_date_schema).unwrap();
        assert_eq!(multi_date.len(), 1);
        assert_eq!(multi_date[0].expr.to_string(), "ts@0");

        // 2. Strictly monotonic widening `(a_i32 ASC, b_i32 ASC)` -> `(a_i64, b_i32)`
        // keeps `[a ASC, b ASC]` for both single-RG and strict-boundary multi-RG.
        let int_schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int32, false),
            Field::new("b", DataType::Int32, false),
        ]));
        let widened_schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int64, false),
            Field::new("b", DataType::Int32, false),
        ]));

        let int_batch = RecordBatch::try_new(
            Arc::clone(&int_schema),
            vec![
                Arc::new(Int32Array::from(vec![1, 2, 5, 9])),
                Arc::new(Int32Array::from(vec![10, 100, 1, 2])),
            ],
        )
        .unwrap();

        for max_rg_rows in [None, Some(2)] {
            let opts = WriteOptions::new()
                .with_max_row_group_rows(max_rg_rows)
                .with_statistics(StatisticsLevel::Chunk)
                .with_sorting_columns(vec![
                    SortingColumn::new(0, false, false),
                    SortingColumn::new(1, false, false),
                ]);
            let bytes = bytes::Bytes::from(write_parquet_bytes(&int_batch, opts));
            let meta = ParquetFile::open(&bytes, par1_arrow::reader::OpenOptions::new()).unwrap();

            let widened_ord = ordering_from_prepared_metadata(&meta, &widened_schema).unwrap();
            assert_eq!(widened_ord.len(), 2);
            assert_eq!(widened_ord[0].expr.to_string(), "a@0");
            assert_eq!(widened_ord[1].expr.to_string(), "b@1");

            // Missing trailing sort column keeps the valid prefix `[a ASC]`.
            let prefix_schema =
                Arc::new(Schema::new(vec![Field::new("a", DataType::Int64, false)]));
            let prefix_ord = ordering_from_prepared_metadata(&meta, &prefix_schema).unwrap();
            assert_eq!(prefix_ord.len(), 1);
            assert_eq!(prefix_ord[0].expr.to_string(), "a@0");
        }
    }

    #[test]
    fn float_widening_ordering_requires_nan_free_proof() {
        use arrow_array::{Float32Array, Int32Array};

        let file_schema = Arc::new(Schema::new(vec![
            Field::new("ts", DataType::Float32, false),
            Field::new("k", DataType::Int32, false),
        ]));
        let widened_schema = Arc::new(Schema::new(vec![
            Field::new("ts", DataType::Float64, false),
            Field::new("k", DataType::Int32, false),
        ]));

        // 1. Single-RG Float32 -> Float64 with NaNs present: quietizing sNaN can
        // invert or collapse order, so ordering must return None.
        let nan_batch = RecordBatch::try_new(
            Arc::clone(&file_schema),
            vec![
                Arc::new(Float32Array::from(vec![
                    f32::from_bits(0x7f80_0001),
                    f32::from_bits(0x7fc0_0001),
                ])),
                Arc::new(Int32Array::from(vec![9, 1])),
            ],
        )
        .unwrap();
        let nan_bytes = bytes::Bytes::from(write_parquet_bytes(
            &nan_batch,
            WriteOptions::new()
                .with_statistics(StatisticsLevel::Chunk)
                .with_sorting_columns(vec![
                    SortingColumn::new(0, false, false),
                    SortingColumn::new(1, false, false),
                ]),
        ));
        let nan_meta =
            ParquetFile::open(&nan_bytes, par1_arrow::reader::OpenOptions::new()).unwrap();
        assert_eq!(nan_meta.num_row_groups(), 1);
        assert!(ordering_from_prepared_metadata(&nan_meta, &widened_schema).is_none());
        // Same-type Float32 -> Float32 does not widen/quietize and keeps ordering.
        assert_eq!(
            ordering_from_prepared_metadata(&nan_meta, &file_schema)
                .unwrap()
                .len(),
            2
        );

        // 2. Single-RG Float32 -> Float64 with finite values but StatisticsLevel::None
        // (no nan_count proof): ordering must return None.
        let finite_batch = RecordBatch::try_new(
            Arc::clone(&file_schema),
            vec![
                Arc::new(Float32Array::from(vec![1.0_f32, 2.0_f32])),
                Arc::new(Int32Array::from(vec![9, 1])),
            ],
        )
        .unwrap();
        let no_stats_bytes = bytes::Bytes::from(write_parquet_bytes(
            &finite_batch,
            WriteOptions::new()
                .with_statistics(StatisticsLevel::None)
                .with_sorting_columns(vec![
                    SortingColumn::new(0, false, false),
                    SortingColumn::new(1, false, false),
                ]),
        ));
        let no_stats_meta =
            ParquetFile::open(&no_stats_bytes, par1_arrow::reader::OpenOptions::new()).unwrap();
        assert!(ordering_from_prepared_metadata(&no_stats_meta, &widened_schema).is_none());

        // 3. Single-RG Float32 -> Float64 with StatisticsLevel::Chunk and finite
        // values (nan_count == 0): preserves composite [ts ASC, k ASC].
        let finite_stats_bytes = bytes::Bytes::from(write_parquet_bytes(
            &finite_batch,
            WriteOptions::new()
                .with_statistics(StatisticsLevel::Chunk)
                .with_sorting_columns(vec![
                    SortingColumn::new(0, false, false),
                    SortingColumn::new(1, false, false),
                ]),
        ));
        let finite_stats_meta =
            ParquetFile::open(&finite_stats_bytes, par1_arrow::reader::OpenOptions::new()).unwrap();
        let widened_ord =
            ordering_from_prepared_metadata(&finite_stats_meta, &widened_schema).unwrap();
        assert_eq!(widened_ord.len(), 2);
        assert_eq!(widened_ord[0].expr.to_string(), "ts@0");
        assert_eq!(widened_ord[1].expr.to_string(), "k@1");

        // 4. Secondary float widening key without NaN-free proof truncates before
        // the float widening key while retaining the leading Int32 key.
        let secondary_file_schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int32, false),
            Field::new("ts", DataType::Float32, false),
            Field::new("k", DataType::Int32, false),
        ]));
        let secondary_widened_schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int32, false),
            Field::new("ts", DataType::Float64, false),
            Field::new("k", DataType::Int32, false),
        ]));
        let secondary_batch = RecordBatch::try_new(
            Arc::clone(&secondary_file_schema),
            vec![
                Arc::new(Int32Array::from(vec![1, 1])),
                Arc::new(Float32Array::from(vec![
                    f32::from_bits(0x7f80_0002),
                    f32::from_bits(0x7fc0_0001),
                ])),
                Arc::new(Int32Array::from(vec![9, 1])),
            ],
        )
        .unwrap();
        for stats_level in [StatisticsLevel::Chunk, StatisticsLevel::None] {
            let bytes = bytes::Bytes::from(write_parquet_bytes(
                &secondary_batch,
                WriteOptions::new()
                    .with_statistics(stats_level)
                    .with_sorting_columns(vec![
                        SortingColumn::new(0, false, false),
                        SortingColumn::new(1, false, false),
                        SortingColumn::new(2, false, false),
                    ]),
            ));
            let meta = ParquetFile::open(&bytes, par1_arrow::reader::OpenOptions::new()).unwrap();
            let ord = ordering_from_prepared_metadata(&meta, &secondary_widened_schema).unwrap();
            assert_eq!(ord.len(), 1);
            assert_eq!(ord[0].expr.to_string(), "a@0");
        }
    }
}
