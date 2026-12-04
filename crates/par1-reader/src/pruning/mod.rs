//! Metadata-based pruning helpers for callers implementing custom row-group
//! or page skipping: converting Parquet min/max/null statistics into Arrow
//! arrays ([`StatisticsConverter`], [`StatisticsTrustPolicy`]) and probing
//! Split Block Bloom Filters ([`check_bloom_filter`]).

pub(crate) mod bloom;
pub(crate) mod page_index;
mod stat_columns;
pub(crate) mod stats;
pub(crate) mod trust;

#[cfg(test)]
mod tests;

use arrow_array::cast::AsArray;
use arrow_array::types::UInt64Type;
use arrow_array::{ArrayRef, BooleanArray, UInt64Array};
use arrow_schema::{DataType, FieldRef};
use par1_arrow::convert::column_to_arrow;
use par1_format::bloom_filter::Sbbf;
use par1_format::errors::{ParquetError, Result};
use par1_format::schema::ColumnDescriptor;
use par1_format::types::Type as PhysicalType;
use par1_ir::bitmap::BitBufferBuilder;
use par1_ir::column::{ColumnData, Values};
use par1_ir::schema::{DataType as IrType, Field as IrField};
use par1_ir::{IrColumn, IrNulls};

use crate::filter::ScalarValue;
use crate::filter::compile::unwrap_dictionary_value;
use crate::metadata::ReaderMetadata;

use self::stat_columns::stat_column;
use self::trust::{
    StatValueRef, column_min_max_trusted, resolve_page_stats, resolve_row_group_stats,
};

fn counts_column(counts: Vec<Option<u64>>) -> Result<IrColumn> {
    let len = counts.len();
    let mut bits = BitBufferBuilder::new(len);
    let mut slots = Vec::with_capacity(len);
    let mut set = 0;
    for count in counts {
        bits.append(count.is_some());
        set += usize::from(count.is_some());
        slots.push(count.unwrap_or_default());
    }
    let nulls = (set != len).then(|| IrNulls::from_valid_bits(bits.finish_bitmap()));
    Ok(IrColumn::new(
        ColumnData::UInt64(Values::Owned(slots)),
        0,
        len,
        nulls,
    )?)
}

fn arrow_counts(col: IrColumn) -> Result<UInt64Array> {
    Ok(column_to_arrow(col, &DataType::UInt64)?
        .as_primitive::<UInt64Type>()
        .clone())
}

fn arrow_exactness(col: IrColumn) -> Result<BooleanArray> {
    Ok(column_to_arrow(col, &DataType::Boolean)?
        .as_boolean()
        .clone())
}

fn arrow_value_type(mut data_type: &DataType) -> &DataType {
    while let DataType::Dictionary(_, value) = data_type {
        data_type = value;
    }
    data_type
}

/// Which min/max statistics a [`StatisticsConverter`] trusts.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum StatisticsTrustPolicy {
    /// The specification's rules and the known writer bugs: no deprecated
    /// `min`/`max` for unsigned and binary types, the `created_by` checks
    /// of PARQUET-251 and PARQUET-686, no `INT96` order.
    #[default]
    SpecCompliant,
    /// Whatever the column order allows, without `created_by` checks.
    IgnoreWriterWorkarounds,
}

/// Turns the statistics of one leaf column into Arrow arrays, one entry per
/// row group or page, for a caller's own pruning.
///
/// Min and max values are returned as NULL wherever the file omits them,
/// records them with an untrusted or undefined column order, or fails the
/// configured [`StatisticsTrustPolicy`]. For `Dictionary(K, V)` columns,
/// min/max arrays use the value type `V`.
#[derive(Debug, Clone, Copy)]
pub struct StatisticsConverter<'a> {
    metadata: &'a ReaderMetadata,
    leaf: usize,
    field: &'a FieldRef,
    ir_field: &'a IrField,
    policy: StatisticsTrustPolicy,
    missing_null_counts_as_zero: bool,
}

impl<'a> StatisticsConverter<'a> {
    /// A converter for leaf `leaf_index` of `metadata`. Fails if the leaf
    /// does not exist.
    pub fn try_new(metadata: &'a ReaderMetadata, leaf_index: usize) -> Result<Self> {
        let field = metadata
            .leaf_mapping()
            .arrow_field_for_leaf(leaf_index)
            .ok_or_else(|| {
                ParquetError::InvalidInput(format!("The file has no leaf column {leaf_index}"))
            })?;
        Ok(Self {
            metadata,
            leaf: leaf_index,
            field,
            ir_field: metadata
                .leaf_mapping()
                .field_for_leaf(leaf_index)
                .expect("matched native leaf"),
            policy: StatisticsTrustPolicy::default(),
            missing_null_counts_as_zero: false,
        })
    }

    /// A converter for the flat top-level column `name` of the Arrow schema
    /// (see [`LeafMapping::leaf_for_name`](crate::LeafMapping::leaf_for_name)). Fails if there is none.
    pub fn for_name(metadata: &'a ReaderMetadata, name: &str) -> Result<Self> {
        let leaf = metadata.leaf_mapping().leaf_for_name(name).ok_or_else(|| {
            ParquetError::InvalidInput(format!("The file has no primitive column {name:?}"))
        })?;
        Self::try_new(metadata, leaf)
    }

    /// Which min/max statistics are trusted (default:
    /// [`StatisticsTrustPolicy::SpecCompliant`]).
    pub fn with_trust_policy(mut self, policy: StatisticsTrustPolicy) -> Self {
        self.policy = policy;
        self
    }

    /// Whether a missing null count reads as 0 (default: `false`, it reads
    /// as NULL, as the specification says).
    pub fn with_missing_null_counts_as_zero(mut self, v: bool) -> Self {
        self.missing_null_counts_as_zero = v;
        self
    }

    /// The leaf column.
    pub fn leaf_index(&self) -> usize {
        self.leaf
    }

    /// The Arrow field the statistics are typed as.
    pub fn arrow_field(&self) -> &'a FieldRef {
        self.field
    }

    /// The native field the statistics are typed as. Dictionary bounds
    /// use its value type, not the dictionary key type.
    pub fn ir_field(&self) -> &'a IrField {
        self.ir_field
    }

    fn ir_value_type(&self) -> &IrType {
        unwrap_dictionary_value(self.ir_field.data_type())
    }

    /// Whether this column's min/max statistics are trusted under the
    /// policy; if not, the min/max arrays are all NULL.
    pub fn min_max_trusted(&self) -> bool {
        let parquet = self.metadata.parquet_metadata();
        let descr = self.metadata.parquet_schema().column(self.leaf);
        column_min_max_trusted(
            &parquet.file_metadata,
            &parquet.row_groups,
            self.leaf,
            descr,
            self.policy,
        )
    }

    /// The minimum of each of `row_groups`, in that order; NULL where
    /// unknown or untrusted.
    pub fn row_group_mins(&self, row_groups: &[usize]) -> Result<ArrayRef> {
        column_to_arrow(
            self.row_group_mins_ir(row_groups)?,
            arrow_value_type(self.field.data_type()),
        )
    }

    /// Native minimum for each requested row group, or a null bound.
    pub fn row_group_mins_ir(&self, row_groups: &[usize]) -> Result<IrColumn> {
        self.row_group_bounds(row_groups, true)
    }

    /// The maximum of each of `row_groups`, in that order; NULL where
    /// unknown or untrusted.
    pub fn row_group_maxes(&self, row_groups: &[usize]) -> Result<ArrayRef> {
        column_to_arrow(
            self.row_group_maxes_ir(row_groups)?,
            arrow_value_type(self.field.data_type()),
        )
    }

    /// Native maximum for each requested row group, or a null bound.
    pub fn row_group_maxes_ir(&self, row_groups: &[usize]) -> Result<IrColumn> {
        self.row_group_bounds(row_groups, false)
    }

    /// The null count of each of `row_groups`; NULL where unknown (or `0` when
    /// [`Self::with_missing_null_counts_as_zero`] is `true`).
    pub fn row_group_null_counts(&self, row_groups: &[usize]) -> Result<UInt64Array> {
        arrow_counts(self.row_group_null_counts_ir(row_groups)?)
    }

    /// Native `UInt64` null counts for the requested row groups.
    pub fn row_group_null_counts_ir(&self, row_groups: &[usize]) -> Result<IrColumn> {
        let mut counts = Vec::with_capacity(row_groups.len());
        for &rg in row_groups {
            let rg_meta = self.row_group(rg)?;
            let count = rg_meta
                .columns
                .get(self.leaf)
                .and_then(|c| c.statistics.as_ref())
                .and_then(|s| s.null_count())
                .or_else(|| self.missing_null_counts_as_zero.then_some(0));
            counts.push(count);
        }
        counts_column(counts)
    }

    /// The distinct count of each of `row_groups`; NULL where unknown.
    pub fn row_group_distinct_counts(&self, row_groups: &[usize]) -> Result<UInt64Array> {
        arrow_counts(self.row_group_distinct_counts_ir(row_groups)?)
    }

    /// Native `UInt64` distinct counts for the requested row groups.
    pub fn row_group_distinct_counts_ir(&self, row_groups: &[usize]) -> Result<IrColumn> {
        let mut counts = Vec::with_capacity(row_groups.len());
        for &rg in row_groups {
            let rg_meta = self.row_group(rg)?;
            let count = rg_meta
                .columns
                .get(self.leaf)
                .and_then(|c| c.statistics.as_ref())
                .and_then(|s| s.distinct_count());
            counts.push(count);
        }
        counts_column(counts)
    }

    /// Whether the minimum of each of `row_groups` is a value of the column
    /// (not a bound); NULL where unknown or untrusted.
    pub fn row_group_is_min_exact(&self, row_groups: &[usize]) -> Result<BooleanArray> {
        arrow_exactness(self.row_group_is_min_exact_ir(row_groups)?)
    }

    /// Native Boolean exactness flags for row-group minimums.
    pub fn row_group_is_min_exact_ir(&self, row_groups: &[usize]) -> Result<IrColumn> {
        self.row_group_exactness(row_groups, true)
    }

    /// Whether the maximum of each of `row_groups` is a value of the column
    /// (not a bound); NULL where unknown or untrusted.
    pub fn row_group_is_max_exact(&self, row_groups: &[usize]) -> Result<BooleanArray> {
        arrow_exactness(self.row_group_is_max_exact_ir(row_groups)?)
    }

    /// Native Boolean exactness flags for row-group maximums.
    pub fn row_group_is_max_exact_ir(&self, row_groups: &[usize]) -> Result<IrColumn> {
        self.row_group_exactness(row_groups, false)
    }

    /// The minimum of each page of `row_group`, from the page index; `None`
    /// without one.
    pub fn page_mins(&self, row_group: usize) -> Result<Option<ArrayRef>> {
        self.page_mins_ir(row_group)?
            .map(|col| column_to_arrow(col, arrow_value_type(self.field.data_type())))
            .transpose()
    }

    /// Native minimums from the row group's page index, if present.
    pub fn page_mins_ir(&self, row_group: usize) -> Result<Option<IrColumn>> {
        self.page_bounds(row_group, true)
    }

    /// The maximum of each page of `row_group`, from the page index; `None`
    /// without one.
    pub fn page_maxes(&self, row_group: usize) -> Result<Option<ArrayRef>> {
        self.page_maxes_ir(row_group)?
            .map(|col| column_to_arrow(col, arrow_value_type(self.field.data_type())))
            .transpose()
    }

    /// Native maximums from the row group's page index, if present.
    pub fn page_maxes_ir(&self, row_group: usize) -> Result<Option<IrColumn>> {
        self.page_bounds(row_group, false)
    }

    /// The null count of each page of `row_group`, from the page index;
    /// `None` without one.
    pub fn page_null_counts(&self, row_group: usize) -> Result<Option<UInt64Array>> {
        self.page_null_counts_ir(row_group)?
            .map(arrow_counts)
            .transpose()
    }

    /// Native `UInt64` null counts from the page index, if present.
    pub fn page_null_counts_ir(&self, row_group: usize) -> Result<Option<IrColumn>> {
        let _ = self.row_group(row_group)?;
        let Some(ci) = self
            .metadata
            .page_index()
            .and_then(|pi| pi.column_index(row_group, self.leaf))
        else {
            return Ok(None);
        };
        let n = ci.num_pages();
        let counts: Vec<Option<u64>> = match ci.null_counts() {
            Some(raw) => (0..n)
                .map(|i| {
                    let c = raw.get(i).copied()?;
                    u64::try_from(c).ok()
                })
                .collect(),
            None => (0..n)
                .map(|i| (!ci.is_null_page(i) && self.missing_null_counts_as_zero).then_some(0))
                .collect(),
        };
        counts_column(counts).map(Some)
    }

    /// The row count of each page of `row_group`, from the offset index;
    /// `None` without one.
    pub fn page_row_counts(&self, row_group: usize) -> Result<Option<UInt64Array>> {
        self.page_row_counts_ir(row_group)?
            .map(arrow_counts)
            .transpose()
    }

    /// Native `UInt64` row counts from the offset index, if present.
    pub fn page_row_counts_ir(&self, row_group: usize) -> Result<Option<IrColumn>> {
        let rg_meta = self.row_group(row_group)?;
        let Some(oi) = self
            .metadata
            .page_index()
            .and_then(|pi| pi.offset_index(row_group, self.leaf))
        else {
            return Ok(None);
        };
        let locs = &oi.page_locations;
        let rg_rows = rg_meta.num_rows;
        let mut counts = Vec::with_capacity(locs.len());
        for (i, loc) in locs.iter().enumerate() {
            let next_row = locs.get(i + 1).map_or(rg_rows, |next| next.first_row_index);
            let count = if loc.first_row_index >= 0
                && next_row >= loc.first_row_index
                && next_row <= rg_rows
            {
                Some((next_row - loc.first_row_index) as u64)
            } else {
                None
            };
            counts.push(count);
        }
        counts_column(counts).map(Some)
    }

    fn row_group(&self, rg: usize) -> Result<&'a par1_format::metadata::RowGroupMetaData> {
        let rgs = &self.metadata.parquet_metadata().row_groups;
        rgs.get(rg).ok_or_else(|| {
            ParquetError::InvalidInput(format!(
                "Row group {rg} out of range (file has {} row groups)",
                rgs.len()
            ))
        })
    }

    fn row_group_bounds(&self, row_groups: &[usize], is_min: bool) -> Result<IrColumn> {
        let parquet = self.metadata.parquet_metadata();
        let descr = self.metadata.parquet_schema().column(self.leaf);
        let mut values = Vec::with_capacity(row_groups.len());
        for &rg in row_groups {
            let rg_meta = self.row_group(rg)?;
            let bound = rg_meta.columns.get(self.leaf).and_then(|chunk| {
                let resolved = resolve_row_group_stats(
                    &parquet.file_metadata,
                    self.leaf,
                    descr,
                    chunk,
                    self.policy,
                );
                if is_min {
                    resolved.converter_min
                } else {
                    resolved.converter_max
                }
            });
            values.push(bound);
        }
        stat_column(&values, self.ir_value_type(), descr.physical_type())
    }

    fn row_group_exactness(&self, row_groups: &[usize], is_min: bool) -> Result<IrColumn> {
        let parquet = self.metadata.parquet_metadata();
        let descr = self.metadata.parquet_schema().column(self.leaf);
        let mut values = Vec::with_capacity(row_groups.len());
        let mut meta_flags = Vec::with_capacity(row_groups.len());
        for &rg in row_groups {
            let rg_meta = self.row_group(rg)?;
            let Some(chunk) = rg_meta.columns.get(self.leaf) else {
                values.push(None);
                meta_flags.push((false, None));
                continue;
            };
            let Some(stats) = chunk.statistics.as_ref() else {
                values.push(None);
                meta_flags.push((false, None));
                continue;
            };
            let resolved = resolve_row_group_stats(
                &parquet.file_metadata,
                self.leaf,
                descr,
                chunk,
                self.policy,
            );
            if is_min {
                values.push(resolved.converter_min);
                meta_flags.push((resolved.min_synthesized, stats.raw_min_is_exact()));
            } else {
                values.push(resolved.converter_max);
                meta_flags.push((resolved.max_synthesized, stats.raw_max_is_exact()));
            }
        }
        // Bounds that cannot be materialized, such as out-of-range narrow
        // integers and invalid UTF-8, also report NULL exactness.
        let converted = stat_column(&values, self.ir_value_type(), descr.physical_type())?;
        let is_null_type = matches!(converted.data(), ColumnData::Null);
        let validity = converted.nulls().map(par1_ir::IrNulls::mask);
        let flags: Vec<Option<StatValueRef<'_>>> = meta_flags
            .into_iter()
            .enumerate()
            .map(|(i, (synthesized, raw))| {
                if is_null_type || validity.is_some_and(|v| !v.is_valid(i)) {
                    return None;
                }
                (if synthesized { raw.map(|_| false) } else { raw }).map(StatValueRef::Bool)
            })
            .collect();
        stat_column(&flags, &IrType::Boolean, PhysicalType::BOOLEAN)
    }

    fn page_bounds(&self, row_group: usize, is_min: bool) -> Result<Option<IrColumn>> {
        let _ = self.row_group(row_group)?;
        let Some(ci) = self
            .metadata
            .page_index()
            .and_then(|pi| pi.column_index(row_group, self.leaf))
        else {
            return Ok(None);
        };
        let parquet = self.metadata.parquet_metadata();
        let descr = self.metadata.parquet_schema().column(self.leaf);
        let n = ci.num_pages();
        let mut values = Vec::with_capacity(n);
        for i in 0..n {
            let resolved =
                resolve_page_stats(&parquet.file_metadata, self.leaf, descr, &ci, i, None);
            values.push(if is_min {
                resolved.converter_min
            } else {
                resolved.converter_max
            });
        }
        stat_column(&values, self.ir_value_type(), descr.physical_type()).map(Some)
    }
}

/// Whether `value` may be in a column chunk with bloom filter `filter`:
/// `false` proves it is not.
///
/// The value is encoded in Parquet PLAIN format for `descr.physical_type()`
/// (`INT32`/`INT64`/`FLOAT`/`DOUBLE` little-endian, `INT96` 12 raw bytes,
/// `BYTE_ARRAY` raw bytes without a length prefix, `FIXED_LEN_BYTE_ARRAY`
/// exact `type_length()` bytes) and hashed with xxHash64 (seed 0).
///
/// For floating-point columns (`FLOAT`, `DOUBLE`, and `FLOAT16`), `NaN`
/// conservatively returns `Ok(true)`, and `±0.0` dual-probes both `+0.0` and
/// `-0.0` bit patterns so SQL `-0.0 == +0.0` equality holds.
///
/// Returns [`ParquetError::InvalidInput`] for `BOOLEAN` columns or if `value`
/// does not fit `descr`.
pub fn check_bloom_filter(
    filter: &Sbbf,
    value: &ScalarValue,
    descr: &ColumnDescriptor,
) -> Result<bool> {
    bloom::check_bloom_filter_impl(filter, value, descr)
}
