//! Metadata-based pruning helpers for callers implementing custom row-group
//! or page skipping: converting Parquet min/max/null statistics into native
//! columns ([`StatisticsConverter`], [`StatisticsTrustPolicy`]) and probing
//! Split Block Bloom Filters ([`check_bloom_filter`]).

pub(crate) mod bloom;
pub(crate) mod page_index;
mod stat_columns;
pub(crate) mod stats;
pub(crate) mod trust;

#[cfg(test)]
mod tests;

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
use crate::metadata::PreparedMetadata;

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

/// Turns the statistics of one leaf column into native columns, one entry per
/// row group or page, for a caller's own pruning.
///
/// Min and max values are returned as NULL wherever the file omits them,
/// records them with an untrusted or undefined column order, or fails the
/// configured [`StatisticsTrustPolicy`]. For `Dictionary(K, V)` columns,
/// min/max columns use the value type `V`.
#[derive(Debug, Clone, Copy)]
pub struct StatisticsConverter<'a> {
    metadata: &'a PreparedMetadata,
    leaf: usize,
    field: &'a IrField,
    policy: StatisticsTrustPolicy,
    missing_null_counts_as_zero: bool,
}

impl<'a> StatisticsConverter<'a> {
    /// A converter for leaf `leaf_index` of `metadata`. Fails if the leaf
    /// does not exist.
    pub fn try_new(metadata: &'a PreparedMetadata, leaf_index: usize) -> Result<Self> {
        let field = metadata
            .leaf_mapping()
            .field_for_leaf(leaf_index)
            .ok_or_else(|| {
                ParquetError::invalid_input_fmt(format_args!(
                    "The file has no leaf column {leaf_index}"
                ))
            })?;
        Ok(Self {
            metadata,
            leaf: leaf_index,
            field,
            policy: StatisticsTrustPolicy::default(),
            missing_null_counts_as_zero: false,
        })
    }

    /// A converter for the flat top-level column `name` of the schema
    /// (see [`LeafMapping::leaf_for_name`](crate::LeafMapping::leaf_for_name)). Fails if there is none.
    pub fn for_name(metadata: &'a PreparedMetadata, name: &str) -> Result<Self> {
        let leaf = metadata.leaf_mapping().leaf_for_name(name).ok_or_else(|| {
            ParquetError::invalid_input_fmt(format_args!(
                "The file has no primitive column {name:?}"
            ))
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

    /// The native field the statistics are typed as. Dictionary bounds
    /// use its value type, not the dictionary key type.
    pub fn field(&self) -> &'a IrField {
        self.field
    }

    fn ir_value_type(&self) -> &IrType {
        unwrap_dictionary_value(self.field.data_type())
    }

    /// Whether this column's min/max statistics are trusted under the
    /// policy; if not, the min/max columns are all NULL.
    pub fn min_max_trusted(&self) -> bool {
        let parquet = self.metadata.parquet_metadata();
        let descr = self.metadata.parquet_schema().column(self.leaf);
        column_min_max_trusted(
            parquet.file_metadata(),
            parquet.row_groups(),
            self.leaf,
            descr,
            self.policy,
        )
    }

    /// The minimum of each of `row_groups`, in that order; NULL where
    /// unknown or untrusted.
    pub fn row_group_mins(&self, row_groups: &[usize]) -> Result<IrColumn> {
        self.row_group_bounds(row_groups, true)
    }

    /// The maximum of each of `row_groups`, in that order; NULL where
    /// unknown or untrusted.
    pub fn row_group_maxes(&self, row_groups: &[usize]) -> Result<IrColumn> {
        self.row_group_bounds(row_groups, false)
    }

    /// The null count of each of `row_groups`; NULL where unknown (or `0` when
    /// [`Self::with_missing_null_counts_as_zero`] is `true`).
    pub fn row_group_null_counts(&self, row_groups: &[usize]) -> Result<IrColumn> {
        let mut counts = Vec::with_capacity(row_groups.len());
        for &rg in row_groups {
            let rg_meta = self.row_group(rg)?;
            let count = rg_meta
                .get_column(self.leaf)
                .and_then(|c| c.statistics())
                .and_then(|s| s.null_count())
                .or_else(|| self.missing_null_counts_as_zero.then_some(0));
            counts.push(count);
        }
        counts_column(counts)
    }

    /// The distinct count of each of `row_groups`; NULL where unknown.
    pub fn row_group_distinct_counts(&self, row_groups: &[usize]) -> Result<IrColumn> {
        let mut counts = Vec::with_capacity(row_groups.len());
        for &rg in row_groups {
            let rg_meta = self.row_group(rg)?;
            let count = rg_meta
                .get_column(self.leaf)
                .and_then(|c| c.statistics())
                .and_then(|s| s.distinct_count());
            counts.push(count);
        }
        counts_column(counts)
    }

    /// Whether the minimum of each of `row_groups` is a value of the column
    /// (not a bound); NULL where unknown or untrusted.
    pub fn row_group_is_min_exact(&self, row_groups: &[usize]) -> Result<IrColumn> {
        self.row_group_exactness(row_groups, true)
    }

    /// Whether the maximum of each of `row_groups` is a value of the column
    /// (not a bound); NULL where unknown or untrusted.
    pub fn row_group_is_max_exact(&self, row_groups: &[usize]) -> Result<IrColumn> {
        self.row_group_exactness(row_groups, false)
    }

    /// The minimum of each page of `row_group`, from the page index; `None`
    /// without one.
    pub fn page_mins(&self, row_group: usize) -> Result<Option<IrColumn>> {
        self.page_bounds(row_group, true)
    }

    /// The maximum of each page of `row_group`, from the page index; `None`
    /// without one.
    pub fn page_maxes(&self, row_group: usize) -> Result<Option<IrColumn>> {
        self.page_bounds(row_group, false)
    }

    /// The null count of each page of `row_group`, from the page index;
    /// `None` without one.
    pub fn page_null_counts(&self, row_group: usize) -> Result<Option<IrColumn>> {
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
    pub fn page_row_counts(&self, row_group: usize) -> Result<Option<IrColumn>> {
        let rg_meta = self.row_group(row_group)?;
        let Some(oi) = self
            .metadata
            .page_index()
            .and_then(|pi| pi.offset_index(row_group, self.leaf))
        else {
            return Ok(None);
        };
        let locs = oi.page_locations();
        let rg_rows = rg_meta.num_rows();
        let mut counts = Vec::with_capacity(locs.len());
        for (i, loc) in locs.iter().enumerate() {
            let next_row = locs
                .get(i + 1)
                .map_or(rg_rows, |next| next.first_row_index());
            let first_row = loc.first_row_index();
            let count = if first_row >= 0 && next_row >= first_row && next_row <= rg_rows {
                Some((next_row - first_row) as u64)
            } else {
                None
            };
            counts.push(count);
        }
        counts_column(counts).map(Some)
    }

    fn row_group(&self, rg: usize) -> Result<&'a par1_format::metadata::RowGroupMetaData> {
        let rgs = self.metadata.parquet_metadata().row_groups();
        rgs.get(rg).ok_or_else(|| {
            ParquetError::invalid_input_fmt(format_args!(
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
            let bound = rg_meta.get_column(self.leaf).and_then(|chunk| {
                let resolved = resolve_row_group_stats(
                    parquet.file_metadata(),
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
            let Some(chunk) = rg_meta.get_column(self.leaf) else {
                values.push(None);
                meta_flags.push((false, None));
                continue;
            };
            let Some(stats) = chunk.statistics() else {
                values.push(None);
                meta_flags.push((false, None));
                continue;
            };
            let resolved = resolve_row_group_stats(
                parquet.file_metadata(),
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
                resolve_page_stats(parquet.file_metadata(), self.leaf, descr, &ci, i, None);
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
/// Returns [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput) for `BOOLEAN` columns or if `value`
/// does not fit `descr`.
pub fn check_bloom_filter(
    filter: &Sbbf,
    value: &ScalarValue,
    descr: &ColumnDescriptor,
) -> Result<bool> {
    bloom::check_bloom_filter_impl(filter, value, descr)
}
