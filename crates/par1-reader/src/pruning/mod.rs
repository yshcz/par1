//! Metadata-based pruning helpers for callers implementing custom row-group
//! or page skipping or inspecting Parquet statistics directly.
//!
//! Normal reads configured with
//! [`ScanOptions::with_filter`](crate::ScanOptions::with_filter) run
//! statistics, bloom-filter, and page-index pruning automatically inside
//! [`ParquetScan`](crate::ParquetScan). Use this module when you want to
//! convert Parquet min/max/null/exactness statistics into native [`IrColumn`]s
//! ([`StatisticsConverter`], [`StatisticsTrustPolicy`]) or probe Split Block
//! Bloom Filters ([`check_bloom_filter`]) yourself.

pub(crate) mod bloom;
pub mod geospatial;
pub(crate) mod page_index;
pub(crate) mod row_group;
mod stat_columns;
pub(crate) mod stats;
pub(crate) mod trust;
pub(crate) mod virtual_cols;

pub use geospatial::{
    BoundingBox, GeospatialStatistics, geography_bbox_may_intersect, geometry_bbox_may_intersect,
    prune_row_groups_by_bbox, row_group_may_match_bbox,
};

#[cfg(test)]
mod tests;

use par1_format::bloom_filter::Sbbf;
use par1_format::errors::{ParquetError, Result};
use par1_format::metadata::{ColumnChunk, RowGroupView};
use par1_format::schema::ColumnDescriptor;
use par1_format::types::PhysicalType;
use par1_ir::bitmap::BitBuilder;
use par1_ir::column::IrBuf;
use par1_ir::geospatial::validate_query_bbox;
use par1_ir::schema::{IrField, IrType};
use par1_ir::{IrColumn, Validity};

use crate::file::ParquetFile;
use crate::filter::ScalarValue;
use crate::filter::predicate::unwrap_dictionary_value;

use self::stat_columns::stat_column;
use self::trust::{
    StatValueRef, column_min_max_trusted, resolve_page_stats, resolve_row_group_stats,
};

fn counts_column(counts: Vec<Option<u64>>) -> Result<IrColumn> {
    let len = counts.len();
    let mut bits = BitBuilder::new(len);
    let mut slots = Vec::with_capacity(len);
    let mut set = 0;
    for count in counts {
        bits.append(count.is_some());
        set += usize::from(count.is_some());
        slots.push(count.unwrap_or_default());
    }
    let nulls = (set != len)
        .then(|| Validity::from_bit_buf(bits.finish_bit_buf()))
        .flatten();
    Ok(IrColumn::from_typed(
        &IrType::UInt64,
        IrBuf::from_vec(slots),
        0,
        len,
        nulls,
    )?)
}

/// Which legacy row-group min/max statistics a [`StatisticsConverter`] trusts.
///
/// Applies to deprecated row-group `min`/`max` fields only; modern
/// `min_value`/`max_value` fields and page-level
/// [`ColumnIndex`](par1_format::metadata::ColumnIndex) bounds always follow
/// the footer's `column_orders` and are unaffected by this policy.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum StatisticsTrustPolicy {
    /// Enforces the Parquet specification and known legacy writer workarounds:
    /// rejects deprecated `min`/`max` bounds from older `parquet-mr` versions
    /// that reused mutable byte buffers in place and corrupted binary min/max
    /// values (PARQUET-251), rejects deprecated `min`/`max` on unsigned
    /// integers, strings, binaries, and fixed-length decimals where older
    /// writers used signed physical comparison instead of the column's logical
    /// sort order (PARQUET-686, except when `min == max` and not affected by
    /// buffer-reuse corruption), and rejects `INT96` columns (which have no
    /// defined sort order).
    #[default]
    SpecCompliant,
    /// Trusts whatever the column order allows, skipping `created_by`
    /// writer-version corruption checks on deprecated `min`/`max` statistics.
    IgnoreWriterWorkarounds,
}

/// Turns the statistics of one leaf column into native [`IrColumn`]s, one entry
/// per row group or page, for custom pruning or metadata inspection.
///
/// Min and max values are returned as NULL wherever the file omits them,
/// records them with an untrusted or undefined column order, fails the
/// configured [`StatisticsTrustPolicy`], or stores a prefix-truncated bound
/// shorter than `N` for [`IrType::FixedSizeBinary(N)`](IrType::FixedSizeBinary)
/// (internal row-group and page pruning still uses truncated plain FLBA
/// bounds). For [`IrType::Dict`] columns, min/max columns use the dictionary's
/// value type.
#[derive(Debug, Clone, Copy)]
pub struct StatisticsConverter<'a> {
    file: &'a ParquetFile,
    leaf: usize,
    field: &'a IrField,
    policy: StatisticsTrustPolicy,
    missing_null_counts_as_zero: bool,
}

impl<'a> StatisticsConverter<'a> {
    /// A converter for leaf `leaf_index` of `file`. Fails if the leaf
    /// does not exist.
    pub fn try_new(file: &'a ParquetFile, leaf_index: usize) -> Result<Self> {
        let field = file
            .leaf_mapping()
            .field_for_leaf(leaf_index)
            .ok_or_else(|| {
                ParquetError::invalid_input_fmt(format_args!(
                    "The file has no leaf column {leaf_index}"
                ))
            })?;
        Ok(Self {
            file,
            leaf: leaf_index,
            field,
            policy: StatisticsTrustPolicy::default(),
            missing_null_counts_as_zero: false,
        })
    }

    /// A converter for the flat top-level column `name` of the schema
    /// (see [`LeafMapping::leaf_for_name`](crate::LeafMapping::leaf_for_name)). Fails if there is none.
    pub fn for_name(file: &'a ParquetFile, name: &str) -> Result<Self> {
        let leaf = file.leaf_mapping().leaf_for_name(name).ok_or_else(|| {
            ParquetError::invalid_input_fmt(format_args!(
                "The file has no primitive column {name:?}"
            ))
        })?;
        Self::try_new(file, leaf)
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
        let parquet = self.file.footer_view();
        let descr = self.file.parquet_schema().column(self.leaf);
        column_min_max_trusted(parquet, self.leaf, descr, self.policy)
    }

    /// The minimum of each of `row_groups`, in that order; NULL where
    /// unknown, untrusted, or shorter than `N` for `FixedSizeBinary(N)`.
    pub fn row_group_mins(&self, row_groups: &[usize]) -> Result<IrColumn> {
        self.row_group_bounds(row_groups, true)
    }

    /// The maximum of each of `row_groups`, in that order; NULL where
    /// unknown, untrusted, or shorter than `N` for `FixedSizeBinary(N)`.
    pub fn row_group_maxes(&self, row_groups: &[usize]) -> Result<IrColumn> {
        self.row_group_bounds(row_groups, false)
    }

    /// The null count of each of `row_groups` as an [`IrType::UInt64`] column;
    /// always `0` for `REQUIRED` columns (`max_def_level() == 0`), and NULL
    /// where unknown or corrupt (such as `null_count > num_values` or an
    /// all-NULL claim contradicting non-empty `GeospatialStatistics`) for
    /// nullable columns (missing counts become `0` when
    /// [`Self::with_missing_null_counts_as_zero`] is `true`).
    pub fn row_group_null_counts(&self, row_groups: &[usize]) -> Result<IrColumn> {
        let is_required = self.file.parquet_schema().column(self.leaf).max_def_level() == 0;
        let mut counts = Vec::with_capacity(row_groups.len());
        for &rg in row_groups {
            let rg_meta = self.row_group(rg)?;
            let count = if self.leaf < rg_meta.num_columns() {
                if is_required {
                    Some(0)
                } else {
                    let chunk = rg_meta.try_column(self.leaf)?;
                    let num_values = u64::try_from(chunk.num_values()).ok();
                    match chunk.statistics().and_then(|s| s.null_count()) {
                        None => self.missing_null_counts_as_zero.then_some(0),
                        Some(nc) => {
                            let corrupt = num_values.is_some_and(|nv| {
                                nc > nv
                                    || (nv > 0
                                        && nc == nv
                                        && chunk
                                            .geospatial_statistics()
                                            .is_some_and(|g| !g.is_empty()))
                            });
                            (!corrupt).then_some(nc)
                        }
                    }
                }
            } else {
                self.missing_null_counts_as_zero.then_some(0)
            };
            counts.push(count);
        }
        counts_column(counts)
    }

    /// The distinct count of each of `row_groups` as an [`IrType::UInt64`]
    /// column; NULL where unknown.
    pub fn row_group_distinct_counts(&self, row_groups: &[usize]) -> Result<IrColumn> {
        let mut counts = Vec::with_capacity(row_groups.len());
        for &rg in row_groups {
            let rg_meta = self.row_group(rg)?;
            let count = if self.leaf < rg_meta.num_columns() {
                rg_meta
                    .try_column(self.leaf)?
                    .statistics()
                    .and_then(|s| s.distinct_count())
            } else {
                None
            };
            counts.push(count);
        }
        counts_column(counts)
    }

    /// Whether the minimum of each of `row_groups` is an exact value of the
    /// column (rather than a widened or truncated bound) as an
    /// [`IrType::Boolean`] column; NULL where unknown or untrusted.
    pub fn row_group_is_min_exact(&self, row_groups: &[usize]) -> Result<IrColumn> {
        self.row_group_exactness(row_groups, true)
    }

    /// Whether the maximum of each of `row_groups` is an exact value of the
    /// column (rather than a widened or truncated bound) as an
    /// [`IrType::Boolean`] column; NULL where unknown or untrusted.
    pub fn row_group_is_max_exact(&self, row_groups: &[usize]) -> Result<IrColumn> {
        self.row_group_exactness(row_groups, false)
    }

    /// The column-chunk [`GeospatialStatistics`] of each of `row_groups`, in
    /// that order; `None` where omitted or skipped while decoding the footer.
    pub fn row_group_geospatial_statistics(
        &self,
        row_groups: &[usize],
    ) -> Result<Vec<Option<GeospatialStatistics>>> {
        let mut out = Vec::with_capacity(row_groups.len());
        for &rg in row_groups {
            let rg_meta = self.row_group(rg)?;
            let stats = if self.leaf < rg_meta.num_columns() {
                rg_meta
                    .try_column(self.leaf)?
                    .geospatial_statistics()
                    .cloned()
            } else {
                None
            };
            out.push(stats);
        }
        Ok(out)
    }

    /// Evaluates whether each of `row_groups` may contain rows whose geospatial
    /// value intersects `query` (or are NULL when `null_allowed` is `true`).
    ///
    /// Supports both `GEOMETRY` and `GEOGRAPHY` columns using the same
    /// fail-closed bounding-box and null-count semantics as
    /// [`row_group_may_match_bbox`].
    pub fn row_group_bbox_may_intersect(
        &self,
        row_groups: &[usize],
        query: &BoundingBox,
        null_allowed: bool,
    ) -> Result<Vec<bool>> {
        validate_query_bbox(query)?;
        let descr = self.file.parquet_schema().column(self.leaf);
        let mut out = Vec::with_capacity(row_groups.len());
        for &rg in row_groups {
            let rg_meta = self.row_group(rg)?;
            let keep = if self.leaf < rg_meta.num_columns() {
                let chunk = rg_meta.try_column(self.leaf)?;
                row_group_may_match_bbox(&chunk, descr, query, null_allowed)?
            } else {
                true
            };
            out.push(keep);
        }
        Ok(out)
    }

    /// The minimum of each page of `row_group`, from the loaded page index;
    /// `None` without one. Entries are NULL where unknown, untrusted, or
    /// shorter than `N` for `FixedSizeBinary(N)`.
    ///
    /// Page-level bounds always follow the footer's modern `column_orders`
    /// rather than [`StatisticsTrustPolicy`].
    pub fn page_mins(&self, row_group: usize) -> Result<Option<IrColumn>> {
        self.page_bounds(row_group, true)
    }

    /// The maximum of each page of `row_group`, from the loaded page index;
    /// `None` without one. Entries are NULL where unknown, untrusted, or
    /// shorter than `N` for `FixedSizeBinary(N)`.
    ///
    /// Page-level bounds always follow the footer's modern `column_orders`
    /// rather than [`StatisticsTrustPolicy`].
    pub fn page_maxes(&self, row_group: usize) -> Result<Option<IrColumn>> {
        self.page_bounds(row_group, false)
    }

    /// The null count of each page of `row_group` as an [`IrType::UInt64`]
    /// column, from the loaded column index; `None` without one.
    ///
    /// Leaves with `max_def_level == 0` always report `0`; otherwise missing
    /// counts read as NULL (or `0` when
    /// [`Self::with_missing_null_counts_as_zero`] is `true` and the page is
    /// not a null page).
    pub fn page_null_counts(&self, row_group: usize) -> Result<Option<IrColumn>> {
        let _ = self.row_group(row_group)?;
        let Some(ci) = self
            .file
            .page_index()
            .and_then(|pi| pi.column_index(row_group, self.leaf))
        else {
            return Ok(None);
        };
        let is_required = self.file.parquet_schema().column(self.leaf).max_def_level() == 0;
        let n = ci.num_pages();
        let counts: Vec<Option<u64>> = if is_required {
            vec![Some(0); n]
        } else {
            match ci.null_counts() {
                Some(raw) => (0..n)
                    .map(|i| {
                        let c = raw.get(i).copied()?;
                        u64::try_from(c).ok()
                    })
                    .collect(),
                None => (0..n)
                    .map(|i| (!ci.is_null_page(i) && self.missing_null_counts_as_zero).then_some(0))
                    .collect(),
            }
        };
        counts_column(counts).map(Some)
    }

    /// The row count of each page of `row_group` as an [`IrType::UInt64`]
    /// column, from the loaded offset index; `None` without one.
    pub fn page_row_counts(&self, row_group: usize) -> Result<Option<IrColumn>> {
        let rg_meta = self.row_group(row_group)?;
        let Some(oi) = self
            .file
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

    fn row_group(&self, rg: usize) -> Result<RowGroupView<'a>> {
        let footer = self.file.footer_view();
        footer.get_row_group(rg).ok_or_else(|| {
            ParquetError::invalid_input_fmt(format_args!(
                "Row group {rg} out of range (file has {} row groups)",
                footer.num_row_groups()
            ))
        })
    }

    fn row_group_bounds(&self, row_groups: &[usize], is_min: bool) -> Result<IrColumn> {
        let parquet = self.file.footer();
        let descr = self.file.parquet_schema().column(self.leaf);
        let mut chunks: Vec<Option<ColumnChunk<'a>>> = Vec::with_capacity(row_groups.len());
        for &rg in row_groups {
            let rg_meta = self.row_group(rg)?;
            let chunk = (self.leaf < rg_meta.num_columns())
                .then(|| rg_meta.try_column(self.leaf))
                .transpose()?;
            chunks.push(chunk);
        }
        let mut values = Vec::with_capacity(chunks.len());
        for chunk in &chunks {
            let bound = chunk.as_ref().and_then(|chunk| {
                let resolved = resolve_row_group_stats(
                    parquet.properties(),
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
        let parquet = self.file.footer();
        let descr = self.file.parquet_schema().column(self.leaf);
        let mut chunks: Vec<Option<ColumnChunk<'a>>> = Vec::with_capacity(row_groups.len());
        for &rg in row_groups {
            let rg_meta = self.row_group(rg)?;
            let chunk = (self.leaf < rg_meta.num_columns())
                .then(|| rg_meta.try_column(self.leaf))
                .transpose()?;
            chunks.push(chunk);
        }
        let mut values = Vec::with_capacity(chunks.len());
        let mut meta_flags = Vec::with_capacity(chunks.len());
        for chunk in &chunks {
            let Some(chunk) = chunk.as_ref() else {
                values.push(None);
                meta_flags.push((false, None));
                continue;
            };
            let Some(stats) = chunk.statistics() else {
                values.push(None);
                meta_flags.push((false, None));
                continue;
            };
            let resolved =
                resolve_row_group_stats(parquet.properties(), self.leaf, descr, chunk, self.policy);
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
        let is_null_type = matches!(converted.data(), par1_ir::IrData::Null);
        let validity = converted.mask();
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
            .file
            .page_index()
            .and_then(|pi| pi.column_index(row_group, self.leaf))
        else {
            return Ok(None);
        };
        let parquet = self.file.footer();
        let descr = self.file.parquet_schema().column(self.leaf);
        let n = ci.num_pages();
        let mut values = Vec::with_capacity(n);
        for i in 0..n {
            let resolved = resolve_page_stats(parquet.properties(), self.leaf, descr, &ci, i, None);
            values.push(if is_min {
                resolved.converter_min
            } else {
                resolved.converter_max
            });
        }
        stat_column(&values, self.ir_value_type(), descr.physical_type()).map(Some)
    }
}

/// Probes a Split Block Bloom Filter ([`Sbbf`]) to test whether `value`
/// ([`ScalarValue`]) may be present in a column chunk described by `descr`
/// ([`ColumnDescriptor`]): `Ok(false)` proves the value is absent.
///
/// The value is encoded in Parquet PLAIN format for
/// [`ColumnDescriptor::physical_type`] ([`PhysicalType::INT32`],
/// [`PhysicalType::INT64`], [`PhysicalType::FLOAT`], and
/// [`PhysicalType::DOUBLE`] little-endian, [`PhysicalType::INT96`] 12 raw
/// bytes, [`PhysicalType::BYTE_ARRAY`] raw bytes without a length prefix, and
/// [`PhysicalType::FIXED_LEN_BYTE_ARRAY`] exact
/// [`ColumnDescriptor::type_length`] bytes) and hashed with xxHash64 (seed 0).
///
/// For floating-point columns (`FLOAT`, `DOUBLE`, and `FLOAT16`), `NaN`
/// conservatively returns `Ok(true)`, and `±0.0` dual-probes both `+0.0` and
/// `-0.0` bit patterns so SQL `-0.0 == +0.0` equality holds.
///
/// Returns
/// [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput)
/// for [`PhysicalType::BOOLEAN`] columns or if `value` does not fit `descr`.
pub fn check_bloom_filter(
    filter: &Sbbf,
    value: &ScalarValue,
    descr: &ColumnDescriptor,
) -> Result<bool> {
    bloom::check_bloom_filter_impl(filter, value, descr)
}
