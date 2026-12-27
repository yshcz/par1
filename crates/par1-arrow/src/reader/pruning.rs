//! Arrow-typed metadata pruning helpers for custom row-group and page
//! skipping.
//!
//! Extract row-group and page min/max, null-count, distinct-count,
//! page-row-count, and geospatial statistics with [`StatisticsConverter`]
//! under a chosen [`StatisticsTrustPolicy`], prune geospatial row groups via
//! [`prune_row_groups_by_bbox`] and [`row_group_may_match_bbox`], or probe
//! loaded Split Block Bloom Filters with [`check_bloom_filter`]. Pass the
//! surviving row groups and optional per-row-group selections into
//! [`ScanOptions::with_rows`](super::ScanOptions::with_rows) via
//! [`Rows::builder`](super::Rows::builder).
//!
//! # Example
//!
//! ```
//! # #[cfg(all(feature = "reader", feature = "writer"))]
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! use std::sync::Arc;
//!
//! use arrow_array::{Int64Array, RecordBatch};
//! use arrow_schema::{DataType, Field, Schema};
//! use bytes::Bytes;
//! use par1_arrow::reader::{OpenOptions, ParquetFile, StatisticsConverter};
//! use par1_arrow::writer::{ParquetWriter, WriteOptions};
//!
//! let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
//! let batch = RecordBatch::try_new(
//!     Arc::clone(&schema),
//!     vec![Arc::new(Int64Array::from(vec![10, 20, 30, 40]))],
//! )?;
//! let mut buf = Vec::new();
//! let opts = WriteOptions::new().with_max_row_group_rows(Some(2));
//! let mut writer = ParquetWriter::try_new_with(&mut buf, schema, opts)?;
//! writer.write(&batch)?;
//! writer.finish()?;
//!
//! let file = ParquetFile::open(&Bytes::from(buf), OpenOptions::default())?;
//! let conv = StatisticsConverter::for_name(&file, "id")?;
//! assert!(conv.min_max_trusted());
//!
//! let mins = conv.row_group_mins(&[0, 1])?;
//! let mins = mins.as_any().downcast_ref::<Int64Array>().expect("Int64 mins");
//! assert_eq!(mins.values().as_ref(), &[10, 30]);
//!
//! let maxes = conv.row_group_maxes(&[0, 1])?;
//! let maxes = maxes.as_any().downcast_ref::<Int64Array>().expect("Int64 maxes");
//! assert_eq!(maxes.values().as_ref(), &[20, 40]);
//! # Ok(())
//! # }
//! # #[cfg(not(all(feature = "reader", feature = "writer")))]
//! # fn main() {}
//! ```

use crate::convert::column_to_arrow;
use arrow_array::{ArrayRef, BooleanArray, UInt64Array};
use arrow_schema::{DataType, FieldRef};

use super::{ParquetError, ParquetFile, Result};
pub use par1_reader::pruning::{
    BoundingBox, GeospatialStatistics, StatisticsTrustPolicy, check_bloom_filter,
    geography_bbox_may_intersect, geometry_bbox_may_intersect, prune_row_groups_by_bbox,
    row_group_may_match_bbox,
};

fn wrong_type() -> ParquetError {
    ParquetError::general("unexpected statistics type")
}

/// Turns the statistics of one leaf column into Arrow arrays, one entry per
/// row group or page, for a caller's own pruning.
///
/// For `Dictionary(K, V)` columns, min and max arrays are unwrapped to the
/// value type `V`. Wherever statistics are missing or the column's min/max
/// order is untrusted under the active [`StatisticsTrustPolicy`] (when
/// [`Self::min_max_trusted`] is `false`), min and max entries are returned as
/// NULL (producing all-NULL arrays for untrusted columns).
#[derive(Debug, Clone, Copy)]
pub struct StatisticsConverter<'a> {
    inner: par1_reader::StatisticsConverter<'a>,
    field: &'a FieldRef,
}

impl<'a> StatisticsConverter<'a> {
    /// A converter for leaf `leaf_index` of `file`. Fails if the leaf does not
    /// exist.
    pub fn try_new(file: &'a ParquetFile, leaf_index: usize) -> Result<Self> {
        let field = file
            .leaf_mapping()
            .arrow_field_for_leaf(leaf_index)
            .ok_or_else(|| {
                ParquetError::invalid_input_fmt(format_args!(
                    "The file has no leaf column {leaf_index}"
                ))
            })?;
        let inner = par1_reader::StatisticsConverter::try_new(&file.native, leaf_index)?;
        Ok(Self { inner, field })
    }

    /// A converter for the flat top-level column `name` of the Arrow schema
    /// (see [`LeafMapping::leaf_for_name`](super::LeafMapping::leaf_for_name)). Fails if there is none.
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
        self.inner = self.inner.with_trust_policy(policy);
        self
    }

    /// Whether a missing null count reads as 0 (default: `false`, it reads
    /// as NULL, as the specification says).
    pub fn with_missing_null_counts_as_zero(mut self, v: bool) -> Self {
        self.inner = self.inner.with_missing_null_counts_as_zero(v);
        self
    }

    /// The leaf column.
    pub fn leaf_index(&self) -> usize {
        self.inner.leaf_index()
    }

    /// The Arrow field the statistics are typed as.
    pub fn arrow_field(&self) -> &'a FieldRef {
        self.field
    }

    /// Whether this column's min/max statistics are trusted under the
    /// policy; if not, the min/max arrays are all NULL.
    pub fn min_max_trusted(&self) -> bool {
        self.inner.min_max_trusted()
    }

    /// The minimum of each of `row_groups`, in that order; NULL where
    /// unknown, untrusted, or shorter than `N` for `FixedSizeBinary(N)`.
    pub fn row_group_mins(&self, row_groups: &[usize]) -> Result<ArrayRef> {
        let column = self.inner.row_group_mins(row_groups)?;
        column_to_arrow(column, self.value_type())
    }

    /// The maximum of each of `row_groups`, in that order; NULL where
    /// unknown, untrusted, or shorter than `N` for `FixedSizeBinary(N)`.
    pub fn row_group_maxes(&self, row_groups: &[usize]) -> Result<ArrayRef> {
        let column = self.inner.row_group_maxes(row_groups)?;
        column_to_arrow(column, self.value_type())
    }

    fn value_type(&self) -> &DataType {
        let mut data_type = self.field.data_type();
        while let DataType::Dictionary(_, values) = data_type {
            data_type = values;
        }
        data_type
    }

    /// The null count of each of `row_groups`; NULL where unknown (or `0`
    /// when [`Self::with_missing_null_counts_as_zero`] is `true` or the leaf
    /// has `max_def_level == 0`).
    pub fn row_group_null_counts(&self, row_groups: &[usize]) -> Result<UInt64Array> {
        let column = self.inner.row_group_null_counts(row_groups)?;
        column_to_arrow(column, &DataType::UInt64)?
            .as_any()
            .downcast_ref::<UInt64Array>()
            .cloned()
            .ok_or_else(wrong_type)
    }

    /// The distinct count of each of `row_groups`; NULL where unknown.
    pub fn row_group_distinct_counts(&self, row_groups: &[usize]) -> Result<UInt64Array> {
        let column = self.inner.row_group_distinct_counts(row_groups)?;
        column_to_arrow(column, &DataType::UInt64)?
            .as_any()
            .downcast_ref::<UInt64Array>()
            .cloned()
            .ok_or_else(wrong_type)
    }

    /// Whether the minimum of each of `row_groups` is a value of the column
    /// (not a bound); NULL where unknown.
    pub fn row_group_is_min_exact(&self, row_groups: &[usize]) -> Result<BooleanArray> {
        let column = self.inner.row_group_is_min_exact(row_groups)?;
        column_to_arrow(column, &DataType::Boolean)?
            .as_any()
            .downcast_ref::<BooleanArray>()
            .cloned()
            .ok_or_else(wrong_type)
    }

    /// Whether the maximum of each of `row_groups` is a value of the column
    /// (not a bound); NULL where unknown.
    pub fn row_group_is_max_exact(&self, row_groups: &[usize]) -> Result<BooleanArray> {
        let column = self.inner.row_group_is_max_exact(row_groups)?;
        column_to_arrow(column, &DataType::Boolean)?
            .as_any()
            .downcast_ref::<BooleanArray>()
            .cloned()
            .ok_or_else(wrong_type)
    }

    /// The geospatial statistics of each of `row_groups`, in that order;
    /// `None` where absent.
    pub fn row_group_geospatial_statistics(
        &self,
        row_groups: &[usize],
    ) -> Result<Vec<Option<GeospatialStatistics>>> {
        self.inner.row_group_geospatial_statistics(row_groups)
    }

    /// Evaluates whether each of `row_groups` may contain rows matching
    /// `query`, in the same order as `row_groups`.
    ///
    /// Fails closed (returns `true`) whenever geospatial bounds are absent,
    /// invalid, or non-geospatial. When `null_allowed` is `true`, only row
    /// groups known to be null-free (`null_count == Some(0)`) can be pruned on
    /// disjoint bounding boxes.
    pub fn row_group_bbox_may_intersect(
        &self,
        row_groups: &[usize],
        query: &BoundingBox,
        null_allowed: bool,
    ) -> Result<Vec<bool>> {
        self.inner
            .row_group_bbox_may_intersect(row_groups, query, null_allowed)
    }

    /// The minimum of each page of `row_group`, from the page index; `None`
    /// without one. Entries are NULL where unknown, untrusted, or shorter
    /// than `N` for `FixedSizeBinary(N)`.
    pub fn page_mins(&self, row_group: usize) -> Result<Option<ArrayRef>> {
        self.inner
            .page_mins(row_group)?
            .map(|column| column_to_arrow(column, self.value_type()))
            .transpose()
    }

    /// The maximum of each page of `row_group`, from the page index; `None`
    /// without one. Entries are NULL where unknown, untrusted, or shorter
    /// than `N` for `FixedSizeBinary(N)`.
    pub fn page_maxes(&self, row_group: usize) -> Result<Option<ArrayRef>> {
        self.inner
            .page_maxes(row_group)?
            .map(|column| column_to_arrow(column, self.value_type()))
            .transpose()
    }

    /// The null count of each page of `row_group`, from the page index;
    /// `None` without one. Leaves with `max_def_level == 0` always report `0`.
    pub fn page_null_counts(&self, row_group: usize) -> Result<Option<UInt64Array>> {
        self.inner
            .page_null_counts(row_group)?
            .map(|column| {
                column_to_arrow(column, &DataType::UInt64)?
                    .as_any()
                    .downcast_ref::<UInt64Array>()
                    .cloned()
                    .ok_or_else(wrong_type)
            })
            .transpose()
    }

    /// The row count of each page of `row_group`, from the offset index;
    /// `None` without one.
    pub fn page_row_counts(&self, row_group: usize) -> Result<Option<UInt64Array>> {
        self.inner
            .page_row_counts(row_group)?
            .map(|column| {
                column_to_arrow(column, &DataType::UInt64)?
                    .as_any()
                    .downcast_ref::<UInt64Array>()
                    .cloned()
                    .ok_or_else(wrong_type)
            })
            .transpose()
    }
}
