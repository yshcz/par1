//! Arrow-typed statistics helpers.

use crate::convert::column_to_arrow;
use arrow_array::{ArrayRef, BooleanArray, UInt64Array};
use arrow_schema::{DataType, FieldRef};

use super::{ParquetError, PreparedMetadata, Result};
pub use par1_reader::pruning::{StatisticsTrustPolicy, check_bloom_filter};

fn wrong_type() -> ParquetError {
    ParquetError::general("unexpected statistics type")
}

/// Turns the statistics of one leaf column into Arrow arrays, one entry per
/// row group or page, for a caller's own pruning.
#[derive(Debug, Clone, Copy)]
pub struct StatisticsConverter<'a> {
    inner: par1_reader::StatisticsConverter<'a>,
    field: &'a FieldRef,
}

impl<'a> StatisticsConverter<'a> {
    /// A converter for leaf `leaf_index` of `metadata`. Fails if the leaf
    /// does not exist.
    pub fn try_new(metadata: &'a PreparedMetadata, leaf_index: usize) -> Result<Self> {
        let field = metadata
            .leaf_mapping()
            .arrow_field_for_leaf(leaf_index)
            .ok_or_else(|| {
                ParquetError::invalid_input_fmt(format_args!(
                    "The file has no leaf column {leaf_index}"
                ))
            })?;
        let inner = par1_reader::StatisticsConverter::try_new(&metadata.native, leaf_index)?;
        Ok(Self { inner, field })
    }

    /// A converter for the flat top-level column `name` of the Arrow schema
    /// (see [`LeafMapping::leaf_for_name`](super::LeafMapping::leaf_for_name)). Fails if there is none.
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
    /// unknown or untrusted.
    pub fn row_group_mins(&self, row_groups: &[usize]) -> Result<ArrayRef> {
        let column = self.inner.row_group_mins(row_groups)?;
        column_to_arrow(column, self.value_type())
    }

    /// The maximum of each of `row_groups`, in that order; NULL where
    /// unknown or untrusted.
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

    /// The null count of each of `row_groups`; NULL where unknown.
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

    /// The minimum of each page of `row_group`, from the page index; `None`
    /// without one.
    pub fn page_mins(&self, row_group: usize) -> Result<Option<ArrayRef>> {
        self.inner
            .page_mins(row_group)?
            .map(|column| column_to_arrow(column, self.value_type()))
            .transpose()
    }

    /// The maximum of each page of `row_group`, from the page index; `None`
    /// without one.
    pub fn page_maxes(&self, row_group: usize) -> Result<Option<ArrayRef>> {
        self.inner
            .page_maxes(row_group)?
            .map(|column| column_to_arrow(column, self.value_type()))
            .transpose()
    }

    /// The null count of each page of `row_group`, from the page index;
    /// `None` without one.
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
