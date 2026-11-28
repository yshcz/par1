//! What a caller that prunes by itself needs: the mapping between Arrow
//! fields and Parquet leaf columns ([`LeafMapping`]), statistics as Arrow
//! arrays ([`StatisticsConverter`]), and bloom filter probes
//! ([`check_bloom_filter`]).

use arrow_array::{ArrayRef, BooleanArray, UInt64Array};
use arrow_schema::FieldRef;
use par1_format::bloom_filter::Sbbf;
use par1_format::errors::{ParquetError, Result};
use par1_format::schema::ColumnDescriptor;

use crate::filter::ScalarValue;
use crate::metadata::ReaderMetadata;
use crate::settings::Projection;
use crate::{nyi, nyi_value};

/// Maps names, paths and Parquet `field_id`s to Parquet leaf column
/// indices, and leaves to their Arrow fields, for one file.
#[derive(Debug, Clone, Default)]
pub struct LeafMapping {
    /// The path of every leaf and the leaf, sorted by path.
    paths: Vec<(Vec<String>, usize)>,
    /// The `field_id` of every leaf that has one and the leaf, sorted.
    field_ids: Vec<(i32, usize)>,
    /// The Arrow field of every leaf, by leaf index.
    fields: Vec<FieldRef>,
}

impl LeafMapping {
    /// The leaf of the top-level primitive column `name`.
    pub fn leaf_for_name(&self, name: &str) -> Option<usize> {
        self.leaf_for_path(&[name])
    }

    /// The leaf at `path`, one name per level.
    pub fn leaf_for_path(&self, path: &[&str]) -> Option<usize> {
        let i = self
            .paths
            .binary_search_by(|(p, _)| p.iter().map(String::as_str).cmp(path.iter().copied()))
            .ok()?;
        Some(self.paths[i].1)
    }

    /// The leaf with Parquet `field_id`.
    pub fn leaf_for_field_id(&self, field_id: i32) -> Option<usize> {
        let i = self
            .field_ids
            .binary_search_by_key(&field_id, |&(id, _)| id)
            .ok()?;
        Some(self.field_ids[i].1)
    }

    /// The Arrow field leaf `leaf` is read as.
    pub fn arrow_field_for_leaf(&self, leaf: usize) -> Option<&FieldRef> {
        self.fields.get(leaf)
    }

    /// The leaves `projection` selects, in schema order, for
    /// [`Projection::Leaves`]. Fails if it names a field that does not
    /// exist.
    pub fn resolve_projection(&self, projection: &Projection) -> Result<Vec<usize>> {
        let _ = projection;
        nyi("LeafMapping::resolve_projection")
    }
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
#[derive(Debug, Clone, Copy)]
pub struct StatisticsConverter<'a> {
    metadata: &'a ReaderMetadata,
    leaf: usize,
    field: &'a FieldRef,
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
            policy: StatisticsTrustPolicy::default(),
            missing_null_counts_as_zero: false,
        })
    }

    /// A converter for the top-level primitive column `name`. Fails if there
    /// is none.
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

    /// Whether this column's min/max statistics are trusted under the
    /// policy; if not, the min/max arrays are all NULL.
    pub fn min_max_trusted(&self) -> bool {
        let _ = (self.metadata, self.policy, self.missing_null_counts_as_zero);
        nyi_value("StatisticsConverter::min_max_trusted", false)
    }

    /// The minimum of each of `row_groups`, in that order; NULL where
    /// unknown or untrusted.
    pub fn row_group_mins(&self, row_groups: &[usize]) -> Result<ArrayRef> {
        let _ = row_groups;
        nyi("StatisticsConverter::row_group_mins")
    }

    /// The maximum of each of `row_groups`, in that order; NULL where
    /// unknown or untrusted.
    pub fn row_group_maxes(&self, row_groups: &[usize]) -> Result<ArrayRef> {
        let _ = row_groups;
        nyi("StatisticsConverter::row_group_maxes")
    }

    /// The null count of each of `row_groups`; NULL where unknown.
    pub fn row_group_null_counts(&self, row_groups: &[usize]) -> Result<UInt64Array> {
        let _ = row_groups;
        nyi("StatisticsConverter::row_group_null_counts")
    }

    /// The distinct count of each of `row_groups`; NULL where unknown.
    pub fn row_group_distinct_counts(&self, row_groups: &[usize]) -> Result<UInt64Array> {
        let _ = row_groups;
        nyi("StatisticsConverter::row_group_distinct_counts")
    }

    /// Whether the minimum of each of `row_groups` is a value of the column
    /// (not a bound); NULL where unknown.
    pub fn row_group_is_min_exact(&self, row_groups: &[usize]) -> Result<BooleanArray> {
        let _ = row_groups;
        nyi("StatisticsConverter::row_group_is_min_exact")
    }

    /// Whether the maximum of each of `row_groups` is a value of the column
    /// (not a bound); NULL where unknown.
    pub fn row_group_is_max_exact(&self, row_groups: &[usize]) -> Result<BooleanArray> {
        let _ = row_groups;
        nyi("StatisticsConverter::row_group_is_max_exact")
    }

    /// The minimum of each page of `row_group`, from the page index; `None`
    /// without one.
    pub fn page_mins(&self, row_group: usize) -> Result<Option<ArrayRef>> {
        let _ = row_group;
        nyi("StatisticsConverter::page_mins")
    }

    /// The maximum of each page of `row_group`, from the page index; `None`
    /// without one.
    pub fn page_maxes(&self, row_group: usize) -> Result<Option<ArrayRef>> {
        let _ = row_group;
        nyi("StatisticsConverter::page_maxes")
    }

    /// The null count of each page of `row_group`, from the page index;
    /// `None` without one.
    pub fn page_null_counts(&self, row_group: usize) -> Result<Option<UInt64Array>> {
        let _ = row_group;
        nyi("StatisticsConverter::page_null_counts")
    }

    /// The row count of each page of `row_group`, from the offset index;
    /// `None` without one.
    pub fn page_row_counts(&self, row_group: usize) -> Result<Option<UInt64Array>> {
        let _ = row_group;
        nyi("StatisticsConverter::page_row_counts")
    }
}

/// Whether `value` may be in a column chunk with bloom filter `filter`:
/// `false` proves it is not. The value is hashed as the specification says
/// (xxHash64, seed 0, over its PLAIN encoding in the type of `descr`).
/// Fails if the value does not fit the column's type.
pub fn check_bloom_filter(
    filter: &Sbbf,
    value: &ScalarValue,
    descr: &ColumnDescriptor,
) -> Result<bool> {
    let _ = (filter, value, descr);
    nyi("check_bloom_filter")
}
