//! What a caller that prunes by itself needs: the mapping between Arrow
//! fields and Parquet leaf columns ([`LeafMapping`]), statistics as Arrow
//! arrays ([`StatisticsConverter`]), and bloom filter probes
//! ([`check_bloom_filter`]).

use arrow_array::{ArrayRef, BooleanArray, UInt64Array};
use arrow_schema::FieldRef;
use par1_arrow::read_schema::{ArrowSchemaMapping, ParquetFieldKind};
use par1_format::bloom_filter::Sbbf;
use par1_format::errors::{ParquetError, Result};
use par1_format::schema::ColumnDescriptor;

use crate::filter::ScalarValue;
use crate::metadata::ReaderMetadata;
use crate::settings::{Projection, resolve_projection};
use crate::{nyi, nyi_value};

/// Maps names, paths and Parquet `field_id`s to Parquet leaf column
/// indices, and leaves to their Arrow fields, for one file.
///
/// The words mean what they mean everywhere in this crate
/// ([`Projection`], [`ColumnTarget`](crate::ColumnTarget)):
///
/// - a *name* is the name of a top-level field of the Arrow schema of the
///   metadata ([`ReaderMetadata::arrow_schema`]), which is the Parquet name
///   unless a requested schema
///   ([`ReaderMetadata::with_requested_schema`]) renamed it. With
///   [`FieldMatching::Position`](crate::FieldMatching::Position) and a
///   requested schema that calls column `c0` `a`, the name is `a`, and `c0`
///   names nothing;
/// - a *path* is a Parquet column path, one Parquet name per level, the
///   `list` and `element` levels of a list included;
/// - a *field id* is a Parquet `field_id`.
///
/// A leaf the Arrow schema does not read (one a requested schema left out)
/// has no name and no Arrow field, but is still found by path and field
/// id.
#[derive(Debug, Clone)]
pub struct LeafMapping {
    mapping: ArrowSchemaMapping,
    /// The top-level fields of the Arrow schema that are flat columns, by
    /// index, sorted by name and then index.
    by_name: Vec<usize>,
}

impl LeafMapping {
    /// The mapping of the Arrow schema of `mapping`.
    pub(crate) fn new(mapping: ArrowSchemaMapping) -> Self {
        let fields = mapping.fields();
        let mut by_name: Vec<usize> = fields
            .iter()
            .enumerate()
            .filter(|(_, field)| matches!(field.kind(), ParquetFieldKind::Primitive { .. }))
            .map(|(root, _)| root)
            .collect();
        // Stable: the roots of one name stay in schema order.
        by_name.sort_by(|&a, &b| fields[a].field().name().cmp(fields[b].field().name()));
        Self { mapping, by_name }
    }

    /// The Arrow schema and the assembly trees.
    pub(crate) fn arrow_mapping(&self) -> &ArrowSchemaMapping {
        &self.mapping
    }

    /// The heap bytes of the name lookup.
    pub(crate) fn lookup_heap_size(&self) -> usize {
        size_of_val(self.by_name.as_slice())
    }

    /// The leaf of the top-level field `name` of the Arrow schema, if it is
    /// a flat (primitive) column; the first in schema order if a corrupt
    /// schema has several. `name` is the Arrow name: the one a requested
    /// schema gave, not the Parquet name it renamed.
    pub fn leaf_for_name(&self, name: &str) -> Option<usize> {
        let fields = self.mapping.fields();
        let name_of = |root: usize| fields.get(root).map(|f| f.field().name().as_str());
        let at = self
            .by_name
            .partition_point(|&root| name_of(root).is_some_and(|n| n < name));
        let root = *self.by_name.get(at)?;
        if name_of(root) != Some(name) {
            return None;
        }
        match fields.get(root)?.kind() {
            ParquetFieldKind::Primitive { leaf } => Some(*leaf),
            _ => None,
        }
    }

    /// The leaf at `path`, one name per level; the first in schema order if
    /// a corrupt schema has several.
    pub fn leaf_for_path(&self, path: &[&str]) -> Option<usize> {
        self.mapping.leaf_for_path(path)
    }

    /// The leaf with Parquet `field_id`; the first in schema order if
    /// several have it.
    pub fn leaf_for_field_id(&self, field_id: i32) -> Option<usize> {
        self.mapping.leaf_for_field_id(field_id)
    }

    /// The Arrow field leaf `leaf` is read as (for a list of integers, its
    /// element field); `None` for a leaf that does not exist or that the
    /// Arrow schema does not read.
    pub fn arrow_field_for_leaf(&self, leaf: usize) -> Option<&FieldRef> {
        self.mapping.field_for_leaf(leaf)
    }

    /// The leaves `projection` selects, sorted and without repeats, for
    /// [`Projection::Leaves`]. Fails if it names a field, a path, a field id
    /// or a leaf that does not exist or that the Arrow schema does not read.
    ///
    /// The leaves are those the read decodes: selecting a leaf of a map
    /// also selects its whole key, and its whole value if no leaf of the
    /// value is selected.
    pub fn resolve_projection(&self, projection: &Projection) -> Result<Vec<usize>> {
        Ok(resolve_projection(&self.mapping, projection)?.leaves)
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

/// Not implemented yet: the statistics methods return
/// [`ParquetError::NYI`] (and [`Self::min_max_trusted`] `false`); making
/// one, and its accessors, work.
///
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

    /// A converter for the flat top-level column `name` of the Arrow schema
    /// (see [`LeafMapping::leaf_for_name`]). Fails if there is none.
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

/// Not implemented yet: returns [`ParquetError::NYI`].
///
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
