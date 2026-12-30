//! Configures how the reader opens a file and scans its rows.
//!
//! [`OpenOptions`] controls footer loading and schema inference. Once the
//! file is open, each [`ScanOptions`](crate::ScanOptions) can select its
//! own [`Rows`] and [`Columns`] and append [`VirtualColumn`] values.
//!
//! [`PruningOptions`] controls how the scan rules out rows before decoding.
//! [`FetchPolicy`] controls when it requests the remaining column data.

mod open;
mod rows;

pub use open::{
    FieldMatching, FooterMode, FooterOptions, IndexErrorPolicy, OpenOptions, PageIndexPolicy,
    SchemaOptions,
};
pub use rows::{GroupRows, IntoGroupRows, Rows, RowsBuilder};
pub(crate) use rows::{GroupRowsRepr, RowsRepr};

use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};
use par1_ir::pred::{ColumnSelector, ColumnStep};
use par1_ir::schema::read::SchemaMapping;
use par1_ir::schema::{IrField, IrSchema, IrType, ParquetField, ParquetFieldKind};

/// How strings are checked: the values of a column read as `Utf8`,
/// `LargeUtf8`, `Utf8View` or a dictionary of them, in every encoding. A
/// decoded UTF-8 column never holds invalid UTF-8.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum Utf8Mode {
    /// Invalid UTF-8 is an error.
    #[default]
    Strict,
    /// Every maximal invalid sequence of a value becomes U+FFFD, as
    /// [`String::from_utf8_lossy`] does. Valid values cost what they cost in
    /// [`Self::Strict`]: only the values of a read that fails the check are
    /// replaced, the other ones are kept as they are. A value of a
    /// `DELTA_BYTE_ARRAY` page is checked and replaced whole, with the
    /// prefix it shares with the value before as stored. Replacement makes
    /// values longer: they count against the byte budget of a batch (at
    /// most 2 GiB of values) at their length once replaced, and a batch of
    /// a flat column that reaches it ends early, as in [`Self::Strict`].
    Replace,
}

/// Selects columns for the output or a batch filter.
///
/// - [`ScanOptions::with_columns`](crate::ScanOptions::with_columns) accepts
///   only file columns. Add computed columns separately with
///   [`ScanOptions::with_virtual_column`](crate::ScanOptions::with_virtual_column).
/// - [`ScanFilter::Batch`](crate::ScanFilter::Batch) also accepts virtual columns
///   through [`Self::Names`] or [`Self::Selectors`]. The filter receives file
///   columns first, then each virtual column in the order first selected.
///   [`Self::All`] always refers to file columns alone.
///
/// # Selecting file columns
///
/// A name refers to a top-level field in the [`file schema`](crate::ParquetFile::schema).
/// If a requested schema renames a field, use its new name. A path uses the
/// original Parquet names. An unknown name, path, field ID, or index causes
/// [`ParquetFile::scan`](crate::ParquetFile::scan) to fail.
///
/// The reader returns each selected field once, in schema order. Selecting
/// part of a struct keeps just the selected children. Selecting part of a
/// map always keeps the full key. If you select only key fields, the reader
/// also keeps the full value.
///
/// # Example
///
/// ```
/// use par1_reader::{ColumnSelector, Columns, col};
///
/// let by_name = Columns::names(["id", "name"]);
/// let by_path = Columns::paths([["user", "email"]]);
/// let by_id = Columns::field_ids([1, 2]);
/// let mixed = Columns::from([col("id"), ColumnSelector::path(["user", "email"])]);
/// let row_count_only = Columns::none();
/// # assert_ne!(by_name, row_count_only);
/// # assert_ne!(by_path, by_id);
/// # assert_ne!(mixed, row_count_only);
/// ```
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum Columns {
    /// Every column.
    #[default]
    All,
    /// Selects no file columns. Use this to count rows or return only
    /// virtual columns. Filters can still require reads from the file.
    ///
    /// With no output columns, the reader returns one zero-column batch
    /// per surviving group, regardless of batch size. Virtual columns
    /// follow the usual row and byte limits for batches.
    None,
    /// Top-level fields of the output schema by name (the Parquet names,
    /// unless a requested schema renamed them).
    Names(Vec<String>),
    /// Fields by Parquet path, one name per level (safe for names that
    /// contain a `.`), the `list` and `element` levels of a list included.
    /// A path to a group selects every leaf under it.
    Paths(Vec<Vec<String>>),
    /// Fields by Parquet `field_id`, leaves or whole groups.
    FieldIds(Vec<i32>),
    /// Parquet leaf columns by index, as resolved by
    /// [`LeafMapping::resolve_columns`](crate::LeafMapping::resolve_columns).
    Leaves(Vec<usize>),
    /// Top-level fields of the output schema by index.
    Roots(Vec<usize>),
    /// Mixed column selectors combining names, Parquet paths, field ids,
    /// step paths, and leaf indices in one selection.
    Selectors(Vec<ColumnSelector>),
}

impl Columns {
    /// [`Columns::All`].
    pub fn all() -> Self {
        Self::All
    }

    /// [`Columns::None`].
    pub fn none() -> Self {
        Self::None
    }

    /// [`Columns::Names`] of `names`.
    pub fn names<I, S>(names: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self::Names(names.into_iter().map(Into::into).collect())
    }

    /// [`Columns::Paths`] of `paths`.
    pub fn paths<I, P, S>(paths: I) -> Self
    where
        I: IntoIterator<Item = P>,
        P: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self::Paths(
            paths
                .into_iter()
                .map(|p| p.into_iter().map(Into::into).collect())
                .collect(),
        )
    }

    /// [`Columns::FieldIds`] of `ids`.
    pub fn field_ids(ids: impl IntoIterator<Item = i32>) -> Self {
        Self::FieldIds(ids.into_iter().collect())
    }

    /// [`Columns::Leaves`] of `leaves`.
    pub fn leaves(leaves: impl IntoIterator<Item = usize>) -> Self {
        Self::Leaves(leaves.into_iter().collect())
    }

    /// [`Columns::Roots`] of `roots`.
    pub fn roots(roots: impl IntoIterator<Item = usize>) -> Self {
        Self::Roots(roots.into_iter().collect())
    }

    /// [`Columns::Selectors`] of `selectors`.
    pub fn selectors<I, S>(selectors: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<ColumnSelector>,
    {
        Self::Selectors(selectors.into_iter().map(Into::into).collect())
    }
}

impl From<Vec<ColumnSelector>> for Columns {
    fn from(selectors: Vec<ColumnSelector>) -> Self {
        Self::Selectors(selectors)
    }
}

impl<const N: usize> From<[ColumnSelector; N]> for Columns {
    fn from(selectors: [ColumnSelector; N]) -> Self {
        Self::Selectors(selectors.into())
    }
}

impl From<&[ColumnSelector]> for Columns {
    fn from(selectors: &[ColumnSelector]) -> Self {
        Self::Selectors(selectors.to_vec())
    }
}

/// A [`Columns`] selection resolved against the output schema of a file: the
/// leaves to decode, and the projected schema with its assembly trees.
#[derive(Debug, Clone)]
pub(crate) struct ResolvedColumns {
    /// The leaf columns to decode, sorted, without repeats.
    pub(crate) leaves: Vec<usize>,
    /// The projected schema and one assembly tree per field of it.
    pub(crate) mapping: SchemaMapping,
}

impl ResolvedColumns {
    /// The projected native schema.
    pub(crate) fn schema(&self) -> &Arc<IrSchema> {
        self.mapping.schema()
    }
}

/// Resolves `columns` against `mapping`, the output schema of a read of every
/// column.
///
/// The projected schema is always in schema order, whatever the order of
/// `columns`, and a field, path, id or leaf named twice, or a field named both
/// whole and through a leaf under it, is read once. A selection of some leaves
/// of a group keeps the group with those leaves only, except the key of a map,
/// which is read whole once any leaf of the map is selected (and the whole
/// value when none of its leaves is).
///
/// - [`Columns::Names`] are the names of top-level fields of the output schema
///   (the Parquet names, unless a requested schema renamed them); a name that
///   several fields of a corrupt schema have selects them all.
/// - [`Columns::Paths`] are Parquet paths (the `list` and `element` levels of
///   a list included); a path to a group selects the leaves under it that the
///   output schema reads.
/// - [`Columns::FieldIds`] are Parquet field ids of leaves or groups, with the
///   leaves under them that the output schema reads.
/// - [`Columns::Leaves`] are Parquet leaf indices, and [`Columns::Roots`]
///   indices of top-level fields of the output schema.
/// - [`Columns::Selectors`] combines [`ColumnSelector`] entries of any kind
///   (names, paths, field ids, step paths, or leaf indices).
///
/// Fails, naming it, on a name, path, id, leaf or root that does not exist
/// or that selects no leaf the output schema reads.
pub(crate) fn resolve_columns(
    mapping: &SchemaMapping,
    columns: &Columns,
) -> Result<ResolvedColumns> {
    let projected = match columns {
        Columns::All => mapping.clone(),
        Columns::None => mapping.project_roots(&[])?,
        Columns::Names(names) => {
            let fields = mapping.schema().fields();
            let mut roots = Vec::with_capacity(names.len());
            for name in names {
                let before = roots.len();
                roots.extend(
                    fields
                        .iter()
                        .enumerate()
                        .filter(|(_, f)| f.name() == name)
                        .map(|(i, _)| i),
                );
                if roots.len() == before {
                    return Err(ParquetError::invalid_input_fmt(format_args!(
                        "The schema has no field named {name:?}"
                    )));
                }
            }
            mapping.project_roots(&roots)?
        }
        Columns::Paths(paths) => {
            let mut leaves = Vec::new();
            for path in paths {
                let parts: Vec<&str> = path.iter().map(String::as_str).collect();
                let found = read_leaves(mapping, mapping.leaves_for_path(&parts), &mut leaves);
                if !found {
                    return Err(ParquetError::invalid_input_fmt(format_args!(
                        "The schema has no column at path {path:?}"
                    )));
                }
            }
            mapping.project_leaves(&leaves)?
        }
        Columns::FieldIds(ids) => {
            let mut leaves = Vec::new();
            for &id in ids {
                if !read_leaves(mapping, mapping.leaves_for_field_id(id), &mut leaves) {
                    return Err(ParquetError::invalid_input_fmt(format_args!(
                        "The schema has no column with field id {id}"
                    )));
                }
            }
            mapping.project_leaves(&leaves)?
        }
        Columns::Leaves(leaves) => mapping.project_leaves(leaves)?,
        Columns::Roots(roots) => mapping.project_roots(roots)?,
        Columns::Selectors(selectors) => {
            if selectors.is_empty() {
                mapping.project_roots(&[])?
            } else {
                let mut leaves = Vec::with_capacity(selectors.len());
                for selector in selectors {
                    match selector {
                        ColumnSelector::Name(name) => {
                            let mut matched = false;
                            for field in mapping.fields() {
                                if field.field().name() == name {
                                    matched = true;
                                    field.leaves(&mut leaves);
                                }
                            }
                            if !matched {
                                return Err(ParquetError::invalid_input_fmt(format_args!(
                                    "The schema has no field named {name:?}"
                                )));
                            }
                        }
                        ColumnSelector::Path(path) => {
                            let parts: Vec<&str> = path.iter().map(String::as_str).collect();
                            if !read_leaves(mapping, mapping.leaves_for_path(&parts), &mut leaves) {
                                return Err(ParquetError::invalid_input_fmt(format_args!(
                                    "The schema has no column at path {path:?}"
                                )));
                            }
                        }
                        ColumnSelector::FieldId(id) => {
                            if !read_leaves(mapping, mapping.leaves_for_field_id(*id), &mut leaves)
                            {
                                return Err(ParquetError::invalid_input_fmt(format_args!(
                                    "The schema has no column with field id {id}"
                                )));
                            }
                        }
                        ColumnSelector::Leaf(leaf) => {
                            if mapping.root_for_leaf(*leaf).is_none() {
                                return Err(ParquetError::invalid_input_fmt(format_args!(
                                    "Leaf column {leaf} is not in the schema (of {} leaves) being projected",
                                    mapping.num_parquet_leaves()
                                )));
                            }
                            leaves.push(*leaf);
                        }
                        ColumnSelector::Steps(steps) => {
                            if steps.is_empty() {
                                return Err(ParquetError::invalid_input(
                                    "Column steps cannot be empty",
                                ));
                            }
                            let matched = match_steps(mapping.fields(), steps);
                            let mut found = Vec::new();
                            for node in matched {
                                node.leaves(&mut found);
                            }
                            if !read_leaves(mapping, found, &mut leaves) {
                                return Err(ParquetError::invalid_input_fmt(format_args!(
                                    "The schema has no column at steps {steps:?}"
                                )));
                            }
                        }
                        ColumnSelector::RowNumber | ColumnSelector::RowGroupIndex => {
                            return Err(ParquetError::invalid_input_fmt(format_args!(
                                "Virtual column selector {selector:?} cannot be used in output \
                                 Columns; configure it with ScanOptions::with_virtual_column or \
                                 ScanOptions::with_virtual_columns instead"
                            )));
                        }
                        _ => {
                            return crate::nyi(format_args!("ColumnSelector variant {selector:?}"));
                        }
                    }
                }
                mapping.project_leaves(&leaves)?
            }
        }
    };
    Ok(ResolvedColumns {
        leaves: projected.leaves(),
        mapping: projected,
    })
}

/// Matches every mapped schema node reachable by walking `steps` from
/// `root_fields`, matching each level by `field_id` when present or by `name`
/// otherwise within immediate `Struct` children.
pub(crate) fn match_steps<'a>(
    root_fields: &'a [ParquetField],
    steps: &[ColumnStep],
) -> Vec<&'a ParquetField> {
    let Some((first, rest)) = steps.split_first() else {
        return Vec::new();
    };
    let matches_step = |field: &ParquetField, step: &ColumnStep| -> bool {
        if let Some(id) = step.field_id {
            field.field().field_id() == Some(id)
        } else {
            field.field().name() == step.name
        }
    };
    let mut current: Vec<&'a ParquetField> = root_fields
        .iter()
        .filter(|f| matches_step(f, first))
        .collect();
    for step in rest {
        let mut next = Vec::new();
        for node in current {
            if let ParquetFieldKind::Struct { children } = node.kind() {
                next.extend(children.iter().filter(|f| matches_step(f, step)));
            }
        }
        current = next;
        if current.is_empty() {
            break;
        }
    }
    current
}

/// Appends to `out` the leaves of `found` that `mapping` reads; whether
/// there was one.
pub(crate) fn read_leaves(
    mapping: &SchemaMapping,
    found: Vec<usize>,
    out: &mut Vec<usize>,
) -> bool {
    let before = out.len();
    out.extend(
        found
            .into_iter()
            .filter(|&leaf| mapping.root_for_leaf(leaf).is_some()),
    );
    out.len() > before
}

/// A column the reader computes from a row's position in the file.
///
/// - [`Self::row_number`] counts rows from zero across all row groups.
/// - [`Self::row_group_index`] counts row groups from zero. Every row in
///   the same group gets the same value.
///
/// Add columns with [`ScanOptions::with_virtual_column`](crate::ScanOptions::with_virtual_column).
/// They follow the projected file columns in the order you add them.
/// Selecting, filtering, or reordering row groups preserves the original
/// positions. Reading a group twice gives the same values both times.
///
/// For one-based numbering, use [`Self::row_number_with_offset`] with
/// offset `1`. For a column named `"line"`, `col("line")` then sees `1`
/// on the first row, while `row_number()` and [`Rows`] still use `0`.
/// Offsets can be negative. Every selected value must fit in `i64`.
///
/// The field must have type [`IrType::Int64`]. The reader preserves its name,
/// nullability, and metadata, and always produces non-null values.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum VirtualColumn {
    /// The file-global row number ([`IrType::Int64`]), shifted by `offset`
    /// (`0` yields 0-based file-global row indices).
    RowNumber {
        /// Output schema field (must have [`IrType::Int64`]).
        field: IrField,
        /// Signed starting offset added to each 0-based file-global row number.
        offset: i64,
    },
    /// The file-global 0-based row group index ([`IrType::Int64`]).
    RowGroupIndex {
        /// Output schema field (must have [`IrType::Int64`]).
        field: IrField,
    },
}

impl VirtualColumn {
    /// Creates a plain `Int64` column of zero-based row numbers in the file.
    pub fn row_number(name: impl Into<String>) -> Self {
        Self::row_number_with_offset(name, 0)
    }

    /// Adds `offset` to each original row number. Use `1` to number rows
    /// from one. The scan offset still counts rows to skip after filtering.
    pub fn row_number_with_offset(name: impl Into<String>, offset: i64) -> Self {
        Self::RowNumber {
            field: IrField::new(name, IrType::Int64, false),
            offset,
        }
    }

    /// Creates a plain `Int64` column with the zero-based index of each
    /// row's group in the file.
    pub fn row_group_index(name: impl Into<String>) -> Self {
        Self::RowGroupIndex {
            field: IrField::new(name, IrType::Int64, false),
        }
    }

    /// The output schema field declared for this virtual column.
    #[inline]
    pub fn field(&self) -> &IrField {
        match self {
            Self::RowNumber { field, .. } | Self::RowGroupIndex { field } => field,
        }
    }

    /// The starting offset for [`Self::RowNumber`], or `None` for
    /// [`Self::RowGroupIndex`].
    #[inline]
    pub const fn row_number_offset(&self) -> Option<i64> {
        match self {
            Self::RowNumber { offset, .. } => Some(*offset),
            Self::RowGroupIndex { .. } => None,
        }
    }

    /// Compact runtime discriminant for this virtual column.
    #[inline]
    pub(crate) const fn kind(&self) -> VirtualColumnKind {
        match self {
            Self::RowNumber { offset, .. } => VirtualColumnKind::RowNumber { offset: *offset },
            Self::RowGroupIndex { .. } => VirtualColumnKind::RowGroupIndex,
        }
    }
}

/// Compact runtime discriminant for one synthesized [`VirtualColumn`] (its
/// field name, nullability, and metadata live in the output [`IrSchema`]).
///
/// Defined in `settings` so filter compilation, metadata pruning, decode, and
/// scan planning share one canonical type without adapter conversions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum VirtualColumnKind {
    /// File-global 0-based row number shifted by `offset`.
    RowNumber { offset: i64 },
    /// File-global 0-based row group index.
    RowGroupIndex,
}

impl VirtualColumnKind {
    /// Width in bytes of one materialized scalar value of this kind.
    #[inline]
    pub(crate) const fn value_bytes(self) -> usize {
        match self {
            Self::RowNumber { .. } | Self::RowGroupIndex => size_of::<i64>(),
        }
    }

    /// Starting offset for [`Self::RowNumber`], or `None` for
    /// [`Self::RowGroupIndex`].
    #[inline]
    pub(crate) const fn row_number_offset(self) -> Option<i64> {
        match self {
            Self::RowNumber { offset } => Some(offset),
            Self::RowGroupIndex => None,
        }
    }
}

/// Controls whether a filtered row group fetches all needed columns upfront or
/// reads filter columns ahead of payload columns.
///
/// Fetching all columns upfront ([`Self::Eager`]) minimizes storage round
/// trips at the cost of reading payload bytes for rows later discarded by
/// filters. Fetching filter columns first ([`Self::FilterFirst`]) avoids
/// reading excluded payload pages (when an `OffsetIndex` is available) at the
/// cost of an extra round trip per row group.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum FetchPolicy {
    /// Chooses per row group between [`Self::Eager`] and
    /// [`Self::FilterFirst`] based on storage hints (in-memory sources always
    /// use [`Self::Eager`]), the filter columns' share of selected bytes,
    /// whether potentially skippable payload bytes exceed
    /// [`IoHints::coalesce_gap`](crate::IoHints::coalesce_gap), and observed
    /// selectivity from earlier row groups.
    #[default]
    Adaptive,
    /// Fetches every needed column of a row group in one round upfront.
    Eager,
    /// Fetches filter columns first, then requests only the payload pages
    /// containing surviving rows (requires an `OffsetIndex` to skip individual
    /// payload pages).
    FilterFirst,
}

/// Controls which physical column metadata the reader uses to skip rows.
///
/// Before reading column data, the reader can check row group statistics,
/// Bloom filters, and page indexes for static and dynamic predicates.
/// During decoding, it can test dictionary entries for static predicates
/// and custom column filters.
///
/// These options leave checks based on row positions and contradictory
/// predicates enabled. Both can eliminate rows without reading column data.
///
/// For example, to use every available check except Bloom filters, start
/// with [`Self::ALL`] and disable just that check.
///
/// ```
/// # use par1_reader::PruningOptions;
/// let mut pruning = PruningOptions::ALL;
/// pruning.bloom_filters = false;
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct PruningOptions {
    /// Use physical column statistics to skip row groups. The reader can
    /// always skip groups based on row numbers and row group indices.
    pub row_group_stats: bool,
    /// Skip pages (or whole row groups) using the column and offset page
    /// indexes before fetching data.
    pub page_index: bool,
    /// Evaluate [`ScanFilter::Pred`](crate::ScanFilter::Pred) and
    /// [`ScanFilter::Column`](crate::ScanFilter::Column) against dictionary pages
    /// during row-group decode so dictionary-encoded data pages whose keys
    /// cannot match are skipped without decoding values.
    pub dictionary_pages: bool,
    /// Skip row groups using Split Block Bloom Filters before loading page
    /// indexes or column data.
    pub bloom_filters: bool,
}

impl PruningOptions {
    /// Every step.
    pub const ALL: Self = Self {
        row_group_stats: true,
        page_index: true,
        dictionary_pages: true,
        bloom_filters: true,
    };

    /// Skips checks against column statistics, Bloom filters, and page indexes.
    ///
    /// The reader still checks dictionary pages during decoding. It can also
    /// eliminate rows and whole groups before decoding when predicates
    /// contradict each other or depend only on positions in the file.
    pub const DECODE_ONLY: Self = Self {
        row_group_stats: false,
        page_index: false,
        dictionary_pages: true,
        bloom_filters: false,
    };
}

/// [`PruningOptions::ALL`].
impl Default for PruningOptions {
    fn default() -> Self {
        Self::ALL
    }
}

pub use par1_ir::pred::{Collation, FloatComparison, PredicateSemantics};

#[cfg(test)]
mod tests;
