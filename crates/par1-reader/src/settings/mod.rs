//! Read configuration value types consumed by
//! [`ScanOptions`](crate::ScanOptions): column selection ([`Columns`]),
//! row selection ([`Rows`], [`RowsBuilder`], [`GroupRows`], [`IntoGroupRows`]),
//! fetch strategy ([`FetchPolicy`]), pruning toggles ([`PruningOptions`]),
//! UTF-8 validation mode ([`Utf8Mode`]), and synthesized columns
//! ([`VirtualColumn`]).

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

/// The columns of the file a read decodes.
///
/// In [`ScanOptions::with_columns`](crate::ScanOptions::with_columns),
/// `Columns` selects physical file columns only: passing
/// [`ColumnSelector::RowNumber`] or [`ColumnSelector::RowGroupIndex`] fails
/// scan construction (register output virtual columns with
/// [`ScanOptions::with_virtual_column`](crate::ScanOptions::with_virtual_column)
/// or
/// [`ScanOptions::with_virtual_columns`](crate::ScanOptions::with_virtual_columns)).
/// In [`Filter::Batch`](crate::Filter::Batch), [`Columns::Names`] and
/// [`Columns::Selectors`] may also select virtual columns (registered virtual
/// column names or [`ColumnSelector::RowNumber`] /
/// [`ColumnSelector::RowGroupIndex`]), while [`Columns::All`] remains
/// physical-only.
///
/// A *name* is the name of a top-level field of the read's
/// [file schema](crate::ParquetFile::schema): the Parquet name,
/// unless a requested schema
/// ([`ParquetFile::with_requested_schema`](crate::ParquetFile::with_requested_schema))
/// renamed the field, in which case only the new name selects it. A *path* is
/// a Parquet column path, of Parquet names. These are the words of
/// [`ColumnSelector`] and [`LeafMapping`](crate::LeafMapping) too.
///
/// A column selection is a set: the fields come out in the order of the
/// schema, whatever the order they are named in, and a field named twice, or
/// named whole and through a leaf under it, is read once. Naming some leaves
/// of a struct reads the struct with those children only. Naming any leaf of a
/// map reads all of its key, and of its value the leaves named (all of the
/// value when only leaves of the key are named): a map is not read without
/// its keys. A name, path, id, or index that selects nothing the output schema
/// reads causes [`ParquetFile::scan`](crate::ParquetFile::scan) (and
/// [`ParquetReader::open_with`](crate::ParquetReader::open_with),
/// [`AsyncParquetReader::open_with`](crate::AsyncParquetReader::open_with)) to
/// return an error naming it.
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
    /// No column of the file: for a row count, or virtual columns only.
    /// Without virtual columns, the read yields one batch of no columns per
    /// surviving row group, whatever the batch size (see
    /// [`ParquetScan`](crate::ParquetScan)). When virtual columns are
    /// configured, batches follow
    /// [`ScanOptions::with_batch_size`](crate::ScanOptions::with_batch_size)
    /// and [`ScanOptions::with_batch_bytes`](crate::ScanOptions::with_batch_bytes)
    /// with zero physical output column I/O.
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

/// A column synthesized by the reader instead of read from Parquet column
/// chunks, appended in registration order after the projected physical
/// columns via
/// [`ScanOptions::with_virtual_column`](crate::ScanOptions::with_virtual_column)
/// or
/// [`ScanOptions::with_virtual_columns`](crate::ScanOptions::with_virtual_columns).
///
/// Underlying coordinates are file-global and 0-based, derived from the file's
/// row-group metadata regardless of pruning, [`Rows`] subsetting or reordering,
/// or row selections. For [`Self::RowNumber`], `offset` shifts only the
/// materialized row-number values (`offset + file_row_offset + row_in_group`),
/// while [`Rows`] coordinates remain 0-based and file-local. Any signed `i64`
/// `offset` is permitted as long as every planned selected row's shifted value
/// stays within `i64::MIN..=i64::MAX`.
///
/// Values are always non-null; the field's name, nullability flag, and
/// metadata (such as extension type metadata) are preserved in the output
/// schema, while its [`IrType`] must be [`IrType::Int64`] for both
/// [`Self::RowNumber`] and [`Self::RowGroupIndex`].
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
    /// [`VirtualColumn::RowNumber`] named `name` with starting offset `0`.
    pub fn row_number(name: impl Into<String>) -> Self {
        Self::row_number_with_offset(name, 0)
    }

    /// [`VirtualColumn::RowNumber`] named `name` with starting `offset`.
    pub fn row_number_with_offset(name: impl Into<String>, offset: i64) -> Self {
        Self::RowNumber {
            field: IrField::new(name, IrType::Int64, false),
            offset,
        }
    }

    /// [`VirtualColumn::RowGroupIndex`] named `name`.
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
/// Fetching all columns upfront ([`Self::RowGroup`]) minimizes storage round
/// trips at the cost of reading payload bytes for rows later discarded by
/// filters. Fetching filter columns first ([`Self::FilterFirst`]) avoids
/// reading excluded payload pages (when an `OffsetIndex` is available) at the
/// cost of an extra round trip per row group.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum FetchPolicy {
    /// Chooses per row group between [`Self::RowGroup`] and
    /// [`Self::FilterFirst`] based on storage hints (in-memory sources always
    /// use [`Self::RowGroup`]), the filter columns' share of selected bytes,
    /// whether potentially skippable payload bytes exceed
    /// [`IoHints::coalesce_gap`](crate::IoHints::coalesce_gap), and observed
    /// selectivity from earlier row groups.
    #[default]
    Adaptive,
    /// Fetches every needed column of a row group in one round upfront.
    RowGroup,
    /// Fetches filter columns first, then requests only the payload pages
    /// containing surviving rows (requires an `OffsetIndex` to skip individual
    /// payload pages).
    FilterFirst,
}

/// Which pruning steps the reader runs on registered filters, in execution
/// order: row-group statistics, bloom filters, page index, and dictionary
/// pages during row-group decode.
///
/// Structured physical metadata pruning (`row_group_stats`, `bloom_filters`,
/// and `page_index`) applies to [`Filter::Pred`](crate::Filter::Pred) and
/// [`Filter::Dynamic`](crate::Filter::Dynamic) targeting physical columns.
/// Zero-I/O virtual-column row selection and row-group elimination (for
/// structured [`VirtualColumn`] predicates and dynamic snapshots) and static
/// contradiction folding always run regardless of these physical metadata
/// toggles. During row-group decode, `dictionary_pages` applies to
/// [`Filter::Pred`](crate::Filter::Pred) and also gates
/// [`Filter::Column`](crate::Filter::Column) dictionary-page caching (dynamic
/// filters do not cache dictionary masks across windows).
///
/// Start from a constant and change fields:
///
/// ```
/// # use par1_reader::PruningOptions;
/// let mut pruning = PruningOptions::ALL;
/// pruning.bloom_filters = false;
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct PruningOptions {
    /// Skip row groups using physical column-chunk statistics before fetching
    /// data (does not disable zero-I/O virtual-column pruning).
    pub row_group_stats: bool,
    /// Skip pages (or whole row groups) using the column and offset page
    /// indexes before fetching data.
    pub page_index: bool,
    /// Evaluate [`Filter::Pred`](crate::Filter::Pred) and
    /// [`Filter::Column`](crate::Filter::Column) against dictionary pages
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

    /// Disables physical metadata pruning (column-chunk statistics, Split
    /// Block Bloom Filters, and page indexes) while keeping dictionary-page
    /// evaluation during decode.
    ///
    /// Zero-I/O virtual-column row selection and row-group elimination (for
    /// static [`Filter::Pred`](crate::Filter::Pred) and
    /// [`Filter::Dynamic`](crate::Filter::Dynamic) snapshots on
    /// [`VirtualColumn`] targets) and static contradiction folding still run.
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

#[cfg(test)]
mod tests;
