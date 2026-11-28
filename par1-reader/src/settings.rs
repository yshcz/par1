//! The settings of one read: what to read ([`Projection`],
//! [`VirtualColumn`]), which rows ([`RowGroupSpec`]), how to fetch and prune
//! ([`FetchPolicy`], [`PruningOptions`]), and the builder that gathers them
//! ([`ReadBuilder`]).

use std::sync::Arc;

use arrow_schema::{DataType, Field, FieldRef, SchemaRef};
use bytes::Bytes;
use par1_arrow::read_schema::{ArrowSchemaMapping, ParquetField, ParquetFieldKind};
use par1_format::errors::{ParquetError, Result};
use par1_format::types::CompressionCodec;

use crate::column::{ChunkMeta, ChunkOptions, ColumnChunkReader, LeafReader};
use crate::decoder::{DecodeColumn, DecodeLeaf, FileDecoder, PlanEntry, SkipReason};
use crate::filter::{Filter, FilterOrder};
use crate::io::{IoHints, ReadAt};
use crate::metadata::ReaderMetadata;
use crate::nested::NestedField;
use crate::nyi;
use crate::reader::ArrowReader;
use crate::selection::RowSelection;

/// The columns of the file a read decodes.
///
/// A *name* is the name of a top-level field of the Arrow schema of the
/// read's metadata ([`ReaderMetadata::arrow_schema`]): the Parquet name,
/// unless a requested schema
/// ([`ReaderMetadata::with_requested_schema`]) renamed the field, in which
/// case only the new name selects it. A *path* is a Parquet column path,
/// of Parquet names. These are the words of
/// [`ColumnTarget`](crate::ColumnTarget) and
/// [`LeafMapping`](crate::LeafMapping) too.
///
/// A projection is a set: the fields come out in the order of the schema,
/// whatever the order they are named in, and a field named twice, or named
/// whole and through a leaf under it, is read once. Naming some leaves of a
/// struct reads the struct with those children only. Naming any leaf of a
/// map reads all of its key, and of its value the leaves named (all of the
/// value when only leaves of the key are named): a map is not read without
/// its keys. A name, path, id or index that selects nothing the Arrow schema
/// reads fails the build, naming it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum Projection {
    /// Every column.
    #[default]
    All,
    /// No column of the file: for a row count, or virtual columns only.
    /// The read yields one batch of no columns per row group, whatever the
    /// batch size (see [`FileDecoder`]).
    None,
    /// Top-level fields of the Arrow schema by name (the Parquet names,
    /// unless a requested schema renamed them).
    Names(Vec<String>),
    /// Fields by Parquet path, one name per level (safe for names that
    /// contain a `.`), the `list` and `element` levels of a list included.
    /// A path to a group selects every leaf under it.
    Paths(Vec<Vec<String>>),
    /// Fields by Parquet `field_id`, leaves or whole groups.
    FieldIds(Vec<i32>),
    /// Parquet leaf columns by index, as resolved by
    /// [`LeafMapping::resolve_projection`](crate::LeafMapping::resolve_projection).
    Leaves(Vec<usize>),
    /// Top-level fields of the Arrow schema by index.
    Roots(Vec<usize>),
}

impl Projection {
    /// [`Projection::All`].
    pub fn all() -> Self {
        Self::All
    }

    /// [`Projection::None`].
    pub fn none() -> Self {
        Self::None
    }

    /// [`Projection::Names`] of `names`.
    pub fn names<I, S>(names: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self::Names(names.into_iter().map(Into::into).collect())
    }

    /// [`Projection::Paths`] of `paths`.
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

    /// [`Projection::FieldIds`] of `ids`.
    pub fn field_ids(ids: impl IntoIterator<Item = i32>) -> Self {
        Self::FieldIds(ids.into_iter().collect())
    }

    /// [`Projection::Leaves`] of `leaves`.
    pub fn leaves(leaves: impl IntoIterator<Item = usize>) -> Self {
        Self::Leaves(leaves.into_iter().collect())
    }

    /// [`Projection::Roots`] of `roots`.
    pub fn roots(roots: impl IntoIterator<Item = usize>) -> Self {
        Self::Roots(roots.into_iter().collect())
    }
}

/// A [`Projection`] resolved against the Arrow schema of a file: the leaves
/// to decode, and the projected schema with its assembly trees.
#[derive(Debug, Clone)]
pub(crate) struct ResolvedProjection {
    /// The leaf columns to decode, sorted, without repeats.
    pub(crate) leaves: Vec<usize>,
    /// The projected Arrow schema and one assembly tree per field of it.
    pub(crate) mapping: ArrowSchemaMapping,
}

impl ResolvedProjection {
    /// The projected Arrow schema.
    pub(crate) fn schema(&self) -> &SchemaRef {
        self.mapping.schema()
    }

    /// One assembly tree per field of [`Self::schema`].
    pub(crate) fn fields(&self) -> &[ParquetField] {
        self.mapping.fields()
    }
}

/// Resolves `projection` against `mapping`, the Arrow schema of a read of
/// every column.
///
/// The projected schema is always in schema order, whatever the order of
/// the projection, and a field, path, id or leaf named twice, or a field
/// named both whole and through a leaf under it, is read once: a
/// projection is a set. A selection of some leaves of a group keeps the
/// group with those leaves only, except the key of a map, which is read
/// whole once any leaf of the map is selected (and the whole value when
/// none of its leaves is).
///
/// - [`Projection::Names`] are the names of top-level fields of the Arrow
///   schema (the Parquet names, unless a requested schema renamed them); a
///   name that several fields of a corrupt schema have selects them all.
/// - [`Projection::Paths`] are Parquet paths (the `list` and `element`
///   levels of a list included); a path to a group selects the leaves under
///   it that the Arrow schema reads.
/// - [`Projection::FieldIds`] are Parquet field ids of leaves or groups,
///   with the leaves under them that the Arrow schema reads.
/// - [`Projection::Leaves`] are Parquet leaf indices, and
///   [`Projection::Roots`] indices of top-level fields of the Arrow schema.
///
/// Fails, naming it, on a name, path, id, leaf or root that does not exist
/// or that selects no leaf the Arrow schema reads.
pub(crate) fn resolve_projection(
    mapping: &ArrowSchemaMapping,
    projection: &Projection,
) -> Result<ResolvedProjection> {
    let projected = match projection {
        Projection::All => mapping.clone(),
        Projection::None => mapping.project_roots(&[])?,
        Projection::Names(names) => {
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
                    return Err(ParquetError::InvalidInput(format!(
                        "The schema has no field named {name:?}"
                    )));
                }
            }
            mapping.project_roots(&roots)?
        }
        Projection::Paths(paths) => {
            let mut leaves = Vec::new();
            for path in paths {
                let parts: Vec<&str> = path.iter().map(String::as_str).collect();
                let found = read_leaves(mapping, mapping.leaves_for_path(&parts), &mut leaves);
                if !found {
                    return Err(ParquetError::InvalidInput(format!(
                        "The schema has no column at path {path:?}"
                    )));
                }
            }
            mapping.project_leaves(&leaves)?
        }
        Projection::FieldIds(ids) => {
            let mut leaves = Vec::new();
            for &id in ids {
                if !read_leaves(mapping, mapping.leaves_for_field_id(id), &mut leaves) {
                    return Err(ParquetError::InvalidInput(format!(
                        "The schema has no column with field id {id}"
                    )));
                }
            }
            mapping.project_leaves(&leaves)?
        }
        Projection::Leaves(leaves) => mapping.project_leaves(leaves)?,
        Projection::Roots(roots) => mapping.project_roots(roots)?,
    };
    Ok(ResolvedProjection {
        leaves: projected.leaves(),
        mapping: projected,
    })
}

/// Appends to `out` the leaves of `found` that `mapping` reads; whether
/// there was one.
fn read_leaves(mapping: &ArrowSchemaMapping, found: Vec<usize>, out: &mut Vec<usize>) -> bool {
    let before = out.len();
    out.extend(
        found
            .into_iter()
            .filter(|&leaf| mapping.root_for_leaf(leaf).is_some()),
    );
    out.len() > before
}

/// A column the reader makes up instead of reading it, appended after the
/// file's columns.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum VirtualColumn {
    /// The 0-based row number in the file, a non-null `Int64` column. The
    /// field may carry metadata of the caller's (an extension type).
    RowNumber(FieldRef),
    /// The 0-based row group index, a non-null `Int32` column.
    RowGroupIndex(FieldRef),
}

impl VirtualColumn {
    /// [`VirtualColumn::RowNumber`] named `name`.
    pub fn row_number(name: impl Into<String>) -> Self {
        Self::RowNumber(Arc::new(Field::new(name, DataType::Int64, false)))
    }

    /// [`VirtualColumn::RowGroupIndex`] named `name`.
    pub fn row_group_index(name: impl Into<String>) -> Self {
        Self::RowGroupIndex(Arc::new(Field::new(name, DataType::Int32, false)))
    }
}

/// One row group of a read's plan. The order of the specs is the order the
/// row groups are read in.
///
/// ```
/// # use par1_reader::{RowGroupSpec, RowSelection};
/// let spec = RowGroupSpec::all(2)
///     .with_selection(RowSelection::from_ranges(1000, [0..10]))
///     .with_apply_filters(false);
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct RowGroupSpec {
    /// The row group.
    pub row_group: usize,
    /// The rows to read, in row-group-local coordinates; `None` reads all.
    /// Its [`total_rows`](RowSelection::total_rows) must be the row group's.
    pub selection: Option<RowSelection>,
    /// Whether the read's row filters apply. A caller whose own pruning
    /// proved that every row passes sets `false`.
    pub apply_filters: bool,
}

impl RowGroupSpec {
    /// Every row of `row_group`, with the filters applied.
    pub fn all(row_group: usize) -> Self {
        Self {
            row_group,
            selection: None,
            apply_filters: true,
        }
    }

    /// The same spec, reading the rows of `selection` only.
    pub fn with_selection(mut self, selection: RowSelection) -> Self {
        self.selection = Some(selection);
        self
    }

    /// The same spec, with the read's row filters applied or not.
    pub fn with_apply_filters(mut self, apply_filters: bool) -> Self {
        self.apply_filters = apply_filters;
        self
    }
}

/// When the bytes of a row group are fetched, apart from how its filters
/// run.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum FetchPolicy {
    /// The reader chooses, from the page index, the filter columns' share of
    /// the bytes and the measured selectivity.
    #[default]
    Adaptive,
    /// Every needed column of a row group at once.
    RowGroup,
    /// The filter columns first, the others once the rows that pass are
    /// known (only their pages that hold such rows, with an offset index).
    FilterFirst,
}

/// Which pruning steps the reader runs on [`Filter::Column`] filters, in
/// this order: statistics, bloom filters, dictionaries, page index.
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
    /// Skip row groups by their statistics.
    pub row_group_stats: bool,
    /// Skip pages by the page index.
    pub page_index: bool,
    /// Skip row groups and pages by their dictionaries.
    pub dictionary_pages: bool,
    /// Skip row groups by their bloom filters.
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

    /// For a caller that pruned already (statistics, bloom filters, page
    /// index): only the dictionary step, which needs the decode.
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

/// The settings a [`ReadBuilder`] gathers, read by the [`FileDecoder`].
#[derive(Debug, Clone)]
pub(crate) struct ReadSettings {
    pub(crate) projection: Projection,
    pub(crate) virtual_columns: Vec<VirtualColumn>,
    /// `None` reads every row group in file order.
    pub(crate) row_groups: Option<Vec<RowGroupSpec>>,
    pub(crate) filters: Vec<Filter>,
    pub(crate) filter_order: FilterOrder,
    pub(crate) pruning: PruningOptions,
    pub(crate) limit: Option<usize>,
    pub(crate) offset: usize,
    pub(crate) batch_size: usize,
    pub(crate) batch_bytes: usize,
    pub(crate) window_bytes: usize,
    pub(crate) fetch_policy: FetchPolicy,
    pub(crate) prefetch_bytes: u64,
    pub(crate) io_hints: Option<IoHints>,
    pub(crate) verify_checksums: bool,
    /// [`ChunkOptions::max_row_bytes`]; not on the builder yet.
    pub(crate) max_row_bytes: usize,
}

impl Default for ReadSettings {
    fn default() -> Self {
        Self {
            projection: Projection::All,
            virtual_columns: Vec::new(),
            row_groups: None,
            filters: Vec::new(),
            filter_order: FilterOrder::default(),
            pruning: PruningOptions::default(),
            limit: None,
            offset: 0,
            batch_size: 8192,
            batch_bytes: 16 * 1024 * 1024,
            window_bytes: 16 * 1024 * 1024,
            fetch_policy: FetchPolicy::default(),
            prefetch_bytes: 64 * 1024 * 1024,
            io_hints: None,
            verify_checksums: false,
            max_row_bytes: crate::column::DEFAULT_MAX_ROW_BYTES,
        }
    }
}

/// The settings of one read over a [`ReaderMetadata`], and the builder of
/// its [`FileDecoder`] or [`ArrowReader`].
///
/// A setting given twice keeps the last value, except filters, which add up
/// (all of them must pass).
#[derive(Debug, Clone)]
pub struct ReadBuilder {
    metadata: ReaderMetadata,
    settings: ReadSettings,
}

impl ReadBuilder {
    /// A read of every column and row of the file of `metadata`.
    pub fn new(metadata: ReaderMetadata) -> Self {
        Self {
            metadata,
            settings: ReadSettings::default(),
        }
    }

    /// Decodes the columns of `projection` (default: all).
    pub fn with_projection(mut self, projection: Projection) -> Self {
        self.settings.projection = projection;
        self
    }

    /// Appends `columns`, made up by the reader, after the file's columns.
    ///
    /// Not built yet: any column makes the build return
    /// [`ParquetError::NYI`].
    pub fn with_virtual_columns(mut self, columns: Vec<VirtualColumn>) -> Self {
        self.settings.virtual_columns = columns;
        self
    }

    /// Reads these row groups, every row, in this order.
    pub fn with_row_groups(mut self, row_groups: impl IntoIterator<Item = usize>) -> Self {
        self.settings.row_groups = Some(row_groups.into_iter().map(RowGroupSpec::all).collect());
        self
    }

    /// Reads the plan `specs`: row groups in this order, each with its own
    /// selection and filter switch. A selection of some but not all rows of
    /// its row group is not built yet ([`ParquetError::NYI`] at build); one
    /// of no rows reports the row group as
    /// [`SkipReason::Empty`].
    pub fn with_row_group_specs(mut self, specs: Vec<RowGroupSpec>) -> Self {
        self.settings.row_groups = Some(specs);
        self
    }

    /// Returns at most `limit` rows, counted after selection and filters.
    pub fn with_limit(mut self, limit: usize) -> Self {
        self.settings.limit = Some(limit);
        self
    }

    /// Skips the first `offset` rows, counted after selection and filters.
    pub fn with_offset(mut self, offset: usize) -> Self {
        self.settings.offset = offset;
        self
    }

    /// Adds a filter; a row is returned if it passes every filter.
    ///
    /// Not built yet: any filter makes the build return
    /// [`ParquetError::NYI`].
    pub fn with_filter(mut self, filter: Filter) -> Self {
        self.settings.filters.push(filter);
        self
    }

    /// Adds filters; a row is returned if it passes every filter.
    ///
    /// Not built yet: any filter makes the build return
    /// [`ParquetError::NYI`].
    pub fn with_filters(mut self, filters: impl IntoIterator<Item = Filter>) -> Self {
        self.settings.filters.extend(filters);
        self
    }

    /// The order the filters are evaluated in (default:
    /// [`FilterOrder::Adaptive`]). Accepted, and without effect until
    /// filters are built.
    pub fn with_filter_order(mut self, order: FilterOrder) -> Self {
        self.settings.filter_order = order;
        self
    }

    /// The pruning steps the reader runs (default: [`PruningOptions::ALL`]).
    /// Accepted, and without effect until filters are built.
    pub fn with_pruning(mut self, pruning: PruningOptions) -> Self {
        self.settings.pruning = pruning;
        self
    }

    /// The most rows per batch (default: 8192). It does not apply to a
    /// read of no columns ([`Projection::None`]), which yields one batch
    /// per row group.
    pub fn with_batch_size(mut self, rows: usize) -> Self {
        self.settings.batch_size = rows;
        self
    }

    /// A soft limit on the bytes of a batch: wide rows get fewer rows per
    /// batch.
    ///
    /// Not built yet: a value other than 16 MiB makes the build return
    /// [`ParquetError::NYI`], and no byte limit is applied (batches are cut
    /// by [`Self::with_batch_size`] only).
    pub fn with_batch_bytes(mut self, max_bytes: usize) -> Self {
        self.settings.batch_bytes = max_bytes;
        self
    }

    /// The bytes of the row windows the filters run on.
    ///
    /// Not built yet: a value other than 16 MiB makes the build return
    /// [`ParquetError::NYI`].
    pub fn with_window_bytes(mut self, max_bytes: usize) -> Self {
        self.settings.window_bytes = max_bytes;
        self
    }

    /// When row group bytes are fetched (default: [`FetchPolicy::Adaptive`]).
    ///
    /// Every row group is fetched whole for now:
    /// [`FetchPolicy::FilterFirst`] is not built yet and makes the build
    /// return [`ParquetError::NYI`].
    pub fn with_fetch_policy(mut self, policy: FetchPolicy) -> Self {
        self.settings.fetch_policy = policy;
        self
    }

    /// The bytes the reader may hold ahead of the decoding, buffered or in
    /// flight, before it declines prefetches.
    ///
    /// Not built yet (the decoder makes no prefetches): a value other than
    /// 64 MiB makes the build return [`ParquetError::NYI`].
    pub fn with_prefetch_bytes(mut self, max_bytes: u64) -> Self {
        self.settings.prefetch_bytes = max_bytes;
        self
    }

    /// Overrides the source's [`ReadAt::hints`] for this read.
    pub fn with_io_hints(mut self, hints: IoHints) -> Self {
        self.settings.io_hints = Some(hints);
        self
    }

    /// Verifies the CRC-32 of the pages that have one (default: `false`); a
    /// mismatch is [`ParquetError::ChecksumMismatch`].
    pub fn with_verify_checksums(mut self, verify: bool) -> Self {
        self.settings.verify_checksums = verify;
        self
    }

    /// The limit on the estimated bytes of one row of the nested columns
    /// ([`ChunkOptions::max_row_bytes`]), for tests until the builder has
    /// it.
    #[cfg(test)]
    pub(crate) fn with_max_row_bytes(mut self, max_bytes: usize) -> Self {
        self.settings.max_row_bytes = max_bytes;
        self
    }

    /// Builds the decoder of the read.
    ///
    /// Fails on a setting that does not fit the file: a column that does
    /// not exist, a row group that does not exist, a selection whose length
    /// is not its row group's, a batch size of 0
    /// ([`ParquetError::InvalidInput`]).
    ///
    /// Returns [`ParquetError::NYI`], naming it, for what is not built yet:
    /// a projected column that the reader cannot decode into its Arrow type
    /// yet (an Arrow dictionary, invalid UTF-8 replaced, levels deeper than
    /// 255), and any of these settings when it is not the default:
    /// filters, a selection that selects some but not all rows of a row
    /// group, virtual columns, a batch byte limit, row windows,
    /// [`FetchPolicy::FilterFirst`], the prefetch byte limit. The filter
    /// order and the pruning steps apply to filters only, and are accepted.
    pub fn build_decoder(self) -> Result<FileDecoder> {
        let projection = self.resolve_projection()?;
        self.check_supported()?;
        if self.settings.batch_size == 0 {
            return Err(ParquetError::InvalidInput(
                "The batch size must be at least 1 row".to_string(),
            ));
        }
        let columns = self.decode_columns(&projection)?;
        let plan = self.plan()?;
        Ok(FileDecoder::new(
            self.metadata,
            Arc::clone(projection.schema()),
            self.settings,
            columns.into(),
            plan,
        ))
    }

    /// Fails with [`ParquetError::NYI`] on a setting not built yet.
    fn check_supported(&self) -> Result<()> {
        let s = &self.settings;
        let default = ReadSettings::default();
        if !s.filters.is_empty() {
            return nyi("Filtering rows (ReadBuilder::with_filter)");
        }
        if !s.virtual_columns.is_empty() {
            return nyi("Virtual columns (ReadBuilder::with_virtual_columns)");
        }
        if s.batch_bytes != default.batch_bytes {
            return nyi("A batch byte limit (ReadBuilder::with_batch_bytes)");
        }
        if s.window_bytes != default.window_bytes {
            return nyi("Row windows (ReadBuilder::with_window_bytes)");
        }
        if s.fetch_policy == FetchPolicy::FilterFirst {
            return nyi("FetchPolicy::FilterFirst (ReadBuilder::with_fetch_policy)");
        }
        if s.prefetch_bytes != default.prefetch_bytes {
            return nyi("Prefetching (ReadBuilder::with_prefetch_bytes)");
        }
        Ok(())
    }

    /// The columns of `projection` to decode, one per field: a flat leaf, or
    /// the leaves of a nested field and its tree; making a reader of each
    /// leaf checks that it can be decoded into its type.
    fn decode_columns(&self, projection: &ResolvedProjection) -> Result<Vec<DecodeColumn>> {
        let leaves = self.metadata.parquet_schema().columns();
        let options = ChunkOptions {
            verify_checksums: self.settings.verify_checksums,
            utf8: self.metadata.schema_options().utf8_mode,
            ..ChunkOptions::default()
        };
        // A reader of no bytes: making it checks the column and its type.
        let probe = ChunkMeta {
            codec: CompressionCodec::UNCOMPRESSED,
            num_values: 0,
            num_rows: 0,
            file_offset: 0,
        };
        let descriptor = |leaf: usize, name: &str| {
            leaves.get(leaf).cloned().ok_or_else(|| {
                ParquetError::General(format!(
                    "The field {name:?} maps to leaf {leaf}, which the schema does not have"
                ))
            })
        };
        let mut columns = Vec::with_capacity(projection.fields().len());
        for field in projection.fields() {
            let name = field.field().name();
            let named = |e| match e {
                ParquetError::NYI(m) => ParquetError::NYI(format!("{m} (column {name:?})")),
                e => e,
            };
            if let ParquetFieldKind::Primitive { leaf } = field.kind()
                && field.rep_level() == 0
                && field.def_level() <= 1
            {
                let descriptor = descriptor(*leaf, name)?;
                ColumnChunkReader::try_new(
                    Bytes::new(),
                    &descriptor,
                    &probe,
                    field.data_type(),
                    &options,
                )
                .map_err(named)?;
                columns.push(DecodeColumn::flat(
                    *leaf,
                    descriptor,
                    field.data_type().clone(),
                ));
                continue;
            }

            let nested = NestedField::new(field).map_err(named)?;
            let mut decode_leaves = Vec::with_capacity(nested.leaves.len());
            for leaf in &nested.leaves {
                let descriptor = descriptor(leaf.column, name)?;
                LeafReader::try_new(
                    Bytes::new(),
                    &descriptor,
                    &probe,
                    &leaf.data_type,
                    &options,
                    leaf.shape.clone(),
                )
                .map_err(named)?;
                decode_leaves.push(DecodeLeaf {
                    leaf: leaf.column,
                    descriptor,
                });
            }
            columns.push(DecodeColumn {
                leaves: decode_leaves,
                data_type: field.data_type().clone(),
                nested: Some(Arc::new(nested)),
            });
        }
        Ok(columns)
    }

    /// The row groups to read, in order, with those known to produce
    /// nothing already marked.
    fn plan(&self) -> Result<Vec<PlanEntry>> {
        let row_groups = &self.metadata.parquet_metadata().row_groups;
        let Some(specs) = &self.settings.row_groups else {
            return Ok((0..row_groups.len())
                .map(|row_group| PlanEntry {
                    row_group,
                    skip: None,
                })
                .collect());
        };
        let mut plan = Vec::with_capacity(specs.len());
        for spec in specs {
            let row_group = spec.row_group;
            let Some(rg) = row_groups.get(row_group) else {
                return Err(ParquetError::InvalidInput(format!(
                    "The file has {} row groups, no row group {row_group}",
                    row_groups.len()
                )));
            };
            let mut skip = None;
            if let Some(selection) = &spec.selection {
                let rows = usize::try_from(rg.num_rows).map_err(|_| {
                    ParquetError::General(format!("Row group {row_group} has {} rows", rg.num_rows))
                })?;
                if selection.total_rows() != rows {
                    return Err(ParquetError::InvalidInput(format!(
                        "The selection of row group {row_group} is of {} rows, the row group has \
                         {rows}",
                        selection.total_rows()
                    )));
                }
                if selection.selects_none() && rows > 0 {
                    skip = Some(SkipReason::Empty);
                } else if !selection.selects_all() {
                    return nyi("Selecting rows inside a row group (RowGroupSpec::selection)");
                }
            }
            plan.push(PlanEntry { row_group, skip });
        }
        Ok(plan)
    }

    /// The projection resolved against the metadata's Arrow schema (see
    /// [`resolve_projection`]).
    pub(crate) fn resolve_projection(&self) -> Result<ResolvedProjection> {
        resolve_projection(
            self.metadata.leaf_mapping().arrow_mapping(),
            &self.settings.projection,
        )
    }

    /// Builds a reader of the read over `source`, with the errors of
    /// [`Self::build_decoder`].
    pub fn build_reader<R: ReadAt>(self, source: R) -> Result<ArrowReader<R>> {
        Ok(ArrowReader::from_decoder(source, self.build_decoder()?))
    }
}

#[cfg(test)]
mod tests;
