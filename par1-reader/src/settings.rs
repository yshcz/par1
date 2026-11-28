//! The settings of one read: what to read ([`Projection`],
//! [`VirtualColumn`]), which rows ([`RowGroupSpec`]), how to fetch and prune
//! ([`FetchPolicy`], [`PruningOptions`]), and the builder that gathers them
//! ([`ReadBuilder`]).

use std::sync::Arc;

use arrow_schema::{DataType, Field, FieldRef, SchemaRef};
use par1_arrow::read_schema::{ArrowSchemaMapping, ParquetField};
use par1_format::errors::{ParquetError, Result};

use crate::decoder::FileDecoder;
use crate::filter::{Filter, FilterOrder};
use crate::io::{IoHints, ReadAt};
use crate::metadata::ReaderMetadata;
use crate::nyi;
use crate::reader::ArrowReader;
use crate::selection::RowSelection;

/// The columns of the file a read decodes.
///
/// A projection is a set: the fields come out in the order of the schema,
/// whatever the order they are named in, and a field named twice, or named
/// whole and through a leaf under it, is read once. Naming some leaves of a
/// struct reads the struct with those children only; naming any leaf of a
/// map reads the whole map. A name, path, id or index that selects nothing
/// the Arrow schema reads fails the build, naming it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum Projection {
    /// Every column.
    #[default]
    All,
    /// No column of the file: for a row count, or virtual columns only.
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
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "read by the decoder, not built yet")
    )]
    pub(crate) mapping: ArrowSchemaMapping,
}

#[cfg_attr(
    not(test),
    expect(dead_code, reason = "read by the decoder, not built yet")
)]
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
/// group with those leaves only, except a map, which is read whole once any
/// of its leaves is selected.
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
    /// selection and filter switch.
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
    pub fn with_filter(mut self, filter: Filter) -> Self {
        self.settings.filters.push(filter);
        self
    }

    /// Adds filters; a row is returned if it passes every filter.
    pub fn with_filters(mut self, filters: impl IntoIterator<Item = Filter>) -> Self {
        self.settings.filters.extend(filters);
        self
    }

    /// The order the filters are evaluated in (default:
    /// [`FilterOrder::Adaptive`]).
    pub fn with_filter_order(mut self, order: FilterOrder) -> Self {
        self.settings.filter_order = order;
        self
    }

    /// The pruning steps the reader runs (default: [`PruningOptions::ALL`]).
    pub fn with_pruning(mut self, pruning: PruningOptions) -> Self {
        self.settings.pruning = pruning;
        self
    }

    /// The most rows per batch (default: 8192).
    pub fn with_batch_size(mut self, rows: usize) -> Self {
        self.settings.batch_size = rows;
        self
    }

    /// A soft limit on the bytes of a batch (default: 16 MiB): wide rows get
    /// fewer rows per batch.
    pub fn with_batch_bytes(mut self, max_bytes: usize) -> Self {
        self.settings.batch_bytes = max_bytes;
        self
    }

    /// The bytes of the row windows the filters run on (default: 16 MiB).
    pub fn with_window_bytes(mut self, max_bytes: usize) -> Self {
        self.settings.window_bytes = max_bytes;
        self
    }

    /// When row group bytes are fetched (default: [`FetchPolicy::Adaptive`]).
    pub fn with_fetch_policy(mut self, policy: FetchPolicy) -> Self {
        self.settings.fetch_policy = policy;
        self
    }

    /// The bytes the reader may hold ahead of the decoding, buffered or in
    /// flight, before it declines prefetches (default: 64 MiB).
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

    /// Builds the decoder of the read. Fails on a setting that does not fit
    /// the file: a row group or a column that does not exist, a selection
    /// whose length is not its row group's.
    pub fn build_decoder(self) -> Result<FileDecoder> {
        let projection = self.resolve_projection()?;
        let _ = (projection, self.settings);
        nyi("ReadBuilder::build_decoder")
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
