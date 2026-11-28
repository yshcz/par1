//! The settings of one read: what to read ([`Projection`],
//! [`VirtualColumn`]), which rows ([`RowGroupSpec`]), how to fetch and prune
//! ([`FetchPolicy`], [`PruningOptions`]), and the builder that gathers them
//! ([`ReadBuilder`]).

use std::sync::Arc;

use arrow_schema::{DataType, Field, FieldRef};
use par1_format::errors::Result;

use crate::decoder::FileDecoder;
use crate::filter::{Filter, FilterOrder};
use crate::io::{IoHints, ReadAt};
use crate::metadata::ReaderMetadata;
use crate::nyi;
use crate::reader::ArrowReader;
use crate::selection::RowSelection;

/// The columns of the file a read decodes.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum Projection {
    /// Every column.
    #[default]
    All,
    /// No column of the file: for a row count, or virtual columns only.
    None,
    /// Top-level fields by name.
    Names(Vec<String>),
    /// Fields by path, one name per level (safe for names that contain a
    /// `.`). A path to a group selects every leaf under it.
    Paths(Vec<Vec<String>>),
    /// Fields by Parquet `field_id`, leaves or whole groups.
    FieldIds(Vec<i32>),
    /// Parquet leaf columns by index, as resolved by
    /// [`LeafMapping::resolve_projection`](crate::LeafMapping::resolve_projection).
    Leaves(Vec<usize>),
    /// Top-level fields by index.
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
    /// mismatch is [`ParquetError::ChecksumMismatch`](crate::ParquetError::ChecksumMismatch).
    pub fn with_verify_checksums(mut self, verify: bool) -> Self {
        self.settings.verify_checksums = verify;
        self
    }

    /// Builds the decoder of the read. Fails on a setting that does not fit
    /// the file: a row group or a column that does not exist, a selection
    /// whose length is not its row group's.
    pub fn build_decoder(self) -> Result<FileDecoder> {
        let _ = (self.metadata, self.settings);
        nyi("ReadBuilder::build_decoder")
    }

    /// Builds a reader of the read over `source`, with the errors of
    /// [`Self::build_decoder`].
    pub fn build_reader<R: ReadAt>(self, source: R) -> Result<ArrowReader<R>> {
        Ok(ArrowReader::from_decoder(source, self.build_decoder()?))
    }
}
