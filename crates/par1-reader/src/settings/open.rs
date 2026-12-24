//! File-opening, footer decoding, page-index error, and schema-mapping options
//! ([`OpenOptions`], [`FooterOptions`], [`FooterMode`], [`SchemaOptions`],
//! [`PageIndexPolicy`], [`IndexErrorPolicy`], and [`FieldMatching`]).

use std::sync::Arc;

use par1_format::metadata::MetadataOptions;
pub use par1_ir::schema::FieldMatching;
use par1_ir::schema::TimeUnit;

use super::Utf8Mode;
use crate::io::IoHints;

/// Whether opening a file decodes all column-chunk footer entries upfront or
/// defers per-chunk decoding until first use.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum FooterMode {
    /// Decode every row group and column chunk when opening the file (default).
    #[default]
    Eager,
    /// Validate footer framing, schema, column orders, row-group column counts,
    /// and row-count overflow when opening, and decode individual column chunks
    /// on demand as readers inspect them.
    Lazy,
}

/// Whether opening a file loads its page index upfront.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum PageIndexPolicy {
    /// Do not load page indexes on open. [`ParquetScan`](crate::ParquetScan)
    /// still loads needed column and offset indexes lazily on demand when
    /// filters, partial [`Rows`](crate::Rows) selections, or filter-first
    /// fetches benefit from them, and callers can also preload selected
    /// targets with [`ParquetFile::page_index_loader`](crate::ParquetFile::page_index_loader).
    #[default]
    Skip,
    /// The column and offset indexes of every column chunk that records
    /// them; one that is invalid, or whose read fails, is left out, and so
    /// is the page index if no index is left.
    Optional,
    /// As [`Self::Optional`], but the open fails if no column chunk records
    /// an index, or a recorded one is invalid or its read fails.
    Required,
}

/// How [`PageIndexLoader`](crate::PageIndexLoader) handles invalid locations,
/// I/O failures, or corrupt payloads on recorded page-index targets.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum IndexErrorPolicy {
    /// Fail [`PageIndexLoader::poll_indexes`](crate::PageIndexLoader::poll_indexes)
    /// when any recorded target has an invalid or overlapping range, fails I/O,
    /// or fails decoding, without exposing a partial [`SparsePageIndex`](crate::SparsePageIndex).
    #[default]
    Fail,
    /// Omit invalid, unreadable, or corrupt entries and return only the valid
    /// decoded indexes.
    SkipInvalid,
}

/// How Parquet types map to native types.
///
/// Start from [`Self::new`] (or [`Default::default`]) and override fields:
///
/// ```
/// # use par1_reader::SchemaOptions;
/// let options = SchemaOptions::new().with_force_view_types(true);
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SchemaOptions {
    force_view_types: bool,
    binary_as_string: bool,
    utf8_mode: Utf8Mode,
    int96_time_unit: Option<TimeUnit>,
    int96_timezone: Option<Arc<str>>,
    field_matching: FieldMatching,
}

impl SchemaOptions {
    /// Default schema mapping options.
    pub fn new() -> Self {
        Self::default()
    }

    /// Reads strings and binaries as `Utf8View` and `BinaryView` (default:
    /// `false`).
    pub fn with_force_view_types(mut self, force_view_types: bool) -> Self {
        self.force_view_types = force_view_types;
        self
    }

    /// Reads a `BYTE_ARRAY` without a string annotation as a string, checked
    /// by [`Self::utf8_mode`] (default: `false`).
    pub fn with_binary_as_string(mut self, binary_as_string: bool) -> Self {
        self.binary_as_string = binary_as_string;
        self
    }

    /// Sets how strings are checked (default: [`Utf8Mode::Strict`]).
    pub fn with_utf8_mode(mut self, utf8_mode: Utf8Mode) -> Self {
        self.utf8_mode = utf8_mode;
        self
    }

    /// Overrides the unit of `INT96` timestamps (default when unset:
    /// nanoseconds).
    ///
    /// When neither this nor [`Self::with_int96_timezone`] is called, a schema
    /// hint may choose the unit and timezone of each `INT96` leaf, falling back
    /// to `Timestamp(Nanosecond, None)`. Calling this with any unit (including
    /// [`TimeUnit::Nanosecond`]) or setting a timezone overrides the hint for
    /// every `INT96` leaf.
    pub fn with_int96_time_unit(mut self, int96_time_unit: TimeUnit) -> Self {
        self.int96_time_unit = Some(int96_time_unit);
        self
    }

    /// Sets the timezone of `INT96` timestamps (default: none); see
    /// [`Self::with_int96_time_unit`]. The values are not shifted.
    pub fn with_int96_timezone(mut self, timezone: impl Into<Arc<str>>) -> Self {
        self.int96_timezone = Some(timezone.into());
        self
    }

    /// Sets how a requested schema is matched (default:
    /// [`FieldMatching::Name`]).
    pub fn with_field_matching(mut self, field_matching: FieldMatching) -> Self {
        self.field_matching = field_matching;
        self
    }

    /// Whether strings and binaries are read as `Utf8View` and `BinaryView`.
    pub fn force_view_types(&self) -> bool {
        self.force_view_types
    }

    /// Whether unannotated `BYTE_ARRAY` columns are read as strings.
    pub fn binary_as_string(&self) -> bool {
        self.binary_as_string
    }

    /// How strings are checked.
    pub fn utf8_mode(&self) -> Utf8Mode {
        self.utf8_mode
    }

    /// The unit of `INT96` timestamps (`TimeUnit::Nanosecond` when unset; see
    /// [`Self::int96_time_unit_override`]).
    pub fn int96_time_unit(&self) -> TimeUnit {
        self.int96_time_unit.unwrap_or(TimeUnit::Nanosecond)
    }

    /// Explicit `INT96` time unit override, if set.
    ///
    /// Distinguishes an omitted unit (`None`) from an explicit
    /// [`Self::with_int96_time_unit`] call (including
    /// `Some(TimeUnit::Nanosecond)`). When both this override and
    /// [`Self::int96_timezone`] are `None`, `INT96` defers to a compatible
    /// schema hint before defaulting to [`TimeUnit::Nanosecond`]; if
    /// [`Self::int96_timezone`] is set while the unit is `None`, the `INT96`
    /// override is active with [`TimeUnit::Nanosecond`].
    pub fn int96_time_unit_override(&self) -> Option<TimeUnit> {
        self.int96_time_unit
    }

    /// The timezone of `INT96` timestamps, if set.
    pub fn int96_timezone(&self) -> Option<&str> {
        self.int96_timezone.as_deref()
    }

    /// The shared timezone string of `INT96` timestamps, if set.
    pub(crate) fn int96_timezone_arc(&self) -> Option<&Arc<str>> {
        self.int96_timezone.as_ref()
    }

    /// How a requested schema is matched.
    pub fn field_matching(&self) -> FieldMatching {
        self.field_matching
    }
}

impl Default for SchemaOptions {
    fn default() -> Self {
        Self {
            force_view_types: false,
            binary_as_string: false,
            utf8_mode: Utf8Mode::Strict,
            int96_time_unit: None,
            int96_timezone: None,
            field_matching: FieldMatching::Name,
        }
    }
}

/// Options controlling how a Parquet footer is read and decoded.
///
/// Passed to [`ParquetFooter::open`](crate::ParquetFooter::open),
/// [`ParquetFooter::open_async`](crate::ParquetFooter::open_async),
/// [`MetadataLoader::for_footer`](crate::MetadataLoader::for_footer), or
/// [`MetadataLoader::for_footer_from_suffix`](crate::MetadataLoader::for_footer_from_suffix),
/// and embedded inside [`OpenOptions`] via [`OpenOptions::with_footer`].
/// Controls known file length ([`Self::with_file_size`]), initial tail read
/// sizing ([`Self::with_footer_size_hint`]), storage I/O hints
/// ([`Self::with_io_hints`]), eager vs. lazy column-chunk decoding
/// ([`Self::with_footer_mode`]), and footer Thrift skipping
/// ([`Self::with_metadata`]).
///
/// Start from [`Self::new`] (or [`Default::default`]) and override fields:
///
/// ```
/// # use par1_reader::{FooterMode, FooterOptions};
/// let options = FooterOptions::new().with_footer_mode(FooterMode::Lazy);
/// ```
#[derive(Debug, Clone, Default)]
pub struct FooterOptions {
    file_size: Option<u64>,
    footer_size_hint: Option<u64>,
    io_hints: Option<IoHints>,
    footer_mode: FooterMode,
    metadata: MetadataOptions,
}

impl FooterOptions {
    /// Default footer opening options.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the file's length, if known (from a listing): saves
    /// [`ParquetFooter::open`](crate::ParquetFooter::open),
    /// [`ParquetFooter::open_async`](crate::ParquetFooter::open_async),
    /// [`ParquetFile::open`](crate::ParquetFile::open), and
    /// [`ParquetFile::open_async`](crate::ParquetFile::open_async) from
    /// querying the source.
    /// [`MetadataLoader::for_footer`](crate::MetadataLoader::for_footer) and
    /// [`MetadataLoader::new`](crate::MetadataLoader::new) take the length as a
    /// direct argument instead.
    pub fn with_file_size(mut self, file_size: u64) -> Self {
        self.file_size = Some(file_size);
        self
    }

    /// Sets the length of the first read of the file's tail, instead of
    /// [`Self::with_io_hints`] or the source's
    /// [`IoHints::footer_prefetch`](crate::IoHints::footer_prefetch); the
    /// footer's exact length, if known, saves a second read.
    pub fn with_footer_size_hint(mut self, footer_size_hint: u64) -> Self {
        self.footer_size_hint = Some(footer_size_hint);
        self
    }

    /// Overrides the source's [`ReadAt::hints`](crate::ReadAt::hints) or
    /// [`AsyncReadAt::hints`](crate::AsyncReadAt::hints) while opening the
    /// footer (and any eager page index).
    ///
    /// Governs both the [`IoScheduler`](crate::IoScheduler) used by
    /// [`ParquetFooter::open`](crate::ParquetFooter::open) /
    /// [`ParquetFile::open`](crate::ParquetFile::open) (and their async
    /// counterparts) and the default initial tail-read length when
    /// [`Self::with_footer_size_hint`] is unset.
    pub fn with_io_hints(mut self, io_hints: IoHints) -> Self {
        self.io_hints = Some(io_hints);
        self
    }

    /// Sets whether column-chunk footer entries are decoded eagerly on open or
    /// lazily on first use (default: [`FooterMode::Eager`]).
    pub fn with_footer_mode(mut self, footer_mode: FooterMode) -> Self {
        self.footer_mode = footer_mode;
        self
    }

    /// Sets [`MetadataOptions`] controlling which footer fields are skipped
    /// while parsing metadata.
    pub fn with_metadata(mut self, metadata: MetadataOptions) -> Self {
        self.metadata = metadata;
        self
    }

    /// The configured file length, if any.
    pub fn file_size(&self) -> Option<u64> {
        self.file_size
    }

    /// The configured initial tail-read length, if any.
    pub fn footer_size_hint(&self) -> Option<u64> {
        self.footer_size_hint
    }

    /// Explicit [`IoHints`] override for opening metadata, if set.
    pub fn io_hints(&self) -> Option<IoHints> {
        self.io_hints
    }

    /// Whether column-chunk footer entries are decoded eagerly or lazily.
    pub fn footer_mode(&self) -> FooterMode {
        self.footer_mode
    }

    /// The footer field decoding options.
    pub fn metadata(&self) -> &MetadataOptions {
        &self.metadata
    }
}

/// Options controlling how a file's footer and page indexes are opened.
///
/// Passed to [`ParquetFile::open`](crate::ParquetFile::open),
/// [`ParquetFile::open_async`](crate::ParquetFile::open_async),
/// [`MetadataLoader::new`](crate::MetadataLoader::new), or
/// [`MetadataLoader::from_suffix`](crate::MetadataLoader::from_suffix).
/// Embeds [`FooterOptions`] (configurable wholesale via [`Self::with_footer`]
/// or field by field via [`Self::with_file_size`],
/// [`Self::with_footer_size_hint`], [`Self::with_io_hints`],
/// [`Self::with_footer_mode`], and [`Self::with_metadata`]), eager page-index
/// loading ([`Self::with_page_index`]), and Parquet-to-native type mapping
/// ([`Self::with_schema`]).
///
/// Start from [`Self::new`] (or [`Default::default`]) and override fields:
///
/// ```
/// # use par1_reader::{OpenOptions, PageIndexPolicy};
/// let options = OpenOptions::new().with_page_index(PageIndexPolicy::Optional);
/// ```
#[derive(Debug, Clone, Default)]
pub struct OpenOptions {
    footer: FooterOptions,
    page_index: PageIndexPolicy,
    schema: SchemaOptions,
}

impl OpenOptions {
    /// Default metadata opening options.
    pub fn new() -> Self {
        Self::default()
    }

    /// Replaces the embedded [`FooterOptions`].
    pub fn with_footer(mut self, footer: FooterOptions) -> Self {
        self.footer = footer;
        self
    }

    /// Sets the file's length, if known (from a listing): saves
    /// [`ParquetFile::open`](crate::ParquetFile::open) and
    /// [`ParquetFile::open_async`](crate::ParquetFile::open_async) from
    /// querying the source. [`MetadataLoader::new`](crate::MetadataLoader::new)
    /// takes the length as a direct argument instead.
    pub fn with_file_size(mut self, file_size: u64) -> Self {
        self.footer = self.footer.with_file_size(file_size);
        self
    }

    /// Sets the length of the first read of the file's tail, instead of
    /// [`Self::with_io_hints`] or the source's
    /// [`IoHints::footer_prefetch`](crate::IoHints::footer_prefetch); the
    /// footer's exact length, if known, saves a second read.
    pub fn with_footer_size_hint(mut self, footer_size_hint: u64) -> Self {
        self.footer = self.footer.with_footer_size_hint(footer_size_hint);
        self
    }

    /// Overrides the source's [`ReadAt::hints`](crate::ReadAt::hints) or
    /// [`AsyncReadAt::hints`](crate::AsyncReadAt::hints) while opening the
    /// file footer and any eager page index.
    pub fn with_io_hints(mut self, io_hints: IoHints) -> Self {
        self.footer = self.footer.with_io_hints(io_hints);
        self
    }

    /// Sets whether column-chunk footer entries are decoded eagerly on open or
    /// lazily on first use (default: [`FooterMode::Eager`]).
    pub fn with_footer_mode(mut self, footer_mode: FooterMode) -> Self {
        self.footer = self.footer.with_footer_mode(footer_mode);
        self
    }

    /// Sets [`MetadataOptions`] controlling which footer fields are skipped
    /// while parsing metadata.
    pub fn with_metadata(mut self, metadata: MetadataOptions) -> Self {
        self.footer = self.footer.with_metadata(metadata);
        self
    }

    /// Sets whether the page index is loaded on open (default:
    /// [`PageIndexPolicy::Skip`]).
    pub fn with_page_index(mut self, page_index: PageIndexPolicy) -> Self {
        self.page_index = page_index;
        self
    }

    /// Sets the [`SchemaOptions`] controlling how Parquet types map to native
    /// types.
    pub fn with_schema(mut self, schema: SchemaOptions) -> Self {
        self.schema = schema;
        self
    }

    /// The embedded [`FooterOptions`].
    pub fn footer(&self) -> &FooterOptions {
        &self.footer
    }

    /// Mutable access to the embedded [`FooterOptions`].
    pub fn footer_mut(&mut self) -> &mut FooterOptions {
        &mut self.footer
    }

    /// The configured file length, if any.
    pub fn file_size(&self) -> Option<u64> {
        self.footer.file_size()
    }

    /// The configured initial tail-read length, if any.
    pub fn footer_size_hint(&self) -> Option<u64> {
        self.footer.footer_size_hint()
    }

    /// Explicit [`IoHints`] override for opening metadata, if set.
    pub fn io_hints(&self) -> Option<IoHints> {
        self.footer.io_hints()
    }

    /// Whether column-chunk footer entries are decoded eagerly or lazily.
    pub fn footer_mode(&self) -> FooterMode {
        self.footer.footer_mode()
    }

    /// The footer field decoding options.
    pub fn metadata(&self) -> &MetadataOptions {
        self.footer.metadata()
    }

    /// Whether the page index is loaded on open.
    pub fn page_index(&self) -> PageIndexPolicy {
        self.page_index
    }

    /// How the schema is mapped.
    pub fn schema(&self) -> &SchemaOptions {
        &self.schema
    }

    /// Mutable access to how the schema is mapped.
    pub fn schema_mut(&mut self) -> &mut SchemaOptions {
        &mut self.schema
    }
}
