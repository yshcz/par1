//! File metadata cache entries and in-flight load deduplication.

use std::any::Any;
use std::future::Future;
use std::sync::{Arc, Mutex, Weak};

use datafusion_common::{HashMap, Result};
use datafusion_execution::cache::cache_manager::{
    CachedFileMetadataEntry, FileMetadata, FileMetadataCache,
};
use object_store::ObjectMeta;
use par1_arrow::reader::{PageIndexProvider, ParquetFile, SchemaOptions};

use crate::error::par1_to_df_error;
use crate::reader::schema::{apply_top_level_coercions, base_schema_options};

use super::page_index::{FileSlice, PageIndexRead};

/// A parsed footer and optional page indexes in DataFusion's file metadata cache.
///
/// Schema inference, file statistics, and later scans can reuse an entry in
/// [`FileMetadataCache`] while its `size`, `last_modified`, `e_tag`, and
/// `version` match. Different [`SchemaOptions`] can reuse the footer and
/// rebuild the Arrow schema. Scans sharing a [`Par1Source`](crate::Par1Source)
/// can also share an in-flight load for the same object, schema options, and
/// index request.
///
/// DataFusion's higher-level
/// [`FileStatisticsCache`](datafusion_execution::cache::cache_manager::FileStatisticsCache)
/// validates cached file statistics and ordering using only `size`,
/// `last_modified`, and schema fingerprint (not `e_tag` or `version`) before
/// invoking [`Par1Format`](crate::Par1Format). Workloads that replace objects
/// in place with identical `size` and `last_modified` timestamps should
/// invalidate that cache or disable it via
/// [`CacheManagerConfig::with_file_statistics_cache_limit`](datafusion_execution::cache::cache_manager::CacheManagerConfig::with_file_statistics_cache_limit).
///
/// Use [`load_metadata`](crate::load_metadata) to retrieve the [`ParquetFile`] for a file.
#[derive(Debug, Clone)]
pub struct Par1FileMetadata {
    prepared: ParquetFile,
    schema_options: SchemaOptions,
    /// Optional unparsed slice from the initial tail read covering every
    /// column/offset index declared in the footer, enabling zero-I/O lazy
    /// page-index materialization without paying Thrift decode cost on
    /// unfiltered queries.
    tail_page_index: Option<FileSlice>,
}

impl Par1FileMetadata {
    /// Wraps already prepared metadata together with the [`SchemaOptions`] that
    /// produced its Arrow schema.
    #[must_use]
    pub fn new(prepared: ParquetFile, schema_options: SchemaOptions) -> Self {
        Self {
            prepared,
            schema_options,
            tail_page_index: None,
        }
    }

    #[must_use]
    pub(super) fn with_tail_page_index(mut self, tail_page_index: Option<FileSlice>) -> Self {
        self.tail_page_index = tail_page_index;
        self
    }

    /// Returns the wrapped [`ParquetFile`].
    #[must_use]
    pub fn prepared(&self) -> &ParquetFile {
        &self.prepared
    }

    /// Consumes `self` and returns the wrapped [`ParquetFile`].
    #[must_use]
    pub fn into_prepared(self) -> ParquetFile {
        self.prepared
    }

    /// Returns the [`SchemaOptions`] used to map the cached Arrow schema.
    #[must_use]
    pub fn schema_options(&self) -> &SchemaOptions {
        &self.schema_options
    }

    /// Whether the page index is already loaded on this metadata entry.
    #[must_use]
    pub fn has_page_index(&self) -> bool {
        self.prepared.page_index().is_some()
    }

    /// Whether raw tail bytes covering all declared page indexes are retained
    /// for zero-I/O lazy materialization.
    #[must_use]
    pub(crate) fn has_tail_page_index(&self) -> bool {
        self.tail_page_index.is_some()
    }

    /// Synchronously decodes the page index from retained tail bytes without
    /// performing any storage I/O.
    pub(crate) fn materialize_tail_page_index(&self) -> Result<Option<Arc<dyn PageIndexProvider>>> {
        let Some(tail) = &self.tail_page_index else {
            return Ok(None);
        };

        PageIndexRead::from_tail(&self.prepared, tail)
    }

    /// Returns a copy with `provider` attached, without re-parsing the footer.
    #[must_use]
    pub fn with_page_index(&self, provider: Arc<dyn PageIndexProvider>) -> Self {
        Self {
            prepared: self.prepared.with_page_index(provider),
            schema_options: self.schema_options.clone(),
            tail_page_index: None,
        }
    }

    /// Returns [`ParquetFile`] matching `requested` schema options.
    ///
    /// When `requested` equals [`Self::schema_options`], this is a cheap
    /// reference-count clone. Otherwise it remaps the cached [`ParquetFooter`](par1_arrow::reader::ParquetFooter)
    /// and preserves any loaded page index with zero I/O.
    pub fn for_schema_options(&self, requested: &SchemaOptions) -> Result<ParquetFile> {
        if &self.schema_options == requested {
            return Ok(self.prepared.clone());
        }

        let mut rebuilt = ParquetFile::from_footer(
            self.prepared.footer().clone(),
            base_schema_options(requested),
        )
        .map_err(par1_to_df_error)?;

        if let Some(page_index) = self.prepared.page_index() {
            rebuilt = rebuilt.with_page_index(Arc::clone(page_index));
        }

        apply_top_level_coercions(rebuilt, requested)
    }
}

impl FileMetadata for Par1FileMetadata {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn memory_size(&self) -> usize {
        self.prepared.memory_size().saturating_add(
            self.tail_page_index
                .as_ref()
                .map_or(0, |slice| slice.bytes().len()),
        )
    }

    fn extra_info(&self) -> HashMap<String, String> {
        let mut info = HashMap::with_capacity(4);
        info.insert("format".to_string(), "par1".to_string());
        info.insert(
            "num_row_groups".to_string(),
            self.prepared.num_row_groups().to_string(),
        );
        info.insert("num_rows".to_string(), self.prepared.num_rows().to_string());
        info.insert(
            "has_page_index".to_string(),
            self.has_page_index().to_string(),
        );
        info
    }
}

/// Looks up a valid [`Par1FileMetadata`] entry for `object_meta` in `cache`.
///
/// Validates cache freshness across `size`, `last_modified` (via
/// `entry.is_valid_for(object_meta)`), `e_tag`, and `version` (consistent with
/// `MetadataLoadKey`), as well as type identity via
/// `downcast_ref::<Par1FileMetadata>()`. Stale entries or entries written by a
/// different [`FileMetadata`] implementation return `None`.
///
/// This validates `par1`'s footer cache only; DataFusion's higher-level
/// [`FileStatisticsCache`](datafusion_execution::cache::cache_manager::FileStatisticsCache)
/// checks `size`, `last_modified`, and schema fingerprint without `e_tag` or
/// `version`.
#[must_use]
pub(crate) fn get_cached_metadata(
    cache: &FileMetadataCache,
    object_meta: &ObjectMeta,
) -> Option<Par1FileMetadata> {
    let entry = cache.get(&object_meta.location)?;
    if !entry.is_valid_for(object_meta)
        || entry.meta.e_tag != object_meta.e_tag
        || entry.meta.version != object_meta.version
    {
        return None;
    }

    entry
        .file_metadata
        .as_any()
        .downcast_ref::<Par1FileMetadata>()
        .cloned()
}

/// Inserts `metadata` for `object_meta` into `cache`.
pub(crate) fn put_cached_metadata(
    cache: &FileMetadataCache,
    object_meta: &ObjectMeta,
    metadata: Par1FileMetadata,
) {
    cache.put(
        &object_meta.location,
        CachedFileMetadataEntry::new(object_meta.clone(), Arc::new(metadata)),
    );
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct SchemaLoadKey {
    force_view_types: bool,
    binary_as_string: bool,
    utf8_mode: u8,
    int96_time_unit: u8,
    int96_timezone: Option<String>,
    field_matching: u8,
    use_embedded_arrow_schema: bool,
}

impl SchemaLoadKey {
    fn from_options(opts: &SchemaOptions) -> Self {
        let utf8_mode = match opts.utf8_mode() {
            par1_arrow::reader::Utf8Mode::Strict => 0,
            par1_arrow::reader::Utf8Mode::Replace => 1,
            _ => 2,
        };

        let int96_time_unit = match opts.int96_time_unit_override() {
            None => 0,
            Some(arrow_schema::TimeUnit::Second) => 1,
            Some(arrow_schema::TimeUnit::Millisecond) => 2,
            Some(arrow_schema::TimeUnit::Microsecond) => 3,
            Some(arrow_schema::TimeUnit::Nanosecond) => 4,
        };

        let field_matching = match opts.field_matching() {
            par1_arrow::reader::FieldMatching::Name => 0,
            par1_arrow::reader::FieldMatching::FieldId => 1,
            par1_arrow::reader::FieldMatching::Position => 2,
            _ => 3,
        };

        Self {
            force_view_types: opts.force_view_types(),
            binary_as_string: opts.binary_as_string(),
            utf8_mode,
            int96_time_unit,
            int96_timezone: opts.int96_timezone().map(str::to_owned),
            field_matching,
            use_embedded_arrow_schema: opts.use_embedded_arrow_schema(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct MetadataLoadKey {
    location: object_store::path::Path,
    size: u64,
    last_modified_secs: i64,
    last_modified_nanos: u32,
    e_tag: Option<String>,
    version: Option<String>,
    load_page_index: bool,
    schema: SchemaLoadKey,
}

type InFlightCellMap = Mutex<HashMap<MetadataLoadKey, Weak<tokio::sync::OnceCell<ParquetFile>>>>;

/// Drops the caller's strong [`Arc`] first, then evicts `key` from `cells`
/// whenever no other concurrent waiter still holds the same in-flight cell.
struct InFlightCellGuard<'a> {
    cells: &'a InFlightCellMap,
    key: MetadataLoadKey,
    cell: Option<Arc<tokio::sync::OnceCell<ParquetFile>>>,
}

impl Drop for InFlightCellGuard<'_> {
    fn drop(&mut self) {
        if let Some(cell) = self.cell.take() {
            let weak = Arc::downgrade(&cell);
            drop(cell);
            if weak.strong_count() == 0 {
                let mut map = self
                    .cells
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);

                if map
                    .get(&self.key)
                    .is_some_and(|entry| entry.ptr_eq(&weak) && entry.strong_count() == 0)
                {
                    map.remove(&self.key);
                }
            }
        }
    }
}

/// Deduplicates concurrent in-flight metadata/page-index fetches for the same
/// object version and schema options across partitions sharing one
/// [`Par1Source`](crate::Par1Source).
///
/// Entries hold only [`Weak`] references and are evicted as soon as the last
/// concurrent waiter finishes or is cancelled, so metadata never stays pinned
/// outside DataFusion's [`FileMetadataCache`].
#[derive(Debug, Default)]
pub(crate) struct InFlightMetadataLoads {
    cells: InFlightCellMap,
}

impl InFlightMetadataLoads {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(super) async fn get_or_try_load<F, Fut>(
        &self,
        object_meta: &ObjectMeta,
        schema_options: &SchemaOptions,
        load_page_index: bool,
        load: F,
    ) -> Result<ParquetFile>
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<ParquetFile>>,
    {
        let key = MetadataLoadKey {
            location: object_meta.location.clone(),
            size: object_meta.size,
            last_modified_secs: object_meta.last_modified.timestamp(),
            last_modified_nanos: object_meta.last_modified.timestamp_subsec_nanos(),
            e_tag: object_meta.e_tag.clone(),
            version: object_meta.version.clone(),
            load_page_index,
            schema: SchemaLoadKey::from_options(schema_options),
        };

        let cell = {
            let mut map = self
                .cells
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);

            if let Some(existing) = map.get(&key).and_then(Weak::upgrade) {
                existing
            } else {
                let fresh = Arc::new(tokio::sync::OnceCell::new());
                map.insert(key.clone(), Arc::downgrade(&fresh));
                fresh
            }
        };

        let guard = InFlightCellGuard {
            cells: &self.cells,
            key,
            cell: Some(cell),
        };

        let cell_ref = guard
            .cell
            .as_ref()
            .expect("InFlightCellGuard retains cell until drop");

        let meta = cell_ref.get_or_try_init(load).await?;

        Ok(meta.clone())
    }
}

#[cfg(all(test, feature = "writer"))]
impl InFlightMetadataLoads {
    pub(super) fn is_empty(&self) -> bool {
        self.cells
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .is_empty()
    }

    pub(super) fn active_waiters(&self) -> usize {
        self.cells
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .values()
            .map(Weak::strong_count)
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::SchemaLoadKey;
    use arrow_schema::TimeUnit;
    use par1_arrow::reader::SchemaOptions;

    #[test]
    fn schema_load_key_distinguishes_unset_and_explicit_int96_nanosecond() {
        let unset = SchemaOptions::new();
        let explicit_ns = SchemaOptions::new().with_int96_time_unit(TimeUnit::Nanosecond);
        assert_ne!(
            SchemaLoadKey::from_options(&unset),
            SchemaLoadKey::from_options(&explicit_ns),
        );
    }
}
