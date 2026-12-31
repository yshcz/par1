//! DataFusion [`FileMetadataCache`] integration for `par1` Parquet metadata.

mod cache;
mod io;
mod page_index;

use std::ops::Range;
use std::sync::Arc;

use bytes::Bytes;
use datafusion_common::Result;
use datafusion_execution::cache::cache_manager::FileMetadataCache;
use object_store::{ObjectMeta, ObjectStore};
use par1_arrow::reader::{MetadataLoader, ParquetFile};
use par1_format::errors::ParquetError;
use par1_format::metadata::FOOTER_TAIL_LEN;
use par1_io::AsyncReadAt;
use par1_object_store::ObjectStoreReader;

use crate::error::par1_to_df_error;
use crate::options::{Par1Options, object_store_io_hints};
use crate::reader::schema::{apply_top_level_coercions, base_schema_options};

pub use cache::Par1FileMetadata;
pub(crate) use cache::{InFlightMetadataLoads, get_cached_metadata, put_cached_metadata};
use io::io_to_df_error;
pub(crate) use io::{read_object_ranges, read_object_ranges_io};
use page_index::{FileSlice, PageIndexRead, page_index_span};

impl InFlightMetadataLoads {
    pub(crate) async fn load_deduped(
        &self,
        store: Arc<dyn ObjectStore>,
        object_meta: &ObjectMeta,
        options: &Par1Options,
        cache: Option<&Arc<FileMetadataCache>>,
        load_page_index: bool,
    ) -> Result<ParquetFile> {
        let schema_options = options.to_schema_options()?;
        self.get_or_try_load(object_meta, &schema_options, load_page_index, || {
            load_metadata(store, object_meta, options, cache, load_page_index)
        })
        .await
    }
}

/// Opens a Parquet file for inspection without decoding its data pages.
///
/// Pass `false` for `load_page_index` to inspect the schema, compute
/// [file statistics](crate::statistics_from_prepared_metadata), or infer
/// [ordering](crate::ordering_from_prepared_metadata). A filtered scan can
/// request page indexes by passing `true` with page indexes enabled.
///
/// A supplied cache stores [`Par1FileMetadata`] for subsequent calls. On
/// a miss, the first request reads the end of the file. A large footer
/// can require further reads. If the initial bytes also contain the page
/// indexes, the cache can retain them for later decoding. Otherwise the
/// reader fetches the missing ranges when the indexes are requested.
pub async fn load_metadata(
    store: Arc<dyn ObjectStore>,
    object_meta: &ObjectMeta,
    options: &Par1Options,
    cache: Option<&Arc<FileMetadataCache>>,
    load_page_index: bool,
) -> Result<ParquetFile> {
    let schema_options = options.to_schema_options()?;

    if let Some(cache) = cache
        && let Some(cached) = get_cached_metadata(cache.as_ref(), object_meta)
    {
        let mut prepared = cached.for_schema_options(&schema_options)?;
        if load_page_index && prepared.page_index().is_none() {
            let page_index = match cached.materialize_tail_page_index()? {
                Some(page_index) => Some(page_index),
                None => PageIndexRead::load(&prepared, None, &store, object_meta).await?,
            };

            if let Some(page_index) = page_index {
                prepared = prepared.with_page_index(page_index);
                put_cached_metadata(
                    cache.as_ref(),
                    object_meta,
                    Par1FileMetadata::new(prepared.clone(), schema_options),
                );
            }
        }

        return Ok(prepared);
    }

    let file_size = object_meta.size;
    let mut footer_open_options = options.to_footer_only_open_options(Some(file_size))?;
    *footer_open_options.schema_mut() = base_schema_options(footer_open_options.schema());
    let hints = object_store_io_hints();

    let tail = if file_size < FOOTER_TAIL_LEN as u64 {
        FileSlice::new(file_size, Bytes::new())
    } else {
        let tail_hint = footer_open_options
            .footer_size_hint()
            .unwrap_or_else(|| hints.footer_prefetch());

        let tail_len = tail_hint.max(FOOTER_TAIL_LEN as u64).min(file_size);
        let tail_start = file_size - tail_len;
        let reader = ObjectStoreReader::from_meta(Arc::clone(&store), object_meta);
        let tail = reader
            .read_at(tail_start..file_size)
            .await
            .map_err(io_to_df_error)?;

        FileSlice::new(tail_start, tail)
    };

    let mut decoder = if tail.bytes().is_empty() {
        MetadataLoader::new(file_size, footer_open_options)
    } else {
        MetadataLoader::from_suffix(file_size, tail.bytes().clone(), footer_open_options)
            .map_err(par1_to_df_error)?
    };

    let mut requests = Vec::new();
    let base_prepared = loop {
        if let Some(metadata) = decoder.poll_metadata().map_err(par1_to_df_error)? {
            break metadata;
        }

        requests.clear();

        decoder.drain_requests(&mut requests);
        if requests.is_empty() {
            return Err(par1_to_df_error(ParquetError::general(
                "MetadataLoader stalled without producing metadata or requests",
            )));
        }

        let ranges: Vec<Range<u64>> = requests.iter().map(|r| r.range.clone()).collect();
        let buffers = read_object_ranges(&store, object_meta, &ranges).await?;
        for (req, buf) in requests.iter().zip(buffers) {
            decoder.complete(req.id, buf).map_err(par1_to_df_error)?;
        }
    };

    let mut prepared = apply_top_level_coercions(base_prepared, &schema_options)?;

    let mut tail_page_index = None;
    if options.enable_page_index()
        && let Some(span) = page_index_span(&prepared)
    {
        if load_page_index {
            let provider = PageIndexRead::load(&prepared, Some(&tail), &store, object_meta).await?;
            if let Some(provider) = provider {
                prepared = prepared.with_page_index(provider);
            }
        } else if cache.is_some() {
            tail_page_index = tail.copy_range(&span);
        }
    }

    if let Some(cache) = cache {
        let entry = Par1FileMetadata::new(prepared.clone(), schema_options)
            .with_tail_page_index(tail_page_index);

        put_cached_metadata(cache.as_ref(), object_meta, entry);
    }

    Ok(prepared)
}

#[cfg(all(test, feature = "writer"))]
mod tests {
    use std::any::Any;
    use std::time::Duration;

    use arrow_array::{Int64Array, RecordBatch, StringArray};
    use arrow_schema::{DataType, Field, Schema};
    use datafusion_common::HashMap;
    use datafusion_execution::cache::cache_manager::{
        CacheManager, CacheManagerConfig, CachedFileMetadataEntry, FileMetadata,
    };
    use object_store::memory::InMemory;
    use object_store::path::Path;
    use object_store::{ObjectStoreExt, PutPayload};
    use par1_arrow::writer::{ParquetWriter, StatisticsLevel, WriteOptions};

    use super::*;

    #[derive(Debug)]
    struct ForeignMetadata;

    impl FileMetadata for ForeignMetadata {
        fn as_any(&self) -> &dyn Any {
            self
        }

        fn memory_size(&self) -> usize {
            64
        }

        fn extra_info(&self) -> HashMap<String, String> {
            HashMap::new()
        }
    }

    fn write_sample_parquet() -> Vec<u8> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("name", DataType::Utf8, true),
        ]));

        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3, 4])),
                Arc::new(StringArray::from(vec![
                    Some("alpha"),
                    None,
                    Some("gamma"),
                    Some("delta"),
                ])),
            ],
        )
        .unwrap();

        let mut buf = Vec::new();
        let opts = WriteOptions::new().with_statistics(StatisticsLevel::Page);
        let mut writer = ParquetWriter::try_new_with(&mut buf, schema, opts).unwrap();
        writer.write(&batch).unwrap();
        writer.finish().unwrap();

        buf
    }

    fn write_single_i64_parquet(values: &[i64]) -> Vec<u8> {
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int64Array::from(values.to_vec()))],
        )
        .unwrap();

        let mut buf = Vec::new();
        let opts = WriteOptions::new().with_statistics(StatisticsLevel::Page);
        let mut writer = ParquetWriter::try_new_with(&mut buf, schema, opts).unwrap();
        writer.write(&batch).unwrap();
        writer.finish().unwrap();

        buf
    }

    fn first_i64_min_max(prepared: &ParquetFile) -> (i64, i64) {
        let chunk = prepared
            .row_group(0)
            .unwrap()
            .column(par1_arrow::reader::ColumnSelector::Leaf(0))
            .unwrap();
        let stats = chunk.statistics().unwrap();
        let min = i64::from_le_bytes(stats.min_bytes().unwrap().try_into().unwrap());
        let max = i64::from_le_bytes(stats.max_bytes().unwrap().try_into().unwrap());
        (min, max)
    }

    #[tokio::test]
    async fn cache_hit_invalidation_foreign_downcast_and_lazy_page_index() {
        let bytes = write_sample_parquet();
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let path = Path::from("sample.parquet");
        store
            .put(&path, PutPayload::from_bytes(bytes.clone().into()))
            .await
            .unwrap();
        let meta = store.head(&path).await.unwrap();

        let cache_manager = CacheManager::try_new(
            &CacheManagerConfig::default().with_metadata_cache_limit(16 * 1024 * 1024),
        )
        .unwrap();

        let cache = cache_manager.get_file_metadata_cache();
        let options = Par1Options::new();

        // 1. Initial footer-only load populates cache without page index.
        let loaded = load_metadata(Arc::clone(&store), &meta, &options, Some(&cache), false)
            .await
            .unwrap();

        assert!(loaded.page_index().is_none());
        let cached = get_cached_metadata(cache.as_ref(), &meta).unwrap();
        assert!(cached.memory_size() > 0);
        assert!(!cached.has_page_index());
        assert_eq!(
            cached.extra_info().get("format").map(String::as_str),
            Some("par1")
        );
        assert_eq!(
            cached.extra_info().get("num_rows").map(String::as_str),
            Some("4")
        );

        // 2. Stale ObjectMeta (different size or last_modified) is treated as a miss.
        let mut different_size = meta.clone();
        different_size.size += 1;
        assert!(get_cached_metadata(cache.as_ref(), &different_size).is_none());
        let mut different_mtime = meta.clone();
        different_mtime.last_modified += Duration::from_secs(60);
        assert!(get_cached_metadata(cache.as_ref(), &different_mtime).is_none());

        // 3. Different SchemaOptions remaps in memory without touching the store.
        let non_view_opts = Par1Options::new().with_schema_force_view_types(false);
        let remapped = cached
            .for_schema_options(&non_view_opts.to_schema_options().unwrap())
            .unwrap();

        assert_eq!(
            remapped.arrow_schema().field(1).data_type(),
            &DataType::Utf8
        );
        assert_eq!(
            loaded.arrow_schema().field(1).data_type(),
            &DataType::Utf8View
        );

        // 4. Lazy page-index upgrade attaches page index and updates cache entry.
        let upgraded = load_metadata(Arc::clone(&store), &meta, &options, Some(&cache), true)
            .await
            .unwrap();

        assert!(upgraded.page_index().is_some());
        let cached_after = get_cached_metadata(cache.as_ref(), &meta).unwrap();
        assert!(cached_after.has_page_index());

        // 5. Foreign FileMetadata entry in the same cache slot returns None safely.
        cache.put(
            &meta.location,
            CachedFileMetadataEntry::new(meta.clone(), Arc::new(ForeignMetadata)),
        );
        assert!(get_cached_metadata(cache.as_ref(), &meta).is_none());
    }

    #[tokio::test]
    async fn cache_invalidation_checks_etag_and_version() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let bytes_first = Bytes::from(write_single_i64_parquet(&[1, 2, 3, 4]));
        let bytes_second = Bytes::from(write_single_i64_parquet(&[100, 200, 300, 400]));
        assert_eq!(bytes_first.len(), bytes_second.len());

        let inner = Arc::new(InMemory::new());
        let path = Path::from("versioned.parquet");
        inner
            .put(&path, PutPayload::from_bytes(bytes_first.clone()))
            .await
            .unwrap();
        let base_meta = inner.head(&path).await.unwrap();

        let get_opts_calls = Arc::new(AtomicUsize::new(0));
        let store: Arc<dyn ObjectStore> = Arc::new(CountingStore {
            inner: Arc::clone(&inner),
            get_opts_calls: Arc::clone(&get_opts_calls),
            get_ranges_calls: Arc::new(AtomicUsize::new(0)),
            on_get_started: None,
            allow_get_finish: None,
        });

        let cache_manager = CacheManager::try_new(
            &CacheManagerConfig::default().with_metadata_cache_limit(16 * 1024 * 1024),
        )
        .unwrap();
        let cache = cache_manager.get_file_metadata_cache();
        let options = Par1Options::new();

        // Populate cache with e_tag = Some("0"), version = Some("v1").
        let mut meta_e0_v1 = base_meta.clone();
        meta_e0_v1.e_tag = Some("0".to_string());
        meta_e0_v1.version = Some("v1".to_string());

        let loaded_first = load_metadata(
            Arc::clone(&store),
            &meta_e0_v1,
            &options,
            Some(&cache),
            false,
        )
        .await
        .unwrap();
        assert_eq!(first_i64_min_max(&loaded_first), (1, 4));
        assert_eq!(get_opts_calls.load(Ordering::Acquire), 1);

        // Identical size, last_modified, e_tag, and version hits the cache.
        assert!(get_cached_metadata(cache.as_ref(), &meta_e0_v1).is_some());
        let cached_hit = load_metadata(
            Arc::clone(&store),
            &meta_e0_v1,
            &options,
            Some(&cache),
            false,
        )
        .await
        .unwrap();
        assert_eq!(first_i64_min_max(&cached_hit), (1, 4));
        assert_eq!(get_opts_calls.load(Ordering::Acquire), 1);

        // Overwrite with equal-size file containing different min/max bounds.
        inner
            .put(&path, PutPayload::from_bytes(bytes_second.clone()))
            .await
            .unwrap();

        // Different e_tag (Some("0") vs None) and different version
        // (Some("v1") vs Some("v2"), Some("v1") vs None) are cache misses.
        let mut meta_e_none = meta_e0_v1.clone();
        meta_e_none.e_tag = None;
        assert!(get_cached_metadata(cache.as_ref(), &meta_e_none).is_none());

        let mut meta_v2 = meta_e0_v1.clone();
        meta_v2.version = Some("v2".to_string());
        assert!(get_cached_metadata(cache.as_ref(), &meta_v2).is_none());

        let mut meta_v_none = meta_e0_v1.clone();
        meta_v_none.version = None;
        assert!(get_cached_metadata(cache.as_ref(), &meta_v_none).is_none());

        // Different e_tag (Some("0") vs Some("1")) with identical size and
        // last_modified misses the cache and reloads new min/max bounds.
        let mut meta_e1_v1 = meta_e0_v1.clone();
        meta_e1_v1.e_tag = Some("1".to_string());
        assert!(get_cached_metadata(cache.as_ref(), &meta_e1_v1).is_none());

        let reloaded_etag = load_metadata(
            Arc::clone(&store),
            &meta_e1_v1,
            &options,
            Some(&cache),
            false,
        )
        .await
        .unwrap();
        assert_eq!(first_i64_min_max(&reloaded_etag), (100, 400));
        assert_eq!(get_opts_calls.load(Ordering::Acquire), 2);

        // Matching e_tag and version now hits the refreshed cache entry.
        assert!(get_cached_metadata(cache.as_ref(), &meta_e1_v1).is_some());
        let hit_after_etag = load_metadata(
            Arc::clone(&store),
            &meta_e1_v1,
            &options,
            Some(&cache),
            false,
        )
        .await
        .unwrap();
        assert_eq!(first_i64_min_max(&hit_after_etag), (100, 400));
        assert_eq!(get_opts_calls.load(Ordering::Acquire), 2);

        // Overwrite back to first payload: e_tag Some("1") vs None misses and reloads.
        inner
            .put(&path, PutPayload::from_bytes(bytes_first.clone()))
            .await
            .unwrap();
        let mut meta_e_none_v1 = meta_e1_v1.clone();
        meta_e_none_v1.e_tag = None;
        assert!(get_cached_metadata(cache.as_ref(), &meta_e_none_v1).is_none());

        let reloaded_etag_none = load_metadata(
            Arc::clone(&store),
            &meta_e_none_v1,
            &options,
            Some(&cache),
            false,
        )
        .await
        .unwrap();
        assert_eq!(first_i64_min_max(&reloaded_etag_none), (1, 4));
        assert_eq!(get_opts_calls.load(Ordering::Acquire), 3);

        // Overwrite to second payload: version Some("v1") vs Some("v2") misses and reloads.
        inner
            .put(&path, PutPayload::from_bytes(bytes_second))
            .await
            .unwrap();
        let mut meta_e_none_v2 = meta_e_none_v1.clone();
        meta_e_none_v2.version = Some("v2".to_string());
        assert!(get_cached_metadata(cache.as_ref(), &meta_e_none_v2).is_none());

        let reloaded_v2 = load_metadata(
            Arc::clone(&store),
            &meta_e_none_v2,
            &options,
            Some(&cache),
            false,
        )
        .await
        .unwrap();
        assert_eq!(first_i64_min_max(&reloaded_v2), (100, 400));
        assert_eq!(get_opts_calls.load(Ordering::Acquire), 4);

        // Overwrite back to first payload: version Some("v2") vs None misses and reloads.
        inner
            .put(&path, PutPayload::from_bytes(bytes_first))
            .await
            .unwrap();
        let mut meta_e_none_v_none = meta_e_none_v2.clone();
        meta_e_none_v_none.version = None;
        assert!(get_cached_metadata(cache.as_ref(), &meta_e_none_v_none).is_none());

        let reloaded_v_none = load_metadata(
            Arc::clone(&store),
            &meta_e_none_v_none,
            &options,
            Some(&cache),
            false,
        )
        .await
        .unwrap();
        assert_eq!(first_i64_min_max(&reloaded_v_none), (1, 4));
        assert_eq!(get_opts_calls.load(Ordering::Acquire), 5);

        // Identical None e_tag and None version hits the cache with zero extra RPCs.
        assert!(get_cached_metadata(cache.as_ref(), &meta_e_none_v_none).is_some());
        let hit_none = load_metadata(
            Arc::clone(&store),
            &meta_e_none_v_none,
            &options,
            Some(&cache),
            false,
        )
        .await
        .unwrap();
        assert_eq!(first_i64_min_max(&hit_none), (1, 4));
        assert_eq!(get_opts_calls.load(Ordering::Acquire), 5);
    }

    #[derive(Debug)]
    struct CountingStore {
        inner: Arc<InMemory>,
        get_opts_calls: Arc<std::sync::atomic::AtomicUsize>,
        get_ranges_calls: Arc<std::sync::atomic::AtomicUsize>,
        on_get_started: Option<Arc<tokio::sync::Notify>>,
        allow_get_finish: Option<Arc<tokio::sync::Notify>>,
    }

    impl std::fmt::Display for CountingStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("CountingStore")
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for CountingStore {
        async fn put_opts(
            &self,
            location: &Path,
            payload: PutPayload,
            opts: object_store::PutOptions,
        ) -> object_store::Result<object_store::PutResult> {
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &Path,
            opts: object_store::PutMultipartOptions,
        ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &Path,
            options: object_store::GetOptions,
        ) -> object_store::Result<object_store::GetResult> {
            self.get_opts_calls
                .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
            if let Some(started) = &self.on_get_started {
                started.notify_one();
            }

            if let Some(release) = &self.allow_get_finish {
                release.notified().await;
            }

            self.inner.get_opts(location, options).await
        }

        async fn get_ranges(
            &self,
            location: &Path,
            ranges: &[Range<u64>],
        ) -> object_store::Result<Vec<Bytes>> {
            self.get_ranges_calls
                .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
            self.inner.get_ranges(location, ranges).await
        }

        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<'static, object_store::Result<Path>>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<Path>> {
            self.inner.delete_stream(locations)
        }

        fn list(
            &self,
            prefix: Option<&Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<ObjectMeta>> {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&Path>,
        ) -> object_store::Result<object_store::ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &Path,
            to: &Path,
            options: object_store::CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, options).await
        }
    }

    #[tokio::test]
    async fn tail_buffer_reuses_page_index_in_one_rpc_and_dedups_concurrent_loads() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let bytes = write_sample_parquet();
        let inner = Arc::new(InMemory::new());
        let path = Path::from("tail_reuse.parquet");
        inner
            .put(&path, PutPayload::from_bytes(bytes.into()))
            .await
            .unwrap();
        let meta = inner.head(&path).await.unwrap();

        let get_opts_calls = Arc::new(AtomicUsize::new(0));
        let get_ranges_calls = Arc::new(AtomicUsize::new(0));
        let store: Arc<dyn ObjectStore> = Arc::new(CountingStore {
            inner: Arc::clone(&inner),
            get_opts_calls: Arc::clone(&get_opts_calls),
            get_ranges_calls: Arc::clone(&get_ranges_calls),
            on_get_started: None,
            allow_get_finish: None,
        });

        let cache_manager = CacheManager::try_new(
            &CacheManagerConfig::default().with_metadata_cache_limit(16 * 1024 * 1024),
        )
        .unwrap();

        let cache = cache_manager.get_file_metadata_cache();
        let options = Par1Options::new();

        // 1. Cold footer-only load (infer_stats path) takes 1 RPC and retains
        //    the tail page-index slice without decoding Thrift page indexes.
        let footer_only = load_metadata(Arc::clone(&store), &meta, &options, Some(&cache), false)
            .await
            .unwrap();

        assert!(footer_only.page_index().is_none());
        assert_eq!(get_opts_calls.load(Ordering::Acquire), 1);
        assert_eq!(get_ranges_calls.load(Ordering::Acquire), 0);
        let cached = get_cached_metadata(cache.as_ref(), &meta).unwrap();
        assert!(cached.has_tail_page_index());

        // 2. Subsequent filtered load materializes the page index from the
        //    retained tail slice with ZERO extra RPCs and drops the raw slice.
        let with_pi = load_metadata(Arc::clone(&store), &meta, &options, Some(&cache), true)
            .await
            .unwrap();

        assert!(with_pi.page_index().is_some());
        assert_eq!(get_opts_calls.load(Ordering::Acquire), 1);
        assert_eq!(get_ranges_calls.load(Ordering::Acquire), 0);
        let upgraded = get_cached_metadata(cache.as_ref(), &meta).unwrap();
        assert!(upgraded.has_page_index());
        assert!(!upgraded.has_tail_page_index());

        // 3. Cold direct filtered load (no cache) also takes 1 single RPC.
        get_opts_calls.store(0, Ordering::Release);
        let direct = load_metadata(Arc::clone(&store), &meta, &options, None, true)
            .await
            .unwrap();

        assert!(direct.page_index().is_some());
        assert_eq!(get_opts_calls.load(Ordering::Acquire), 1);
        assert_eq!(get_ranges_calls.load(Ordering::Acquire), 0);

        // 4. Deterministic concurrent singleflight: hold the first fetch open
        //    until all 8 waiters are concurrently awaiting the same key, then
        //    release and verify (a) only 1 RPC ran, (b) the Weak map evicts
        //    completely once all waiters exit, (c) a post-completion call with
        //    `cache = None` performs a fresh RPC (no unintended caching), and
        //    (d) differing SchemaOptions never collide.
        let started = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        let gated_opts = Arc::new(AtomicUsize::new(0));
        let gated_store: Arc<dyn ObjectStore> = Arc::new(CountingStore {
            inner: Arc::clone(&inner),
            get_opts_calls: Arc::clone(&gated_opts),
            get_ranges_calls: Arc::new(AtomicUsize::new(0)),
            on_get_started: Some(Arc::clone(&started)),
            allow_get_finish: Some(Arc::clone(&release)),
        });

        let inflight = Arc::new(InFlightMetadataLoads::new());
        let mut tasks = Vec::new();
        for _ in 0..8 {
            let inflight = Arc::clone(&inflight);
            let store = Arc::clone(&gated_store);
            let meta = meta.clone();
            let options = options.clone();
            tasks.push(tokio::spawn(async move {
                inflight
                    .load_deduped(store, &meta, &options, None, true)
                    .await
                    .unwrap()
            }));
        }
        started.notified().await;
        // Wait deterministically until all 8 tasks share the same in-flight cell.
        while inflight.active_waiters() < 8 {
            tokio::task::yield_now().await;
        }
        release.notify_waiters();
        for task in tasks {
            let loaded = task.await.unwrap();
            assert!(loaded.page_index().is_some());
            assert_eq!(
                loaded.arrow_schema().field(1).data_type(),
                &DataType::Utf8View
            );
        }
        assert_eq!(gated_opts.load(Ordering::Acquire), 1);
        assert!(
            inflight.is_empty(),
            "InFlightMetadataLoads must evict entries once all waiters exit"
        );

        // With `cache = None`, a subsequent load does NOT reuse evicted singleflight state.
        get_opts_calls.store(0, Ordering::Release);
        let non_view = Par1Options::new().with_schema_force_view_types(false);
        let reloaded = inflight
            .load_deduped(Arc::clone(&store), &meta, &non_view, None, true)
            .await
            .unwrap();

        assert_eq!(
            reloaded.arrow_schema().field(1).data_type(),
            &DataType::Utf8
        );
        assert_eq!(get_opts_calls.load(Ordering::Acquire), 1);
        assert!(inflight.is_empty());

        // Empty ranges mixed with non-empty ranges in `read_object_ranges`
        // succeed cleanly without rejecting zero-length spans.
        let mixed = read_object_ranges(&store, &meta, &[0..0, 0..4, 4..4])
            .await
            .unwrap();

        assert_eq!(mixed[0].len(), 0);
        assert_eq!(mixed[1].as_ref(), b"PAR1");
        assert_eq!(mixed[2].len(), 0);
    }
}
