//! [`ObjectStoreReader`]: [`AsyncReadAt`] implementation over [`ObjectStore`].

use std::future::ready;
use std::io::{self, ErrorKind};
use std::ops::Range;
use std::sync::Arc;

use bytes::Bytes;
use object_store::path::Path;
use object_store::{GetOptions, GetRange, ObjectMeta, ObjectStore};
use par1_io::{AsyncReadAt, IoFuture, IoHints};

use crate::error::to_io_error;

/// Asynchronous positioned reader for a single object in an
/// [`object_store::ObjectStore`].
///
/// Pairs a shared [`Arc<dyn ObjectStore>`](ObjectStore) handle with one object
/// [`Path`] without performing I/O on construction. It is stateless and cheap
/// to clone, so share it across concurrent reads of the same object and create
/// a new reader per path.
///
/// # Example
///
/// ```no_run
/// # async fn example(
/// #     store: std::sync::Arc<dyn object_store::ObjectStore>,
/// #     meta: object_store::ObjectMeta,
/// # ) -> Result<usize, Box<dyn std::error::Error>> {
/// use par1_io::IoHints;
/// use par1_object_store::ObjectStoreReader;
/// use par1_reader::AsyncParquetReader;
///
/// let mut source = ObjectStoreReader::from_meta(store, &meta)
///     .with_hints(IoHints::REMOTE.with_coalesce_gap(512 * 1024));
/// if let Some(etag) = meta.e_tag.as_deref() {
///     source = source.with_if_match(etag);
/// }
/// let mut reader = AsyncParquetReader::open(source).await?;
/// let mut rows = 0;
/// while let Some(batch) = reader.next_batch().await? {
///     rows += batch.num_rows();
/// }
/// # Ok(rows)
/// # }
/// # let _ = example;
/// ```
///
/// # How `par1` reads through this adapter
///
/// ```text
///   AsyncParquetReader
///     |  logical column / page ranges
///     v
///   IoScheduler  <-- tuned by IoHints (defaults to IoHints::REMOTE)
///     |  coalesced / split reads
///     v
///   ObjectStoreReader (AsyncReadAt)
///     |  ObjectStore::get_opts()
///     v
///   ObjectStore
/// ```
///
/// `par1-reader` does not forward every tiny page request directly to storage.
/// Its `IoScheduler` merges nearby ranges, splits large ones, and caps
/// in-flight concurrency using the [`IoHints`] returned by
/// [`AsyncReadAt::hints`]. `ObjectStoreReader` defaults to [`IoHints::REMOTE`]
/// (tuned for high-latency object storage); call [`Self::with_hints`] to adjust
/// it (for example, [`IoHints::LOCAL`] or a zero coalesce gap if a backing
/// store already coalesces).
///
/// A Parquet footer sits at the end of the object, so opening a file needs a
/// tail read. [`Self::new`] does not take the object's byte length; instead of
/// `HEAD` + `GET`, [`AsyncReadAt::read_suffix`] sends a single
/// [`GetRange::Suffix`] request to fetch both the length and footer. When the
/// size is already known (for example from [`ObjectStore::list`]), supplying it
/// via [`Self::from_meta`] or [`Self::with_size`] avoids a size query in
/// [`AsyncReadAt::size`] and lets tail reads use a bounded range.
///
/// # Mapping to `object_store`
///
/// Every operation dispatches through [`ObjectStore::get_opts`] (with
/// `head = true` for size lookups, [`GetRange::Bounded`] for range reads, and
/// [`GetRange::Suffix`] for tail reads when the size is unknown), reconciling
/// a few behavioral differences between [`ObjectStore::get_opts`] and
/// [`AsyncReadAt`]:
///
/// ## Zero-length ranges
///
/// [`GetRange::Bounded`] rejects empty ranges (`start == end`), whereas
/// [`AsyncReadAt::read_at`] returns empty bytes when `end <= size` and
/// [`ErrorKind::UnexpectedEof`] otherwise. Empty ranges are checked against the
/// cached size or a `HEAD` request (`head = true`).
///
/// ## EOF clamping
///
/// [`GetRange::Bounded`] clamps `end > size` to the remainder of the object
/// instead of failing, whereas [`AsyncReadAt::read_at`] requires the exact
/// requested length or [`ErrorKind::UnexpectedEof`]. Every range read checks
/// both `meta.size` and the returned byte count.
///
/// ## Suffix reads
///
/// A zero-length [`GetRange::Suffix`] formats as `bytes=-0`, which some HTTP
/// stores reject, so [`AsyncReadAt::read_suffix`] with length `0` resolves the
/// size via `HEAD` (or cached size) and returns empty bytes. When the object
/// size is already known, [`AsyncReadAt::read_suffix`] issues a bounded tail
/// range instead of a suffix request.
///
/// ## Multi-range dispatch
///
/// [`ObjectStore::get_ranges`] coalesces ranges internally and resolves all of
/// them together as one `Vec<Bytes>`. This adapter keeps
/// [`AsyncReadAt::read_ranges`]'s default per-range `read_at` futures so
/// `par1-reader`'s `IoScheduler` controls coalescing, streaming completion, and
/// memory budgets directly.
#[derive(Debug, Clone)]
pub struct ObjectStoreReader {
    store: Arc<dyn ObjectStore>,
    location: Path,
    size: Option<u64>,
    hints: IoHints,
    options: GetOptions,
}

impl ObjectStoreReader {
    /// Creates a reader for `location` in `store` with [`IoHints::REMOTE`] and
    /// no cached file size.
    pub fn new(store: Arc<dyn ObjectStore>, location: impl Into<Path>) -> Self {
        Self {
            store,
            location: location.into(),
            size: None,
            hints: IoHints::REMOTE,
            options: GetOptions::default(),
        }
    }

    /// Creates a reader using the `location` and `size` from `meta`.
    ///
    /// Does not automatically pin `e_tag` or `version`; call
    /// [`Self::with_if_match`] or [`Self::with_version`] to enforce
    /// conditional reads across range requests.
    pub fn from_meta(store: Arc<dyn ObjectStore>, meta: &ObjectMeta) -> Self {
        Self::new(store, meta.location.clone()).with_size(meta.size)
    }

    /// Sets the known byte length of the object, avoiding a `HEAD` request in
    /// [`AsyncReadAt::size`] and enabling bounded tail reads in
    /// [`AsyncReadAt::read_suffix`].
    pub fn with_size(mut self, size: u64) -> Self {
        self.size = Some(size);
        self
    }

    /// Overrides the [`IoHints`] advertised to `par1-reader`'s scheduler
    /// (defaults to [`IoHints::REMOTE`]).
    pub fn with_hints(mut self, hints: IoHints) -> Self {
        self.hints = hints;
        self
    }

    /// Restricts reads to an object whose `ETag` matches `e_tag` (`If-Match`).
    pub fn with_if_match(mut self, e_tag: impl Into<String>) -> Self {
        self.options.if_match = Some(e_tag.into());
        self
    }

    /// Restricts reads to a specific object `version`.
    pub fn with_version(mut self, version: impl Into<String>) -> Self {
        self.options.version = Some(version.into());
        self
    }

    /// Replaces the base [`GetOptions`] applied to every request (`range` and
    /// `head` are overwritten per operation).
    pub fn with_get_options(mut self, options: GetOptions) -> Self {
        self.options = options;
        self
    }

    /// Returns the underlying object store handle.
    pub fn store(&self) -> &Arc<dyn ObjectStore> {
        &self.store
    }

    /// Returns the target object path.
    pub fn location(&self) -> &Path {
        &self.location
    }

    /// Returns the caller-supplied byte length, if configured.
    pub fn cached_size(&self) -> Option<u64> {
        self.size
    }

    /// Returns the [`IoHints`] advertised by this reader.
    pub fn hints(&self) -> IoHints {
        self.hints
    }

    fn head_options(&self) -> GetOptions {
        let mut opts = self.options.clone();
        opts.range = None;
        opts.head = true;
        opts
    }

    fn range_options(&self, range: GetRange) -> GetOptions {
        let mut opts = self.options.clone();
        opts.range = Some(range);
        opts.head = false;
        opts
    }
}

fn unexpected_eof_range(range: &Range<u64>, actual: u64) -> io::Error {
    io::Error::new(
        ErrorKind::UnexpectedEof,
        format!(
            "range {}..{} ends past the end of the {actual}-byte object",
            range.start, range.end
        ),
    )
}

fn short_read(expected: u64, got: usize) -> io::Error {
    io::Error::new(
        ErrorKind::UnexpectedEof,
        format!("object store returned {got} bytes for a {expected}-byte request"),
    )
}

impl AsyncReadAt for ObjectStoreReader {
    fn size(&self) -> IoFuture<u64> {
        if let Some(size) = self.size {
            return Box::pin(ready(Ok(size)));
        }
        let store = Arc::clone(&self.store);
        let location = self.location.clone();
        let opts = self.head_options();
        Box::pin(async move {
            let result = store.get_opts(&location, opts).await.map_err(to_io_error)?;
            Ok(result.meta.size)
        })
    }

    fn read_at(&self, range: Range<u64>) -> IoFuture<Bytes> {
        if range.start > range.end {
            return Box::pin(ready(Err(io::Error::new(
                ErrorKind::InvalidInput,
                format!("reversed range {}..{}", range.start, range.end),
            ))));
        }

        if let Some(size) = self.size
            && range.end > size
        {
            return Box::pin(ready(Err(unexpected_eof_range(&range, size))));
        }

        let expected = range.end - range.start;
        if expected == 0 {
            if self.size.is_some() {
                return Box::pin(ready(Ok(Bytes::new())));
            }
            let size_fut = self.size();
            return Box::pin(async move {
                let size = size_fut.await?;
                if range.end > size {
                    return Err(unexpected_eof_range(&range, size));
                }
                Ok(Bytes::new())
            });
        }

        let store = Arc::clone(&self.store);
        let location = self.location.clone();
        let opts = self.range_options(GetRange::Bounded(range.clone()));

        Box::pin(async move {
            let result = store.get_opts(&location, opts).await.map_err(to_io_error)?;
            if result.meta.size < range.end {
                return Err(unexpected_eof_range(&range, result.meta.size));
            }
            let bytes = result.bytes().await.map_err(to_io_error)?;
            if bytes.len() as u64 != expected {
                return Err(short_read(expected, bytes.len()));
            }
            Ok(bytes)
        })
    }

    fn read_suffix(&self, len: u64) -> Option<IoFuture<(u64, Bytes)>> {
        if len == 0 {
            let size_fut = self.size();
            return Some(Box::pin(async move {
                let size = size_fut.await?;
                Ok((size, Bytes::new()))
            }));
        }
        if let Some(size) = self.size {
            if size == 0 {
                return Some(Box::pin(ready(Ok((0, Bytes::new())))));
            }
            let start = size.saturating_sub(len);
            let read_fut = self.read_at(start..size);
            return Some(Box::pin(async move {
                let tail = read_fut.await?;
                Ok((size, tail))
            }));
        }
        let store = Arc::clone(&self.store);
        let location = self.location.clone();
        let opts = self.range_options(GetRange::Suffix(len));
        Some(Box::pin(async move {
            let result = store.get_opts(&location, opts).await.map_err(to_io_error)?;
            let size = result.meta.size;
            let expected = len.min(size);
            let tail = result.bytes().await.map_err(to_io_error)?;
            if tail.len() as u64 != expected {
                return Err(short_read(expected, tail.len()));
            }
            Ok((size, tail))
        }))
    }

    fn hints(&self) -> IoHints {
        self.hints
    }
}
