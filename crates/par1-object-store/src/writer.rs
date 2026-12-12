//! [`ObjectStoreWriter`]: [`AsyncWriteSink`] over [`ObjectStore`].

use std::fmt;
use std::future::poll_fn;
use std::io::{self, ErrorKind};
use std::sync::Arc;
use std::task::{Context, Poll};

use bytes::Bytes;
use object_store::path::Path;
use object_store::{
    Attributes, Extensions, MultipartUpload, ObjectStore, PutMultipartOptions, PutOptions,
    PutPayload, PutResult, TagSet, UploadPart,
};
use par1_writer::io::{AsyncWriteSink, WriteFuture};

use crate::error::to_io_error;

/// Default byte size for each non-final multipart upload part (10 MiB).
///
/// Matches `object_store`'s buffered writer default and stays above the 5 MiB
/// minimum required by S3-compatible stores. Objects up to this size are
/// uploaded with a single [`ObjectStore::put_opts`] request on completion.
pub const DEFAULT_PART_SIZE: usize = 10 * 1024 * 1024;

/// Default maximum number of multipart parts uploaded concurrently.
pub const DEFAULT_MAX_CONCURRENCY: usize = 8;

/// Asynchronous byte sink for a single object in an
/// [`object_store::ObjectStore`].
///
/// Pairs a shared `Arc<dyn ObjectStore>` handle with one object [`Path`] for a
/// single upload, without performing I/O on construction.
///
/// # About `object_store`
///
/// `ObjectStoreWriter` uses 2 methods of [`ObjectStore`]
/// ([`ObjectStore::put_opts`] and [`ObjectStore::put_multipart_opts`]) plus the
/// 3 methods of the returned [`MultipartUpload`] ([`MultipartUpload::put_part`],
/// [`MultipartUpload::complete`], and [`MultipartUpload::abort`]).
///
/// Its design follows from how those methods behave (transport details like
/// retries, pooling, and HTTP buffering are up to each store implementation):
///
/// ## Single-shot vs. multipart
///
/// [`ObjectStore::put_multipart_opts`] adds initiation and completion round
/// trips on top of uploading data parts. Objects totaling `<= part_size` stay
/// buffered in memory and publish with a single [`ObjectStore::put_opts`] call
/// on `complete()`.
///
/// ## Fixed-size non-final parts
///
/// Most object stores require every non-final part to be at least 5 MiB, and
/// some (such as Cloudflare R2) require all non-final parts to have the exact
/// same length (`InvalidPart` otherwise). `part_size` therefore defaults to
/// 10 MiB, every non-final part is cut to exact length `part_size`, and
/// `flush()` only drains in-flight parts instead of emitting a short part from
/// staged bytes.
///
/// ## No `PutMode` (always overwrites)
///
/// [`PutOptions`] supports conditional writes via [`object_store::PutMode`]
/// (`Overwrite`, `Create`, `Update`), but [`PutMultipartOptions`] does not.
/// `ObjectStoreWriter` therefore exposes only the common options (`attributes`,
/// `tags`, `extensions`) and always overwrites.
///
/// ## `complete()` ordering
///
/// [`MultipartUpload`] has these method signatures:
///
/// ```text
/// fn put_part(&mut self, data: PutPayload) -> BoxFuture<'static, Result<()>>;
/// async fn complete(&mut self) -> Result<PutResult>;
/// async fn abort(&mut self) -> Result<()>;
/// ```
///
/// The Rust compiler cannot prevent invalid call orders here, and backends
/// behave differently when the order is broken: `InMemory` appends part bytes
/// inside `put_part()` and succeeds, while S3 records a part's ETag only when
/// its future finishes and fails on missing parts or repeated `complete()`
/// calls.
///
/// `ObjectStoreWriter` enforces the valid order via `WriterState`:
///
/// 1. `complete()` awaits every `in_flight` part before calling
///    `upload.complete()`.
/// 2. If any part fails, `upload.complete()` is skipped and the writer enters
///    `Failed`.
/// 3. Once `Completed` or `Aborted`, further `complete()` calls return an error
///    without calling `upload.complete()`.
///
/// ## Explicit `abort()`
///
/// Stores such as S3 and GCS cannot clean up staged parts on `Drop`, and
/// calling [`MultipartUpload::abort`] after a prior completion or abort has
/// implementation-defined behavior. This writer keeps the `upload` handle
/// across errors and cancelled futures so `abort()` can clean up once (with
/// retries if `upload.abort()` fails), and turns subsequent `abort()` calls
/// into no-ops once `Aborted`. Bucket lifecycle rules are still recommended for
/// unclean process crashes; see [`MultipartUpload`] for backend caveats.
///
/// # State transitions (`WriterState`)
///
/// ```text
///   new() -> [Buffering]
///
///   [Buffering]
///     |-- write() (total <= part_size) ----------> [Buffering] (stage Bytes)
///     |-- write() (total > part_size)
///     |     put_multipart_opts() + emit parts ---> [Uploading]
///     |-- flush() (no-op) -----------------------> [Buffering]
///     |-- complete() -> put_opts() --------------> [Completed] (saves PutResult)
///     |-- abort() (no I/O) ----------------------> [Aborted]
///     '-- error / cancelled .await --------------> [Failed] (upload: None)
///
///   [Uploading]
///     |-- write() (staging >= part_size)
///     |     put_part() + poll once --------------> [Uploading]
///     |-- flush() (drain in_flight only) --------> [Uploading]
///     |-- complete()
///     |     tail, drain, upload.complete() ------> [Completed] (saves PutResult)
///     |-- abort()
///     |     drop in_flight, upload.abort() ------> [Aborted] (or [Failed] on Err)
///     '-- error / cancelled .await --------------> [Failed] (upload: Some)
///
///   [Failed] (also entered logically via `poisoned = true` on cancelled .await)
///     |-- write() / flush() / complete() --------> Err (stays [Failed])
///     '-- abort() -> upload.abort() if Some
///           |-- Ok ------------------------------> [Aborted]
///           '-- Err -----------------------------> [Failed] (retryable)
///
///   [Completed]: write() / flush() / complete() / abort() -> Err
///   [Aborted]  : write() / flush() / complete() -> Err; abort() -> Ok (no-op)
/// ```
///
/// # Data flow and part staging
///
/// ```text
///   caller (e.g. AsyncParquetWriter)
///     |  write(buf: Bytes)
///     v
///   staging: Vec<Bytes>  (no copy; split only at part_size boundary)
///     |  when staging_len >= part_size -> take_exact_part()
///     v
///   PutPayload (Arc<[Bytes]>, exact length == part_size)
///     |  upload.put_part()
///     v
///   in_flight: Vec<UploadPart>  (len <= max_concurrency, polled via poll_fn)
///     |  complete() drains all parts, then upload.complete()
///     v
///   ObjectStore -> PutResult (ETag / version)
/// ```
///
/// Example boundary split for `part_size = 10M`:
///
/// ```text
///   write(b0: 4M), write(b1: 4M), write(b2: 5M)
///
///   staging: [ b0 (4M) | b1 (4M) | b2 (5M) ]
///                                  `-- split_to(2M)
///   part 0 : PutPayload([b0 (4M), b1 (4M), b2[..2M] (2M)]) -> put_part()
///   staging: [ b2[2M..] (3M) ]
/// ```
///
/// Because slices are not copied into a fresh buffer, each caller [`Bytes`]
/// backing allocation stays alive until its part upload completes.
///
/// # Concurrency and cancellation
///
/// ## Concurrent uploads (`poll_fn` + `poll_once`)
///
/// To avoid depending on `tokio::spawn`, active [`UploadPart`] futures are kept
/// in `in_flight: Vec<UploadPart>` (at most `max_concurrency`) and polled
/// together inside [`std::future::poll_fn`].
///
/// Rust futures do nothing until polled. If `write()` only pushed futures into
/// `in_flight`, nothing would start until `in_flight` hit `max_concurrency`.
/// Calling `poll_once()` right after `push` starts async requests right away
/// (returning if still `Pending`) and clears parts that finish or fail
/// immediately (such as `InMemory`). Because no background task is spawned,
/// further steps in a pending future advance on the next `write()`, `flush()`,
/// or `complete()`.
///
/// ## Cancellation safety (`poisoned`)
///
/// A future can be dropped mid-`.await` (for example via `select!` or a
/// timeout), leaving a multipart write halfway through:
///
/// ```text
/// self.poisoned = true;       // 1. assume broken before .await
/// do_async_upload().await?;   // 2. if cancelled here, line 3 never runs
/// self.poisoned = false;      // 3. cleared only on Ok
/// ```
///
/// If cancelled, `poisoned` stays `true` so later `write()`, `flush()`, and
/// `complete()` calls return an error instead of appending to a partial upload.
/// The [`MultipartUpload`] handle stays inside `self.state` rather than being
/// dropped, so a follow-up `abort().await` can still clean up remote parts.
pub struct ObjectStoreWriter {
    store: Arc<dyn ObjectStore>,
    location: Path,
    part_size: usize,
    max_concurrency: usize,
    attributes: Attributes,
    tags: TagSet,
    extensions: Extensions,
    poisoned: bool,
    state: WriterState,
}

struct ActiveUpload {
    upload: Box<dyn MultipartUpload>,
    staging: Vec<Bytes>,
    staging_len: usize,
    in_flight: Vec<UploadPart>,
}

enum WriterState {
    Buffering {
        chunks: Vec<Bytes>,
        len: usize,
    },
    Uploading(ActiveUpload),
    Failed {
        upload: Option<Box<dyn MultipartUpload>>,
    },
    Completed(PutResult),
    Aborted,
}

impl fmt::Debug for ObjectStoreWriter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let phase = match &self.state {
            _ if self.poisoned => "Failed",
            WriterState::Buffering { .. } => "Buffering",
            WriterState::Uploading(_) => "Uploading",
            WriterState::Failed { .. } => "Failed",
            WriterState::Completed(_) => "Completed",
            WriterState::Aborted => "Aborted",
        };
        f.debug_struct("ObjectStoreWriter")
            .field("location", &self.location)
            .field("part_size", &self.part_size)
            .field("max_concurrency", &self.max_concurrency)
            .field("phase", &phase)
            .finish_non_exhaustive()
    }
}

impl ObjectStoreWriter {
    /// Creates a writer targeting `location` in `store` with
    /// [`DEFAULT_PART_SIZE`] (10 MiB) and [`DEFAULT_MAX_CONCURRENCY`] (8).
    ///
    /// Performs no I/O until buffered bytes exceed `part_size` or
    /// [`AsyncWriteSink::complete`] is called.
    pub fn new(store: Arc<dyn ObjectStore>, location: impl Into<Path>) -> Self {
        Self {
            store,
            location: location.into(),
            part_size: DEFAULT_PART_SIZE,
            max_concurrency: DEFAULT_MAX_CONCURRENCY,
            attributes: Attributes::default(),
            tags: TagSet::default(),
            extensions: Extensions::default(),
            poisoned: false,
            state: WriterState::Buffering {
                chunks: Vec::new(),
                len: 0,
            },
        }
    }

    /// Sets the fixed byte size of each non-final multipart part and the
    /// threshold for switching from single-request `put_opts` to multipart
    /// upload. Must be `>= 1` (zero yields [`ErrorKind::InvalidInput`] on the
    /// first I/O call).
    pub fn with_part_size(mut self, part_size: usize) -> Self {
        self.part_size = part_size;
        self
    }

    /// Sets the maximum number of in-flight multipart part uploads. Must be
    /// `>= 1` (zero yields [`ErrorKind::InvalidInput`] on the first I/O call).
    pub fn with_max_concurrency(mut self, max_concurrency: usize) -> Self {
        self.max_concurrency = max_concurrency;
        self
    }

    /// Sets object [`Attributes`] applied to the published object.
    pub fn with_attributes(mut self, attributes: Attributes) -> Self {
        self.attributes = attributes;
        self
    }

    /// Sets object [`TagSet`] applied to the published object.
    pub fn with_tags(mut self, tags: TagSet) -> Self {
        self.tags = tags;
        self
    }

    /// Sets store-specific [`Extensions`] forwarded to `put_opts` /
    /// `put_multipart_opts`.
    pub fn with_extensions(mut self, extensions: Extensions) -> Self {
        self.extensions = extensions;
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

    /// Returns the configured multipart part size in bytes.
    pub fn part_size(&self) -> usize {
        self.part_size
    }

    /// Returns the configured maximum number of concurrent part uploads.
    pub fn max_concurrency(&self) -> usize {
        self.max_concurrency
    }

    /// Returns the [`PutResult`] (ETag, version, extensions) after
    /// [`AsyncWriteSink::complete`] succeeds, or `None` beforehand or on error.
    pub fn put_result(&self) -> Option<&PutResult> {
        match &self.state {
            WriterState::Completed(result) if !self.poisoned => Some(result),
            _ => None,
        }
    }

    fn check_open(&self) -> io::Result<()> {
        if self.part_size == 0 {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                "object store writer part_size must be at least 1 byte",
            ));
        }
        if self.max_concurrency == 0 {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                "object store writer max_concurrency must be at least 1",
            ));
        }
        if self.poisoned {
            return Err(io::Error::other("object store writer is in a failed state"));
        }
        match &self.state {
            WriterState::Buffering { .. } | WriterState::Uploading(_) => Ok(()),
            WriterState::Failed { .. } => {
                Err(io::Error::other("object store writer is in a failed state"))
            }
            WriterState::Completed(_) => {
                Err(io::Error::other("object store upload already completed"))
            }
            WriterState::Aborted => Err(io::Error::other("object store upload already aborted")),
        }
    }

    fn put_options(&self) -> PutOptions {
        PutOptions {
            attributes: self.attributes.clone(),
            tags: self.tags.clone(),
            extensions: self.extensions.clone(),
            ..PutOptions::default()
        }
    }

    fn multipart_options(&self) -> PutMultipartOptions {
        PutMultipartOptions {
            attributes: self.attributes.clone(),
            tags: self.tags.clone(),
            extensions: self.extensions.clone(),
        }
    }

    fn fail_uploading(&mut self) {
        self.poisoned = true;
        let prev = std::mem::replace(&mut self.state, WriterState::Failed { upload: None });
        if let WriterState::Uploading(active) = prev {
            // Drop pending `UploadPart` futures before storing `upload` so a
            // follow-up `abort()` only awaits server-side cleanup.
            drop(active.in_flight);
            self.state = WriterState::Failed {
                upload: Some(active.upload),
            };
        } else if let WriterState::Failed { upload } = prev {
            self.state = WriterState::Failed { upload };
        }
    }

    async fn emit_full_parts(&mut self) -> io::Result<()> {
        let part_size = self.part_size;
        let max_concurrency = self.max_concurrency;
        loop {
            let need_slot = match &self.state {
                WriterState::Uploading(active) if active.staging_len >= part_size => {
                    active.in_flight.len() >= max_concurrency
                }
                _ => return Ok(()),
            };
            if need_slot {
                let WriterState::Uploading(active) = &mut self.state else {
                    unreachable!("checked Uploading above");
                };
                if let Err(err) = wait_for_slot(&mut active.in_flight, max_concurrency).await {
                    self.fail_uploading();
                    return Err(err);
                }
            }
            let WriterState::Uploading(active) = &mut self.state else {
                unreachable!("checked Uploading above");
            };
            let payload = take_exact_part(&mut active.staging, &mut active.staging_len, part_size);
            active.in_flight.push(active.upload.put_part(payload));
            // Poll once without blocking so lazy part futures start I/O right
            // away and synchronous completions/errors surface immediately.
            if let Err(err) = poll_once(&mut active.in_flight).await {
                self.fail_uploading();
                return Err(err);
            }
        }
    }
}

fn take_exact_part(
    staging: &mut Vec<Bytes>,
    staging_len: &mut usize,
    part_size: usize,
) -> PutPayload {
    debug_assert!(*staging_len >= part_size);
    let mut part = Vec::new();
    let mut remaining = part_size;
    let mut cursor = 0;
    while remaining > 0 {
        let chunk = &mut staging[cursor];
        if chunk.len() <= remaining {
            remaining -= chunk.len();
            part.push(std::mem::take(chunk));
            cursor += 1;
        } else {
            part.push(chunk.split_to(remaining));
            remaining = 0;
        }
    }
    if cursor == staging.len() {
        staging.clear();
    } else if cursor > 0 {
        staging.drain(..cursor);
    }
    *staging_len -= part_size;
    PutPayload::from_iter(part)
}

/// Polls every pending `UploadPart` once, swap-removing completed `Ok` futures.
/// Returns the first `Err` encountered after scanning ready entries.
fn poll_ready_parts(in_flight: &mut Vec<UploadPart>, cx: &mut Context<'_>) -> io::Result<()> {
    let mut idx = 0;
    while idx < in_flight.len() {
        match in_flight[idx].as_mut().poll(cx) {
            Poll::Pending => idx += 1,
            Poll::Ready(Ok(())) => {
                drop(in_flight.swap_remove(idx));
            }
            Poll::Ready(Err(err)) => {
                drop(in_flight.swap_remove(idx));
                return Err(to_io_error(err));
            }
        }
    }
    Ok(())
}

async fn poll_once(in_flight: &mut Vec<UploadPart>) -> io::Result<()> {
    poll_fn(|cx| Poll::Ready(poll_ready_parts(in_flight, cx))).await
}

async fn wait_for_slot(in_flight: &mut Vec<UploadPart>, max_concurrency: usize) -> io::Result<()> {
    poll_fn(|cx| {
        if let Err(err) = poll_ready_parts(in_flight, cx) {
            return Poll::Ready(Err(err));
        }
        if in_flight.len() < max_concurrency {
            Poll::Ready(Ok(()))
        } else {
            Poll::Pending
        }
    })
    .await
}

async fn drain_all(in_flight: &mut Vec<UploadPart>) -> io::Result<()> {
    poll_fn(|cx| {
        if let Err(err) = poll_ready_parts(in_flight, cx) {
            return Poll::Ready(Err(err));
        }
        if in_flight.is_empty() {
            Poll::Ready(Ok(()))
        } else {
            Poll::Pending
        }
    })
    .await
}

impl AsyncWriteSink for ObjectStoreWriter {
    fn write(&mut self, buf: Bytes) -> WriteFuture<'_, ()> {
        Box::pin(async move {
            self.check_open()?;
            if buf.is_empty() {
                return Ok(());
            }

            let part_size = self.part_size;
            let buf_len = buf.len();
            let start_multipart = match &mut self.state {
                WriterState::Buffering { chunks, len } => {
                    let Some(new_len) = len.checked_add(buf_len) else {
                        self.poisoned = true;
                        return Err(io::Error::new(
                            ErrorKind::InvalidInput,
                            "buffered upload length overflow",
                        ));
                    };
                    if new_len <= part_size {
                        chunks.push(buf);
                        *len = new_len;
                        return Ok(());
                    }
                    Some(buf)
                }
                WriterState::Uploading(active) => {
                    let Some(new_len) = active.staging_len.checked_add(buf_len) else {
                        self.fail_uploading();
                        return Err(io::Error::new(
                            ErrorKind::InvalidInput,
                            "staging upload length overflow",
                        ));
                    };
                    active.staging_len = new_len;
                    active.staging.push(buf);
                    None
                }
                _ => unreachable!("check_open verified active state"),
            };

            self.poisoned = true;
            if let Some(buf) = start_multipart {
                let opts = self.multipart_options();
                let upload = match self.store.put_multipart_opts(&self.location, opts).await {
                    Ok(upload) => upload,
                    Err(err) => {
                        self.state = WriterState::Failed { upload: None };
                        return Err(to_io_error(err));
                    }
                };
                let WriterState::Buffering { mut chunks, len } =
                    std::mem::replace(&mut self.state, WriterState::Failed { upload: None })
                else {
                    unreachable!("start_multipart only set for Buffering");
                };
                let staging_len = len + buf.len();
                chunks.push(buf);
                self.state = WriterState::Uploading(ActiveUpload {
                    upload,
                    staging: chunks,
                    staging_len,
                    in_flight: Vec::new(),
                });
            }

            self.emit_full_parts().await?;
            self.poisoned = false;
            Ok(())
        })
    }

    fn flush(&mut self) -> WriteFuture<'_, ()> {
        Box::pin(async move {
            self.check_open()?;
            let WriterState::Uploading(_) = &self.state else {
                return Ok(());
            };
            self.poisoned = true;
            let WriterState::Uploading(active) = &mut self.state else {
                unreachable!("checked Uploading above");
            };
            if let Err(err) = drain_all(&mut active.in_flight).await {
                self.fail_uploading();
                return Err(err);
            }
            self.poisoned = false;
            Ok(())
        })
    }

    fn complete(&mut self) -> WriteFuture<'_, ()> {
        Box::pin(async move {
            self.check_open()?;
            self.poisoned = true;

            if matches!(self.state, WriterState::Buffering { .. }) {
                let WriterState::Buffering { chunks, .. } =
                    std::mem::replace(&mut self.state, WriterState::Failed { upload: None })
                else {
                    unreachable!("checked Buffering above");
                };
                let payload = PutPayload::from_iter(chunks);
                let result = self
                    .store
                    .put_opts(&self.location, payload, self.put_options())
                    .await
                    .map_err(to_io_error)?;
                self.state = WriterState::Completed(result);
                self.poisoned = false;
                return Ok(());
            }

            let max_concurrency = self.max_concurrency;
            let need_final_slot = match &self.state {
                WriterState::Uploading(active) => {
                    active.staging_len > 0 && active.in_flight.len() >= max_concurrency
                }
                _ => unreachable!("check_open verified active state"),
            };
            if need_final_slot {
                let WriterState::Uploading(active) = &mut self.state else {
                    unreachable!("checked Uploading above");
                };
                if let Err(err) = wait_for_slot(&mut active.in_flight, max_concurrency).await {
                    self.fail_uploading();
                    return Err(err);
                }
            }

            let WriterState::Uploading(active) = &mut self.state else {
                unreachable!("checked Uploading above");
            };
            if active.staging_len > 0 {
                let payload = PutPayload::from_iter(std::mem::take(&mut active.staging));
                active.staging_len = 0;
                active.in_flight.push(active.upload.put_part(payload));
            }
            if let Err(err) = drain_all(&mut active.in_flight).await {
                self.fail_uploading();
                return Err(err);
            }
            match active.upload.complete().await {
                Ok(result) => {
                    self.state = WriterState::Completed(result);
                    self.poisoned = false;
                    Ok(())
                }
                Err(err) => {
                    self.fail_uploading();
                    Err(to_io_error(err))
                }
            }
        })
    }

    fn abort(&mut self) -> WriteFuture<'_, ()> {
        Box::pin(async move {
            match &self.state {
                WriterState::Aborted => {
                    self.poisoned = false;
                    return Ok(());
                }
                WriterState::Completed(_) if !self.poisoned => {
                    return Err(io::Error::other("object store upload already completed"));
                }
                WriterState::Buffering { .. } => {
                    self.state = WriterState::Aborted;
                    self.poisoned = false;
                    return Ok(());
                }
                WriterState::Uploading(_) => {
                    self.fail_uploading();
                }
                WriterState::Failed { .. } | WriterState::Completed(_) => {
                    self.poisoned = true;
                }
            }

            let WriterState::Failed { upload } = &mut self.state else {
                self.state = WriterState::Aborted;
                self.poisoned = false;
                return Ok(());
            };
            if let Some(active_upload) = upload.as_mut() {
                active_upload.abort().await.map_err(to_io_error)?;
            }
            self.state = WriterState::Aborted;
            self.poisoned = false;
            Ok(())
        })
    }
}
