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
use par1_io::{AsyncWriteSink, WriteFuture};

use crate::error::to_io_error;

/// Default byte size for each non-final multipart upload part (10 MiB).
///
/// Matches `object_store`'s buffered writer default and stays above the 5 MiB
/// minimum required by S3-compatible stores. Objects up to this size are
/// uploaded with a single [`ObjectStore::put_opts`] request on completion.
pub const DEFAULT_PART_SIZE: usize = 10 * 1024 * 1024;

/// Default maximum number of multipart parts uploaded concurrently.
pub const DEFAULT_MAX_CONCURRENCY: usize = 8;

/// Asynchronous byte sink for writing a single object to an
/// [`object_store::ObjectStore`].
///
/// Create a writer for each output path and pass it to
/// `par1_writer::AsyncParquetWriter`. Construction performs no I/O.
/// Use `finish_into_inner` to retrieve the sink and inspect [`Self::put_result`]
/// for the published ETag or version.
///
/// # Example
///
/// ```no_run
/// # async fn example(
/// #     store: std::sync::Arc<dyn object_store::ObjectStore>,
/// #     batch: par1_ir::IrBatch,
/// # ) -> Result<Option<String>, Box<dyn std::error::Error>> {
/// use std::sync::Arc;
/// use par1_object_store::object_store::path::Path;
/// use par1_object_store::ObjectStoreWriter;
/// use par1_writer::AsyncParquetWriter;
///
/// let sink = ObjectStoreWriter::new(store, Path::from("events/part-000.parquet"))
///     .with_part_size(8 * 1024 * 1024)
///     .with_max_concurrency(4);
/// let mut writer = AsyncParquetWriter::try_new(sink, Arc::clone(batch.schema_arc()))?;
/// if let Err(err) = writer.write(&batch).await {
///     let _ = writer.abort().await;
///     return Err(err.into());
/// }
/// let (_, sink) = writer.finish_into_inner().await?;
/// let etag = sink.put_result().and_then(|r| r.e_tag.clone());
/// # Ok(etag)
/// # }
/// # let _ = example;
/// ```
///
/// # Upload behavior
///
/// Objects whose total length is at most `part_size` stay buffered in memory
/// and are published with a single [`ObjectStore::put_opts`] call on
/// [`AsyncWriteSink::complete`], avoiding multipart initiation and completion
/// round trips. Once buffered bytes exceed `part_size`, the writer initiates a
/// multipart upload via [`ObjectStore::put_multipart_opts`] and dispatches
/// parts through [`MultipartUpload::put_part`].
///
/// Most object stores require every non-final part to be at least 5 MiB, and
/// some (such as Cloudflare R2) require all non-final parts to share the exact
/// same byte length. `part_size` defaults to [`DEFAULT_PART_SIZE`] (10 MiB),
/// every non-final part is cut to exact length `part_size`, and
/// [`AsyncWriteSink::flush`] only awaits in-flight part uploads without
/// emitting a short non-final part.
///
/// Caller [`Bytes`] chunks are staged without copying into a new buffer and
/// split only at `part_size` boundaries, so each backing allocation remains
/// alive until its part upload finishes. Up to `max_concurrency` (default
/// [`DEFAULT_MAX_CONCURRENCY`]) part uploads are polled concurrently inside
/// [`AsyncWriteSink::write`], [`AsyncWriteSink::flush`], and
/// [`AsyncWriteSink::complete`] without spawning background tasks.
///
/// Because [`PutMultipartOptions`] does not support conditional `PutMode`,
/// `ObjectStoreWriter` exposes only the options common to
/// [`ObjectStore::put_opts`] and [`ObjectStore::put_multipart_opts`]
/// (`attributes`, `tags`, `extensions`) and always overwrites existing objects.
///
/// # Completion, errors, and cancellation
///
/// [`AsyncWriteSink::complete`] uploads any trailing partial part, awaits all
/// in-flight parts before calling [`MultipartUpload::complete`], and stores
/// the resulting [`PutResult`] for [`Self::put_result`]. Once completion
/// succeeds, subsequent [`AsyncWriteSink::write`], [`AsyncWriteSink::flush`],
/// [`AsyncWriteSink::complete`], and [`AsyncWriteSink::abort`] calls return an
/// error.
///
/// If any upload operation returns an error, or if a pending
/// [`AsyncWriteSink::write`], [`AsyncWriteSink::flush`], or
/// [`AsyncWriteSink::complete`] future is dropped before resolving (for example
/// on timeout or `select!`), the writer enters a failed state: later writes,
/// flushes, and completions return an error without publishing partial data.
///
/// After a failed or cancelled sink operation, call [`AsyncWriteSink::abort`]
/// to discard staged parts. Failed abort calls may be retried. Once an abort
/// succeeds, subsequent aborts are no-ops and the sink rejects writes and
/// completion.
///
/// With `AsyncParquetWriter`, `abort` requires ownership of the writer. The
/// `finish` and `finish_into_inner` futures consume the writer and attempt
/// cleanup on error, so dropping either future mid-flight can leave an
/// incomplete multipart upload behind. Constructing the writer over `&mut sink`
/// preserves access to the sink for explicit cleanup; bucket lifecycle rules
/// remain necessary to reclaim incomplete uploads after a process crash.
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

struct InFlightPart {
    fut: UploadPart,
    bytes: usize,
}

struct ActiveUpload {
    upload: Box<dyn MultipartUpload>,
    staging: Vec<Bytes>,
    staging_len: usize,
    in_flight: Vec<InFlightPart>,
    in_flight_len: usize,
}

impl ActiveUpload {
    fn push_part(&mut self, payload: PutPayload) {
        let bytes = payload.content_length();
        let fut = self.upload.put_part(payload);
        self.in_flight.push(InFlightPart { fut, bytes });
        self.in_flight_len = self.in_flight_len.saturating_add(bytes);
    }

    /// Polls every pending `UploadPart` once, swap-removing ready entries and
    /// subtracting their byte lengths from `in_flight_len`. Returns the first
    /// `Err` encountered.
    fn poll_ready_parts(&mut self, cx: &mut Context<'_>) -> io::Result<()> {
        let mut idx = 0;
        while idx < self.in_flight.len() {
            match self.in_flight[idx].fut.as_mut().poll(cx) {
                Poll::Pending => idx += 1,
                Poll::Ready(res) => {
                    let part = self.in_flight.swap_remove(idx);
                    self.in_flight_len = self.in_flight_len.saturating_sub(part.bytes);
                    drop(part);
                    if let Err(err) = res {
                        return Err(to_io_error(err));
                    }
                }
            }
        }
        if self.in_flight.is_empty() {
            debug_assert_eq!(self.in_flight_len, 0);
        }
        Ok(())
    }

    async fn poll_once(&mut self) -> io::Result<()> {
        poll_fn(|cx| Poll::Ready(self.poll_ready_parts(cx))).await
    }

    async fn wait_for_slot(&mut self, max_concurrency: usize) -> io::Result<()> {
        poll_fn(|cx| {
            if let Err(err) = self.poll_ready_parts(cx) {
                return Poll::Ready(Err(err));
            }
            if self.in_flight.len() < max_concurrency {
                Poll::Ready(Ok(()))
            } else {
                Poll::Pending
            }
        })
        .await
    }

    async fn drain_all(&mut self) -> io::Result<()> {
        poll_fn(|cx| {
            if let Err(err) = self.poll_ready_parts(cx) {
                return Poll::Ready(Err(err));
            }
            if self.in_flight.is_empty() {
                Poll::Ready(Ok(()))
            } else {
                Poll::Pending
            }
        })
        .await
    }

    async fn emit_full_parts(
        &mut self,
        part_size: usize,
        max_concurrency: usize,
    ) -> io::Result<()> {
        while self.staging_len >= part_size {
            if self.in_flight.len() >= max_concurrency {
                self.wait_for_slot(max_concurrency).await?;
            }
            let payload = take_exact_part(&mut self.staging, &mut self.staging_len, part_size);
            self.push_part(payload);
            // Poll once without blocking so lazy part futures start I/O right
            // away and synchronous completions/errors surface immediately.
            self.poll_once().await?;
        }
        Ok(())
    }

    async fn finish_parts(&mut self, max_concurrency: usize) -> io::Result<()> {
        if self.staging_len > 0 && self.in_flight.len() >= max_concurrency {
            self.wait_for_slot(max_concurrency).await?;
        }
        if self.staging_len > 0 {
            let payload = PutPayload::from_iter(std::mem::take(&mut self.staging));
            self.staging_len = 0;
            self.push_part(payload);
        }
        self.drain_all().await?;
        debug_assert_eq!(self.staging_len, 0);
        debug_assert!(self.staging.is_empty());
        debug_assert_eq!(self.in_flight_len, 0);
        debug_assert!(self.in_flight.is_empty());
        Ok(())
    }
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
    /// threshold for switching from single-request [`ObjectStore::put_opts`] to
    /// multipart upload. Must be `>= 1` (zero yields [`ErrorKind::InvalidInput`]
    /// on the first I/O call).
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

    /// Sets store-specific [`Extensions`] forwarded to [`ObjectStore::put_opts`]
    /// and [`ObjectStore::put_multipart_opts`].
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

    /// Returns the number of payload bytes currently held in memory by this
    /// writer across buffered chunks, multipart staging, and in-flight part
    /// uploads.
    ///
    /// Returns `0` once the upload has completed, failed, or been aborted. If a
    /// write future was dropped mid-`.await`, any staged or in-flight buffers
    /// still retained inside the writer remain counted until
    /// [`AsyncWriteSink::abort`] or drop releases them.
    pub fn buffered_bytes(&self) -> usize {
        match &self.state {
            WriterState::Buffering { len, .. } => *len,
            WriterState::Uploading(active) => {
                active.staging_len.saturating_add(active.in_flight_len)
            }
            WriterState::Failed { .. } | WriterState::Completed(_) | WriterState::Aborted => 0,
        }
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
        if let WriterState::Uploading(mut active) = prev {
            // Drop pending `UploadPart` futures before storing `upload` so a
            // follow-up `abort()` only awaits server-side cleanup.
            active.in_flight.clear();
            active.in_flight_len = 0;
            drop(active.staging);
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
        let WriterState::Uploading(active) = &mut self.state else {
            return Ok(());
        };
        if let Err(err) = active.emit_full_parts(part_size, max_concurrency).await {
            self.fail_uploading();
            return Err(err);
        }
        Ok(())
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
                    in_flight_len: 0,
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
            if let Err(err) = active.drain_all().await {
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
            let WriterState::Uploading(active) = &mut self.state else {
                unreachable!("check_open verified active state");
            };
            if let Err(err) = active.finish_parts(max_concurrency).await {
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
