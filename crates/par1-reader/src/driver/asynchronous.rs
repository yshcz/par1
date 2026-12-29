//! Asynchronous [`AsyncReadAt`] driver: [`AsyncParquetReader`],
//! [`ParquetFile::open_async`], [`ParquetFooter::open_async`], and
//! [`ParquetScan::into_async_reader`].

use std::sync::Arc;

use bytes::Bytes;
use par1_format::errors::{ParquetError, Result};
use par1_format::metadata::FOOTER_TAIL_LEN;
use par1_ir::IrBatch;
use par1_ir::schema::IrSchema;

use super::dispatch::AsyncDispatcher;
use crate::file::{ParquetFile, ParquetFooter};
use crate::io::{AsyncReadAt, IoBudget, IoHints};
use crate::metadata::MetadataLoader;
use crate::scan::{AdaptiveFeedback, ParquetScan, ScanMetrics, ScanOptions, ScanPoll};
use crate::settings::{FooterOptions, OpenOptions};

async fn open_metadata_async<R: AsyncReadAt + ?Sized, O, T>(
    source: &R,
    file_size: Option<u64>,
    footer_size_hint: Option<u64>,
    hints: IoHints,
    options: O,
    build_new: fn(u64, O, u64) -> MetadataLoader<T>,
    build_from_suffix: fn(u64, Bytes, O, u64) -> Result<MetadataLoader<T>>,
) -> Result<T> {
    let footer_size_hint = footer_size_hint.unwrap_or_else(|| hints.footer_prefetch());
    let suffix_len = footer_size_hint.max(FOOTER_TAIL_LEN as u64);
    let mut loader = if let Some(file_size) = file_size {
        build_new(file_size, options, footer_size_hint)
    } else if let Some(suffix) = source.read_suffix(suffix_len) {
        let (file_size, tail) = suffix.await?;
        build_from_suffix(file_size, tail, options, footer_size_hint)?
    } else {
        let file_size = source.size().await?;
        build_new(file_size, options, footer_size_hint)
    };
    let mut dispatcher = AsyncDispatcher::new(hints, IoBudget::default());
    loop {
        if let Some(meta) = loader.poll_metadata()? {
            return Ok(meta);
        }
        dispatcher.round(source, &mut loader).await?;
    }
}

impl ParquetFooter {
    /// Opens `source` asynchronously and parses only its Parquet footer without
    /// mapping a native [`IrSchema`] or loading page indexes. Fails on an I/O
    /// error or an invalid footer.
    ///
    /// When [`FooterOptions::file_size`] is unset and
    /// [`AsyncReadAt::read_suffix`] is supported, the file length and initial
    /// tail are fetched in a single suffix request; otherwise
    /// [`AsyncReadAt::size`] is awaited first. Any follow-up read for the
    /// remainder of a large footer runs through an
    /// [`IoScheduler`](crate::IoScheduler) with [`FooterOptions::io_hints`]
    /// (falling back to the source's [`AsyncReadAt::hints`]).
    ///
    /// Promote the returned footer into a [`ParquetFile`] with zero extra I/O
    /// via [`ParquetFile::from_footer`].
    pub async fn open_async<R: AsyncReadAt + ?Sized>(
        source: &R,
        options: FooterOptions,
    ) -> Result<Self> {
        let hints = options.io_hints().unwrap_or_else(|| source.hints());
        let file_size = options.file_size();
        let footer_size_hint = options.footer_size_hint();
        open_metadata_async(
            source,
            file_size,
            footer_size_hint,
            hints,
            options,
            |size, opts, hint| MetadataLoader::for_footer(size, opts.with_footer_size_hint(hint)),
            |size, tail, opts, hint| {
                MetadataLoader::for_footer_from_suffix(size, tail, opts.with_footer_size_hint(hint))
            },
        )
        .await
    }
}

impl ParquetFile {
    /// Opens `source` asynchronously: reads and parses its footer, and its
    /// page index if `options` ask for it. Fails on an I/O error or an invalid
    /// footer.
    ///
    /// When [`OpenOptions::file_size`] is unset and
    /// [`AsyncReadAt::read_suffix`] is supported, the file length and initial
    /// tail are fetched in a single suffix request; otherwise
    /// [`AsyncReadAt::size`] is awaited first. Follow-up reads (remainder of a
    /// large footer or out-of-tail page indexes) run through an
    /// [`IoScheduler`](crate::IoScheduler) with [`OpenOptions::io_hints`]
    /// (falling back to the source's [`AsyncReadAt::hints`]).
    ///
    /// Embedded `ARROW:schema` metadata is ignored. To apply a schema hint or
    /// requested output schema, call [`Self::with_schema_hint`],
    /// [`Self::with_hint_schema`], or [`Self::with_requested_schema`] on the
    /// result.
    pub async fn open_async<R: AsyncReadAt + ?Sized>(
        source: &R,
        options: OpenOptions,
    ) -> Result<Self> {
        let hints = options.io_hints().unwrap_or_else(|| source.hints());
        let file_size = options.file_size();
        let footer_size_hint = options.footer_size_hint();
        open_metadata_async(
            source,
            file_size,
            footer_size_hint,
            hints,
            options,
            |size, opts, hint| MetadataLoader::new(size, opts.with_footer_size_hint(hint)),
            |size, tail, opts, hint| {
                MetadataLoader::from_suffix(size, tail, opts.with_footer_size_hint(hint))
            },
        )
        .await
    }
}

impl ParquetScan {
    /// Attaches an asynchronous [`AsyncReadAt`] storage source to this scan,
    /// returning an [`AsyncParquetReader`] that drives its I/O through
    /// [`IoScheduler`](crate::IoScheduler).
    ///
    /// Synchronous and zero-I/O: does not re-read the footer or rebuild the
    /// scan plan. If requests were already drained externally from this scan
    /// via [`Self::drain_requests`] and remain unanswered, the returned reader
    /// fails on its first read step rather than waiting indefinitely for
    /// responses it does not own.
    pub fn into_async_reader<R: AsyncReadAt>(self, source: R) -> AsyncParquetReader<R> {
        AsyncParquetReader::from_scan(source, self)
    }
}

/// Asynchronous Parquet reader yielding native [`IrBatch`] values from any
/// [`AsyncReadAt`] source (such as `par1-object-store`, [`Arc<R>`], or
/// [`Box<R>`]).
///
/// Runtime-agnostic counterpart to [`ParquetReader`](crate::ParquetReader).
/// [`Self::open`] and [`Self::open_with`] open the footer with default
/// [`OpenOptions`] for a single scan. To customize [`OpenOptions`] (such as
/// [`FooterMode::Lazy`](crate::FooterMode::Lazy)), reuse a parsed footer
/// across scans, or read row groups concurrently across tasks, open a
/// [`ParquetFile`] via [`ParquetFile::open_async`] and call
/// `file.scan(options)?.into_async_reader(source)`.
///
/// Each yielded [`IrBatch`] owns its column buffers. Call [`Self::next_batch`]
/// for owned batches, or [`Self::next_batch_into`] / [`Self::recycle_batch`]
/// to reuse uniquely owned column buffers across iterations.
///
/// # I/O, cancellation, and error handling
///
/// Range requests are coalesced, split, budgeted, and pipelined across
/// concurrent [`AsyncReadAt::read_ranges`] futures through an
/// [`IoScheduler`](crate::IoScheduler) using [`AsyncReadAt::hints`] (or
/// [`ScanOptions::with_io_hints`]).
///
/// [`Self::next_batch`] and [`Self::next_batch_into`] are cancellation-safe:
/// active fetch futures live inside the reader rather than on the future's
/// stack frame, so dropping a pending call (for example inside a `select!`)
/// keeps in-flight reads intact for the next call. Failed prefetches are
/// retried on demand if reached, and failed optional pruning reads (Bloom
/// filters or page indexes) are skipped; a failed required data read returns
/// the error and ends the reader (subsequent calls return `Ok(None)`).
///
/// # Example
///
/// ```no_run
/// # async fn example(source: Box<dyn par1_reader::AsyncReadAt>) -> par1_reader::Result<()> {
/// use par1_reader::{AsyncParquetReader, Columns, ScanOptions, col};
///
/// let options = ScanOptions::new()
///     .with_columns(Columns::names(["id"]))
///     .with_filter(col("score").ge(90i64));
/// let mut reader = AsyncParquetReader::open_with(source, options).await?;
/// while let Some(batch) = reader.next_batch().await? {
///     let _rows = batch.num_rows();
/// }
/// # Ok(())
/// # }
/// # let _ = example;
/// ```
#[derive(Debug)]
pub struct AsyncParquetReader<R: ?Sized> {
    scan: ParquetScan,
    dispatcher: AsyncDispatcher,
    attach_error: Option<ParquetError>,
    done: bool,
    source: R,
}

impl<R: AsyncReadAt + ?Sized> AsyncParquetReader<R> {
    /// The projected output schema of the batches yielded by this reader.
    pub fn schema(&self) -> &Arc<IrSchema> {
        self.scan.schema()
    }

    /// The opened Parquet file being read.
    pub fn file(&self) -> &ParquetFile {
        self.scan.file()
    }

    /// The counters of the scan so far.
    pub fn metrics(&self) -> ScanMetrics {
        self.scan.metrics()
    }

    /// Runtime adaptive feedback gathered so far across completed row groups.
    pub fn adaptive_feedback(&self) -> &AdaptiveFeedback {
        self.scan.adaptive_feedback()
    }
}

impl<R: AsyncReadAt> AsyncParquetReader<R> {
    /// Opens `source` asynchronously and reads every column of every row with
    /// default options.
    pub async fn open(source: R) -> Result<Self> {
        Self::open_with(source, ScanOptions::default()).await
    }

    /// Opens `source` asynchronously with default [`OpenOptions`] and
    /// configures the scan with `options`.
    ///
    /// If `options` sets [`ScanOptions::with_io_hints`], those hints also
    /// govern opening the footer. For custom [`OpenOptions`] (or to reuse
    /// opened metadata across scans), call [`ParquetFile::open_async`]
    /// followed by [`ParquetFile::scan`] and [`ParquetScan::into_async_reader`].
    pub async fn open_with(source: R, options: ScanOptions) -> Result<Self> {
        let mut open_options = OpenOptions::default();
        if let Some(hints) = options.io_hints() {
            open_options = open_options.with_io_hints(hints);
        }
        let file = ParquetFile::open_async(&source, open_options).await?;
        Ok(ParquetScan::try_new(file, options)?.into_async_reader(source))
    }

    fn from_scan(source: R, mut scan: ParquetScan) -> Self {
        let source_hints = source.hints();
        scan.set_default_io_hints(source_hints);
        let exec = scan.exec_settings();
        let hints = exec.io_hints.unwrap_or(source_hints);
        let budget = IoBudget::new().with_max_buffered_bytes(exec.prefetch_bytes);
        let attach_error = scan.has_external_in_flight_requests().then(|| {
            ParquetError::invalid_input(
                "Cannot attach an AsyncParquetReader to a ParquetScan with unanswered drained \
                 I/O requests; complete, decline, or fail them before calling into_async_reader",
            )
        });
        Self {
            scan,
            dispatcher: AsyncDispatcher::new(hints, budget),
            attach_error,
            done: false,
            source,
        }
    }

    /// The source.
    pub fn into_inner(self) -> R {
        self.source
    }

    /// Reads and returns the next batch, or `Ok(None)` once the scan has
    /// finished (or after a prior error).
    ///
    /// Cancellation-safe: dropping the returned future while pending preserves
    /// all in-flight fetches inside this reader.
    pub async fn next_batch(&mut self) -> Result<Option<IrBatch>> {
        if self.done {
            return Ok(None);
        }
        let result = self.step().await;
        if !matches!(result, Ok(Some(_))) {
            self.done = true;
        }
        result
    }

    /// Recycles any uniquely owned allocations in `*slot` into the reader's
    /// internal buffer pool and asynchronously decodes the next batch into
    /// `*slot`.
    ///
    /// Returns `Ok(true)` when `*slot` holds the next batch, or `Ok(false)` at
    /// end-of-stream (or after a prior error), leaving `*slot` empty.
    ///
    /// Cancellation-safe: the previous batch is recycled on the first poll and
    /// dropping the returned future while pending preserves all in-flight
    /// fetches inside this reader.
    pub async fn next_batch_into(&mut self, slot: &mut Option<IrBatch>) -> Result<bool> {
        if self.done {
            slot.take();
            return Ok(false);
        }
        if let Some(err) = self.attach_error.take() {
            self.done = true;
            *slot = None;
            self.scan.clear_pool();
            return Err(err);
        }
        let result = loop {
            match self.scan.poll_batch_into(slot) {
                Ok(ScanPoll::Ready(())) => {
                    self.dispatcher.progressed();
                    break Ok(true);
                }
                Ok(ScanPoll::RowGroupSkipped { .. }) => self.dispatcher.progressed(),
                Ok(ScanPoll::NeedIo) => {
                    if let Err(err) = self.dispatcher.round(&self.source, &mut self.scan).await {
                        break Err(err);
                    }
                }
                Ok(ScanPoll::Finished) => break Ok(false),
                Err(err) => break Err(err),
            }
        };
        if !matches!(result, Ok(true)) {
            self.done = true;
            *slot = None;
            self.scan.clear_pool();
        }
        result
    }

    /// Returns a previously decoded batch to this reader's internal buffer pool
    /// for reuse by subsequent reads. Has no effect once iteration has ended.
    pub fn recycle_batch(&mut self, batch: IrBatch) {
        if !self.done {
            self.scan.recycle_batch(batch);
        }
    }

    async fn step(&mut self) -> Result<Option<IrBatch>> {
        if let Some(err) = self.attach_error.take() {
            return Err(err);
        }
        loop {
            match self.scan.poll_batch()? {
                ScanPoll::Ready(batch) => {
                    self.dispatcher.progressed();
                    return Ok(Some(batch));
                }
                ScanPoll::RowGroupSkipped { .. } => self.dispatcher.progressed(),
                ScanPoll::NeedIo => {
                    self.dispatcher.round(&self.source, &mut self.scan).await?;
                }
                ScanPoll::Finished => return Ok(None),
            }
        }
    }
}
