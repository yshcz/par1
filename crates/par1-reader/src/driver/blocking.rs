//! Synchronous [`ReadAt`] driver: [`ParquetReader`],
//! [`ParquetFile::open`], [`ParquetFooter::open`], and
//! [`ParquetScan::into_reader`].

use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};
use par1_ir::IrBatch;
use par1_ir::schema::IrSchema;

use super::dispatch::SyncDispatcher;
use crate::file::{ParquetFile, ParquetFooter};
use crate::io::{IoBudget, IoHints, ReadAt};
use crate::metadata::MetadataLoader;
use crate::scan::{AdaptiveFeedback, ParquetScan, ScanMetrics, ScanOptions, ScanPoll};
use crate::settings::{FooterOptions, OpenOptions};

fn open_metadata_sync<R: ReadAt + ?Sized, T>(
    source: &R,
    file_size: Option<u64>,
    footer_size_hint: Option<u64>,
    hints: IoHints,
    build: impl FnOnce(u64, u64) -> MetadataLoader<T>,
) -> Result<T> {
    let file_size = match file_size {
        Some(size) => size,
        None => source.size()?,
    };
    let footer_size_hint = footer_size_hint.unwrap_or_else(|| hints.footer_prefetch());
    let mut loader = build(file_size, footer_size_hint);
    let mut dispatcher = SyncDispatcher::new(hints, IoBudget::default());
    loop {
        if let Some(meta) = loader.poll_metadata()? {
            return Ok(meta);
        }
        dispatcher.round(source, &mut loader)?;
    }
}

impl ParquetFooter {
    /// Opens `source` synchronously and parses only its Parquet footer without
    /// mapping a native [`IrSchema`] or loading page indexes. Fails on an I/O
    /// error or an invalid footer.
    ///
    /// The file's length is [`FooterOptions::file_size`], or else
    /// [`ReadAt::size`]; the first tail read is
    /// [`FooterOptions::footer_size_hint`] bytes, or else
    /// [`FooterOptions::io_hints`] (falling back to the source's
    /// [`ReadAt::hints`])'s [`IoHints::footer_prefetch`]. Reads go through an
    /// [`IoScheduler`](crate::IoScheduler) with those hints.
    ///
    /// Promote the returned footer into a [`ParquetFile`] with zero extra I/O
    /// via [`ParquetFile::from_footer`].
    pub fn open<R: ReadAt + ?Sized>(source: &R, options: FooterOptions) -> Result<Self> {
        let hints = options.io_hints().unwrap_or_else(|| source.hints());
        let file_size = options.file_size();
        let footer_size_hint = options.footer_size_hint();
        open_metadata_sync(source, file_size, footer_size_hint, hints, |size, hint| {
            MetadataLoader::for_footer(size, options.with_footer_size_hint(hint))
        })
    }
}

impl ParquetFile {
    /// Opens `source` synchronously: reads and parses its footer, and its page
    /// index if `options` ask for it. Fails on an I/O error or an invalid
    /// footer.
    ///
    /// The file's length is [`OpenOptions::file_size`], or else
    /// [`ReadAt::size`]; the first tail read is
    /// [`OpenOptions::footer_size_hint`] bytes, or else
    /// [`OpenOptions::io_hints`] (falling back to the source's
    /// [`ReadAt::hints`])'s [`IoHints::footer_prefetch`]. Reads go through an
    /// [`IoScheduler`](crate::IoScheduler) with those hints.
    ///
    /// Embedded `ARROW:schema` metadata is ignored. To apply a schema hint or
    /// requested output schema, call [`Self::with_schema_hint`],
    /// [`Self::with_hint_schema`], or [`Self::with_requested_schema`] on the
    /// result.
    pub fn open<R: ReadAt + ?Sized>(source: &R, options: OpenOptions) -> Result<Self> {
        let hints = options.io_hints().unwrap_or_else(|| source.hints());
        let file_size = options.file_size();
        let footer_size_hint = options.footer_size_hint();
        open_metadata_sync(source, file_size, footer_size_hint, hints, |size, hint| {
            MetadataLoader::new(size, options.with_footer_size_hint(hint))
        })
    }
}

impl ParquetScan {
    /// Attaches a synchronous [`ReadAt`] storage source to this scan,
    /// returning a [`ParquetReader`] that drives its I/O through
    /// [`IoScheduler`](crate::IoScheduler).
    ///
    /// Does not re-read the footer or rebuild the scan plan. If requests were
    /// already drained externally from this scan via
    /// [`Self::drain_requests`] and remain unanswered, the returned reader
    /// fails on its first read step rather than waiting indefinitely for
    /// responses it does not own.
    pub fn into_reader<R: ReadAt>(self, source: R) -> ParquetReader<R> {
        ParquetReader::from_scan(source, self)
    }
}

/// Synchronous Parquet reader yielding native [`IrBatch`] values from any
/// [`ReadAt`] source (`std::fs::File`, `bytes::Bytes`, `&R`, `Arc<R>`, or
/// `Box<R>`).
///
/// [`Self::open`] and [`Self::open_with`] open the footer with default
/// [`OpenOptions`] for a single scan. To customize [`OpenOptions`] (such as
/// [`FooterMode::Lazy`](crate::FooterMode::Lazy)), reuse a parsed footer
/// across scans, or read row groups in parallel across threads, open a
/// [`ParquetFile`] once and call `file.scan(options)?.into_reader(&source)`.
///
/// Each yielded [`IrBatch`] owns its column buffers and can be sliced or
/// retained independently. In streaming loops that process one batch at a
/// time, [`Self::next_batch_into`] (or [`Self::recycle_batch`]) recycles
/// uniquely owned buffers across iterations instead of reallocating.
///
/// # I/O and error handling
///
/// Range requests are coalesced and split through an
/// [`IoScheduler`](crate::IoScheduler) using [`ReadAt::hints`] (or
/// [`ScanOptions::with_io_hints`]) and dispatched via [`ReadAt::read_ranges`].
/// Failed prefetches are retried on demand if reached, and failed optional
/// pruning reads (Bloom filters or page indexes) are skipped. A failed
/// required data read returns the error and terminates the reader, after which
/// iteration yields `None`.
///
/// # Example
///
/// ```no_run
/// use std::fs::File;
///
/// use par1_reader::{Columns, ParquetReader, Result, ScanOptions, col};
///
/// # fn main() -> Result<()> {
/// let options = ScanOptions::new()
///     .with_columns(Columns::names(["id"]))
///     .with_filter(col("score").ge(90i64));
///
/// // Iterate owned batches directly.
/// for batch in ParquetReader::open_with(File::open("scores.parquet")?, options.clone())? {
///     let batch = batch?;
///     let _rows = batch.num_rows();
/// }
///
/// // Or reuse uniquely owned column buffers across batches.
/// let mut reader = ParquetReader::open_with(File::open("scores.parquet")?, options)?;
/// let mut slot = None;
/// while reader.next_batch_into(&mut slot)? {
///     let batch = slot.as_ref().expect("ready batch");
///     let _rows = batch.num_rows();
/// }
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct ParquetReader<R: ?Sized> {
    scan: ParquetScan,
    dispatcher: SyncDispatcher,
    attach_error: Option<ParquetError>,
    done: bool,
    source: R,
}

impl<R: ReadAt + ?Sized> ParquetReader<R> {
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

impl<R: ReadAt> ParquetReader<R> {
    /// Opens `source` and reads every column of every row with default
    /// options.
    pub fn open(source: R) -> Result<Self> {
        Self::open_with(source, ScanOptions::default())
    }

    /// Opens `source` with default [`OpenOptions`] and configures the scan
    /// with `options`.
    ///
    /// If `options` sets [`ScanOptions::with_io_hints`], those hints also
    /// govern opening the footer. For custom [`OpenOptions`] (or to reuse
    /// opened metadata across scans), call [`ParquetFile::open`] followed by
    /// [`ParquetFile::scan`] and [`ParquetScan::into_reader`].
    pub fn open_with(source: R, options: ScanOptions) -> Result<Self> {
        let mut open_options = OpenOptions::default();
        if let Some(hints) = options.io_hints() {
            open_options = open_options.with_io_hints(hints);
        }
        let file = ParquetFile::open(&source, open_options)?;
        Ok(ParquetScan::try_new(file, options)?.into_reader(source))
    }

    fn from_scan(source: R, mut scan: ParquetScan) -> Self {
        let source_hints = source.hints();
        scan.set_default_io_hints(source_hints);
        let exec = scan.exec_settings();
        let hints = exec.io_hints.unwrap_or(source_hints);
        let budget = IoBudget::new().with_max_buffered_bytes(exec.prefetch_bytes);
        let attach_error = scan.has_external_in_flight_requests().then(|| {
            ParquetError::invalid_input(
                "Cannot attach a ParquetReader to a ParquetScan with unanswered drained \
                 I/O requests; complete, decline, or fail them before calling into_reader",
            )
        });
        Self {
            scan,
            dispatcher: SyncDispatcher::new(hints, budget),
            attach_error,
            done: false,
            source,
        }
    }

    /// The source.
    pub fn into_inner(self) -> R {
        self.source
    }

    /// Recycles any uniquely owned allocations in `*slot` into the reader's
    /// internal buffer pool and decodes the next batch into `*slot`.
    ///
    /// Returns `Ok(true)` when `*slot` holds the next batch, or `Ok(false)` at
    /// end-of-stream (or after a prior error), leaving `*slot` empty.
    pub fn next_batch_into(&mut self, slot: &mut Option<IrBatch>) -> Result<bool> {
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
                    if let Err(err) = self.dispatcher.round(&self.source, &mut self.scan) {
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

    fn step(&mut self) -> Result<Option<IrBatch>> {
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
                ScanPoll::NeedIo => self.dispatcher.round(&self.source, &mut self.scan)?,
                ScanPoll::Finished => return Ok(None),
            }
        }
    }
}

impl<R: ReadAt> Iterator for ParquetReader<R> {
    type Item = Result<IrBatch>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        let next = self.step().transpose();
        if !matches!(next, Some(Ok(_))) {
            self.done = true;
        }
        next
    }
}
