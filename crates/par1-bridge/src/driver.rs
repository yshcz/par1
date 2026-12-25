//! Reading a Parquet file through a host runtime's storage API.
//!
//! The host supplies a file size and a way to read byte ranges. Each call
//! to `poll_step` advances the reader until it needs bytes or has a result.
//! The driver groups nearby reads and splits large ones according to the
//! storage hints. The host decides when and where to issue each read.
//!
//! [`MetadataDriver`] reads the footer and returns a [`ParquetFile`].
//! The binding can inspect its schema and start several scans from the same
//! file. Each [`ScanDriver`] produces batches until [`ScanStep::Finished`].
//!
//! # Serving range requests
//!
//! Each [`FetchRequest`] carries an ID, offset, and length. The host reports
//! the requested bytes or an I/O error with the same ID. Reads can complete
//! out of order. If `NeedFetches` is empty, earlier reads are still in flight.
//! The host then waits for at least one read to complete before polling again.
//!
//! This example handles one request at a time. The host supplies `read_range`
//! for storage access and `on_batch` for consuming decoded batches.
//!
//! ```no_run
//! # use bytes::Bytes;
//! use par1_bridge::driver::{
//!     MetadataDriver, ScanDriver, MetadataStep, ScanStep,
//! };
//! use par1_bridge::io::IoHints;
//! use par1_bridge::reader::{OpenOptions, ScanOptions};
//!
//! # fn example(
//! #     file_size: u64,
//! #     mut read_range: impl FnMut(u64, u64) -> std::io::Result<Bytes>,
//! #     mut on_batch: impl FnMut(par1_bridge::ir::IrBatch) -> par1_bridge::Result<()>,
//! # ) -> par1_bridge::Result<()> {
//! let hints = IoHints::REMOTE;
//! let mut meta = MetadataDriver::new(file_size, OpenOptions::default(), hints);
//! let file = loop {
//!     match meta.poll_step()? {
//!         MetadataStep::Ready(file) => break file,
//!         MetadataStep::NeedFetches(fetches) => {
//!             for fetch in fetches {
//!                 match read_range(fetch.offset, fetch.length) {
//!                     Ok(bytes) => meta.complete_fetch(fetch.id, bytes)?,
//!                     Err(err) => meta.fail_fetch(fetch.id, err)?,
//!                 }
//!             }
//!         }
//!     }
//! };
//!
//! let mut scan = ScanDriver::from_file(&file, ScanOptions::new(), hints)?;
//! loop {
//!     match scan.poll_step()? {
//!         ScanStep::Batch(batch) => on_batch(batch)?,
//!         ScanStep::NeedFetches(fetches) => {
//!             for fetch in fetches {
//!                 match read_range(fetch.offset, fetch.length) {
//!                     Ok(bytes) => scan.complete_fetch(fetch.id, bytes)?,
//!                     Err(err) => scan.fail_fetch(fetch.id, err)?,
//!                 }
//!             }
//!         }
//!         ScanStep::Finished => break,
//!     }
//! }
//! # Ok(())
//! # }
//! ```

use std::io;
use std::ops::Range;
use std::sync::Arc;

use bytes::Bytes;
use par1_format::errors::{ParquetError, Result};
use par1_io::IoHints;
use par1_ir::IrBatch;
use par1_ir::schema::IrSchema;
pub use par1_reader::FetchId;
use par1_reader::{
    FooterOptions, IoBudget, IoFetch, IoIntent, IoRequest, IoScheduler, MetadataLoader,
    OpenOptions, ParquetFile, ParquetFooter, ParquetScan, RequestId, ScanMetrics, ScanOptions,
    ScanPoll,
};

/// A byte range that the host reads on behalf of a driver.
///
/// The scheduler may combine several requests into one fetch or split a
/// large request across several fetches. The host reports each result to
/// the driver that issued it, using the fetch ID even when reads finish
/// out of order. A successful read supplies exactly [`length`](Self::length)
/// bytes starting at [`offset`](Self::offset).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct FetchRequest {
    /// The ID that connects this read to its completion or failure.
    pub id: FetchId,
    /// Inclusive starting byte offset in the file.
    pub offset: u64,
    /// Exact number of bytes to read starting at [`Self::offset`].
    pub length: u64,
    /// Scheduling priority (lower values are needed sooner).
    pub priority: u64,
}

impl FetchRequest {
    fn from_io_fetch(fetch: IoFetch) -> Self {
        let length = fetch.range.end.saturating_sub(fetch.range.start);
        Self {
            id: fetch.id,
            offset: fetch.range.start,
            length,
            priority: fetch.priority,
        }
    }

    /// Returns the half-open byte range `offset..offset.saturating_add(length)`.
    #[inline]
    #[must_use]
    pub const fn range(&self) -> Range<u64> {
        self.offset..self.offset.saturating_add(self.length)
    }
}

/// The next action or result while opening a file.
///
/// [`MetadataDriver::poll_step`] requests byte ranges until it can
/// return [`Self::Ready`]. The result is a [`ParquetFile`] by default or
/// a [`ParquetFooter`] for a footer-only read.
#[derive(Debug)]
pub enum MetadataStep<T = ParquetFile> {
    /// New ranges for the host to read. The host reports each result through
    /// [`MetadataDriver::complete_fetch`] or [`MetadataDriver::fail_fetch`].
    ///
    /// The list can be empty only while earlier reads are in flight. In that
    /// case the host waits for at least one result before polling again.
    NeedFetches(Vec<FetchRequest>),
    /// The file or footer is ready. This completes metadata loading.
    Ready(T),
}

/// The next action or result while reading a sequence of batches.
///
/// [`ScanDriver::poll_step`] can yield several batches between
/// storage requests. Each [`Self::Batch`] contains part of the result.
/// The host continues polling until [`Self::Finished`] or an error.
#[derive(Debug)]
pub enum ScanStep {
    /// New ranges for the host to read. The host reports each result through
    /// [`ScanDriver::complete_fetch`] or [`ScanDriver::fail_fetch`].
    ///
    /// The list can be empty only while earlier reads are in flight. In that
    /// case the host waits for at least one result before polling again.
    NeedFetches(Vec<FetchRequest>),
    /// The next decoded columnar batch.
    Batch(IrBatch),
    /// The scan has ended and will produce no more batches.
    Finished,
}

/// Routes requests from a metadata loader or scan through [`IoScheduler`].
///
/// The scheduler maps host fetch IDs back to the reader's request IDs.
/// Each driver retains its own queues across polls so a completion can
/// satisfy requests from earlier steps.
#[derive(Debug)]
struct SchedulerBridge {
    scheduler: IoScheduler,
    requests: Vec<IoRequest>,
    fetches: Vec<IoFetch>,
    completed: Vec<(RequestId, Bytes)>,
    declined: Vec<RequestId>,
    failed: Vec<(RequestId, IoIntent)>,
    idle_rounds: u32,
}

impl SchedulerBridge {
    fn new(hints: IoHints, budget: IoBudget) -> Self {
        Self {
            scheduler: IoScheduler::new(hints, budget),
            requests: Vec::new(),
            fetches: Vec::new(),
            completed: Vec::new(),
            declined: Vec::new(),
            failed: Vec::new(),
            idle_rounds: 0,
        }
    }

    fn progressed(&mut self) {
        self.idle_rounds = 0;
    }

    fn in_flight_count(&self) -> usize {
        self.scheduler.in_flight_count()
    }

    /// Drains pending requests into the scheduler, plans the next fetches,
    /// forwards any declined prefetches, and guards against infinite idle loops.
    ///
    /// Returns `Ok(Some(fetches))` when the caller must wait for I/O (either
    /// newly emitted `fetches` or already in-flight fetches), or `Ok(None)`
    /// once when all pending work was declined so the decoder can re-poll and
    /// promote required requests.
    fn step_io<D>(
        &mut self,
        decoder: &mut D,
        buffered_bytes: u64,
        drain: impl FnOnce(&mut D, &mut Vec<IoRequest>),
        mut on_decline: impl FnMut(&mut D, RequestId) -> Result<()>,
    ) -> Result<Option<Vec<FetchRequest>>> {
        self.requests.clear();
        drain(decoder, &mut self.requests);
        self.scheduler.enqueue(self.requests.drain(..))?;

        self.fetches.clear();
        self.scheduler
            .next_fetches(buffered_bytes, &mut self.fetches);
        self.declined.clear();
        self.scheduler.drain_declined(&mut self.declined);

        let mut decline_err = None;
        for id in self.declined.drain(..) {
            if let Err(err) = on_decline(decoder, id) {
                decline_err = Some(err);
                break;
            }
        }
        if let Some(err) = decline_err {
            for fetch in self.fetches.drain(..) {
                let _ = self.scheduler.fail(fetch.id, &mut self.failed);
                self.failed.clear();
            }
            return Err(err);
        }

        let fetches: Vec<FetchRequest> = self
            .fetches
            .drain(..)
            .map(FetchRequest::from_io_fetch)
            .collect();
        if !fetches.is_empty() || self.scheduler.in_flight_count() > 0 {
            self.idle_rounds = 0;
            return Ok(Some(fetches));
        }

        self.idle_rounds = self.idle_rounds.saturating_add(1);
        if self.idle_rounds >= 2 {
            return Err(ParquetError::general(
                "The decoder waits for I/O, and two rounds in a row produced no fetches",
            ));
        }
        Ok(None)
    }

    /// Settles `id` in the scheduler and delivers every coalesced request slice
    /// through `on_complete`, returning the first delivery error if any occurred
    /// without discarding remaining slices.
    fn complete_fetch(
        &mut self,
        id: FetchId,
        data: Bytes,
        mut on_complete: impl FnMut(RequestId, Bytes) -> Result<()>,
    ) -> Result<()> {
        self.completed.clear();
        self.scheduler.complete(id, data, &mut self.completed)?;
        self.idle_rounds = 0;
        let mut first_err = None;
        for (req_id, slice) in self.completed.drain(..) {
            if let Err(err) = on_complete(req_id, slice) {
                first_err.get_or_insert(err);
            }
        }
        first_err.map_or(Ok(()), Err)
    }

    /// Fails `id` in the scheduler and delivers the error to every request it
    /// served, preserving the original `io::Error` for the first waiter without
    /// heap allocation in the single-waiter common case.
    fn fail_fetch(
        &mut self,
        id: FetchId,
        err: io::Error,
        mut on_fail: impl FnMut(RequestId, io::Error),
    ) -> Result<()> {
        self.failed.clear();
        self.scheduler.fail(id, &mut self.failed)?;
        self.idle_rounds = 0;
        let mut drained = self.failed.drain(..);
        if let Some((first_id, _)) = drained.next() {
            let copy = (drained.len() > 0).then(|| (err.kind(), err.to_string()));
            on_fail(first_id, err);
            if let Some((kind, msg)) = copy {
                for (req_id, _) in drained {
                    on_fail(req_id, io::Error::new(kind, msg.as_str()));
                }
            }
        }
        Ok(())
    }
}

/// Opens a Parquet file using byte ranges supplied by the host.
///
/// [`Self::new`] starts with the file size. When the host already has the
/// last bytes of the file, [`Self::from_suffix`] can reuse them for the
/// initial footer read. [`Self::for_footer`] returns just the footer when
/// the binding needs metadata without a mapped read schema.
///
/// Each driver yields its result once. After [`Self::poll_step`] returns
/// [`MetadataStep::Ready`] or an error, further polls fail.
#[derive(Debug)]
pub struct MetadataDriver<T = ParquetFile> {
    loader: MetadataLoader<T>,
    bridge: SchedulerBridge,
}

impl MetadataDriver<ParquetFile> {
    /// Creates a metadata driver for a file of `file_size` bytes
    /// (`options.file_size()` is ignored).
    ///
    /// Uses `options.io_hints()` when set, or falls back to `hints` for both
    /// range scheduling and the default initial tail read size
    /// ([`IoHints::footer_prefetch`], unless `options.footer_size_hint()` is
    /// explicitly set).
    #[must_use]
    pub fn new(file_size: u64, options: OpenOptions, hints: IoHints) -> Self {
        let (options, effective_hints) = apply_open_hints(options, hints);
        Self {
            loader: MetadataLoader::new(file_size, options),
            bridge: SchedulerBridge::new(effective_hints, IoBudget::default()),
        }
    }

    /// Creates a metadata driver starting from an already-fetched tail suffix
    /// (enabling single-RTT opening on HTTP/S3 sources supporting suffix range
    /// reads).
    ///
    /// `options.file_size()` is ignored. Uses `options.io_hints()` when set, or
    /// falls back to `hints` (including when `tail.len() < 8` triggers a fresh
    /// tail fetch).
    ///
    /// # Errors
    ///
    /// Returns an error if `file_size` is smaller than a valid Parquet file or
    /// `tail.len()` exceeds `file_size`.
    pub fn from_suffix(
        file_size: u64,
        tail: Bytes,
        options: OpenOptions,
        hints: IoHints,
    ) -> Result<Self> {
        let (options, effective_hints) = apply_open_hints(options, hints);
        let loader = MetadataLoader::from_suffix(file_size, tail, options)?;
        Ok(Self {
            loader,
            bridge: SchedulerBridge::new(effective_hints, IoBudget::default()),
        })
    }
}

impl MetadataDriver<ParquetFooter> {
    /// Creates a footer-only metadata driver (no IR schema mapping or page
    /// index loading) for a file of `file_size` bytes (`options.file_size()`
    /// is ignored).
    ///
    /// Uses `options.io_hints()` when set, or falls back to `hints`.
    #[must_use]
    pub fn for_footer(file_size: u64, options: FooterOptions, hints: IoHints) -> Self {
        let (options, effective_hints) = apply_footer_hints(options, hints);
        Self {
            loader: MetadataLoader::for_footer(file_size, options),
            bridge: SchedulerBridge::new(effective_hints, IoBudget::default()),
        }
    }

    /// Creates a footer-only metadata driver starting from an already-fetched
    /// tail suffix (`options.file_size()` is ignored).
    ///
    /// Uses `options.io_hints()` when set, or falls back to `hints` (including
    /// when `tail.len() < 8` triggers a fresh tail fetch).
    ///
    /// # Errors
    ///
    /// Returns an error if `file_size` is smaller than a valid Parquet file or
    /// `tail.len()` exceeds `file_size`.
    pub fn for_footer_from_suffix(
        file_size: u64,
        tail: Bytes,
        options: FooterOptions,
        hints: IoHints,
    ) -> Result<Self> {
        let (options, effective_hints) = apply_footer_hints(options, hints);
        let loader = MetadataLoader::for_footer_from_suffix(file_size, tail, options)?;
        Ok(Self {
            loader,
            bridge: SchedulerBridge::new(effective_hints, IoBudget::default()),
        })
    }
}

fn apply_open_hints(options: OpenOptions, fallback: IoHints) -> (OpenOptions, IoHints) {
    match options.io_hints() {
        Some(hints) => (options, hints),
        None => (options.with_io_hints(fallback), fallback),
    }
}

fn apply_footer_hints(options: FooterOptions, fallback: IoHints) -> (FooterOptions, IoHints) {
    match options.io_hints() {
        Some(hints) => (options, hints),
        None => (options.with_io_hints(fallback), fallback),
    }
}

impl<T> MetadataDriver<T> {
    /// Advances metadata loading without performing I/O.
    ///
    /// Returns [`MetadataStep::Ready`] once the metadata is parsed, or
    /// [`MetadataStep::NeedFetches`] with coalesced byte ranges for the caller
    /// to fetch and pass to [`Self::complete_fetch`] / [`Self::fail_fetch`].
    /// Calling `poll_step` again after [`MetadataStep::Ready`] or an error
    /// returns an error.
    ///
    /// # Errors
    ///
    /// Returns an error if the footer or page index is invalid, a required
    /// fetch failed, the loader already completed or failed, or the loader
    /// stalls without producing fetches.
    pub fn poll_step(&mut self) -> Result<MetadataStep<T>> {
        loop {
            if let Some(meta) = self.loader.poll_metadata()? {
                self.bridge.progressed();
                return Ok(MetadataStep::Ready(meta));
            }
            if let Some(fetches) = self.bridge.step_io(
                &mut self.loader,
                0,
                MetadataLoader::drain_requests,
                |_loader, id| {
                    Err(ParquetError::general_fmt(format_args!(
                        "I/O request {id:?} of the metadata loader is required and cannot be declined"
                    )))
                },
            )? {
                return Ok(MetadataStep::NeedFetches(fetches));
            }
        }
    }

    /// Delivers the bytes read for `id` back into the scheduler and loader.
    ///
    /// If `data.len()` does not match the fetch's requested length, this
    /// returns `EOF` (short) or `InvalidInput` (oversized) and leaves `id` in
    /// flight so the caller can still retry or fail it.
    ///
    /// # Errors
    ///
    /// Returns an error if `id` is not in flight or `data.len()` does not match
    /// the requested fetch length.
    pub fn complete_fetch(&mut self, id: FetchId, data: Bytes) -> Result<()> {
        self.bridge.complete_fetch(id, data, |req_id, bytes| {
            self.loader.complete(req_id, bytes)
        })
    }

    /// Reports that reading `id` failed with `err`.
    ///
    /// # Errors
    ///
    /// Returns an error if `id` is not in flight.
    pub fn fail_fetch(&mut self, id: FetchId, err: io::Error) -> Result<()> {
        self.bridge
            .fail_fetch(id, err, |req_id, req_err| self.loader.fail(req_id, req_err))
    }

    /// Returns the number of fetches currently in flight in the scheduler.
    #[inline]
    #[must_use]
    pub fn in_flight_count(&self) -> usize {
        self.bridge.in_flight_count()
    }
}

/// Reads batches from one scan while the host performs the storage reads.
///
/// [`Self::from_file`] plans a scan from an open file and the caller's scan
/// options. Separate drivers can scan the same file with different filters
/// or projections. Each driver tracks its own outstanding reads.
///
/// After [`Self::poll_step`] returns [`ScanStep::Finished`] or an error,
/// all subsequent polls return `Ok(ScanStep::Finished)`.
#[derive(Debug)]
pub struct ScanDriver {
    scan: ParquetScan,
    bridge: SchedulerBridge,
    done: bool,
}

impl ScanDriver {
    /// Plans a scan from `file` and `options`, keeping [`ParquetScan`] and
    /// [`IoScheduler`] aligned on the same effective [`IoHints`]
    /// (`options.io_hints().unwrap_or(hints)`) and using `budget`.
    ///
    /// Prefer this constructor over [`Self::new`] so adaptive fetch policies
    /// and prefetch gating inside [`ParquetScan`] see the same [`IoHints`] as
    /// the scheduler.
    ///
    /// # Errors
    ///
    /// Returns any scan-planning error from [`ParquetFile::scan`].
    pub fn from_file_with_budget(
        file: &ParquetFile,
        options: ScanOptions,
        hints: IoHints,
        budget: IoBudget,
    ) -> Result<Self> {
        let (options, effective_hints) = match options.io_hints() {
            Some(explicit) => (options, explicit),
            None => (options.with_io_hints(hints), hints),
        };
        let scan = file.scan(options)?;
        Ok(Self::new(scan, effective_hints, budget))
    }

    /// Plans a scan from `file` and `options` with matching [`IoHints`] and
    /// the default [`IoBudget`].
    ///
    /// # Errors
    ///
    /// Returns any scan-planning error from [`ParquetFile::scan`].
    pub fn from_file(file: &ParquetFile, options: ScanOptions, hints: IoHints) -> Result<Self> {
        Self::from_file_with_budget(file, options, hints, IoBudget::default())
    }

    /// Wraps an already-constructed [`ParquetScan`] with `hints` and `budget`.
    ///
    /// Callers using this constructor directly should ensure `scan` was built
    /// with matching [`ScanOptions::with_io_hints`] and has no externally
    /// drained, unanswered requests (or use [`Self::from_file`] instead).
    #[must_use]
    pub fn new(scan: ParquetScan, hints: IoHints, budget: IoBudget) -> Self {
        Self {
            scan,
            bridge: SchedulerBridge::new(hints, budget),
            done: false,
        }
    }

    /// Wraps an already-constructed [`ParquetScan`] using `hints` and the
    /// default [`IoBudget`].
    #[must_use]
    pub fn with_hints(scan: ParquetScan, hints: IoHints) -> Self {
        Self::new(scan, hints, IoBudget::default())
    }

    /// Returns the projected output schema of batches yielded by this scan.
    #[inline]
    #[must_use]
    pub fn schema(&self) -> &Arc<IrSchema> {
        self.scan.schema()
    }

    /// Returns the opened [`ParquetFile`] being scanned.
    #[inline]
    #[must_use]
    pub fn file(&self) -> &ParquetFile {
        self.scan.file()
    }

    /// Returns cumulative scan and pruning counters so far.
    #[inline]
    #[must_use]
    pub fn metrics(&self) -> ScanMetrics {
        self.scan.metrics()
    }

    /// Returns the number of fetches currently in flight in the scheduler.
    #[inline]
    #[must_use]
    pub fn in_flight_count(&self) -> usize {
        self.bridge.in_flight_count()
    }

    /// Advances scanning without performing I/O.
    ///
    /// Skipped row groups are consumed internally. Returns [`ScanStep::Batch`]
    /// when a batch is decoded, [`ScanStep::NeedFetches`] when the host runtime
    /// must supply storage ranges, or [`ScanStep::Finished`] at end of stream
    /// (and on every call after a prior error or completion).
    ///
    /// # Errors
    ///
    /// Returns an error if decoding fails, a required fetch failed, or the
    /// scan stalls without producing fetches.
    pub fn poll_step(&mut self) -> Result<ScanStep> {
        if self.done {
            return Ok(ScanStep::Finished);
        }
        match self.poll_step_inner() {
            Ok(step) => Ok(step),
            Err(err) => {
                self.done = true;
                Err(err)
            }
        }
    }

    fn poll_step_inner(&mut self) -> Result<ScanStep> {
        loop {
            match self.scan.poll_batch()? {
                ScanPoll::Ready(batch) => {
                    self.bridge.progressed();
                    return Ok(ScanStep::Batch(batch));
                }
                ScanPoll::RowGroupSkipped { .. } => {
                    self.bridge.progressed();
                }
                ScanPoll::Finished => {
                    self.done = true;
                    return Ok(ScanStep::Finished);
                }
                ScanPoll::NeedIo => {
                    let buffered = self.scan.memory_usage().buffered_compressed_bytes;
                    if let Some(fetches) = self.bridge.step_io(
                        &mut self.scan,
                        buffered,
                        ParquetScan::drain_requests,
                        ParquetScan::decline,
                    )? {
                        return Ok(ScanStep::NeedFetches(fetches));
                    }
                }
            }
        }
    }

    /// Delivers the bytes read for `id` back into the scheduler and scan.
    ///
    /// If `data.len()` does not match the fetch's requested length, this
    /// returns `EOF` (short) or `InvalidInput` (oversized) and leaves `id` in
    /// flight so the caller can still retry or fail it. Late completions
    /// arriving after the scan reached [`ScanStep::Finished`] settle in the
    /// scheduler and are otherwise ignored.
    ///
    /// # Errors
    ///
    /// Returns an error if `id` is not in flight or `data.len()` does not match
    /// the requested fetch length.
    pub fn complete_fetch(&mut self, id: FetchId, data: Bytes) -> Result<()> {
        let done = self.done;
        self.bridge.complete_fetch(id, data, |req_id, bytes| {
            if done {
                Ok(())
            } else {
                self.scan.complete(req_id, bytes)
            }
        })
    }

    /// Reports that reading `id` failed with `err`.
    ///
    /// [`ParquetScan::fail`] isolates speculative prefetch failures so they do
    /// not abort the scan; required request failures surface on the next
    /// [`Self::poll_step`].
    ///
    /// # Errors
    ///
    /// Returns an error if `id` is not in flight.
    pub fn fail_fetch(&mut self, id: FetchId, err: io::Error) -> Result<()> {
        self.bridge
            .fail_fetch(id, err, |req_id, req_err| self.scan.fail(req_id, req_err))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metadata_driver_rejects_short_file_and_short_suffix_uses_hints() {
        let mut driver = MetadataDriver::new(4, OpenOptions::default(), IoHints::REMOTE);
        assert!(driver.poll_step().is_err());
        // Subsequent polls remain terminal errors.
        assert!(driver.poll_step().is_err());

        // Short (< 8-byte) tail on from_suffix falls back to hints.footer_prefetch().
        let file_size = 1_000_000u64;
        let mut short_tail = MetadataDriver::from_suffix(
            file_size,
            Bytes::from_static(b"1234"),
            OpenOptions::default(),
            IoHints::REMOTE,
        )
        .unwrap();
        let MetadataStep::NeedFetches(fetches) = short_tail.poll_step().unwrap() else {
            panic!("expected tail fetch for short suffix");
        };
        assert_eq!(fetches.len(), 1);
        assert_eq!(fetches[0].length, IoHints::REMOTE.footer_prefetch());
        assert_eq!(
            fetches[0].offset,
            file_size - IoHints::REMOTE.footer_prefetch()
        );

        // Unknown FetchId fails with InvalidInput.
        let err = short_tail
            .complete_fetch(FetchId(999_999), Bytes::new())
            .unwrap_err();
        assert_eq!(
            crate::ErrorCode::from_parquet_error(&err),
            crate::ErrorCode::InvalidInput
        );
    }

    #[cfg(feature = "writer")]
    mod roundtrip {
        use par1_ir::buffer::IrBuf;
        use par1_ir::schema::{IrField, IrSchema, IrType};
        use par1_ir::{IrBatch, IrColumn};
        use par1_reader::{Columns, FetchPolicy, ScanOptions, col};
        use par1_writer::{ParquetWriter, WriteOptions};

        use super::*;

        fn sample_parquet_bytes(groups: i64, rows_per_group: usize) -> Bytes {
            let schema = Arc::new(IrSchema::new(vec![
                IrField::new("id", IrType::Int64, false),
                IrField::new("val", IrType::Int32, false),
            ]));
            let mut writer = ParquetWriter::try_new_with(
                Vec::new(),
                Arc::clone(&schema),
                WriteOptions::new().with_max_row_group_rows(Some(rows_per_group)),
            )
            .unwrap();
            for group in 0..groups {
                let ids: Vec<i64> = (0..rows_per_group)
                    .map(|i| group * 1000 + i as i64)
                    .collect();
                let vals: Vec<i32> = (0..rows_per_group)
                    .map(|i| (group as i32) * 1000 + i as i32)
                    .collect();
                let batch = IrBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        IrColumn::from_typed(
                            &IrType::Int64,
                            IrBuf::from_vec(ids),
                            0,
                            rows_per_group,
                            None,
                        )
                        .unwrap(),
                        IrColumn::from_typed(
                            &IrType::Int32,
                            IrBuf::from_vec(vals),
                            0,
                            rows_per_group,
                            None,
                        )
                        .unwrap(),
                    ],
                    rows_per_group,
                )
                .unwrap();
                writer.write(&batch).unwrap();
            }
            let (_meta, bytes) = writer.finish_into_inner().unwrap();
            Bytes::from(bytes)
        }

        fn drive_metadata<T>(mut driver: MetadataDriver<T>, backing: &Bytes) -> (T, usize) {
            let mut fetch_count = 0;
            loop {
                match driver.poll_step().unwrap() {
                    MetadataStep::Ready(meta) => {
                        // One-shot contract: repolling after Ready returns an error.
                        assert!(driver.poll_step().is_err());
                        return (meta, fetch_count);
                    }
                    MetadataStep::NeedFetches(fetches) => {
                        assert!(!fetches.is_empty());
                        for f in fetches {
                            fetch_count += 1;
                            let range = f.range();
                            let slice = backing.slice(range.start as usize..range.end as usize);
                            driver.complete_fetch(f.id, slice).unwrap();
                        }
                    }
                }
            }
        }

        #[test]
        fn opens_and_scans_through_coalesced_and_split_fetches() {
            let backing = sample_parquet_bytes(2, 4);
            let file_size = backing.len() as u64;

            // Open from scratch with tight max_fetch to exercise split reads.
            let hints = IoHints::REMOTE.with_max_fetch(64).with_coalesce_gap(32);
            let (file, fetches) = drive_metadata(
                MetadataDriver::new(file_size, OpenOptions::default(), hints),
                &backing,
            );
            assert!(fetches >= 1);
            assert_eq!(file.num_rows(), 8);
            assert_eq!(file.num_row_groups(), 2);

            // Non-suffix for_footer open.
            let (footer_full, footer_full_fetches) = drive_metadata(
                MetadataDriver::for_footer(file_size, FooterOptions::default(), hints),
                &backing,
            );
            assert!(footer_full_fetches >= 1);
            assert_eq!(footer_full.num_rows(), 8);

            // Open from suffix in 0 extra fetches when tail covers the whole footer.
            let tail_len = backing.len().min(4096);
            let tail = backing.slice(backing.len() - tail_len..);
            let (suffix_file, suffix_fetches) = drive_metadata(
                MetadataDriver::from_suffix(
                    file_size,
                    tail.clone(),
                    OpenOptions::default(),
                    IoHints::REMOTE,
                )
                .unwrap(),
                &backing,
            );
            assert_eq!(suffix_fetches, 0);
            assert_eq!(suffix_file.num_rows(), 8);

            // Footer-only suffix open works identically.
            let (footer, footer_fetches) = drive_metadata(
                MetadataDriver::for_footer_from_suffix(
                    file_size,
                    tail,
                    FooterOptions::default(),
                    IoHints::REMOTE,
                )
                .unwrap(),
                &backing,
            );
            assert_eq!(footer_fetches, 0);
            assert_eq!(footer.num_rows(), 8);

            // Scan with projection + filter across both row groups, exercising
            // split fetches and zero prefetch budget (declining prefetches).
            let mut driver = ScanDriver::from_file_with_budget(
                &file,
                ScanOptions::new()
                    .with_columns(Columns::names(["id"]))
                    .with_filter(col("id").ge(1001i64))
                    .with_batch_size(2),
                hints,
                IoBudget::new().with_max_buffered_bytes(0),
            )
            .unwrap();
            assert_eq!(driver.schema().fields().len(), 1);
            assert_eq!(driver.file().num_rows(), 8);

            let mut ids = Vec::new();
            loop {
                match driver.poll_step().unwrap() {
                    ScanStep::NeedFetches(fetches) => {
                        for f in fetches {
                            let range = f.range();
                            let slice = backing.slice(range.start as usize..range.end as usize);
                            driver.complete_fetch(f.id, slice).unwrap();
                        }
                    }
                    ScanStep::Batch(batch) => {
                        ids.extend_from_slice(
                            batch.column(0).unwrap().as_scalar_slice::<i64>().unwrap(),
                        );
                    }
                    ScanStep::Finished => break,
                }
            }
            assert_eq!(ids, vec![1001, 1002, 1003]);
            assert_eq!(driver.metrics().row_groups_pruned, 1);
            // Further polls remain Finished.
            assert!(matches!(driver.poll_step().unwrap(), ScanStep::Finished));
        }

        #[test]
        fn complete_fetch_length_mismatch_leaves_fetch_in_flight_and_pipelining_works() {
            let backing = sample_parquet_bytes(2, 4);
            let file_size = backing.len() as u64;
            let hints = IoHints::REMOTE.with_max_fetch(64).with_concurrency(2);
            let mut meta = MetadataDriver::new(file_size, OpenOptions::default(), hints);

            let MetadataStep::NeedFetches(fetches) = meta.poll_step().unwrap() else {
                panic!("expected initial fetches");
            };
            assert_eq!(meta.in_flight_count(), fetches.len());

            // Short and oversized answers fail without dropping the fetch from in_flight.
            let first = fetches[0];
            if first.length > 1 {
                let short_err = meta
                    .complete_fetch(first.id, Bytes::from_static(b"x"))
                    .unwrap_err();
                assert_eq!(
                    crate::ErrorCode::from_parquet_error(&short_err),
                    crate::ErrorCode::Eof
                );
                assert_eq!(meta.in_flight_count(), fetches.len());
            }
            let over_err = meta
                .complete_fetch(first.id, Bytes::from(vec![0u8; first.length as usize + 1]))
                .unwrap_err();
            assert_eq!(
                crate::ErrorCode::from_parquet_error(&over_err),
                crate::ErrorCode::InvalidInput
            );
            assert_eq!(meta.in_flight_count(), fetches.len());

            // Polling while fetches remain in flight returns NeedFetches (possibly empty).
            if fetches.len() >= 2 {
                let r = first.range();
                meta.complete_fetch(first.id, backing.slice(r.start as usize..r.end as usize))
                    .unwrap();
                assert!(meta.in_flight_count() >= 1);
                let step = meta.poll_step().unwrap();
                assert!(matches!(step, MetadataStep::NeedFetches(_)));
            }
        }

        #[test]
        fn propagates_required_fetch_failure_and_isolates_prefetch_failure() {
            let backing = sample_parquet_bytes(3, 64);
            let file_size = backing.len() as u64;

            // 1) Metadata required failure surfaces as Io.
            let mut meta_driver =
                MetadataDriver::new(file_size, OpenOptions::default(), IoHints::REMOTE);
            let MetadataStep::NeedFetches(fetches) = meta_driver.poll_step().unwrap() else {
                panic!("expected initial tail fetch");
            };
            for f in fetches {
                meta_driver
                    .fail_fetch(f.id, io::Error::other("network down"))
                    .unwrap();
            }
            let err = meta_driver.poll_step().unwrap_err();
            assert_eq!(
                crate::ErrorCode::from_parquet_error(&err),
                crate::ErrorCode::Io
            );

            // 2) Scan required failure terminates scan and subsequent polls return Finished.
            let (file, _) = drive_metadata(
                MetadataDriver::new(file_size, OpenOptions::default(), IoHints::REMOTE),
                &backing,
            );
            let mut failing_scan = ScanDriver::from_file(
                &file,
                ScanOptions::new().with_columns(Columns::names(["id"])),
                IoHints::REMOTE.with_coalesce_gap(0),
            )
            .unwrap();
            let ScanStep::NeedFetches(fetches) = failing_scan.poll_step().unwrap() else {
                panic!("expected data fetches");
            };
            for f in fetches {
                failing_scan
                    .fail_fetch(f.id, io::Error::other("read failed"))
                    .unwrap();
            }
            let scan_err = failing_scan.poll_step().unwrap_err();
            assert_eq!(
                crate::ErrorCode::from_parquet_error(&scan_err),
                crate::ErrorCode::Io
            );
            assert!(matches!(
                failing_scan.poll_step().unwrap(),
                ScanStep::Finished
            ));

            // 3) Failing a lower-priority prefetch fetch while fulfilling the
            //    first (required) fetch still lets the scan finish cleanly.
            let mut prefetch_scan = ScanDriver::from_file(
                &file,
                ScanOptions::new()
                    .with_fetch_policy(FetchPolicy::RowGroup)
                    .with_columns(Columns::names(["id", "val"])),
                IoHints::REMOTE.with_coalesce_gap(0),
            )
            .unwrap();
            let mut failed_once = false;
            let mut row_count = 0usize;
            loop {
                match prefetch_scan.poll_step().unwrap() {
                    ScanStep::NeedFetches(fetches) => {
                        for (idx, f) in fetches.into_iter().enumerate() {
                            // Fail a trailing (later-group prefetch) fetch once.
                            if !failed_once && idx > 0 && f.priority > 0 {
                                failed_once = true;
                                prefetch_scan
                                    .fail_fetch(f.id, io::Error::other("transient prefetch err"))
                                    .unwrap();
                            } else {
                                let range = f.range();
                                let slice = backing.slice(range.start as usize..range.end as usize);
                                prefetch_scan.complete_fetch(f.id, slice).unwrap();
                            }
                        }
                    }
                    ScanStep::Batch(batch) => row_count += batch.num_rows(),
                    ScanStep::Finished => break,
                }
            }
            assert_eq!(row_count, 192);
        }
    }
}
