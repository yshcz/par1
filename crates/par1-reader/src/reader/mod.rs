//! High-level read entry points: [`ReadOptions`] for configuring a read,
//! [`ParquetReader`] for iterating [`IrBatch`]es synchronously from any
//! [`ReadAt`] source, and [`AsyncParquetReader`] for streaming [`IrBatch`]es
//! asynchronously from any [`AsyncReadAt`] source.
//!
//! Together they sit at the top of the reader stack, driving a
//! [`FileDecoder`] (and [`MetadataDecoder`] during open) through
//! [`IoScheduler`](crate::IoScheduler).

mod builder;
#[cfg(test)]
mod tests;

pub use builder::ReadOptions;

use std::io;
use std::sync::Arc;

use bytes::Bytes;
use par1_format::errors::Result;
use par1_format::metadata::FOOTER_TAIL_LEN;
use par1_ir::IrBatch;
use par1_ir::schema::IrSchema;

use crate::decoder::{DecodeMetrics, FileDecoder, PollDecode};
use crate::io::{
    AsyncDispatcher, AsyncReadAt, IoBudget, IoHints, IoRequest, ReadAt, RequestId, Requester,
    SyncDispatcher,
};
use crate::metadata::{MetadataDecoder, OpenOptions, PreparedMetadata};

/// Reads native batches from a [`ReadAt`] source on the calling thread.
///
/// The decoder's requests go through an [`IoScheduler`](crate::IoScheduler)
/// with the source's [`ReadAt::hints`] (or those of
/// [`ReadOptions::with_io_hints`]), and each round of physical reads goes to
/// [`ReadAt::read_ranges`]. A failed prefetch is declined and read again when
/// needed; a failed required read ends the read with its error. After an error
/// the iterator ends.
#[derive(Debug)]
pub struct ParquetReader<R: ?Sized> {
    decoder: FileDecoder,
    dispatcher: SyncDispatcher,
    done: bool,
    source: R,
}

impl Requester for FileDecoder {
    fn drain_requests(&mut self, out: &mut Vec<IoRequest>) {
        FileDecoder::drain_requests(self, out);
    }

    fn complete(&mut self, id: RequestId, data: Bytes) -> Result<()> {
        FileDecoder::complete(self, id, data)
    }

    fn decline(&mut self, id: RequestId) -> Result<()> {
        FileDecoder::decline(self, id)
    }

    fn fail(&mut self, id: RequestId, error: io::Error) {
        FileDecoder::fail(self, id, error);
    }

    fn buffered_bytes(&self) -> u64 {
        self.memory_usage().buffered_compressed_bytes
    }
}

impl<R: ReadAt + ?Sized> ParquetReader<R> {
    /// Opens `source` synchronously: reads and parses its footer, and its page
    /// index if `options` ask for it. Fails on an I/O error or an invalid
    /// footer.
    ///
    /// The file's length is [`OpenOptions::file_size`], or else
    /// [`ReadAt::size`]; the first tail read is
    /// [`OpenOptions::footer_size_hint`] bytes, or else the source's
    /// [`IoHints::footer_prefetch`]. Reads go through an
    /// [`IoScheduler`](crate::IoScheduler) with the source's hints.
    ///
    /// Embedded `ARROW:schema` metadata is ignored. To apply an explicit
    /// schema hint, call [`PreparedMetadata::with_schema_hint`] on the result.
    pub fn open_metadata(source: &R, options: OpenOptions) -> Result<PreparedMetadata> {
        Self::open_metadata_with_hints(source, options, source.hints())
    }

    fn open_metadata_with_hints(
        source: &R,
        options: OpenOptions,
        hints: IoHints,
    ) -> Result<PreparedMetadata> {
        let file_size = match options.file_size() {
            Some(size) => size,
            None => source.size()?,
        };
        let footer_size_hint = options
            .footer_size_hint()
            .unwrap_or_else(|| hints.footer_prefetch());
        let mut decoder =
            MetadataDecoder::new(file_size, options.with_footer_size_hint(footer_size_hint));
        let mut dispatcher = SyncDispatcher::new(hints, IoBudget::default());
        loop {
            if let Some(metadata) = decoder.poll_metadata()? {
                return Ok(metadata);
            }
            dispatcher.round(source, &mut decoder)?;
        }
    }

    /// The schema of the batches.
    pub fn schema(&self) -> &Arc<IrSchema> {
        self.decoder.schema()
    }

    /// The metadata of the file.
    pub fn metadata(&self) -> &PreparedMetadata {
        self.decoder.metadata()
    }

    /// The counters of the read so far.
    pub fn metrics(&self) -> DecodeMetrics {
        self.decoder.metrics()
    }
}

impl<R: ReadAt> ParquetReader<R> {
    /// Opens `source` and reads every column of every row with default
    /// options.
    pub fn open(source: R) -> Result<Self> {
        Self::open_with(source, ReadOptions::default())
    }

    /// Opens `source` with default [`OpenOptions`] and configures the read
    /// with `options`.
    ///
    /// If `options` sets [`ReadOptions::with_io_hints`], those hints also
    /// govern opening the footer. For custom [`OpenOptions`] (or to reuse
    /// metadata across reads), call [`Self::open_metadata`] followed by
    /// [`Self::from_metadata`].
    pub fn open_with(source: R, options: ReadOptions) -> Result<Self> {
        let hints = options.io_hints().unwrap_or_else(|| source.hints());
        let metadata = Self::open_metadata_with_hints(&source, OpenOptions::default(), hints)?;
        Self::from_metadata(source, metadata, options)
    }

    /// Configures a reader over `source` using already opened `metadata` and
    /// `options`, without performing metadata I/O.
    pub fn from_metadata(
        source: R,
        metadata: PreparedMetadata,
        options: ReadOptions,
    ) -> Result<Self> {
        Ok(Self::from_decoder(
            source,
            FileDecoder::try_new(metadata, options)?,
        ))
    }

    /// A reader that runs `decoder` over `source`.
    pub fn from_decoder(source: R, mut decoder: FileDecoder) -> Self {
        let source_hints = source.hints();
        decoder.set_default_io_hints(source_hints);
        let settings = decoder.settings();
        let hints = settings.io_hints.unwrap_or(source_hints);
        let budget = IoBudget::new().with_max_buffered_bytes(settings.prefetch_bytes);
        Self {
            decoder,
            dispatcher: SyncDispatcher::new(hints, budget),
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
        let result = loop {
            match self.decoder.poll_batch_into(slot) {
                Ok(PollDecode::Ready(())) => {
                    self.dispatcher.progressed();
                    break Ok(true);
                }
                Ok(PollDecode::RowGroupSkipped { .. }) => self.dispatcher.progressed(),
                Ok(PollDecode::NeedIo) => {
                    if let Err(err) = self.dispatcher.round(&self.source, &mut self.decoder) {
                        break Err(err);
                    }
                }
                Ok(PollDecode::Finished) => break Ok(false),
                Err(err) => break Err(err),
            }
        };
        if !matches!(result, Ok(true)) {
            self.done = true;
            *slot = None;
            self.decoder.clear_pool();
        }
        result
    }

    /// Returns a previously decoded batch to this reader's internal buffer pool
    /// for reuse by subsequent reads. Has no effect once iteration has ended.
    pub fn recycle_batch(&mut self, batch: IrBatch) {
        if !self.done {
            self.decoder.recycle_batch(batch);
        }
    }

    fn step(&mut self) -> Result<Option<IrBatch>> {
        loop {
            match self.decoder.poll_batch()? {
                PollDecode::Ready(batch) => {
                    self.dispatcher.progressed();
                    return Ok(Some(batch));
                }
                PollDecode::RowGroupSkipped { .. } => self.dispatcher.progressed(),
                PollDecode::NeedIo => self.dispatcher.round(&self.source, &mut self.decoder)?,
                PollDecode::Finished => return Ok(None),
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

/// Reads native batches asynchronously from an [`AsyncReadAt`] source.
///
/// Requests are coalesced, split, budgeted, and pipelined across concurrent
/// [`AsyncReadAt::read_ranges`] futures through an
/// [`IoScheduler`](crate::IoScheduler) with the source's
/// [`AsyncReadAt::hints`] (or those of [`ReadOptions::with_io_hints`]).
///
/// Active fetch futures live inside the reader rather than on the stack frame
/// of [`Self::next_batch`], so dropping a pending `next_batch` future (for
/// example inside a `select!`) keeps in-flight reads intact for the next call.
/// A failed prefetch is declined and read again when needed; a failed required
/// read returns the error and ends the reader (later [`Self::next_batch`]
/// calls return `Ok(None)`).
#[derive(Debug)]
pub struct AsyncParquetReader<R: ?Sized> {
    decoder: FileDecoder,
    dispatcher: AsyncDispatcher,
    done: bool,
    source: R,
}

impl<R: AsyncReadAt + ?Sized> AsyncParquetReader<R> {
    /// Opens `source` asynchronously: reads and parses its footer, and its
    /// page index if `options` ask for it. Fails on an I/O error or an invalid
    /// footer.
    ///
    /// When [`OpenOptions::file_size`] is unset and
    /// [`AsyncReadAt::read_suffix`] is supported, the file length and initial
    /// tail are fetched in a single suffix request; otherwise
    /// [`AsyncReadAt::size`] is awaited first. Follow-up reads (remainder of a
    /// large footer or out-of-tail page indexes) run through an
    /// [`IoScheduler`](crate::IoScheduler) with the source's hints.
    ///
    /// Embedded `ARROW:schema` metadata is ignored. To apply an explicit
    /// schema hint, call [`PreparedMetadata::with_schema_hint`] on the result.
    pub async fn open_metadata(source: &R, options: OpenOptions) -> Result<PreparedMetadata> {
        Self::open_metadata_with_hints(source, options, source.hints()).await
    }

    async fn open_metadata_with_hints(
        source: &R,
        options: OpenOptions,
        hints: IoHints,
    ) -> Result<PreparedMetadata> {
        let footer_size_hint = options
            .footer_size_hint()
            .unwrap_or_else(|| hints.footer_prefetch());
        let suffix_len = footer_size_hint.max(FOOTER_TAIL_LEN as u64);
        let options = options.with_footer_size_hint(footer_size_hint);
        let mut decoder = if let Some(file_size) = options.file_size() {
            MetadataDecoder::new(file_size, options)
        } else if let Some(suffix) = source.read_suffix(suffix_len) {
            let (file_size, tail) = suffix.await?;
            MetadataDecoder::from_suffix(file_size, tail, options)?
        } else {
            let file_size = source.size().await?;
            MetadataDecoder::new(file_size, options)
        };
        let mut dispatcher = AsyncDispatcher::new(hints, IoBudget::default());
        loop {
            if let Some(metadata) = decoder.poll_metadata()? {
                return Ok(metadata);
            }
            dispatcher.round(source, &mut decoder).await?;
        }
    }

    /// The schema of the batches.
    pub fn schema(&self) -> &Arc<IrSchema> {
        self.decoder.schema()
    }

    /// The metadata of the file.
    pub fn metadata(&self) -> &PreparedMetadata {
        self.decoder.metadata()
    }

    /// The counters of the read so far.
    pub fn metrics(&self) -> DecodeMetrics {
        self.decoder.metrics()
    }
}

impl<R: AsyncReadAt> AsyncParquetReader<R> {
    /// Opens `source` asynchronously and reads every column of every row with
    /// default options.
    pub async fn open(source: R) -> Result<Self> {
        Self::open_with(source, ReadOptions::default()).await
    }

    /// Opens `source` asynchronously with default [`OpenOptions`] and
    /// configures the read with `options`.
    ///
    /// If `options` sets [`ReadOptions::with_io_hints`], those hints also
    /// govern opening the footer. For custom [`OpenOptions`] (or to reuse
    /// metadata across reads), call [`Self::open_metadata`] followed by
    /// [`Self::from_metadata`].
    pub async fn open_with(source: R, options: ReadOptions) -> Result<Self> {
        let hints = options.io_hints().unwrap_or_else(|| source.hints());
        let metadata =
            Self::open_metadata_with_hints(&source, OpenOptions::default(), hints).await?;
        Self::from_metadata(source, metadata, options)
    }

    /// Configures an async reader over `source` using already opened
    /// `metadata` and `options`, without performing metadata I/O.
    pub fn from_metadata(
        source: R,
        metadata: PreparedMetadata,
        options: ReadOptions,
    ) -> Result<Self> {
        Ok(Self::from_decoder(
            source,
            FileDecoder::try_new(metadata, options)?,
        ))
    }

    /// An async reader that runs `decoder` over `source`.
    pub fn from_decoder(source: R, mut decoder: FileDecoder) -> Self {
        let source_hints = source.hints();
        decoder.set_default_io_hints(source_hints);
        let settings = decoder.settings();
        let hints = settings.io_hints.unwrap_or(source_hints);
        let budget = IoBudget::new().with_max_buffered_bytes(settings.prefetch_bytes);
        Self {
            decoder,
            dispatcher: AsyncDispatcher::new(hints, budget),
            done: false,
            source,
        }
    }

    /// The source.
    pub fn into_inner(self) -> R {
        self.source
    }

    /// Reads and returns the next batch, or `Ok(None)` once the read has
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
        let result = loop {
            match self.decoder.poll_batch_into(slot) {
                Ok(PollDecode::Ready(())) => {
                    self.dispatcher.progressed();
                    break Ok(true);
                }
                Ok(PollDecode::RowGroupSkipped { .. }) => self.dispatcher.progressed(),
                Ok(PollDecode::NeedIo) => {
                    if let Err(err) = self.dispatcher.round(&self.source, &mut self.decoder).await {
                        break Err(err);
                    }
                }
                Ok(PollDecode::Finished) => break Ok(false),
                Err(err) => break Err(err),
            }
        };
        if !matches!(result, Ok(true)) {
            self.done = true;
            *slot = None;
            self.decoder.clear_pool();
        }
        result
    }

    /// Returns a previously decoded batch to this reader's internal buffer pool
    /// for reuse by subsequent reads. Has no effect once iteration has ended.
    pub fn recycle_batch(&mut self, batch: IrBatch) {
        if !self.done {
            self.decoder.recycle_batch(batch);
        }
    }

    async fn step(&mut self) -> Result<Option<IrBatch>> {
        loop {
            match self.decoder.poll_batch()? {
                PollDecode::Ready(batch) => {
                    self.dispatcher.progressed();
                    return Ok(Some(batch));
                }
                PollDecode::RowGroupSkipped { .. } => self.dispatcher.progressed(),
                PollDecode::NeedIo => {
                    self.dispatcher
                        .round(&self.source, &mut self.decoder)
                        .await?;
                }
                PollDecode::Finished => return Ok(None),
            }
        }
    }
}
