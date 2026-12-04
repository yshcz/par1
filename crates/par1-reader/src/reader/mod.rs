//! High-level read entry points: [`FileDecoderBuilder`] for configuring a read over
//! [`ReaderMetadata`], and [`ParquetReader`] for iterating Arrow
//! [`RecordBatch`]es synchronously from any [`ReadAt`] source.
//!
//! Together they sit at the top of the reader stack, driving a
//! [`FileDecoder`] through [`IoScheduler`](crate::IoScheduler) over a
//! [`ReadAt`] source.

mod builder;

pub use builder::FileDecoderBuilder;

use std::io;

use arrow_array::RecordBatch;
use arrow_schema::SchemaRef;
use bytes::Bytes;
use par1_format::errors::Result;
use par1_ir::IrBatch;
use par1_ir::schema::Schema as IrSchema;
use std::sync::Arc;

use crate::decoder::{DecodeMetrics, FileDecoder, PollDecode};
use crate::io::{IoBudget, IoRequest, ReadAt, RequestId, Requester, SyncDispatcher};
use crate::metadata::{OpenConfig, ReaderMetadata};

/// Reads record batches from a [`ReadAt`] source on the calling thread.
///
/// The decoder's requests go through an [`IoScheduler`](crate::IoScheduler)
/// with the source's [`ReadAt::hints`] (or those of
/// [`FileDecoderBuilder::with_io_hints`](crate::FileDecoderBuilder::with_io_hints)), and
/// each round of physical reads goes to [`ReadAt::read_ranges`]. A failed
/// prefetch is declined and read again when needed; a failed required read
/// ends the read with its error. After an error the iterator ends.
#[derive(Debug)]
pub struct ParquetReader<R> {
    source: R,
    decoder: FileDecoder,
    dispatcher: SyncDispatcher,
    done: bool,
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

impl<R: ReadAt> ParquetReader<R> {
    /// Opens `source` and reads every column of every row with the default
    /// settings.
    pub fn open(source: R) -> Result<Self> {
        let metadata = ReaderMetadata::open(&source, OpenConfig::default())?;
        FileDecoderBuilder::new(metadata).build_reader(source)
    }

    /// A reader that runs `decoder` over `source`.
    pub fn from_decoder(source: R, mut decoder: FileDecoder) -> Self {
        let source_hints = source.hints();
        decoder.set_default_io_hints(source_hints);
        let settings = decoder.settings();
        let hints = settings.io_hints.unwrap_or(source_hints);
        let budget = IoBudget {
            max_buffered_bytes: settings.prefetch_bytes,
            ..IoBudget::default()
        };
        Self {
            source,
            decoder,
            dispatcher: SyncDispatcher::new(hints, budget),
            done: false,
        }
    }

    /// The schema of the batches.
    pub fn schema(&self) -> &SchemaRef {
        self.decoder.schema()
    }

    /// The native schema of the batches returned by [`Self::next_ir_batch`].
    pub fn ir_schema(&self) -> &Arc<IrSchema> {
        self.decoder.ir_schema()
    }

    /// The metadata of the file.
    pub fn metadata(&self) -> &ReaderMetadata {
        self.decoder.metadata()
    }

    /// The counters of the read so far.
    pub fn metrics(&self) -> DecodeMetrics {
        self.decoder.metrics()
    }

    /// The source.
    pub fn into_inner(self) -> R {
        self.source
    }

    /// Reads the next native batch using the same cursor as the Arrow iterator.
    pub fn next_ir_batch(&mut self) -> Option<Result<IrBatch>> {
        self.next_with(FileDecoder::poll_ir_batch)
    }

    fn step<T>(
        &mut self,
        poll: fn(&mut FileDecoder) -> Result<PollDecode<T>>,
    ) -> Result<Option<T>> {
        loop {
            match poll(&mut self.decoder)? {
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

    fn next_with<T>(
        &mut self,
        poll: fn(&mut FileDecoder) -> Result<PollDecode<T>>,
    ) -> Option<Result<T>> {
        if self.done {
            return None;
        }
        let next = self.step(poll).transpose();
        if !matches!(next, Some(Ok(_))) {
            self.done = true;
        }
        next
    }
}

impl<R: ReadAt> Iterator for ParquetReader<R> {
    type Item = Result<RecordBatch>;

    fn next(&mut self) -> Option<Self::Item> {
        self.next_with(FileDecoder::poll_batch)
    }
}
