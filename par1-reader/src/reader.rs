//! The sync front end: [`ArrowReader`], an iterator of record batches that
//! drives a [`FileDecoder`] over a [`ReadAt`] source.

use arrow_array::RecordBatch;
use arrow_schema::SchemaRef;
use bytes::Bytes;
use par1_format::errors::{ParquetError, Result};

use crate::decoder::{DecodeMetrics, FileDecoder, IoRequest, PollDecode, RequestId};
use crate::io::{IoBudget, IoPlanner, PhysicalRead, ReadAt};
use crate::metadata::{OpenOptions, ReaderMetadata};
use crate::settings::ReadBuilder;

/// Reads record batches from a [`ReadAt`] source on the calling thread.
///
/// The decoder's requests go through an [`IoPlanner`] with the source's
/// [`ReadAt::hints`] (or those of
/// [`ReadBuilder::with_io_hints`](crate::ReadBuilder::with_io_hints)), and
/// each round of physical reads goes to [`ReadAt::read_ranges`]. After an
/// error the iterator ends.
#[derive(Debug)]
pub struct ArrowReader<R> {
    source: R,
    decoder: FileDecoder,
    planner: IoPlanner,
    requests: Vec<IoRequest>,
    reads: Vec<PhysicalRead>,
    completed: Vec<(RequestId, Bytes)>,
    declined: Vec<RequestId>,
    done: bool,
}

impl<R: ReadAt> ArrowReader<R> {
    /// Opens `source` and reads every column of every row with the default
    /// settings.
    pub fn open(source: R) -> Result<Self> {
        let metadata = ReaderMetadata::open(&source, OpenOptions::default())?;
        ReadBuilder::new(metadata).build_reader(source)
    }

    /// A reader that runs `decoder` over `source`.
    pub fn from_decoder(source: R, decoder: FileDecoder) -> Self {
        let settings = decoder.settings();
        let hints = settings.io_hints.unwrap_or_else(|| source.hints());
        let budget = IoBudget {
            max_buffered_bytes: settings.prefetch_bytes,
            ..IoBudget::default()
        };
        Self {
            source,
            decoder,
            planner: IoPlanner::new(hints, budget),
            requests: Vec::new(),
            reads: Vec::new(),
            completed: Vec::new(),
            declined: Vec::new(),
            done: false,
        }
    }

    /// The schema of the batches.
    pub fn schema(&self) -> &SchemaRef {
        self.decoder.schema()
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

    /// One round of I/O: hands the decoder's requests to the planner, reads
    /// what it hands out, and answers the decoder.
    fn pump(&mut self) -> Result<()> {
        self.decoder.drain_requests(&mut self.requests);
        self.planner.enqueue(self.requests.drain(..))?;
        let buffered = self.decoder.memory_usage().buffered_compressed_bytes;
        self.planner.next_reads(buffered, &mut self.reads);
        self.planner.drain_declined(&mut self.declined);
        if self.reads.is_empty() && self.declined.is_empty() {
            return Err(ParquetError::General(
                "The decoder waits for I/O it did not request".to_string(),
            ));
        }
        for id in self.declined.drain(..) {
            self.decoder.decline(id)?;
        }
        if self.reads.is_empty() {
            return Ok(());
        }
        let ranges: Vec<_> = self.reads.iter().map(|r| r.range.clone()).collect();
        let data = self.source.read_ranges(&ranges)?;
        if data.len() != ranges.len() {
            return Err(ParquetError::General(format!(
                "read_ranges returned {} buffers for {} ranges",
                data.len(),
                ranges.len()
            )));
        }
        for (read, bytes) in self.reads.drain(..).zip(data) {
            self.planner.complete(read.id, bytes, &mut self.completed)?;
        }
        for (id, bytes) in self.completed.drain(..) {
            self.decoder.complete(id, bytes)?;
        }
        Ok(())
    }

    fn step(&mut self) -> Result<Option<RecordBatch>> {
        loop {
            match self.decoder.poll_batch()? {
                PollDecode::Ready(batch) => return Ok(Some(batch)),
                PollDecode::RowGroupSkipped { .. } => {}
                PollDecode::NeedIo => self.pump()?,
                PollDecode::Finished => return Ok(None),
            }
        }
    }
}

impl<R: ReadAt> Iterator for ArrowReader<R> {
    type Item = Result<RecordBatch>;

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
