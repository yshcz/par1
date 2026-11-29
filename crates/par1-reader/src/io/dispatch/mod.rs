//! Synchronous I/O dispatcher ([`SyncDispatcher`]) used by
//! [`ParquetReader`](crate::ParquetReader) and
//! [`ReaderMetadata::open`](crate::ReaderMetadata::open) to run one I/O round
//! between a [`Requester`], an [`IoScheduler`], and a [`ReadAt`] source.

use std::io;

use bytes::Bytes;
use par1_format::errors::{ParquetError, Result};

use super::{
    IoBudget, IoHints, IoIntent, IoRequest, IoScheduler, PhysicalRead, ReadAt, RequestId,
};

/// The side of the request protocol a sync loop answers: a decoder or a
/// loader.
pub(crate) trait Requester {
    /// Appends the requests made since the last call.
    fn drain_requests(&mut self, out: &mut Vec<IoRequest>);
    /// Answers a request with its bytes.
    fn complete(&mut self, id: RequestId, data: Bytes) -> Result<()>;
    /// Declines a prefetch.
    fn decline(&mut self, id: RequestId) -> Result<()>;
    /// Reports that a request failed.
    fn fail(&mut self, id: RequestId, error: io::Error);
    /// The completed bytes it holds, for the prefetch budget.
    fn buffered_bytes(&self) -> u64;
}

/// The state of a sync I/O dispatcher between rounds.
#[derive(Debug)]
pub(crate) struct SyncDispatcher {
    scheduler: IoScheduler,
    requests: Vec<IoRequest>,
    reads: Vec<PhysicalRead>,
    completed: Vec<(RequestId, Bytes)>,
    declined: Vec<RequestId>,
    failed: Vec<(RequestId, IoIntent)>,
    /// Rounds in a row that handed out no read.
    idle_rounds: u32,
}

impl SyncDispatcher {
    pub(crate) fn new(hints: IoHints, budget: IoBudget) -> Self {
        Self {
            scheduler: IoScheduler::new(hints, budget),
            requests: Vec::new(),
            reads: Vec::new(),
            completed: Vec::new(),
            declined: Vec::new(),
            failed: Vec::new(),
            idle_rounds: 0,
        }
    }

    /// Tells the dispatcher that the decoder made progress without I/O (it
    /// returned a batch or skipped a row group).
    pub(crate) fn progressed(&mut self) {
        self.idle_rounds = 0;
    }

    /// One round of I/O, for a decoder that says it needs I/O: hands its
    /// requests to the scheduler, reads what the scheduler hands out, and
    /// answers the decoder.
    ///
    /// Every read of a round completes within it, so nothing is in flight
    /// when a round starts. A round that reads nothing (the scheduler declined
    /// what it had, or there was nothing) is allowed once, so that the
    /// decoder can ask again as required; a second one in a row is an error,
    /// so that a decoder that waits for nothing, or keeps asking for
    /// prefetches the scheduler declines, cannot spin forever.
    ///
    /// A failed read fails only the requests it served, through the
    /// decoder's `fail`: a failed prefetch does not end the read.
    /// [`ReadAt::read_ranges`] fails as a whole, so when it does, each range
    /// is read again on its own to find which ones fail.
    pub(crate) fn round<S, D>(&mut self, source: &S, decoder: &mut D) -> Result<()>
    where
        S: ReadAt + ?Sized,
        D: Requester,
    {
        decoder.drain_requests(&mut self.requests);
        self.scheduler.enqueue(self.requests.drain(..))?;
        self.scheduler
            .next_reads(decoder.buffered_bytes(), &mut self.reads);
        self.scheduler.drain_declined(&mut self.declined);
        for id in self.declined.drain(..) {
            decoder.decline(id)?;
        }
        if self.reads.is_empty() {
            self.idle_rounds += 1;
            if self.idle_rounds >= 2 {
                return Err(ParquetError::General(
                    "The decoder waits for I/O, and two rounds in a row read nothing for it"
                        .to_string(),
                ));
            }
            return Ok(());
        }
        self.idle_rounds = 0;

        let ranges: Vec<_> = self.reads.iter().map(|r| r.range.clone()).collect();
        let data: Vec<io::Result<Bytes>> = match source.read_ranges(&ranges) {
            Ok(data) if data.len() == ranges.len() => data.into_iter().map(Ok).collect(),
            Ok(data) => {
                return Err(ParquetError::General(format!(
                    "read_ranges returned {} buffers for {} ranges",
                    data.len(),
                    ranges.len()
                )));
            }
            Err(_) => ranges.iter().map(|r| source.read_at(r.clone())).collect(),
        };
        for (read, bytes) in self.reads.drain(..).zip(data) {
            let result = bytes
                .map_err(ParquetError::Io)
                .and_then(|bytes| self.scheduler.complete(read.id, bytes, &mut self.completed));
            if let Err(e) = result {
                self.scheduler.fail(read.id, &mut self.failed)?;
                fail_all(decoder, &mut self.failed, read_error(e));
            }
        }
        for (id, bytes) in self.completed.drain(..) {
            decoder.complete(id, bytes)?;
        }
        Ok(())
    }
}

/// The I/O error of a read that failed or returned a buffer of the wrong
/// length.
fn read_error(e: ParquetError) -> io::Error {
    match e {
        ParquetError::Io(e) => e,
        ParquetError::EOF(message) => io::Error::new(io::ErrorKind::UnexpectedEof, message),
        e => io::Error::new(io::ErrorKind::InvalidData, e.to_string()),
    }
}

/// Fails every request of `failed` with `error` (the first one gets it, the
/// others a copy of its kind and message).
fn fail_all<D: Requester>(
    decoder: &mut D,
    failed: &mut Vec<(RequestId, IoIntent)>,
    error: io::Error,
) {
    let copies: Vec<io::Error> = failed
        .iter()
        .skip(1)
        .map(|_| io::Error::new(error.kind(), error.to_string()))
        .collect();
    let errors = std::iter::once(error).chain(copies);
    for ((id, _), error) in failed.drain(..).zip(errors) {
        decoder.fail(id, error);
    }
}

#[cfg(test)]
mod tests;
