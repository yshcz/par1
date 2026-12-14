//! Synchronous ([`SyncDispatcher`]) and asynchronous ([`AsyncDispatcher`]) I/O
//! dispatchers bridging a [`Requester`], an [`IoScheduler`], and a [`ReadAt`]
//! or [`AsyncReadAt`] source.

use std::fmt;
use std::future::poll_fn;
use std::io;
use std::ops::Range;
use std::task::{Context, Poll};

use bytes::Bytes;
use par1_format::errors::{ParquetError, Result};

use super::{
    AsyncReadAt, FetchId, IoBudget, IoFetch, IoFuture, IoHints, IoIntent, IoRequest, IoScheduler,
    ReadAt, RequestId,
};

/// A state machine driven by a dispatcher (such as
/// [`FileDecoder`](crate::FileDecoder) or
/// [`MetadataDecoder`](crate::MetadataDecoder)) that emits [`IoRequest`]s and
/// receives their outcomes.
///
/// The dispatcher drains newly emitted requests with [`Self::drain_requests`]
/// and answers each [`RequestId`] once via [`Self::complete`],
/// [`Self::decline`], or [`Self::fail`].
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

/// Shared scheduler state and reusable scratch buffers for [`SyncDispatcher`]
/// and [`AsyncDispatcher`].
#[derive(Debug)]
struct DispatchCore {
    scheduler: IoScheduler,
    requests: Vec<IoRequest>,
    fetches: Vec<IoFetch>,
    ranges: Vec<Range<u64>>,
    completed: Vec<(RequestId, Bytes)>,
    declined: Vec<RequestId>,
    failed: Vec<(RequestId, IoIntent)>,
    /// Consecutive completed rounds that neither launched nor settled a fetch.
    idle_rounds: u32,
}

impl DispatchCore {
    fn new(hints: IoHints, budget: IoBudget) -> Self {
        Self {
            scheduler: IoScheduler::new(hints, budget),
            requests: Vec::new(),
            fetches: Vec::new(),
            ranges: Vec::new(),
            completed: Vec::new(),
            declined: Vec::new(),
            failed: Vec::new(),
            idle_rounds: 0,
        }
    }

    fn progressed(&mut self) {
        self.idle_rounds = 0;
    }

    /// Drains new requests from `decoder` into the scheduler.
    fn enqueue_from<D: Requester>(&mut self, decoder: &mut D) -> Result<()> {
        self.requests.clear();
        decoder.drain_requests(&mut self.requests);
        self.scheduler.enqueue(self.requests.drain(..))
    }

    /// Pulls the next batch of fetches from the scheduler and forwards any
    /// declined prefetch ids to `decoder`. Returns whether at least one
    /// prefetch was declined.
    ///
    /// If `decoder.decline` fails, any fetches already handed out by the
    /// scheduler are aborted so `fetches` stays empty and scheduler in-flight
    /// accounting remains consistent.
    fn plan_fetches<D: Requester>(&mut self, decoder: &mut D) -> Result<bool> {
        debug_assert!(self.fetches.is_empty());

        self.scheduler
            .next_fetches(decoder.buffered_bytes(), &mut self.fetches);

        self.scheduler.drain_declined(&mut self.declined);

        let any_declined = !self.declined.is_empty();

        let mut decline_err = None;
        for id in self.declined.drain(..) {
            if let Err(e) = decoder.decline(id) {
                decline_err = Some(e);
                break;
            }
        }

        if let Some(e) = decline_err {
            self.abort_fetches();
            return Err(e);
        }

        Ok(any_declined)
    }

    /// Copies the byte ranges of `fetches` into `ranges`.
    fn fill_ranges(&mut self) {
        self.ranges.clear();
        self.ranges
            .extend(self.fetches.iter().map(|f| f.range.clone()));
    }

    /// Fails all unlaunched entries in `fetches` inside the scheduler so none
    /// leak as in-flight after a fatal protocol or source error.
    fn abort_fetches(&mut self) {
        for fetch in self.fetches.drain(..) {
            let _ = self.scheduler.fail(fetch.id, &mut self.failed);
            self.failed.clear();
        }
    }

    /// Delivers buffered completed request slices to `decoder`. Returns
    /// whether at least one request was delivered.
    fn deliver_completed<D: Requester>(&mut self, decoder: &mut D) -> Result<bool> {
        let any = !self.completed.is_empty();
        for (id, bytes) in self.completed.drain(..) {
            decoder.complete(id, bytes)?;
        }
        Ok(any)
    }

    /// Records a round that made no fetch progress and errors on the second
    /// one in a row so a waiting decoder cannot spin forever.
    fn record_idle(&mut self) -> Result<()> {
        self.idle_rounds += 1;
        if self.idle_rounds >= 2 {
            return Err(ParquetError::general(
                "The decoder waits for I/O, and two rounds in a row read nothing for it"
                    .to_string(),
            ));
        }
        Ok(())
    }
}

/// The state of a sync I/O dispatcher between rounds.
#[derive(Debug)]
pub(crate) struct SyncDispatcher {
    core: DispatchCore,
}

impl SyncDispatcher {
    pub(crate) fn new(hints: IoHints, budget: IoBudget) -> Self {
        Self {
            core: DispatchCore::new(hints, budget),
        }
    }

    /// Tells the dispatcher that the decoder made progress without I/O (it
    /// returned a batch or skipped a row group).
    pub(crate) fn progressed(&mut self) {
        self.core.progressed();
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
        self.core.enqueue_from(decoder)?;
        self.core.plan_fetches(decoder)?;
        if self.core.fetches.is_empty() {
            return self.core.record_idle();
        }
        self.core.idle_rounds = 0;

        self.core.fill_ranges();
        let data: Vec<io::Result<Bytes>> = match source.read_ranges(&self.core.ranges) {
            Ok(data) if data.len() == self.core.ranges.len() => data.into_iter().map(Ok).collect(),
            Ok(data) => {
                let got = data.len();
                let want = self.core.ranges.len();
                self.core.abort_fetches();
                return Err(ParquetError::general_fmt(format_args!(
                    "read_ranges returned {got} buffers for {want} ranges"
                )));
            }
            Err(_) => self
                .core
                .ranges
                .iter()
                .map(|r| source.read_at(r.clone()))
                .collect(),
        };
        for (fetch, bytes) in self.core.fetches.drain(..).zip(data) {
            settle_fetch(
                &mut self.core.scheduler,
                &mut self.core.completed,
                &mut self.core.failed,
                fetch.id,
                bytes,
                decoder,
            )?;
        }
        self.core.deliver_completed(decoder)?;
        Ok(())
    }
}

/// The state of an async, pipelining I/O dispatcher between polls.
///
/// Active fetch futures live directly inside the dispatcher rather than on an
/// `async fn` stack frame, so dropping the future returned by
/// [`AsyncDispatcher::round`] (for example inside `select!`) cancels nothing
/// and preserves every in-flight [`FetchId`] for the next poll.
pub(crate) struct AsyncDispatcher {
    core: DispatchCore,
    /// In-flight fetches matching the scheduler's in-flight set 1:1.
    in_flight: Vec<(FetchId, IoFuture<Bytes>)>,
}

impl fmt::Debug for AsyncDispatcher {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AsyncDispatcher")
            .field("scheduler", &self.core.scheduler)
            .field("in_flight", &self.in_flight.len())
            .field("idle_rounds", &self.core.idle_rounds)
            .finish_non_exhaustive()
    }
}

impl AsyncDispatcher {
    pub(crate) fn new(hints: IoHints, budget: IoBudget) -> Self {
        Self {
            core: DispatchCore::new(hints, budget),
            in_flight: Vec::new(),
        }
    }

    /// Tells the dispatcher that the decoder made progress without I/O (it
    /// returned a batch or skipped a row group).
    pub(crate) fn progressed(&mut self) {
        self.core.progressed();
    }

    /// Drives one async I/O round to completion.
    ///
    /// Cancellation-safe: dropping this future while pending retains all
    /// active fetches in `self`.
    pub(crate) async fn round<S, D>(&mut self, source: &S, decoder: &mut D) -> Result<()>
    where
        S: AsyncReadAt + ?Sized,
        D: Requester,
    {
        poll_fn(|cx| self.poll_round(cx, source, decoder)).await
    }

    /// Polls in-flight fetches out of order, enqueues new requests from
    /// `decoder`, refills free scheduler slots via [`AsyncReadAt::read_ranges`],
    /// and polls each newly launched future once so pending futures register
    /// `cx.waker()`.
    ///
    /// Returns [`Poll::Ready(Ok(()))`](Poll::Ready) once at least one request
    /// has been completed, failed, or declined (so the decoder can advance or
    /// re-issue a declined prefetch as required), or once nothing is in flight.
    /// Returns [`Poll::Pending`] while fetches remain in flight and none
    /// produced a decoder callback on this poll; pending polls never trigger
    /// idle-spin detection.
    pub(crate) fn poll_round<S, D>(
        &mut self,
        cx: &mut Context<'_>,
        source: &S,
        decoder: &mut D,
    ) -> Poll<Result<()>>
    where
        S: AsyncReadAt + ?Sized,
        D: Requester,
    {
        let mut settled = false;
        let mut answered = false;
        let mut launched = false;
        let mut declined = false;

        let (s, a) = match self.poll_in_flight(cx, 0, decoder) {
            Ok(outcome) => outcome,
            Err(e) => return Poll::Ready(Err(e)),
        };
        settled |= s;
        answered |= a;

        if let Err(e) = self.core.enqueue_from(decoder) {
            return Poll::Ready(Err(e));
        }

        loop {
            match self.core.plan_fetches(decoder) {
                Ok(d) => declined |= d,
                Err(e) => return Poll::Ready(Err(e)),
            }
            if self.core.fetches.is_empty() {
                break;
            }
            let new_start = self.in_flight.len();
            if let Err(e) = self.launch_fetches(source) {
                return Poll::Ready(Err(e));
            }
            launched = true;

            let (s, a) = match self.poll_in_flight(cx, new_start, decoder) {
                Ok(outcome) => outcome,
                Err(e) => return Poll::Ready(Err(e)),
            };
            settled |= s;
            answered |= a;
            if !s {
                break;
            }
        }

        if settled || launched {
            self.core.idle_rounds = 0;
        }

        if answered || declined {
            if !settled
                && !launched
                && let Err(e) = self.core.record_idle()
            {
                return Poll::Ready(Err(e));
            }
            return Poll::Ready(Ok(()));
        }

        if self.in_flight.is_empty() {
            return Poll::Ready(self.core.record_idle());
        }

        self.core.idle_rounds = 0;
        Poll::Pending
    }

    /// Starts futures for every planned entry in `core.fetches` and moves them
    /// into `in_flight`.
    fn launch_fetches<S: AsyncReadAt + ?Sized>(&mut self, source: &S) -> Result<()> {
        self.core.fill_ranges();

        let futures = source.read_ranges(&self.core.ranges);

        if futures.len() != self.core.fetches.len() {
            let got = futures.len();
            let want = self.core.fetches.len();
            self.core.abort_fetches();
            return Err(ParquetError::general_fmt(format_args!(
                "read_ranges returned {got} futures for {want} ranges"
            )));
        }

        self.in_flight.reserve(futures.len());

        for (fetch, fut) in self.core.fetches.drain(..).zip(futures) {
            self.in_flight.push((fetch.id, fut));
        }

        Ok(())
    }

    /// Polls `self.in_flight[start..]` once with `cx`, settling and delivering
    /// any ready fetch immediately so `decoder.buffered_bytes()` stays exact
    /// before the next refill. Returns `(any_settled, any_answered)`.
    fn poll_in_flight<D: Requester>(
        &mut self,
        cx: &mut Context<'_>,
        start: usize,
        decoder: &mut D,
    ) -> Result<(bool, bool)> {
        let mut settled = false;
        let mut answered = false;
        let mut i = start;
        while i < self.in_flight.len() {
            match self.in_flight[i].1.as_mut().poll(cx) {
                Poll::Pending => i += 1,
                Poll::Ready(bytes) => {
                    let (id, fut) = self.in_flight.swap_remove(i);
                    drop(fut);

                    settled = true;

                    answered |= settle_fetch(
                        &mut self.core.scheduler,
                        &mut self.core.completed,
                        &mut self.core.failed,
                        id,
                        bytes,
                        decoder,
                    )?;

                    answered |= self.core.deliver_completed(decoder)?;
                }
            }
        }

        Ok((settled, answered))
    }
}

/// Completes or fails `id` in `scheduler`, immediately notifying `decoder.fail`
/// on I/O or buffer-length error and appending completed slices to `completed`.
/// Returns whether any request was failed in `decoder`.
fn settle_fetch<D: Requester>(
    scheduler: &mut IoScheduler,
    completed: &mut Vec<(RequestId, Bytes)>,
    failed: &mut Vec<(RequestId, IoIntent)>,
    id: FetchId,
    bytes: io::Result<Bytes>,
    decoder: &mut D,
) -> Result<bool> {
    let result = bytes
        .map_err(ParquetError::io)
        .and_then(|bytes| scheduler.complete(id, bytes, completed));

    if let Err(e) = result {
        scheduler.fail(id, failed)?;
        let any_failed = !failed.is_empty();
        fail_all(decoder, failed, read_error(e));
        return Ok(any_failed);
    }

    Ok(false)
}

/// The I/O error of a read that failed or returned a buffer of the wrong
/// length.
fn read_error(e: ParquetError) -> io::Error {
    use par1_format::errors::ParquetErrorKind;
    match e.kind() {
        ParquetErrorKind::Io(_) => match e.into_kind() {
            ParquetErrorKind::Io(io) => io,
            _ => unreachable!(),
        },
        ParquetErrorKind::EOF(_) => match e.into_kind() {
            ParquetErrorKind::EOF(message) => {
                io::Error::new(io::ErrorKind::UnexpectedEof, message.into_owned())
            }
            _ => unreachable!(),
        },
        _ => io::Error::new(io::ErrorKind::InvalidData, e.to_string()),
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

const _: () = {
    const fn assert_send_unpin<T: Send + Unpin>() {}
    assert_send_unpin::<SyncDispatcher>();
    assert_send_unpin::<AsyncDispatcher>();
};

#[cfg(test)]
mod tests;
