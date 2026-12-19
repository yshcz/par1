use std::collections::HashMap;
use std::ops::Range;

use super::*;
use crate::io::RangeKind;

/// A requester that asks for what it is given and records the answers.
#[derive(Default)]
struct Fake {
    to_request: Vec<IoRequest>,
    /// Asks for a new prefetch of this range whenever one is declined.
    reissue_declined: Option<Range<u64>>,
    completed: HashMap<RequestId, Bytes>,
    declined: Vec<RequestId>,
    failed: Vec<(RequestId, io::ErrorKind)>,
}

fn request(range: Range<u64>, intent: IoIntent) -> IoRequest {
    IoRequest {
        id: RequestId::fresh(),
        range,
        intent,
        priority: 0,
        kind: RangeKind::DataPage,
        row_group: None,
        column: None,
        page: None,
    }
}

impl Requester for Fake {
    fn drain_requests(&mut self, out: &mut Vec<IoRequest>) {
        out.append(&mut self.to_request);
    }

    fn complete(&mut self, id: RequestId, data: Bytes) -> Result<()> {
        assert!(self.completed.insert(id, data).is_none());
        Ok(())
    }

    fn decline(&mut self, id: RequestId) -> Result<()> {
        self.declined.push(id);
        if let Some(range) = self.reissue_declined.clone() {
            self.to_request.push(request(range, IoIntent::Prefetch));
        }
        Ok(())
    }

    fn fail(&mut self, id: RequestId, error: io::Error) {
        self.failed.push((id, error.kind()));
    }

    fn buffered_bytes(&self) -> u64 {
        0
    }
}

/// Bytes whose reads of a range that touches `bad` fail; `read_ranges`
/// then fails as a whole. `short` ranges come back one byte short.
struct Flaky {
    data: Bytes,
    bad: Range<u64>,
    short: Option<Range<u64>>,
}

impl ReadAt for Flaky {
    fn size(&self) -> io::Result<u64> {
        Ok(self.data.len() as u64)
    }

    fn read_at(&self, range: Range<u64>) -> io::Result<Bytes> {
        if range.start < self.bad.end && self.bad.start < range.end {
            return Err(io::Error::new(io::ErrorKind::ConnectionReset, "flaky"));
        }
        let bytes = self.data.read_at(range.clone())?;
        if self.short.as_ref() == Some(&range) {
            return Ok(bytes.slice(1..));
        }
        Ok(bytes)
    }
}

fn data() -> Bytes {
    (0..1000u32).map(|i| i as u8).collect::<Vec<u8>>().into()
}

fn local(concurrency: usize) -> IoHints {
    IoHints::LOCAL
        .with_coalesce_gap(0)
        .with_concurrency(concurrency)
}

#[test]
fn an_adjacent_failed_prefetch_fails_only_itself() {
    let source = Flaky {
        data: data(),
        bad: 105..106,
        short: None,
    };
    let required = request(0..100, IoIntent::Required);
    let prefetch = request(100..120, IoIntent::Prefetch);
    let (r, p) = (required.id, prefetch.id);
    let mut fake = Fake {
        to_request: vec![required, prefetch],
        ..Fake::default()
    };
    let hints = local(8).with_coalesce_gap(64);
    let mut dispatcher = SyncDispatcher::new(hints, IoBudget::default());
    dispatcher.round(&source, &mut fake).unwrap();
    assert_eq!(fake.completed[&r], data().slice(0..100));
    assert_eq!(fake.failed, [(p, io::ErrorKind::ConnectionReset)]);
    assert_eq!(dispatcher.core.scheduler.committed_bytes(), 0);
}

#[test]
fn a_short_buffer_fails_its_requests() {
    let source = Flaky {
        data: data(),
        bad: 0..0,
        short: Some(200..300),
    };
    let a = request(200..300, IoIntent::Required);
    let b = request(250..260, IoIntent::Prefetch);
    let c = request(700..710, IoIntent::Required);
    let ids = (a.id, b.id, c.id);
    let mut fake = Fake {
        to_request: vec![a, b, c],
        ..Fake::default()
    };
    let mut dispatcher = SyncDispatcher::new(local(8), IoBudget::default());
    dispatcher.round(&source, &mut fake).unwrap();
    // `b` lies inside the required read of `a`, which serves it.
    let mut failed = fake.failed.clone();
    failed.sort();
    let mut want = vec![
        (ids.0, io::ErrorKind::UnexpectedEof),
        (ids.1, io::ErrorKind::UnexpectedEof),
    ];
    want.sort();
    assert_eq!(failed, want);
    assert_eq!(fake.completed[&ids.2], data().slice(700..710));
}

#[test]
fn a_round_without_reads_is_an_error_the_second_time() {
    let source = data();
    let mut fake = Fake::default();
    let mut dispatcher = SyncDispatcher::new(local(8), IoBudget::default());
    dispatcher.round(&source, &mut fake).unwrap();
    assert!(dispatcher.round(&source, &mut fake).is_err());

    // Progress in between resets the count.
    let mut dispatcher = SyncDispatcher::new(local(8), IoBudget::default());
    dispatcher.round(&source, &mut fake).unwrap();
    dispatcher.progressed();
    dispatcher.round(&source, &mut fake).unwrap();
    fake.to_request.push(request(0..10, IoIntent::Required));
    dispatcher.round(&source, &mut fake).unwrap();
    dispatcher.round(&source, &mut fake).unwrap();
    assert!(dispatcher.round(&source, &mut fake).is_err());
}

#[test]
fn reissued_declined_prefetches_do_not_spin() {
    let source = data();
    let budget = IoBudget::new().with_max_buffered_bytes(0);
    let mut fake = Fake {
        to_request: vec![request(0..100, IoIntent::Prefetch)],
        reissue_declined: Some(0..100),
        ..Fake::default()
    };
    let mut dispatcher = SyncDispatcher::new(local(8), budget);
    dispatcher.round(&source, &mut fake).unwrap();
    assert_eq!(fake.declined.len(), 1);
    assert!(dispatcher.round(&source, &mut fake).is_err());
    assert_eq!(fake.declined.len(), 2);
}

#[derive(Default)]
struct SyncWrongLen;

impl ReadAt for SyncWrongLen {
    fn size(&self) -> io::Result<u64> {
        Ok(1000)
    }

    fn read_at(&self, _range: Range<u64>) -> io::Result<Bytes> {
        unreachable!("wrong-length Ok response must not fall back to read_at")
    }

    fn read_ranges(&self, _ranges: &[Range<u64>]) -> io::Result<Vec<Bytes>> {
        Ok(Vec::new())
    }
}

#[test]
fn sync_read_ranges_wrong_len_cleans_up_scheduler() {
    let mut fake = Fake {
        to_request: vec![request(0..10, IoIntent::Required)],
        ..Fake::default()
    };
    let mut dispatcher = SyncDispatcher::new(local(8), IoBudget::default());
    let err = dispatcher.round(&SyncWrongLen, &mut fake).unwrap_err();
    assert!(matches!(
        err.kind(),
        par1_format::errors::ParquetErrorKind::General(_)
    ));
    assert!(dispatcher.core.fetches.is_empty());
    assert_eq!(dispatcher.core.scheduler.in_flight_count(), 0);
    assert_eq!(dispatcher.core.scheduler.committed_bytes(), 0);
    dispatcher.core.scheduler.assert_invariants();
}

use std::future::Future;
use std::pin::{Pin, pin};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Wake, Waker};

struct CountingWaker(AtomicUsize);

impl CountingWaker {
    fn new() -> (Arc<Self>, Waker) {
        let counter = Arc::new(Self(AtomicUsize::new(0)));
        let waker = Waker::from(Arc::clone(&counter));
        (counter, waker)
    }

    fn count(&self) -> usize {
        self.0.load(Ordering::SeqCst)
    }
}

impl Wake for CountingWaker {
    fn wake(self: Arc<Self>) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}

struct SlotState {
    range: Range<u64>,
    result: Option<io::Result<Bytes>>,
    waker: Option<Waker>,
    polls: usize,
    completed: bool,
    dropped: bool,
}

#[derive(Default)]
struct ManualSourceInner {
    slots: Vec<Arc<Mutex<SlotState>>>,
    /// Pre-seeded results matched by exact range (FIFO across matches).
    immediate: Vec<(Range<u64>, io::Result<Bytes>)>,
    /// When set, `read_ranges` returns this many fewer/extra futures on the
    /// next call only.
    wrong_len_once: Option<usize>,
}

#[derive(Clone, Default)]
struct ManualSource {
    size: u64,
    inner: Arc<Mutex<ManualSourceInner>>,
}

impl ManualSource {
    fn new(size: u64) -> Self {
        Self {
            size,
            inner: Arc::new(Mutex::new(ManualSourceInner::default())),
        }
    }

    fn seed_immediate(&self, range: Range<u64>, result: io::Result<Bytes>) {
        self.inner.lock().unwrap().immediate.push((range, result));
    }

    fn set_wrong_len_once(&self, len: usize) {
        self.inner.lock().unwrap().wrong_len_once = Some(len);
    }

    fn len(&self) -> usize {
        self.inner.lock().unwrap().slots.len()
    }

    fn range(&self, idx: usize) -> Range<u64> {
        self.inner.lock().unwrap().slots[idx]
            .lock()
            .unwrap()
            .range
            .clone()
    }

    fn polls(&self, idx: usize) -> usize {
        self.inner.lock().unwrap().slots[idx].lock().unwrap().polls
    }

    fn is_dropped(&self, idx: usize) -> bool {
        self.inner.lock().unwrap().slots[idx]
            .lock()
            .unwrap()
            .dropped
    }

    fn resolve(&self, idx: usize, result: io::Result<Bytes>) {
        let slot = Arc::clone(&self.inner.lock().unwrap().slots[idx]);
        let waker = {
            let mut guard = slot.lock().unwrap();
            assert!(guard.result.is_none(), "slot {idx} resolved twice");
            guard.result = Some(result);
            guard.waker.take()
        };
        if let Some(waker) = waker {
            waker.wake();
        }
    }
}

struct ManualFuture {
    slot: Arc<Mutex<SlotState>>,
}

impl Future for ManualFuture {
    type Output = io::Result<Bytes>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let mut guard = self.slot.lock().unwrap();
        assert!(!guard.completed, "future polled after Poll::Ready");
        guard.polls += 1;
        if let Some(result) = guard.result.take() {
            guard.completed = true;
            return Poll::Ready(result);
        }
        guard.waker = Some(cx.waker().clone());
        Poll::Pending
    }
}

impl Drop for ManualFuture {
    fn drop(&mut self) {
        self.slot.lock().unwrap().dropped = true;
    }
}

impl AsyncReadAt for ManualSource {
    fn size(&self) -> IoFuture<u64> {
        let size = self.size;
        Box::pin(std::future::ready(Ok(size)))
    }

    fn read_at(&self, range: Range<u64>) -> IoFuture<Bytes> {
        let mut inner = self.inner.lock().unwrap();
        let immediate = inner
            .immediate
            .iter()
            .position(|(r, _)| r == &range)
            .map(|pos| inner.immediate.remove(pos).1);
        let slot = Arc::new(Mutex::new(SlotState {
            range,
            result: immediate,
            waker: None,
            polls: 0,
            completed: false,
            dropped: false,
        }));
        inner.slots.push(Arc::clone(&slot));
        Box::pin(ManualFuture { slot })
    }

    fn read_ranges(&self, ranges: &[Range<u64>]) -> Vec<IoFuture<Bytes>> {
        let wrong_len = self.inner.lock().unwrap().wrong_len_once.take();
        if let Some(len) = wrong_len {
            return (0..len)
                .map(|_| Box::pin(std::future::ready(Ok(Bytes::new()))) as IoFuture<Bytes>)
                .collect();
        }
        ranges.iter().map(|r| self.read_at(r.clone())).collect()
    }
}

/// An immediately-ready `AsyncReadAt` backed by `Bytes`.
struct ReadyBytes(Bytes);

impl AsyncReadAt for ReadyBytes {
    fn size(&self) -> IoFuture<u64> {
        let len = self.0.len() as u64;
        Box::pin(std::future::ready(Ok(len)))
    }

    fn read_at(&self, range: Range<u64>) -> IoFuture<Bytes> {
        Box::pin(std::future::ready(self.0.read_at(range)))
    }
}

#[derive(Default)]
struct AsyncFake {
    inner: Fake,
    track_buffered: bool,
    buffered: u64,
    fail_decline: bool,
}

impl Requester for AsyncFake {
    fn drain_requests(&mut self, out: &mut Vec<IoRequest>) {
        self.inner.drain_requests(out);
    }

    fn complete(&mut self, id: RequestId, data: Bytes) -> Result<()> {
        if self.track_buffered {
            self.buffered += data.len() as u64;
        }
        self.inner.complete(id, data)
    }

    fn decline(&mut self, id: RequestId) -> Result<()> {
        if self.fail_decline {
            return Err(ParquetError::general_fmt(format_args!(
                "cannot decline {id:?}"
            )));
        }
        self.inner.decline(id)
    }

    fn fail(&mut self, id: RequestId, error: io::Error) {
        self.inner.fail(id, error);
    }

    fn buffered_bytes(&self) -> u64 {
        self.buffered
    }
}

fn assert_dispatcher_consistent(d: &AsyncDispatcher) {
    assert!(d.core.fetches.is_empty());
    assert!(d.core.completed.is_empty());
    assert!(d.core.declined.is_empty());
    assert!(d.core.failed.is_empty());
    assert_eq!(d.in_flight.len(), d.core.scheduler.in_flight_count());
    d.core.scheduler.assert_invariants();
}

#[test]
fn async_ready_source_completes_without_pending() {
    let bytes = data();
    let source = ReadyBytes(bytes.clone());
    let r1 = request(0..50, IoIntent::Required);
    let r2 = request(10..10, IoIntent::Required);
    let r3 = request(200..260, IoIntent::Prefetch);
    let (id1, id2, id3) = (r1.id, r2.id, r3.id);
    let mut fake = Fake {
        to_request: vec![r1, r2, r3],
        ..Fake::default()
    };
    let mut dispatcher = AsyncDispatcher::new(local(2), IoBudget::default());
    let (_counter, waker) = CountingWaker::new();
    let mut cx = Context::from_waker(&waker);

    {
        let fut = pin!(dispatcher.round(&source, &mut fake));
        match fut.poll(&mut cx) {
            Poll::Ready(Ok(())) => {}
            other => panic!("expected Ready(Ok(())), got {other:?}"),
        }
    }

    assert_eq!(fake.completed[&id1], bytes.slice(0..50));
    assert_eq!(fake.completed[&id2], Bytes::new());
    assert_eq!(fake.completed[&id3], bytes.slice(200..260));
    assert_eq!(dispatcher.core.scheduler.committed_bytes(), 0);
    assert_dispatcher_consistent(&dispatcher);
}

#[test]
fn async_out_of_order_completion_and_immediate_refill() {
    let bytes = data();
    let source = ManualSource::new(bytes.len() as u64);
    let a = request(0..100, IoIntent::Required);
    let b = request(200..300, IoIntent::Required);
    let c = request(400..500, IoIntent::Required);
    let (id_a, id_b, id_c) = (a.id, b.id, c.id);
    let mut fake = Fake {
        to_request: vec![a, b, c],
        ..Fake::default()
    };
    let mut dispatcher = AsyncDispatcher::new(local(2), IoBudget::default());
    let (wakes, waker) = CountingWaker::new();
    let mut cx = Context::from_waker(&waker);

    // Poll 1: launches A and B (concurrency = 2), polls each once, returns Pending.
    assert!(matches!(
        dispatcher.poll_round(&mut cx, &source, &mut fake),
        Poll::Pending
    ));
    assert_eq!(source.len(), 2);
    assert_eq!(source.range(0), 0..100);
    assert_eq!(source.range(1), 200..300);
    assert_eq!(source.polls(0), 1);
    assert_eq!(source.polls(1), 1);
    assert_dispatcher_consistent(&dispatcher);

    // Resolve B out of order: wakes task.
    source.resolve(1, Ok(bytes.slice(200..300)));
    assert_eq!(wakes.count(), 1);

    // Poll 2: delivers B, immediately refills slot with C, polls C once,
    // and does not double-poll A within this round.
    assert!(matches!(
        dispatcher.poll_round(&mut cx, &source, &mut fake),
        Poll::Ready(Ok(()))
    ));
    assert_eq!(fake.completed.len(), 1);
    assert_eq!(fake.completed[&id_b], bytes.slice(200..300));
    assert!(source.is_dropped(1));
    assert_eq!(source.len(), 3);
    assert_eq!(source.range(2), 400..500);
    assert_eq!(source.polls(0), 2);
    assert_eq!(source.polls(2), 1);
    assert_eq!(dispatcher.in_flight.len(), 2);
    assert_dispatcher_consistent(&dispatcher);

    // Resolve C next, then A.
    source.resolve(2, Ok(bytes.slice(400..500)));
    assert!(matches!(
        dispatcher.poll_round(&mut cx, &source, &mut fake),
        Poll::Ready(Ok(()))
    ));
    assert_eq!(fake.completed[&id_c], bytes.slice(400..500));
    assert_eq!(dispatcher.in_flight.len(), 1);
    assert_dispatcher_consistent(&dispatcher);

    source.resolve(0, Ok(bytes.slice(0..100)));
    assert!(matches!(
        dispatcher.poll_round(&mut cx, &source, &mut fake),
        Poll::Ready(Ok(()))
    ));
    assert_eq!(fake.completed[&id_a], bytes.slice(0..100));
    assert_eq!(dispatcher.in_flight.len(), 0);
    assert_eq!(dispatcher.core.scheduler.committed_bytes(), 0);
    assert_dispatcher_consistent(&dispatcher);
}

#[test]
fn async_pending_polls_do_not_trigger_idle_error() {
    let bytes = data();
    let source = ManualSource::new(bytes.len() as u64);
    let r = request(0..40, IoIntent::Required);
    let id = r.id;
    let mut fake = Fake {
        to_request: vec![r],
        ..Fake::default()
    };
    let mut dispatcher = AsyncDispatcher::new(local(4), IoBudget::default());
    let (_wakes, waker) = CountingWaker::new();
    let mut cx = Context::from_waker(&waker);

    for _ in 0..10 {
        assert!(matches!(
            dispatcher.poll_round(&mut cx, &source, &mut fake),
            Poll::Pending
        ));
    }
    assert_eq!(source.polls(0), 10);

    source.resolve(0, Ok(bytes.slice(0..40)));
    assert!(matches!(
        dispatcher.poll_round(&mut cx, &source, &mut fake),
        Poll::Ready(Ok(()))
    ));
    assert_eq!(fake.completed[&id], bytes.slice(0..40));
    assert_dispatcher_consistent(&dispatcher);
}

#[test]
fn async_idle_rounds_allow_one_then_error() {
    let source = ReadyBytes(data());
    let mut fake = Fake::default();
    let (_wakes, waker) = CountingWaker::new();
    let mut cx = Context::from_waker(&waker);

    let mut dispatcher = AsyncDispatcher::new(local(8), IoBudget::default());
    assert!(matches!(
        dispatcher.poll_round(&mut cx, &source, &mut fake),
        Poll::Ready(Ok(()))
    ));
    assert!(matches!(
        dispatcher.poll_round(&mut cx, &source, &mut fake),
        Poll::Ready(Err(_))
    ));

    // Progress and real fetches both reset the idle counter.
    let mut dispatcher = AsyncDispatcher::new(local(8), IoBudget::default());
    assert!(matches!(
        dispatcher.poll_round(&mut cx, &source, &mut fake),
        Poll::Ready(Ok(()))
    ));
    dispatcher.progressed();
    assert!(matches!(
        dispatcher.poll_round(&mut cx, &source, &mut fake),
        Poll::Ready(Ok(()))
    ));
    fake.to_request.push(request(0..10, IoIntent::Required));
    assert!(matches!(
        dispatcher.poll_round(&mut cx, &source, &mut fake),
        Poll::Ready(Ok(()))
    ));
    assert!(matches!(
        dispatcher.poll_round(&mut cx, &source, &mut fake),
        Poll::Ready(Ok(()))
    ));
    assert!(matches!(
        dispatcher.poll_round(&mut cx, &source, &mut fake),
        Poll::Ready(Err(_))
    ));
}

#[test]
fn async_reissued_declined_prefetches_do_not_spin() {
    let budget = IoBudget::new().with_max_buffered_bytes(0);
    let (_wakes, waker) = CountingWaker::new();
    let mut cx = Context::from_waker(&waker);

    // With nothing in flight.
    let source = ReadyBytes(data());
    let mut fake = Fake {
        to_request: vec![request(0..100, IoIntent::Prefetch)],
        reissue_declined: Some(0..100),
        ..Fake::default()
    };
    let mut dispatcher = AsyncDispatcher::new(local(8), budget);
    assert!(matches!(
        dispatcher.poll_round(&mut cx, &source, &mut fake),
        Poll::Ready(Ok(()))
    ));
    assert_eq!(fake.declined.len(), 1);
    assert!(matches!(
        dispatcher.poll_round(&mut cx, &source, &mut fake),
        Poll::Ready(Err(_))
    ));
    assert_eq!(fake.declined.len(), 2);

    // While an unrelated required fetch stays pending in flight, declined
    // prefetches stay Pending instead of spinning or falsely tripping the
    // idle-round error; once in-flight I/O completes and leaves nothing in
    // flight, consecutive declined-prefetch rounds still trip the error.
    let bytes = data();
    let manual = ManualSource::new(bytes.len() as u64);
    let req = request(0..50, IoIntent::Required);
    let req_id = req.id;
    let mut fake = Fake {
        to_request: vec![req],
        reissue_declined: Some(100..200),
        ..Fake::default()
    };
    let mut dispatcher = AsyncDispatcher::new(local(8), budget);
    assert!(matches!(
        dispatcher.poll_round(&mut cx, &manual, &mut fake),
        Poll::Pending
    ));
    fake.to_request.push(request(100..200, IoIntent::Prefetch));
    for expected_declines in 1..=3 {
        assert!(matches!(
            dispatcher.poll_round(&mut cx, &manual, &mut fake),
            Poll::Pending
        ));
        assert_eq!(fake.declined.len(), expected_declines);
        assert_eq!(dispatcher.core.idle_rounds, 0);
    }

    // Complete the required fetch: delivers it cleanly, draining in_flight.
    manual.resolve(0, Ok(bytes.slice(0..50)));
    assert!(matches!(
        dispatcher.poll_round(&mut cx, &manual, &mut fake),
        Poll::Ready(Ok(()))
    ));
    assert_eq!(fake.completed[&req_id], bytes.slice(0..50));
    assert!(dispatcher.in_flight.is_empty());

    // Now nothing is in flight: two consecutive declined-prefetch rounds fail.
    let before = fake.declined.len();
    assert!(matches!(
        dispatcher.poll_round(&mut cx, &manual, &mut fake),
        Poll::Ready(Ok(()))
    ));
    assert_eq!(fake.declined.len(), before + 1);
    assert!(matches!(
        dispatcher.poll_round(&mut cx, &manual, &mut fake),
        Poll::Ready(Err(_))
    ));
    assert_eq!(fake.declined.len(), before + 2);
    assert_dispatcher_consistent(&dispatcher);
}

#[test]
fn async_declined_prefetch_while_in_flight_waits_for_completion_then_upgrades() {
    let bytes = data();
    let source = ManualSource::new(bytes.len() as u64);
    let budget = IoBudget::new().with_max_buffered_bytes(0);
    let req = request(0..50, IoIntent::Required);
    let req_id = req.id;
    let pref = request(100..150, IoIntent::Prefetch);
    let pref_id = pref.id;
    let mut fake = Fake {
        to_request: vec![req, pref],
        ..Fake::default()
    };
    let mut dispatcher = AsyncDispatcher::new(local(4), budget);
    let (_wakes, waker) = CountingWaker::new();
    let mut cx = Context::from_waker(&waker);

    // Launches the required fetch, forwards the declined prefetch to the
    // decoder, and stays Pending until the in-flight required fetch answers.
    assert!(matches!(
        dispatcher.poll_round(&mut cx, &source, &mut fake),
        Poll::Pending
    ));
    assert_eq!(fake.declined, [pref_id]);
    assert_eq!(source.len(), 1);
    assert_eq!(dispatcher.in_flight.len(), 1);
    assert_eq!(dispatcher.core.idle_rounds, 0);

    // Once the required fetch completes, poll_round returns Ready so the
    // decoder can upgrade the declined range to Required.
    source.resolve(0, Ok(bytes.slice(0..50)));
    assert!(matches!(
        dispatcher.poll_round(&mut cx, &source, &mut fake),
        Poll::Ready(Ok(()))
    ));
    assert_eq!(fake.completed[&req_id], bytes.slice(0..50));
    assert!(dispatcher.in_flight.is_empty());

    let upgraded = request(100..150, IoIntent::Required);
    let upgraded_id = upgraded.id;
    fake.to_request.push(upgraded);
    assert!(matches!(
        dispatcher.poll_round(&mut cx, &source, &mut fake),
        Poll::Pending
    ));
    assert_eq!(source.len(), 2);
    assert_eq!(source.range(1), 100..150);
    assert_eq!(dispatcher.in_flight.len(), 1);

    source.resolve(1, Ok(bytes.slice(100..150)));
    assert!(matches!(
        dispatcher.poll_round(&mut cx, &source, &mut fake),
        Poll::Ready(Ok(()))
    ));
    assert_eq!(fake.completed[&upgraded_id], bytes.slice(100..150));
    assert_dispatcher_consistent(&dispatcher);
}

#[test]
fn async_failed_prefetch_isolated_without_retrying_siblings() {
    let bytes = data();
    let source = ManualSource::new(bytes.len() as u64);
    source.seed_immediate(0..100, Ok(bytes.slice(0..100)));
    source.seed_immediate(
        100..120,
        Err(io::Error::new(io::ErrorKind::ConnectionReset, "flaky")),
    );
    let required = request(0..100, IoIntent::Required);
    let prefetch = request(100..120, IoIntent::Prefetch);
    let (r, p) = (required.id, prefetch.id);
    let mut fake = Fake {
        to_request: vec![required, prefetch],
        ..Fake::default()
    };
    let hints = local(8).with_coalesce_gap(64);
    let mut dispatcher = AsyncDispatcher::new(hints, IoBudget::default());
    let (_wakes, waker) = CountingWaker::new();
    let mut cx = Context::from_waker(&waker);

    assert!(matches!(
        dispatcher.poll_round(&mut cx, &source, &mut fake),
        Poll::Ready(Ok(()))
    ));
    // Per-range futures isolate failure directly without re-issuing reads.
    assert_eq!(source.len(), 2);
    assert_eq!(fake.completed[&r], bytes.slice(0..100));
    assert_eq!(fake.failed, [(p, io::ErrorKind::ConnectionReset)]);
    assert_eq!(dispatcher.core.scheduler.committed_bytes(), 0);
    assert_dispatcher_consistent(&dispatcher);
}

#[test]
fn async_short_and_oversized_buffers_fail_affected_fetch_only() {
    let bytes = data();
    let source = ManualSource::new(bytes.len() as u64);
    source.seed_immediate(100..200, Ok(bytes.slice(100..199))); // 1 byte short
    source.seed_immediate(300..350, Ok(bytes.slice(300..351))); // 1 byte too long
    source.seed_immediate(500..520, Ok(bytes.slice(500..520))); // exact

    let short_req = request(100..200, IoIntent::Required);
    let short_inner = request(120..130, IoIntent::Prefetch);
    let over_req = request(300..350, IoIntent::Required);
    let ok_req = request(500..520, IoIntent::Required);
    let ids = (short_req.id, short_inner.id, over_req.id, ok_req.id);
    let mut fake = Fake {
        to_request: vec![short_req, short_inner, over_req, ok_req],
        ..Fake::default()
    };
    let mut dispatcher = AsyncDispatcher::new(local(8), IoBudget::default());
    let (_wakes, waker) = CountingWaker::new();
    let mut cx = Context::from_waker(&waker);

    assert!(matches!(
        dispatcher.poll_round(&mut cx, &source, &mut fake),
        Poll::Ready(Ok(()))
    ));

    let mut failed = fake.failed.clone();
    failed.sort();
    let mut want = vec![
        (ids.0, io::ErrorKind::UnexpectedEof),
        (ids.1, io::ErrorKind::UnexpectedEof),
        (ids.2, io::ErrorKind::InvalidData),
    ];
    want.sort();
    assert_eq!(failed, want);
    assert_eq!(fake.completed[&ids.3], bytes.slice(500..520));
    assert_eq!(dispatcher.core.scheduler.committed_bytes(), 0);
    assert_dispatcher_consistent(&dispatcher);
}

#[test]
fn async_read_ranges_wrong_len_cleans_up_scheduler() {
    let bytes = data();
    let source = ManualSource::new(bytes.len() as u64);
    let first = request(0..50, IoIntent::Required);
    let first_id = first.id;
    let mut fake = Fake {
        to_request: vec![first],
        ..Fake::default()
    };
    let mut dispatcher = AsyncDispatcher::new(local(4), IoBudget::default());
    let (_wakes, waker) = CountingWaker::new();
    let mut cx = Context::from_waker(&waker);

    // One valid fetch already in flight.
    assert!(matches!(
        dispatcher.poll_round(&mut cx, &source, &mut fake),
        Poll::Pending
    ));
    assert_dispatcher_consistent(&dispatcher);

    // Next batch returns wrong future count; new fetches are aborted while the
    // existing in-flight fetch stays tracked consistently.
    source.set_wrong_len_once(0);
    fake.to_request.push(request(100..150, IoIntent::Required));
    fake.to_request.push(request(200..250, IoIntent::Required));
    let err = match dispatcher.poll_round(&mut cx, &source, &mut fake) {
        Poll::Ready(Err(e)) => e,
        other => panic!("expected Ready(Err), got {other:?}"),
    };
    assert!(matches!(
        err.kind(),
        par1_format::errors::ParquetErrorKind::General(_)
    ));
    assert_eq!(dispatcher.in_flight.len(), 1);
    assert_dispatcher_consistent(&dispatcher);

    // Existing fetch can still complete cleanly.
    source.resolve(0, Ok(bytes.slice(0..50)));
    assert!(matches!(
        dispatcher.poll_round(&mut cx, &source, &mut fake),
        Poll::Ready(Ok(()))
    ));
    assert_eq!(fake.completed[&first_id], bytes.slice(0..50));
    assert_eq!(dispatcher.core.scheduler.committed_bytes(), 0);
    assert_dispatcher_consistent(&dispatcher);
}

#[test]
fn async_cancellation_safety_preserves_in_flight_fetches() {
    let bytes = data();
    let source = ManualSource::new(bytes.len() as u64);
    let a = request(0..50, IoIntent::Required);
    let b = request(100..150, IoIntent::Required);
    let (id_a, id_b) = (a.id, b.id);
    let mut fake = Fake {
        to_request: vec![a, b],
        ..Fake::default()
    };
    let mut dispatcher = AsyncDispatcher::new(local(4), IoBudget::default());

    let (wakes1, waker1) = CountingWaker::new();
    let mut cx1 = Context::from_waker(&waker1);
    {
        let mut fut = pin!(dispatcher.round(&source, &mut fake));
        assert!(matches!(fut.as_mut().poll(&mut cx1), Poll::Pending));
        // Drop `fut` mid-flight (simulating cancellation in `select!`).
    }
    assert!(!source.is_dropped(0));
    assert!(!source.is_dropped(1));
    assert_eq!(source.len(), 2);
    assert_dispatcher_consistent(&dispatcher);

    // Resolve A while no `round` future exists.
    source.resolve(0, Ok(bytes.slice(0..50)));
    assert_eq!(wakes1.count(), 1);

    // Start a fresh `round` with a new waker: delivers A, re-registers new
    // waker on B, and never duplicates either read.
    let (wakes2, waker2) = CountingWaker::new();
    let mut cx2 = Context::from_waker(&waker2);
    {
        let fut = pin!(dispatcher.round(&source, &mut fake));
        assert!(matches!(fut.poll(&mut cx2), Poll::Ready(Ok(()))));
    }
    assert_eq!(source.len(), 2);
    assert_eq!(fake.completed[&id_a], bytes.slice(0..50));
    assert_eq!(dispatcher.in_flight.len(), 1);

    source.resolve(1, Ok(bytes.slice(100..150)));
    assert_eq!(wakes2.count(), 1);
    {
        let fut = pin!(dispatcher.round(&source, &mut fake));
        assert!(matches!(fut.poll(&mut cx2), Poll::Ready(Ok(()))));
    }
    assert_eq!(fake.completed[&id_b], bytes.slice(100..150));
    assert_dispatcher_consistent(&dispatcher);
}

#[test]
fn async_split_read_pipelines_without_spurious_ready() {
    let bytes = data();
    let hints = local(1).with_max_fetch(100);
    let (_wakes, waker) = CountingWaker::new();
    let mut cx = Context::from_waker(&waker);

    // Async split path: intermediate split completions advance to the next
    // split and keep returning Pending until the whole logical request is done.
    let source = ManualSource::new(bytes.len() as u64);
    let r = request(0..250, IoIntent::Required);
    let id = r.id;
    let mut fake = Fake {
        to_request: vec![r],
        ..Fake::default()
    };
    let mut dispatcher = AsyncDispatcher::new(hints, IoBudget::default());

    assert!(matches!(
        dispatcher.poll_round(&mut cx, &source, &mut fake),
        Poll::Pending
    ));
    assert_eq!(source.len(), 1);
    assert_eq!(source.range(0), 0..100);

    source.resolve(0, Ok(bytes.slice(0..100)));
    assert!(matches!(
        dispatcher.poll_round(&mut cx, &source, &mut fake),
        Poll::Pending
    ));
    assert_eq!(source.len(), 2);
    assert_eq!(source.range(1), 100..200);
    assert!(fake.completed.is_empty());

    source.resolve(1, Ok(bytes.slice(100..200)));
    assert!(matches!(
        dispatcher.poll_round(&mut cx, &source, &mut fake),
        Poll::Pending
    ));
    assert_eq!(source.len(), 3);
    assert_eq!(source.range(2), 200..250);
    assert!(fake.completed.is_empty());

    source.resolve(2, Ok(bytes.slice(200..250)));
    assert!(matches!(
        dispatcher.poll_round(&mut cx, &source, &mut fake),
        Poll::Ready(Ok(()))
    ));
    assert_eq!(fake.completed[&id], bytes.slice(0..250));
    assert_dispatcher_consistent(&dispatcher);

    // Immediately-ready split path: all 3 splits finish in a single round.
    let ready_source = ReadyBytes(bytes.clone());
    let r = request(0..250, IoIntent::Required);
    let id = r.id;
    let mut fake = Fake {
        to_request: vec![r],
        ..Fake::default()
    };
    let mut dispatcher = AsyncDispatcher::new(hints, IoBudget::default());
    assert!(matches!(
        dispatcher.poll_round(&mut cx, &ready_source, &mut fake),
        Poll::Ready(Ok(()))
    ));
    assert_eq!(fake.completed[&id], bytes.slice(0..250));
    assert_dispatcher_consistent(&dispatcher);
}

#[test]
fn async_refill_sees_updated_buffered_bytes_after_delivery() {
    let bytes = data();
    let source = ManualSource::new(bytes.len() as u64);
    let req = request(0..100, IoIntent::Required);
    let pref = request(200..250, IoIntent::Prefetch);
    let (req_id, pref_id) = (req.id, pref.id);
    let mut fake = AsyncFake {
        inner: Fake {
            to_request: vec![req, pref],
            ..Fake::default()
        },
        track_buffered: true,
        buffered: 0,
        fail_decline: false,
    };
    let budget = IoBudget::new().with_max_buffered_bytes(100);
    // Concurrency 1 ensures `pref` stays queued until `req` completes.
    let mut dispatcher = AsyncDispatcher::new(local(1), budget);
    let (_wakes, waker) = CountingWaker::new();
    let mut cx = Context::from_waker(&waker);

    assert!(matches!(
        dispatcher.poll_round(&mut cx, &source, &mut fake),
        Poll::Pending
    ));
    assert_eq!(source.len(), 1);

    // Completing `req` delivers 100 bytes to `fake` before refilling, so
    // `buffered_bytes()` is now 100 and `pref` must be declined instead of
    // launched over budget.
    source.resolve(0, Ok(bytes.slice(0..100)));
    assert!(matches!(
        dispatcher.poll_round(&mut cx, &source, &mut fake),
        Poll::Ready(Ok(()))
    ));
    assert_eq!(fake.inner.completed[&req_id], bytes.slice(0..100));
    assert_eq!(fake.inner.declined, [pref_id]);
    assert_eq!(source.len(), 1);
    assert_dispatcher_consistent(&dispatcher);
}

#[test]
fn async_in_memory_bypass_mode() {
    let bytes = data();
    let source = ManualSource::new(bytes.len() as u64);
    let a = request(0..10, IoIntent::Required);
    let b = request(10..20, IoIntent::Required);
    let c = request(20..30, IoIntent::Prefetch);
    let (id_a, id_b, id_c) = (a.id, b.id, c.id);
    let mut fake = Fake {
        to_request: vec![a, b, c],
        ..Fake::default()
    };
    // Bypass ignores coalescing and concurrency=1, launching all three at once.
    let mut dispatcher = AsyncDispatcher::new(IoHints::IN_MEMORY, IoBudget::default());
    let (_wakes, waker) = CountingWaker::new();
    let mut cx = Context::from_waker(&waker);

    assert!(matches!(
        dispatcher.poll_round(&mut cx, &source, &mut fake),
        Poll::Pending
    ));
    assert_eq!(source.len(), 3);
    assert!(format!("{dispatcher:?}").contains("in_flight: 3"));
    assert_dispatcher_consistent(&dispatcher);

    source.resolve(2, Ok(bytes.slice(20..30)));
    source.resolve(0, Ok(bytes.slice(0..10)));
    assert!(matches!(
        dispatcher.poll_round(&mut cx, &source, &mut fake),
        Poll::Ready(Ok(()))
    ));
    assert_eq!(fake.completed[&id_a], bytes.slice(0..10));
    assert_eq!(fake.completed[&id_c], bytes.slice(20..30));
    assert_eq!(dispatcher.in_flight.len(), 1);

    source.resolve(1, Ok(bytes.slice(10..20)));
    assert!(matches!(
        dispatcher.poll_round(&mut cx, &source, &mut fake),
        Poll::Ready(Ok(()))
    ));
    assert_eq!(fake.completed[&id_b], bytes.slice(10..20));
    assert_dispatcher_consistent(&dispatcher);
}

#[test]
fn async_decline_error_aborts_unlaunched_fetches() {
    let source = ManualSource::new(1000);
    let mut fake = AsyncFake {
        inner: Fake {
            to_request: vec![
                request(0..50, IoIntent::Required),
                request(100..150, IoIntent::Prefetch),
            ],
            ..Fake::default()
        },
        fail_decline: true,
        ..AsyncFake::default()
    };
    let budget = IoBudget::new().with_max_buffered_bytes(0);
    let mut dispatcher = AsyncDispatcher::new(local(4), budget);
    let (_wakes, waker) = CountingWaker::new();
    let mut cx = Context::from_waker(&waker);

    let err = match dispatcher.poll_round(&mut cx, &source, &mut fake) {
        Poll::Ready(Err(e)) => e,
        other => panic!("expected Ready(Err), got {other:?}"),
    };
    assert!(matches!(
        err.kind(),
        par1_format::errors::ParquetErrorKind::General(_)
    ));
    assert_eq!(source.len(), 0);
    assert_eq!(dispatcher.in_flight.len(), 0);
    assert_eq!(dispatcher.core.scheduler.committed_bytes(), 0);
    assert_dispatcher_consistent(&dispatcher);
}
