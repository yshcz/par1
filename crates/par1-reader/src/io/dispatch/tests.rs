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
    let mut h = IoHints::LOCAL;
    h.coalesce_gap = 0;
    h.concurrency = concurrency;
    h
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
    let mut hints = local(8);
    hints.coalesce_gap = 64;
    let mut dispatcher = SyncDispatcher::new(hints, IoBudget::default());
    dispatcher.round(&source, &mut fake).unwrap();
    assert_eq!(fake.completed[&r], data().slice(0..100));
    assert_eq!(fake.failed, [(p, io::ErrorKind::ConnectionReset)]);
    assert_eq!(dispatcher.scheduler.committed_bytes(), 0);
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
    let budget = IoBudget {
        max_buffered_bytes: 0,
        ..IoBudget::default()
    };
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
