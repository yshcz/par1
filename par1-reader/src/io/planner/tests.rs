#![expect(
    clippy::single_range_in_vec_init,
    reason = "lists of reads that hold one read"
)]

use std::collections::{HashMap, HashSet};

use super::*;
use crate::decoder::RangeKind;

fn request(id: u64, range: Range<u64>, intent: IoIntent, priority: u64) -> IoRequest {
    IoRequest {
        id: RequestId(id),
        range,
        intent,
        priority,
        kind: RangeKind::DataPage,
        row_group: None,
        column: None,
        page: None,
    }
}

fn required(id: u64, range: Range<u64>) -> IoRequest {
    request(id, range, IoIntent::Required, 0)
}

fn hints(coalesce_gap: u64, max_request: u64, concurrency: usize) -> IoHints {
    let mut h = IoHints::LOCAL;
    h.coalesce_gap = coalesce_gap;
    h.max_request = max_request;
    h.concurrency = concurrency;
    h
}

fn unlimited() -> IoBudget {
    IoBudget {
        max_in_flight_bytes: u64::MAX,
        max_buffered_bytes: u64::MAX,
        max_concurrency: usize::MAX,
    }
}

fn file(len: usize) -> Bytes {
    (0..len)
        .map(|i| (i % 251) as u8)
        .collect::<Vec<u8>>()
        .into()
}

fn ranges(reads: &[PhysicalRead]) -> Vec<Range<u64>> {
    reads.iter().map(|r| r.range.clone()).collect()
}

/// Completes `read` with the bytes of `data`.
fn complete(p: &mut IoPlanner, read: &PhysicalRead, data: &Bytes) -> Vec<(RequestId, Bytes)> {
    let mut out = Vec::new();
    let bytes = data.slice(read.range.start as usize..read.range.end as usize);
    p.complete(read.id, bytes, &mut out).unwrap();
    out
}

#[test]
fn neighbours_coalesce_within_the_gap() {
    let data = file(1000);
    let mut p = IoPlanner::new(hints(10, 1000, 8), unlimited());
    p.enqueue([
        required(0, 0..100),
        required(1, 110..200), // a gap of 10: joins
        required(2, 211..300), // a gap of 11: does not
        required(3, 300..300), // empty, adjacent: joins
        required(4, 250..260), // inside: joins
        required(5, 250..260), // the same range again
        required(6, 600..700),
        required(7, 650..680), // inside
    ])
    .unwrap();
    let mut reads = Vec::new();
    p.next_reads(0, &mut reads);
    assert_eq!(ranges(&reads), [0..200, 211..300, 600..700]);
    assert_eq!(p.in_flight_count(), 3);
    assert_eq!(p.in_flight_bytes(), 200 + 89 + 100);

    let mut got: HashMap<RequestId, Bytes> = HashMap::new();
    for read in reads.iter().rev() {
        for (id, bytes) in complete(&mut p, read, &data) {
            assert!(got.insert(id, bytes).is_none());
        }
    }
    assert_eq!(got.len(), 8);
    for (id, range) in [
        (0, 0..100),
        (1, 110..200),
        (4, 250..260),
        (5, 250..260),
        (7, 650..680),
    ] {
        assert_eq!(got[&RequestId(id)], data.slice(range));
    }
    assert!(got[&RequestId(3)].is_empty());
    assert_eq!((p.in_flight_count(), p.in_flight_bytes()), (0, 0));
}

#[test]
fn slices_share_the_read_buffer() {
    let data = file(100);
    let mut p = IoPlanner::new(hints(0, 100, 1), unlimited());
    p.enqueue([required(0, 10..20), required(1, 20..50)])
        .unwrap();
    let mut reads = Vec::new();
    p.next_reads(0, &mut reads);
    assert_eq!(ranges(&reads), [10..50]);
    let buffer = data.slice(10..50);
    let mut out = Vec::new();
    p.complete(reads[0].id, buffer.clone(), &mut out).unwrap();
    out.sort_by_key(|(id, _)| *id);
    assert_eq!(out[0].1.as_ptr(), buffer.as_ptr());
    assert_eq!(out[1].1.as_ptr(), buffer[10..].as_ptr());
}

#[test]
fn large_requests_are_split() {
    let data = file(1000);
    let mut p = IoPlanner::new(hints(0, 300, 2), unlimited());
    p.enqueue([
        required(0, 0..1000),
        required(1, 290..310),
        required(2, 50..60),
    ])
    .unwrap();
    let mut reads = Vec::new();
    p.next_reads(0, &mut reads);
    // Two in flight (the concurrency); the rest waits.
    assert_eq!(ranges(&reads), [0..300, 300..600]);
    let mut got = complete(&mut p, &reads[1], &data);
    assert!(got.is_empty(), "request 1 needs the first piece too");
    got.extend(complete(&mut p, &reads[0], &data));
    got.sort_by_key(|(id, _)| *id);
    assert_eq!(
        got,
        [
            (RequestId(1), data.slice(290..310)),
            (RequestId(2), data.slice(50..60))
        ]
    );

    let mut more = Vec::new();
    p.next_reads(0, &mut more);
    assert_eq!(ranges(&more), [600..900, 900..1000]);
    assert!(complete(&mut p, &more[1], &data).is_empty());
    assert_eq!(
        complete(&mut p, &more[0], &data),
        [(RequestId(0), data.slice(0..1000))]
    );
}

#[test]
fn coalescing_stops_at_the_request_limit() {
    let mut p = IoPlanner::new(hints(100, 250, 8), unlimited());
    p.enqueue((0..5).map(|i| required(i, i * 100..i * 100 + 50)))
        .unwrap();
    let mut reads = Vec::new();
    p.next_reads(0, &mut reads);
    assert_eq!(ranges(&reads), [0..250, 300..450]);
}

#[test]
fn required_goes_before_prefetch_and_priority_orders() {
    let mut p = IoPlanner::new(hints(0, 1000, 1), unlimited());
    p.enqueue([
        request(0, 0..10, IoIntent::Prefetch, 0),
        request(1, 500..510, IoIntent::Required, 9),
        request(2, 100..110, IoIntent::Required, 3),
    ])
    .unwrap();
    let data = file(1000);
    let mut order = Vec::new();
    loop {
        let mut reads = Vec::new();
        p.next_reads(0, &mut reads);
        if reads.is_empty() {
            break;
        }
        assert_eq!(reads.len(), 1, "concurrency 1");
        order.push(reads[0].range.clone());
        complete(&mut p, &reads[0], &data);
    }
    assert_eq!(order, [100..110, 500..510, 0..10]);
}

#[test]
fn the_byte_budget_holds_reads_back() {
    let budget = IoBudget {
        max_in_flight_bytes: 150,
        ..unlimited()
    };
    let mut p = IoPlanner::new(hints(0, 1000, 8), budget);
    p.enqueue([
        required(0, 0..100),
        required(1, 200..300),
        required(2, 400..1000),
    ])
    .unwrap();
    let data = file(1000);
    let mut reads = Vec::new();
    p.next_reads(0, &mut reads);
    assert_eq!(ranges(&reads), [0..100]);
    p.next_reads(0, &mut reads);
    assert_eq!(reads.len(), 1, "nothing more fits");
    complete(&mut p, &reads[0], &data);
    reads.clear();
    p.next_reads(0, &mut reads);
    assert_eq!(ranges(&reads), [200..300]);
    complete(&mut p, &reads[0], &data);
    reads.clear();
    // Larger than the budget, but nothing is in flight: it goes.
    p.next_reads(0, &mut reads);
    assert_eq!(ranges(&reads), [400..1000]);
}

#[test]
fn a_later_read_never_overtakes_the_rest_of_a_split_request() {
    let budget = IoBudget {
        max_in_flight_bytes: 250,
        ..unlimited()
    };
    let mut p = IoPlanner::new(hints(0, 100, 8), budget);
    p.enqueue([
        required(0, 0..300),
        request(1, 1000..1010, IoIntent::Required, 5),
    ])
    .unwrap();
    let data = file(1010);
    let mut reads = Vec::new();
    p.next_reads(0, &mut reads);
    // 10 more bytes would fit, but the third piece of request 0 comes first.
    assert_eq!(ranges(&reads), [0..100, 100..200]);
    complete(&mut p, &reads[0], &data);
    let mut more = Vec::new();
    p.next_reads(0, &mut more);
    // The third piece first, then the next request behind it.
    assert_eq!(ranges(&more), [200..300, 1000..1010]);
    complete(&mut p, &reads[1], &data);
    assert_eq!(
        complete(&mut p, &more[0], &data),
        [(RequestId(0), data.slice(0..300))]
    );
}

#[test]
fn prefetch_is_declined_under_memory_pressure() {
    let budget = IoBudget {
        max_in_flight_bytes: 1000,
        max_buffered_bytes: 500,
        max_concurrency: 8,
    };
    let mut p = IoPlanner::new(hints(0, 1000, 8), budget);
    p.enqueue([
        request(0, 0..100, IoIntent::Prefetch, 0),
        request(1, 200..300, IoIntent::Prefetch, 1),
        request(2, 400..2000, IoIntent::Prefetch, 2),
    ])
    .unwrap();
    let mut reads = Vec::new();
    p.next_reads(350, &mut reads);
    // 350 + 100 fits 500; 350 + 100 + 100 does not; 1600 exceeds the
    // in-flight budget on its own.
    assert_eq!(ranges(&reads), [0..100]);
    let mut declined = Vec::new();
    p.drain_declined(&mut declined);
    declined.sort();
    assert_eq!(declined, [RequestId(1), RequestId(2)]);
    // A declined id may be used again.
    p.enqueue([required(1, 200..300)]).unwrap();
}

#[test]
fn invalid_input_is_an_error_and_changes_nothing() {
    let mut p = IoPlanner::new(hints(0, 1000, 8), unlimited());
    p.enqueue([required(0, 0..10)]).unwrap();
    assert!(p.enqueue([required(1, 0..10), required(0, 5..6)]).is_err());
    assert!(p.enqueue([required(1, 0..10), required(1, 5..6)]).is_err());
    let (start, end) = (9, 3);
    assert!(p.enqueue([required(1, start..end)]).is_err());
    let mut reads = Vec::new();
    p.next_reads(0, &mut reads);
    assert_eq!(ranges(&reads), [0..10]);

    let mut out = Vec::new();
    assert!(
        p.complete(PhysicalReadId(99), Bytes::new(), &mut out)
            .is_err()
    );
    assert!(
        p.complete(reads[0].id, Bytes::from_static(b"short"), &mut out)
            .is_err()
    );
    assert!(out.is_empty());
    assert_eq!(p.in_flight_count(), 1);
    p.complete(reads[0].id, file(10), &mut out).unwrap();
    assert_eq!(out, [(RequestId(0), file(10))]);
    assert!(
        p.complete(reads[0].id, file(10), &mut out).is_err(),
        "completed twice"
    );
}

#[test]
fn in_memory_reads_each_request_at_once() {
    let mut p = IoPlanner::new(
        IoHints::IN_MEMORY,
        IoBudget {
            max_in_flight_bytes: 0,
            max_buffered_bytes: 0,
            max_concurrency: 1,
        },
    );
    p.enqueue([
        request(0, 0..10, IoIntent::Prefetch, 0),
        required(1, 10..20),
        required(2, 5..15),
    ])
    .unwrap();
    let mut reads = Vec::new();
    p.next_reads(u64::MAX, &mut reads);
    assert_eq!(ranges(&reads), [5..15, 10..20, 0..10]);
    let mut declined = Vec::new();
    p.drain_declined(&mut declined);
    assert!(declined.is_empty());
}

/// A deterministic random number generator for the model checks.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    fn chance(&mut self, percent: u64) -> bool {
        self.below(100) < percent
    }
}

/// Random requests through random hints and budgets, completed in random
/// order: every request gets exactly its bytes, exactly once, or (only a
/// prefetch) is declined once; the limits hold; the planner never stalls.
#[test]
fn model_check() {
    // How often the interesting cases came up, over all seeds.
    let (mut total_declined, mut split, mut coalesced) = (0, 0, 0);
    for seed in 0..4000 {
        let mut rng = Rng(seed);
        let size = rng.below(3000) as usize;
        let data = file(size);
        let size = size as u64;
        let in_memory = rng.chance(10);
        let mut h = hints(
            rng.below(300),
            1 + rng.below(700),
            1 + rng.below(5) as usize,
        );
        h.in_memory = in_memory;
        let budget = IoBudget {
            max_in_flight_bytes: rng.below(2500),
            max_buffered_bytes: rng.below(4000),
            max_concurrency: rng.below(6) as usize,
        };
        let concurrency = budget.max_concurrency.min(h.concurrency).max(1);
        let mut p = IoPlanner::new(h, budget);

        let n = rng.below(40);
        let mut requests: Vec<IoRequest> = Vec::new();
        for id in 0..n {
            let range = if !requests.is_empty() && rng.chance(15) {
                requests[rng.below(requests.len() as u64) as usize]
                    .range
                    .clone()
            } else {
                let start = rng.below(size + 1);
                let end = start + rng.below(size - start + 1).min(rng.below(900));
                start..end
            };
            let intent = if rng.chance(30) {
                IoIntent::Prefetch
            } else {
                IoIntent::Required
            };
            requests.push(request(id, range, intent, rng.below(10)));
        }
        let by_id: HashMap<RequestId, IoRequest> =
            requests.iter().map(|r| (r.id, r.clone())).collect();

        let mut to_enqueue = requests.into_iter().peekable();
        let mut in_flight: Vec<PhysicalRead> = Vec::new();
        let mut delivered: HashSet<RequestId> = HashSet::new();
        let mut declined: HashSet<RequestId> = HashSet::new();
        let mut out = Vec::new();
        let mut finished = |out: &mut Vec<(RequestId, Bytes)>,
                            declined_now: &mut Vec<RequestId>| {
            for (id, bytes) in out.drain(..) {
                let r = &by_id[&id];
                assert_eq!(
                    bytes,
                    data.slice(r.range.start as usize..r.range.end as usize)
                );
                assert!(
                    !declined.contains(&id) && delivered.insert(id),
                    "seed {seed}: {id:?} twice"
                );
            }
            for id in declined_now.drain(..) {
                assert_eq!(by_id[&id].intent, IoIntent::Prefetch, "seed {seed}");
                assert!(
                    !delivered.contains(&id) && declined.insert(id),
                    "seed {seed}: {id:?} twice"
                );
            }
        };
        let mut declined_now = Vec::new();
        for _step in 0..10_000 {
            let all_enqueued = to_enqueue.peek().is_none();
            if all_enqueued && in_flight.is_empty() {
                let mut reads = Vec::new();
                p.next_reads(rng.below(5000), &mut reads);
                p.drain_declined(&mut declined_now);
                finished(&mut out, &mut declined_now);
                if reads.is_empty() {
                    break;
                }
                in_flight.extend(reads);
                continue;
            }
            match rng.below(4) {
                0 if !all_enqueued => {
                    let k = 1 + rng.below(6);
                    let batch: Vec<_> = to_enqueue.by_ref().take(k as usize).collect();
                    p.enqueue(batch).unwrap();
                }
                1 => {
                    let before = in_flight.len();
                    let mut reads = Vec::new();
                    p.next_reads(rng.below(5000), &mut reads);
                    for r in &reads {
                        let covering = by_id
                            .values()
                            .filter(|q| {
                                q.range.start >= r.range.start && q.range.end <= r.range.end
                            })
                            .count();
                        coalesced += usize::from(covering > 1);
                        split +=
                            usize::from(by_id.values().any(|q| {
                                q.range.start < r.range.start && q.range.end > r.range.start
                            }));
                        assert!(r.range.end <= size, "seed {seed}");
                        assert!(r.range.end - r.range.start <= h.max_request.max(1) || in_memory);
                    }
                    // A read that serves only prefetches goes out once no
                    // required request waits.
                    let prefetch_only = reads.iter().any(|r| {
                        let group = &p.groups[&p.in_flight[&r.id].group];
                        group
                            .members
                            .iter()
                            .all(|m| by_id[&m.id].intent == IoIntent::Prefetch)
                    });
                    if prefetch_only && !in_memory {
                        assert!(
                            p.pending.iter().all(|r| r.intent == IoIntent::Prefetch),
                            "seed {seed}"
                        );
                        assert!(p.queued.iter().all(|q| !q.required), "seed {seed}");
                    }
                    in_flight.extend(reads);
                    assert_eq!(p.in_flight_count(), in_flight.len());
                    if !in_memory && in_flight.len() > before {
                        assert!(in_flight.len() <= concurrency, "seed {seed}");
                        assert!(
                            p.in_flight_bytes() <= budget.max_in_flight_bytes
                                || in_flight.len() == 1,
                            "seed {seed}"
                        );
                    }
                }
                _ if !in_flight.is_empty() => {
                    let read = in_flight.swap_remove(rng.below(in_flight.len() as u64) as usize);
                    let bytes = data.slice(read.range.start as usize..read.range.end as usize);
                    p.complete(read.id, bytes, &mut out).unwrap();
                }
                _ => {}
            }
            p.drain_declined(&mut declined_now);
            finished(&mut out, &mut declined_now);
        }
        assert!(
            in_flight.is_empty() && p.in_flight_count() == 0,
            "seed {seed}"
        );
        assert_eq!(p.in_flight_bytes(), 0, "seed {seed}");
        assert_eq!(
            delivered.len() + declined.len(),
            by_id.len(),
            "seed {seed}: stalled"
        );
        total_declined += declined.len();
        assert!(
            p.groups.is_empty() && p.pending.is_empty() && p.live.is_empty(),
            "seed {seed}"
        );
    }
    assert!(total_declined > 1000 && split > 1000 && coalesced > 1000);
}
