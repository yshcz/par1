#![expect(
    clippy::single_range_in_vec_init,
    reason = "lists of reads that hold one read"
)]

use std::collections::{HashMap, HashSet};

use super::*;
use crate::io::RangeKind;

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
fn complete(p: &mut IoScheduler, read: &PhysicalRead, data: &Bytes) -> Vec<(RequestId, Bytes)> {
    let mut out = Vec::new();
    let bytes = data.slice(read.range.start as usize..read.range.end as usize);
    p.complete(read.id, bytes, &mut out).unwrap();
    out
}

#[test]
fn neighbours_coalesce_within_the_gap() {
    let data = file(1000);
    let mut p = IoScheduler::new(hints(10, 1000, 8), unlimited());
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
fn remote_gap_must_be_small_relative_to_the_requested_bytes() {
    const KIB: u64 = 1024;
    const MIB: u64 = 1024 * KIB;
    for page in [8 * KIB, MIB] {
        let mut p = IoScheduler::new(IoHints::REMOTE, unlimited());
        let second = page + 512 * KIB..2 * page + 512 * KIB;
        p.enqueue([required(0, 0..page), required(1, second.clone())])
            .unwrap();
        let mut reads = Vec::new();
        p.next_reads(0, &mut reads);
        if page == MIB {
            // The positive gap is exactly 25% of the two pages combined.
            assert_eq!(ranges(&reads), [0..second.end]);
        } else {
            assert_eq!(ranges(&reads), [0..page, second]);
        }
    }
}

#[test]
fn both_directions_share_the_gap_budget_and_overlapping_bytes_count_once() {
    let mut p = IoScheduler::new(IoHints::REMOTE, unlimited());
    p.enqueue([
        request(0, 60..100, IoIntent::Required, 0), // seed in the middle
        request(1, 120..160, IoIntent::Required, 1), // 20 gap bytes, 80 useful
        request(2, 120..160, IoIntent::Required, 1), // duplicate gives no credit
        request(3, 130..160, IoIntent::Required, 1), // overlap gives no credit
        request(4, 42..52, IoIntent::Required, 1),  // 28 gap bytes, 90 useful: split
    ])
    .unwrap();
    let mut reads = Vec::new();
    p.next_reads(0, &mut reads);
    assert_eq!(ranges(&reads), [60..160, 42..52]);
}

#[test]
fn extending_prefetches_share_the_gap_budget() {
    let mut p = IoScheduler::new(IoHints::REMOTE, budget(u64::MAX, 0));
    p.enqueue([
        required(0, 100..140),
        prefetch(1, 150..160), // 10 gap bytes, 50 useful
        prefetch(2, 168..176), // 18 gap bytes, 58 useful: decline
    ])
    .unwrap();
    let mut reads = Vec::new();
    p.next_reads(0, &mut reads);
    assert_eq!(ranges(&reads), [100..160]);
    assert_eq!(drain(&mut p), [RequestId(2)]);
}

#[test]
fn prefetches_inside_an_existing_bridge_do_not_credit_it_back() {
    let mut p = IoScheduler::new(IoHints::REMOTE, budget(u64::MAX, 0));
    p.enqueue([
        required(0, 0..40),
        required(1, 60..100),
        prefetch(2, 40..60),   // the entire existing bridge
        prefetch(3, 50..90),   // overlaps the bridge and a required range
        prefetch(4, 108..118), // 28 charged gap bytes, 90 useful: decline
    ])
    .unwrap();
    let mut reads = Vec::new();
    p.next_reads(0, &mut reads);
    assert_eq!(ranges(&reads), [0..100]);
    assert_eq!(drain(&mut p), [RequestId(4)]);
    let mut got = complete(&mut p, &reads[0], &file(120));
    got.sort_unstable_by_key(|(id, _)| *id);
    assert_eq!(
        got.into_iter().map(|(id, _)| id).collect::<Vec<_>>(),
        [RequestId(0), RequestId(1), RequestId(2), RequestId(3)]
    );
}

#[test]
fn empty_ranges_do_not_pay_for_gap_bytes() {
    let mut p = IoScheduler::new(IoHints::REMOTE, unlimited());
    p.enqueue([required(0, 10..10), required(1, 11..11)])
        .unwrap();
    let mut reads = Vec::new();
    p.next_reads(0, &mut reads);
    assert_eq!(ranges(&reads), [10..10, 11..11]);
    assert_eq!(p.in_flight_bytes(), 0);
    for r in &reads {
        assert_eq!(complete(&mut p, r, &file(20)).len(), 1);
    }
    assert!(p.live.is_empty());
}

#[test]
fn density_comparison_handles_large_offsets_and_lengths() {
    let mut h = IoHints::REMOTE;
    h.coalesce_gap = u64::MAX;
    h.max_request = 0;
    let mut p = IoScheduler::new(h, unlimited());
    let n = 1 << 61;
    p.enqueue([required(0, n..5 * n - 1), required(1, 6 * n - 1..u64::MAX)])
        .unwrap();
    let mut reads = Vec::new();
    p.next_reads(0, &mut reads);
    assert_eq!(ranges(&reads), [n..u64::MAX]);
}

#[test]
fn oversized_seed_can_still_serve_contained_requests() {
    let mut h = IoHints::REMOTE;
    h.max_request = 0;
    let mut p = IoScheduler::new(h, budget(50, 0));
    p.enqueue([
        required(0, 0..100),
        required(1, 10..20),
        required(2, 100..101),
        prefetch(3, 20..30),
    ])
    .unwrap();
    let mut reads = Vec::new();
    p.next_reads(0, &mut reads);
    assert_eq!(ranges(&reads), [0..100]);
    assert_eq!(complete(&mut p, &reads[0], &file(101)).len(), 3);
    reads.clear();
    p.next_reads(0, &mut reads);
    assert_eq!(ranges(&reads), [100..101]);
}

#[test]
fn slices_share_the_read_buffer() {
    let data = file(100);
    let mut p = IoScheduler::new(hints(0, 100, 1), unlimited());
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
    let mut p = IoScheduler::new(hints(0, 300, 2), unlimited());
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
    let mut p = IoScheduler::new(hints(100, 250, 8), unlimited());
    p.enqueue((0..5).map(|i| required(i, i * 100..i * 100 + 50)))
        .unwrap();
    let mut reads = Vec::new();
    p.next_reads(0, &mut reads);
    assert_eq!(ranges(&reads), [0..250, 300..450]);
}

#[test]
fn required_goes_before_prefetch_and_priority_orders() {
    let mut p = IoScheduler::new(hints(0, 1000, 1), unlimited());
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
    let mut p = IoScheduler::new(hints(0, 1000, 8), budget);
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
    let mut p = IoScheduler::new(hints(0, 100, 8), budget);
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
    let mut p = IoScheduler::new(hints(0, 1000, 8), budget);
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
    let mut p = IoScheduler::new(hints(0, 1000, 8), unlimited());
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
    assert!(matches!(
        p.complete(reads[0].id, Bytes::from_static(b"short"), &mut out),
        Err(ParquetError::EOF(_))
    ));
    assert!(matches!(
        p.complete(reads[0].id, file(11), &mut out),
        Err(ParquetError::InvalidInput(_))
    ));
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
    let budget = IoBudget {
        max_in_flight_bytes: 0,
        max_buffered_bytes: 0,
        max_concurrency: 1,
    };
    let mut p = IoScheduler::new(IoHints::IN_MEMORY, budget);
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

fn prefetch(id: u64, range: Range<u64>) -> IoRequest {
    request(id, range, IoIntent::Prefetch, 0)
}

fn budget(max_in_flight_bytes: u64, max_buffered_bytes: u64) -> IoBudget {
    IoBudget {
        max_in_flight_bytes,
        max_buffered_bytes,
        max_concurrency: usize::MAX,
    }
}

fn drain(p: &mut IoScheduler) -> Vec<RequestId> {
    let mut out = Vec::new();
    p.drain_declined(&mut out);
    out.sort();
    out
}

/// The counters of the scheduler against its structures.
fn check_invariants(p: &IoScheduler) {
    let in_flight: u64 = p.in_flight.values().map(|piece| piece.len).sum();
    assert_eq!(p.in_flight_bytes, in_flight);
    let mut held = 0;
    let mut undelivered = 0;
    for (&id, g) in &p.groups {
        let pieces: u64 = g.pieces.keys().map(|&i| g.span.piece_bytes(i)).sum();
        assert_eq!(
            g.held,
            g.span.bytes_from(g.next_piece) + pieces,
            "group {id}"
        );
        held += g.held;
        let open = g.members.iter().filter(|m| !m.done).count();
        assert_eq!(g.undelivered, open);
        assert!(open > 0, "a group whose members are all done is dropped");
        undelivered += open;
        assert_eq!(
            p.ready.contains(&g.ready),
            g.next_piece < g.span.num_pieces,
            "group {id}"
        );
    }
    assert_eq!(p.held_bytes, held);
    assert_eq!(
        p.ready.len(),
        p.groups
            .values()
            .filter(|g| g.next_piece < g.span.num_pieces)
            .count()
    );
    for piece in p.in_flight.values() {
        if let Some(g) = p.groups.get(&piece.group) {
            assert!(piece.index < g.next_piece && !g.pieces.contains_key(&piece.index));
        }
    }
    for q in [&p.required, &p.prefetch] {
        assert_eq!(q.by_offset.len(), q.by_priority.len());
    }
    assert_eq!(
        p.live.len(),
        p.required.by_offset.len() + p.prefetch.by_offset.len() + undelivered
    );
}

#[test]
fn zero_hints_mean_no_limit_or_one() {
    // `max_request == 0`: no split.
    let mut p = IoScheduler::new(hints(0, 0, 0), unlimited());
    p.enqueue([required(0, 0..10_000), required(1, 20_000..30_000)])
        .unwrap();
    let mut reads = Vec::new();
    p.next_reads(0, &mut reads);
    // Concurrency 0 counts as 1.
    assert_eq!(ranges(&reads), [0..10_000]);
    assert_eq!(IoHints::LOCAL.max_request, 0);
    assert_eq!(IoHints::IN_MEMORY.max_request, 0);
}

/// Hands out, and completes (or fails, if longer than 1000 bytes), every
/// read of `p`; returns the requests delivered.
fn run_to_end(p: &mut IoScheduler) -> usize {
    let mut reads = Vec::new();
    let mut out = Vec::new();
    loop {
        p.next_reads(0, &mut reads);
        if reads.is_empty() {
            return out.len();
        }
        for r in std::mem::take(&mut reads) {
            let len = (r.range.end - r.range.start) as usize;
            if len > 1000 {
                p.fail(r.id, &mut Vec::new()).unwrap();
            } else {
                p.complete(r.id, Bytes::from(vec![0; len]), &mut out)
                    .unwrap();
            }
        }
    }
}

#[test]
fn planning_is_incremental() {
    // `n` separate required requests at once, 8 at a time.
    let at_once = |n: u64| -> u64 {
        let mut p = IoScheduler::new(hints(0, 0, 8), unlimited());
        p.enqueue((0..n).map(|i| required(i, i * 100..i * 100 + 10)))
            .unwrap();
        assert_eq!(run_to_end(&mut p) as u64, n);
        p.steps
    };
    // `n` required requests one after the other, each inside the start of
    // `n` long prefetches that no required read can take: each read looks
    // at a bounded number of them.
    let past_prefetches = |n: u64| -> u64 {
        let mut p = IoScheduler::new(hints(0, 0, 1), unlimited());
        p.enqueue((0..n).map(|i| prefetch(n + i, 50..u64::MAX / 2)))
            .unwrap();
        for i in 0..n {
            p.enqueue([required(i, 0..100)]).unwrap();
            let mut reads = Vec::new();
            p.next_reads(0, &mut reads);
            assert_eq!(ranges(&reads), [0..100]);
            let mut out = Vec::new();
            p.complete(reads[0].id, file(100), &mut out).unwrap();
            assert_eq!(out.len(), 1);
        }
        run_to_end(&mut p);
        assert!(p.live.is_empty());
        p.steps
    };
    for work in [&at_once as &dyn Fn(u64) -> u64, &past_prefetches] {
        let small = work(2_000);
        let large = work(16_000);
        // Linear work grows 8 times; quadratic work 64 times.
        assert!(
            large < small * 16,
            "{small} steps for 2000 requests, {large} for 16000"
        );
        assert!(large < 16_000 * 40, "{large} steps for 16000 requests");
    }
}

#[test]
fn the_prefetch_budget_counts_committed_bytes() {
    let data = file(1000);
    // Request A is 90 bytes in 10-byte pieces, one complete and held.
    let mut p = IoScheduler::new(hints(0, 10, 1), budget(1000, 100));
    p.enqueue([request(0, 0..90, IoIntent::Prefetch, 5)])
        .unwrap();
    let mut reads = Vec::new();
    p.next_reads(0, &mut reads);
    assert_eq!(ranges(&reads), [0..10]);
    assert!(complete(&mut p, &reads[0], &data).is_empty());
    assert_eq!(p.committed_bytes(), 90);
    // Prefetch B, needed sooner, does not fit beside the 90 bytes of A.
    p.enqueue([request(1, 200..290, IoIntent::Prefetch, 0)])
        .unwrap();
    reads.clear();
    p.next_reads(0, &mut reads);
    assert_eq!(drain(&mut p), [RequestId(1)]);
    assert_eq!(ranges(&reads), [10..20]);
    check_invariants(&p);
}

#[test]
fn a_required_request_never_makes_a_large_prefetch_required() {
    let mut p = IoScheduler::new(hints(100, 0, 8), budget(u64::MAX, 0));
    p.enqueue([prefetch(0, 0..1_000_000), required(1, 5..15)])
        .unwrap();
    let mut reads = Vec::new();
    p.next_reads(0, &mut reads);
    assert_eq!(ranges(&reads), [5..15]);
    assert_eq!(drain(&mut p), [RequestId(0)]);

    // Prefetches inside a required read, or past it by at most the gap,
    // are served by it; others are not.
    let data = file(1000);
    let mut p = IoScheduler::new(hints(100, 0, 8), budget(u64::MAX, 0));
    p.enqueue([
        required(0, 100..200),
        prefetch(1, 120..130),
        prefetch(2, 190..300),
        prefetch(3, 250..301),
        prefetch(4, 90..110),
    ])
    .unwrap();
    let mut reads = Vec::new();
    p.next_reads(0, &mut reads);
    assert_eq!(ranges(&reads), [100..300]);
    assert_eq!(drain(&mut p), [RequestId(3), RequestId(4)]);
    let mut got: Vec<RequestId> = complete(&mut p, &reads[0], &data)
        .into_iter()
        .map(|(id, bytes)| {
            let len = bytes.len();
            assert!(len > 0);
            id
        })
        .collect();
    got.sort();
    assert_eq!(got, [RequestId(0), RequestId(1), RequestId(2)]);
}

#[test]
fn coalesced_prefetches_fit_the_budget() {
    let mut p = IoScheduler::new(hints(0, 0, 8), budget(250, u64::MAX));
    p.enqueue((0..4).map(|i| prefetch(i, i * 100..i * 100 + 100)))
        .unwrap();
    let data = file(400);
    let mut reads = Vec::new();
    p.next_reads(0, &mut reads);
    assert_eq!(ranges(&reads), [0..200]);
    assert!(drain(&mut p).is_empty(), "each prefetch fits on its own");
    complete(&mut p, &reads[0], &data);
    reads.clear();
    p.next_reads(0, &mut reads);
    assert_eq!(ranges(&reads), [200..400]);

    // The memory budget caps coalescing too.
    let mut p = IoScheduler::new(hints(0, 0, 8), budget(u64::MAX, 250));
    p.enqueue((0..4).map(|i| prefetch(i, i * 100..i * 100 + 100)))
        .unwrap();
    reads.clear();
    p.next_reads(0, &mut reads);
    assert_eq!(ranges(&reads), [0..200]);
    assert_eq!(drain(&mut p), [RequestId(2), RequestId(3)]);
}

#[test]
fn a_failed_read_frees_its_slot_and_reports_its_requests() {
    let data = file(1000);
    let mut p = IoScheduler::new(hints(0, 100, 2), unlimited());
    p.enqueue([
        required(0, 0..300),
        request(1, 50..60, IoIntent::Prefetch, 0),
        required(2, 150..160),
        required(3, 500..510),
        required(4, 600..610),
    ])
    .unwrap();
    let mut reads = Vec::new();
    p.next_reads(0, &mut reads);
    assert_eq!(ranges(&reads), [0..100, 100..200]);
    let mut failed = Vec::new();
    p.fail(reads[0].id, &mut failed).unwrap();
    failed.sort_by_key(|(id, _)| *id);
    assert_eq!(
        failed,
        [
            (RequestId(0), IoIntent::Required),
            (RequestId(1), IoIntent::Prefetch)
        ]
    );
    assert!(p.fail(reads[0].id, &mut failed).is_err(), "failed twice");
    // Request 2 is still served by the second piece; the third piece,
    // which only request 0 needed, is not read.
    assert_eq!(
        complete(&mut p, &reads[1], &data),
        [(RequestId(2), data.slice(150..160))]
    );
    reads.clear();
    p.next_reads(0, &mut reads);
    assert_eq!(ranges(&reads), [500..510, 600..610]);
    // Failing every read in flight does not stall the scheduler.
    failed.clear();
    for r in &reads {
        p.fail(r.id, &mut failed).unwrap();
    }
    assert_eq!(failed.len(), 2);
    p.enqueue([required(0, 0..10)]).unwrap();
    reads.clear();
    p.next_reads(0, &mut reads);
    assert_eq!(ranges(&reads), [0..10]);
    complete(&mut p, &reads[0], &data);
    check_invariants(&p);
    assert_eq!((p.committed_bytes(), p.groups.len()), (0, 0));
}

#[test]
fn a_huge_request_creates_its_pieces_as_they_go_out() {
    let mut p = IoScheduler::new(hints(0, 1 << 20, 4), unlimited());
    p.enqueue([required(0, 0..1 << 62), required(1, 10..20)])
        .unwrap();
    let mut reads = Vec::new();
    p.next_reads(0, &mut reads);
    assert_eq!(reads.len(), 4);
    assert_eq!(p.committed_bytes(), 1 << 62);
    let data = Bytes::from(vec![7; 1 << 20]);
    let mut out = Vec::new();
    p.complete(reads[0].id, data.clone(), &mut out).unwrap();
    assert_eq!(out, [(RequestId(1), data.slice(10..20))]);
    let mut failed = Vec::new();
    p.fail(reads[1].id, &mut failed).unwrap();
    assert_eq!(failed, [(RequestId(0), IoIntent::Required)]);
    // The group is gone; the reads still in flight free their slots.
    assert!(p.groups.is_empty() && p.ready.is_empty());
    for r in &reads[2..] {
        p.complete(r.id, data.clone(), &mut out).unwrap();
    }
    assert_eq!((p.committed_bytes(), p.in_flight_count()), (0, 0));
    reads.clear();
    p.next_reads(0, &mut reads);
    assert!(reads.is_empty());
}

#[test]
fn fresh_request_ids_are_unique_across_threads() {
    let ids: Vec<RequestId> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..4)
            .map(|_| s.spawn(|| (0..1000).map(|_| RequestId::fresh()).collect::<Vec<_>>()))
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().unwrap())
            .collect()
    });
    let unique: HashSet<RequestId> = ids.iter().copied().collect();
    assert_eq!(unique.len(), ids.len());
    // Requests of several decoders share one scheduler.
    let mut p = IoScheduler::new(hints(0, 0, 8), unlimited());
    for chunk in ids.chunks(100) {
        p.enqueue(chunk.iter().enumerate().map(|(i, &id)| IoRequest {
            id,
            ..required(0, i as u64..i as u64 + 1)
        }))
        .unwrap();
    }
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

/// How often the interesting cases came up, over all seeds.
#[derive(Default)]
struct Seen {
    declined: usize,
    failed: usize,
    split: usize,
    coalesced: usize,
    mixed: usize,
}

/// Random requests through random hints and budgets, completed or failed
/// in random order: every request gets exactly its bytes, exactly once, or
/// is declined (only a prefetch) or failed once; the limits hold, the
/// committed bytes stay within the prefetch budget when a prefetch is
/// accepted, a required read takes prefetch bytes only within a gap; the
/// scheduler never stalls.
#[test]
fn model_check() {
    let mut seen = Seen::default();
    for seed in 0..4000 {
        model_check_seed(seed, &mut seen);
    }
    assert!(seen.declined > 1000, "{}", seen.declined);
    assert!(seen.failed > 1000, "{}", seen.failed);
    assert!(seen.split > 1000, "{}", seen.split);
    assert!(seen.coalesced > 1000, "{}", seen.coalesced);
    assert!(seen.mixed > 300, "{}", seen.mixed);
}

#[expect(clippy::too_many_lines, reason = "one model, step by step")]
fn model_check_seed(seed: u64, seen: &mut Seen) {
    let mut rng = Rng(seed);
    let size = rng.below(3000) as usize;
    let data = file(size);
    let size = size as u64;
    let in_memory = rng.chance(10);
    let max_request = if rng.chance(20) {
        0
    } else {
        1 + rng.below(700)
    };
    let mut h = hints(rng.below(300), max_request, rng.below(5) as usize);
    h.in_memory = in_memory;
    h.max_coalesce_overread_percent = [None, Some(0), Some(25), Some(50)][seed as usize % 4];
    let budget = IoBudget {
        max_in_flight_bytes: rng.below(2500),
        max_buffered_bytes: rng.below(4000),
        max_concurrency: rng.below(6) as usize,
    };
    let concurrency = budget.max_concurrency.min(h.concurrency).max(1);
    let fail_percent = rng.below(30);
    let mut p = IoScheduler::new(h, budget);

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
    let by_id: HashMap<RequestId, IoRequest> = requests.iter().map(|r| (r.id, r.clone())).collect();

    let mut to_enqueue = requests.into_iter().peekable();
    let mut in_flight: Vec<PhysicalRead> = Vec::new();
    let mut done: HashSet<RequestId> = HashSet::new();
    let (mut delivered, mut declined, mut failed) = (0, 0, 0);
    let mut out = Vec::new();
    let mut failed_now = Vec::new();
    let mut declined_now = Vec::new();
    for _step in 0..10_000 {
        let mut finished = false;
        let all_enqueued = to_enqueue.peek().is_none();
        let action = if all_enqueued && in_flight.is_empty() {
            1
        } else {
            rng.below(4)
        };
        match action {
            0 if !all_enqueued => {
                let k = 1 + rng.below(6);
                let batch: Vec<_> = to_enqueue.by_ref().take(k as usize).collect();
                p.enqueue(batch).unwrap();
            }
            1 => {
                let buffered = rng.below(5000);
                let groups_before = p.next_group;
                let before = in_flight.len();
                let mut reads = Vec::new();
                p.next_reads(buffered, &mut reads);
                for r in &reads {
                    let covering = by_id
                        .values()
                        .filter(|q| q.range.start >= r.range.start && q.range.end <= r.range.end)
                        .count();
                    seen.coalesced += usize::from(covering > 1);
                    seen.split += usize::from(
                        by_id
                            .values()
                            .any(|q| q.range.start < r.range.start && q.range.end > r.range.start),
                    );
                    assert!(r.range.end <= size, "seed {seed}");
                    if !in_memory && max_request > 0 {
                        assert!(r.range.end - r.range.start <= max_request, "seed {seed}");
                    }
                }
                if !in_memory {
                    check_new_groups(&p, groups_before, buffered, budget, h, seed, seen);
                    // A read that serves only prefetches goes out once no
                    // required request waits.
                    let prefetch_only = reads.iter().any(|r| {
                        p.groups
                            .get(&p.in_flight[&r.id].group)
                            .is_some_and(|g| g.ready.0)
                    });
                    if prefetch_only {
                        assert!(p.required.by_offset.is_empty(), "seed {seed}");
                        assert!(p.ready.iter().all(|k| k.0), "seed {seed}");
                    }
                }
                in_flight.extend(reads);
                assert_eq!(p.in_flight_count(), in_flight.len());
                if !in_memory && in_flight.len() > before {
                    assert!(in_flight.len() <= concurrency, "seed {seed}");
                    assert!(
                        p.in_flight_bytes() <= budget.max_in_flight_bytes || in_flight.len() == 1,
                        "seed {seed}"
                    );
                }
                finished = all_enqueued && in_flight.is_empty();
            }
            _ if !in_flight.is_empty() => {
                let read = in_flight.swap_remove(rng.below(in_flight.len() as u64) as usize);
                if rng.chance(fail_percent) {
                    p.fail(read.id, &mut failed_now).unwrap();
                    for (id, intent) in std::mem::take(&mut failed_now) {
                        let r = &by_id[&id];
                        assert_eq!(intent, r.intent, "seed {seed}");
                        assert!(
                            r.range.start <= read.range.end && r.range.end >= read.range.start,
                            "seed {seed}: {id:?} {:?} is not served by {:?}",
                            r.range,
                            read.range
                        );
                        assert!(done.insert(id), "seed {seed}: {id:?} twice");
                        failed += 1;
                    }
                } else {
                    let bytes = data.slice(read.range.start as usize..read.range.end as usize);
                    p.complete(read.id, bytes, &mut out).unwrap();
                }
            }
            _ => {}
        }
        for (id, bytes) in std::mem::take(&mut out) {
            let r = &by_id[&id];
            assert_eq!(
                bytes,
                data.slice(r.range.start as usize..r.range.end as usize)
            );
            assert!(done.insert(id), "seed {seed}: {id:?} twice");
            delivered += 1;
        }
        p.drain_declined(&mut declined_now);
        for id in std::mem::take(&mut declined_now) {
            assert_eq!(by_id[&id].intent, IoIntent::Prefetch, "seed {seed}");
            assert!(done.insert(id), "seed {seed}: {id:?} twice");
            declined += 1;
        }
        check_invariants(&p);
        if finished {
            break;
        }
    }
    assert!(
        in_flight.is_empty() && p.in_flight_count() == 0,
        "seed {seed}"
    );
    assert_eq!(p.committed_bytes(), 0, "seed {seed}");
    assert_eq!(
        delivered + declined + failed,
        by_id.len(),
        "seed {seed}: stalled"
    );
    assert!(
        p.groups.is_empty() && p.ready.is_empty() && p.live.is_empty(),
        "seed {seed}"
    );
    seen.declined += declined;
    seen.failed += failed;
}

/// The groups created by the last `next_reads`: a prefetch group fits the
/// prefetch budget with every committed byte counted, and a required group
/// takes prefetch bytes only within a gap of its required bytes.
fn check_new_groups(
    p: &IoScheduler,
    groups_before: u64,
    buffered: u64,
    budget: IoBudget,
    h: IoHints,
    seed: u64,
    seen: &mut Seen,
) {
    let new: Vec<&Group> = (groups_before..p.next_group)
        .filter_map(|id| p.groups.get(&id))
        .collect();
    // An empty prefetch costs nothing, and is never declined.
    if new.iter().any(|g| g.ready.0 && g.span.end > g.span.start) {
        assert!(
            buffered.saturating_add(p.committed_bytes()) <= budget.max_buffered_bytes,
            "seed {seed}"
        );
    }
    for g in new {
        let span = g.span.end - g.span.start;
        if let Some(percent) = h.max_coalesce_overread_percent {
            let mut ranges: Vec<_> = g.members.iter().map(|m| &m.range).collect();
            ranges.sort_unstable_by_key(|r| r.start);
            let (mut end, mut useful) = (g.span.start, 0);
            for range in ranges {
                useful += range.end.saturating_sub(range.start.max(end));
                end = end.max(range.end);
            }
            assert!(
                u128::from(span - useful) * 100 <= u128::from(useful) * u128::from(percent),
                "seed {seed}: span {span}, useful {useful}, cap {percent}%"
            );
        }
        if g.ready.0 {
            assert!(
                g.members.iter().all(|m| m.intent == IoIntent::Prefetch),
                "seed {seed}"
            );
            assert!(span <= budget.max_in_flight_bytes, "seed {seed}");
            continue;
        }
        let required = g.members.iter().filter(|m| m.intent == IoIntent::Required);
        let start = required.clone().map(|m| m.range.start).min().unwrap();
        let end = required.map(|m| m.range.end).max().unwrap();
        assert_eq!(g.span.start, start, "seed {seed}");
        assert!(
            g.span.end <= end.saturating_add(h.coalesce_gap),
            "seed {seed}"
        );
        seen.mixed += usize::from(g.members.iter().any(|m| m.intent == IoIntent::Prefetch));
    }
}
