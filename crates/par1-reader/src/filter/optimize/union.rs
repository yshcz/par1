//! Combines disjunctive (`OR`) predicates on the same column.
//!
//! [`merge_or_physical_batch`] and [`merge_or_virtual_batch`] merge same-column
//! disjuncts in `O(n log n)` time when the resulting predicate preserves the
//! exact non-null truth set and NULL passability (for example, `x = 1 OR x = 2`
//! -> `x IN (1, 2)` and `x = 1 OR x IS NULL` -> `x = 1 (null_allowed = true)`).

use std::cmp::Ordering;

use bytes::Bytes;
use par1_ir::column::Int256;

use crate::filter::bind::float::{FloatRangeFold, finalize_float_range};
use crate::filter::predicate::{
    BytesPredicate, Comparison, FloatOrder, FloatPredicate, FloatValue, OrdPredicate,
    PhysicalPredicate, PhysicalPredicateKind, PruningCapabilities, TypedPredicate,
    VirtualPredicate, VirtualPredicateKind, for_each_int_pred,
};

/// Maximum `IN (...)` list length produced by exact same-column OR merging.
pub(crate) const MAX_MERGED_IN_VALUES: usize = 4_096;

fn matches_range_pred(pred: &TypedPredicate) -> bool {
    macro_rules! check_int {
        ($(($variant:ident, $_ty:ty)),* $(,)?) => {
            match pred {
                $(TypedPredicate::$variant(Comparison::Range { .. }) => true,)*
                TypedPredicate::Bool(Comparison::Range { .. })
                | TypedPredicate::Date64FromDays(Comparison::Range { .. })
                | TypedPredicate::Decimal128(Comparison::Range { .. })
                | TypedPredicate::Decimal256(Comparison::Range { .. })
                | TypedPredicate::Float16(Comparison::Range { .. }, _)
                | TypedPredicate::Float32(Comparison::Range { .. }, _)
                | TypedPredicate::Float64(Comparison::Range { .. }, _)
                | TypedPredicate::Bytes(
                    BytesPredicate::Cmp(Comparison::Range { .. })
                    | BytesPredicate::AsciiCaseInsensitive(Comparison::Range { .. }),
                ) => true,
                _ => false,
            }
        };
    }
    for_each_int_pred!(check_int)
}

enum UnionMerge<T> {
    Full,
    Pred(T),
}

pub(super) fn is_full_discrete_set(set: &[Int256], dom_min: Int256, dom_max: Int256) -> bool {
    if set.len() < 2 || set[0] != dom_min || set[set.len() - 1] != dom_max {
        return false;
    }
    set.windows(2).all(|w| w[0].checked_next() == Some(w[1]))
}

fn canonicalize_bytes_union(
    m: UnionMerge<Comparison<Bytes, (Bytes, bool)>>,
) -> UnionMerge<Comparison<Bytes, (Bytes, bool)>> {
    match m {
        UnionMerge::Pred(Comparison::Range {
            lower: Some((b, true)),
            upper,
        }) if b.is_empty() => {
            if upper.is_none() {
                UnionMerge::Full
            } else {
                UnionMerge::Pred(Comparison::Range { lower: None, upper })
            }
        }
        other => other,
    }
}

fn looser_bound<T: Clone>(
    a: Option<&(T, bool)>,
    b: Option<&(T, bool)>,
    prefer_order: Ordering,
    cmp: &impl Fn(&T, &T) -> Ordering,
) -> Option<(T, bool)> {
    match (a, b) {
        (Some((xa, ia)), Some((xb, ib))) => {
            let ord = cmp(xa, xb);
            if ord == Ordering::Equal {
                Some((xa.clone(), *ia || *ib))
            } else if ord == prefer_order {
                Some((xa.clone(), *ia))
            } else {
                Some((xb.clone(), *ib))
            }
        }
        (None, _) | (_, None) => None,
    }
}

fn ranges_touch_or_overlap<T>(
    la: Option<&(T, bool)>,
    ua: Option<&(T, bool)>,
    lb: Option<&(T, bool)>,
    ub: Option<&(T, bool)>,
    cmp: &impl Fn(&T, &T) -> Ordering,
) -> bool {
    let a_reaches_b = match (ua, lb) {
        (None, _) | (_, None) => true,
        (Some((u, u_inc)), Some((l, l_inc))) => match cmp(u, l) {
            Ordering::Greater => true,
            Ordering::Equal => *u_inc || *l_inc,
            Ordering::Less => false,
        },
    };
    let b_reaches_a = match (ub, la) {
        (None, _) | (_, None) => true,
        (Some((u, u_inc)), Some((l, l_inc))) => match cmp(u, l) {
            Ordering::Greater => true,
            Ordering::Equal => *u_inc || *l_inc,
            Ordering::Less => false,
        },
    };
    a_reaches_b && b_reaches_a
}

type BoundPair<T> = (Option<(T, bool)>, Option<(T, bool)>);

fn strip_extreme_float_bounds<F: FloatValue>(
    lower: Option<(F, bool)>,
    upper: Option<(F, bool)>,
    mode: FloatOrder,
) -> BoundPair<F> {
    let lower = match lower {
        Some((lo, true))
            if matches!(mode, FloatOrder::Ieee | FloatOrder::NanGreatest)
                && !lo.is_nan()
                && lo.to_total_order_key() == F::NEG_INFINITY.to_total_order_key() =>
        {
            None
        }
        Some((lo, true))
            if mode == FloatOrder::TotalOrder
                && lo.to_total_order_key() == F::MIN_TOTAL.to_total_order_key() =>
        {
            None
        }
        other => other,
    };
    let upper = match upper {
        Some((hi, true))
            if mode == FloatOrder::Ieee
                && !hi.is_nan()
                && hi.to_total_order_key() == F::INFINITY.to_total_order_key() =>
        {
            None
        }
        Some((hi, true)) if mode == FloatOrder::NanGreatest && hi.is_nan() => None,
        Some((hi, true))
            if mode == FloatOrder::TotalOrder
                && hi.to_total_order_key() == F::MAX_TOTAL.to_total_order_key() =>
        {
            None
        }
        other => other,
    };
    (lower, upper)
}

/// One physical leaf disjunct entering batch same-leaf `OR` merging.
pub(crate) struct OrPredItem {
    pub(crate) pred: PhysicalPredicate,
    pub(crate) is_two_valued: bool,
}

/// Outcome of batch merging a same-`(leaf, semantics)` `OR` bucket.
pub(crate) enum OrBatchMerge {
    /// Disjunction simplified to `TRUE` for every row (including NULLs).
    AlwaysTrue,
    /// Reduced equivalent list of physical predicates for this bucket.
    Items(Vec<OrPredItem>),
}

/// Maximum number of distinct unmergeable predicates (`Like`, `Contains`,
/// `BboxIntersects`, etc.) checked pairwise for exact duplicate elimination
/// before skipping further dedup work.
pub(super) const MAX_UNMERGEABLE_DEDUP: usize = 64;

/// Batch-merges a non-empty list of physical predicates targeting the **same
/// leaf and comparison semantics** under logical `OR` in `O(n log n)` time.
///
/// Preserves exact SQL three-valued semantics across all rows:
/// - on NULL rows, the merged disjunction passes NULL iff any input passed NULL,
///   is `FALSE` iff no input passed NULL and every input was two-valued, and is
///   `UNKNOWN` otherwise;
/// - on non-NULL rows, the union of accepted values is identical to the input.
#[inline(never)]
pub(crate) fn merge_or_physical_batch(items: Vec<OrPredItem>) -> OrBatchMerge {
    debug_assert!(!items.is_empty());
    if items.len() == 1 {
        let item = &items[0];
        if matches!(item.pred.kind, PhysicalPredicateKind::AlwaysTrue) {
            return OrBatchMerge::AlwaysTrue;
        }
        return OrBatchMerge::Items(items);
    }

    let target = items[0].pred.target.clone();
    let mut any_passes_null = false;
    let mut all_two_valued = true;
    let mut has_is_not_null = false;
    let mut values: Vec<(TypedPredicate, PruningCapabilities)> = Vec::with_capacity(items.len());

    for item in items {
        if matches!(item.pred.kind, PhysicalPredicateKind::AlwaysTrue) {
            return OrBatchMerge::AlwaysTrue;
        }
        any_passes_null |= item.pred.passes_null();
        all_two_valued &= item.is_two_valued;
        match item.pred.kind {
            PhysicalPredicateKind::AlwaysTrue => unreachable!(),
            PhysicalPredicateKind::AlwaysFalse | PhysicalPredicateKind::IsNull => {}
            PhysicalPredicateKind::IsNotNull => has_is_not_null = true,
            PhysicalPredicateKind::Value { pred, .. } => values.push((pred, item.pred.caps)),
        }
    }

    let finish_full = || -> OrBatchMerge {
        if any_passes_null {
            OrBatchMerge::AlwaysTrue
        } else {
            OrBatchMerge::Items(vec![OrPredItem {
                pred: PhysicalPredicate::terminal(target.clone(), PhysicalPredicateKind::IsNotNull),
                is_two_valued: all_two_valued,
            }])
        }
    };

    if has_is_not_null {
        return finish_full();
    }
    if values.is_empty() {
        return if any_passes_null {
            OrBatchMerge::Items(vec![OrPredItem {
                pred: PhysicalPredicate::terminal(target, PhysicalPredicateKind::IsNull),
                is_two_valued: true,
            }])
        } else {
            OrBatchMerge::Items(vec![OrPredItem {
                pred: PhysicalPredicate::terminal(target, PhysicalPredicateKind::AlwaysFalse),
                is_two_valued: all_two_valued,
            }])
        };
    }

    let wrap_values = |merged: Vec<(TypedPredicate, PruningCapabilities)>| -> OrBatchMerge {
        let mut out = Vec::with_capacity(merged.len());
        for (i, (pred, caps)) in merged.into_iter().enumerate() {
            let null_allowed = any_passes_null && i == 0;
            let is_two_valued = if any_passes_null {
                null_allowed
            } else {
                all_two_valued
            };
            let is_range = matches_range_pred(&pred);
            let bloom = caps.bloom && pred.point_count().is_some() && !pred.has_nan_point();
            let stats_eq = caps.stats_eq && !is_range;
            out.push(OrPredItem {
                pred: PhysicalPredicate {
                    target: target.clone(),
                    kind: PhysicalPredicateKind::Value { pred, null_allowed },
                    caps: PruningCapabilities {
                        stats_eq,
                        bloom,
                        ..caps
                    },
                },
                is_two_valued,
            });
        }
        OrBatchMerge::Items(out)
    };

    let merged = match merge_typed_or_batch(values) {
        BatchCmpResult::Full => return finish_full(),
        BatchCmpResult::Preds(preds) => preds,
    };
    wrap_values(merged)
}

/// Batch-merges a non-empty list of virtual predicates targeting the **same
/// [`VirtualColumnKind`](crate::settings::VirtualColumnKind)** under `OR` in
/// `O(n log n)` time.
#[inline(never)]
pub(crate) fn merge_or_virtual_batch(preds: Vec<VirtualPredicate>) -> Vec<VirtualPredicate> {
    debug_assert!(!preds.is_empty());
    if preds.len() == 1 {
        return preds;
    }
    let target = preds[0].target;
    let mut ords: Vec<(OrdPredicate<Int256>, PruningCapabilities)> =
        Vec::with_capacity(preds.len());
    for p in preds {
        match p.kind {
            VirtualPredicateKind::AlwaysTrue => {
                return vec![VirtualPredicate {
                    target,
                    kind: VirtualPredicateKind::AlwaysTrue,
                }];
            }
            VirtualPredicateKind::AlwaysFalse => {}
            VirtualPredicateKind::Ord(ord) => {
                ords.push((
                    ord.map(|v| Int256::from_i128(i128::from(v))),
                    PruningCapabilities::NONE,
                ));
            }
        }
    }
    if ords.is_empty() {
        return vec![VirtualPredicate {
            target,
            kind: VirtualPredicateKind::AlwaysFalse,
        }];
    }
    match merge_ord_batch_i256(
        ords,
        Int256::from_i128(i128::from(i64::MIN)),
        Int256::from_i128(i128::from(i64::MAX)),
        MAX_MERGED_IN_VALUES,
    ) {
        BatchCmpResult::Full => vec![VirtualPredicate {
            target,
            kind: VirtualPredicateKind::AlwaysTrue,
        }],
        BatchCmpResult::Preds(merged) => merged
            .into_iter()
            .map(|(p, _)| VirtualPredicate {
                target,
                kind: VirtualPredicateKind::Ord(p.map(|v| v.low as i64)),
            })
            .collect(),
    }
}

enum BatchCmpResult<T> {
    Full,
    Preds(Vec<(T, PruningCapabilities)>),
}

fn intersect_opt_caps(dst: &mut Option<PruningCapabilities>, caps: PruningCapabilities) {
    *dst = Some(match *dst {
        Some(prev) => prev.intersect(caps),
        None => caps,
    });
}

fn merge_typed_or_batch(
    values: Vec<(TypedPredicate, PruningCapabilities)>,
) -> BatchCmpResult<TypedPredicate> {
    macro_rules! dispatch_ord {
        ($items:expr, $variant:ident, $dom_min:expr, $dom_max:expr, $to:expr, $from:expr) => {{
            let mut lifted = Vec::with_capacity($items.len());
            let mut rest = Vec::new();
            for (pred, caps) in $items {
                if let TypedPredicate::$variant(p) = pred {
                    lifted.push((p.map($to), caps));
                } else {
                    rest.push((pred, caps));
                }
            }
            match merge_ord_batch_i256(lifted, $dom_min, $dom_max, MAX_MERGED_IN_VALUES) {
                BatchCmpResult::Full => BatchCmpResult::Full,
                BatchCmpResult::Preds(merged) => {
                    let mut out: Vec<(TypedPredicate, PruningCapabilities)> = merged
                        .into_iter()
                        .map(|(p, c)| (TypedPredicate::$variant(p.map($from)), c))
                        .collect();
                    out.extend(rest);
                    BatchCmpResult::Preds(out)
                }
            }
        }};
    }

    macro_rules! dispatch_float {
        ($items:expr, $variant:ident, $mode:expr) => {{
            let mode = $mode;
            let mut lifted = Vec::with_capacity($items.len());
            let mut rest = Vec::new();
            for (pred, caps) in $items {
                match pred {
                    TypedPredicate::$variant(p, m) if m == mode => lifted.push((p, caps)),
                    other => rest.push((other, caps)),
                }
            }
            match merge_float_batch(lifted, mode, MAX_MERGED_IN_VALUES) {
                BatchCmpResult::Full => BatchCmpResult::Full,
                BatchCmpResult::Preds(merged) => {
                    let mut out: Vec<(TypedPredicate, PruningCapabilities)> = merged
                        .into_iter()
                        .map(|(p, c)| (TypedPredicate::$variant(p, mode), c))
                        .collect();
                    out.extend(rest);
                    BatchCmpResult::Preds(out)
                }
            }
        }};
    }

    macro_rules! int_arms {
        ($(($variant:ident, $ty:ty)),* $(,)?) => {
            match &values[0].0 {
                TypedPredicate::Bool(_) => dispatch_ord!(
                    values,
                    Bool,
                    Int256::from_i128(0),
                    Int256::from_i128(1),
                    |v| Int256::from_i128(i128::from(v)),
                    |v| v.low != 0
                ),
                $(
                    TypedPredicate::$variant(_) => dispatch_ord!(
                        values,
                        $variant,
                        Int256::from_i128(i128::from(<$ty>::MIN)),
                        Int256::from_i128(i128::from(<$ty>::MAX)),
                        |v| Int256::from_i128(i128::from(v)),
                        |v| v.low as $ty
                    ),
                )*
                TypedPredicate::Date64FromDays(_) => dispatch_ord!(
                    values,
                    Date64FromDays,
                    Int256::from_i128(i128::from(i32::MIN)),
                    Int256::from_i128(i128::from(i32::MAX)),
                    |v| Int256::from_i128(i128::from(v)),
                    |v| v.low as i32
                ),
                TypedPredicate::Decimal128(_) => dispatch_ord!(
                    values,
                    Decimal128,
                    Int256::from_i128(i128::MIN),
                    Int256::from_i128(i128::MAX),
                    Int256::from_i128,
                    |v| v.low.cast_signed()
                ),
                TypedPredicate::Decimal256(_) => {
                    let mut lifted = Vec::with_capacity(values.len());
                    let mut rest = Vec::new();
                    for (pred, caps) in values {
                        if let TypedPredicate::Decimal256(p) = pred {
                            lifted.push((p, caps));
                        } else {
                            rest.push((pred, caps));
                        }
                    }
                    match merge_ord_batch_i256(lifted, Int256::MIN, Int256::MAX, MAX_MERGED_IN_VALUES) {
                        BatchCmpResult::Full => BatchCmpResult::Full,
                        BatchCmpResult::Preds(merged) => {
                            let mut out: Vec<(TypedPredicate, PruningCapabilities)> = merged
                                .into_iter()
                                .map(|(p, c)| (TypedPredicate::Decimal256(p), c))
                                .collect();
                            out.extend(rest);
                            BatchCmpResult::Preds(out)
                        }
                    }
                }
                TypedPredicate::Float16(_, mode) => dispatch_float!(values, Float16, *mode),
                TypedPredicate::Float32(_, mode) => dispatch_float!(values, Float32, *mode),
                TypedPredicate::Float64(_, mode) => dispatch_float!(values, Float64, *mode),
                TypedPredicate::Bytes(_) => merge_bytes_or_batch(values),
            }
        };
    }

    for_each_int_pred!(int_arms)
}

fn merge_bytes_or_batch(
    values: Vec<(TypedPredicate, PruningCapabilities)>,
) -> BatchCmpResult<TypedPredicate> {
    let mut cmp_items = Vec::new();
    let mut ci_items = Vec::new();
    let mut starts_with: Vec<(Bytes, PruningCapabilities)> = Vec::new();
    let mut others: Vec<(BytesPredicate, PruningCapabilities)> = Vec::new();

    for (pred, caps) in values {
        let TypedPredicate::Bytes(bp) = pred else {
            continue;
        };
        match bp {
            BytesPredicate::Cmp(c) => cmp_items.push((c, caps)),
            BytesPredicate::AsciiCaseInsensitive(c) => ci_items.push((c, caps)),
            BytesPredicate::StartsWith(p) => starts_with.push((p, caps)),
            other => {
                if others.len() < MAX_UNMERGEABLE_DEDUP {
                    if let Some(pos) = others.iter().position(|(prev, _)| prev == &other) {
                        others[pos].1 = others[pos].1.intersect(caps);
                    } else {
                        others.push((other, caps));
                    }
                } else {
                    others.push((other, caps));
                }
            }
        }
    }

    let mut out: Vec<(TypedPredicate, PruningCapabilities)> = Vec::new();
    if !cmp_items.is_empty() {
        match merge_bytes_cmp_batch(cmp_items, MAX_MERGED_IN_VALUES) {
            BatchCmpResult::Full => return BatchCmpResult::Full,
            BatchCmpResult::Preds(preds) => {
                out.extend(
                    preds
                        .into_iter()
                        .map(|(p, c)| (TypedPredicate::Bytes(BytesPredicate::Cmp(p)), c)),
                );
            }
        }
    }
    if !ci_items.is_empty() {
        match merge_bytes_cmp_batch(ci_items, MAX_MERGED_IN_VALUES) {
            BatchCmpResult::Full => return BatchCmpResult::Full,
            BatchCmpResult::Preds(preds) => {
                out.extend(preds.into_iter().map(|(p, c)| {
                    (
                        TypedPredicate::Bytes(BytesPredicate::AsciiCaseInsensitive(p)),
                        c,
                    )
                }));
            }
        }
    }
    if !starts_with.is_empty() {
        starts_with.sort_by(|a, b| a.0.as_ref().cmp(b.0.as_ref()));
        let mut kept: Vec<(Bytes, PruningCapabilities)> = Vec::new();
        for (prefix, caps) in starts_with {
            if prefix.is_empty() {
                return BatchCmpResult::Full;
            }
            if let Some((prev, prev_caps)) = kept.last_mut()
                && prefix.starts_with(prev)
            {
                *prev_caps = prev_caps.intersect(caps);
                continue;
            }
            kept.push((prefix, caps));
        }
        out.extend(
            kept.into_iter()
                .map(|(p, c)| (TypedPredicate::Bytes(BytesPredicate::StartsWith(p)), c)),
        );
    }
    out.extend(
        others
            .into_iter()
            .map(|(p, c)| (TypedPredicate::Bytes(p), c)),
    );
    BatchCmpResult::Preds(out)
}

fn push_point_chunks<T, B>(
    points: Vec<T>,
    caps: PruningCapabilities,
    max_in: usize,
    out: &mut Vec<(Comparison<T, B>, PruningCapabilities)>,
) {
    if points.is_empty() {
        return;
    }
    if points.len() <= max_in {
        if let Some(p) = Comparison::of_set(points, false) {
            out.push((p, caps));
        }
        return;
    }
    let mut iter = points.into_iter();
    loop {
        let chunk: Vec<T> = iter.by_ref().take(max_in).collect();
        if chunk.is_empty() {
            break;
        }
        if let Some(p) = Comparison::of_set(chunk, false) {
            out.push((p, caps));
        }
    }
}

pub(super) fn intersect_sorted_in_place<T>(
    acc: &mut Vec<T>,
    other: &[T],
    cmp: &impl Fn(&T, &T) -> Ordering,
) {
    let mut write = 0usize;
    let mut j = 0usize;
    for read in 0..acc.len() {
        while j < other.len() && cmp(&other[j], &acc[read]) == Ordering::Less {
            j += 1;
        }
        if j < other.len() && cmp(&other[j], &acc[read]) == Ordering::Equal {
            acc.swap(write, read);
            write += 1;
            j += 1;
        }
    }
    acc.truncate(write);
}

pub(super) fn subtract_sorted_in_place<T>(
    acc: &mut Vec<T>,
    sub: &[T],
    cmp: &impl Fn(&T, &T) -> Ordering,
) {
    let mut write = 0usize;
    let mut j = 0usize;
    for read in 0..acc.len() {
        while j < sub.len() && cmp(&sub[j], &acc[read]) == Ordering::Less {
            j += 1;
        }
        if j < sub.len() && cmp(&sub[j], &acc[read]) == Ordering::Equal {
            continue;
        }
        acc.swap(write, read);
        write += 1;
    }
    acc.truncate(write);
}

#[inline(never)]
fn merge_ord_batch_i256(
    items: Vec<(OrdPredicate<Int256>, PruningCapabilities)>,
    dom_min: Int256,
    dom_max: Int256,
    max_in: usize,
) -> BatchCmpResult<OrdPredicate<Int256>> {
    let mut points: Vec<Int256> = Vec::new();
    let mut pts_caps: Option<PruningCapabilities> = None;
    let mut ranges: Vec<(Int256, Int256, PruningCapabilities)> = Vec::new();
    let mut negated: Option<(Vec<Int256>, PruningCapabilities)> = None;

    for (pred, caps) in items {
        match pred {
            OrdPredicate::Eq(v) => {
                intersect_opt_caps(&mut pts_caps, caps);
                points.push(v);
            }
            OrdPredicate::In(set) => {
                intersect_opt_caps(&mut pts_caps, caps);
                points.extend(set);
            }
            OrdPredicate::Range { lower, upper } => {
                ranges.push((lower.unwrap_or(dom_min), upper.unwrap_or(dom_max), caps));
            }
            OrdPredicate::NotEq(v) => match &mut negated {
                None => negated = Some((vec![v], caps)),
                Some((excl, neg_caps)) => {
                    *neg_caps = neg_caps.intersect(caps);
                    intersect_sorted_in_place(excl, std::slice::from_ref(&v), &Int256::cmp);
                    if excl.is_empty() {
                        return BatchCmpResult::Full;
                    }
                }
            },
            OrdPredicate::NotIn(set) => match &mut negated {
                None => negated = Some((set, caps)),
                Some((excl, neg_caps)) => {
                    *neg_caps = neg_caps.intersect(caps);
                    intersect_sorted_in_place(excl, &set, &Int256::cmp);
                    if excl.is_empty() {
                        return BatchCmpResult::Full;
                    }
                }
            },
        }
    }

    if ranges.len() > 1 {
        ranges.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let mut merged_ranges: Vec<(Int256, Int256, PruningCapabilities)> =
            Vec::with_capacity(ranges.len());
        for (lo, hi, caps) in ranges {
            if let Some((cur_lo, cur_hi, cur_caps)) = merged_ranges.last_mut()
                && (*cur_hi >= lo || cur_hi.checked_next() == Some(lo))
            {
                if hi > *cur_hi {
                    *cur_hi = hi;
                }
                *cur_caps = cur_caps.intersect(caps);
                if *cur_lo <= dom_min && *cur_hi >= dom_max {
                    return BatchCmpResult::Full;
                }
                continue;
            }
            if lo <= dom_min && hi >= dom_max {
                return BatchCmpResult::Full;
            }
            merged_ranges.push((lo, hi, caps));
        }
        ranges = merged_ranges;
    } else if let Some(&(lo, hi, _)) = ranges.first()
        && lo <= dom_min
        && hi >= dom_max
    {
        return BatchCmpResult::Full;
    }

    if !points.is_empty() {
        points.sort_unstable();
        points.dedup();
        if is_full_discrete_set(&points, dom_min, dom_max) {
            return BatchCmpResult::Full;
        }
    }

    if let Some((mut excl, mut neg_caps)) = negated {
        if let Some(pc) = pts_caps {
            neg_caps = neg_caps.intersect(pc);
        }
        for &(_, _, rc) in &ranges {
            neg_caps = neg_caps.intersect(rc);
        }
        if !points.is_empty() {
            subtract_sorted_in_place(&mut excl, &points, &Int256::cmp);
        }
        if !ranges.is_empty() && !excl.is_empty() {
            let mut r = 0usize;
            excl.retain(|&v| {
                while r < ranges.len() && ranges[r].1 < v {
                    r += 1;
                }
                !(r < ranges.len() && v >= ranges[r].0 && v <= ranges[r].1)
            });
        }
        return match OrdPredicate::of_set(excl, true) {
            None => BatchCmpResult::Full,
            Some(p) => BatchCmpResult::Preds(vec![(p, neg_caps)]),
        };
    }

    let mut out: Vec<(OrdPredicate<Int256>, PruningCapabilities)> = Vec::new();
    if !points.is_empty() && !ranges.is_empty() {
        let p_caps = pts_caps.expect("non-empty points have caps");
        // Single two-pointer sweep merging sorted points and sorted disjoint
        // ranges into contiguous runs; runs containing a range become a merged
        // Range, while pure point runs stay in `remaining_points`.
        let mut pi = 0usize;
        let mut ri = 0usize;
        let mut remaining_points: Vec<Int256> = Vec::new();
        let mut final_ranges: Vec<(Int256, Int256, PruningCapabilities)> = Vec::new();

        let mut run_active = false;
        let mut run_lo = dom_min;
        let mut run_hi = dom_min;
        let mut run_has_range = false;
        let mut run_caps = p_caps;
        let mut run_pts: Vec<Int256> = Vec::new();

        let flush_run = |run_lo: Int256,
                         run_hi: Int256,
                         run_has_range: bool,
                         run_caps: PruningCapabilities,
                         run_pts: &mut Vec<Int256>,
                         remaining_points: &mut Vec<Int256>,
                         final_ranges: &mut Vec<(Int256, Int256, PruningCapabilities)>|
         -> bool {
            if run_has_range {
                run_pts.clear();
                if run_lo <= dom_min && run_hi >= dom_max {
                    return true;
                }
                final_ranges.push((run_lo, run_hi, run_caps));
            } else {
                remaining_points.append(run_pts);
            }
            false
        };

        while pi < points.len() || ri < ranges.len() {
            let take_point = match (points.get(pi), ranges.get(ri)) {
                (Some(&p), Some(&(rlo, _, _))) => p < rlo,
                (Some(_), None) => true,
                (None, Some(_)) => false,
                (None, None) => unreachable!(),
            };
            let (n_lo, n_hi, is_range, n_caps) = if take_point {
                let p = points[pi];
                pi += 1;
                (p, p, false, p_caps)
            } else {
                let (lo, hi, rc) = ranges[ri];
                ri += 1;
                (lo, hi, true, rc)
            };

            if run_active && (run_hi >= n_lo || run_hi.checked_next() == Some(n_lo)) {
                if n_hi > run_hi {
                    run_hi = n_hi;
                }
                if is_range {
                    if !run_has_range {
                        run_has_range = true;
                        run_caps = run_caps.intersect(n_caps);
                        run_pts.clear();
                    } else {
                        run_caps = run_caps.intersect(n_caps);
                    }
                } else if run_has_range {
                    run_caps = run_caps.intersect(p_caps);
                } else {
                    run_pts.push(n_lo);
                }
            } else {
                if run_active
                    && flush_run(
                        run_lo,
                        run_hi,
                        run_has_range,
                        run_caps,
                        &mut run_pts,
                        &mut remaining_points,
                        &mut final_ranges,
                    )
                {
                    return BatchCmpResult::Full;
                }
                run_active = true;
                run_lo = n_lo;
                run_hi = n_hi;
                run_has_range = is_range;
                run_caps = n_caps;
                run_pts.clear();
                if !is_range {
                    run_pts.push(n_lo);
                }
            }
        }
        if run_active
            && flush_run(
                run_lo,
                run_hi,
                run_has_range,
                run_caps,
                &mut run_pts,
                &mut remaining_points,
                &mut final_ranges,
            )
        {
            return BatchCmpResult::Full;
        }
        ranges = final_ranges;
        points = remaining_points;
    }

    for (lo, hi, caps) in ranges {
        if lo <= dom_min && hi >= dom_max {
            return BatchCmpResult::Full;
        }
        let pred = if lo == hi {
            OrdPredicate::Eq(lo)
        } else {
            OrdPredicate::Range {
                lower: (lo > dom_min).then_some(lo),
                upper: (hi < dom_max).then_some(hi),
            }
        };
        out.push((pred, caps));
    }
    if let Some(p_caps) = pts_caps {
        push_point_chunks(points, p_caps, max_in, &mut out);
    }
    BatchCmpResult::Preds(out)
}

fn cmp_lower_bound<T>(
    a: Option<&(T, bool)>,
    b: Option<&(T, bool)>,
    cmp: &impl Fn(&T, &T) -> Ordering,
) -> Ordering {
    match (a, b) {
        (None, None) => Ordering::Equal,
        (None, Some(_)) => Ordering::Less,
        (Some(_), None) => Ordering::Greater,
        (Some((xa, ia)), Some((xb, ib))) => cmp(xa, xb).then_with(|| ib.cmp(ia)),
    }
}

type BoundCmpPred<T> = Comparison<T, (T, bool)>;
type CmpRangeEntry<T> = (Option<(T, bool)>, Option<(T, bool)>, PruningCapabilities);

fn sweep_cmp_ranges<T: Clone>(
    ranges: &mut Vec<CmpRangeEntry<T>>,
    cmp: &impl Fn(&T, &T) -> Ordering,
) {
    if ranges.len() <= 1 {
        return;
    }
    let mut merged: Vec<CmpRangeEntry<T>> = Vec::with_capacity(ranges.len());
    for (lo, hi, caps) in ranges.drain(..) {
        if let Some((cur_lo, cur_hi, cur_caps)) = merged.last_mut()
            && ranges_touch_or_overlap(
                cur_lo.as_ref(),
                cur_hi.as_ref(),
                lo.as_ref(),
                hi.as_ref(),
                cmp,
            )
        {
            *cur_lo = looser_bound(cur_lo.as_ref(), lo.as_ref(), Ordering::Less, cmp);
            *cur_hi = looser_bound(cur_hi.as_ref(), hi.as_ref(), Ordering::Greater, cmp);
            *cur_caps = cur_caps.intersect(caps);
            continue;
        }
        merged.push((lo, hi, caps));
    }
    *ranges = merged;
}

#[inline(never)]
fn merge_cmp_batch<T: Clone>(
    items: Vec<(BoundCmpPred<T>, PruningCapabilities)>,
    cmp: impl Fn(&T, &T) -> Ordering,
    fold_unbounded_to_full: bool,
    max_in: usize,
) -> BatchCmpResult<BoundCmpPred<T>> {
    let mut points: Vec<T> = Vec::new();
    let mut pts_caps: Option<PruningCapabilities> = None;
    let mut ranges: Vec<CmpRangeEntry<T>> = Vec::new();
    let mut negated: Option<(Vec<T>, PruningCapabilities)> = None;

    for (pred, caps) in items {
        match pred {
            Comparison::Eq(v) => {
                intersect_opt_caps(&mut pts_caps, caps);
                points.push(v);
            }
            Comparison::In(set) => {
                intersect_opt_caps(&mut pts_caps, caps);
                points.extend(set);
            }
            Comparison::Range { lower, upper } => {
                ranges.push((lower, upper, caps));
            }
            Comparison::NotEq(v) => match &mut negated {
                None => negated = Some((vec![v], caps)),
                Some((excl, neg_caps)) => {
                    *neg_caps = neg_caps.intersect(caps);
                    intersect_sorted_in_place(excl, std::slice::from_ref(&v), &cmp);
                    if excl.is_empty() {
                        return BatchCmpResult::Full;
                    }
                }
            },
            Comparison::NotIn(set) => match &mut negated {
                None => negated = Some((set, caps)),
                Some((excl, neg_caps)) => {
                    *neg_caps = neg_caps.intersect(caps);
                    intersect_sorted_in_place(excl, &set, &cmp);
                    if excl.is_empty() {
                        return BatchCmpResult::Full;
                    }
                }
            },
        }
    }

    if ranges.len() > 1 {
        ranges.sort_by(|a, b| cmp_lower_bound(a.0.as_ref(), b.0.as_ref(), &cmp));
        sweep_cmp_ranges(&mut ranges, &cmp);
    }
    if fold_unbounded_to_full
        && ranges
            .iter()
            .any(|(lo, hi, _)| lo.is_none() && hi.is_none())
    {
        return BatchCmpResult::Full;
    }

    if !points.is_empty() {
        points.sort_by(&cmp);
        points.dedup_by(|a, b| cmp(a, b).is_eq());
    }

    if let Some((mut excl, mut neg_caps)) = negated {
        if let Some(pc) = pts_caps {
            neg_caps = neg_caps.intersect(pc);
        }
        for (_, _, rc) in &ranges {
            neg_caps = neg_caps.intersect(*rc);
        }
        if !points.is_empty() {
            subtract_sorted_in_place(&mut excl, &points, &cmp);
        }
        if !ranges.is_empty() && !excl.is_empty() {
            let mut r = 0usize;
            excl.retain(|v| {
                while r < ranges.len()
                    && let Some((u, u_inc)) = &ranges[r].1
                    && match cmp(u, v) {
                        Ordering::Less => true,
                        Ordering::Equal => !*u_inc,
                        Ordering::Greater => false,
                    }
                {
                    r += 1;
                }
                !(r < ranges.len()
                    && Comparison::matches_range_by(
                        ranges[r].0.as_ref(),
                        ranges[r].1.as_ref(),
                        v,
                        &cmp,
                    ))
            });
        }
        return match Comparison::of_set(excl, true) {
            None => BatchCmpResult::Full,
            Some(p) => BatchCmpResult::Preds(vec![(p, neg_caps)]),
        };
    }

    if !points.is_empty() && !ranges.is_empty() {
        let p_caps = pts_caps.expect("non-empty points have caps");
        let mut r = 0usize;
        let mut upgraded = false;
        let mut remaining = Vec::new();
        for x in points {
            while r < ranges.len()
                && let Some((u, _)) = &ranges[r].1
                && cmp(u, &x) == Ordering::Less
            {
                r += 1;
            }
            if r < ranges.len() {
                if Comparison::matches_range_by(
                    ranges[r].0.as_ref(),
                    ranges[r].1.as_ref(),
                    &x,
                    &cmp,
                ) {
                    ranges[r].2 = ranges[r].2.intersect(p_caps);
                    continue;
                }
                if let Some((u, false)) = &ranges[r].1
                    && cmp(&x, u).is_eq()
                {
                    ranges[r].1 = Some((u.clone(), true));
                    ranges[r].2 = ranges[r].2.intersect(p_caps);
                    upgraded = true;
                    continue;
                }
                if let Some((l, false)) = &ranges[r].0
                    && cmp(&x, l).is_eq()
                {
                    ranges[r].0 = Some((l.clone(), true));
                    ranges[r].2 = ranges[r].2.intersect(p_caps);
                    upgraded = true;
                    continue;
                }
            }
            remaining.push(x);
        }
        points = remaining;
        if upgraded {
            sweep_cmp_ranges(&mut ranges, &cmp);
            if fold_unbounded_to_full
                && ranges
                    .iter()
                    .any(|(lo, hi, _)| lo.is_none() && hi.is_none())
            {
                return BatchCmpResult::Full;
            }
        }
    }

    let mut out: Vec<(BoundCmpPred<T>, PruningCapabilities)> = Vec::with_capacity(ranges.len() + 1);
    for (lower, upper, caps) in ranges {
        out.push((Comparison::Range { lower, upper }, caps));
    }
    if let Some(p_caps) = pts_caps {
        push_point_chunks(points, p_caps, max_in, &mut out);
    }
    BatchCmpResult::Preds(out)
}

#[inline(never)]
fn merge_float_batch<F: FloatValue>(
    items: Vec<(FloatPredicate<F>, PruningCapabilities)>,
    mode: FloatOrder,
    max_in: usize,
) -> BatchCmpResult<FloatPredicate<F>> {
    let fold_unbounded_to_full = mode != FloatOrder::Ieee;
    match merge_cmp_batch(
        items,
        |x, y| x.cmp_mode(*y, mode),
        fold_unbounded_to_full,
        max_in,
    ) {
        BatchCmpResult::Full => BatchCmpResult::Full,
        BatchCmpResult::Preds(preds) => {
            let mut out = Vec::with_capacity(preds.len());
            for (pred, caps) in preds {
                match pred {
                    FloatPredicate::Range { lower, upper } => {
                        let (lower, upper) = strip_extreme_float_bounds(lower, upper, mode);
                        match finalize_float_range(lower, upper, mode) {
                            FloatRangeFold::Empty => {
                                unreachable!("union of non-empty ranges is non-empty")
                            }
                            FloatRangeFold::Full => return BatchCmpResult::Full,
                            FloatRangeFold::Pred(p) => out.push((p, caps)),
                        }
                    }
                    other => out.push((other, caps)),
                }
            }
            BatchCmpResult::Preds(out)
        }
    }
}

#[inline(never)]
fn merge_bytes_cmp_batch(
    items: Vec<(BoundCmpPred<Bytes>, PruningCapabilities)>,
    max_in: usize,
) -> BatchCmpResult<BoundCmpPred<Bytes>> {
    match merge_cmp_batch(items, |x, y| x.as_ref().cmp(y.as_ref()), true, max_in) {
        BatchCmpResult::Full => BatchCmpResult::Full,
        BatchCmpResult::Preds(preds) => {
            let mut out = Vec::with_capacity(preds.len());
            for (pred, caps) in preds {
                match canonicalize_bytes_union(UnionMerge::Pred(pred)) {
                    UnionMerge::Full => return BatchCmpResult::Full,
                    UnionMerge::Pred(p) => out.push((p, caps)),
                }
            }
            BatchCmpResult::Preds(out)
        }
    }
}
