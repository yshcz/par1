//! Cost classification for window-level expression leaves.

use crate::filter::predicate::{BytesPredicate, Comparison, PhysicalPredicateKind, TypedPredicate};

/// Whether per-row evaluation of `kind` is expensive enough to prefer
/// compacting sparse active row subsets before invoking it.
pub(crate) fn is_expensive_pred(kind: &PhysicalPredicateKind) -> bool {
    match kind {
        PhysicalPredicateKind::Value { pred, .. } => match pred {
            TypedPredicate::Bytes(
                BytesPredicate::EndsWith(_)
                | BytesPredicate::Contains(_)
                | BytesPredicate::NotContains(_)
                | BytesPredicate::Like(_)
                | BytesPredicate::AsciiCaseInsensitive(_)
                | BytesPredicate::BboxIntersects { .. },
            ) => true,
            TypedPredicate::Bytes(BytesPredicate::Cmp(
                Comparison::In(v) | Comparison::NotIn(v),
            )) => v.len() > 16,
            _ => pred.point_count().is_some_and(|n| n > 16),
        },
        _ => false,
    }
}

pub(super) fn physical_leaf_cost_rank(
    kind: &PhysicalPredicateKind,
    leaf_tier: u8,
    is_struct_nested: bool,
    is_expensive: bool,
) -> u8 {
    if is_struct_nested {
        return 5;
    }
    if is_expensive {
        return 5;
    }
    match kind {
        PhysicalPredicateKind::AlwaysTrue
        | PhysicalPredicateKind::AlwaysFalse
        | PhysicalPredicateKind::IsNull
        | PhysicalPredicateKind::IsNotNull => 2,
        PhysicalPredicateKind::Value { .. } => match leaf_tier {
            3 => 2,
            4 => 3,
            _ => 4,
        },
    }
}
