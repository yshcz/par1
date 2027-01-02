//! Lookahead prefetching for on-demand (`FilterFirst`) row-group reads:
//! next-window filter page prefetching and already-evaluated payload-tail
//! prefetching.

use std::ops::Range;

use super::input::{LeafFetchLayout, RowGroupInput, SlotState, issue_slot};
use super::ranges::page_byte_range;
use super::requests::{LeafSlot, ReqKey, RequestTracker, SlotKind};
use crate::decode::{ColumnUsage, RowBudget, RowGroupDecoder};
use crate::io::IoIntent;

/// Issues declinable filter-column lookahead requests for the next filter
/// window when reading from a non-in-memory source with remaining prefetch
/// budget.
#[expect(
    clippy::too_many_arguments,
    reason = "internal next-window filter lookahead writing directly into RequestTracker"
)]
pub(super) fn prefetch_next_filter_window(
    input: &mut RowGroupInput,
    decoder: &RowGroupDecoder,
    tracker: &mut RequestTracker<ReqKey>,
    plan_idx: usize,
    row_group: usize,
    budget: RowBudget,
    prefetch_budget: u64,
    projected_bytes: &mut u64,
    in_memory: bool,
) {
    if in_memory || prefetch_budget == 0 {
        return;
    }
    if let Some(next_range) = decoder.peek_next_filter_window_range(budget)
        && !next_range.is_empty()
    {
        input.request_range(
            tracker,
            plan_idx,
            row_group,
            ColumnUsage::FILTER,
            next_range,
            IoIntent::Prefetch,
            prefetch_budget,
            projected_bytes,
        );
    }
}

/// Adds declinable payload page prefetches for surviving rows in the
/// suspended payload window's already-evaluated tail without delivering
/// ahead of the required head.
#[expect(
    clippy::too_many_arguments,
    reason = "internal payload-tail lookahead writing directly into RequestTracker"
)]
pub(super) fn prefetch_payload_tail(
    input: &mut RowGroupInput,
    decoder: &RowGroupDecoder,
    tracker: &mut RequestTracker<ReqKey>,
    plan_idx: usize,
    row_group: usize,
    budget: RowBudget,
    prefetch_budget: u64,
    projected_bytes: &mut u64,
    in_memory: bool,
) {
    // Bound bitmap scanning and newly queued tail pages independently so
    // scattered single-row survivors sharing already-queued pages do not
    // exhaust the budget before reaching later pages in the window.
    const SCAN_ROWS: usize = 64 * 1024;
    const WORK: usize = 4096;
    if in_memory
        || prefetch_budget == 0
        || tracker.pending_len() > WORK
        || *projected_bytes >= prefetch_budget
    {
        return;
    }
    prefetch_payload_tail_runs(
        input,
        tracker,
        (plan_idx, row_group),
        prefetch_budget,
        projected_bytes,
        WORK,
        |visit| decoder.visit_filtered_payload_tail(budget, SCAN_ROWS, visit),
    );
}

fn prefetch_payload_tail_runs(
    input: &mut RowGroupInput,
    tracker: &mut RequestTracker<ReqKey>,
    (plan_idx, row_group): (usize, usize),
    prefetch_budget: u64,
    projected_bytes: &mut u64,
    work_limit: usize,
    visit_runs: impl FnOnce(&mut dyn FnMut(Range<usize>) -> bool),
) {
    struct TailLeafCursor {
        leaf_idx: usize,
        next_ord: usize,
        covered_end: usize,
    }

    let leaves = &mut input.leaves;
    let mut eligible = Vec::with_capacity(leaves.len());
    for (leaf_idx, leaf) in leaves.iter().enumerate() {
        if !leaf.plan.usage.is_output_only() {
            continue;
        }
        let LeafFetchLayout::Sparse {
            dict,
            highest_delivered_ordinal,
            ..
        } = &leaf.layout
        else {
            continue;
        };
        // The head requests each payload leaf's dictionary prefix first; a
        // declined prefix is never retried by lookahead.
        if leaf.plan.dict_prefix_range.is_some()
            && !matches!(
                dict,
                SlotState::Delivered | SlotState::Ready(_) | SlotState::InFlight { .. }
            )
        {
            continue;
        }
        let oi = leaf
            .plan
            .validated_oi
            .as_ref()
            .expect("sparse leaf carries validated OffsetIndex");
        let next_ord = highest_delivered_ordinal.map_or(0, |n| n.saturating_add(1));
        let Some(first_page) = oi.pages.get(next_ord) else {
            continue;
        };
        eligible.push(TailLeafCursor {
            leaf_idx,
            next_ord,
            covered_end: first_page.first_row_index,
        });
    }
    if eligible.is_empty() {
        return;
    }

    let mut min_covered_end = eligible
        .iter()
        .map(|c| c.covered_end)
        .min()
        .unwrap_or(usize::MAX);
    let mut work = work_limit;
    let mut visit_fn = |rows: Range<usize>| -> bool {
        if rows.is_empty() || rows.end <= min_covered_end {
            return true;
        }
        let mut next_min = usize::MAX;
        for cursor in &mut eligible {
            if cursor.covered_end < rows.end {
                let leaf = &mut leaves[cursor.leaf_idx];
                let oi = leaf
                    .plan
                    .validated_oi
                    .as_ref()
                    .expect("sparse leaf carries validated OffsetIndex");
                let LeafFetchLayout::Sparse { pages, .. } = &mut leaf.layout else {
                    unreachable!("eligible cursor references sparse leaf");
                };
                let rel = oi.pages[cursor.next_ord..].partition_point(|p| {
                    p.first_row_index < rows.start
                        && p.first_row_index.saturating_add(p.row_count) <= rows.start
                });
                let mut ord = cursor.next_ord + rel;
                while let Some(page) = oi.pages.get(ord) {
                    if page.first_row_index >= rows.end {
                        break;
                    }
                    if pages.get(ord).is_none() {
                        if work == 0 {
                            return false;
                        }
                        work -= 1;
                        if let Some(next) = issue_slot(
                            tracker,
                            plan_idx,
                            row_group,
                            leaf.plan.leaf,
                            LeafSlot {
                                leaf_idx: cursor.leaf_idx,
                                kind: SlotKind::Page(ord),
                            },
                            page_byte_range(page),
                            IoIntent::Prefetch,
                            prefetch_budget,
                            projected_bytes,
                        ) {
                            pages.insert(ord, next);
                            if *projected_bytes >= prefetch_budget {
                                return false;
                            }
                        }
                    }
                    ord += 1;
                }
                cursor.next_ord = ord;
                cursor.covered_end = oi.pages.get(ord).map_or(usize::MAX, |p| p.first_row_index);
            }
            next_min = next_min.min(cursor.covered_end);
        }
        min_covered_end = next_min;
        min_covered_end != usize::MAX
    };
    visit_runs(&mut visit_fn);
}

#[cfg(test)]
mod tests {
    use par1_format::types::CompressionCodec;

    use super::*;
    use crate::file::validate::{ValidatedOffsetIndex, ValidatedPage};
    use crate::scan::plan::{FetchStrategy, LeafFetchPlan};
    use crate::selection::RowSelection;
    use crate::value::ChunkDecodeInfo;

    #[test]
    fn prefetch_payload_tail_skips_covered_runs_and_keeps_spanning_pages() {
        let leaf = LeafFetchPlan {
            leaf: 0,
            usage: ColumnUsage::OUTPUT,
            meta: ChunkDecodeInfo {
                codec: CompressionCodec::UNCOMPRESSED,
                num_values: 300,
                num_rows: 300,
                file_offset: 100,
            },
            uncompressed_size: 80,
            chunk_range: 100..180,
            padded_range: 100..180,
            validated_oi: Some(ValidatedOffsetIndex {
                pages: vec![
                    ValidatedPage {
                        offset: 100,
                        compressed_page_size: 20,
                        first_row_index: 0,
                        row_count: 100,
                    },
                    ValidatedPage {
                        offset: 120,
                        compressed_page_size: 20,
                        first_row_index: 100,
                        row_count: 0,
                    },
                    ValidatedPage {
                        offset: 140,
                        compressed_page_size: 20,
                        first_row_index: 100,
                        row_count: 100,
                    },
                    ValidatedPage {
                        offset: 160,
                        compressed_page_size: 20,
                        first_row_index: 200,
                        row_count: 100,
                    },
                ],
                rg_num_rows: 300,
            }),
            dict_prefix_range: None,
            filter_selection: None,
        };

        let mut input = RowGroupInput::for_strategy(
            FetchStrategy::FilterFirst,
            vec![leaf],
            &RowSelection::all(300),
        );
        let mut tracker = RequestTracker::new();
        let mut projected = 0;
        assert!(input.request_range(
            &mut tracker,
            0,
            0,
            ColumnUsage::OUTPUT,
            0..1,
            IoIntent::Required,
            u64::MAX,
            &mut projected,
        ));
        assert_eq!(tracker.pending_len(), 1);

        prefetch_payload_tail_runs(
            &mut input,
            &mut tracker,
            (0, 0),
            u64::MAX,
            &mut projected,
            3,
            |visit| {
                for row in 1..100 {
                    if !visit(row..row + 1) {
                        return;
                    }
                }
                if !visit(100..101) {
                    return;
                }
                let _ = visit(250..251);
            },
        );
        assert_eq!(tracker.pending_len(), 4);
        assert_eq!(projected, 80);
    }
}
