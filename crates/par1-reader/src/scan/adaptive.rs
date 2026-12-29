//! Cross-row-group adaptive feedback re-exports and adaptive fetch-policy
//! selection ([`resolve_fetch_strategy`]).

pub(super) use crate::decode::AdaptiveFeedback;

use super::plan::{FetchStrategy, LeafFetchPlan};
use super::ranges::pages_for_selection;
use crate::io::IoHints;
use crate::selection::RowSelection;
use crate::settings::FetchPolicy;

/// Resolves whether to use [`FetchStrategy::FilterFirst`] or
/// [`FetchStrategy::RowGroup`] for a row group.
pub(super) fn resolve_fetch_strategy(
    policy: FetchPolicy,
    has_active_filters: bool,
    hints: IoHints,
    leaves: &[LeafFetchPlan],
    selection: &RowSelection,
    partial_selection: Option<&RowSelection>,
    feedback: &AdaptiveFeedback,
) -> FetchStrategy {
    if !has_active_filters {
        return FetchStrategy::RowGroup;
    }
    let has_output_only = leaves.iter().any(|l| l.usage.is_output_only());
    let has_indexed_filter = leaves
        .iter()
        .any(|l| l.usage.has_filter() && l.validated_oi.is_some());

    match policy {
        FetchPolicy::RowGroup => FetchStrategy::RowGroup,
        FetchPolicy::FilterFirst => {
            if has_output_only || has_indexed_filter {
                FetchStrategy::FilterFirst
            } else {
                FetchStrategy::RowGroup
            }
        }
        FetchPolicy::Adaptive => {
            if hints.in_memory() || !has_output_only {
                return FetchStrategy::RowGroup;
            }
            let (filter_bytes, payload_bytes) = estimate_selected_bytes(leaves, selection);
            let total_bytes = filter_bytes.saturating_add(payload_bytes);
            if total_bytes == 0 {
                return FetchStrategy::RowGroup;
            }
            let has_guaranteed_rows = partial_selection
                .is_some_and(|partial| partial.selected_rows() < selection.selected_rows());
            let target = partial_selection.unwrap_or(selection);
            let (indexed_page_bytes, whole_rg_bytes) =
                estimate_skippable_payload_bytes(leaves, target, has_guaranteed_rows);
            if indexed_page_bytes == 0 && whole_rg_bytes == 0 {
                return FetchStrategy::RowGroup;
            }
            let filter_share_small = filter_bytes.saturating_mul(2) <= total_bytes;
            let indexed_saved = match feedback.survival_ratio() {
                Some(ratio) if ratio >= 0.5 => {
                    if feedback.row_group_hit_rate().is_none() {
                        return FetchStrategy::RowGroup;
                    }
                    0
                }
                Some(ratio) => (indexed_page_bytes as f64 * (1.0 - ratio)) as u64,
                None => indexed_page_bytes,
            };
            let empty_rg_prob = match feedback.row_group_hit_rate() {
                Some(hit_rate) => {
                    let observed_empty = (1.0 - hit_rate).clamp(0.0, 1.0);
                    let poisson_empty = feedback
                        .survival_ratio()
                        .map_or(0.0, |p| (-(p * target.selected_rows() as f64)).exp());
                    observed_empty.max(poisson_empty)
                }
                None => 1.0,
            };
            let whole_rg_saved = (whole_rg_bytes as f64 * empty_rg_prob) as u64;
            let est_saved = indexed_saved.saturating_add(whole_rg_saved);
            if filter_share_small && est_saved > hints.coalesce_gap() {
                FetchStrategy::FilterFirst
            } else {
                FetchStrategy::RowGroup
            }
        }
    }
}

/// Estimates compressed bytes of filter leaves vs output-only payload leaves
/// overlapping `selection`.
fn estimate_selected_bytes(leaves: &[LeafFetchPlan], selection: &RowSelection) -> (u64, u64) {
    let mut filter_bytes: u64 = 0;
    let mut payload_bytes: u64 = 0;
    for l in leaves {
        let bytes: u64 = if let Some(oi) = &l.validated_oi {
            let ords = pages_for_selection(oi, selection);
            let page_sum: u64 = ords
                .into_iter()
                .map(|o| oi.pages[o].compressed_page_size)
                .sum();
            let dict = l.dict_prefix_range.as_ref().map_or(0, |r| r.end - r.start);
            page_sum.saturating_add(dict)
        } else {
            l.chunk_range.end.saturating_sub(l.chunk_range.start)
        };
        if l.usage.has_filter() {
            filter_bytes = filter_bytes.saturating_add(bytes);
        } else if l.usage.has_output() {
            payload_bytes = payload_bytes.saturating_add(bytes);
        }
    }
    (filter_bytes, payload_bytes)
}

/// Splits potentially skippable compressed bytes of output-only payload leaves
/// into `(indexed_page_bytes, whole_rg_bytes)`:
/// - `indexed_page_bytes`: data pages overlapping `target` that can be omitted
///   individually via page-level filtering.
/// - `whole_rg_bytes`: dictionary prefixes of overlapping indexed leaves and
///   full ranges of unindexed leaves, which can only be skipped when an entire
///   row group yields zero surviving rows (`!has_guaranteed_rows`).
fn estimate_skippable_payload_bytes(
    leaves: &[LeafFetchPlan],
    target: &RowSelection,
    has_guaranteed_rows: bool,
) -> (u64, u64) {
    if target.selects_none() {
        return (0, 0);
    }
    let mut indexed_page_bytes: u64 = 0;
    let mut whole_rg_bytes: u64 = 0;
    for l in leaves {
        if !l.usage.is_output_only() {
            continue;
        }
        if let Some(oi) = &l.validated_oi {
            let partial_ords = pages_for_selection(oi, target);
            if !partial_ords.is_empty() {
                let page_sum: u64 = partial_ords
                    .into_iter()
                    .map(|o| oi.pages[o].compressed_page_size)
                    .fold(0, u64::saturating_add);
                indexed_page_bytes = indexed_page_bytes.saturating_add(page_sum);
                if !has_guaranteed_rows {
                    let dict = l
                        .dict_prefix_range
                        .as_ref()
                        .map_or(0, |r| r.end.saturating_sub(r.start));
                    whole_rg_bytes = whole_rg_bytes.saturating_add(dict);
                }
            }
        } else if !has_guaranteed_rows {
            whole_rg_bytes = whole_rg_bytes
                .saturating_add(l.chunk_range.end.saturating_sub(l.chunk_range.start));
        }
    }
    (indexed_page_bytes, whole_rg_bytes)
}

#[cfg(test)]
mod tests {
    use par1_format::types::CompressionCodec;

    use super::*;
    use crate::decode::ColumnUsage;
    use crate::file::validate::{ValidatedOffsetIndex, ValidatedPage};
    use crate::value::ChunkDecodeInfo;

    #[test]
    fn adaptive_fetch_bounds_estimated_savings_to_partial_pages() {
        let make_leaf = |leaf: usize, usage: ColumnUsage, page_size: u64, dict_size: u64| {
            let data_start = 100 + dict_size;
            LeafFetchPlan {
                leaf,
                usage,
                meta: ChunkDecodeInfo {
                    codec: CompressionCodec::UNCOMPRESSED,
                    num_values: 1000,
                    num_rows: 1000,
                    file_offset: 100,
                },
                uncompressed_size: dict_size + page_size * 2,
                chunk_range: 100..data_start + page_size * 2,
                padded_range: 100..data_start + page_size * 2,
                validated_oi: Some(ValidatedOffsetIndex {
                    pages: vec![
                        ValidatedPage {
                            offset: data_start,
                            compressed_page_size: page_size,
                            first_row_index: 0,
                            row_count: 500,
                        },
                        ValidatedPage {
                            offset: data_start + page_size,
                            compressed_page_size: page_size,
                            first_row_index: 500,
                            row_count: 500,
                        },
                    ],
                    rg_num_rows: 1000,
                }),
                dict_prefix_range: (dict_size > 0).then_some(100..data_start),
            }
        };
        // Payload is > 2 MiB (above REMOTE 1 MiB coalesce_gap), with a 1.5 MiB
        // dictionary prefix and two 600 KiB pages.
        let leaves = vec![
            make_leaf(0, ColumnUsage::FILTER, 4 * 1024, 0),
            make_leaf(1, ColumnUsage::OUTPUT, 600 * 1024, 1500 * 1024),
        ];
        let full = RowSelection::all(1000);
        let boundary_only = RowSelection::from_ranges(1000, std::iter::once(500..1000));
        let feedback = AdaptiveFeedback::default();

        // Without partial bounds, full payload (2.7 MiB) triggers FilterFirst.
        assert_eq!(
            resolve_fetch_strategy(
                FetchPolicy::Adaptive,
                true,
                IoHints::REMOTE,
                &leaves,
                &full,
                None,
                &feedback,
            ),
            FetchStrategy::FilterFirst
        );
        // When page 0 is statically proven AllMatched, neither page 0 nor the
        // dictionary prefix can be skipped, leaving only 600 KiB <= 1 MiB.
        assert_eq!(
            resolve_fetch_strategy(
                FetchPolicy::Adaptive,
                true,
                IoHints::REMOTE,
                &leaves,
                &full,
                Some(&boundary_only),
                &feedback,
            ),
            FetchStrategy::RowGroup
        );
        // If every surviving row is partial, both pages and dict prefix count.
        assert_eq!(
            resolve_fetch_strategy(
                FetchPolicy::Adaptive,
                true,
                IoHints::REMOTE,
                &leaves,
                &full,
                Some(&full),
                &feedback,
            ),
            FetchStrategy::FilterFirst
        );
        // When prior row groups consistently hit, the 1.5 MiB dictionary prefix
        // is not skippable; only 60% of 1.2 MiB data pages (720 KiB <= 1 MiB)
        // can be saved, so Adaptive switches to RowGroup.
        let mut hitting = AdaptiveFeedback::default();
        hitting.record_survival_ratio(0.4);
        hitting.record_row_group_hit(true);
        assert_eq!(
            resolve_fetch_strategy(
                FetchPolicy::Adaptive,
                true,
                IoHints::REMOTE,
                &leaves,
                &full,
                None,
                &hitting,
            ),
            FetchStrategy::RowGroup
        );
        // When prior row groups matched zero rows, the dictionary prefix stays
        // skippable so Adaptive remains on FilterFirst.
        let mut empty = AdaptiveFeedback::default();
        empty.record_survival_ratio(0.0);
        empty.record_row_group_hit(false);
        assert_eq!(
            resolve_fetch_strategy(
                FetchPolicy::Adaptive,
                true,
                IoHints::REMOTE,
                &leaves,
                &full,
                None,
                &empty,
            ),
            FetchStrategy::FilterFirst
        );
        // Unindexed payload with guaranteed surviving rows stays RowGroup.
        let mut unindexed = leaves;
        unindexed[1].validated_oi = None;
        assert_eq!(
            resolve_fetch_strategy(
                FetchPolicy::Adaptive,
                true,
                IoHints::REMOTE,
                &unindexed,
                &full,
                Some(&boundary_only),
                &feedback,
            ),
            FetchStrategy::RowGroup
        );
        // Mixed indexed (100 KiB pages) + unindexed (2 MiB chunk) scales the
        // unindexed chunk by row-group hit rate rather than page survival.
        let mut unindexed_leaf = make_leaf(2, ColumnUsage::OUTPUT, 1024 * 1024, 0);
        unindexed_leaf.validated_oi = None;
        let mixed = vec![
            make_leaf(0, ColumnUsage::FILTER, 4 * 1024, 0),
            make_leaf(1, ColumnUsage::OUTPUT, 50 * 1024, 0),
            unindexed_leaf,
        ];
        assert_eq!(
            resolve_fetch_strategy(
                FetchPolicy::Adaptive,
                true,
                IoHints::REMOTE,
                &mixed,
                &full,
                None,
                &hitting,
            ),
            FetchStrategy::RowGroup
        );
        assert_eq!(
            resolve_fetch_strategy(
                FetchPolicy::Adaptive,
                true,
                IoHints::REMOTE,
                &mixed,
                &full,
                None,
                &empty,
            ),
            FetchStrategy::FilterFirst
        );

        // Ultra-selective point lookup (`1 / 250_000` rows surviving) with one
        // initial RG hit must keep `FilterFirst` via Poisson empty-RG estimate
        // instead of collapsing to eager `RowGroup` for subsequent RGs.
        let mut unindexed_large = make_leaf(1, ColumnUsage::OUTPUT, 4 * 1024 * 1024, 0);
        unindexed_large.validated_oi = None;
        let point_lookup_leaves = vec![
            make_leaf(0, ColumnUsage::FILTER, 1024 * 1024, 0),
            unindexed_large,
        ];
        let large_rg = RowSelection::all(250_000);
        let mut ultra_selective = AdaptiveFeedback::default();
        ultra_selective.record_survival_ratio(1.0 / 250_000.0);
        ultra_selective.record_row_group_hit(true);
        assert_eq!(
            resolve_fetch_strategy(
                FetchPolicy::Adaptive,
                true,
                IoHints::REMOTE,
                &point_lookup_leaves,
                &large_rg,
                None,
                &ultra_selective,
            ),
            FetchStrategy::FilterFirst
        );
        // Moderate selectivity (5% of 250k rows -> virtually certain RG hit)
        // still switches to `RowGroup` to save the second RTT.
        let mut moderate = AdaptiveFeedback::default();
        moderate.record_survival_ratio(0.05);
        moderate.record_row_group_hit(true);
        assert_eq!(
            resolve_fetch_strategy(
                FetchPolicy::Adaptive,
                true,
                IoHints::REMOTE,
                &point_lookup_leaves,
                &large_rg,
                None,
                &moderate,
            ),
            FetchStrategy::RowGroup
        );
        // Filter share between 25% and 50% (3 MiB filter vs 7 MiB payload)
        // allows `FilterFirst`; filter share > 50% stays `RowGroup`.
        let mut payload_7m = make_leaf(1, ColumnUsage::OUTPUT, 3_500 * 1024, 0);
        payload_7m.validated_oi = None;
        let share_30_pct = vec![
            make_leaf(0, ColumnUsage::FILTER, 1_500 * 1024, 0),
            payload_7m,
        ];
        assert_eq!(
            resolve_fetch_strategy(
                FetchPolicy::Adaptive,
                true,
                IoHints::REMOTE,
                &share_30_pct,
                &large_rg,
                None,
                &feedback,
            ),
            FetchStrategy::FilterFirst
        );
        let mut payload_4m = make_leaf(1, ColumnUsage::OUTPUT, 2_000 * 1024, 0);
        payload_4m.validated_oi = None;
        let share_60_pct = vec![
            make_leaf(0, ColumnUsage::FILTER, 3_000 * 1024, 0),
            payload_4m,
        ];
        assert_eq!(
            resolve_fetch_strategy(
                FetchPolicy::Adaptive,
                true,
                IoHints::REMOTE,
                &share_60_pct,
                &large_rg,
                None,
                &feedback,
            ),
            FetchStrategy::RowGroup
        );
    }
}
