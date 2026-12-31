//! Pre-`OFFSET`/pre-`LIMIT` payload page survival tracking for adaptive fetch
//! scheduling.

use crate::file::validate::ValidatedOffsetIndex;
use crate::selection::WindowSelection;

/// Tracks distinct candidate and surviving payload pages (both counts and
/// compressed bytes for adaptive fetch-policy decisions), recorded per window
/// right after filter evaluation (before `OFFSET`/`LIMIT`).
#[derive(Debug)]
pub(super) struct PayloadPageTracker {
    oi: ValidatedOffsetIndex,
    highest_candidate: Option<usize>,
    pub(super) candidate_pages: usize,
    pub(super) candidate_bytes: u64,
    highest_touched: Option<usize>,
    pub(super) touched_pages: usize,
    pub(super) touched_bytes: u64,
}

impl PayloadPageTracker {
    pub(super) fn new(oi: ValidatedOffsetIndex) -> Self {
        Self {
            oi,
            highest_candidate: None,
            candidate_pages: 0,
            candidate_bytes: 0,
            highest_touched: None,
            touched_pages: 0,
            touched_bytes: 0,
        }
    }

    pub(super) fn record_candidates(&mut self, rg_start: usize, pre_filter_sel: &WindowSelection) {
        record_pages_in_window(
            &self.oi,
            rg_start,
            pre_filter_sel,
            &mut self.highest_candidate,
            &mut self.candidate_pages,
            &mut self.candidate_bytes,
        );
    }

    pub(super) fn record_surviving(&mut self, rg_start: usize, post_filter_sel: &WindowSelection) {
        record_pages_in_window(
            &self.oi,
            rg_start,
            post_filter_sel,
            &mut self.highest_touched,
            &mut self.touched_pages,
            &mut self.touched_bytes,
        );
    }
}

fn record_pages_in_window(
    oi: &ValidatedOffsetIndex,
    rg_start: usize,
    sel: &WindowSelection,
    highest: &mut Option<usize>,
    count: &mut usize,
    bytes: &mut u64,
) {
    let Some(bounds) = sel.selected_bounds() else {
        return;
    };
    let row_range = rg_start + bounds.start..rg_start + bounds.end;
    for ord in oi.pages_for_row_range(row_range) {
        if highest.is_some_and(|last| ord <= last) {
            continue;
        }
        let p = &oi.pages[ord];
        let page_start = p.first_row_index;
        let page_end = page_start.saturating_add(p.row_count);
        let rel_start = page_start.saturating_sub(rg_start);
        let rel_end = page_end.saturating_sub(rg_start).min(sel.len());
        if sel.any_selected_in(rel_start..rel_end) {
            *highest = Some(ord);
            *count += 1;
            *bytes = bytes.saturating_add(p.compressed_page_size);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::PayloadPageTracker;
    use crate::file::validate::{ValidatedOffsetIndex, ValidatedPage};
    use crate::selection::WindowSelection;

    #[test]
    fn payload_page_tracker_weights_bytes_separately_from_counts() {
        let oi = ValidatedOffsetIndex {
            pages: vec![
                ValidatedPage {
                    offset: 0,
                    compressed_page_size: 1_000,
                    first_row_index: 0,
                    row_count: 10,
                },
                ValidatedPage {
                    offset: 1_000,
                    compressed_page_size: 100,
                    first_row_index: 10,
                    row_count: 10,
                },
                ValidatedPage {
                    offset: 1_100,
                    compressed_page_size: 100,
                    first_row_index: 20,
                    row_count: 10,
                },
                ValidatedPage {
                    offset: 1_200,
                    compressed_page_size: 100,
                    first_row_index: 30,
                    row_count: 10,
                },
            ],
            rg_num_rows: 40,
        };
        let mut tracker = PayloadPageTracker::new(oi);
        tracker.record_candidates(0, &WindowSelection::All(40));
        // Two touches inside page 0 count its page and compressed bytes once.
        tracker.record_surviving(0, &WindowSelection::All(5));
        tracker.record_surviving(5, &WindowSelection::All(5));
        assert_eq!((tracker.candidate_pages, tracker.touched_pages), (4, 1));
        assert_eq!(
            (tracker.candidate_bytes, tracker.touched_bytes),
            (1_300, 1_000)
        );
        let page_ratio = tracker.touched_pages as f64 / tracker.candidate_pages as f64;
        let byte_ratio = tracker.touched_bytes as f64 / tracker.candidate_bytes as f64;
        assert!(page_ratio < 0.5 && byte_ratio > 0.5);
    }
}
