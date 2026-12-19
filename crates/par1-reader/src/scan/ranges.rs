//! File byte ranges of column chunks and data pages for a row group's
//! fetch plan. The chunk range itself ([`chunk_range`], [`pad_range`]) is
//! computed in [`crate::metadata::validate`], which page-index pruning
//! shares.

use std::ops::Range;

use crate::metadata::validate::{ValidatedOffsetIndex, ValidatedPage};
pub(crate) use crate::metadata::validate::{chunk_range, pad_range};
use crate::selection::{RowSelection, SelectionRepr};

/// Optional byte range `[chunk_start, loc[0].offset)` holding any dictionary
/// page (and skipped index/unknown pages) preceding data page 0.
pub(crate) fn dict_prefix_range(chunk_start: u64, oi: &ValidatedOffsetIndex) -> Option<Range<u64>> {
    let first = oi.pages.first()?;
    (first.offset > chunk_start).then_some(chunk_start..first.offset)
}

/// Exact file byte range of one validated data page (header + compressed body).
#[inline]
pub(crate) fn page_byte_range(page: &ValidatedPage) -> Range<u64> {
    page.offset..page.offset.saturating_add(page.compressed_page_size)
}

/// Returns ascending page ordinals in `oi` whose row span overlaps `rows`.
pub(crate) fn pages_for_row_range(oi: &ValidatedOffsetIndex, rows: Range<usize>) -> Range<usize> {
    if rows.start >= rows.end || oi.pages.is_empty() {
        return 0..0;
    }
    // First page whose end (`first_row_index + row_count`) > `rows.start`.
    let first = oi
        .pages
        .partition_point(|p| p.first_row_index.saturating_add(p.row_count) <= rows.start);
    let end = first + oi.pages[first..].partition_point(|p| p.first_row_index < rows.end);
    if first < end { first..end } else { 0..0 }
}

/// Returns sorted, deduplicated page ordinals in `oi` overlapping any range in
/// `ranges` (expected sorted and non-overlapping, e.g. from `WindowSelection`).
pub(crate) fn pages_for_row_ranges(
    oi: &ValidatedOffsetIndex,
    ranges: &[Range<usize>],
) -> Vec<usize> {
    if ranges.is_empty() || oi.pages.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut page_idx = 0usize;
    for r in ranges {
        if r.start >= r.end {
            continue;
        }
        while page_idx < oi.pages.len()
            && oi.pages[page_idx]
                .first_row_index
                .saturating_add(oi.pages[page_idx].row_count)
                <= r.start
        {
            page_idx += 1;
        }
        let mut cur = page_idx;
        while cur < oi.pages.len() && oi.pages[cur].first_row_index < r.end {
            if out.last().copied() != Some(cur) {
                out.push(cur);
            }
            cur += 1;
        }
        // Keep `page_idx` on the last overlapping page in case the next range
        // falls inside that same page.
        if cur > page_idx {
            page_idx = cur - 1;
        }
    }
    out
}

/// Returns ascending page ordinals in `oi` overlapping at least one selected
/// row of `selection` directly against its representation without expanding to
/// run-length selectors.
pub(super) fn pages_for_selection(
    oi: &ValidatedOffsetIndex,
    selection: &RowSelection,
) -> Vec<usize> {
    if oi.pages.is_empty() {
        return Vec::new();
    }
    match selection.repr() {
        SelectionRepr::None(_) => Vec::new(),
        SelectionRepr::All(len) => {
            if *len >= oi.rg_num_rows {
                (0..oi.pages.len()).collect()
            } else {
                oi.pages_for_row_range(0..*len).collect()
            }
        }
        SelectionRepr::Range { rows, .. } => oi.pages_for_row_range(rows.clone()).collect(),
        SelectionRepr::Ranges { rows, .. } => pages_for_row_ranges(oi, rows),
        SelectionRepr::Bitmap(buf) => {
            if let Some(count) = buf.known_set_count() {
                if count == 0 {
                    return Vec::new();
                }
                if count == buf.len() && count >= oi.rg_num_rows {
                    return (0..oi.pages.len()).collect();
                }
            }
            let buf_len = buf.len();
            let mut out = Vec::new();
            for (ord, p) in oi.pages.iter().enumerate() {
                if p.first_row_index >= buf_len {
                    break;
                }
                let end = p.first_row_index.saturating_add(p.row_count);
                if selection.any_selected_in(p.first_row_index..end) {
                    out.push(ord);
                }
            }
            out
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metadata::validate::ValidatedPage;

    fn sample_oi(boundaries: &[(u64, u64, usize, usize)], rg_rows: usize) -> ValidatedOffsetIndex {
        ValidatedOffsetIndex {
            pages: boundaries
                .iter()
                .map(
                    |&(offset, size, first_row_index, row_count)| ValidatedPage {
                        offset,
                        compressed_page_size: size,
                        first_row_index,
                        row_count,
                    },
                )
                .collect(),
            rg_num_rows: rg_rows,
        }
    }

    #[test]
    fn offset_index_range_planning_and_boundary_dedup() {
        // Payload leaf with pages [0..60), [60..180), [180..300) and dict prefix [40..100).
        let oi = sample_oi(
            &[(100, 50, 0, 60), (150, 80, 60, 120), (230, 70, 180, 120)],
            300,
        );
        assert_eq!(dict_prefix_range(40, &oi), Some(40..100));
        assert_eq!(dict_prefix_range(100, &oi), None);
        assert_eq!(page_byte_range(&oi.pages[1]), 150..230);

        // Window 0 [0..100) touches pages 0 and 1.
        assert_eq!(pages_for_row_range(&oi, 0..100), 0..2);

        // Window 1 [100..200) touches pages 1 and 2.
        assert_eq!(pages_for_row_range(&oi, 100..200), 1..3);

        // Discontinuous selection touching only rows 10..20 and 250..260 -> pages 0 and 2 only.
        let sel = RowSelection::from_ranges(300, [10..20, 250..260]);
        assert_eq!(pages_for_selection(&oi, &sel), vec![0, 2]);

        // All / None / single Range / unverified offset Bitmap with dirty outer bits.
        assert_eq!(
            pages_for_selection(&oi, &RowSelection::all(300)),
            vec![0, 1, 2]
        );
        assert_eq!(
            pages_for_selection(&oi, &RowSelection::none(300)),
            Vec::<usize>::new()
        );
        assert_eq!(
            pages_for_selection(&oi, &RowSelection::from_range(300, 60..180)),
            vec![1]
        );
        let mut builder = par1_ir::bitmap::BitBuilder::new(320);
        builder.append_n(7, true); // dirty prefix outside slice
        let mut bits = vec![false; 300];
        bits[59] = true; // last row of page 0
        bits[180] = true; // first row of page 2
        builder.append_slice(&bits);
        builder.append_n(13, true); // dirty suffix outside slice
        let unverified = builder.finish_bit_buf().into_slice(7, 300).unwrap();
        assert_eq!(unverified.known_set_count(), None);
        let bmp_sel = RowSelection::from_bit_buf(unverified);
        assert_eq!(pages_for_selection(&oi, &bmp_sel), vec![0, 2]);
    }
}
