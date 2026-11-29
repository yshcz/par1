//! Where a column chunk is in the file, from its footer metadata, which is
//! untrusted and, for some writers, wrong.

use std::ops::Range;

use par1_format::errors::{ParquetError, Result};
use par1_format::metadata::ColumnChunkMetaData;

use crate::metadata::validate::{ValidatedOffsetIndex, ValidatedPage};
use crate::selection::RowSelection;

/// The bytes Arrow C++ and ClickHouse add to the chunk of an old parquet-mr
/// file for the dictionary page header its size leaves out (PARQUET-816,
/// `WriterVersion::omits_dictionary_header_from_chunk_size`): more than any
/// dictionary page header takes.
const PARQUET_816_PADDING: u64 = 100;

/// The byte range of the column chunk `meta` in a file of `file_size`
/// bytes, checked against it, before any [`pad_range`].
///
/// It starts at the dictionary page if `dictionary_page_offset` is greater
/// than 0 and less than `data_page_offset`, and at the first data page
/// otherwise (writers put 0 there, or garbage, for no dictionary); it is
/// `total_compressed_size` long. `file_offset` is never read: writers
/// disagree on what it means.
///
/// Fails on a negative offset or size, an empty chunk, an end that
/// overflows or lies past the end of the file, and a chunk in another file
/// (`file_path`), which is [`ParquetError::NYI`].
pub(crate) fn chunk_range(meta: &ColumnChunkMetaData, file_size: u64) -> Result<Range<u64>> {
    if meta.file_path.as_deref().is_some_and(|p| !p.is_empty()) {
        return crate::nyi("Reading column chunks in other files (ColumnChunk.file_path)");
    }
    let data = meta.data_page_offset;
    let start = match meta.dictionary_page_offset {
        Some(dictionary) if dictionary > 0 && dictionary < data => dictionary,
        _ => data,
    };
    let invalid = |what: &str| {
        ParquetError::General(format!(
            "Invalid column chunk metadata: {what} (data page offset {data}, dictionary page \
             offset {:?}, compressed size {})",
            meta.dictionary_page_offset, meta.total_compressed_size
        ))
    };
    let start = u64::try_from(start).map_err(|_| invalid("a negative offset"))?;
    let len = u64::try_from(meta.total_compressed_size).map_err(|_| invalid("a negative size"))?;
    if len == 0 {
        return Err(invalid(&format!("no bytes for {} values", meta.num_values)));
    }
    let end = start
        .checked_add(len)
        .ok_or_else(|| invalid("an end past 2^64"))?;
    if end > file_size {
        return Err(invalid(&format!(
            "the chunk ends at {end}, past the end of the {file_size}-byte file"
        )));
    }
    Ok(start..end)
}

/// `range`, a [`chunk_range`], padded by [`PARQUET_816_PADDING`] bytes for
/// an old parquet-mr file, as far as the file of `file_size` bytes goes.
pub(crate) fn pad_range(range: Range<u64>, file_size: u64) -> Range<u64> {
    let end = range
        .end
        .saturating_add(PARQUET_816_PADDING)
        .min(file_size)
        .max(range.end);
    range.start..end
}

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
pub(crate) fn pages_for_row_range(oi: &ValidatedOffsetIndex, rows: Range<usize>) -> Vec<usize> {
    if rows.start >= rows.end || oi.pages.is_empty() {
        return Vec::new();
    }
    // First page whose end (`first_row_index + row_count`) > `rows.start`.
    let first = oi
        .pages
        .partition_point(|p| p.first_row_index.saturating_add(p.row_count) <= rows.start);
    let mut out = Vec::new();
    for (ord, p) in oi.pages.iter().enumerate().skip(first) {
        if p.first_row_index >= rows.end {
            break;
        }
        out.push(ord);
    }
    out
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
/// row of `selection` in O(pages + runs).
pub(crate) fn pages_for_selection(
    oi: &ValidatedOffsetIndex,
    selection: &RowSelection,
) -> Vec<usize> {
    if selection.selects_none() || oi.pages.is_empty() {
        return Vec::new();
    }
    if selection.selects_all() && selection.total_rows() >= oi.rg_num_rows {
        return (0..oi.pages.len()).collect();
    }
    let mut ranges = Vec::new();
    let mut row = 0usize;
    for sel in selection.selectors() {
        let next = row.saturating_add(sel.count);
        if !sel.skip && row < next {
            ranges.push(row..next);
        }
        row = next;
    }
    pages_for_row_ranges(oi, &ranges)
}

/// Filters `ordinals` to only pages not yet fetched/loaded for this leaf
/// (`ord > last_loaded`), avoiding re-fetching or re-decompressing boundary
/// pages across adjacent row windows.
pub(crate) fn newly_needed_pages(ordinals: &[usize], last_loaded: Option<usize>) -> Vec<usize> {
    match last_loaded {
        None => ordinals.to_vec(),
        Some(last) => ordinals.iter().copied().filter(|&o| o > last).collect(),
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
        let w0 = pages_for_row_range(&oi, 0..100);
        assert_eq!(w0, vec![0, 1]);
        assert_eq!(newly_needed_pages(&w0, None), vec![0, 1]);

        // Window 1 [100..200) touches pages 1 and 2; page 1 is already loaded -> only page 2!
        let w1 = pages_for_row_range(&oi, 100..200);
        assert_eq!(w1, vec![1, 2]);
        assert_eq!(newly_needed_pages(&w1, Some(1)), vec![2]);

        // Discontinuous selection touching only rows 10..20 and 250..260 -> pages 0 and 2 only.
        let sel = RowSelection::from_ranges(300, [10..20, 250..260]);
        assert_eq!(pages_for_selection(&oi, &sel), vec![0, 2]);
    }

    fn chunk(data: i64, dictionary: Option<i64>, size: i64) -> ColumnChunkMetaData {
        let mut meta = ColumnChunkMetaData::default();
        meta.data_page_offset = data;
        meta.dictionary_page_offset = dictionary;
        meta.total_compressed_size = size;
        meta
    }

    #[test]
    fn chunk_ranges() {
        let size = 1000;
        let range = |c: &ColumnChunkMetaData| chunk_range(c, size);
        assert_eq!(range(&chunk(100, None, 50)).unwrap(), 100..150);
        assert_eq!(range(&chunk(100, Some(40), 110)).unwrap(), 40..150);
        // A dictionary offset of 0, or not before the data, is not used.
        assert_eq!(range(&chunk(100, Some(0), 50)).unwrap(), 100..150);
        assert_eq!(range(&chunk(100, Some(100), 50)).unwrap(), 100..150);
        assert_eq!(range(&chunk(100, Some(120), 50)).unwrap(), 100..150);
        assert_eq!(range(&chunk(100, Some(-5), 50)).unwrap(), 100..150);
        // Padding, up to the end of the file.
        assert_eq!(pad_range(100..150, size), 100..250);
        assert_eq!(pad_range(900..950, size), 900..1000);
        assert_eq!(pad_range(900..1000, size), 900..1000);
        for bad in [
            chunk(-1, None, 10),
            chunk(10, None, -1),
            chunk(900, None, 101),
            chunk(i64::MAX, None, i64::MAX),
            chunk(1000, None, 1),
            // Empty: checked before any padding would make it 100 bytes.
            chunk(0, None, 0),
            chunk(100, None, 0),
            chunk(100, Some(40), 0),
        ] {
            assert!(range(&bad).is_err(), "{bad:?}");
        }
        let e = range(&chunk(100, None, 0)).unwrap_err();
        assert!(e.to_string().contains("no bytes"), "{e}");
        let mut elsewhere = chunk(100, None, 50);
        elsewhere.file_path = Some("other.parquet".into());
        let e = range(&elsewhere).unwrap_err();
        assert!(matches!(e, ParquetError::NYI(_)), "{e}");
    }
}
