//! Structural validation of Parquet [`OffsetIndex`] and [`ColumnIndex`]
//! metadata before page-index pruning or page-range seeking.
//!
//! Validation runs uniformly on indexes loaded by
//! [`PageIndexLoader`](super::PageIndexLoader) and on indexes returned by any
//! external [`PageIndexProvider`](super::PageIndexProvider). Any invalid index
//! is discarded for its column only so other columns continue pruning.

use std::cmp::Ordering;
use std::ops::Range;

use par1_format::errors::{ParquetError, Result};
use par1_format::metadata::{ColumnChunkRef, ColumnIndex, FileMetaData, OffsetIndex};
use par1_format::schema::ColumnDescriptor;
use par1_format::types::{ColumnOrder, ConvertedType, PhysicalType, SortOrder};

use par1_ir::column::Int256;

use super::value_types::{F16, is_decimal_column, is_float_column};

/// Validated metadata for one data page in an [`OffsetIndex`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ValidatedPage {
    /// File byte offset of the page header.
    pub(crate) offset: u64,
    /// Compressed byte size of the page (header included, strictly positive).
    pub(crate) compressed_page_size: u64,
    /// Row-group-local index of the first row starting in this page.
    pub(crate) first_row_index: usize,
    /// Strictly positive number of rows owned by this page.
    pub(crate) row_count: usize,
}

/// Structurally validated [`OffsetIndex`] for one column chunk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ValidatedOffsetIndex {
    /// Pages in strictly ascending byte-offset and `first_row_index` order.
    pub(crate) pages: Vec<ValidatedPage>,
    /// Total rows in the enclosing row group.
    pub(crate) rg_num_rows: usize,
}

impl ValidatedOffsetIndex {
    /// Returns `(first_row_index, row_count)` pairs for
    /// [`RowSelection::from_page_mask`](crate::RowSelection::from_page_mask).
    pub(crate) fn page_row_ranges(&self) -> Vec<(usize, usize)> {
        self.pages
            .iter()
            .map(|p| (p.first_row_index, p.row_count))
            .collect()
    }

    /// Whether some page lies wholly inside the row range `gap`, so a read
    /// that skips `gap` skips that page's bytes too.
    pub(crate) fn has_page_within(&self, gap: &Range<usize>) -> bool {
        let first = self
            .pages
            .partition_point(|p| p.first_row_index < gap.start);
        self.pages
            .get(first)
            .is_some_and(|p| p.first_row_index.saturating_add(p.row_count) <= gap.end)
    }
}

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
pub(crate) fn chunk_range(meta: ColumnChunkRef<'_>, file_size: u64) -> Result<Range<u64>> {
    if meta.file_path().is_some_and(|p| !p.is_empty()) {
        return crate::nyi("Reading column chunks in other files (ColumnChunk.file_path)");
    }
    let data = meta.data_page_offset();
    let start = match meta.dictionary_page_offset() {
        Some(dictionary) if dictionary > 0 && dictionary < data => dictionary,
        _ => data,
    };
    let invalid = |what: &str| {
        ParquetError::general_fmt(format_args!(
            "Invalid column chunk metadata: {what} (data page offset {data}, dictionary page \
             offset {:?}, compressed size {})",
            meta.dictionary_page_offset(),
            meta.total_compressed_size()
        ))
    };
    let start = u64::try_from(start).map_err(|_| invalid("a negative offset"))?;
    let len =
        u64::try_from(meta.total_compressed_size()).map_err(|_| invalid("a negative size"))?;
    if len == 0 {
        return Err(invalid(&format!(
            "no bytes for {} values",
            meta.num_values()
        )));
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

/// Validates `offset_index` against its owning `chunk_range` and `rg_num_rows`,
/// returning `None` if any structural invariant fails so the caller can
/// gracefully discard only this column's index.
///
/// Rejects:
/// - negative `rg_num_rows`
/// - empty `page_locations` when `rg_num_rows > 0` (or non-empty when `0`)
/// - `loc[0].first_row_index != 0`
/// - `compressed_page_size <= 0`
/// - any page overflowing or falling outside `[chunk_range.start, chunk_range.end]`
/// - overlapping or non-monotonic byte offsets (`loc[i].offset < prev_end`)
/// - non-strictly-increasing `first_row_index` (`loc[i].first_row_index <= loc[i - 1].first_row_index`,
///   guarding against 0-row repeated continuation pages)
/// - `loc[i].first_row_index >= rg_num_rows`
pub(crate) fn validate_offset_index(
    offset_index: &OffsetIndex,
    chunk_range: Range<u64>,
    rg_num_rows: i64,
) -> Option<ValidatedOffsetIndex> {
    let rg_rows = usize::try_from(rg_num_rows).ok()?;
    let locs = offset_index.page_locations();
    if locs.is_empty() {
        return (rg_rows == 0).then_some(ValidatedOffsetIndex {
            pages: Vec::new(),
            rg_num_rows: 0,
        });
    }
    if rg_rows == 0 || locs[0].first_row_index() != 0 {
        return None;
    }

    let mut pages = Vec::with_capacity(locs.len());
    let mut prev_end: u64 = 0;
    let mut prev_first_row: usize = 0;

    for (i, loc) in locs.iter().enumerate() {
        if loc.compressed_page_size() <= 0 {
            return None;
        }
        let offset = u64::try_from(loc.offset()).ok()?;
        let size = u64::try_from(loc.compressed_page_size()).ok()?;
        let page_end = offset.checked_add(size)?;
        if offset < chunk_range.start || page_end > chunk_range.end {
            return None;
        }
        if i > 0 && offset < prev_end {
            return None;
        }

        let first_row = usize::try_from(loc.first_row_index()).ok()?;
        if first_row >= rg_rows {
            return None;
        }
        if i > 0 && first_row <= prev_first_row {
            return None;
        }

        let next_row = match locs.get(i + 1) {
            Some(next) => usize::try_from(next.first_row_index()).ok()?,
            None => rg_rows,
        };
        let row_count = next_row.checked_sub(first_row)?;
        if row_count == 0 {
            return None;
        }

        pages.push(ValidatedPage {
            offset,
            compressed_page_size: size,
            first_row_index: first_row,
            row_count,
        });
        prev_end = page_end;
        prev_first_row = first_row;
    }

    Some(ValidatedOffsetIndex {
        pages,
        rg_num_rows: rg_rows,
    })
}

/// Validates `column_index` paired with a validated `offset_index`, checking:
/// - matching page counts
/// - `null_counts` and `nan_counts` length alignment and non-negativity
/// - `null_pages[i]` vs `null_counts[i] == Some(0)` contradiction (and
///   `null_counts[i] > row_count` on non-repeated columns)
/// - fixed-width and `FIXED_LEN_BYTE_ARRAY` byte widths on non-null pages
///   (distinguishing all-null pages from valid empty `BYTE_ARRAY` values)
/// - `min[i] <= max[i]` ordering consistency
/// - `TYPE_DEFINED_ORDER` `NaN` pollution on floating-point columns
pub(crate) fn validate_column_index(
    column_index: &ColumnIndex,
    offset_index: &ValidatedOffsetIndex,
    file_meta: &FileMetaData,
    leaf: usize,
    descr: &ColumnDescriptor,
) -> bool {
    let n = column_index.num_pages();
    if n != offset_index.pages.len() {
        return false;
    }

    let non_repeated = descr.max_rep_level() == 0;
    let null_counts = column_index.null_counts();
    if let Some(null_counts) = null_counts {
        if null_counts.len() != n {
            return false;
        }
        for (i, &nc) in null_counts.iter().enumerate() {
            let Ok(nc_usize) = usize::try_from(nc) else {
                return false;
            };
            let row_count = offset_index.pages[i].row_count;
            if column_index.is_null_page(i)
                && ((nc_usize == 0 && row_count > 0) || (non_repeated && nc_usize != row_count))
            {
                return false;
            }
            if non_repeated && nc_usize > row_count {
                return false;
            }
        }
    }

    if let Some(nan_counts) = column_index.nan_counts() {
        if nan_counts.len() != n {
            return false;
        }
        for (i, &nan_c) in nan_counts.iter().enumerate() {
            let Ok(nan_usize) = usize::try_from(nan_c) else {
                return false;
            };
            if column_index.is_null_page(i) && nan_usize > 0 {
                return false;
            }
            if non_repeated {
                let row_count = offset_index.pages[i].row_count;
                if nan_usize > row_count {
                    return false;
                }
                if let Some(null_counts) = null_counts {
                    let null_usize = usize::try_from(null_counts[i]).unwrap_or(usize::MAX);
                    if null_usize.saturating_add(nan_usize) > row_count {
                        return false;
                    }
                }
            }
        }
    }

    let order = file_meta.column_order(leaf);
    let is_float = is_float_column(descr);
    let is_decimal = is_decimal_column(descr);
    let expected_fixed_len = expected_fixed_width(descr);

    for i in 0..n {
        if column_index.is_null_page(i) {
            continue;
        }
        let (Some(min_b), Some(max_b)) = (column_index.min_value(i), column_index.max_value(i))
        else {
            return false;
        };

        // Fixed-width and FLBA length check (BYTE_ARRAY allows empty b"").
        if let Some(expected) = expected_fixed_len {
            if expected == 0 || min_b.len() != expected || max_b.len() != expected {
                return false;
            }
        } else if descr.physical_type() == PhysicalType::FIXED_LEN_BYTE_ARRAY {
            return false;
        }

        // Floating-point NaN pollution and min <= max validation.
        if is_float {
            let ieee_total = matches!(order, Some(ColumnOrder::IEEE_754_TOTAL_ORDER));
            if !validate_float_page_bounds(descr.physical_type(), min_b, max_b, ieee_total) {
                return false;
            }
            continue;
        }

        // Non-float min <= max check for columns with defined order.
        if !validate_non_float_page_bounds(descr, is_decimal, min_b, max_b) {
            return false;
        }
    }

    true
}

fn expected_fixed_width(descr: &ColumnDescriptor) -> Option<usize> {
    match descr.physical_type() {
        PhysicalType::BOOLEAN => Some(1),
        PhysicalType::INT32 | PhysicalType::FLOAT => Some(4),
        PhysicalType::INT64 | PhysicalType::DOUBLE => Some(8),
        PhysicalType::INT96 => Some(12),
        PhysicalType::FIXED_LEN_BYTE_ARRAY => usize::try_from(descr.type_length()?).ok(),
        PhysicalType::BYTE_ARRAY => None,
    }
}

fn validate_float_page_bounds(
    physical: PhysicalType,
    min_b: &[u8],
    max_b: &[u8],
    ieee_total: bool,
) -> bool {
    macro_rules! ordered {
        ($float:ty) => {{
            let (Ok(a), Ok(b)) = (min_b.try_into(), max_b.try_into()) else {
                return false;
            };
            let (mn, mx) = (<$float>::from_le_bytes(a), <$float>::from_le_bytes(b));
            if ieee_total {
                mn.total_cmp(&mx) != Ordering::Greater
            } else {
                !mn.is_nan() && !mx.is_nan() && mn <= mx
            }
        }};
    }
    match physical {
        PhysicalType::FLOAT => ordered!(f32),
        PhysicalType::DOUBLE => ordered!(f64),
        PhysicalType::FIXED_LEN_BYTE_ARRAY => ordered!(F16),
        _ => false,
    }
}

fn validate_non_float_page_bounds(
    descr: &ColumnDescriptor,
    is_decimal: bool,
    min_b: &[u8],
    max_b: &[u8],
) -> bool {
    let sort = ColumnOrder::sort_order_for_type(
        descr.logical_type(),
        descr.converted_type(),
        descr.physical_type(),
        true,
    );
    if sort == SortOrder::UNDEFINED
        || descr.physical_type() == PhysicalType::INT96
        || descr.converted_type() == Some(ConvertedType::INTERVAL)
    {
        return true;
    }

    match descr.physical_type() {
        PhysicalType::BOOLEAN => (min_b[0] != 0) <= (max_b[0] != 0),
        PhysicalType::INT32 => {
            let (Ok(a), Ok(b)) = (<[u8; 4]>::try_from(min_b), <[u8; 4]>::try_from(max_b)) else {
                return false;
            };
            if !is_decimal && sort == SortOrder::UNSIGNED {
                u32::from_le_bytes(a) <= u32::from_le_bytes(b)
            } else {
                i32::from_le_bytes(a) <= i32::from_le_bytes(b)
            }
        }
        PhysicalType::INT64 => {
            let (Ok(a), Ok(b)) = (<[u8; 8]>::try_from(min_b), <[u8; 8]>::try_from(max_b)) else {
                return false;
            };
            if !is_decimal && sort == SortOrder::UNSIGNED {
                u64::from_le_bytes(a) <= u64::from_le_bytes(b)
            } else {
                i64::from_le_bytes(a) <= i64::from_le_bytes(b)
            }
        }
        PhysicalType::BYTE_ARRAY | PhysicalType::FIXED_LEN_BYTE_ARRAY => {
            if is_decimal {
                match (Int256::from_be_signed(min_b), Int256::from_be_signed(max_b)) {
                    (Some(mn), Some(mx)) => mn <= mx,
                    _ => false,
                }
            } else {
                min_b <= max_b
            }
        }
        _ => true,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use par1_format::metadata::{
        ColumnIndexBuilder, FileMetaData, OffsetIndex, OffsetIndexBuilder, PageLocation,
    };
    use par1_format::schema::{SchemaDescriptor, SchemaType};
    use par1_format::types::{ColumnOrder, LogicalType, PhysicalType, Repetition, SortOrder};

    use super::*;

    fn single_col_meta(
        physical: PhysicalType,
        logical: Option<LogicalType>,
        len: Option<i32>,
        orders: Option<Vec<ColumnOrder>>,
    ) -> FileMetaData {
        let mut b =
            SchemaType::primitive_builder("c", physical).with_repetition(Repetition::OPTIONAL);
        if let Some(l) = logical {
            b = b.with_logical_type(Some(l));
        }
        if let Some(l) = len {
            b = b.with_length(l);
        }
        let root = SchemaType::group_builder("root")
            .with_fields(vec![SchemaType::Primitive(Arc::new(b.build().unwrap()))])
            .build()
            .unwrap();
        let sd = Arc::new(SchemaDescriptor::new(root));
        FileMetaData::new(2, 100, Some("par1".into()), None, sd, orders)
    }

    fn make_loc(offset: i64, size: i32, first_row_index: i64) -> PageLocation {
        PageLocation::new(offset, size, first_row_index)
    }

    #[test]
    fn offset_index_validation_rejects_corrupt_and_zero_row_repeated_pages() {
        // Valid 3-page OffsetIndex within chunk [100..400) for 30 rows.
        let mut oib = OffsetIndexBuilder::new();
        oib.append(100, 80, 10, None);
        oib.append(180, 90, 12, None);
        oib.append(270, 130, 8, None);
        let valid_oi = oib.build();
        let validated = validate_offset_index(&valid_oi, 100..400, 30).unwrap();
        assert_eq!(validated.pages.len(), 3);
        assert_eq!(
            validated.page_row_ranges(),
            vec![(0, 10), (10, 12), (22, 8)]
        );

        // Empty page_locations with rg_num_rows > 0 -> rejected; rg_num_rows == 0 -> accepted.
        let empty = OffsetIndex::default();
        assert!(validate_offset_index(&empty, 100..400, 10).is_none());
        assert!(validate_offset_index(&empty, 100..400, 0).is_some());

        // Arrow C++ 0-row repeated continuation page (duplicate first_row_index == 10) -> rejected!
        let repeated_zero = OffsetIndex::new(
            vec![
                make_loc(100, 50, 0),
                make_loc(150, 50, 10),
                make_loc(200, 50, 10), // 0-row continuation page!
                make_loc(250, 50, 20),
            ],
            None,
        );
        assert!(validate_offset_index(&repeated_zero, 100..400, 30).is_none());

        // loc[0].first_row_index != 0 -> rejected.
        let bad_start = OffsetIndex::new(vec![make_loc(100, 50, 2)], None);
        assert!(validate_offset_index(&bad_start, 100..400, 10).is_none());

        // compressed_page_size <= 0 -> rejected.
        let bad_size = OffsetIndex::new(vec![make_loc(100, 0, 0)], None);
        assert!(validate_offset_index(&bad_size, 100..400, 10).is_none());

        // Outside chunk_range -> rejected.
        let out_of_chunk = OffsetIndex::new(vec![make_loc(99, 50, 0)], None);
        assert!(validate_offset_index(&out_of_chunk, 100..400, 10).is_none());
        let past_chunk = OffsetIndex::new(vec![make_loc(360, 50, 0)], None);
        assert!(validate_offset_index(&past_chunk, 100..400, 10).is_none());

        // Overlapping byte offsets -> rejected.
        let overlap = OffsetIndex::new(vec![make_loc(100, 60, 0), make_loc(150, 50, 5)], None);
        assert!(validate_offset_index(&overlap, 100..400, 10).is_none());

        // first_row_index >= rg_num_rows -> rejected.
        let past_rows = OffsetIndex::new(vec![make_loc(100, 50, 0), make_loc(150, 50, 10)], None);
        assert!(validate_offset_index(&past_rows, 100..400, 10).is_none());
    }

    #[test]
    fn column_index_validation_checks_null_contradiction_flba_empty_ba_order_and_nan() {
        let mut oib = OffsetIndexBuilder::new();
        oib.append(100, 50, 5, None);
        oib.append(150, 50, 5, None);
        let voi = validate_offset_index(&oib.build(), 100..250, 10).unwrap();

        // 1) null_pages[i] == true with null_counts[i] == 0 contradicts row_count == 5.
        let int_meta = single_col_meta(
            PhysicalType::INT32,
            None,
            None,
            Some(vec![ColumnOrder::TYPE_DEFINED_ORDER(SortOrder::SIGNED)]),
        );
        let mut cib_contradict = ColumnIndexBuilder::new(PhysicalType::INT32);
        cib_contradict.append(true, &[], &[], Some(0), None);
        cib_contradict.append(
            false,
            &1i32.to_le_bytes(),
            &5i32.to_le_bytes(),
            Some(0),
            None,
        );
        let ci_contradict = cib_contradict.build().unwrap();
        assert!(!validate_column_index(
            &ci_contradict,
            &voi,
            &int_meta,
            0,
            int_meta.schema_descr().column(0)
        ));

        // 1b) Non-repeated null page with 0 < null_count < row_count is also contradictory,
        //     whereas null_count == row_count (5) is valid.
        let mut cib_partial_null = ColumnIndexBuilder::new(PhysicalType::INT32);
        cib_partial_null.append(true, &[], &[], Some(2), None);
        cib_partial_null.append(
            false,
            &1i32.to_le_bytes(),
            &5i32.to_le_bytes(),
            Some(0),
            None,
        );
        assert!(!validate_column_index(
            &cib_partial_null.build().unwrap(),
            &voi,
            &int_meta,
            0,
            int_meta.schema_descr().column(0)
        ));
        let mut cib_exact_null = ColumnIndexBuilder::new(PhysicalType::INT32);
        cib_exact_null.append(true, &[], &[], Some(5), None);
        cib_exact_null.append(
            false,
            &1i32.to_le_bytes(),
            &5i32.to_le_bytes(),
            Some(0),
            None,
        );
        assert!(validate_column_index(
            &cib_exact_null.build().unwrap(),
            &voi,
            &int_meta,
            0,
            int_meta.schema_descr().column(0)
        ));

        // 2) Inverted min > max rejected.
        let mut cib_inv = ColumnIndexBuilder::new(PhysicalType::INT32);
        cib_inv.append(
            false,
            &10i32.to_le_bytes(),
            &5i32.to_le_bytes(),
            Some(0),
            None,
        );
        cib_inv.append(
            false,
            &1i32.to_le_bytes(),
            &2i32.to_le_bytes(),
            Some(0),
            None,
        );
        assert!(!validate_column_index(
            &cib_inv.build().unwrap(),
            &voi,
            &int_meta,
            0,
            int_meta.schema_descr().column(0)
        ));

        // 3) FLBA wrong width on non-null page rejected, while empty BYTE_ARRAY b"" on non-null page is valid!
        let flba_meta = single_col_meta(
            PhysicalType::FIXED_LEN_BYTE_ARRAY,
            None,
            Some(4),
            Some(vec![ColumnOrder::TYPE_DEFINED_ORDER(SortOrder::UNSIGNED)]),
        );
        let mut cib_flba = ColumnIndexBuilder::new(PhysicalType::FIXED_LEN_BYTE_ARRAY);
        cib_flba.append(false, b"abc", b"abcd", Some(0), None);
        cib_flba.append(true, b"", b"", Some(5), None);
        assert!(!validate_column_index(
            &cib_flba.build().unwrap(),
            &voi,
            &flba_meta,
            0,
            flba_meta.schema_descr().column(0)
        ));

        let ba_meta = single_col_meta(
            PhysicalType::BYTE_ARRAY,
            Some(LogicalType::String),
            None,
            Some(vec![ColumnOrder::TYPE_DEFINED_ORDER(SortOrder::UNSIGNED)]),
        );
        let mut cib_ba = ColumnIndexBuilder::new(PhysicalType::BYTE_ARRAY);
        cib_ba.append(false, b"", b"z", Some(0), None);
        cib_ba.append(true, b"", b"", Some(5), None);
        assert!(validate_column_index(
            &cib_ba.build().unwrap(),
            &voi,
            &ba_meta,
            0,
            ba_meta.schema_descr().column(0)
        ));

        // 4) Float NaN pollution rejected under TYPE_DEFINED_ORDER, accepted under IEEE_754_TOTAL_ORDER.
        let f_td_meta = single_col_meta(
            PhysicalType::FLOAT,
            None,
            None,
            Some(vec![ColumnOrder::TYPE_DEFINED_ORDER(SortOrder::SIGNED)]),
        );
        let f_ieee_meta = single_col_meta(
            PhysicalType::FLOAT,
            None,
            None,
            Some(vec![ColumnOrder::IEEE_754_TOTAL_ORDER]),
        );
        let neg_nan = f32::from_bits(0xffc0_0000);
        let mut cib_nan = ColumnIndexBuilder::new(PhysicalType::FLOAT);
        cib_nan.append(
            false,
            &neg_nan.to_le_bytes(),
            &5.0f32.to_le_bytes(),
            Some(0),
            None,
        );
        cib_nan.append(
            false,
            &1.0f32.to_le_bytes(),
            &2.0f32.to_le_bytes(),
            Some(0),
            None,
        );
        let ci_nan = cib_nan.build().unwrap();
        assert!(!validate_column_index(
            &ci_nan,
            &voi,
            &f_td_meta,
            0,
            f_td_meta.schema_descr().column(0)
        ));
        assert!(validate_column_index(
            &ci_nan,
            &voi,
            &f_ieee_meta,
            0,
            f_ieee_meta.schema_descr().column(0)
        ));
    }

    fn chunk(
        data: i64,
        dictionary: Option<i64>,
        size: i64,
    ) -> par1_format::metadata::RowGroupMetaData {
        let meta = par1_format::metadata::ColumnChunkMetaData::default()
            .with_data_page_offset(data)
            .with_dictionary_page_offset(dictionary)
            .with_total_compressed_size(size);
        par1_format::metadata::RowGroupMetaData::from_columns([meta])
    }

    #[test]
    fn chunk_ranges() {
        let size = 1000;
        let range = |rg: &par1_format::metadata::RowGroupMetaData| chunk_range(rg.column(0), size);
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
        elsewhere
            .column_mut(0)
            .set_file_path(Some("other.parquet".into()));
        let e = range(&elsewhere).unwrap_err();
        assert!(
            matches!(e.kind(), par1_format::errors::ParquetErrorKind::NYI(_)),
            "{e}"
        );
    }
}
