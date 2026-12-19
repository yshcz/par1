//! The page index of a column chunk: the column index (page minima, maxima,
//! null and NaN counts, level histograms) and the offset index (page
//! locations).

use crate::errors::{ParquetError, Result};
use crate::statistics::{cut_to_width, fixed_width};
use crate::types::{BoundaryOrder, PhysicalType};

/// The column index of a column chunk (Thrift `ColumnIndex`).
///
/// The minima of all pages are one byte buffer with an offset per page, and
/// the maxima another; a null page has no min or max. The null page flags are
/// a bitmap.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColumnIndex {
    pub(crate) num_pages: usize,
    /// Bit `i % 64` of word `i / 64` is set for a null page `i`.
    pub(crate) null_pages: Vec<u64>,
    pub(crate) min_bytes: Vec<u8>,
    /// `num_pages + 1` offsets into `min_bytes`.
    pub(crate) min_offsets: Vec<usize>,
    pub(crate) max_bytes: Vec<u8>,
    /// `num_pages + 1` offsets into `max_bytes`.
    pub(crate) max_offsets: Vec<usize>,
    pub(crate) boundary_order: BoundaryOrder,
    pub(crate) null_counts: Option<Vec<i64>>,
    pub(crate) nan_counts: Option<Vec<i64>>,
    pub(crate) repetition_level_histograms: Option<Vec<i64>>,
    pub(crate) definition_level_histograms: Option<Vec<i64>>,
}

impl ColumnIndex {
    fn empty() -> Self {
        Self {
            num_pages: 0,
            null_pages: Vec::new(),
            min_bytes: Vec::new(),
            min_offsets: vec![0],
            max_bytes: Vec::new(),
            max_offsets: vec![0],
            boundary_order: BoundaryOrder::UNORDERED,
            null_counts: Some(Vec::new()),
            nan_counts: None,
            repetition_level_histograms: None,
            definition_level_histograms: None,
        }
    }

    /// The number of pages.
    #[inline]
    pub fn num_pages(&self) -> usize {
        self.num_pages
    }

    /// Whether page `i` holds only nulls.
    ///
    /// # Panics
    ///
    /// Panics if `i >= self.num_pages()`.
    #[inline]
    pub fn is_null_page(&self, i: usize) -> bool {
        assert!(i < self.num_pages, "page {i} of {}", self.num_pages);
        self.null_pages[i / 64] & (1 << (i % 64)) != 0
    }

    /// The PLAIN-encoded min of page `i`, `None` for a null page.
    ///
    /// # Panics
    ///
    /// Panics if `i >= self.num_pages()`.
    #[inline]
    pub fn min_value(&self, i: usize) -> Option<&[u8]> {
        (!self.is_null_page(i))
            .then(|| &self.min_bytes[self.min_offsets[i]..self.min_offsets[i + 1]])
    }

    /// The PLAIN-encoded max of page `i`, `None` for a null page.
    ///
    /// # Panics
    ///
    /// Panics if `i >= self.num_pages()`.
    #[inline]
    pub fn max_value(&self, i: usize) -> Option<&[u8]> {
        (!self.is_null_page(i))
            .then(|| &self.max_bytes[self.max_offsets[i]..self.max_offsets[i + 1]])
    }

    /// Whether the page minima and maxima are ordered.
    #[inline]
    pub fn boundary_order(&self) -> BoundaryOrder {
        self.boundary_order
    }

    /// The null count of each page, if known.
    #[inline]
    pub fn null_counts(&self) -> Option<&[i64]> {
        self.null_counts.as_deref()
    }

    /// The NaN count of each page, for floating point columns.
    #[inline]
    pub fn nan_counts(&self) -> Option<&[i64]> {
        self.nan_counts.as_deref()
    }

    /// The repetition level histograms of all pages, one after the other.
    #[inline]
    pub fn repetition_level_histograms(&self) -> Option<&[i64]> {
        self.repetition_level_histograms.as_deref()
    }

    /// The definition level histograms of all pages, one after the other.
    #[inline]
    pub fn definition_level_histograms(&self) -> Option<&[i64]> {
        self.definition_level_histograms.as_deref()
    }

    /// The repetition level histogram of page `i`.
    pub fn repetition_level_histogram(&self, i: usize) -> Option<&[i64]> {
        self.page_histogram(self.repetition_level_histograms.as_deref(), i)
    }

    /// Approximate heap bytes owned by this column index, excluding
    /// `size_of::<Self>()`.
    pub fn heap_size(&self) -> usize {
        let opt_i64 = |v: &Option<Vec<i64>>| v.as_deref().map_or(0, size_of_val);
        size_of_val(self.null_pages.as_slice())
            + size_of_val(self.min_bytes.as_slice())
            + size_of_val(self.min_offsets.as_slice())
            + size_of_val(self.max_bytes.as_slice())
            + size_of_val(self.max_offsets.as_slice())
            + opt_i64(&self.null_counts)
            + opt_i64(&self.nan_counts)
            + opt_i64(&self.repetition_level_histograms)
            + opt_i64(&self.definition_level_histograms)
    }

    /// The definition level histogram of page `i`.
    pub fn definition_level_histogram(&self, i: usize) -> Option<&[i64]> {
        self.page_histogram(self.definition_level_histograms.as_deref(), i)
    }

    fn page_histogram<'a>(&self, all: Option<&'a [i64]>, i: usize) -> Option<&'a [i64]> {
        let all = all?;
        let levels = all.len().checked_div(self.num_pages)?;
        all.get(levels * i..levels * (i + 1))
    }
}

/// Builds a [`ColumnIndex`] page by page.
///
/// The values of fixed-width types are cut to their width (a `BOOLEAN` to
/// 0 or 1); a shorter value makes [`Self::build`] fail. NaN counts are kept
/// for `FLOAT`, `DOUBLE` and
/// `FIXED_LEN_BYTE_ARRAY` only, and only when every page has one (a mix
/// counts the missing ones as 0). Null counts are kept only when every page
/// has one.
///
/// An index can be made invalid ([`Self::to_invalid`]), for values without
/// an order; afterwards appends are ignored and [`Self::build`] fails.
#[derive(Debug, Clone)]
pub struct ColumnIndexBuilder {
    index: ColumnIndex,
    physical_type: PhysicalType,
    nan_counts: Vec<i64>,
    pages_with_nan_count: usize,
    /// The length of the first value shorter than the width of the type.
    short_value: Option<usize>,
    valid: bool,
}

impl ColumnIndexBuilder {
    /// An empty index of a column of type `physical_type`.
    pub fn new(physical_type: PhysicalType) -> Self {
        Self {
            index: ColumnIndex::empty(),
            physical_type,
            nan_counts: Vec::new(),
            pages_with_nan_count: 0,
            short_value: None,
            valid: true,
        }
    }

    /// Appends a page: its PLAIN-encoded min and max (ignored for a null
    /// page), its null count if known and, for floating point columns, its
    /// NaN count.
    pub fn append(
        &mut self,
        null_page: bool,
        min: &[u8],
        max: &[u8],
        null_count: Option<i64>,
        nan_count: Option<i64>,
    ) {
        if !self.valid {
            return;
        }

        let page = self.index.num_pages;
        if page.is_multiple_of(64) {
            self.index.null_pages.push(0);
        }
        if null_page {
            self.index.null_pages[page / 64] |= 1 << (page % 64);
        } else {
            for (out, v) in [
                (&mut self.index.min_bytes, min),
                (&mut self.index.max_bytes, max),
            ] {
                match cut_to_width(v, self.physical_type) {
                    Some(v) => out.extend_from_slice(v),
                    None => _ = self.short_value.get_or_insert(v.len()),
                }
            }
        }
        self.index.min_offsets.push(self.index.min_bytes.len());
        self.index.max_offsets.push(self.index.max_bytes.len());
        self.index.num_pages += 1;

        match (null_count, &mut self.index.null_counts) {
            (Some(count), Some(counts)) => counts.push(count),
            (None, counts) => *counts = None,
            (Some(_), None) => {}
        }
        self.nan_counts.push(nan_count.unwrap_or(0));
        self.pages_with_nan_count += usize::from(nan_count.is_some());
    }

    /// Appends the level histograms of the page appended last, if the column
    /// has them.
    pub fn append_histograms(&mut self, repetition: Option<&[i64]>, definition: Option<&[i64]>) {
        if !self.valid {
            return;
        }
        if let Some(h) = repetition {
            let all = self
                .index
                .repetition_level_histograms
                .get_or_insert_default();
            all.extend_from_slice(h);
        }
        if let Some(h) = definition {
            let all = self
                .index
                .definition_level_histograms
                .get_or_insert_default();
            all.extend_from_slice(h);
        }
    }

    /// Sets whether the page minima and maxima are ordered.
    pub fn set_boundary_order(&mut self, boundary_order: BoundaryOrder) {
        self.index.boundary_order = boundary_order;
    }

    /// Marks the index invalid: it will not be built.
    pub fn to_invalid(&mut self) {
        self.valid = false;
    }

    /// Whether the index is valid.
    #[inline]
    pub fn valid(&self) -> bool {
        self.valid
    }

    /// The number of pages appended.
    #[inline]
    pub fn num_pages(&self) -> usize {
        self.index.num_pages
    }

    /// The column index. Errors if the index is invalid, a value of a
    /// fixed-width type was shorter than its width, or a histogram list is
    /// not a multiple of the number of pages.
    pub fn build(self) -> Result<ColumnIndex> {
        if !self.valid {
            return Err(ParquetError::general(
                "cannot build an invalid column index",
            ));
        }
        if let Some(len) = self.short_value {
            let width = fixed_width(self.physical_type).unwrap_or_default();
            return Err(ParquetError::general_fmt(format_args!(
                "error converting value, expected {width} bytes got {len}"
            )));
        }

        let mut index = self.index;
        let pages = index.num_pages;
        for (h, name) in [
            (&index.repetition_level_histograms, "repetition"),
            (&index.definition_level_histograms, "definition"),
        ] {
            if let Some(h) = h
                && pages != 0
                && !h.len().is_multiple_of(pages)
            {
                return Err(ParquetError::general_fmt(format_args!(
                    "Invalid {name}_level_histograms length"
                )));
            }
        }

        let may_have_nan = matches!(
            self.physical_type,
            PhysicalType::FLOAT | PhysicalType::DOUBLE | PhysicalType::FIXED_LEN_BYTE_ARRAY
        );
        if may_have_nan && pages > 0 && self.pages_with_nan_count > 0 {
            index.nan_counts = Some(self.nan_counts);
        }

        Ok(index)
    }
}

/// The location of a page (Thrift `PageLocation`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct PageLocation {
    offset: i64,
    compressed_page_size: i32,
    first_row_index: i64,
}

impl PageLocation {
    /// A page at file `offset` of `compressed_page_size` bytes (header
    /// included), starting at `first_row_index` in its row group.
    #[inline]
    pub const fn new(offset: i64, compressed_page_size: i32, first_row_index: i64) -> Self {
        Self {
            offset,
            compressed_page_size,
            first_row_index,
        }
    }

    /// The file offset of the page, header included.
    #[inline]
    pub const fn offset(&self) -> i64 {
        self.offset
    }

    /// The length of the page, header included.
    #[inline]
    pub const fn compressed_page_size(&self) -> i32 {
        self.compressed_page_size
    }

    /// The index of the first row of the page in its row group.
    #[inline]
    pub const fn first_row_index(&self) -> i64 {
        self.first_row_index
    }

    /// Sets the file offset of the page.
    #[inline]
    pub fn set_offset(&mut self, offset: i64) {
        self.offset = offset;
    }

    /// Sets the compressed length of the page, header included.
    #[inline]
    pub fn set_compressed_page_size(&mut self, compressed_page_size: i32) {
        self.compressed_page_size = compressed_page_size;
    }

    /// Sets the index of the first row of the page in its row group.
    #[inline]
    pub fn set_first_row_index(&mut self, first_row_index: i64) {
        self.first_row_index = first_row_index;
    }
}

/// The offset index of a column chunk (Thrift `OffsetIndex`), recording the
/// file byte range and starting row index of every data page in the chunk.
///
/// Readers pair [`OffsetIndex`] with [`ColumnIndex`] to prune pages by min/max
/// statistics and seek directly to surviving pages using each
/// [`PageLocation`]'s offset and compressed size. Optional
/// [`Self::unencoded_byte_array_data_bytes`] gives per-page unencoded byte
/// totals for `BYTE_ARRAY` columns. Build with [`OffsetIndexBuilder`], encode
/// with [`crate::metadata::encode_offset_index`], and decode with
/// [`crate::metadata::decode_offset_index`] or
/// [`crate::metadata::decode_page_indexes`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct OffsetIndex {
    page_locations: Vec<PageLocation>,
    unencoded_byte_array_data_bytes: Option<Vec<i64>>,
}

impl OffsetIndex {
    /// An offset index of `page_locations` and optional per-page
    /// `unencoded_byte_array_data_bytes`.
    #[inline]
    pub fn new(
        page_locations: Vec<PageLocation>,
        unencoded_byte_array_data_bytes: Option<Vec<i64>>,
    ) -> Self {
        Self {
            page_locations,
            unencoded_byte_array_data_bytes,
        }
    }

    /// The number of pages in this index.
    #[inline]
    pub fn num_pages(&self) -> usize {
        self.page_locations.len()
    }

    /// The location of each page.
    #[inline]
    pub fn page_locations(&self) -> &[PageLocation] {
        &self.page_locations
    }

    /// Mutable access to the page locations.
    #[inline]
    pub fn page_locations_mut(&mut self) -> &mut [PageLocation] {
        &mut self.page_locations
    }

    /// The total length of the `BYTE_ARRAY` values of each page, without
    /// their length prefixes.
    #[inline]
    pub fn unencoded_byte_array_data_bytes(&self) -> Option<&[i64]> {
        self.unencoded_byte_array_data_bytes.as_deref()
    }

    /// Replaces the page locations.
    #[inline]
    pub fn set_page_locations(&mut self, page_locations: Vec<PageLocation>) {
        self.page_locations = page_locations;
    }

    /// Sets `unencoded_byte_array_data_bytes`.
    #[inline]
    pub fn set_unencoded_byte_array_data_bytes(&mut self, bytes: Option<Vec<i64>>) {
        self.unencoded_byte_array_data_bytes = bytes;
    }

    /// Returns this offset index with `unencoded_byte_array_data_bytes` set.
    #[inline]
    pub fn with_unencoded_byte_array_data_bytes(mut self, bytes: Option<Vec<i64>>) -> Self {
        self.unencoded_byte_array_data_bytes = bytes;
        self
    }

    /// Approximate heap bytes owned by this offset index, excluding
    /// `size_of::<Self>()`.
    pub fn heap_size(&self) -> usize {
        size_of_val(self.page_locations.as_slice())
            + self
                .unencoded_byte_array_data_bytes
                .as_deref()
                .map_or(0, size_of_val)
    }

    /// Adds `shift` to the offset of every page, such as to rebase them from
    /// a chunk buffer to the file. Errors, leaving them unchanged, if an
    /// offset would overflow.
    pub fn shift_offsets(&mut self, shift: i64) -> Result<()> {
        if let Some(page) = self
            .page_locations
            .iter()
            .find(|p| p.offset.checked_add(shift).is_none())
        {
            return Err(ParquetError::general_fmt(format_args!(
                "page offset {} + {shift} overflows",
                page.offset
            )));
        }
        for page in &mut self.page_locations {
            page.offset += shift;
        }
        Ok(())
    }
}

/// Builds an [`OffsetIndex`] page by page.
#[derive(Debug, Clone, Default)]
pub struct OffsetIndexBuilder {
    index: OffsetIndex,
    next_row: i64,
}

impl OffsetIndexBuilder {
    /// An empty offset index.
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends a page at `offset` of `compressed_page_size` bytes (header
    /// included) with `rows` rows, and with `unencoded_byte_array_data_bytes`
    /// for a byte array column.
    pub fn append(
        &mut self,
        offset: i64,
        compressed_page_size: i32,
        rows: i64,
        unencoded_byte_array_data_bytes: Option<i64>,
    ) {
        self.index.page_locations.push(PageLocation {
            offset,
            compressed_page_size,
            first_row_index: self.next_row,
        });
        self.next_row = self.next_row.wrapping_add(rows);
        if let Some(bytes) = unencoded_byte_array_data_bytes {
            self.index
                .unencoded_byte_array_data_bytes
                .get_or_insert_default()
                .push(bytes);
        }
    }

    /// The number of pages appended.
    #[inline]
    pub fn num_pages(&self) -> usize {
        self.index.page_locations.len()
    }

    /// The offset index.
    pub fn build(self) -> OffsetIndex {
        self.index
    }
}

/// Page indexes (column or offset) of a file, stored in a single contiguous
/// row-group-major slice of `num_row_groups * num_columns` entries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PageIndexTable<T> {
    num_columns: usize,
    entries: Box<[Option<T>]>,
}

impl<T> PageIndexTable<T> {
    /// Creates a rectangular index table from row-group-major `entries` for a
    /// schema of `num_columns` columns, returning `None` if no chunk has an
    /// index.
    ///
    /// # Panics
    ///
    /// Panics if `num_columns == 0` and `entries` is non-empty, or if
    /// `num_columns > 0` and `entries.len()` is not a multiple of
    /// `num_columns`.
    pub fn from_flat(num_columns: usize, entries: Vec<Option<T>>) -> Option<Self> {
        if num_columns == 0 {
            assert!(entries.is_empty(), "non-empty page index for 0 columns");
            return None;
        }
        assert!(
            entries.len().is_multiple_of(num_columns),
            "page index length {} is not a multiple of {num_columns} columns",
            entries.len()
        );
        entries.iter().any(Option::is_some).then(|| Self {
            num_columns,
            entries: entries.into_boxed_slice(),
        })
    }

    /// Number of row groups.
    #[inline]
    pub fn num_row_groups(&self) -> usize {
        self.entries.len() / self.num_columns
    }

    /// Number of leaf columns per row group.
    #[inline]
    pub fn num_columns(&self) -> usize {
        self.num_columns
    }

    /// The index of `(row_group, column)`, if present.
    #[inline]
    pub fn get(&self, row_group: usize, column: usize) -> Option<&T> {
        if column >= self.num_columns {
            return None;
        }
        self.entries
            .get(row_group.checked_mul(self.num_columns)? + column)?
            .as_ref()
    }

    /// The indexes of every column in `row_group`.
    ///
    /// # Panics
    ///
    /// Panics if `row_group >= self.num_row_groups()`.
    #[inline]
    pub fn row_group(&self, row_group: usize) -> &[Option<T>] {
        let start = row_group * self.num_columns;
        &self.entries[start..start + self.num_columns]
    }
}

/// Optional out-of-line [`ColumnIndex`] and [`OffsetIndex`] tables for a file.
///
/// Either table may be absent independently, and individual `(row_group, leaf)`
/// cells within a present table may be `None`. Cloning shares the underlying
/// tables in O(1).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PageIndexSet {
    column: Option<std::sync::Arc<PageIndexTable<ColumnIndex>>>,
    offset: Option<std::sync::Arc<PageIndexTable<OffsetIndex>>>,
}

impl PageIndexSet {
    /// An empty set with neither column nor offset indexes.
    #[inline]
    pub const fn empty() -> Self {
        Self {
            column: None,
            offset: None,
        }
    }

    /// Creates a set from optional column and offset index tables.
    #[inline]
    pub fn new(
        column: Option<std::sync::Arc<PageIndexTable<ColumnIndex>>>,
        offset: Option<std::sync::Arc<PageIndexTable<OffsetIndex>>>,
    ) -> Self {
        Self { column, offset }
    }

    /// Whether neither column nor offset indexes are present.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.column.is_none() && self.offset.is_none()
    }

    /// The column index table, if loaded or written.
    #[inline]
    pub fn column_indexes(&self) -> Option<&PageIndexTable<ColumnIndex>> {
        self.column.as_deref()
    }

    /// The shared handle to the column index table, if present.
    #[inline]
    pub fn column_indexes_ptr(&self) -> Option<&std::sync::Arc<PageIndexTable<ColumnIndex>>> {
        self.column.as_ref()
    }

    /// Replaces the column index table.
    #[inline]
    pub fn set_column_indexes(
        &mut self,
        column: Option<std::sync::Arc<PageIndexTable<ColumnIndex>>>,
    ) {
        self.column = column;
    }

    /// Returns this set with `column` replaced.
    #[inline]
    pub fn with_column_indexes(
        mut self,
        column: Option<std::sync::Arc<PageIndexTable<ColumnIndex>>>,
    ) -> Self {
        self.column = column;
        self
    }

    /// The offset index table, if loaded or written.
    #[inline]
    pub fn offset_indexes(&self) -> Option<&PageIndexTable<OffsetIndex>> {
        self.offset.as_deref()
    }

    /// The shared handle to the offset index table, if present.
    #[inline]
    pub fn offset_indexes_ptr(&self) -> Option<&std::sync::Arc<PageIndexTable<OffsetIndex>>> {
        self.offset.as_ref()
    }

    /// Replaces the offset index table.
    #[inline]
    pub fn set_offset_indexes(
        &mut self,
        offset: Option<std::sync::Arc<PageIndexTable<OffsetIndex>>>,
    ) {
        self.offset = offset;
    }

    /// Returns this set with `offset` replaced.
    #[inline]
    pub fn with_offset_indexes(
        mut self,
        offset: Option<std::sync::Arc<PageIndexTable<OffsetIndex>>>,
    ) -> Self {
        self.offset = offset;
        self
    }

    /// The column index of `(row_group, column)`, if present.
    #[inline]
    pub fn column_index(&self, row_group: usize, column: usize) -> Option<&ColumnIndex> {
        self.column.as_deref()?.get(row_group, column)
    }

    /// The offset index of `(row_group, column)`, if present.
    #[inline]
    pub fn offset_index(&self, row_group: usize, column: usize) -> Option<&OffsetIndex> {
        self.offset.as_deref()?.get(row_group, column)
    }

    /// Splits this set into its optional column and offset index tables.
    #[inline]
    #[expect(
        clippy::type_complexity,
        reason = "returns the optional shared column and offset index tables"
    )]
    pub fn into_parts(
        self,
    ) -> (
        Option<std::sync::Arc<PageIndexTable<ColumnIndex>>>,
        Option<std::sync::Arc<PageIndexTable<OffsetIndex>>>,
    ) {
        (self.column, self.offset)
    }

    /// Approximate heap bytes owned by the present page index tables,
    /// excluding `size_of::<Self>()`.
    pub fn heap_size(&self) -> usize {
        fn table_size<T>(indexes: &PageIndexTable<T>, item_heap: fn(&T) -> usize) -> usize {
            let mut size = 0;
            for rg in 0..indexes.num_row_groups() {
                for col in 0..indexes.num_columns() {
                    size += size_of::<Option<T>>() + indexes.get(rg, col).map_or(0, item_heap);
                }
            }
            size
        }
        let mut size = 0;
        if let Some(indexes) = self.column_indexes() {
            size += table_size(indexes, ColumnIndex::heap_size);
        }
        if let Some(indexes) = self.offset_indexes() {
            size += table_size(indexes, OffsetIndex::heap_size);
        }
        size
    }
}
