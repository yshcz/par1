//! Compact structure-of-arrays storage for [`RowGroupMetadata`].
//!
//! Each column chunk's scalar fields live in a contiguous `Copy`
//! [`ColumnChunkCore`] (`112` bytes, no drop glue). Optional heap-bearing or
//! variable-length data live in per-row-group pools allocated lazily only when
//! present and not skipped:
//! - [`Statistics`] in [`StatisticsColumn`], tracking whether any decoded
//!   [`StatValue`](crate::statistics::StatValue) spills to the heap so
//!   heap-size accounting stays O(1) for inline-only columns.
//! - [`PageEncodingStats`] concatenated into one flat `Vec` per row group.
//! - Size statistics (`unencoded_byte_array_data_bytes` and level histograms)
//!   in a boxed side table with one flat `Vec<i64>` histogram pool.
//! - [`GeospatialStatistics`] in a lazily boxed sparse sorted
//!   `Vec<(usize, GeospatialStatistics)>`.
//! - `file_path` overrides in a sparse sorted `Vec<(usize, String)>`.

use std::fmt;
use std::iter::FusedIterator;

use super::{LevelHistogram, PageEncodingStats, SortingColumn};
use crate::errors::{ParquetError, Result};
use crate::geospatial::GeospatialStatistics;
use crate::statistics::Statistics;
use crate::types::{CompressionCodec, Encoding, EncodingMask};

/// The metadata of a column chunk (Thrift `ColumnChunk` with its
/// `ColumnMetaData`).
///
/// The chunk's position in its row group identifies the column; path and
/// physical type come from the schema when it is written. Use getters and
/// `set_*` / `with_*` methods to inspect or patch offsets and fields in place.
///
/// The page offsets (`data_page_offset`, `dictionary_page_offset`,
/// `index_page_offset`) are where the chunk's pages are;
/// [`Self::shift_page_offsets`] moves them. The bloom filter, column index
/// and offset index locations are file offsets set when those are written.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColumnChunkMetadata {
    file_path: Option<String>,
    file_offset: i64,
    compression: CompressionCodec,
    encodings: EncodingMask,
    num_values: i64,
    total_uncompressed_size: i64,
    total_compressed_size: i64,
    data_page_offset: i64,
    index_page_offset: Option<i64>,
    dictionary_page_offset: Option<i64>,
    statistics: Option<Statistics>,
    encoding_stats: Option<Vec<PageEncodingStats>>,
    bloom_filter_offset: Option<i64>,
    bloom_filter_length: Option<i32>,
    unencoded_byte_array_data_bytes: Option<i64>,
    repetition_level_histogram: Option<LevelHistogram>,
    definition_level_histogram: Option<LevelHistogram>,
    geospatial_statistics: Option<GeospatialStatistics>,
    offset_index_offset: Option<i64>,
    offset_index_length: Option<i32>,
    column_index_offset: Option<i64>,
    column_index_length: Option<i32>,
}

impl Default for ColumnChunkMetadata {
    /// The metadata of an uncompressed chunk without pages.
    #[inline]
    fn default() -> Self {
        Self {
            file_path: None,
            file_offset: 0,
            compression: CompressionCodec::UNCOMPRESSED,
            encodings: EncodingMask::default(),
            num_values: 0,
            total_uncompressed_size: 0,
            total_compressed_size: 0,
            data_page_offset: 0,
            index_page_offset: None,
            dictionary_page_offset: None,
            statistics: None,
            encoding_stats: None,
            bloom_filter_offset: None,
            bloom_filter_length: None,
            unencoded_byte_array_data_bytes: None,
            repetition_level_histogram: None,
            definition_level_histogram: None,
            geospatial_statistics: None,
            offset_index_offset: None,
            offset_index_length: None,
            column_index_offset: None,
            column_index_length: None,
        }
    }
}

impl ColumnChunkMetadata {
    /// The metadata of an uncompressed chunk without pages.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    impl_field_accessors! {
        /// The file that holds the chunk, relative to this one; `None` for this
        /// file. Field 1 of `ColumnChunk`.
        deref file_path, set_file_path, with_file_path => file_path: Option<String> => Option<&str>;
        /// Deprecated; writers set 0. Field 2 of `ColumnChunk`.
        copy file_offset, set_file_offset, with_file_offset => file_offset: i64;
        /// The compression codec of the pages.
        copy compression, set_compression, with_compression => compression: CompressionCodec;
        /// The bitmask of encodings of the pages, levels included.
        copy encodings_mask, set_encodings, with_encodings => encodings: EncodingMask;
        /// The number of values, nulls included.
        copy num_values, set_num_values, with_num_values => num_values: i64;
        /// The size of the pages, headers included, before compression.
        copy total_uncompressed_size, set_total_uncompressed_size, with_total_uncompressed_size => total_uncompressed_size: i64;
        /// The size of the pages, headers included, as written.
        copy total_compressed_size, set_total_compressed_size, with_total_compressed_size => total_compressed_size: i64;
        /// The offset of the first data page.
        copy data_page_offset, set_data_page_offset, with_data_page_offset => data_page_offset: i64;
        /// The offset of the index page, if any.
        copy index_page_offset, set_index_page_offset, with_index_page_offset => index_page_offset: Option<i64>;
        /// The offset of the dictionary page, if any.
        copy dictionary_page_offset, set_dictionary_page_offset, with_dictionary_page_offset => dictionary_page_offset: Option<i64>;
        /// The statistics of the chunk.
        ref statistics, set_statistics, with_statistics => statistics: Option<Statistics> => Option<&Statistics>;
        /// The number of pages of each page type and encoding.
        deref encoding_stats, set_encoding_stats, with_encoding_stats => encoding_stats: Option<Vec<PageEncodingStats>> => Option<&[PageEncodingStats]>;
        /// The file offset of the bloom filter.
        copy bloom_filter_offset, set_bloom_filter_offset, with_bloom_filter_offset => bloom_filter_offset: Option<i64>;
        /// The length of the bloom filter, header included.
        copy bloom_filter_length, set_bloom_filter_length, with_bloom_filter_length => bloom_filter_length: Option<i32>;
        /// The total length of the `BYTE_ARRAY` values, without their length
        /// prefixes (`SizeStatistics`).
        copy unencoded_byte_array_data_bytes, set_unencoded_byte_array_data_bytes, with_unencoded_byte_array_data_bytes => unencoded_byte_array_data_bytes: Option<i64>;
        /// The repetition level histogram (`SizeStatistics`).
        ref repetition_level_histogram, set_repetition_level_histogram, with_repetition_level_histogram => repetition_level_histogram: Option<LevelHistogram> => Option<&LevelHistogram>;
        /// The definition level histogram (`SizeStatistics`).
        ref definition_level_histogram, set_definition_level_histogram, with_definition_level_histogram => definition_level_histogram: Option<LevelHistogram> => Option<&LevelHistogram>;
        /// The geospatial statistics of the chunk (`GeospatialStatistics`).
        ref geospatial_statistics, set_geospatial_statistics, with_geospatial_statistics => geospatial_statistics: Option<GeospatialStatistics> => Option<&GeospatialStatistics>;
        /// The file offset of the offset index.
        copy offset_index_offset, set_offset_index_offset, with_offset_index_offset => offset_index_offset: Option<i64>;
        /// The length of the offset index.
        copy offset_index_length, set_offset_index_length, with_offset_index_length => offset_index_length: Option<i32>;
        /// The file offset of the column index.
        copy column_index_offset, set_column_index_offset, with_column_index_offset => column_index_offset: Option<i64>;
        /// The length of the column index.
        copy column_index_length, set_column_index_length, with_column_index_length => column_index_length: Option<i32>;
    }

    /// The offset of the first page: the dictionary page if there is one,
    /// else the first data page.
    #[inline]
    pub fn start_offset(&self) -> i64 {
        self.dictionary_page_offset.unwrap_or(self.data_page_offset)
    }

    /// Approximate heap bytes owned by this chunk, excluding `size_of::<Self>()`.
    pub fn heap_size(&self) -> usize {
        let mut size = self.file_path.as_ref().map_or(0, String::len)
            + self
                .encoding_stats
                .as_deref()
                .map_or(0, std::mem::size_of_val)
            + self
                .repetition_level_histogram
                .as_ref()
                .map_or(0, |h| std::mem::size_of_val(h.values()))
            + self
                .definition_level_histogram
                .as_ref()
                .map_or(0, |h| std::mem::size_of_val(h.values()))
            + self
                .geospatial_statistics
                .as_ref()
                .map_or(0, GeospatialStatistics::heap_size);
        if let Some(s) = &self.statistics {
            size += s
                .min()
                .filter(|v| !v.is_inline())
                .map_or(0, |v| v.as_bytes().len());
            size += s
                .max()
                .filter(|v| !v.is_inline())
                .map_or(0, |v| v.as_bytes().len());
        }
        size
    }

    /// Adds `shift` to the page offsets (data, dictionary and index page),
    /// such as to rebase them from a chunk buffer to the file. Errors,
    /// leaving them unchanged, if an offset would overflow.
    pub fn shift_page_offsets(&mut self, shift: i64) -> Result<()> {
        let add = |v: i64| {
            v.checked_add(shift).ok_or_else(|| {
                ParquetError::general_fmt(format_args!("page offset {v} + {shift} overflows"))
            })
        };
        let data = add(self.data_page_offset)?;
        let dictionary = self.dictionary_page_offset.map(add).transpose()?;
        let index = self.index_page_offset.map(add).transpose()?;
        self.data_page_offset = data;
        self.dictionary_page_offset = dictionary;
        self.index_page_offset = index;
        Ok(())
    }

    /// The encodings of the pages, in the order of their codes.
    pub fn encodings(&self) -> impl Iterator<Item = Encoding> + use<> {
        self.encodings.encodings()
    }
}

pub(super) const FLAG_INDEX_PAGE_OFFSET: u16 = 1 << 0;
pub(super) const FLAG_DICT_PAGE_OFFSET: u16 = 1 << 1;
pub(super) const FLAG_BLOOM_OFFSET: u16 = 1 << 2;
pub(super) const FLAG_BLOOM_LENGTH: u16 = 1 << 3;
pub(super) const FLAG_OFFSET_INDEX_OFFSET: u16 = 1 << 4;
pub(super) const FLAG_OFFSET_INDEX_LENGTH: u16 = 1 << 5;
pub(super) const FLAG_COLUMN_INDEX_OFFSET: u16 = 1 << 6;
pub(super) const FLAG_COLUMN_INDEX_LENGTH: u16 = 1 << 7;
pub(super) const FLAG_HAS_ENCODING_STATS: u16 = 1 << 8;
pub(super) const FLAG_HAS_UNENCODED_BYTES: u16 = 1 << 9;
pub(super) const FLAG_HAS_REP_HIST: u16 = 1 << 10;
pub(super) const FLAG_HAS_DEF_HIST: u16 = 1 << 11;
pub(super) const FLAG_HAS_FILE_PATH: u16 = 1 << 12;
const FLAG_LONG_ENCODING_STATS: u16 = 1 << 13;
pub(super) const FLAG_HAS_GEOSPATIAL_STATS: u16 = 1 << 14;

/// Flags that are part of a chunk's logical value (excluding internal pool
/// overflow encoding).
const SEMANTIC_FLAGS_MASK: u16 = !FLAG_LONG_ENCODING_STATS;

/// Sentinel `PoolRange::len` indicating `start` indexes `overflow`.
const OVERFLOW_LEN: u32 = u32::MAX;

/// Packed scalar metadata for one column chunk (all-zero when default).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ColumnChunkCore {
    pub(super) file_offset: i64,
    pub(super) num_values: i64,
    pub(super) total_uncompressed_size: i64,
    pub(super) total_compressed_size: i64,
    pub(super) data_page_offset: i64,
    pub(super) index_page_offset: i64,
    pub(super) dictionary_page_offset: i64,
    pub(super) bloom_filter_offset: i64,
    pub(super) offset_index_offset: i64,
    pub(super) column_index_offset: i64,
    pub(super) compression: CompressionCodec,
    pub(super) encodings: EncodingMask,
    pub(super) bloom_filter_length: i32,
    pub(super) offset_index_length: i32,
    pub(super) column_index_length: i32,
    pub(super) encoding_stats_start: u32,
    pub(super) encoding_stats_len: u16,
    pub(super) flags: u16,
}

const _: () = assert!(size_of::<ColumnChunkCore>() == 112);
const _: () = assert!(!std::mem::needs_drop::<ColumnChunkCore>());

impl Default for ColumnChunkCore {
    #[inline]
    fn default() -> Self {
        Self {
            file_offset: 0,
            num_values: 0,
            total_uncompressed_size: 0,
            total_compressed_size: 0,
            data_page_offset: 0,
            index_page_offset: 0,
            dictionary_page_offset: 0,
            bloom_filter_offset: 0,
            offset_index_offset: 0,
            column_index_offset: 0,
            compression: CompressionCodec::UNCOMPRESSED,
            encodings: EncodingMask::default(),
            bloom_filter_length: 0,
            offset_index_length: 0,
            column_index_length: 0,
            encoding_stats_start: 0,
            encoding_stats_len: 0,
            flags: 0,
        }
    }
}

impl ColumnChunkCore {
    #[inline]
    const fn has_flag(&self, flag: u16) -> bool {
        self.flags & flag != 0
    }

    #[inline]
    fn same_scalars(&self, other: &Self) -> bool {
        (self.flags & SEMANTIC_FLAGS_MASK) == (other.flags & SEMANTIC_FLAGS_MASK)
            && self.file_offset == other.file_offset
            && self.num_values == other.num_values
            && self.total_uncompressed_size == other.total_uncompressed_size
            && self.total_compressed_size == other.total_compressed_size
            && self.data_page_offset == other.data_page_offset
            && self.index_page_offset == other.index_page_offset
            && self.dictionary_page_offset == other.dictionary_page_offset
            && self.bloom_filter_offset == other.bloom_filter_offset
            && self.offset_index_offset == other.offset_index_offset
            && self.column_index_offset == other.column_index_offset
            && self.compression == other.compression
            && self.encodings == other.encodings
            && self.bloom_filter_length == other.bloom_filter_length
            && self.offset_index_length == other.offset_index_length
            && self.column_index_length == other.column_index_length
    }
}

/// Dense optional [`Statistics`] array tracking whether any stored value owns
/// heap memory so heap-size accounting can skip scanning inline-only columns.
#[derive(Clone, Default)]
pub(super) struct StatisticsColumn {
    values: Vec<Option<Statistics>>,
    has_heap: bool,
}

impl StatisticsColumn {
    #[inline]
    fn with_capacity(capacity: usize) -> Self {
        Self {
            values: Vec::with_capacity(capacity),
            has_heap: false,
        }
    }

    #[inline]
    fn get(&self, index: usize) -> Option<&Statistics> {
        self.values.get(index)?.as_ref()
    }

    #[inline]
    pub(super) fn set(&mut self, index: usize, value: Option<Statistics>) {
        if let Some(stats) = &value
            && stats.has_heap_values()
        {
            self.has_heap = true;
        }
        if index == self.values.len() {
            if value.is_some() {
                self.values.push(value);
            }
        } else if index < self.values.len() {
            self.values[index] = value;
        } else if value.is_some() {
            self.values.resize_with(index, || None);
            self.values.push(value);
        }
    }
}

impl fmt::Debug for StatisticsColumn {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.values.iter()).finish()
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct PoolRange {
    start: u32,
    len: u32,
}

#[derive(Debug, Clone, Default)]
pub(super) struct SizeStatisticsTable {
    unencoded_bytes: Vec<i64>,
    pub(super) histograms: Vec<i64>,
    rep_ranges: Vec<PoolRange>,
    def_ranges: Vec<PoolRange>,
    overflow: Vec<(usize, usize)>,
}

impl SizeStatisticsTable {
    #[inline]
    fn resolve(&self, range: PoolRange) -> &[i64] {
        let (start, len) = if range.len == OVERFLOW_LEN {
            self.overflow[range.start as usize]
        } else {
            (range.start as usize, range.len as usize)
        };
        &self.histograms[start..start + len]
    }

    #[inline]
    fn make_range(&mut self, start: usize, len: usize) -> PoolRange {
        if let (Ok(s), Ok(l)) = (u32::try_from(start), u32::try_from(len))
            && l != OVERFLOW_LEN
        {
            PoolRange { start: s, len: l }
        } else {
            let idx = u32::try_from(self.overflow.len())
                .expect("histogram overflow table exceeds u32::MAX entries");
            self.overflow.push((start, len));
            PoolRange {
                start: idx,
                len: OVERFLOW_LEN,
            }
        }
    }

    #[inline]
    fn set_unencoded(&mut self, index: usize, total_cols: usize, value: i64) {
        if self.unencoded_bytes.is_empty() {
            self.unencoded_bytes = vec![0; total_cols.max(index + 1)];
        } else if index >= self.unencoded_bytes.len() {
            self.unencoded_bytes.resize(index + 1, 0);
        }
        self.unencoded_bytes[index] = value;
    }

    #[inline]
    fn set_hist_range(&mut self, is_rep: bool, index: usize, start: usize, len: usize) {
        let range = self.make_range(start, len);
        let ranges = if is_rep {
            &mut self.rep_ranges
        } else {
            &mut self.def_ranges
        };
        if index >= ranges.len() {
            ranges.resize(index + 1, PoolRange::default());
        }
        ranges[index] = range;
    }

    #[inline]
    fn set_hist_slice(&mut self, is_rep: bool, index: usize, values: &[i64]) {
        let start = self.histograms.len();
        self.histograms.extend_from_slice(values);
        self.set_hist_range(is_rep, index, start, values.len());
    }
}

/// Snapshot of pool lengths used to roll back a partially decoded column chunk
/// before running the slow fallback decoder.
#[derive(Clone, Copy)]
pub(super) struct PoolsCheckpoint {
    encoding_stats_len: usize,
    encoding_stats_overflow_len: usize,
    histograms_len: usize,
    histograms_overflow_len: usize,
}

/// Sparse sorted `(column_index, GeospatialStatistics)` pool boxed lazily on
/// [`RowGroupPools`] so non-geospatial row groups pay only one pointer inline
/// and zero heap bytes.
#[derive(Debug, Clone, Default)]
struct GeospatialStatisticsTable {
    entries: Vec<(usize, GeospatialStatistics)>,
}

impl GeospatialStatisticsTable {
    #[inline]
    fn get(&self, index: usize) -> Option<&GeospatialStatistics> {
        let pos = self.entries.partition_point(|&(c, _)| c < index);
        self.entries
            .get(pos)
            .filter(|&&(c, _)| c == index)
            .map(|(_, s)| s)
    }

    #[inline]
    fn insert(&mut self, index: usize, stats: GeospatialStatistics) {
        let pos = self.entries.partition_point(|&(c, _)| c < index);
        if self.entries.get(pos).is_some_and(|&(c, _)| c == index) {
            self.entries[pos].1 = stats;
        } else {
            self.entries.insert(pos, (index, stats));
        }
    }

    #[inline]
    fn remove(&mut self, index: usize) {
        let pos = self.entries.partition_point(|&(c, _)| c < index);
        if self.entries.get(pos).is_some_and(|&(c, _)| c == index) {
            self.entries.remove(pos);
        }
    }

    #[inline]
    fn heap_size(&self) -> usize {
        size_of::<Self>()
            + size_of_val(self.entries.as_slice())
            + self
                .entries
                .iter()
                .map(|(_, s)| s.heap_size())
                .sum::<usize>()
    }
}

/// Optional per-row-group pools kept disjoint from `columns` so decoders hold
/// `&mut ColumnChunkCore` and `&mut RowGroupPools` without aliasing.
#[derive(Debug, Clone, Default)]
pub(super) struct RowGroupPools {
    statistics: Option<StatisticsColumn>,
    pub(super) encoding_stats: Vec<PageEncodingStats>,
    encoding_stats_overflow: Vec<(usize, usize)>,
    size_stats: Option<Box<SizeStatisticsTable>>,
    geospatial_statistics: Option<Box<GeospatialStatisticsTable>>,
    file_paths: Vec<(usize, String)>,
}

impl RowGroupPools {
    #[inline(always)]
    pub(super) fn checkpoint(&self) -> PoolsCheckpoint {
        let (histograms_len, histograms_overflow_len) = match &self.size_stats {
            Some(t) => (t.histograms.len(), t.overflow.len()),
            None => (0, 0),
        };
        PoolsCheckpoint {
            encoding_stats_len: self.encoding_stats.len(),
            encoding_stats_overflow_len: self.encoding_stats_overflow.len(),
            histograms_len,
            histograms_overflow_len,
        }
    }

    #[cold]
    pub(super) fn rollback(&mut self, index: usize, cp: PoolsCheckpoint) {
        self.encoding_stats.truncate(cp.encoding_stats_len);
        self.encoding_stats_overflow
            .truncate(cp.encoding_stats_overflow_len);
        if let Some(stats) = &mut self.statistics
            && index < stats.values.len()
        {
            stats.set(index, None);
        }
        if let Some(size) = &mut self.size_stats {
            size.histograms.truncate(cp.histograms_len);
            size.overflow.truncate(cp.histograms_overflow_len);
            if index < size.unencoded_bytes.len() {
                size.unencoded_bytes[index] = 0;
            }
            if index < size.rep_ranges.len() {
                size.rep_ranges[index] = PoolRange::default();
            }
            if index < size.def_ranges.len() {
                size.def_ranges[index] = PoolRange::default();
            }
        }
        if !self.file_paths.is_empty() {
            let pos = self.file_paths.partition_point(|&(c, _)| c < index);
            if self.file_paths.get(pos).is_some_and(|&(c, _)| c == index) {
                self.file_paths.remove(pos);
            }
        }
        if let Some(table) = &mut self.geospatial_statistics {
            table.remove(index);
            if table.entries.is_empty() {
                self.geospatial_statistics = None;
            }
        }
    }

    #[inline(always)]
    pub(super) fn statistics_column_mut(&mut self, total_cols: usize) -> &mut StatisticsColumn {
        self.statistics
            .get_or_insert_with(|| StatisticsColumn::with_capacity(total_cols))
    }

    #[inline]
    pub(super) fn set_statistics(
        &mut self,
        index: usize,
        total_cols: usize,
        stats: Option<Statistics>,
    ) {
        match stats {
            Some(s) => {
                let col = self
                    .statistics
                    .get_or_insert_with(|| StatisticsColumn::with_capacity(total_cols));
                col.set(index, Some(s));
            }
            None => {
                if let Some(col) = &mut self.statistics {
                    col.set(index, None);
                }
            }
        }
    }

    #[inline(always)]
    pub(super) fn finish_encoding_stats(
        &mut self,
        core: &mut ColumnChunkCore,
        start: usize,
        len: usize,
    ) {
        if let (Ok(s), Ok(l)) = (u32::try_from(start), u16::try_from(len)) {
            core.encoding_stats_start = s;
            core.encoding_stats_len = l;
            core.flags = (core.flags | FLAG_HAS_ENCODING_STATS) & !FLAG_LONG_ENCODING_STATS;
        } else {
            self.finish_encoding_stats_overflow(core, start, len);
        }
    }

    #[cold]
    #[inline(never)]
    fn finish_encoding_stats_overflow(
        &mut self,
        core: &mut ColumnChunkCore,
        start: usize,
        len: usize,
    ) {
        let idx = u32::try_from(self.encoding_stats_overflow.len())
            .expect("encoding_stats overflow table exceeds u32::MAX entries");
        self.encoding_stats_overflow.push((start, len));
        core.encoding_stats_start = idx;
        core.encoding_stats_len = 0;
        core.flags |= FLAG_HAS_ENCODING_STATS | FLAG_LONG_ENCODING_STATS;
    }

    #[inline]
    pub(super) fn set_encoding_stats(
        &mut self,
        core: &mut ColumnChunkCore,
        stats: Option<&[PageEncodingStats]>,
    ) {
        match stats {
            Some(slice) => {
                let start = self.encoding_stats.len();
                self.encoding_stats.extend_from_slice(slice);
                self.finish_encoding_stats(core, start, slice.len());
            }
            None => {
                core.encoding_stats_start = 0;
                core.encoding_stats_len = 0;
                core.flags &= !(FLAG_HAS_ENCODING_STATS | FLAG_LONG_ENCODING_STATS);
            }
        }
    }

    #[inline]
    fn encoding_stats_of(&self, core: &ColumnChunkCore) -> Option<&[PageEncodingStats]> {
        if !core.has_flag(FLAG_HAS_ENCODING_STATS) {
            return None;
        }
        let (start, len) = if core.has_flag(FLAG_LONG_ENCODING_STATS) {
            self.encoding_stats_overflow[core.encoding_stats_start as usize]
        } else {
            (
                core.encoding_stats_start as usize,
                usize::from(core.encoding_stats_len),
            )
        };
        Some(&self.encoding_stats[start..start + len])
    }

    #[inline]
    pub(super) fn set_unencoded_bytes(
        &mut self,
        core: &mut ColumnChunkCore,
        index: usize,
        total_cols: usize,
        value: Option<i64>,
    ) {
        match value {
            Some(v) => {
                let table = self.size_stats.get_or_insert_default();
                table.set_unencoded(index, total_cols, v);
                core.flags |= FLAG_HAS_UNENCODED_BYTES;
            }
            None => {
                core.flags &= !FLAG_HAS_UNENCODED_BYTES;
                if let Some(table) = &mut self.size_stats
                    && index < table.unencoded_bytes.len()
                {
                    table.unencoded_bytes[index] = 0;
                }
            }
        }
    }

    #[inline]
    pub(super) fn size_stats_mut(&mut self) -> &mut SizeStatisticsTable {
        self.size_stats.get_or_insert_default()
    }

    #[inline]
    const fn hist_flag(is_rep: bool) -> u16 {
        if is_rep {
            FLAG_HAS_REP_HIST
        } else {
            FLAG_HAS_DEF_HIST
        }
    }

    #[inline]
    pub(super) fn finish_histogram(
        &mut self,
        core: &mut ColumnChunkCore,
        is_rep: bool,
        index: usize,
        start: usize,
        len: usize,
    ) {
        let table = self.size_stats.get_or_insert_default();
        table.set_hist_range(is_rep, index, start, len);
        core.flags |= Self::hist_flag(is_rep);
    }

    #[inline]
    pub(super) fn clear_histogram(core: &mut ColumnChunkCore, is_rep: bool) {
        core.flags &= !Self::hist_flag(is_rep);
    }

    #[inline]
    pub(super) fn set_histogram(
        &mut self,
        core: &mut ColumnChunkCore,
        is_rep: bool,
        index: usize,
        values: Option<&[i64]>,
    ) {
        match values {
            Some(slice) => {
                let table = self.size_stats.get_or_insert_default();
                table.set_hist_slice(is_rep, index, slice);
                core.flags |= Self::hist_flag(is_rep);
            }
            None => Self::clear_histogram(core, is_rep),
        }
    }

    #[inline]
    fn histogram_of(&self, core: &ColumnChunkCore, is_rep: bool, index: usize) -> Option<&[i64]> {
        if !core.has_flag(Self::hist_flag(is_rep)) {
            return None;
        }
        let table = self.size_stats.as_deref()?;
        let ranges = if is_rep {
            &table.rep_ranges
        } else {
            &table.def_ranges
        };
        Some(table.resolve(ranges[index]))
    }

    #[inline]
    pub(super) fn set_file_path(
        &mut self,
        core: &mut ColumnChunkCore,
        index: usize,
        path: Option<String>,
    ) {
        let pos = self.file_paths.partition_point(|&(c, _)| c < index);
        let exists = self.file_paths.get(pos).is_some_and(|&(c, _)| c == index);
        match path {
            Some(p) => {
                if exists {
                    self.file_paths[pos].1 = p;
                } else {
                    self.file_paths.insert(pos, (index, p));
                }
                core.flags |= FLAG_HAS_FILE_PATH;
            }
            None => {
                if exists {
                    self.file_paths.remove(pos);
                }
                core.flags &= !FLAG_HAS_FILE_PATH;
            }
        }
    }

    #[inline]
    fn file_path_of(&self, core: &ColumnChunkCore, index: usize) -> Option<&str> {
        if !core.has_flag(FLAG_HAS_FILE_PATH) {
            return None;
        }
        let pos = self.file_paths.partition_point(|&(c, _)| c < index);
        self.file_paths
            .get(pos)
            .filter(|&&(c, _)| c == index)
            .map(|(_, s)| s.as_str())
    }

    #[inline]
    pub(super) fn set_geospatial_statistics(
        &mut self,
        core: &mut ColumnChunkCore,
        index: usize,
        stats: Option<GeospatialStatistics>,
    ) {
        match stats {
            Some(s) => {
                self.geospatial_statistics
                    .get_or_insert_default()
                    .insert(index, s);
                core.flags |= FLAG_HAS_GEOSPATIAL_STATS;
            }
            None => {
                if let Some(table) = &mut self.geospatial_statistics {
                    table.remove(index);
                    if table.entries.is_empty() {
                        self.geospatial_statistics = None;
                    }
                }
                core.flags &= !FLAG_HAS_GEOSPATIAL_STATS;
            }
        }
    }

    #[inline]
    fn geospatial_statistics_of(
        &self,
        core: &ColumnChunkCore,
        index: usize,
    ) -> Option<&GeospatialStatistics> {
        if !core.has_flag(FLAG_HAS_GEOSPATIAL_STATS) {
            return None;
        }
        self.geospatial_statistics.as_deref()?.get(index)
    }
}

/// The metadata of a row group (Thrift `RowGroup`).
///
/// Access column chunks through [`Self::column`], [`Self::get_column`],
/// [`Self::chunks`], or [`Self::column_mut`].
///
/// # Layout
///
/// To avoid per-chunk heap allocations on wide footers, chunks are stored
/// column-wise in row-group-level buffers allocated only when present:
///
/// - Fixed-size fields (offsets, sizes, counts, codec, encodings) in one
///   contiguous `Copy` array.
/// - Statistics in a dense optional column that tracks heap-spilled values so
///   heap-size accounting stays O(1) when every value fits inline.
/// - [`PageEncodingStats`] and level histograms concatenated into flat
///   row-group buffers.
/// - [`GeospatialStatistics`] in a lazily boxed sparse
///   `(column_index, GeospatialStatistics)` list.
/// - External `file_path` overrides in a sparse `(column_index, String)` list.
///
/// The recorded and computed compressed sizes can differ.
///
/// - `total_compressed_size` preserves the optional value in the footer.
///   [`Self::from_columns`] initializes it from the column sizes.
/// - [`Self::compressed_size`] sums the current column sizes. This is the
///   value [`encode_footer`](super::encode_footer) writes to the footer.
#[derive(Clone, Default)]
pub struct RowGroupMetadata {
    columns: Vec<ColumnChunkCore>,
    pools: RowGroupPools,
    total_byte_size: i64,
    num_rows: i64,
    sorting_columns: Option<Vec<SortingColumn>>,
    file_offset: Option<i64>,
    total_compressed_size: Option<i64>,
    ordinal: Option<i16>,
}

impl RowGroupMetadata {
    /// An empty row group with default row-group-level fields.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// An empty row group with space reserved for `num_columns` chunks.
    pub fn with_capacity(num_columns: usize) -> Self {
        Self {
            columns: Vec::with_capacity(num_columns),
            ..Self::default()
        }
    }

    /// Direct mutable access to the column array and side pools for in-place
    /// decoding in `metadata::decode::row_group`.
    #[inline]
    pub(super) fn decode_parts_mut(&mut self) -> (&mut Vec<ColumnChunkCore>, &mut RowGroupPools) {
        (&mut self.columns, &mut self.pools)
    }

    /// The total uncompressed size of the chunks.
    #[inline]
    pub const fn total_byte_size(&self) -> i64 {
        self.total_byte_size
    }

    /// The number of rows.
    #[inline]
    pub const fn num_rows(&self) -> i64 {
        self.num_rows
    }

    /// The columns the rows are sorted by.
    #[inline]
    pub fn sorting_columns(&self) -> Option<&[SortingColumn]> {
        self.sorting_columns.as_deref()
    }

    /// The offset of the first page of the row group.
    #[inline]
    pub const fn file_offset(&self) -> Option<i64> {
        self.file_offset
    }

    /// The total compressed byte size recorded on the row group
    /// (`RowGroup.total_compressed_size`), if present.
    #[inline]
    pub const fn total_compressed_size(&self) -> Option<i64> {
        self.total_compressed_size
    }

    /// The position of the row group in the file. Written only when the
    /// number of row groups of the file fits an `i16`.
    #[inline]
    pub const fn ordinal(&self) -> Option<i16> {
        self.ordinal
    }

    /// Sets the total uncompressed size of the chunks.
    #[inline]
    pub fn set_total_byte_size(&mut self, total_byte_size: i64) {
        self.total_byte_size = total_byte_size;
    }

    /// Sets the number of rows.
    #[inline]
    pub fn set_num_rows(&mut self, num_rows: i64) {
        self.num_rows = num_rows;
    }

    /// Sets the columns the rows are sorted by.
    #[inline]
    pub fn set_sorting_columns(&mut self, sorting_columns: Option<Vec<SortingColumn>>) {
        self.sorting_columns = sorting_columns;
    }

    /// Sets the offset of the first page of the row group.
    #[inline]
    pub fn set_file_offset(&mut self, file_offset: Option<i64>) {
        self.file_offset = file_offset;
    }

    /// Sets the recorded total compressed byte size of the row group.
    #[inline]
    pub fn set_total_compressed_size(&mut self, total_compressed_size: Option<i64>) {
        self.total_compressed_size = total_compressed_size;
    }

    /// Sets the ordinal position of the row group in the file.
    #[inline]
    pub fn set_ordinal(&mut self, ordinal: Option<i16>) {
        self.ordinal = ordinal;
    }

    /// Returns this row group with `total_byte_size` set.
    #[inline]
    pub fn with_total_byte_size(mut self, total_byte_size: i64) -> Self {
        self.total_byte_size = total_byte_size;
        self
    }

    /// Returns this row group with `num_rows` set.
    #[inline]
    pub fn with_num_rows(mut self, num_rows: i64) -> Self {
        self.num_rows = num_rows;
        self
    }

    /// Returns this row group with `sorting_columns` set.
    #[inline]
    pub fn with_sorting_columns(mut self, sorting_columns: Option<Vec<SortingColumn>>) -> Self {
        self.sorting_columns = sorting_columns;
        self
    }

    /// Returns this row group with `file_offset` set.
    #[inline]
    pub fn with_file_offset(mut self, file_offset: Option<i64>) -> Self {
        self.file_offset = file_offset;
        self
    }

    /// Returns this row group with `total_compressed_size` set.
    #[inline]
    pub fn with_total_compressed_size(mut self, total_compressed_size: Option<i64>) -> Self {
        self.total_compressed_size = total_compressed_size;
        self
    }

    /// Returns this row group with `ordinal` set.
    #[inline]
    pub fn with_ordinal(mut self, ordinal: Option<i16>) -> Self {
        self.ordinal = ordinal;
        self
    }

    /// A row group containing `columns`, with `total_compressed_size`
    /// initialized to the sum of the chunks' compressed sizes and default
    /// values for the other row-group-level fields.
    pub fn from_columns(columns: impl IntoIterator<Item = ColumnChunkMetadata>) -> Self {
        let iter = columns.into_iter();
        let (lower, _) = iter.size_hint();
        let mut rg = Self::with_capacity(lower);
        for chunk in iter {
            rg.push_column(chunk);
        }
        rg.total_compressed_size = Some(rg.compressed_size());
        rg
    }

    /// Appends one owned [`ColumnChunkMetadata`] to this row group.
    pub fn push_column(&mut self, chunk: ColumnChunkMetadata) {
        let index = self.columns.len();
        let total = index + 1;
        let mut core = ColumnChunkCore {
            file_offset: chunk.file_offset,
            num_values: chunk.num_values,
            total_uncompressed_size: chunk.total_uncompressed_size,
            total_compressed_size: chunk.total_compressed_size,
            data_page_offset: chunk.data_page_offset,
            compression: chunk.compression,
            encodings: chunk.encodings,
            ..ColumnChunkCore::default()
        };
        core.set_index_page_offset(chunk.index_page_offset);
        core.set_dictionary_page_offset(chunk.dictionary_page_offset);
        core.set_bloom_filter_offset(chunk.bloom_filter_offset);
        core.set_bloom_filter_length(chunk.bloom_filter_length);
        core.set_offset_index_offset(chunk.offset_index_offset);
        core.set_offset_index_length(chunk.offset_index_length);
        core.set_column_index_offset(chunk.column_index_offset);
        core.set_column_index_length(chunk.column_index_length);
        if let Some(path) = chunk.file_path {
            self.pools.set_file_path(&mut core, index, Some(path));
        }
        if let Some(stats) = chunk.statistics {
            let col = self
                .pools
                .statistics_column_mut(self.columns.capacity().max(total));
            col.set(index, Some(stats));
        }
        if let Some(encoding_stats) = chunk.encoding_stats {
            self.pools
                .set_encoding_stats(&mut core, Some(&encoding_stats));
        }
        if let Some(bytes) = chunk.unencoded_byte_array_data_bytes {
            self.pools.set_unencoded_bytes(
                &mut core,
                index,
                self.columns.capacity().max(total),
                Some(bytes),
            );
        }
        if let Some(hist) = chunk.repetition_level_histogram {
            self.pools
                .set_histogram(&mut core, true, index, Some(hist.values()));
        }
        if let Some(hist) = chunk.definition_level_histogram {
            self.pools
                .set_histogram(&mut core, false, index, Some(hist.values()));
        }
        if let Some(geo) = chunk.geospatial_statistics {
            self.pools
                .set_geospatial_statistics(&mut core, index, Some(geo));
        }
        self.columns.push(core);
    }

    /// Replaces the column chunks of this row group with `columns`.
    pub fn set_columns(&mut self, columns: impl IntoIterator<Item = ColumnChunkMetadata>) {
        self.columns.clear();
        self.pools = RowGroupPools::default();
        let iter = columns.into_iter();
        let (lower, _) = iter.size_hint();
        self.columns.reserve(lower);
        for chunk in iter {
            self.push_column(chunk);
        }
    }

    /// The number of column chunks.
    #[inline]
    pub fn num_columns(&self) -> usize {
        self.columns.len()
    }

    /// A borrowed view of column chunk `i`.
    ///
    /// # Panics
    ///
    /// Panics if `i >= self.num_columns()`.
    #[inline]
    pub fn column(&self, i: usize) -> ColumnChunkRef<'_> {
        ColumnChunkRef {
            core: &self.columns[i],
            pools: &self.pools,
            index: i,
        }
    }

    /// A borrowed view of column chunk `i`, or `None` if out of bounds.
    #[inline]
    pub fn get_column(&self, i: usize) -> Option<ColumnChunkRef<'_>> {
        self.columns.get(i).map(|core| ColumnChunkRef {
            core,
            pools: &self.pools,
            index: i,
        })
    }

    /// A mutable view of column chunk `i`.
    ///
    /// # Panics
    ///
    /// Panics if `i >= self.num_columns()`.
    #[inline]
    pub fn column_mut(&mut self, i: usize) -> ColumnChunkMut<'_> {
        let total_cols = self.columns.len();
        ColumnChunkMut {
            core: &mut self.columns[i],
            pools: &mut self.pools,
            index: i,
            total_cols,
        }
    }

    /// An iterator over borrowed views of every column chunk, in schema order.
    #[inline]
    pub fn chunks(&self) -> ColumnChunkRefs<'_> {
        ColumnChunkRefs {
            cores: self.columns.as_slice(),
            pools: &self.pools,
            front: 0,
            back: self.columns.len(),
        }
    }

    /// Removes column chunk statistics from every column in this row group.
    pub fn clear_statistics(&mut self) {
        self.pools.statistics = None;
    }

    /// Removes page encoding statistics from every column in this row group.
    pub fn clear_encoding_stats(&mut self) {
        self.pools.encoding_stats.clear();
        self.pools.encoding_stats_overflow.clear();
        for core in &mut self.columns {
            core.encoding_stats_start = 0;
            core.encoding_stats_len = 0;
            core.flags &= !(FLAG_HAS_ENCODING_STATS | FLAG_LONG_ENCODING_STATS);
        }
    }

    /// Removes size statistics (unencoded byte array size and level histograms)
    /// from every column in this row group.
    pub fn clear_size_statistics(&mut self) {
        self.pools.size_stats = None;
        for core in &mut self.columns {
            core.flags &= !(FLAG_HAS_UNENCODED_BYTES | FLAG_HAS_REP_HIST | FLAG_HAS_DEF_HIST);
        }
    }

    /// Removes geospatial statistics from every column in this row group.
    pub fn clear_geospatial_statistics(&mut self) {
        self.pools.geospatial_statistics = None;
        for core in &mut self.columns {
            core.flags &= !FLAG_HAS_GEOSPATIAL_STATS;
        }
    }

    /// Clears the page index offsets and lengths (and, when `bloom_filters` is
    /// `true`, the bloom filter offsets and lengths) of every column chunk.
    pub fn clear_tail_locations(&mut self, bloom_filters: bool) {
        for core in &mut self.columns {
            core.column_index_offset = 0;
            core.column_index_length = 0;
            core.offset_index_offset = 0;
            core.offset_index_length = 0;
            core.flags &= !(FLAG_COLUMN_INDEX_OFFSET
                | FLAG_COLUMN_INDEX_LENGTH
                | FLAG_OFFSET_INDEX_OFFSET
                | FLAG_OFFSET_INDEX_LENGTH);
            if bloom_filters {
                core.bloom_filter_offset = 0;
                core.bloom_filter_length = 0;
                core.flags &= !(FLAG_BLOOM_OFFSET | FLAG_BLOOM_LENGTH);
            }
        }
    }

    /// The sum of the chunks' compressed sizes (`ColumnMetaData.total_compressed_size`),
    /// which is written as `RowGroup.total_compressed_size` on encode.
    pub fn compressed_size(&self) -> i64 {
        self.columns
            .iter()
            .fold(0i64, |sum, c| sum.wrapping_add(c.total_compressed_size))
    }

    /// Estimated heap bytes owned by this row group's column chunks and pools,
    /// excluding `sorting_columns` and `size_of::<RowGroupMetadata>()`.
    pub fn chunks_heap_size(&self) -> usize {
        let mut size = size_of_val(self.columns.as_slice())
            + size_of_val(self.pools.encoding_stats.as_slice())
            + size_of_val(self.pools.encoding_stats_overflow.as_slice())
            + size_of_val(self.pools.file_paths.as_slice())
            + self
                .pools
                .file_paths
                .iter()
                .map(|(_, s)| s.len())
                .sum::<usize>();
        if let Some(stats) = &self.pools.statistics {
            size += size_of_val(stats.values.as_slice());
            if stats.has_heap {
                for slot in &stats.values {
                    if let Some(s) = slot.as_ref() {
                        size += s
                            .min()
                            .filter(|v| !v.is_inline())
                            .map_or(0, |v| v.as_bytes().len());
                        size += s
                            .max()
                            .filter(|v| !v.is_inline())
                            .map_or(0, |v| v.as_bytes().len());
                    }
                }
            }
        }
        if let Some(table) = &self.pools.size_stats {
            size += size_of::<SizeStatisticsTable>()
                + size_of_val(table.unencoded_bytes.as_slice())
                + size_of_val(table.histograms.as_slice())
                + size_of_val(table.rep_ranges.as_slice())
                + size_of_val(table.def_ranges.as_slice())
                + size_of_val(table.overflow.as_slice());
        }
        if let Some(table) = &self.pools.geospatial_statistics {
            size += table.heap_size();
        }
        size
    }
}

impl PartialEq for RowGroupMetadata {
    fn eq(&self, other: &Self) -> bool {
        self.total_byte_size == other.total_byte_size
            && self.num_rows == other.num_rows
            && self.sorting_columns == other.sorting_columns
            && self.file_offset == other.file_offset
            && self.total_compressed_size == other.total_compressed_size
            && self.ordinal == other.ordinal
            && self.columns.len() == other.columns.len()
            && self.chunks().eq(other.chunks())
    }
}

impl Eq for RowGroupMetadata {}

impl fmt::Debug for RowGroupMetadata {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RowGroupMetadata")
            .field("num_columns", &self.columns.len())
            .field("total_byte_size", &self.total_byte_size)
            .field("num_rows", &self.num_rows)
            .field("sorting_columns", &self.sorting_columns)
            .field("file_offset", &self.file_offset)
            .field("total_compressed_size", &self.total_compressed_size)
            .field("ordinal", &self.ordinal)
            .finish()
    }
}

/// A borrowed read-only view of one column chunk inside a [`RowGroupMetadata`].
#[derive(Clone, Copy)]
pub struct ColumnChunkRef<'a> {
    core: &'a ColumnChunkCore,
    pools: &'a RowGroupPools,
    index: usize,
}

impl<'a> ColumnChunkRef<'a> {
    #[inline]
    pub(super) fn from_parts(
        core: &'a ColumnChunkCore,
        pools: &'a RowGroupPools,
        index: usize,
    ) -> Self {
        Self { core, pools, index }
    }

    /// The file that holds the chunk, relative to this one; `None` for this
    /// file. Field 1 of `ColumnChunk`.
    #[inline]
    pub fn file_path(&self) -> Option<&'a str> {
        self.pools.file_path_of(self.core, self.index)
    }

    /// The encodings of the pages, in the order of their codes.
    #[inline]
    pub fn encodings(&self) -> impl Iterator<Item = Encoding> + use<> {
        self.core.encodings.encodings()
    }

    /// The offset of the first page: the dictionary page if there is one,
    /// else the first data page.
    #[inline]
    pub fn start_offset(&self) -> i64 {
        self.dictionary_page_offset()
            .unwrap_or(self.core.data_page_offset)
    }

    /// The statistics of the chunk.
    #[inline]
    pub fn statistics(&self) -> Option<&'a Statistics> {
        let col = self.pools.statistics.as_ref()?;
        col.get(self.index)
    }

    /// The number of pages of each page type and encoding.
    #[inline]
    pub fn encoding_stats(&self) -> Option<&'a [PageEncodingStats]> {
        self.pools.encoding_stats_of(self.core)
    }

    /// The total length of the `BYTE_ARRAY` values, without their length
    /// prefixes (`SizeStatistics`).
    #[inline]
    pub fn unencoded_byte_array_data_bytes(&self) -> Option<i64> {
        if !self.core.has_flag(FLAG_HAS_UNENCODED_BYTES) {
            return None;
        }
        let t = self.pools.size_stats.as_deref()?;
        t.unencoded_bytes.get(self.index).copied()
    }

    /// The repetition level histogram (`SizeStatistics`).
    #[inline]
    pub fn repetition_level_histogram(&self) -> Option<&'a [i64]> {
        self.pools.histogram_of(self.core, true, self.index)
    }

    /// The definition level histogram (`SizeStatistics`).
    #[inline]
    pub fn definition_level_histogram(&self) -> Option<&'a [i64]> {
        self.pools.histogram_of(self.core, false, self.index)
    }

    /// The geospatial statistics of the chunk (`GeospatialStatistics`).
    #[inline]
    pub fn geospatial_statistics(&self) -> Option<&'a GeospatialStatistics> {
        self.pools.geospatial_statistics_of(self.core, self.index)
    }

    /// Copies this view into a standalone owned [`ColumnChunkMetadata`].
    pub fn to_owned(&self) -> ColumnChunkMetadata {
        ColumnChunkMetadata {
            file_path: self.file_path().map(str::to_owned),
            file_offset: self.file_offset(),
            compression: self.compression(),
            encodings: self.encodings_mask(),
            num_values: self.num_values(),
            total_uncompressed_size: self.total_uncompressed_size(),
            total_compressed_size: self.total_compressed_size(),
            data_page_offset: self.data_page_offset(),
            index_page_offset: self.index_page_offset(),
            dictionary_page_offset: self.dictionary_page_offset(),
            statistics: self.statistics().cloned(),
            encoding_stats: self.encoding_stats().map(<[_]>::to_vec),
            bloom_filter_offset: self.bloom_filter_offset(),
            bloom_filter_length: self.bloom_filter_length(),
            unencoded_byte_array_data_bytes: self.unencoded_byte_array_data_bytes(),
            repetition_level_histogram: self
                .repetition_level_histogram()
                .map(|v| LevelHistogram::from(v.to_vec())),
            definition_level_histogram: self
                .definition_level_histogram()
                .map(|v| LevelHistogram::from(v.to_vec())),
            geospatial_statistics: self.geospatial_statistics().cloned(),
            offset_index_offset: self.offset_index_offset(),
            offset_index_length: self.offset_index_length(),
            column_index_offset: self.column_index_offset(),
            column_index_length: self.column_index_length(),
        }
    }
}

impl PartialEq for ColumnChunkRef<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.core.same_scalars(other.core)
            && self.file_path() == other.file_path()
            && self.statistics() == other.statistics()
            && self.encoding_stats() == other.encoding_stats()
            && self.unencoded_byte_array_data_bytes() == other.unencoded_byte_array_data_bytes()
            && self.repetition_level_histogram() == other.repetition_level_histogram()
            && self.definition_level_histogram() == other.definition_level_histogram()
            && self.geospatial_statistics() == other.geospatial_statistics()
    }
}

impl Eq for ColumnChunkRef<'_> {}

impl fmt::Debug for ColumnChunkRef<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ColumnChunkRef")
            .field("file_path", &self.file_path())
            .field("file_offset", &self.file_offset())
            .field("compression", &self.compression())
            .field("encodings", &self.encodings_mask())
            .field("num_values", &self.num_values())
            .field("total_uncompressed_size", &self.total_uncompressed_size())
            .field("total_compressed_size", &self.total_compressed_size())
            .field("data_page_offset", &self.data_page_offset())
            .field("index_page_offset", &self.index_page_offset())
            .field("dictionary_page_offset", &self.dictionary_page_offset())
            .field("statistics", &self.statistics())
            .field("encoding_stats", &self.encoding_stats())
            .field("bloom_filter_offset", &self.bloom_filter_offset())
            .field("bloom_filter_length", &self.bloom_filter_length())
            .field(
                "unencoded_byte_array_data_bytes",
                &self.unencoded_byte_array_data_bytes(),
            )
            .field(
                "repetition_level_histogram",
                &self.repetition_level_histogram(),
            )
            .field(
                "definition_level_histogram",
                &self.definition_level_histogram(),
            )
            .field("geospatial_statistics", &self.geospatial_statistics())
            .field("offset_index_offset", &self.offset_index_offset())
            .field("offset_index_length", &self.offset_index_length())
            .field("column_index_offset", &self.column_index_offset())
            .field("column_index_length", &self.column_index_length())
            .finish()
    }
}

/// A mutable view of one column chunk inside a [`RowGroupMetadata`].
pub struct ColumnChunkMut<'a> {
    core: &'a mut ColumnChunkCore,
    pools: &'a mut RowGroupPools,
    index: usize,
    total_cols: usize,
}

impl ColumnChunkMut<'_> {
    /// Reborrows this chunk as a read-only [`ColumnChunkRef`].
    #[inline]
    pub fn as_ref(&self) -> ColumnChunkRef<'_> {
        ColumnChunkRef {
            core: self.core,
            pools: self.pools,
            index: self.index,
        }
    }

    /// Sets `file_path`.
    #[inline]
    pub fn set_file_path(&mut self, path: Option<String>) {
        self.pools.set_file_path(self.core, self.index, path);
    }

    /// Sets `statistics`.
    #[inline]
    pub fn set_statistics(&mut self, stats: Option<Statistics>) {
        self.pools
            .set_statistics(self.index, self.total_cols, stats);
    }

    /// Sets `encoding_stats`.
    #[inline]
    pub fn set_encoding_stats(&mut self, stats: Option<&[PageEncodingStats]>) {
        self.pools.set_encoding_stats(self.core, stats);
    }

    /// Sets `unencoded_byte_array_data_bytes`.
    #[inline]
    pub fn set_unencoded_byte_array_data_bytes(&mut self, bytes: Option<i64>) {
        self.pools
            .set_unencoded_bytes(self.core, self.index, self.total_cols, bytes);
    }

    /// Sets `repetition_level_histogram`.
    #[inline]
    pub fn set_repetition_level_histogram(&mut self, hist: Option<&[i64]>) {
        self.pools.set_histogram(self.core, true, self.index, hist);
    }

    /// Sets `definition_level_histogram`.
    #[inline]
    pub fn set_definition_level_histogram(&mut self, hist: Option<&[i64]>) {
        self.pools.set_histogram(self.core, false, self.index, hist);
    }

    /// Sets `geospatial_statistics`.
    #[inline]
    pub fn set_geospatial_statistics(&mut self, stats: Option<GeospatialStatistics>) {
        self.pools
            .set_geospatial_statistics(self.core, self.index, stats);
    }
}

macro_rules! required_scalar_fields {
    ($($(#[$doc:meta])* $getter:ident, $setter:ident => $field:ident : $ty:ty;)+) => {
        impl ColumnChunkRef<'_> {
            $(
                $(#[$doc])*
                #[inline]
                pub fn $getter(&self) -> $ty {
                    self.core.$field
                }
            )+
        }

        impl ColumnChunkMut<'_> {
            $(
                #[doc = concat!("Sets `", stringify!($field), "`.")]
                #[inline]
                pub fn $setter(&mut self, value: $ty) {
                    self.core.$field = value;
                }
            )+
        }
    };
}

macro_rules! opt_scalar_fields {
    ($($(#[$doc:meta])* $field:ident, $setter:ident : $ty:ty => $flag:ident;)+) => {
        impl ColumnChunkCore {
            $(
                #[inline]
                fn $field(&self) -> Option<$ty> {
                    self.has_flag($flag).then_some(self.$field)
                }

                #[inline]
                fn $setter(&mut self, value: Option<$ty>) {
                    match value {
                        Some(v) => {
                            self.$field = v;
                            self.flags |= $flag;
                        }
                        None => {
                            self.$field = 0;
                            self.flags &= !$flag;
                        }
                    }
                }
            )+
        }

        impl ColumnChunkRef<'_> {
            $(
                $(#[$doc])*
                #[inline]
                pub fn $field(&self) -> Option<$ty> {
                    self.core.$field()
                }
            )+
        }

        impl ColumnChunkMut<'_> {
            $(
                #[doc = concat!("Sets `", stringify!($field), "`.")]
                #[inline]
                pub fn $setter(&mut self, value: Option<$ty>) {
                    self.core.$setter(value);
                }
            )+
        }
    };
}

required_scalar_fields! {
    /// Deprecated; writers set 0. Field 2 of `ColumnChunk`.
    file_offset, set_file_offset => file_offset: i64;
    /// The compression codec of the pages.
    compression, set_compression => compression: CompressionCodec;
    /// The bitmask of encodings of the pages, levels included.
    encodings_mask, set_encodings => encodings: EncodingMask;
    /// The number of values, nulls included.
    num_values, set_num_values => num_values: i64;
    /// The size of the pages, headers included, before compression.
    total_uncompressed_size, set_total_uncompressed_size => total_uncompressed_size: i64;
    /// The size of the pages, headers included, as written.
    total_compressed_size, set_total_compressed_size => total_compressed_size: i64;
    /// The offset of the first data page.
    data_page_offset, set_data_page_offset => data_page_offset: i64;
}

opt_scalar_fields! {
    /// The offset of the index page, if any.
    index_page_offset, set_index_page_offset: i64 => FLAG_INDEX_PAGE_OFFSET;
    /// The offset of the dictionary page, if any.
    dictionary_page_offset, set_dictionary_page_offset: i64 => FLAG_DICT_PAGE_OFFSET;
    /// The file offset of the bloom filter.
    bloom_filter_offset, set_bloom_filter_offset: i64 => FLAG_BLOOM_OFFSET;
    /// The length of the bloom filter, header included.
    bloom_filter_length, set_bloom_filter_length: i32 => FLAG_BLOOM_LENGTH;
    /// The file offset of the offset index.
    offset_index_offset, set_offset_index_offset: i64 => FLAG_OFFSET_INDEX_OFFSET;
    /// The length of the offset index.
    offset_index_length, set_offset_index_length: i32 => FLAG_OFFSET_INDEX_LENGTH;
    /// The file offset of the column index.
    column_index_offset, set_column_index_offset: i64 => FLAG_COLUMN_INDEX_OFFSET;
    /// The length of the column index.
    column_index_length, set_column_index_length: i32 => FLAG_COLUMN_INDEX_LENGTH;
}

impl fmt::Debug for ColumnChunkMut<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&self.as_ref(), f)
    }
}

/// Iterator returned by [`RowGroupMetadata::chunks`].
#[derive(Clone)]
pub struct ColumnChunkRefs<'a> {
    cores: &'a [ColumnChunkCore],
    pools: &'a RowGroupPools,
    front: usize,
    back: usize,
}

impl<'a> Iterator for ColumnChunkRefs<'a> {
    type Item = ColumnChunkRef<'a>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.front == self.back {
            return None;
        }
        let index = self.front;
        self.front += 1;
        Some(ColumnChunkRef {
            core: &self.cores[index],
            pools: self.pools,
            index,
        })
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let len = self.back - self.front;
        (len, Some(len))
    }

    #[inline]
    fn nth(&mut self, n: usize) -> Option<Self::Item> {
        let rem = self.back - self.front;
        if n >= rem {
            self.front = self.back;
            return None;
        }
        let index = self.front + n;
        self.front = index + 1;
        Some(ColumnChunkRef {
            core: &self.cores[index],
            pools: self.pools,
            index,
        })
    }
}

impl DoubleEndedIterator for ColumnChunkRefs<'_> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        if self.front == self.back {
            return None;
        }
        self.back -= 1;
        let index = self.back;
        Some(ColumnChunkRef {
            core: &self.cores[index],
            pools: self.pools,
            index,
        })
    }
}

impl ExactSizeIterator for ColumnChunkRefs<'_> {
    #[inline]
    fn len(&self) -> usize {
        self.back - self.front
    }
}

impl FusedIterator for ColumnChunkRefs<'_> {}

impl fmt::Debug for ColumnChunkRefs<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.clone()).finish()
    }
}

#[derive(Clone)]
enum ColumnChunkStorage<'a> {
    Ref(ColumnChunkRef<'a>),
    Borrowed(&'a ColumnChunkMetadata),
    Owned(Box<ColumnChunkMetadata>),
}

/// Uniform read-only view of one column chunk across eager and lazy footers.
///
/// Borrows a [`ColumnChunkRef`] when backed by a materialized
/// [`DecodedFooter`](super::DecodedFooter), borrows a cached
/// [`ColumnChunkMetadata`] when held inside a row group's working cache, or
/// owns a lazily decoded [`ColumnChunkMetadata`] returned by
/// [`FooterView::try_column`](super::FooterView::try_column).
#[derive(Clone)]
pub struct ColumnChunk<'a>(ColumnChunkStorage<'a>);

impl<'a> ColumnChunk<'a> {
    /// Creates a view borrowing `chunk` from a materialized [`RowGroupMetadata`].
    #[inline]
    pub fn from_ref(chunk: ColumnChunkRef<'a>) -> Self {
        Self(ColumnChunkStorage::Ref(chunk))
    }

    /// Creates a view borrowing an owned [`ColumnChunkMetadata`].
    #[inline]
    pub fn from_metadata_ref(chunk: &'a ColumnChunkMetadata) -> Self {
        Self(ColumnChunkStorage::Borrowed(chunk))
    }

    /// Creates a view owning a lazily decoded [`ColumnChunkMetadata`].
    #[inline]
    pub fn from_owned(chunk: ColumnChunkMetadata) -> Self {
        Self(ColumnChunkStorage::Owned(Box::new(chunk)))
    }

    /// Reborrows this view cheaply without cloning an owned chunk.
    #[inline]
    pub fn as_borrowed(&self) -> ColumnChunk<'_> {
        match &self.0 {
            ColumnChunkStorage::Ref(r) => ColumnChunk(ColumnChunkStorage::Ref(*r)),
            ColumnChunkStorage::Borrowed(m) => ColumnChunk(ColumnChunkStorage::Borrowed(m)),
            ColumnChunkStorage::Owned(m) => ColumnChunk(ColumnChunkStorage::Borrowed(m)),
        }
    }

    /// Converts this view into a standalone owned [`ColumnChunkMetadata`],
    /// moving without cloning when already owned.
    #[inline]
    pub fn into_owned(self) -> ColumnChunkMetadata {
        match self.0 {
            ColumnChunkStorage::Ref(r) => r.to_owned(),
            ColumnChunkStorage::Borrowed(m) => m.clone(),
            ColumnChunkStorage::Owned(m) => *m,
        }
    }

    /// Copies this view into a standalone owned [`ColumnChunkMetadata`].
    #[inline]
    pub fn to_owned(&self) -> ColumnChunkMetadata {
        match &self.0 {
            ColumnChunkStorage::Ref(r) => r.to_owned(),
            ColumnChunkStorage::Borrowed(m) => (*m).clone(),
            ColumnChunkStorage::Owned(m) => (**m).clone(),
        }
    }

    /// The file that holds the chunk, relative to this one; `None` for this
    /// file. Field 1 of `ColumnChunk`.
    #[inline]
    pub fn file_path(&self) -> Option<&str> {
        match &self.0 {
            ColumnChunkStorage::Ref(r) => r.file_path(),
            ColumnChunkStorage::Borrowed(m) => m.file_path(),
            ColumnChunkStorage::Owned(m) => m.file_path(),
        }
    }

    /// Deprecated; writers set 0. Field 2 of `ColumnChunk`.
    #[inline]
    pub fn file_offset(&self) -> i64 {
        match &self.0 {
            ColumnChunkStorage::Ref(r) => r.file_offset(),
            ColumnChunkStorage::Borrowed(m) => m.file_offset(),
            ColumnChunkStorage::Owned(m) => m.file_offset(),
        }
    }

    /// The compression codec of the pages.
    #[inline]
    pub fn compression(&self) -> CompressionCodec {
        match &self.0 {
            ColumnChunkStorage::Ref(r) => r.compression(),
            ColumnChunkStorage::Borrowed(m) => m.compression(),
            ColumnChunkStorage::Owned(m) => m.compression(),
        }
    }

    /// The bitmask of encodings of the pages, levels included.
    #[inline]
    pub fn encodings_mask(&self) -> EncodingMask {
        match &self.0 {
            ColumnChunkStorage::Ref(r) => r.encodings_mask(),
            ColumnChunkStorage::Borrowed(m) => m.encodings_mask(),
            ColumnChunkStorage::Owned(m) => m.encodings_mask(),
        }
    }

    /// The encodings of the pages, in the order of their codes.
    #[inline]
    pub fn encodings(&self) -> impl Iterator<Item = Encoding> + use<> {
        self.encodings_mask().encodings()
    }

    /// The number of values, nulls included.
    #[inline]
    pub fn num_values(&self) -> i64 {
        match &self.0 {
            ColumnChunkStorage::Ref(r) => r.num_values(),
            ColumnChunkStorage::Borrowed(m) => m.num_values(),
            ColumnChunkStorage::Owned(m) => m.num_values(),
        }
    }

    /// The size of the pages, headers included, before compression.
    #[inline]
    pub fn total_uncompressed_size(&self) -> i64 {
        match &self.0 {
            ColumnChunkStorage::Ref(r) => r.total_uncompressed_size(),
            ColumnChunkStorage::Borrowed(m) => m.total_uncompressed_size(),
            ColumnChunkStorage::Owned(m) => m.total_uncompressed_size(),
        }
    }

    /// The size of the pages, headers included, as written.
    #[inline]
    pub fn total_compressed_size(&self) -> i64 {
        match &self.0 {
            ColumnChunkStorage::Ref(r) => r.total_compressed_size(),
            ColumnChunkStorage::Borrowed(m) => m.total_compressed_size(),
            ColumnChunkStorage::Owned(m) => m.total_compressed_size(),
        }
    }

    /// The offset of the first data page.
    #[inline]
    pub fn data_page_offset(&self) -> i64 {
        match &self.0 {
            ColumnChunkStorage::Ref(r) => r.data_page_offset(),
            ColumnChunkStorage::Borrowed(m) => m.data_page_offset(),
            ColumnChunkStorage::Owned(m) => m.data_page_offset(),
        }
    }

    /// The offset of the first page: the dictionary page if there is one,
    /// else the first data page.
    #[inline]
    pub fn start_offset(&self) -> i64 {
        self.dictionary_page_offset()
            .unwrap_or_else(|| self.data_page_offset())
    }

    /// The offset of the index page, if any.
    #[inline]
    pub fn index_page_offset(&self) -> Option<i64> {
        match &self.0 {
            ColumnChunkStorage::Ref(r) => r.index_page_offset(),
            ColumnChunkStorage::Borrowed(m) => m.index_page_offset(),
            ColumnChunkStorage::Owned(m) => m.index_page_offset(),
        }
    }

    /// The offset of the dictionary page, if any.
    #[inline]
    pub fn dictionary_page_offset(&self) -> Option<i64> {
        match &self.0 {
            ColumnChunkStorage::Ref(r) => r.dictionary_page_offset(),
            ColumnChunkStorage::Borrowed(m) => m.dictionary_page_offset(),
            ColumnChunkStorage::Owned(m) => m.dictionary_page_offset(),
        }
    }

    /// The statistics of the chunk.
    #[inline]
    pub fn statistics(&self) -> Option<&Statistics> {
        match &self.0 {
            ColumnChunkStorage::Ref(r) => r.statistics(),
            ColumnChunkStorage::Borrowed(m) => m.statistics(),
            ColumnChunkStorage::Owned(m) => m.statistics(),
        }
    }

    /// The number of pages of each page type and encoding.
    #[inline]
    pub fn encoding_stats(&self) -> Option<&[PageEncodingStats]> {
        match &self.0 {
            ColumnChunkStorage::Ref(r) => r.encoding_stats(),
            ColumnChunkStorage::Borrowed(m) => m.encoding_stats(),
            ColumnChunkStorage::Owned(m) => m.encoding_stats(),
        }
    }

    /// The file offset of the bloom filter.
    #[inline]
    pub fn bloom_filter_offset(&self) -> Option<i64> {
        match &self.0 {
            ColumnChunkStorage::Ref(r) => r.bloom_filter_offset(),
            ColumnChunkStorage::Borrowed(m) => m.bloom_filter_offset(),
            ColumnChunkStorage::Owned(m) => m.bloom_filter_offset(),
        }
    }

    /// The length of the bloom filter, header included.
    #[inline]
    pub fn bloom_filter_length(&self) -> Option<i32> {
        match &self.0 {
            ColumnChunkStorage::Ref(r) => r.bloom_filter_length(),
            ColumnChunkStorage::Borrowed(m) => m.bloom_filter_length(),
            ColumnChunkStorage::Owned(m) => m.bloom_filter_length(),
        }
    }

    /// The total length of the `BYTE_ARRAY` values, without their length
    /// prefixes (`SizeStatistics`).
    #[inline]
    pub fn unencoded_byte_array_data_bytes(&self) -> Option<i64> {
        match &self.0 {
            ColumnChunkStorage::Ref(r) => r.unencoded_byte_array_data_bytes(),
            ColumnChunkStorage::Borrowed(m) => m.unencoded_byte_array_data_bytes(),
            ColumnChunkStorage::Owned(m) => m.unencoded_byte_array_data_bytes(),
        }
    }

    /// The repetition level histogram (`SizeStatistics`).
    #[inline]
    pub fn repetition_level_histogram(&self) -> Option<&[i64]> {
        match &self.0 {
            ColumnChunkStorage::Ref(r) => r.repetition_level_histogram(),
            ColumnChunkStorage::Borrowed(m) => m.repetition_level_histogram().map(|h| h.values()),
            ColumnChunkStorage::Owned(m) => m.repetition_level_histogram().map(|h| h.values()),
        }
    }

    /// The definition level histogram (`SizeStatistics`).
    #[inline]
    pub fn definition_level_histogram(&self) -> Option<&[i64]> {
        match &self.0 {
            ColumnChunkStorage::Ref(r) => r.definition_level_histogram(),
            ColumnChunkStorage::Borrowed(m) => m.definition_level_histogram().map(|h| h.values()),
            ColumnChunkStorage::Owned(m) => m.definition_level_histogram().map(|h| h.values()),
        }
    }

    /// The geospatial statistics of the chunk (`GeospatialStatistics`).
    #[inline]
    pub fn geospatial_statistics(&self) -> Option<&GeospatialStatistics> {
        match &self.0 {
            ColumnChunkStorage::Ref(r) => r.geospatial_statistics(),
            ColumnChunkStorage::Borrowed(m) => m.geospatial_statistics(),
            ColumnChunkStorage::Owned(m) => m.geospatial_statistics(),
        }
    }

    /// The file offset of the offset index.
    #[inline]
    pub fn offset_index_offset(&self) -> Option<i64> {
        match &self.0 {
            ColumnChunkStorage::Ref(r) => r.offset_index_offset(),
            ColumnChunkStorage::Borrowed(m) => m.offset_index_offset(),
            ColumnChunkStorage::Owned(m) => m.offset_index_offset(),
        }
    }

    /// The length of the offset index.
    #[inline]
    pub fn offset_index_length(&self) -> Option<i32> {
        match &self.0 {
            ColumnChunkStorage::Ref(r) => r.offset_index_length(),
            ColumnChunkStorage::Borrowed(m) => m.offset_index_length(),
            ColumnChunkStorage::Owned(m) => m.offset_index_length(),
        }
    }

    /// The file offset of the column index.
    #[inline]
    pub fn column_index_offset(&self) -> Option<i64> {
        match &self.0 {
            ColumnChunkStorage::Ref(r) => r.column_index_offset(),
            ColumnChunkStorage::Borrowed(m) => m.column_index_offset(),
            ColumnChunkStorage::Owned(m) => m.column_index_offset(),
        }
    }

    /// The length of the column index.
    #[inline]
    pub fn column_index_length(&self) -> Option<i32> {
        match &self.0 {
            ColumnChunkStorage::Ref(r) => r.column_index_length(),
            ColumnChunkStorage::Borrowed(m) => m.column_index_length(),
            ColumnChunkStorage::Owned(m) => m.column_index_length(),
        }
    }
}

impl<'a> From<ColumnChunkRef<'a>> for ColumnChunk<'a> {
    #[inline]
    fn from(chunk: ColumnChunkRef<'a>) -> Self {
        Self::from_ref(chunk)
    }
}

impl<'a> From<&'a ColumnChunkMetadata> for ColumnChunk<'a> {
    #[inline]
    fn from(chunk: &'a ColumnChunkMetadata) -> Self {
        Self::from_metadata_ref(chunk)
    }
}

impl From<ColumnChunkMetadata> for ColumnChunk<'_> {
    #[inline]
    fn from(chunk: ColumnChunkMetadata) -> Self {
        Self::from_owned(chunk)
    }
}

impl PartialEq for ColumnChunk<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.file_path() == other.file_path()
            && self.file_offset() == other.file_offset()
            && self.compression() == other.compression()
            && self.encodings_mask() == other.encodings_mask()
            && self.num_values() == other.num_values()
            && self.total_uncompressed_size() == other.total_uncompressed_size()
            && self.total_compressed_size() == other.total_compressed_size()
            && self.data_page_offset() == other.data_page_offset()
            && self.index_page_offset() == other.index_page_offset()
            && self.dictionary_page_offset() == other.dictionary_page_offset()
            && self.statistics() == other.statistics()
            && self.encoding_stats() == other.encoding_stats()
            && self.bloom_filter_offset() == other.bloom_filter_offset()
            && self.bloom_filter_length() == other.bloom_filter_length()
            && self.unencoded_byte_array_data_bytes() == other.unencoded_byte_array_data_bytes()
            && self.repetition_level_histogram() == other.repetition_level_histogram()
            && self.definition_level_histogram() == other.definition_level_histogram()
            && self.geospatial_statistics() == other.geospatial_statistics()
            && self.offset_index_offset() == other.offset_index_offset()
            && self.offset_index_length() == other.offset_index_length()
            && self.column_index_offset() == other.column_index_offset()
            && self.column_index_length() == other.column_index_length()
    }
}

impl Eq for ColumnChunk<'_> {}

impl fmt::Debug for ColumnChunk<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ColumnChunk")
            .field("file_path", &self.file_path())
            .field("file_offset", &self.file_offset())
            .field("compression", &self.compression())
            .field("encodings", &self.encodings_mask())
            .field("num_values", &self.num_values())
            .field("total_uncompressed_size", &self.total_uncompressed_size())
            .field("total_compressed_size", &self.total_compressed_size())
            .field("data_page_offset", &self.data_page_offset())
            .field("index_page_offset", &self.index_page_offset())
            .field("dictionary_page_offset", &self.dictionary_page_offset())
            .field("statistics", &self.statistics())
            .field("encoding_stats", &self.encoding_stats())
            .field("bloom_filter_offset", &self.bloom_filter_offset())
            .field("bloom_filter_length", &self.bloom_filter_length())
            .field(
                "unencoded_byte_array_data_bytes",
                &self.unencoded_byte_array_data_bytes(),
            )
            .field(
                "repetition_level_histogram",
                &self.repetition_level_histogram(),
            )
            .field(
                "definition_level_histogram",
                &self.definition_level_histogram(),
            )
            .field("geospatial_statistics", &self.geospatial_statistics())
            .field("offset_index_offset", &self.offset_index_offset())
            .field("offset_index_length", &self.offset_index_length())
            .field("column_index_offset", &self.column_index_offset())
            .field("column_index_length", &self.column_index_length())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metadata::tests::decode::live_bytes;
    use crate::statistics::StatValue;
    use crate::types::{Encoding, PageType};

    fn sample_encoding_stat(count: i32) -> PageEncodingStats {
        PageEncodingStats {
            page_type: PageType::DATA_PAGE,
            encoding: Encoding::PLAIN,
            count,
        }
    }

    #[test]
    fn statistics_column_drop_and_overwrite_do_not_leak() {
        let inline_stats =
            Statistics::new(Some(StatValue::from(10i64)), Some(StatValue::from(20i64)))
                .with_null_count(Some(1));
        assert!(!inline_stats.has_heap_values());

        let long_min = vec![b'a'; 64];
        let long_max = vec![b'z'; 96];
        let heap_stats = Statistics::new(
            Some(StatValue::new(&long_min)),
            Some(StatValue::new(&long_max)),
        );
        assert!(heap_stats.has_heap_values());

        let base = live_bytes();
        {
            // Inline-only row group keeps `has_heap == false`.
            let mut rg = RowGroupMetadata::with_capacity(4);
            for _ in 0..4 {
                let c = ColumnChunkMetadata {
                    statistics: Some(inline_stats.clone()),
                    ..Default::default()
                };
                rg.push_column(c);
            }
            assert!(!rg.pools.statistics.as_ref().unwrap().has_heap);
            // Overwrite inline -> inline -> None stays inline-only.
            rg.column_mut(1).set_statistics(Some(inline_stats.clone()));
            rg.column_mut(2).set_statistics(None);
            assert!(!rg.pools.statistics.as_ref().unwrap().has_heap);
        }
        assert_eq!(live_bytes(), base, "inline StatisticsColumn leaked bytes");

        {
            // Promoting to heap drops both overwritten and live heap values.
            let mut rg = RowGroupMetadata::with_capacity(3);
            rg.push_column(ColumnChunkMetadata::default());
            rg.push_column(ColumnChunkMetadata::default());
            rg.push_column(ColumnChunkMetadata::default());
            rg.column_mut(0).set_statistics(Some(inline_stats.clone()));
            rg.column_mut(1).set_statistics(Some(heap_stats.clone()));
            assert!(rg.pools.statistics.as_ref().unwrap().has_heap);
            // Overwrite heap with inline, then heap with None, then inline with heap.
            rg.column_mut(1).set_statistics(Some(inline_stats.clone()));
            rg.column_mut(1).set_statistics(Some(heap_stats.clone()));
            rg.column_mut(1).set_statistics(None);
            rg.column_mut(0).set_statistics(Some(heap_stats.clone()));
            let cloned = rg.clone();
            assert_eq!(rg, cloned);
            rg.clear_statistics();
            assert!(rg.column(0).statistics().is_none());
        }
        assert_eq!(live_bytes(), base, "heap StatisticsColumn leaked bytes");
    }

    #[test]
    fn pools_rollback_restores_state_without_leaking() {
        let base = live_bytes();
        {
            let long_val = vec![b'x'; 128];
            let heap_stats = Statistics::new(Some(StatValue::new(&long_val)), None);
            let mut rg = RowGroupMetadata::from_columns([
                ColumnChunkMetadata::default(),
                ColumnChunkMetadata::default(),
            ]);
            rg.column_mut(0)
                .set_encoding_stats(Some(&[sample_encoding_stat(1)]));
            rg.column_mut(0).set_file_path(Some("kept.parquet".into()));
            rg.column_mut(0)
                .set_repetition_level_histogram(Some(&[10, 20]));
            let kept_geo = GeospatialStatistics::new(
                Some(crate::geospatial::BoundingBox::new(0.0, 1.0, 2.0, 3.0)),
                Some(vec![1]),
            );
            rg.column_mut(0)
                .set_geospatial_statistics(Some(kept_geo.clone()));

            let cp = rg.pools.checkpoint();
            rg.column_mut(1)
                .set_encoding_stats(Some(&[sample_encoding_stat(2), sample_encoding_stat(3)]));
            rg.column_mut(1).set_statistics(Some(heap_stats));
            rg.column_mut(1)
                .set_file_path(Some("rolled_back.parquet".into()));
            rg.column_mut(1)
                .set_unencoded_byte_array_data_bytes(Some(999));
            rg.column_mut(1)
                .set_repetition_level_histogram(Some(&[1, 2, 3]));
            rg.column_mut(1)
                .set_definition_level_histogram(Some(&[4, 5]));
            rg.column_mut(1)
                .set_geospatial_statistics(Some(GeospatialStatistics::new(
                    Some(crate::geospatial::BoundingBox::new(-1.0, 1.0, -2.0, 2.0)),
                    Some(vec![1, 2, 3]),
                )));

            rg.pools.rollback(1, cp);
            rg.columns[1] = ColumnChunkCore::default();

            assert_eq!(rg.pools.encoding_stats.len(), 1);
            assert_eq!(
                rg.column(0).encoding_stats(),
                Some(&[sample_encoding_stat(1)][..])
            );
            assert_eq!(rg.column(0).file_path(), Some("kept.parquet"));
            assert_eq!(
                rg.column(0).repetition_level_histogram(),
                Some(&[10, 20][..])
            );
            assert_eq!(rg.column(0).geospatial_statistics(), Some(&kept_geo));
            assert_eq!(rg.column(1).encoding_stats(), None);
            assert_eq!(rg.column(1).statistics(), None);
            assert_eq!(rg.column(1).file_path(), None);
            assert_eq!(rg.column(1).unencoded_byte_array_data_bytes(), None);
            assert_eq!(rg.column(1).repetition_level_histogram(), None);
            assert_eq!(rg.column(1).definition_level_histogram(), None);
            assert_eq!(rg.column(1).geospatial_statistics(), None);
        }
        assert_eq!(live_bytes(), base, "rollback leaked bytes");
    }

    #[test]
    fn encoding_stats_none_vs_empty_and_offset_independent_equality() {
        let mut a = RowGroupMetadata::from_columns([
            ColumnChunkMetadata::default(),
            ColumnChunkMetadata::default(),
            ColumnChunkMetadata::default(),
        ]);
        a.column_mut(0).set_encoding_stats(None);
        a.column_mut(1).set_encoding_stats(Some(&[]));
        a.column_mut(2)
            .set_encoding_stats(Some(&[sample_encoding_stat(5)]));

        assert_eq!(a.column(0).encoding_stats(), None);
        assert_eq!(a.column(1).encoding_stats(), Some(&[][..]));
        assert_eq!(
            a.column(2).encoding_stats(),
            Some(&[sample_encoding_stat(5)][..])
        );
        assert_ne!(a.column(0), a.column(1));
        assert_eq!(a.column(0).to_owned().encoding_stats, None);
        assert_eq!(a.column(1).to_owned().encoding_stats, Some(Vec::new()));

        // Mutating column 2 twice places its slice at a higher pool offset;
        // semantic equality must still hold against a fresh row group.
        let mut b = a.clone();
        b.column_mut(2)
            .set_encoding_stats(Some(&[sample_encoding_stat(99), sample_encoding_stat(100)]));
        b.column_mut(2)
            .set_encoding_stats(Some(&[sample_encoding_stat(5)]));
        assert_ne!(
            a.columns[2].encoding_stats_start,
            b.columns[2].encoding_stats_start
        );
        assert_eq!(a.column(2), b.column(2));
        assert_eq!(a, b);
    }

    #[test]
    fn sparse_file_paths_negative_optionals_and_heap_size() {
        let mut rg = RowGroupMetadata::from_columns([
            ColumnChunkMetadata::default(),
            ColumnChunkMetadata::default(),
            ColumnChunkMetadata::default(),
        ]);
        // Insert out of order, update, then remove.
        rg.column_mut(2).set_file_path(Some("c2.parquet".into()));
        rg.column_mut(0).set_file_path(Some("c0.parquet".into()));
        assert_eq!(rg.column(0).file_path(), Some("c0.parquet"));
        assert_eq!(rg.column(1).file_path(), None);
        assert_eq!(rg.column(2).file_path(), Some("c2.parquet"));
        rg.column_mut(0)
            .set_file_path(Some("c0_new.parquet".into()));
        assert_eq!(rg.column(0).file_path(), Some("c0_new.parquet"));
        rg.column_mut(2).set_file_path(None);
        assert_eq!(rg.column(2).file_path(), None);

        // Negative optional offsets/lengths must not be confused with `None`.
        let mut c1 = rg.column_mut(1);
        c1.set_dictionary_page_offset(Some(-1));
        c1.set_index_page_offset(Some(-2));
        c1.set_bloom_filter_offset(Some(-3));
        c1.set_bloom_filter_length(Some(-4));
        c1.set_column_index_offset(Some(-5));
        c1.set_column_index_length(Some(-6));
        c1.set_offset_index_offset(Some(-7));
        c1.set_offset_index_length(Some(-8));
        c1.set_unencoded_byte_array_data_bytes(Some(-9));
        let r1 = rg.column(1);
        assert_eq!(r1.dictionary_page_offset(), Some(-1));
        assert_eq!(r1.index_page_offset(), Some(-2));
        assert_eq!(r1.bloom_filter_offset(), Some(-3));
        assert_eq!(r1.bloom_filter_length(), Some(-4));
        assert_eq!(r1.column_index_offset(), Some(-5));
        assert_eq!(r1.column_index_length(), Some(-6));
        assert_eq!(r1.offset_index_offset(), Some(-7));
        assert_eq!(r1.offset_index_length(), Some(-8));
        assert_eq!(r1.unencoded_byte_array_data_bytes(), Some(-9));

        assert!(rg.chunks_heap_size() >= 3 * std::mem::size_of::<ColumnChunkCore>());
    }

    #[test]
    fn row_group_total_compressed_size_accessors_and_equality() {
        assert_eq!(RowGroupMetadata::new().total_compressed_size(), None);
        assert_eq!(
            RowGroupMetadata::with_capacity(2).total_compressed_size(),
            None
        );

        let c0 = ColumnChunkMetadata::new().with_total_compressed_size(40);
        let c1 = ColumnChunkMetadata::new().with_total_compressed_size(60);
        let rg = RowGroupMetadata::from_columns([c0.clone(), c1.clone()]);
        assert_eq!(rg.compressed_size(), 100);
        assert_eq!(rg.total_compressed_size(), Some(100));

        let cleared = rg.clone().with_total_compressed_size(None);
        assert_eq!(cleared.total_compressed_size(), None);
        assert_eq!(cleared.compressed_size(), 100);
        assert_ne!(rg, cleared);

        let mut negative = rg.clone();
        negative.set_total_compressed_size(Some(-7));
        assert_eq!(negative.total_compressed_size(), Some(-7));
        assert_ne!(negative, cleared);
        assert_ne!(negative, rg);
    }

    #[test]
    fn sparse_geospatial_statistics_insert_update_remove_and_zero_overhead() {
        use crate::geospatial::BoundingBox;

        let base = live_bytes();
        {
            let mut rg = RowGroupMetadata::from_columns([
                ColumnChunkMetadata::default(),
                ColumnChunkMetadata::default(),
                ColumnChunkMetadata::default(),
            ]);
            assert!(rg.pools.geospatial_statistics.is_none());
            let size_without_geo = rg.chunks_heap_size();

            let g2 = GeospatialStatistics::new(
                Some(BoundingBox::new(1.0, 2.0, 3.0, 4.0).with_z_range(5.0, 6.0)),
                Some(vec![1001, 1002]),
            );
            let g0 = GeospatialStatistics::new(
                Some(BoundingBox::new(-10.0, 10.0, -20.0, 20.0)),
                Some(vec![1]),
            );
            rg.column_mut(2).set_geospatial_statistics(Some(g2.clone()));
            rg.column_mut(0).set_geospatial_statistics(Some(g0.clone()));
            assert_eq!(rg.column(0).geospatial_statistics(), Some(&g0));
            assert_eq!(rg.column(1).geospatial_statistics(), None);
            assert_eq!(rg.column(2).geospatial_statistics(), Some(&g2));
            assert!(rg.chunks_heap_size() > size_without_geo);
            assert_eq!(rg.column(2).to_owned().geospatial_statistics(), Some(&g2));

            let g0_new = GeospatialStatistics::default();
            rg.column_mut(0)
                .set_geospatial_statistics(Some(g0_new.clone()));
            assert_eq!(rg.column(0).geospatial_statistics(), Some(&g0_new));

            rg.column_mut(2).set_geospatial_statistics(None);
            assert_eq!(rg.column(2).geospatial_statistics(), None);
            assert!(rg.pools.geospatial_statistics.is_some());

            rg.column_mut(0).set_geospatial_statistics(None);
            assert!(rg.pools.geospatial_statistics.is_none());
            assert_eq!(rg.chunks_heap_size(), size_without_geo);

            rg.column_mut(1).set_geospatial_statistics(Some(g2));
            rg.clear_geospatial_statistics();
            assert_eq!(rg.column(1).geospatial_statistics(), None);
            assert!(rg.pools.geospatial_statistics.is_none());
        }
        assert_eq!(live_bytes(), base, "geospatial pool leaked bytes");
    }
}
