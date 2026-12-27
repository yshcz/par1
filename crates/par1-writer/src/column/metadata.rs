//! The metadata of a column chunk, recorded page by page: sizes, encodings,
//! the column and offset indexes and the level histograms, and the chunk
//! statistics when the chunk closes.

use std::sync::Arc;

use par1_format::errors::Result;
use par1_format::metadata::{
    ColumnChunkMetadata, ColumnIndexBuilder, LevelHistogram, OffsetIndexBuilder, PageEncodingStats,
};
use par1_format::schema::ColumnDescriptor;
use par1_format::types::{Compression, Encoding, EncodingMask, LogicalType, PageType};
use par1_kernel::levels::add_histogram;

use super::page::{DataPage, PageSizes};
use super::values::ValueEncoder;
use super::{LevelSpan, OpenPage};
use crate::file::ColumnCloseResult;
use crate::options::{DataPageVersion, StatisticsLevel, WriteOptions};
use crate::stats::BoundaryOrderTracker;

/// What the metadata of a column holds.
#[derive(Debug, Clone, Copy)]
pub(super) struct MetadataSettings {
    nullable: bool,
    max_def: i16,
    max_rep: i16,
    statistics: StatisticsLevel,
    offset_index: bool,
    signed: bool,
    /// Data Page v2 rather than v1.
    v2: bool,
}

impl MetadataSettings {
    pub(super) fn new(descr: &ColumnDescriptor, props: &WriteOptions) -> Self {
        Self {
            nullable: descr.max_def_level() > 0,
            max_def: descr.max_def_level(),
            max_rep: descr.max_rep_level(),
            statistics: props.column_statistics(descr.path()),
            offset_index: props.offset_index(),
            signed: descr.sort_order().is_signed(),
            v2: props.column_data_page_version(descr.path()) == DataPageVersion::V2,
        }
    }
}

/// The counts of a data page.
#[derive(Debug, Clone, Copy)]
pub(super) struct PageCounts {
    /// Top-level rows.
    pub(super) rows: usize,
    /// Values and nulls.
    pub(super) levels: usize,
    /// Levels below the maximum definition level.
    pub(super) nulls: usize,
}

/// The definition and repetition level histograms of a page, if the column
/// has them.
pub(super) type PageHistograms = (Option<LevelHistogram>, Option<LevelHistogram>);

/// The metadata of the column chunk being written.
pub(super) struct ChunkMetrics {
    settings: MetadataSettings,
    rows: u64,
    levels: u64,
    nulls: u64,
    pages: i32,
    /// The encodings of the data pages, in runs of pages in file order.
    page_runs: Vec<(Encoding, i32)>,
    /// Serialized size of the dictionary page, if any.
    dictionary_len: Option<usize>,
    /// Sum of the byte array value lengths, for byte array columns.
    unencoded_bytes: Option<i64>,
    data_page_offset: Option<u64>,
    uncompressed_size: u64,
    compressed_size: u64,
    def_histogram: Option<LevelHistogram>,
    rep_histogram: Option<LevelHistogram>,
    column_index: Option<ColumnIndexBuilder>,
    boundary_order: BoundaryOrderTracker,
    offset_index: Option<OffsetIndexBuilder>,
}

impl ChunkMetrics {
    /// The metadata of an empty chunk of the column `descr`.
    pub(super) fn new(settings: MetadataSettings, descr: &ColumnDescriptor) -> Self {
        let mut column_index = ColumnIndexBuilder::new(descr.physical_type());

        if settings.statistics != StatisticsLevel::Page
            || matches!(
                descr.logical_type(),
                Some(LogicalType::Geometry(_) | LogicalType::Geography(_))
            )
        {
            column_index.to_invalid();
        }

        Self {
            settings,
            rows: 0,
            levels: 0,
            nulls: 0,
            pages: 0,
            page_runs: Vec::new(),
            dictionary_len: None,
            unencoded_bytes: None,
            data_page_offset: None,
            uncompressed_size: 0,
            compressed_size: 0,
            def_histogram: settings.histogram(settings.max_def),
            rep_histogram: settings.histogram(settings.max_rep),
            column_index: Some(column_index),
            boundary_order: BoundaryOrderTracker::default(),
            offset_index: settings.offset_index.then(OffsetIndexBuilder::new),
        }
    }

    pub(super) fn settings(&self) -> MetadataSettings {
        self.settings
    }

    fn add_sizes(&mut self, sizes: PageSizes) {
        self.uncompressed_size += (sizes.header + sizes.uncompressed) as u64;
        self.compressed_size += sizes.page_len() as u64;
    }

    /// Records the dictionary page, which comes first in the chunk.
    pub(super) fn record_dictionary_page(&mut self, sizes: PageSizes) {
        self.add_sizes(sizes);
        self.dictionary_len = Some(sizes.page_len());
    }

    /// The level histograms of the open `page`, if the column has them.
    pub(super) fn page_histograms(&self, page: &OpenPage) -> Result<PageHistograms> {
        let settings = &self.settings;

        if page.spans.is_empty() {
            let def = (settings.nullable && settings.statistics != StatisticsLevel::None)
                .then(|| LevelHistogram::from(vec![page.nulls as i64, page.values() as i64]));
            return Ok((def, None));
        }

        // Two bins follow from the counts: a level at the maximum definition
        // level has a value, and a page holds whole rows, each starting at
        // repetition level 0.
        let two_bins = |h: Option<LevelHistogram>, low: usize, high: usize| {
            h.map(|_| LevelHistogram::from(vec![low as i64, high as i64]))
        };

        let def = settings.histogram(settings.max_def);
        let def = match settings.max_def {
            1 => two_bins(def, page.nulls, page.values()),
            _ => scanned_histogram(page, def, |s| Some(&s.levels.def))?,
        };

        let rep = settings.histogram(settings.max_rep);
        let rep = match settings.max_rep {
            1 => two_bins(rep, page.rows, page.levels - page.rows),
            _ => scanned_histogram(page, rep, |s| s.levels.rep())?,
        };

        Ok((def, rep))
    }

    /// Records the data page `page` with `counts` and `histograms`, whose
    /// values `values` encoded. Errors if a histogram is not of the column's
    /// levels.
    pub(super) fn record_data_page(
        &mut self,
        page: DataPage,
        counts: PageCounts,
        (page_def, page_rep): PageHistograms,
        values: &dyn ValueEncoder,
    ) -> Result<()> {
        let DataPage {
            offset,
            sizes,
            values: page,
        } = page;
        let PageCounts {
            rows,
            levels,
            nulls,
        } = counts;
        self.rows += rows as u64;
        self.levels += levels as u64;
        self.nulls += nulls as u64;
        self.pages += 1;

        match self.page_runs.last_mut() {
            Some((encoding, count)) if *encoding == page.encoding => *count += 1,
            _ => self.page_runs.push((page.encoding, 1)),
        }

        if let Some(bytes) = page.unencoded_bytes {
            *self.unencoded_bytes.get_or_insert(0) += bytes;
        }

        self.data_page_offset.get_or_insert(offset as u64);
        self.add_sizes(sizes);

        if let (Some(chunk), Some(page)) = (&mut self.def_histogram, &page_def) {
            chunk.add(page)?;
        }

        if let (Some(chunk), Some(page)) = (&mut self.rep_histogram, &page_rep) {
            chunk.add(page)?;
        }

        if let Some(index) = self.column_index.as_mut().filter(|i| i.valid()) {
            match page.stats {
                Some(stats) => {
                    let order = values.index_order();
                    self.boundary_order.observe(&stats.min, &stats.max, order);
                    index.append(
                        false,
                        &stats.min,
                        &stats.max,
                        Some(nulls as i64),
                        stats.nan_count.map(|n| n as i64),
                    );
                }
                None if nulls == levels => {
                    let nans = values.is_float().then_some(0);
                    index.append(true, &[], &[], Some(nulls as i64), nans);
                }
                // Values without min / max, such as intervals
                None => index.to_invalid(),
            }

            index.append_histograms(
                page_rep.as_ref().map(LevelHistogram::values),
                page_def.as_ref().map(LevelHistogram::values),
            );
        }

        if let Some(index) = self.offset_index.as_mut() {
            // The page writer checked that the page length fits an i32
            index.append(
                offset as i64,
                sizes.page_len() as i32,
                rows as i64,
                page.unencoded_bytes,
            );
        }

        Ok(())
    }

    /// Whether the chunk has a data page that is not dictionary-encoded.
    pub(super) fn has_non_dictionary_page(&self) -> bool {
        self.page_runs
            .iter()
            .any(|(e, _)| !matches!(e, Encoding::RLE_DICTIONARY | Encoding::PLAIN_DICTIONARY))
    }

    /// The close result of the chunk of leaf column `descr`, with the chunk
    /// statistics from `values`. Chunk offsets start at the dictionary page,
    /// if any.
    pub(super) fn close(
        &mut self,
        descr: Arc<ColumnDescriptor>,
        codec: Compression,
        values: &mut dyn ValueEncoder,
        distinct: Option<u64>,
    ) -> Result<ColumnCloseResult> {
        let has_dictionary = self.dictionary_len.is_some();
        let mut encodings: Vec<Encoding> = self.page_runs.iter().map(|(e, _)| *e).collect();

        if has_dictionary || self.pages == 0 {
            encodings.push(Encoding::PLAIN);
        }

        if self.settings.max_def > 0 || self.settings.max_rep > 0 {
            encodings.push(Encoding::RLE);
        }

        // In file order: Arrow C++ expects the dictionary page entry first
        let data_page = match self.settings.v2 {
            false => PageType::DATA_PAGE,
            true => PageType::DATA_PAGE_V2,
        };

        let mut encoding_stats = vec![];

        if has_dictionary {
            encoding_stats.push(PageEncodingStats::new(
                PageType::DICTIONARY_PAGE,
                Encoding::PLAIN,
                1,
            ));
        }

        for &(encoding, count) in &self.page_runs {
            encoding_stats.push(PageEncodingStats::new(data_page, encoding, count));
        }

        // The dictionary page comes first, then the data pages as encoded
        let shift = self.dictionary_len.unwrap_or(0);
        let mut metadata = ColumnChunkMetadata::new()
            .with_compression(codec.codec())
            .with_encodings(EncodingMask::new_from_encodings(encodings.iter()))
            .with_encoding_stats(Some(encoding_stats))
            .with_total_compressed_size(self.compressed_size as i64)
            .with_total_uncompressed_size(self.uncompressed_size as i64)
            .with_num_values(self.levels as i64)
            .with_data_page_offset((shift as u64 + self.data_page_offset.unwrap_or(0)) as i64)
            .with_dictionary_page_offset(self.dictionary_len.map(|_| 0));

        if self.settings.statistics != StatisticsLevel::None {
            metadata.set_statistics(Some(values.take_chunk_statistics(
                self.nulls,
                self.settings.signed,
                distinct,
            )));
            metadata.set_geospatial_statistics(values.take_geospatial_statistics());
            metadata.set_unencoded_byte_array_data_bytes(self.unencoded_bytes);
            metadata.set_definition_level_histogram(self.def_histogram.take());
            metadata.set_repetition_level_histogram(self.rep_histogram.take());
        }

        let column_index = match self.column_index.take() {
            Some(mut index) if index.valid() => {
                index.set_boundary_order(self.boundary_order.order());
                Some(index.build()?)
            }
            _ => None,
        };

        let offset_index = self
            .offset_index
            .take()
            .map(|index| {
                let mut index = index.build();
                index.shift_offsets(shift as i64).map(|()| index)
            })
            .transpose()?;

        let mut close = ColumnCloseResult::new(descr, self.compressed_size, self.rows, metadata);
        close.column_index = column_index;
        close.offset_index = offset_index;
        Ok(close)
    }
}

/// `histogram`, if any, with the counts of the levels `levels` gives of each
/// span of the nested `page` added.
fn scanned_histogram(
    page: &OpenPage,
    mut histogram: Option<LevelHistogram>,
    levels: impl Fn(&LevelSpan) -> Option<&[u8]>,
) -> Result<Option<LevelHistogram>> {
    if let Some(h) = &mut histogram {
        for span in &page.spans {
            if let Some(levels) = levels(span) {
                let mut bins = vec![0; h.len()];
                add_histogram(&levels[span.level_range.clone()], &mut bins);
                h.add(&LevelHistogram::from(bins))?;
            }
        }
    }

    Ok(histogram)
}

impl MetadataSettings {
    /// An empty histogram of levels up to `max_level`, if the column has
    /// one.
    fn histogram(&self, max_level: i16) -> Option<LevelHistogram> {
        LevelHistogram::try_new(max_level).filter(|_| self.statistics != StatisticsLevel::None)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::builder::{Int64Builder, ListBuilder};
    use arrow_array::{Array, ArrayRef, ListArray};
    use arrow_schema::{DataType, Field, Schema};
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};

    use super::*;
    use crate::ParquetWriter;
    use crate::options::{DataPageVersion, WriteOptions};
    use crate::test_input;

    /// `rows` lists of up to 4 items, as `List<Int64>` with nullable items
    /// if `nullable`, else as required lists of required items.
    fn lists(rng: &mut StdRng, rows: usize, nullable: bool) -> (Field, ArrayRef) {
        let mut b = ListBuilder::new(Int64Builder::new())
            .with_field(Field::new_list_field(DataType::Int64, nullable));
        for _ in 0..rows {
            if nullable && rng.random_bool(0.1) {
                b.append_null();
                continue;
            }

            for _ in 0..rng.random_range(0..5) {
                let v = rng.random_range(0..50);
                b.values()
                    .append_option((!nullable || rng.random_bool(0.8)).then_some(v));
            }

            b.append(true);
        }

        let array: ListArray = b.finish();
        let field = Field::new("l", array.data_type().clone(), nullable);
        (field, Arc::new(array))
    }

    #[test]
    fn two_bin_histograms_match_a_scan() {
        let mut rng = StdRng::seed_from_u64(3);
        let mut checked = [0usize; 2];
        for case in 0..200 {
            let nullable = case % 2 == 1;
            let rows = rng.random_range(1..2000);
            let (field, array) = lists(&mut rng, rows, nullable);
            let pick = |rng: &mut StdRng, from: &[usize]| from[rng.random_range(0..from.len())];
            let props = WriteOptions::new()
                .with_data_page_rows(pick(&mut rng, &[1, 3, 50, 20_000]))
                .with_data_page_bytes(pick(&mut rng, &[1, 100, 2000, 1 << 20]))
                .with_dictionary_page_bytes(pick(&mut rng, &[10, 1000, 1 << 20]))
                .with_dictionary(rng.random_bool(0.7))
                .with_data_page_version(match rng.random_bool(0.5) {
                    true => DataPageVersion::V1,
                    false => DataPageVersion::V2,
                });

            let schema = Arc::new(Schema::new(vec![field.clone()]));
            let writer =
                ParquetWriter::try_new_with(Vec::new(), test_input::schema(&schema), props)
                    .unwrap();
            let mut encoder = writer.column_encoders().unwrap().remove(0);
            let s = encoder.chunk.settings();

            for leaf in test_input::leaves(&field, &array) {
                let mut row = 0;
                while row < leaf.len() {
                    let end = (row + rng.random_range(1..300)).min(leaf.len());
                    encoder.write_range(&leaf, row, end, None).unwrap();
                    row = end;
                    let page = &encoder.page;

                    if page.levels == 0 {
                        continue;
                    }

                    let def = s.histogram(s.max_def);
                    let def = scanned_histogram(page, def, |s| Some(s.levels.def.as_slice()));
                    let rep = s.histogram(s.max_rep);
                    let rep = scanned_histogram(page, rep, |s| s.levels.rep());
                    let scanned = (def.unwrap(), rep.unwrap());
                    assert_eq!(encoder.chunk.page_histograms(page).unwrap(), scanned);
                    checked[usize::from(nullable)] += 1;
                }
            }
        }

        assert!(checked.iter().all(|&n| n > 100), "{checked:?}");
    }
}
