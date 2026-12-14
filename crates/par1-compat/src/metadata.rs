//! File, row group and column chunk metadata, the page index and the column
//! writer's close result, between `par1_format::metadata` and
//! `parquet::file::metadata` (with `parquet::file::page_index` and
//! `parquet::column::writer::ColumnCloseResult`).
//!
//! A native column chunk does not know its column; the conversions to
//! `parquet` take the `parquet` descriptor of the column (or the schema of
//! the row group), whose `Arc` each `parquet` chunk and row group keeps: an
//! `Arc` clone per chunk, never a copy of a descriptor. A native close
//! result holds the native descriptor of its column, so its conversion takes
//! the `parquet` descriptor too. A row group converts on its own, in
//! O(columns), allocating per chunk only what `parquet` keeps on the heap:
//! the file path, the encoding stats, the level histograms and the byte
//! array min and max of the statistics. A whole file converts its schema
//! once, then each row group, then the page index in O(row groups ×
//! columns).
//!
//! # What does not carry over
//!
//! To `parquet`:
//! - `ColumnChunkMetaData::file_offset` (deprecated, written as 0 by
//!   writers): `parquet`'s builder cannot set it, the converted chunk has 0.
//! - The compression level of a chunk: `parquet` keeps only the codec, as it
//!   does when it reads a footer.
//!
//! From `parquet`:
//! - Page encoding stats decoded as a mask (the default of
//!   `ParquetMetaDataReader`, see `ParquetMetaDataOptions`) give
//!   `encoding_stats: None`; the full list carries over.
//! - Geospatial statistics: the native chunk has none.
//! - NaN counts of a type other than `FLOAT`, `DOUBLE` and
//!   `FIXED_LEN_BYTE_ARRAY` are dropped, as are the NaN counts and level
//!   histograms of an index without pages, and the bytes `parquet` keeps for
//!   the min and max of a null page (it never returns them): the native
//!   [`ColumnIndexBuilder`] keeps exactly what a native writer writes.
//! - A bloom filter whose size a native filter cannot have (see
//!   [`bloom_filter_from_parquet`]) is an error.

use std::sync::Arc;

use par1_arrow::writer::ColumnCloseResult;
use par1_format::errors::{ParquetError, Result};
use par1_format::metadata::{
    ColumnChunkMetaData, ColumnChunkRef, ColumnIndex, ColumnIndexBuilder, FileMetaData, KeyValue,
    LevelHistogram, OffsetIndex, PageEncodingStats, PageIndexes, PageLocation, ParquetMetaData,
    RowGroupMetaData, SortingColumn, encode_column_index,
};
use par1_format::types::PhysicalType;
use parquet::column::writer as pqw;
use parquet::data_type::AsBytes;
use parquet::file::metadata as pqm;
use parquet::file::metadata::page_index::{PageIndex, PageIndexBuilder, PageIndexProvider};
use parquet::file::page_index::column_index::ColumnIndexMetaData;
use parquet::file::page_index::index_reader::decode_column_index;
use parquet::file::page_index::offset_index::{self as pqo, OffsetIndexMetaData};
use parquet::schema::types as pqt;

use crate::basic::{
    boundary_order_from_parquet, column_order_from_parquet, column_order_to_parquet,
    compression_codec_from_parquet, compression_codec_to_parquet, encoding_from_parquet,
    encoding_mask_from_parquet, encoding_mask_to_parquet, encoding_to_parquet,
    page_type_from_parquet, page_type_to_parquet, physical_type_from_parquet,
    physical_type_to_parquet,
};
use crate::bloom_filter::{bloom_filter_from_parquet, bloom_filter_to_parquet};
use crate::errors::error_from_parquet;
use crate::schema::{
    column_descriptor_from_parquet, schema_descriptor_from_parquet, schema_descriptor_to_parquet,
};
use crate::statistics::{statistics_from_parquet, statistics_to_parquet};

/// Converts a key-value pair to `parquet`'s.
pub fn key_value_to_parquet(kv: &KeyValue) -> pqm::KeyValue {
    pqm::KeyValue::new(kv.key().to_owned(), kv.value().map(str::to_owned))
}

/// Converts a key-value pair from `parquet`'s.
pub fn key_value_from_parquet(kv: &pqm::KeyValue) -> KeyValue {
    KeyValue::new(kv.key.clone(), kv.value.clone())
}

/// Converts a sorting column to `parquet`'s.
pub fn sorting_column_to_parquet(c: SortingColumn) -> pqm::SortingColumn {
    pqm::SortingColumn {
        column_idx: c.column_idx(),
        descending: c.descending(),
        nulls_first: c.nulls_first(),
    }
}

/// Converts a sorting column from `parquet`'s.
pub fn sorting_column_from_parquet(c: &pqm::SortingColumn) -> SortingColumn {
    SortingColumn::new(c.column_idx, c.descending, c.nulls_first)
}

/// Converts the page count of a page type and encoding to `parquet`'s.
pub fn page_encoding_stats_to_parquet(s: PageEncodingStats) -> pqm::PageEncodingStats {
    pqm::PageEncodingStats {
        page_type: page_type_to_parquet(s.page_type()),
        encoding: encoding_to_parquet(s.encoding()),
        count: s.count(),
    }
}

/// Converts the page count of a page type and encoding from `parquet`'s.
pub fn page_encoding_stats_from_parquet(s: &pqm::PageEncodingStats) -> PageEncodingStats {
    PageEncodingStats::new(
        page_type_from_parquet(s.page_type),
        encoding_from_parquet(s.encoding),
        s.count,
    )
}

/// Converts a level histogram to `parquet`'s.
pub fn level_histogram_to_parquet(h: &LevelHistogram) -> pqm::LevelHistogram {
    pqm::LevelHistogram::from(h.values().to_vec())
}

/// Converts a level histogram from `parquet`'s.
pub fn level_histogram_from_parquet(h: &pqm::LevelHistogram) -> LevelHistogram {
    LevelHistogram::from(h.values().to_vec())
}

/// Converts the metadata of a chunk of `column` to `parquet`'s.
///
/// The statistics are read as values of `column`'s physical type (see
/// [`statistics_to_parquet`]); `file_offset` is not carried (see the
/// [module](self)).
pub fn column_chunk_to_parquet(
    chunk: &ColumnChunkMetaData,
    column: &pqt::ColumnDescPtr,
) -> Result<pqm::ColumnChunkMetaData> {
    let physical_type = physical_type_from_parquet(column.physical_type());
    let mut b = pqm::ColumnChunkMetaData::builder(Arc::clone(column))
        .set_encodings_mask(encoding_mask_to_parquet(chunk.encodings_mask()))
        .set_compression(compression_codec_to_parquet(chunk.compression()))
        .set_num_values(chunk.num_values())
        .set_total_compressed_size(chunk.total_compressed_size())
        .set_total_uncompressed_size(chunk.total_uncompressed_size())
        .set_data_page_offset(chunk.data_page_offset())
        .set_index_page_offset(chunk.index_page_offset())
        .set_dictionary_page_offset(chunk.dictionary_page_offset())
        .set_bloom_filter_offset(chunk.bloom_filter_offset())
        .set_bloom_filter_length(chunk.bloom_filter_length())
        .set_offset_index_offset(chunk.offset_index_offset())
        .set_offset_index_length(chunk.offset_index_length())
        .set_column_index_offset(chunk.column_index_offset())
        .set_column_index_length(chunk.column_index_length())
        .set_unencoded_byte_array_data_bytes(chunk.unencoded_byte_array_data_bytes())
        .set_repetition_level_histogram(
            chunk
                .repetition_level_histogram()
                .map(level_histogram_to_parquet),
        )
        .set_definition_level_histogram(
            chunk
                .definition_level_histogram()
                .map(level_histogram_to_parquet),
        );
    if let Some(path) = chunk.file_path() {
        b = b.set_file_path(path.to_owned());
    }
    if let Some(stats) = chunk.statistics() {
        b = b.set_statistics(statistics_to_parquet(stats, physical_type)?);
    }
    if let Some(stats) = chunk.encoding_stats() {
        b = b.set_page_encoding_stats(
            stats
                .iter()
                .copied()
                .map(page_encoding_stats_to_parquet)
                .collect(),
        );
    }
    b.build().map_err(error_from_parquet)
}

/// Converts the metadata of a chunk from `parquet`'s. Page encoding stats
/// decoded as a mask and geospatial statistics are not carried (see the
/// [module](self)).
pub fn column_chunk_from_parquet(chunk: &pqm::ColumnChunkMetaData) -> Result<ColumnChunkMetaData> {
    let mut native = ColumnChunkMetaData::default();
    native.set_file_path(chunk.file_path().map(str::to_string));
    native.set_file_offset(chunk.file_offset());
    native.set_compression(compression_codec_from_parquet(chunk.compression()));
    native.set_encodings(encoding_mask_from_parquet(*chunk.encodings_mask()));
    native.set_num_values(chunk.num_values());
    native.set_total_uncompressed_size(chunk.uncompressed_size());
    native.set_total_compressed_size(chunk.compressed_size());
    native.set_data_page_offset(chunk.data_page_offset());
    native.set_index_page_offset(chunk.index_page_offset());
    native.set_dictionary_page_offset(chunk.dictionary_page_offset());
    native.set_statistics(chunk.statistics().map(statistics_from_parquet));
    native.set_encoding_stats(
        chunk
            .page_encoding_stats()
            .map(|stats| stats.iter().map(page_encoding_stats_from_parquet).collect()),
    );
    native.set_bloom_filter_offset(chunk.bloom_filter_offset());
    native.set_bloom_filter_length(chunk.bloom_filter_length());
    native.set_unencoded_byte_array_data_bytes(chunk.unencoded_byte_array_data_bytes());
    native.set_repetition_level_histogram(
        chunk
            .repetition_level_histogram()
            .map(level_histogram_from_parquet),
    );
    native.set_definition_level_histogram(
        chunk
            .definition_level_histogram()
            .map(level_histogram_from_parquet),
    );
    native.set_offset_index_offset(chunk.offset_index_offset());
    native.set_offset_index_length(chunk.offset_index_length());
    native.set_column_index_offset(chunk.column_index_offset());
    native.set_column_index_length(chunk.column_index_length());
    Ok(native)
}

fn column_chunk_ref_to_parquet(
    chunk: ColumnChunkRef<'_>,
    column: &pqt::ColumnDescPtr,
) -> Result<pqm::ColumnChunkMetaData> {
    let physical_type = physical_type_from_parquet(column.physical_type());
    let mut b = pqm::ColumnChunkMetaData::builder(Arc::clone(column))
        .set_encodings_mask(encoding_mask_to_parquet(chunk.encodings_mask()))
        .set_compression(compression_codec_to_parquet(chunk.compression()))
        .set_num_values(chunk.num_values())
        .set_total_compressed_size(chunk.total_compressed_size())
        .set_total_uncompressed_size(chunk.total_uncompressed_size())
        .set_data_page_offset(chunk.data_page_offset())
        .set_index_page_offset(chunk.index_page_offset())
        .set_dictionary_page_offset(chunk.dictionary_page_offset())
        .set_bloom_filter_offset(chunk.bloom_filter_offset())
        .set_bloom_filter_length(chunk.bloom_filter_length())
        .set_offset_index_offset(chunk.offset_index_offset())
        .set_offset_index_length(chunk.offset_index_length())
        .set_column_index_offset(chunk.column_index_offset())
        .set_column_index_length(chunk.column_index_length())
        .set_unencoded_byte_array_data_bytes(chunk.unencoded_byte_array_data_bytes())
        .set_repetition_level_histogram(
            chunk
                .repetition_level_histogram()
                .map(|h| pqm::LevelHistogram::from(h.to_vec())),
        )
        .set_definition_level_histogram(
            chunk
                .definition_level_histogram()
                .map(|h| pqm::LevelHistogram::from(h.to_vec())),
        );
    if let Some(path) = chunk.file_path() {
        b = b.set_file_path(path.to_owned());
    }
    if let Some(stats) = chunk.statistics() {
        b = b.set_statistics(statistics_to_parquet(stats, physical_type)?);
    }
    if let Some(stats) = chunk.encoding_stats() {
        b = b.set_page_encoding_stats(
            stats
                .iter()
                .copied()
                .map(page_encoding_stats_to_parquet)
                .collect(),
        );
    }
    b.build().map_err(error_from_parquet)
}

/// Converts a row group of a file of schema `schema` to `parquet`'s.
///
/// Fails unless the row group has one chunk per leaf of `schema`.
pub fn row_group_to_parquet(
    row_group: &RowGroupMetaData,
    schema: &pqt::SchemaDescPtr,
) -> Result<pqm::RowGroupMetaData> {
    if row_group.num_columns() != schema.num_columns() {
        return Err(ParquetError::general_fmt(format_args!(
            "Column length mismatch: {} != {}",
            schema.num_columns(),
            row_group.num_columns()
        )));
    }
    let columns = row_group
        .columns()
        .zip(schema.columns())
        .map(|(chunk, column)| column_chunk_ref_to_parquet(chunk, column))
        .collect::<Result<Vec<_>>>()?;
    let mut b = pqm::RowGroupMetaData::builder(Arc::clone(schema))
        .set_column_metadata(columns)
        .set_total_byte_size(row_group.total_byte_size())
        .set_num_rows(row_group.num_rows())
        .set_sorting_columns(
            row_group
                .sorting_columns()
                .map(|s| s.iter().copied().map(sorting_column_to_parquet).collect()),
        );
    if let Some(ordinal) = row_group.ordinal() {
        b = b.set_ordinal(i32::from(ordinal));
    }
    if let Some(offset) = row_group.file_offset() {
        b = b.set_file_offset(offset);
    }
    b.build().map_err(error_from_parquet)
}

/// Converts a row group from `parquet`'s (see [`column_chunk_from_parquet`]
/// for what its chunks do not carry).
pub fn row_group_from_parquet(row_group: &pqm::RowGroupMetaData) -> Result<RowGroupMetaData> {
    let mut native = RowGroupMetaData::with_capacity(row_group.num_columns());
    for chunk in row_group.columns() {
        native.push_column(column_chunk_from_parquet(chunk)?);
    }
    native.set_total_byte_size(row_group.total_byte_size());
    native.set_num_rows(row_group.num_rows());
    native.set_sorting_columns(
        row_group
            .sorting_columns()
            .map(|s| s.iter().map(sorting_column_from_parquet).collect()),
    );
    native.set_file_offset(row_group.file_offset());
    native.set_ordinal(row_group.ordinal().and_then(|o| i16::try_from(o).ok()));
    Ok(native)
}

/// Converts the file-level fields to `parquet`'s, with `schema`, the
/// `parquet` form of `file.schema_descr()` (see
/// [`schema_descriptor_to_parquet`]), so that a caller converts the schema
/// once.
///
/// Fails if `schema` does not have as many leaves as `file.schema_descr()`.
pub fn file_metadata_to_parquet(
    file: &FileMetaData,
    schema: &pqt::SchemaDescPtr,
) -> Result<pqm::FileMetaData> {
    if schema.num_columns() != file.schema_descr().num_columns() {
        return Err(ParquetError::general_fmt(format_args!(
            "Schema of {} columns given for a file of {} columns",
            schema.num_columns(),
            file.schema_descr().num_columns()
        )));
    }
    Ok(pqm::FileMetaData::new(
        file.version(),
        file.num_rows(),
        file.created_by().map(str::to_owned),
        file.key_value_metadata()
            .map(|kv| kv.iter().map(key_value_to_parquet).collect()),
        Arc::clone(schema),
        file.column_orders().map(|orders| {
            orders
                .iter()
                .copied()
                .map(|o| column_order_to_parquet(Some(o)))
                .collect()
        }),
    ))
}

/// Converts the file-level fields from `parquet`'s, the schema included.
pub fn file_metadata_from_parquet(file: &pqm::FileMetaData) -> Result<FileMetaData> {
    let column_orders = file.column_orders().and_then(|orders| {
        orders
            .iter()
            .copied()
            .map(column_order_from_parquet)
            .collect::<Option<Vec<_>>>()
    });
    Ok(FileMetaData::new(
        file.version(),
        file.num_rows(),
        file.created_by().map(str::to_string),
        file.key_value_metadata()
            .map(|kv| kv.iter().map(key_value_from_parquet).collect()),
        Arc::new(schema_descriptor_from_parquet(file.schema_descr())?),
        column_orders,
    ))
}

/// Converts the metadata of a file to `parquet`'s: the schema once, the
/// file-level fields, every row group, and the column and offset indexes
/// present (see [`column_index_to_parquet`]), or no page index if there are
/// none, as `ParquetMetaDataReader` gives for a file without one.
pub fn parquet_metadata_to_parquet(metadata: &ParquetMetaData) -> Result<pqm::ParquetMetaData> {
    let schema = Arc::new(schema_descriptor_to_parquet(
        metadata.file_metadata().schema_descr(),
    )?);
    parquet_metadata_to_parquet_with_schema(metadata, &schema)
}

/// [`parquet_metadata_to_parquet`] with `schema`, the `parquet` form of the
/// schema of `metadata`, converted already.
pub(crate) fn parquet_metadata_to_parquet_with_schema(
    metadata: &ParquetMetaData,
    schema: &pqt::SchemaDescPtr,
) -> Result<pqm::ParquetMetaData> {
    let file = file_metadata_to_parquet(metadata.file_metadata(), schema)?;
    let row_groups = metadata
        .row_groups()
        .iter()
        .map(|rg| row_group_to_parquet(rg, schema))
        .collect::<Result<Vec<_>>>()?;
    let page_index = page_index_to_parquet(
        metadata.column_indexes(),
        metadata.offset_indexes(),
        schema,
        row_groups.len(),
    )?;
    Ok(pqm::ParquetMetaDataBuilder::new(file)
        .set_row_groups(row_groups)
        .set_page_index(page_index.map(|p| Arc::new(p) as Arc<dyn PageIndexProvider>))
        .build())
}

/// Converts the metadata of a file from `parquet`'s: the file-level fields,
/// every row group and, if `parquet` holds one, the page index (through its
/// [`PageIndexProvider`], one lookup per chunk).
pub fn parquet_metadata_from_parquet(metadata: &pqm::ParquetMetaData) -> Result<ParquetMetaData> {
    let file = file_metadata_from_parquet(metadata.file_metadata())?;
    let row_groups = metadata
        .row_groups()
        .iter()
        .map(row_group_from_parquet)
        .collect::<Result<Vec<_>>>()?;
    let mut out = ParquetMetaData::new(file, row_groups.into());
    let Some(page_index) = metadata.page_index() else {
        return Ok(out);
    };
    let num_columns = out.file_metadata().schema_descr().num_columns();
    if page_index.has_column_indexes() {
        let indexes = per_chunk(metadata, |rg, col| {
            page_index
                .column_index(rg, col)
                .map(column_index_from_parquet)
                .transpose()
        })?;
        out.set_column_indexes(PageIndexes::from_flat(num_columns, indexes).map(Arc::new));
    }
    if page_index.has_offset_indexes() {
        let indexes = per_chunk(metadata, |rg, col| {
            Ok(page_index
                .offset_index(rg, col)
                .map(offset_index_from_parquet))
        })?;
        out.set_offset_indexes(PageIndexes::from_flat(num_columns, indexes).map(Arc::new));
    }
    Ok(out)
}

/// `f` of each chunk of `metadata`, flattened in row-group-major order.
fn per_chunk<T>(
    metadata: &pqm::ParquetMetaData,
    mut f: impl FnMut(usize, usize) -> Result<Option<T>>,
) -> Result<Vec<Option<T>>> {
    let mut out = Vec::with_capacity(
        metadata.num_row_groups() * metadata.file_metadata().schema_descr().num_columns(),
    );
    for (rg, row_group) in metadata.row_groups().iter().enumerate() {
        for col in 0..row_group.num_columns() {
            out.push(f(rg, col)?);
        }
    }
    Ok(out)
}

/// Converts the column index of a chunk of type `physical_type` to
/// `parquet`'s.
///
/// The index is serialized and decoded by `parquet`'s own decoder, so the
/// result is exactly what `parquet` reads from a file holding the native
/// index; this allocates one buffer of the serialized size.
pub fn column_index_to_parquet(
    index: &ColumnIndex,
    physical_type: PhysicalType,
) -> Result<ColumnIndexMetaData> {
    let mut bytes = Vec::new();
    encode_column_index(&mut bytes, index)?;
    decode_column_index(&bytes, physical_type_to_parquet(physical_type)).map_err(error_from_parquet)
}

/// Converts a column index from `parquet`'s, through a native
/// [`ColumnIndexBuilder`] (see the [module](self) for what it does not
/// keep).
pub fn column_index_from_parquet(index: &ColumnIndexMetaData) -> Result<ColumnIndex> {
    use ColumnIndexMetaData as C;
    macro_rules! primitive {
        ($t:expr, $x:expr) => {
            build_column_index($t, index, |i| {
                (
                    $x.min_value(i).map(AsBytes::as_bytes),
                    $x.max_value(i).map(AsBytes::as_bytes),
                )
            })
        };
    }
    match index {
        C::BOOLEAN(x) => primitive!(PhysicalType::BOOLEAN, x),
        C::INT32(x) => primitive!(PhysicalType::INT32, x),
        C::INT64(x) => primitive!(PhysicalType::INT64, x),
        C::INT96(x) => primitive!(PhysicalType::INT96, x),
        C::FLOAT(x) => primitive!(PhysicalType::FLOAT, x),
        C::DOUBLE(x) => primitive!(PhysicalType::DOUBLE, x),
        C::BYTE_ARRAY(x) => build_column_index(PhysicalType::BYTE_ARRAY, index, |i| {
            (x.min_value(i), x.max_value(i))
        }),
        C::FIXED_LEN_BYTE_ARRAY(x) => {
            build_column_index(PhysicalType::FIXED_LEN_BYTE_ARRAY, index, |i| {
                (x.min_value(i), x.max_value(i))
            })
        }
    }
}

/// Rebuilds `index` page by page, with `values` giving the min and max of a
/// page.
fn build_column_index<'a>(
    physical_type: PhysicalType,
    index: &ColumnIndexMetaData,
    values: impl Fn(usize) -> (Option<&'a [u8]>, Option<&'a [u8]>),
) -> Result<ColumnIndex> {
    let pages = usize::try_from(index.num_pages())
        .map_err(|e| ParquetError::general_fmt(format_args!("Integer overflow: {e}")))?;
    let null_counts = index.null_counts();
    let nan_counts = index.nan_counts();
    let mut b = ColumnIndexBuilder::new(physical_type);
    for page in 0..pages {
        let (min, max) = values(page);
        b.append(
            index.is_null_page(page),
            min.unwrap_or_default(),
            max.unwrap_or_default(),
            null_counts.and_then(|c| c.get(page).copied()),
            nan_counts.and_then(|c| c.get(page).copied()),
        );
        b.append_histograms(
            index.repetition_level_histogram(page),
            index.definition_level_histogram(page),
        );
    }
    if let Some(order) = index.get_boundary_order() {
        b.set_boundary_order(boundary_order_from_parquet(order));
    }
    b.build()
}

/// Converts the offset index of a chunk to `parquet`'s.
pub fn offset_index_to_parquet(index: &OffsetIndex) -> OffsetIndexMetaData {
    OffsetIndexMetaData {
        page_locations: index
            .page_locations()
            .iter()
            .map(|p| pqo::PageLocation {
                offset: p.offset(),
                compressed_page_size: p.compressed_page_size(),
                first_row_index: p.first_row_index(),
            })
            .collect(),
        unencoded_byte_array_data_bytes: index
            .unencoded_byte_array_data_bytes()
            .map(ToOwned::to_owned),
    }
}

/// Converts the offset index of a chunk from `parquet`'s.
pub fn offset_index_from_parquet(index: &OffsetIndexMetaData) -> OffsetIndex {
    let locations = index
        .page_locations()
        .iter()
        .map(|p| PageLocation::new(p.offset, p.compressed_page_size, p.first_row_index))
        .collect();
    OffsetIndex::new(locations, index.unencoded_byte_array_data_bytes().cloned())
}

/// The [`PageIndex`] of a file of `num_row_groups` row groups and schema
/// `schema`, `None` if it has no index. Fails if an index is outside
/// `num_row_groups` × the leaves of `schema`.
fn page_index_to_parquet(
    column_index: Option<&PageIndexes<ColumnIndex>>,
    offset_index: Option<&PageIndexes<OffsetIndex>>,
    schema: &pqt::SchemaDescriptor,
    num_row_groups: usize,
) -> Result<Option<PageIndex>> {
    let mut b = PageIndexBuilder::try_new(num_row_groups, schema.num_columns())
        .map_err(error_from_parquet)?;
    if let Some(column_index) = column_index {
        for rg in 0..column_index.num_row_groups() {
            for (col, index) in column_index.row_group(rg).iter().enumerate() {
                let Some(index) = index else { continue };
                let Some(column) = schema.columns().get(col) else {
                    return Err(ParquetError::general_fmt(format_args!(
                        "Column index of column {col} of a schema of {} columns",
                        schema.num_columns()
                    )));
                };
                let index = column_index_to_parquet(
                    index,
                    physical_type_from_parquet(column.physical_type()),
                )?;
                b.try_put_column_index(index, rg, col)
                    .map_err(error_from_parquet)?;
            }
        }
    }
    if let Some(offset_index) = offset_index {
        for rg in 0..offset_index.num_row_groups() {
            for (col, index) in offset_index.row_group(rg).iter().enumerate() {
                if let Some(index) = index {
                    b.try_put_offset_index(offset_index_to_parquet(index), rg, col)
                        .map_err(error_from_parquet)?;
                }
            }
        }
    }
    let page_index = b.try_build().map_err(error_from_parquet)?;
    Ok((page_index.has_column_indexes() || page_index.has_offset_indexes()).then_some(page_index))
}

/// Converts what a column writer hands over for a chunk to what `parquet`'s
/// `SerializedRowGroupWriter::append_column` takes: the metadata (see
/// [`column_chunk_to_parquet`]), the bloom filter and the page index.
///
/// `column` is `parquet`'s form of `result.column_descr`, whose `Arc` the
/// converted metadata keeps. Fails if the two differ in path, physical type
/// or levels.
pub fn column_close_result_to_parquet(
    result: &ColumnCloseResult,
    column: &pqt::ColumnDescPtr,
) -> Result<pqw::ColumnCloseResult> {
    let native = &result.column_descr;
    let physical_type = physical_type_from_parquet(column.physical_type());
    if native.path().parts() != column.path().parts()
        || native.physical_type() != physical_type
        || native.max_def_level() != column.max_def_level()
        || native.max_rep_level() != column.max_rep_level()
    {
        return Err(ParquetError::general_fmt(format_args!(
            "column descriptor mismatch, expected {native:?} got {column:?}"
        )));
    }
    Ok(pqw::ColumnCloseResult {
        bytes_written: result.bytes_written,
        rows_written: result.rows_written,
        metadata: column_chunk_to_parquet(&result.metadata, column)?,
        bloom_filter: result
            .bloom_filter
            .as_ref()
            .map(bloom_filter_to_parquet)
            .transpose()?,
        column_index: result
            .column_index
            .as_ref()
            .map(|i| column_index_to_parquet(i, physical_type))
            .transpose()?,
        offset_index: result.offset_index.as_ref().map(offset_index_to_parquet),
    })
}

/// Converts what `parquet`'s column writer hands over for a chunk, with the
/// native form of its column descriptor (see
/// [`column_descriptor_from_parquet`], [`column_chunk_from_parquet`] and
/// [`column_index_from_parquet`] for what does not carry over).
pub fn column_close_result_from_parquet(
    result: &pqw::ColumnCloseResult,
) -> Result<ColumnCloseResult> {
    let column = Arc::new(column_descriptor_from_parquet(
        result.metadata.column_descr(),
    )?);
    let mut native = ColumnCloseResult::new(
        column,
        result.bytes_written,
        result.rows_written,
        column_chunk_from_parquet(&result.metadata)?,
    );
    native.bloom_filter = result
        .bloom_filter
        .as_ref()
        .map(bloom_filter_from_parquet)
        .transpose()?;
    native.column_index = result
        .column_index
        .as_ref()
        .map(column_index_from_parquet)
        .transpose()?;
    native.offset_index = result.offset_index.as_ref().map(offset_index_from_parquet);
    Ok(native)
}
