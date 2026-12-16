//! Writing through both writers or through the lower-level API, and the
//! parts of the files that tests compare.

use std::sync::Arc;

use arrow::array::*;
use arrow::datatypes::*;
use bytes::Bytes;
use par1_compat::{ColumnEncoder, EncodedChunk, FileWriter, LeafColumn};
use parquet::basic::{Encoding, PageType};
use parquet::file::metadata::ParquetMetaData;
use parquet::file::properties::WriterProperties;

use super::{
    EncodingShape, check_roundtrip, encoding_shape, read, read_full_metadata, summarize, write_old,
};

/// Writes with both writers, checks the new file (see [`check_roundtrip`])
/// and that both agree on the data, the chunk statistics and the schema, and
/// returns (old, new).
pub fn both(
    schema: &SchemaRef,
    batches: &[RecordBatch],
    props: WriterProperties,
) -> (Bytes, Bytes) {
    let new = check_roundtrip(schema, batches, Some(props.clone()));
    let old = write_old(schema, batches, Some(props));
    let (old_data, old_meta) = read(&old);
    let (new_data, new_meta) = read(&new);
    assert_eq!(old_data, new_data);
    assert_eq!(summarize(&old_meta), summarize(&new_meta), "{schema:?}");
    assert_eq!(
        old_meta.file_metadata().schema_descr(),
        new_meta.file_metadata().schema_descr()
    );
    (old, new)
}

pub const DICTIONARY: (PageType, Encoding) = (PageType::DICTIONARY_PAGE, Encoding::PLAIN);
pub const KEYS: (PageType, Encoding) = (PageType::DATA_PAGE, Encoding::RLE_DICTIONARY);
pub const PLAIN: (PageType, Encoding) = (PageType::DATA_PAGE, Encoding::PLAIN);

/// The encoding shape of the first column of each row group of `file`.
pub fn shapes(file: &Bytes) -> Vec<EncodingShape> {
    read_full_metadata(file)
        .row_groups()
        .iter()
        .map(|rg| encoding_shape(rg.column(0)))
        .collect()
}

/// The shape of a chunk with pages of `pages` encodings, in file order.
pub fn shape(nullable: bool, pages: &[(PageType, Encoding)]) -> EncodingShape {
    let mut encodings = vec![Encoding::PLAIN];

    if nullable {
        encodings.push(Encoding::RLE);
    }

    if pages.iter().any(|p| p.1 == Encoding::RLE_DICTIONARY) {
        encodings.push(Encoding::RLE_DICTIONARY);
    }

    (encodings, pages.to_vec())
}

/// Whether the first column of each row group of `file` has a dictionary
/// page.
pub fn has_dictionary(file: &Bytes) -> Vec<bool> {
    read_full_metadata(file)
        .row_groups()
        .iter()
        .map(|rg| rg.column(0).dictionary_page_offset().is_some())
        .collect()
}

/// Asserts that the first column's column indexes are equal in the row
/// groups whose pages start at the same rows in both files, and returns how
/// many there were.
pub fn compare_page_indexes(old: &ParquetMetaData, new: &ParquetMetaData) -> usize {
    let mut compared = 0;
    for rg in 0..new.num_row_groups() {
        let (a, b) = (
            old.page_index_for_row_group(rg),
            new.page_index_for_row_group(rg),
        );

        let rows = |o: Option<&parquet::file::page_index::offset_index::OffsetIndexMetaData>| {
            o.map(|o| {
                o.page_locations
                    .iter()
                    .map(|l| l.first_row_index)
                    .collect::<Vec<_>>()
            })
        };

        if rows(a.offset_index(0)) == rows(b.offset_index(0)) {
            assert_eq!(
                format!("{:?}", a.column_index(0)),
                format!("{:?}", b.column_index(0))
            );
            compared += 1;
        }
    }

    compared
}

/// Encodes `batch` into one chunk per column with `encoders`.
pub fn encode(encoders: &mut [ColumnEncoder], batch: &RecordBatch) -> Vec<EncodedChunk> {
    let schema = batch.schema();

    encoders
        .iter_mut()
        .enumerate()
        .map(|(i, encoder)| {
            for leaf in LeafColumn::compute(schema.field(i), batch.column(i)).unwrap() {
                encoder.write(&leaf).unwrap();
            }
            encoder.finish_chunk().unwrap()
        })
        .collect()
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Reuse {
    /// One set of encoders, handing chunks back.
    Recycle,
    /// One set of encoders, dropping chunks.
    Drop,
    /// New encoders for every row group.
    Fresh,
}

/// Writes each of `row_groups` as a row group through [`FileWriter`].
pub fn write_row_groups(
    schema: &SchemaRef,
    row_groups: &[RecordBatch],
    props: &WriterProperties,
    reuse: Reuse,
) -> Bytes {
    let mut out = Vec::new();
    let mut writer =
        FileWriter::try_new(&mut out, Arc::clone(schema), Some(props.clone())).unwrap();
    let mut encoders = writer.column_encoders().unwrap();
    for batch in row_groups {
        if reuse == Reuse::Fresh {
            encoders = writer.column_encoders().unwrap();
        }

        let chunks = encode(&mut encoders, batch);
        writer.start_row_group().unwrap();

        for (encoder, mut chunk) in encoders.iter_mut().zip(chunks) {
            writer.append_chunk(&mut chunk).unwrap();
            if reuse == Reuse::Recycle {
                encoder.recycle(chunk);
            }
        }

        writer.close_row_group().unwrap();
    }

    writer.close().unwrap();
    Bytes::from(out)
}
