//! Tests of the column chunk reader: differential against the arrow-rs
//! reader on files of the arrow-rs and par1 writers ([`differential`]), and
//! malformed, corrupted and hostile chunks ([`hostile`]).

mod conversions;
mod dictionary;
mod differential;
mod generate;
mod hostile;
#[expect(
    unsafe_code,
    reason = "unit tests construct unchecked IR inputs to test edge invariants"
)]
mod leaf;
mod memory;
mod utf8;

use std::sync::Arc;

use arrow_array::{Array, ArrayRef};
use bytes::Bytes;
use par1_format::errors::Result;
use par1_format::metadata::{MetadataOptions, ParquetMetaData, decode_footer};
use par1_format::schema::ColumnDescriptor;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use rand::prelude::*;

use super::FlatLeafDecoder;
use crate::value::{ChunkMeta, ChunkOptions};

/// The first column chunk of a row group of a file.
pub(crate) struct TestChunk {
    pub(crate) data: Bytes,
    pub(crate) column: Arc<ColumnDescriptor>,
    pub(crate) meta: ChunkMeta,
    pub(crate) rows: usize,
}

impl TestChunk {
    pub(super) fn reader(&self, target: &arrow_schema::DataType) -> Result<FlatLeafDecoder> {
        self.reader_with(self.data.clone(), target, &ChunkOptions::default())
    }

    pub(super) fn reader_with(
        &self,
        data: Bytes,
        target: &arrow_schema::DataType,
        options: &ChunkOptions,
    ) -> Result<FlatLeafDecoder> {
        FlatLeafDecoder::try_new(
            data,
            &self.column,
            &self.meta,
            &par1_arrow::type_from_arrow_checked(target)?,
            options,
        )
    }
}

pub(super) fn footer(file: &Bytes) -> ParquetMetaData {
    decode_footer(file, &MetadataOptions::new()).unwrap()
}

/// The chunks of column 0, one per row group, located through the footer.
pub(super) fn chunks(file: &Bytes) -> Vec<TestChunk> {
    let meta = footer(file);
    let column = Arc::clone(meta.file_metadata().schema_descr().column(0));
    meta.row_groups()
        .iter()
        .map(|rg| {
            let c = rg.column(0);
            // The dictionary page offset is used only where it is plausible
            let start = match c.dictionary_page_offset() {
                Some(d) if d > 0 && d < c.data_page_offset() => d,
                _ => c.data_page_offset(),
            } as usize;
            let len = c.total_compressed_size() as usize;
            TestChunk {
                data: file.slice(start..start + len),
                column: Arc::clone(&column),
                meta: ChunkMeta::from_metadata(c, start as u64).unwrap(),
                rows: rg.num_rows() as usize,
            }
        })
        .collect()
}

/// Column 0 of `file` as the arrow-rs reader reads it, in one array.
pub(super) fn reference(file: &Bytes) -> ArrayRef {
    let rows = footer(file).file_metadata().num_rows() as usize;
    let mut reader = ParquetRecordBatchReaderBuilder::try_new(file.clone())
        .unwrap()
        .with_batch_size(rows.max(1))
        .build()
        .unwrap();
    let batch = reader.next().unwrap().unwrap();
    assert!(reader.next().is_none());
    Arc::clone(batch.column(0))
}

/// Reads `chunk` with random reads and skips, and compares every read with
/// the rows of `expected` from `at`.
pub(super) fn compare_chunk(
    chunk: &TestChunk,
    expected: &ArrayRef,
    at: usize,
    rng: &mut StdRng,
    options: &ChunkOptions,
) -> usize {
    let reader = chunk
        .reader_with(chunk.data.clone(), expected.data_type(), options)
        .unwrap();
    compare_reader(reader, chunk.rows, expected, at, rng, true)
}

/// Reads all `rows` of `reader` with random reads and skips, and compares
/// every read with the rows of `expected` from `at`. With `exact`, a read
/// returns as many rows as asked for while there are rows left; without, at
/// least one.
pub(super) fn compare_reader(
    mut reader: FlatLeafDecoder,
    rows: usize,
    expected: &ArrayRef,
    at: usize,
    rng: &mut StdRng,
    exact: bool,
) -> usize {
    let target = expected.data_type();
    assert_eq!(
        reader.data_type(),
        &par1_arrow::type_from_arrow_checked(target).unwrap()
    );
    assert_eq!(reader.rows_left(), rows as u64);
    let mut row = 0;
    let mut compared = 0;
    let max = *[3, 40, 300, 5000].choose(rng).unwrap();
    while row < rows {
        let left = rows - row;
        let n = rng.random_range(0..=max);
        if rng.random_bool(0.3) {
            let skipped = reader.skip(n).unwrap();
            assert_eq!(skipped, n.min(left));
            row += skipped;
        } else {
            let array = reader
                .read(n)
                .unwrap_or_else(|e| panic!("read {n} at row {row} of {target}: {e}"));
            match exact {
                true => assert_eq!(array.len(), n.min(left), "read {n} at row {row}"),
                false => assert!(
                    (n.min(1)..=n.min(left)).contains(&array.len()),
                    "read {n} at row {row}: {}",
                    array.len()
                ),
            }
            assert_eq!(array.data_type(), target);
            // Offsets, views and UTF-8 valid, and not only equal
            array
                .to_data()
                .validate_full()
                .unwrap_or_else(|e| panic!("read {n} at row {row} of {target}: {e}"));
            let want = expected.slice(at + row, array.len());
            if array.as_ref() != want.as_ref() {
                panic!(
                    "{target}: rows {row}..{} differ\n got {array:?}\nwant {want:?}",
                    row + array.len()
                );
            }
            // A batch without nulls has no validity
            if array.null_count() == 0 {
                assert!(array.nulls().is_none());
            }
            row += array.len();
            compared += array.len();
        }
        assert_eq!(reader.rows_left(), (rows - row) as u64);
    }
    assert_eq!(reader.read(10).unwrap().len(), 0);
    assert_eq!(reader.skip(10).unwrap(), 0);
    compared
}

/// Compares every chunk of column 0 of `file` with the arrow-rs reader,
/// `reads` times with different reads and skips, and returns the number of
/// rows compared.
pub(super) fn compare_file(
    file: &Bytes,
    rng: &mut StdRng,
    reads: usize,
    options: &ChunkOptions,
) -> usize {
    let expected = reference(file);
    let mut compared = 0;
    for _ in 0..reads {
        let mut at = 0;
        for chunk in chunks(file) {
            compared += compare_chunk(&chunk, &expected, at, rng, options);
            at += chunk.rows;
        }
        assert_eq!(at, expected.len());
    }
    compared
}

/// The pages of `chunk`, whether its column is nullable, and its rows.
fn test_pages(chunk: &TestChunk) -> (crate::page::Pages, bool, u64) {
    let pages = crate::page::Pages::new(
        chunk.data.clone(),
        chunk.meta.file_offset,
        chunk.meta.num_values,
        par1_compress::Decompressor::try_new(chunk.meta.codec).unwrap(),
        ChunkOptions::default().max_page_size,
        false,
    );
    let nullable = chunk.column.max_def_level() == 1;
    (pages, nullable, chunk.meta.num_values)
}

/// A reader of `chunk` into `Utf8`, `LargeUtf8`, `Binary`, `LargeBinary` or
/// `FixedSizeBinary` arrays whose batches hold at most `max_bytes` bytes of
/// values, or `Utf8View` or `BinaryView` arrays whose batches hold at most
/// `max_bytes` bytes of built `DELTA_BYTE_ARRAY` values: the partial reads
/// that a 32-bit offset overflow or the byte budgets cause, without
/// gigabytes of values.
pub(crate) fn byte_limited_reader(
    chunk: &TestChunk,
    target: &arrow_schema::DataType,
    max_bytes: usize,
) -> FlatLeafDecoder {
    use super::FlatLeaf;
    use crate::value::bytes::{Offsets, Utf8Policy, Views};
    use crate::value::fixed::FixedBinary;
    use arrow_schema::DataType as D;

    let (pages, nullable, rows) = test_pages(chunk);
    let max_def = u8::from(nullable);
    let leaf = match target {
        D::Utf8 => FlatLeaf::new(
            pages,
            rows,
            max_def,
            Offsets::<i32>::with_max_bytes(Utf8Policy::Strict, max_bytes),
        ),
        D::Binary => FlatLeaf::new(
            pages,
            rows,
            max_def,
            Offsets::<i32>::with_max_bytes(Utf8Policy::Binary, max_bytes),
        ),
        D::LargeBinary => FlatLeaf::new(
            pages,
            rows,
            max_def,
            Offsets::<i64>::with_max_bytes(Utf8Policy::Binary, max_bytes),
        ),
        D::FixedSizeBinary(w) => FlatLeaf::new(
            pages,
            rows,
            max_def,
            FixedBinary::with_max_bytes(
                std::num::NonZeroUsize::new(*w as usize).expect("positive FixedSizeBinary width"),
                par1_ir::schema::IrType::FixedSizeBinary(*w as u32),
                max_bytes,
            ),
        ),
        D::LargeUtf8 => FlatLeaf::new(
            pages,
            rows,
            max_def,
            Offsets::<i64>::with_max_bytes(Utf8Policy::Strict, max_bytes),
        ),
        D::Utf8View => FlatLeaf::new(
            pages,
            rows,
            max_def,
            Views::with_max_built(Utf8Policy::Strict, max_bytes),
        ),
        D::BinaryView => FlatLeaf::new(
            pages,
            rows,
            max_def,
            Views::with_max_built(Utf8Policy::Binary, max_bytes),
        ),
        other => panic!("{other}"),
    };
    FlatLeafDecoder::from_leaf(
        leaf,
        &par1_arrow::type_from_arrow_checked(target).unwrap(),
        chunk.column.physical_type(),
        crate::value::Utf8Mode::Strict,
    )
}

/// [`byte_limited_reader`] of strings with invalid UTF-8 replaced, into
/// `Utf8`, `LargeUtf8` or `Utf8View`: the budget bounds the values replaced.
pub(crate) fn lossy_limited_reader(
    chunk: &TestChunk,
    target: &arrow_schema::DataType,
    max_bytes: usize,
) -> FlatLeafDecoder {
    use super::FlatLeaf;
    use crate::value::bytes::{Offsets, Utf8Policy, Views};
    use arrow_schema::DataType as D;

    let (pages, nullable, rows) = test_pages(chunk);
    let max_def = u8::from(nullable);
    let leaf = match target {
        D::Utf8 => FlatLeaf::new(
            pages,
            rows,
            max_def,
            Offsets::<i32>::with_max_bytes(Utf8Policy::Replace, max_bytes),
        ),
        D::LargeUtf8 => FlatLeaf::new(
            pages,
            rows,
            max_def,
            Offsets::<i64>::with_max_bytes(Utf8Policy::Replace, max_bytes),
        ),
        D::Utf8View => FlatLeaf::new(
            pages,
            rows,
            max_def,
            Views::with_max_built(Utf8Policy::Replace, max_bytes),
        ),
        other => panic!("{other}"),
    };
    FlatLeafDecoder::from_leaf(
        leaf,
        &par1_arrow::type_from_arrow_checked(target).unwrap(),
        chunk.column.physical_type(),
        crate::value::Utf8Mode::Strict,
    )
}

/// Reads the whole chunk with random batches, for malformed input: returns
/// the error that stopped it, if any. Must not panic.
pub(super) fn drain(reader: &mut FlatLeafDecoder, rng: &mut StdRng) -> Result<usize> {
    let mut rows = 0;
    for _ in 0..10_000 {
        let n = rng.random_range(1..500);
        let got = if rng.random_bool(0.3) {
            reader.skip(n)?
        } else {
            reader.read(n)?.len()
        };
        if got == 0 {
            return Ok(rows);
        }
        rows += got;
    }
    Ok(rows)
}
