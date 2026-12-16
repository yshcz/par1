//! Arrow ↔ Parquet bridge for `par1`: schema translation, nested level
//! mapping, zero-copy IR conversion, and the Arrow reader/writer facades.
//!
//! - [`schema`]: bidirectional Arrow ↔ Parquet schema conversion and embedded
//!   Arrow schema hints.
//! - [`convert`]: zero-copy conversion from decoded `par1-ir` batches into
//!   Arrow `RecordBatch`es, with per-column buffer and dictionary identity
//!   caching.
//! - `reader` *(feature `reader`)*: Arrow-facing reader API
//!   (`ParquetReader`, `AsyncParquetReader`, `FileDecoder`, `RowGroupDecoder`,
//!   and pruning helpers) built directly over `par1-reader`.
//! - `writer` *(feature `writer`)*: Arrow-facing Parquet writer
//!   (`ParquetWriter`, `AsyncParquetWriter`, `ColumnEncoder`, `LeafColumn`,
//!   and `WriteOptions`) backed by `par1-writer`'s borrowed leaf shredder.
//!
//! # Writing Arrow record batches
//!
//! ```
//! # #[cfg(all(feature = "writer", feature = "snap"))]
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! use std::sync::Arc;
//!
//! use arrow_array::{Int64Array, RecordBatch, StringArray};
//! use arrow_schema::{DataType, Field, Schema};
//! use par1_arrow::writer::{Compression, ParquetWriter, WriteOptions};
//!
//! let schema = Arc::new(Schema::new(vec![
//!     Field::new("id", DataType::Int64, false),
//!     Field::new("name", DataType::Utf8, true),
//! ]));
//!
//! let batch = RecordBatch::try_new(
//!     Arc::clone(&schema),
//!     vec![
//!         Arc::new(Int64Array::from(vec![1, 2, 3])),
//!         Arc::new(StringArray::from(vec![Some("alice"), None, Some("carol")])),
//!     ],
//! )?;
//!
//! let options = WriteOptions::new().with_compression(Compression::SNAPPY);
//!
//! let mut file = Vec::new();
//! let mut writer = ParquetWriter::try_new_with(&mut file, schema, options)?;
//! writer.write(&batch)?;
//! let metadata = writer.finish()?;
//!
//! assert_eq!(metadata.file_metadata().num_rows(), 3);
//! # Ok(())
//! # }
//! # #[cfg(not(all(feature = "writer", feature = "snap")))]
//! # fn main() {}
//! ```
//!
//! # Encoding columns in parallel
//!
//! ```
//! # #[cfg(feature = "writer")]
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! # use std::sync::Arc;
//! # use arrow_array::{Int64Array, RecordBatch, StringArray};
//! # use arrow_schema::{DataType, Field, Schema};
//! use par1_arrow::{LeafColumn, writer::ParquetWriter};
//!
//! # let schema = Arc::new(Schema::new(vec![
//! #     Field::new("id", DataType::Int64, false),
//! #     Field::new("name", DataType::Utf8, true),
//! # ]));
//! # let batch = RecordBatch::try_new(
//! #     Arc::clone(&schema),
//! #     vec![
//! #         Arc::new(Int64Array::from(vec![1, 2, 3])),
//! #         Arc::new(StringArray::from(vec![Some("alice"), None, Some("carol")])),
//! #     ],
//! # )?;
//! # let batches = [batch.clone(), batch];
//! let mut file = Vec::new();
//! let mut writer = ParquetWriter::try_new(&mut file, Arc::clone(&schema))?;
//! let mut encoders = writer.column_encoders()?;
//!
//! for batch in &batches {
//!     let mut leaves = Vec::with_capacity(encoders.len());
//!     for (field, column) in schema.fields().iter().zip(batch.columns()) {
//!         leaves.extend(LeafColumn::compute(field, column)?);
//!     }
//!
//!     let mut chunks = std::thread::scope(|scope| {
//!         let threads: Vec<_> = encoders
//!             .iter_mut()
//!             .zip(&leaves)
//!             .map(|(encoder, leaf)| {
//!                 scope.spawn(move || {
//!                     encoder.write(leaf)?;
//!                     encoder.finish_chunk()
//!                 })
//!             })
//!             .collect();
//!
//!         threads
//!             .into_iter()
//!             .map(|thread| thread.join().expect("the encoder does not panic"))
//!             .collect::<Result<Vec<_>, _>>()
//!     })?;
//!
//!     writer.write_row_group(&mut chunks)?;
//!     for (encoder, chunk) in encoders.iter_mut().zip(chunks) {
//!         encoder.recycle(chunk);
//!     }
//! }
//!
//! let metadata = writer.finish()?;
//! assert_eq!(metadata.num_row_groups(), 2);
//! assert_eq!(metadata.file_metadata().num_rows(), 6);
//! # Ok(())
//! # }
//! # #[cfg(not(feature = "writer"))]
//! # fn main() {}
//! ```
//!
//! # Reading Arrow record batches
//!
//! ```no_run
//! # #[cfg(feature = "reader")]
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! for batch in par1_arrow::reader::ParquetReader::open(std::fs::File::open("data.parquet")?)? {
//!     let batch = batch?;
//!     println!("{} rows", batch.num_rows());
//! }
//! # Ok(())
//! # }
//! # #[cfg(not(feature = "reader"))]
//! # fn main() {}
//! ```

pub mod convert;
#[cfg(feature = "reader")]
pub mod reader;
pub mod schema;
#[cfg(feature = "writer")]
pub mod writer;

mod arrow_to_ir;
pub use arrow_to_ir::{schema_from_arrow, type_from_arrow_checked};

#[cfg(feature = "writer")]
pub use par1_writer::levels::Levels;
#[cfg(feature = "writer")]
pub use writer::LeafColumn;

/// `par1_ir::BufOwner` wrapper retaining an immutable `arrow_buffer::Buffer`.
pub(crate) struct ArrowBufferOwner(pub(crate) arrow_buffer::Buffer);

// SAFETY: `arrow_buffer::Buffer` stores a reference-counted immutable heap
// allocation whose pointer and length stay unchanged across moves and calls.
unsafe impl par1_ir::BufOwner for ArrowBufferOwner {
    fn bytes(&self) -> &[u8] {
        self.0.as_slice()
    }

    fn allocation_offset(&self) -> usize {
        self.0.ptr_offset()
    }

    fn allocation_size(&self) -> usize {
        self.0
            .capacity()
            .max(self.0.ptr_offset().saturating_add(self.0.len()))
    }
}

/// Borrows a validity mask from Arrow, omitting an absent or all-valid bitmap.
/// Use [`par1_ir::BitSlice::window`] to select rows relative to the array.
#[cfg(feature = "writer")]
#[must_use]
pub(crate) fn mask(nulls: Option<&arrow_buffer::NullBuffer>) -> Option<par1_ir::BitSlice<'_>> {
    nulls.filter(|n| n.null_count() != 0).map(|n| {
        // SAFETY: `arrow_buffer::NullBuffer` guarantees `null_count()` equals
        // the exact cleared-bit count for `n.offset()..n.offset() + n.len()`.
        unsafe {
            par1_ir::BitSlice::with_valid_unchecked(
                n.validity(),
                n.offset(),
                n.len(),
                n.len() - n.null_count(),
            )
        }
        .expect("Arrow null buffer bounds match its bitmap")
    })
}

#[cfg(all(test, feature = "writer"))]
mod tests {
    use super::mask;
    use arrow_buffer::NullBuffer;

    #[test]
    fn mask_omits_all_valid_and_preserves_sliced_offsets() {
        assert!(mask(None).is_none());
        assert!(mask(Some(&NullBuffer::new_valid(9))).is_none());
        let nulls = NullBuffer::from(vec![true, false, true, true, false, true]);
        let nulls = nulls.slice(1, 5);
        let mask = mask(Some(&nulls)).unwrap();
        assert_eq!(mask.known_valid_count(), Some(3));
        let window = mask.window(1, 3).unwrap();
        assert_eq!(window.valid_runs().collect::<Vec<_>>(), [(0, 2)]);
        assert!(mask.window(4, 2).is_err());
    }

    #[cfg(feature = "writer")]
    #[test]
    fn arrow_writer_signatures() {
        use std::sync::Arc;

        use arrow_array::RecordBatch;
        use arrow_schema::SchemaRef;

        use crate::writer::{self as adapter, Result};
        use crate::{LeafColumn, Levels};

        type ArrowWriter = adapter::ParquetWriter<Vec<u8>>;
        type AsyncArrow = adapter::AsyncParquetWriter<Vec<u8>>;
        let _: fn(Vec<u8>, SchemaRef) -> Result<ArrowWriter> = ArrowWriter::try_new;
        let _: fn(Vec<u8>, SchemaRef, adapter::WriteOptions) -> Result<ArrowWriter> =
            ArrowWriter::try_new_with;
        let _: fn(Vec<u8>, SchemaRef) -> Result<AsyncArrow> = AsyncArrow::try_new;
        let _: fn(&mut ArrowWriter, &RecordBatch) -> Result<()> = ArrowWriter::write;
        let _: fn(&mut adapter::ColumnEncoder, &LeafColumn) -> Result<()> =
            adapter::ColumnEncoder::write;
        let _: fn(&_, &_) -> Result<Vec<LeafColumn>> = LeafColumn::compute;
        let _: fn(&LeafColumn) -> Option<&Arc<Levels>> = LeafColumn::levels;
    }
}
