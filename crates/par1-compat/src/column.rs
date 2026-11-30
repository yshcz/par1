//! [`ColumnEncoder`] and [`EncodedChunk`] with `parquet`'s types: the
//! column encoders of `par1_arrow::writer`, made from `parquet`'s schema and
//! properties, whose chunks `parquet`'s `SerializedRowGroupWriter` appends.

use std::io::{Read, Write};
use std::sync::{Arc, OnceLock};

use arrow_schema::{Field, Schema};
use bytes::Bytes;
use par1_arrow::writer::LeafColumn;
use parquet::column::writer::ColumnCloseResult;
use parquet::errors::{ParquetError, Result};
use parquet::file::properties::WriterProperties;
use parquet::file::reader::{ChunkReader, Length};
use parquet::file::writer::SerializedRowGroupWriter;
use parquet::schema::types::{ColumnDescPtr, SchemaDescriptor};

use crate::errors::error_to_parquet;
use crate::metadata::column_close_result_to_parquet;
use crate::properties::{writer_properties_from_parquet, writer_properties_from_parquet_for};
use crate::schema::{column_descriptor_from_parquet, schema_descriptor_from_parquet};

/// [`par1_arrow::writer::ColumnEncoder`] made from `parquet`'s column
/// descriptor and [`WriterProperties`]: encodes the Arrow leaves of one
/// Parquet column into [`EncodedChunk`]s, one per row group.
///
/// The properties are converted when the encoder is made (see
/// [`writer_properties_from_parquet`]); encoding works on the native
/// encoder, at its cost. An error of [`Self::write`] or
/// [`Self::finish_chunk`] leaves the chunk incomplete, as the native
/// encoder documents.
pub struct ColumnEncoder {
    inner: par1_arrow::writer::ColumnEncoder,
    descr: ColumnDescPtr,
}

impl std::fmt::Debug for ColumnEncoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ColumnEncoder")
            .field("inner", &self.inner)
            .finish_non_exhaustive()
    }
}

impl ColumnEncoder {
    /// Creates an encoder for the leaf column `descr` of the Arrow `field`,
    /// the leaf's own field: for a column nested in a struct, list or map,
    /// the innermost field, such as a list's item.
    ///
    /// [`FileWriter`] appends the chunks only where its schema has a leaf
    /// equal to `descr`, as `parquet`'s writer does.
    ///
    /// Returns [`ParquetError::NYI`] for column types and
    /// [`WriterProperties`] this writer does not support.
    ///
    /// [`FileWriter`]: crate::FileWriter
    pub fn try_new(field: &Field, descr: ColumnDescPtr, props: &WriterProperties) -> Result<Self> {
        let native = || {
            let props = writer_properties_from_parquet_for(props, [descr.path()])?;
            let native_descr = Arc::new(column_descriptor_from_parquet(&descr)?);
            par1_arrow::writer::ColumnEncoder::try_new(field, native_descr, &props)
        };
        let inner = native().map_err(error_to_parquet)?;
        Ok(Self { inner, descr })
    }

    /// Creates the encoders for every leaf column of `parquet`, which must be
    /// the Parquet schema of `arrow`, converting the schema and properties
    /// once.
    pub fn try_new_for_schema(
        arrow: &Schema,
        parquet: &SchemaDescriptor,
        props: &WriterProperties,
    ) -> Result<Vec<Self>> {
        let native = || {
            let schema = schema_descriptor_from_parquet(parquet)?;
            let props = writer_properties_from_parquet(props, parquet)?;
            par1_arrow::writer::ColumnEncoder::try_new_for_schema(arrow, &schema, &props)
        };
        let encoders = native().map_err(error_to_parquet)?;
        Ok(Self::wrap(encoders, parquet))
    }

    /// The native encoders of the leaves of `parquet`, in order.
    pub(crate) fn wrap(
        encoders: Vec<par1_arrow::writer::ColumnEncoder>,
        parquet: &SchemaDescriptor,
    ) -> Vec<Self> {
        encoders
            .into_iter()
            .zip(parquet.columns())
            .map(|(inner, descr)| Self {
                inner,
                descr: Arc::clone(descr),
            })
            .collect()
    }

    /// The Parquet column this encoder writes.
    pub fn column_descr(&self) -> &ColumnDescPtr {
        &self.descr
    }

    /// Encodes the rows of `leaf`.
    ///
    /// Returns an error, leaving the encoder as it was, for a leaf computed
    /// from an array whose type is incompatible with this encoder's field.
    pub fn write(&mut self, leaf: &LeafColumn) -> Result<()> {
        self.inner.write(leaf).map_err(error_to_parquet)
    }

    /// Estimated encoded size of the current chunk, including buffered rows.
    pub fn estimated_chunk_size(&self) -> usize {
        self.inner.estimated_chunk_size()
    }

    /// Completes the current column chunk and resets this encoder for the
    /// next row group.
    pub fn finish_chunk(&mut self) -> Result<EncodedChunk> {
        let inner = self.inner.finish_chunk().map_err(error_to_parquet)?;
        Ok(EncodedChunk {
            inner,
            descr: Arc::clone(&self.descr),
            close: OnceLock::new(),
        })
    }

    /// Hands back the buffers of an appended chunk, so that later chunks can
    /// reuse their allocations.
    pub fn recycle(&mut self, chunk: EncodedChunk) {
        self.inner.recycle(chunk.inner);
    }
}

/// The encoded pages of one column chunk and its close result:
/// [`par1_arrow::writer::EncodedChunk`] with `parquet`'s close result.
///
/// Append it with [`FileWriter::append_chunk`](crate::FileWriter::append_chunk),
/// or to `parquet`'s writer with [`Self::append_to_row_group`].
pub struct EncodedChunk {
    pub(crate) inner: par1_arrow::writer::EncodedChunk,
    descr: ColumnDescPtr,
    /// `parquet`'s form of the close result, made on the first
    /// [`Self::close_result`].
    close: OnceLock<Option<ColumnCloseResult>>,
}

impl std::fmt::Debug for EncodedChunk {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EncodedChunk")
            .field("inner", &self.inner)
            .finish_non_exhaustive()
    }
}

impl EncodedChunk {
    /// The close result, as `parquet`'s column writer returns it, or `None`
    /// once the chunk was appended.
    ///
    /// Converted from the native result on the first call (see
    /// [`column_close_result_to_parquet`](crate::column_close_result_to_parquet))
    /// and kept. `None` too if the conversion fails, which it does not for a
    /// chunk of [`ColumnEncoder`].
    pub fn close_result(&self) -> Option<&ColumnCloseResult> {
        let native = self.inner.close_result()?;
        self.close
            .get_or_init(|| column_close_result_to_parquet(native, &self.descr).ok())
            .as_ref()
    }

    /// Copies this chunk into the next column of `writer`, a file writer of
    /// the `parquet` crate.
    ///
    /// This is for files that must be written with `parquet`'s
    /// `SerializedFileWriter`; it copies the chunk once more than
    /// [`FileWriter::append_chunk`](crate::FileWriter::append_chunk), which is
    /// faster, and converts its close result. Afterwards, hand the chunk back
    /// with [`ColumnEncoder::recycle`] to reuse its buffers. Appending a chunk
    /// twice returns an error.
    pub fn append_to_row_group<W: Write + Send>(
        &mut self,
        writer: &mut SerializedRowGroupWriter<'_, W>,
    ) -> Result<()> {
        let Some(native) = self.inner.close_result() else {
            return Err(ParquetError::General(
                "column chunk already appended".to_string(),
            ));
        };
        let close = match self.close.take().flatten() {
            Some(close) => close,
            None => {
                column_close_result_to_parquet(native, &self.descr).map_err(error_to_parquet)?
            }
        };
        self.inner.take_close().map_err(error_to_parquet)?;
        let slices: Vec<&[u8]> = self.inner.slices().collect();
        writer.append_column(&ChunkSlices(&slices), close)
    }
}

/// The chunk bytes, the concatenation of the slices, as a [`ChunkReader`]
/// for [`SerializedRowGroupWriter::append_column`]. Chunk offsets start at 0.
struct ChunkSlices<'a>(&'a [&'a [u8]]);

impl Length for ChunkSlices<'_> {
    fn len(&self) -> u64 {
        self.0.iter().map(|s| s.len() as u64).sum()
    }
}

impl<'a> ChunkReader for ChunkSlices<'a> {
    type T = SlicesReader<'a>;

    fn get_read(&self, start: u64) -> Result<Self::T> {
        let mut skip = start;
        for (i, slice) in self.0.iter().enumerate() {
            let len = slice.len() as u64;

            if skip < len {
                return Ok(SlicesReader {
                    first: &slice[skip as usize..],
                    rest: &self.0[i + 1..],
                });
            }

            skip -= len;
        }

        if skip == 0 {
            return Ok(SlicesReader {
                first: &[],
                rest: &[],
            });
        }

        Err(ParquetError::EOF(format!(
            "offset {start} is past the chunk end"
        )))
    }

    fn get_bytes(&self, start: u64, length: usize) -> Result<Bytes> {
        let mut out = Vec::with_capacity(length);
        self.get_read(start)?
            .take(length as u64)
            .read_to_end(&mut out)?;

        if out.len() != length {
            return Err(ParquetError::EOF(format!(
                "range {start}+{length} is past the chunk end"
            )));
        }

        Ok(Bytes::from(out))
    }
}

/// Reads `first`, then each of `rest`.
struct SlicesReader<'a> {
    first: &'a [u8],
    rest: &'a [&'a [u8]],
}

impl Read for SlicesReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        while self.first.is_empty() {
            match self.rest.split_first() {
                Some((next, rest)) => (self.first, self.rest) = (next, rest),
                None => return Ok(0),
            }
        }

        self.first.read(buf)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunk_slices_read_across_slices() {
        let slices: [&[u8]; 4] = [b"ab", b"", b"cde", b"f"];
        let chunk = ChunkSlices(&slices);
        assert_eq!(chunk.len(), 6);

        for start in 0..=6 {
            let mut out = vec![];
            chunk
                .get_read(start)
                .unwrap()
                .read_to_end(&mut out)
                .unwrap();
            assert_eq!(out, &b"abcdef"[start as usize..]);
        }

        assert!(chunk.get_read(7).is_err());
        assert_eq!(chunk.get_bytes(1, 4).unwrap().as_ref(), b"bcde");
        assert!(chunk.get_bytes(3, 4).is_err());
    }
}
