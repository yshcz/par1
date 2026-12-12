//! [`EncodedChunk`]: an encoded column chunk holding its dictionary page,
//! segmented data pages, and [`ColumnCloseResult`] ready to append to a
//! [`ParquetWriter`](crate::ParquetWriter) or
//! [`AsyncParquetWriter`](crate::AsyncParquetWriter) and recycle back into its
//! [`ColumnEncoder`](crate::ColumnEncoder).

use par1_format::errors::{ParquetError, Result};
use par1_format::file::ColumnCloseResult;
use par1_ir::buffer::SharedBuffer;

use super::store::{ChunkParts, Span};

/// A slice of an [`EncodedChunk`], keeping zero-copy [`SharedBuffer`] ownership
/// for referred uncompressed pages so async sinks avoid extra copies while
/// callers still recycle the chunk.
pub(crate) enum ChunkSlice<'a> {
    Borrowed(&'a [u8]),
    Shared(&'a SharedBuffer),
}

/// An encoded column chunk produced by
/// [`ColumnEncoder::finish_chunk`](crate::ColumnEncoder::finish_chunk).
///
/// The dictionary page is only complete once the chunk ends, so it is kept
/// apart from the data pages, and the two are written in file order when the
/// chunk is appended.
///
/// [`ParquetWriter::write_row_group`](crate::ParquetWriter::write_row_group) or
/// [`RowGroupWriter::append`](crate::RowGroupWriter::append) appends a
/// chunk. Another file writer appends it from [`Self::slices`], the chunk
/// bytes, and [`Self::take_close`], the close result whose offsets are
/// relative to the start of those bytes.
///
/// In an uncompressed chunk, the values of a large `PLAIN` page without
/// nulls can be a slice of the input array rather than a copy. The chunk
/// then keeps that array's buffer alive until it is dropped or handed back
/// with [`ColumnEncoder::recycle`](crate::ColumnEncoder::recycle).
pub struct EncodedChunk {
    /// The dictionary page with its header in `dictionary_range`, or empty.
    dictionary: Vec<u8>,
    dictionary_range: std::ops::Range<usize>,
    /// The data pages.
    pages: ChunkParts,
    close: Option<ColumnCloseResult>,
}

impl std::fmt::Debug for EncodedChunk {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EncodedChunk")
            .field("dictionary_len", &self.dictionary_range.len())
            .field("len", &self.slices().map(<[u8]>::len).sum::<usize>())
            .field("appended", &self.close.is_none())
            .finish_non_exhaustive()
    }
}

impl EncodedChunk {
    /// `close` has chunk offsets of `dictionary[dictionary_range]` followed by
    /// the spans of `pages`.
    pub(crate) fn new(
        (dictionary, dictionary_range): (Vec<u8>, std::ops::Range<usize>),
        pages: ChunkParts,
        close: ColumnCloseResult,
    ) -> Self {
        debug_assert!(
            dictionary_range.start <= dictionary_range.end
                && dictionary_range.end <= dictionary.len()
        );

        Self {
            dictionary,
            dictionary_range,
            pages,
            close: Some(close),
        }
    }

    /// The metadata, statistics and page indexes of this chunk, or `None` once
    /// it has been appended.
    pub fn close_result(&self) -> Option<&ColumnCloseResult> {
        self.close.as_ref()
    }

    /// The chunk bytes in file order: the dictionary page, if any, then runs
    /// of data pages. Their concatenation is the chunk, which the offsets of
    /// the close result index from 0. The bytes stay after the close result
    /// was taken, until the chunk is handed back with
    /// [`ColumnEncoder::recycle`](crate::ColumnEncoder::recycle).
    pub fn slices(&self) -> impl Iterator<Item = &[u8]> {
        let dictionary =
            Some(&self.dictionary[self.dictionary_range.clone()]).filter(|d| !d.is_empty());
        let pages = &self.pages;
        dictionary
            .into_iter()
            .chain(pages.spans.iter().map(|s| pages.span(s)))
    }

    /// Takes the close result to append the chunk, or returns an error if it
    /// was taken already, which marks the chunk appended: an appended chunk
    /// cannot be appended again.
    pub fn take_close(&mut self) -> Result<ColumnCloseResult> {
        self.close
            .take()
            .ok_or_else(|| ParquetError::General("column chunk already appended".to_string()))
    }

    /// The dictionary page buffer and the data pages.
    pub(crate) fn into_parts(self) -> (Vec<u8>, ChunkParts) {
        (self.dictionary, self.pages)
    }

    /// Chunk segments in file order, exposing referred [`SharedBuffer`]s directly
    /// so async writers can convert them to [`bytes::Bytes`] without copying.
    pub(crate) fn async_slices(&self) -> impl Iterator<Item = ChunkSlice<'_>> {
        let dictionary = Some(&self.dictionary[self.dictionary_range.clone()])
            .filter(|d| !d.is_empty())
            .map(ChunkSlice::Borrowed);
        let pages = &self.pages;
        dictionary
            .into_iter()
            .chain(pages.spans.iter().map(|s| match *s {
                Span::Stored {
                    segment,
                    start,
                    end,
                } => ChunkSlice::Borrowed(&pages.segments[segment][start..end]),
                Span::Referred(i) => ChunkSlice::Shared(&pages.referred[i]),
            }))
    }
}
