//! The pages of a column chunk: their headers, in order, and their bodies,
//! checksummed and decompressed on demand.

use std::ops::Range;

use arrow_buffer::Buffer;
use bytes::Bytes;
use par1_compress::Decompressor;
use par1_format::errors::{ParquetError, Result};
use par1_format::page_header::{EncodingCode, PageHeaderOptions, PageKind, read_page_header};

/// Where the body of a page is in the chunk and how it is stored: what
/// [`Pages::body`] needs.
#[derive(Debug, Clone)]
pub(super) struct Body {
    /// The position of the header in the chunk.
    header_at: usize,
    /// The body in the chunk, within its bytes.
    range: Range<usize>,
    /// The claimed size of the body after decompression.
    uncompressed_size: usize,
    crc: Option<u32>,
    /// Whether the chunk's codec applies (not to a Data Page v2 stored
    /// uncompressed).
    compressed: bool,
    /// The bytes in front of the values that are never compressed: the
    /// levels of a Data Page v2.
    levels: usize,
}

/// A dictionary page.
#[derive(Debug, Clone)]
pub(super) struct DictionaryHeader {
    pub(super) body: Body,
    /// The entries of the dictionary.
    pub(super) num_values: u32,
    pub(super) encoding: EncodingCode,
}

/// The kind of a data page and the fields of its header that only it has.
#[derive(Debug, Clone, Copy)]
pub(super) enum DataKind {
    /// A Data Page v1: the levels are inside the (compressed) body.
    V1 {
        /// The levels of the page, as its header gives them.
        num_values: u32,
        def_level_encoding: EncodingCode,
        rep_level_encoding: EncodingCode,
    },
    /// A Data Page v2: the levels come first, never compressed.
    V2 {
        rep_levels_len: usize,
        def_levels_len: usize,
        /// The rows of the page, as its header gives them: a page of a
        /// column with repetition starts at a row and ends at its end.
        num_rows: u32,
    },
}

/// A data page.
#[derive(Debug, Clone)]
pub(super) struct DataHeader {
    pub(super) body: Body,
    /// The levels of the page that the chunk reads (its rows, for a flat
    /// column): those of its header, but no more than the footer gives the
    /// chunk once the pages before it are counted.
    pub(super) rows: usize,
    /// The encoding of the values.
    pub(super) encoding: EncodingCode,
    pub(super) kind: DataKind,
}

/// A page that the reader decodes.
#[derive(Debug, Clone)]
pub(super) enum Page {
    Dictionary(DictionaryHeader),
    Data(DataHeader),
}

/// The pages of one column chunk, read from the bytes of the whole chunk.
///
/// Every header is a claim, checked here before anything acts on it:
/// - a body must lie within the chunk;
/// - the data pages are read up to the values the footer gives the chunk,
///   and [`Self::next`] ends once they hold that many: values past them, in
///   the last page read or in pages after it, are ignored (as parquet-cpp
///   does); a chunk whose bytes end first is an error;
/// - at most one dictionary page, before every data page;
/// - a page is decompressed only up to the bound of [`Self::new`].
///
/// Each call to [`Self::next`] consumes at least one byte of the chunk, so a
/// chunk cannot make the reader loop in place. Index pages and page types
/// this crate does not know are skipped.
pub(super) struct Pages {
    chunk: Bytes,
    /// The position of the next header.
    pos: usize,
    /// The file offset of the chunk, for errors.
    file_offset: u64,
    decompressor: Option<Decompressor>,
    verify_checksums: bool,
    max_page_size: usize,
    /// The values the footer gives the chunk that no data page has claimed.
    values_left: u64,
    data_seen: bool,
    dictionary_seen: bool,
    /// The body last decompressed, taken back as the next buffer once no
    /// array or page holds it any more.
    last: Option<Buffer>,
}

impl std::fmt::Debug for Pages {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Pages")
            .field("len", &self.chunk.len())
            .field("pos", &self.pos)
            .field("values_left", &self.values_left)
            .finish_non_exhaustive()
    }
}

fn general(message: String) -> ParquetError {
    ParquetError::General(message)
}

impl Pages {
    /// The pages of `chunk`, the bytes of a column chunk from its first page
    /// on, at `file_offset` in the file, holding `num_values` values.
    /// Bodies are decompressed by `decompressor` to at most `max_page_size`
    /// bytes.
    pub(super) fn new(
        chunk: Bytes,
        file_offset: u64,
        num_values: u64,
        decompressor: Option<Decompressor>,
        max_page_size: usize,
        verify_checksums: bool,
    ) -> Self {
        Self {
            chunk,
            pos: 0,
            file_offset,
            decompressor,
            verify_checksums,
            max_page_size,
            values_left: num_values,
            data_seen: false,
            dictionary_seen: false,
            last: None,
        }
    }

    /// The header of the next dictionary or data page, or `None` once the
    /// data pages hold every value of the chunk.
    pub(super) fn next(&mut self) -> Result<Option<Page>> {
        loop {
            if self.values_left == 0 {
                return Ok(None);
            }

            let chunk = self.chunk.clone();
            let rest = chunk.get(self.pos..).unwrap_or_default();
            if rest.is_empty() {
                return Err(ParquetError::EOF(format!(
                    "column chunk of {} bytes ends with {} of its values in no page",
                    self.chunk.len(),
                    self.values_left
                )));
            }

            let (header, header_len) = read_page_header(rest, &PageHeaderOptions::new())?;
            let header_at = self.pos;
            // `read_page_header` consumed `header_len <= rest.len()` bytes
            let start = self.pos + header_len;
            let end = start
                .checked_add(header.compressed_size)
                .filter(|&end| end <= self.chunk.len())
                .ok_or_else(|| {
                    ParquetError::EOF(format!(
                        "page at {} of {} bytes overruns the column chunk of {} bytes",
                        self.offset(header_at),
                        header.compressed_size,
                        self.chunk.len()
                    ))
                })?;
            self.pos = end;

            let body = |compressed, levels| Body {
                header_at,
                range: start..end,
                uncompressed_size: header.uncompressed_size,
                crc: header.crc,
                compressed,
                levels,
            };
            let page = match header.kind {
                PageKind::IndexPage | PageKind::Unknown(_) => continue,
                PageKind::DictionaryPage(d) => {
                    if self.data_seen || self.dictionary_seen {
                        return Err(general(format!(
                            "dictionary page at {} after the first page of the column chunk",
                            self.offset(header_at)
                        )));
                    }
                    self.dictionary_seen = true;
                    Page::Dictionary(DictionaryHeader {
                        body: body(true, 0),
                        num_values: d.num_values,
                        encoding: d.encoding,
                    })
                }
                PageKind::DataPage(d) => Page::Data(DataHeader {
                    body: body(true, 0),
                    rows: self.claim(d.num_values),
                    encoding: d.encoding,
                    kind: DataKind::V1 {
                        num_values: d.num_values,
                        def_level_encoding: d.def_level_encoding,
                        rep_level_encoding: d.rep_level_encoding,
                    },
                }),
                PageKind::DataPageV2(d) => {
                    let rep_levels_len = d.rep_levels_byte_len as usize;
                    let def_levels_len = d.def_levels_byte_len as usize;
                    Page::Data(DataHeader {
                        body: body(
                            d.is_compressed,
                            rep_levels_len.saturating_add(def_levels_len),
                        ),
                        rows: self.claim(d.num_values),
                        encoding: d.encoding,
                        kind: DataKind::V2 {
                            rep_levels_len,
                            def_levels_len,
                            num_rows: d.num_rows,
                        },
                    })
                }
            };
            return Ok(Some(page));
        }
    }

    /// Counts the `num_values` of a data page against the chunk's, and
    /// returns those the chunk reads: no more than it has left.
    fn claim(&mut self, num_values: u32) -> usize {
        self.data_seen = true;
        let rows = u64::from(num_values).min(self.values_left);
        self.values_left -= rows;
        // At most `num_values`, a `u32`
        rows as usize
    }

    fn offset(&self, at: usize) -> u64 {
        self.file_offset.saturating_add(at as u64)
    }

    /// Whether [`Self::body`] decompresses `body` into a buffer of its own,
    /// rather than slicing the chunk.
    pub(super) fn decompresses(&self, body: &Body) -> bool {
        self.decompressor.is_some() && body.compressed
    }

    /// The body of the page `body` (read by [`Self::next`]), its checksum
    /// verified if that is asked for and the page has one, decompressed.
    ///
    /// The body of a Data Page v2 keeps its levels in front of its values,
    /// as in the file. An uncompressed body is a slice of the chunk, not a
    /// copy.
    pub(super) fn body(&mut self, body: &Body) -> Result<Buffer> {
        let raw = self
            .chunk
            .get(body.range.clone())
            .ok_or_else(|| general("page body out of the column chunk".to_string()))?;

        if self.verify_checksums
            && let Some(expected) = body.crc
        {
            let actual = crc32fast::hash(raw);
            if actual != expected {
                return Err(ParquetError::ChecksumMismatch {
                    offset: self.offset(body.header_at),
                    expected,
                    actual,
                });
            }
        }

        let Some(decompressor) = self.decompressor.as_mut().filter(|_| body.compressed) else {
            return Ok(Buffer::from(self.chunk.slice(body.range.clone())));
        };

        if body.uncompressed_size > self.max_page_size {
            return Err(general(format!(
                "page at {} claims {} bytes uncompressed, more than the limit of {} bytes a page may take",
                self.file_offset.saturating_add(body.header_at as u64),
                body.uncompressed_size,
                self.max_page_size
            )));
        }

        let levels = body.levels;
        let (Some((level_bytes, values)), Some(values_len)) = (
            raw.split_at_checked(levels),
            body.uncompressed_size.checked_sub(levels),
        ) else {
            return Err(general(format!(
                "levels of {levels} bytes exceed a page of {} bytes",
                raw.len()
            )));
        };

        let mut out = match self.last.take().map(Buffer::into_vec::<u8>) {
            Some(Ok(v)) => v,
            _ => Vec::new(),
        };
        out.clear();
        out.extend_from_slice(level_bytes);
        decompressor.decompress(values, values_len, &mut out)?;

        let buffer = Buffer::from_vec(out);
        self.last = Some(buffer.clone());
        Ok(buffer)
    }
}
