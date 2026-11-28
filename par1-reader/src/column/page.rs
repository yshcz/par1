//! The pages of a column chunk: their headers, in order, and their bodies,
//! checksummed and decompressed on demand.

use std::ops::Range;

use arrow_buffer::Buffer;
use bytes::Bytes;
use par1_compress::Decompressor;
use par1_format::errors::{ParquetError, Result};
use par1_format::page_header::{EncodingCode, PageHeaderOptions, PageKind, read_page_header};

/// The type of a page and the fields of its page-specific header that the
/// decoder uses.
#[derive(Debug, Clone, Copy)]
pub(super) enum Kind {
    /// A dictionary page of `num_values` entries.
    Dictionary {
        num_values: u32,
        encoding: EncodingCode,
    },
    /// A Data Page v1: the levels are inside the (compressed) body.
    V1 {
        num_values: u32,
        encoding: EncodingCode,
        def_level_encoding: EncodingCode,
    },
    /// A Data Page v2: the levels come first, never compressed.
    V2 {
        num_values: u32,
        encoding: EncodingCode,
        rep_levels_len: usize,
        def_levels_len: usize,
        is_compressed: bool,
    },
}

/// A page header, owned: where the page is in the chunk and what it holds.
#[derive(Debug, Clone)]
pub(super) struct PageInfo {
    /// The position of the header in the chunk.
    pub(super) header_at: usize,
    /// The body in the chunk, within its bytes.
    pub(super) body: Range<usize>,
    /// The claimed size of the body after decompression.
    pub(super) uncompressed_size: usize,
    pub(super) crc: Option<u32>,
    pub(super) kind: Kind,
}

impl PageInfo {
    /// The number of values (levels) of a data page, the entries of a
    /// dictionary page.
    pub(super) fn num_values(&self) -> u32 {
        match self.kind {
            Kind::Dictionary { num_values, .. }
            | Kind::V1 { num_values, .. }
            | Kind::V2 { num_values, .. } => num_values,
        }
    }
}

/// The pages of one column chunk, read from the bytes of the whole chunk.
///
/// Every header is a claim, checked here before anything acts on it:
/// - a body must lie within the chunk;
/// - the data pages hold at most the values the footer gives the chunk, and
///   [`Self::next`] ends once they hold that many; a chunk whose bytes end
///   first is an error;
/// - at most one dictionary page, before every data page;
/// - a Data Page v2 of a flat column has as many rows as values;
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
    /// The decompression buffer, reused across pages.
    spare: Vec<u8>,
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
            spare: Vec::new(),
            last: None,
        }
    }

    /// The header of the next dictionary or data page, or `None` once the
    /// data pages hold every value of the chunk.
    pub(super) fn next(&mut self) -> Result<Option<PageInfo>> {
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

            let kind = match header.kind {
                PageKind::IndexPage | PageKind::Unknown(_) => continue,
                PageKind::DictionaryPage(d) => {
                    if self.data_seen || self.dictionary_seen {
                        return Err(general(format!(
                            "dictionary page at {} after the first page of the column chunk",
                            self.offset(header_at)
                        )));
                    }
                    self.dictionary_seen = true;
                    Kind::Dictionary {
                        num_values: d.num_values,
                        encoding: d.encoding,
                    }
                }
                PageKind::DataPage(d) => {
                    self.claim(header_at, d.num_values)?;
                    Kind::V1 {
                        num_values: d.num_values,
                        encoding: d.encoding,
                        def_level_encoding: d.def_level_encoding,
                    }
                }
                PageKind::DataPageV2(d) => {
                    if d.num_rows != d.num_values {
                        return Err(general(format!(
                            "data page v2 at {} of a flat column has {} rows and {} values",
                            self.offset(header_at),
                            d.num_rows,
                            d.num_values
                        )));
                    }
                    self.claim(header_at, d.num_values)?;
                    Kind::V2 {
                        num_values: d.num_values,
                        encoding: d.encoding,
                        rep_levels_len: d.rep_levels_byte_len as usize,
                        def_levels_len: d.def_levels_byte_len as usize,
                        is_compressed: d.is_compressed,
                    }
                }
            };

            return Ok(Some(PageInfo {
                header_at,
                body: start..end,
                uncompressed_size: header.uncompressed_size,
                crc: header.crc,
                kind,
            }));
        }
    }

    /// Counts the `num_values` of a data page against the chunk's.
    fn claim(&mut self, header_at: usize, num_values: u32) -> Result<()> {
        self.data_seen = true;
        self.values_left = self
            .values_left
            .checked_sub(u64::from(num_values))
            .ok_or_else(|| {
                general(format!(
                    "data page at {} holds {num_values} values, more than the {} the column chunk has left",
                    self.offset(header_at),
                    self.values_left
                ))
            })?;
        Ok(())
    }

    fn offset(&self, at: usize) -> u64 {
        self.file_offset.saturating_add(at as u64)
    }

    /// The body of the page `info` (read by [`Self::next`]), its checksum
    /// verified if that is asked for and the page has one, decompressed.
    ///
    /// The body of a Data Page v2 keeps its levels in front of its values,
    /// as in the file. An uncompressed body is a slice of the chunk, not a
    /// copy.
    pub(super) fn body(&mut self, info: &PageInfo) -> Result<Buffer> {
        let raw = self
            .chunk
            .get(info.body.clone())
            .ok_or_else(|| general("page body out of the column chunk".to_string()))?;

        if self.verify_checksums
            && let Some(expected) = info.crc
        {
            let actual = crc32fast::hash(raw);
            if actual != expected {
                return Err(ParquetError::ChecksumMismatch {
                    offset: self.offset(info.header_at),
                    expected,
                    actual,
                });
            }
        }

        let (compressed, levels) = match info.kind {
            Kind::V2 {
                is_compressed,
                rep_levels_len,
                def_levels_len,
                ..
            } => (is_compressed, rep_levels_len.saturating_add(def_levels_len)),
            _ => (true, 0),
        };

        let Some(decompressor) = self.decompressor.as_mut().filter(|_| compressed) else {
            return Ok(Buffer::from(self.chunk.slice(info.body.clone())));
        };

        if info.uncompressed_size > self.max_page_size {
            return Err(general(format!(
                "page at {} claims {} bytes uncompressed, more than the bound of {} for its column chunk",
                self.file_offset.saturating_add(info.header_at as u64),
                info.uncompressed_size,
                self.max_page_size
            )));
        }

        let (Some((level_bytes, values)), Some(values_len)) = (
            raw.split_at_checked(levels),
            info.uncompressed_size.checked_sub(levels),
        ) else {
            return Err(general(format!(
                "levels of {levels} bytes exceed a page of {} bytes",
                raw.len()
            )));
        };

        let mut out = match self.last.take().map(Buffer::into_vec::<u8>) {
            Some(Ok(v)) => v,
            _ => std::mem::take(&mut self.spare),
        };
        out.clear();
        out.extend_from_slice(level_bytes);
        if let Err(e) = decompressor.decompress(values, values_len, &mut out) {
            self.spare = out;
            return Err(e);
        }

        let buffer = Buffer::from_vec(out);
        self.last = Some(buffer.clone());
        Ok(buffer)
    }
}
