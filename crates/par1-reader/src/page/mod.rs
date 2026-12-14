//! Column-chunk page cursor, lazy decompression, and page-buffer pooling.
//!
//! [`Pages`] walks a column chunk from either a contiguous byte slice or a
//! sparse queue of [`SparsePage`]s selected via `OffsetIndex`. Headers are
//! parsed first (`DataHeader`), deferring CRC32 checks and decompression until
//! the caller decides what to do with the page:
//!
//! - **Skip** an entire page without touching or decompressing its body (e.g.
//!   zero-selected windows or zero-match dictionaries).
//! - **Stream** incrementally via [`DecompressingPage`] when only a prefix of
//!   a compressed page is needed, dropping early to avoid decompressing the
//!   dead tail.
//! - **Materialize** into a pooled, 64-byte-aligned [`PageBuffer`] (`pool`)
//!   that can be shared zero-copy with decoded Arrow view/primitive buffers.

mod decompressing;
mod pool;
#[cfg(test)]
mod tests;

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};

use bytes::Bytes;
use par1_compress::Decompressor;
use par1_format::errors::{ParquetError, Result};
use par1_format::page_header::{
    EncodingCode, PageHeader, PageHeaderOptions, PageKind, decode_page_header,
};
use par1_format::types::CompressionCodec;

use crate::metadata::validate::ValidatedOffsetIndex;

pub(crate) use decompressing::DecompressingPage;
use pool::LocalPageCache;
pub(crate) use pool::PagePool;
#[cfg(test)]
use pool::StableSlice;
pub(crate) use pool::{AlignedBuf, PageBuffer, PinnedPage, PinnedSlice, pooled_bytes};

/// Row-group-scoped cache of verified, fully decompressed [`PageBuffer`]s
/// shared only by physical leaves that appear in both a `FilterOnly` column
/// (such as a decoupled `Struct`-leaf filter) and an `OutputOnly` nested
/// column within the same row group.
#[derive(Debug, Default)]
pub(crate) struct SharedPageCache {
    pages: Mutex<HashMap<(usize, u64), PageBuffer>>,
}

impl SharedPageCache {
    #[inline]
    pub(crate) fn get(&self, leaf: usize, file_offset: u64) -> Option<PageBuffer> {
        self.pages
            .lock()
            .expect("SharedPageCache mutex poisoned")
            .get(&(leaf, file_offset))
            .cloned()
    }

    #[inline]
    pub(crate) fn contains(&self, leaf: usize, file_offset: u64) -> bool {
        self.pages
            .lock()
            .expect("SharedPageCache mutex poisoned")
            .contains_key(&(leaf, file_offset))
    }

    #[inline]
    pub(crate) fn insert(&self, leaf: usize, file_offset: u64, buffer: PageBuffer) {
        self.pages
            .lock()
            .expect("SharedPageCache mutex poisoned")
            .entry((leaf, file_offset))
            .or_insert(buffer);
    }

    /// Releases all cached page buffers back to their owning [`PagePool`].
    pub(crate) fn clear(&self) {
        self.pages
            .lock()
            .expect("SharedPageCache mutex poisoned")
            .clear();
    }
}

/// Page-level counters accumulated by [`Pages`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct PageMetrics {
    /// Pages decompressed via [`Decompressor`] (uncompressed pages excluded).
    pub(crate) pages_decompressed: u64,
    /// Data pages completely skipped without reading or decompressing their body.
    pub(crate) pages_skipped: u64,
}

impl PageMetrics {
    pub(crate) fn add(&mut self, other: Self) {
        self.pages_decompressed = self
            .pages_decompressed
            .saturating_add(other.pages_decompressed);
        self.pages_skipped = self.pages_skipped.saturating_add(other.pages_skipped);
    }
}

/// `OffsetIndex` coordinates attached to a sparse data page's [`DataHeader`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PageLocationMeta {
    /// Original ordinal of the data page in the column chunk's `OffsetIndex`.
    pub(crate) page_ordinal: u32,
    /// Row-group-local top-level starting row index (not a level count).
    pub(crate) first_row_index: u64,
    /// Number of top-level rows in this page.
    pub(crate) row_count: u64,
}

/// One selected data page fed into [`PageSource::Sparse`] for incremental
/// window decoding without holding the full column chunk.
#[derive(Debug, Clone)]
pub(crate) struct SparsePage {
    /// Original ordinal of this page in the column chunk's `OffsetIndex`.
    pub(crate) page_ordinal: u32,
    /// File offset of the page header, for error reporting (e.g. CRC mismatch).
    pub(crate) file_offset: u64,
    /// Row-group-local top-level starting row index (not a level count).
    pub(crate) first_row_index: u64,
    /// Number of top-level rows in this page.
    pub(crate) row_count: u64,
    /// Local bytes of this page (header followed by body).
    pub(crate) bytes: Bytes,
}

/// Where the body of a page is stored and how to verify and decompress it:
/// what [`Pages::body`] needs.
#[derive(Debug, Clone)]
pub(crate) struct Body {
    /// The backing slice holding the raw (possibly compressed) page body.
    bytes: Bytes,
    /// The file offset of the page header, for error reporting.
    file_offset: u64,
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

impl Body {
    #[inline]
    pub(crate) fn uncompressed_size(&self) -> usize {
        self.uncompressed_size
    }

    #[inline]
    pub(crate) fn raw_bytes_owned(&self) -> Bytes {
        self.bytes.clone()
    }
}

/// A dictionary page.
#[derive(Debug, Clone)]
pub(crate) struct DictionaryHeader {
    pub(crate) body: Body,
    /// The entries of the dictionary.
    pub(crate) num_values: u32,
    pub(crate) encoding: EncodingCode,
}

/// The kind of a data page and the fields of its header that only it has.
#[derive(Debug, Clone, Copy)]
pub(crate) enum DataKind {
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
        /// The values (levels) of the page, as its header gives them.
        num_values: u32,
        /// The rows of the page, as its header gives them: a page of a
        /// column with repetition starts at a row and ends at its end.
        num_rows: u32,
        /// The nulls of the page, as its header gives them (`None` when
        /// negative/unknown on the wire).
        num_nulls: Option<u32>,
    },
}

/// A data page.
#[derive(Debug, Clone)]
pub(crate) struct DataHeader {
    pub(crate) body: Body,
    /// The levels of the page that the chunk reads (its rows, for a flat
    /// column): for contiguous full-chunk reads, clamped by `values_left` from
    /// the footer; for sparse reads, the page header's `num_values`.
    pub(crate) rows: usize,
    /// The encoding of the values.
    pub(crate) encoding: EncodingCode,
    pub(crate) kind: DataKind,
    /// `OffsetIndex` coordinates for sparse pages; `None` for contiguous scans.
    pub(crate) location: Option<PageLocationMeta>,
}

/// A page that the reader decodes.
#[derive(Debug, Clone)]
pub(crate) enum Page {
    Dictionary(DictionaryHeader),
    Data(DataHeader),
}

/// Backing source for [`Pages`], separating termination condition, byte
/// slicing, and dictionary prefix scanning across full-chunk and sparse-page
/// reads.
enum PageSource {
    /// Full column chunk scanned linearly from `pos = 0`; terminates when
    /// `values_left` (the footer's level count) reaches 0.
    Contiguous {
        chunk: Bytes,
        pos: usize,
        file_offset: u64,
        values_left: u64,
    },
    /// Selected dictionary prefix (if any) plus queued [`SparsePage`]s;
    /// terminates when `pages` empties and supports incremental pushes across
    /// windows without recreating [`Pages`].
    Sparse {
        /// `(bytes, pos, file_offset)` of the unscanned dictionary prefix.
        dict_prefix: Option<(Bytes, usize, u64)>,
        pages: VecDeque<SparsePage>,
    },
}

/// The pages of one column chunk, backed by a [`PageSource`].
///
/// Every header is a claim, checked here before anything acts on it:
/// - a body must lie within its backing slice;
/// - contiguous reads stop once `values_left` reaches 0 (ignoring trailing
///   values and erroring if bytes end first); sparse reads stop when their
///   queued pages are exhausted without using `values_left`;
/// - at most one dictionary page, before every data page;
/// - a page is decompressed only up to `max_page_size` and the codec's
///   expansion check.
///
/// Pages omitted from a sparse source are never parsed, decompressed, or
/// checksummed.
pub(crate) struct Pages {
    source: PageSource,
    codec: CompressionCodec,
    verify_checksums: bool,
    max_page_size: usize,
    data_seen: bool,
    dictionary_seen: bool,
    /// Whether the codec applies to every Data Page v2, whatever its
    /// `is_compressed` says (see [`Self::with_v2_always_compressed`]).
    v2_always_compressed: bool,
    /// Recycling pool for decompressed page buffers (shared across the reader
    /// when configured via [`Self::with_page_pool`], or lazily created on
    /// first decompression when none is configured).
    pool: Option<Arc<PagePool>>,
    /// Unsynchronized per-column LIFO cache of 64-byte-aligned buffers backed
    /// by `pool` (flushed back to `pool` on drop).
    local_cache: LocalPageCache,
    /// Optional row-group-scoped cache shared between a decoupled `FilterOnly`
    /// leaf and its enclosing `OutputOnly` nested leaf (`None` for all other
    /// leaves).
    shared_pages: Option<(Arc<SharedPageCache>, usize)>,
    /// Optional validated `OffsetIndex` attached to a contiguous chunk so
    /// whole-page row bounds are known without decoding skipped V1 pages.
    offset_index: Option<ValidatedOffsetIndex>,
    /// Next expected data page ordinal in `offset_index` for contiguous reads.
    data_page_ordinal: usize,
    /// Pages decompressed via `Decompressor` since the last [`Self::take_metrics`].
    pages_decompressed: u64,
    /// Data pages completely skipped since the last [`Self::take_metrics`].
    pages_skipped: u64,
}

impl Drop for Pages {
    fn drop(&mut self) {
        if let Some(pool) = &self.pool {
            self.local_cache.drain_into(pool);
        }
    }
}

impl std::fmt::Debug for Pages {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut s = f.debug_struct("Pages");
        match &self.source {
            PageSource::Contiguous {
                chunk,
                pos,
                values_left,
                ..
            } => {
                s.field("source", &"Contiguous")
                    .field("len", &chunk.len())
                    .field("pos", pos)
                    .field("values_left", values_left);
            }
            PageSource::Sparse { dict_prefix, pages } => {
                s.field("source", &"Sparse")
                    .field("has_dict_prefix", &dict_prefix.is_some())
                    .field("queued_pages", &pages.len());
            }
        }
        s.field("pages_decompressed", &self.pages_decompressed)
            .field("pages_skipped", &self.pages_skipped)
            .finish_non_exhaustive()
    }
}

fn general(message: String) -> ParquetError {
    ParquetError::general(message)
}

/// Scans `buf[pos..end_limit]` for a dictionary page, skipping `IndexPage`
/// and unknown page types. Returns `Ok(None)` when the prefix is exhausted.
fn next_prefix_dictionary(
    buf: &Bytes,
    pos: &mut usize,
    end_limit: usize,
    base_offset: u64,
    data_seen: bool,
    dictionary_seen: &mut bool,
) -> Result<Option<DictionaryHeader>> {
    while *pos < end_limit {
        let rest = &buf[*pos..end_limit];
        let (header, header_len) = decode_page_header(rest, &PageHeaderOptions::new())?;
        let header_at = *pos;
        let header_offset = base_offset.saturating_add(header_at as u64);
        let start = header_at + header_len;
        let end = start
            .checked_add(header.compressed_size)
            .filter(|&end| end <= end_limit)
            .ok_or_else(|| {
                ParquetError::eof_fmt(format_args!(
                    "page at {header_offset} of {} bytes overruns the dictionary prefix of {end_limit} bytes",
                    header.compressed_size
                ))
            })?;
        *pos = end;

        match header.kind {
            PageKind::IndexPage | PageKind::Unknown(_) => {}
            PageKind::DictionaryPage(d) => {
                if data_seen || *dictionary_seen {
                    return Err(general(format!(
                        "dictionary page at {header_offset} after the first page of the column chunk"
                    )));
                }
                *dictionary_seen = true;
                return Ok(Some(DictionaryHeader {
                    body: Body {
                        bytes: buf.slice(start..end),
                        file_offset: header_offset,
                        uncompressed_size: header.uncompressed_size,
                        crc: header.crc,
                        compressed: true,
                        levels: 0,
                    },
                    num_values: d.num_values,
                    encoding: d.encoding,
                }));
            }
            PageKind::DataPage(_) | PageKind::DataPageV2(_) => {
                return Err(general(format!(
                    "unexpected data page at {header_offset} before the first indexed data page"
                )));
            }
        }
    }
    Ok(None)
}

/// Builds a [`DataHeader`] from a parsed `DataPage` or `DataPageV2` header.
fn data_header_from(
    header: &PageHeader<'_>,
    bytes: Bytes,
    file_offset: u64,
    rows: usize,
    v2_always_compressed: bool,
    location: Option<PageLocationMeta>,
) -> Result<DataHeader> {
    let make_body = |compressed, levels| Body {
        bytes,
        file_offset,
        uncompressed_size: header.uncompressed_size,
        crc: header.crc,
        compressed,
        levels,
    };
    match &header.kind {
        PageKind::DataPage(d) => Ok(DataHeader {
            body: make_body(true, 0),
            rows,
            encoding: d.encoding,
            kind: DataKind::V1 {
                num_values: d.num_values,
                def_level_encoding: d.def_level_encoding,
                rep_level_encoding: d.rep_level_encoding,
            },
            location,
        }),
        PageKind::DataPageV2(d) => {
            let rep_levels_len = d.rep_levels_byte_len as usize;
            let def_levels_len = d.def_levels_byte_len as usize;
            Ok(DataHeader {
                body: make_body(
                    d.is_compressed || v2_always_compressed,
                    rep_levels_len.saturating_add(def_levels_len),
                ),
                rows,
                encoding: d.encoding,
                kind: DataKind::V2 {
                    rep_levels_len,
                    def_levels_len,
                    num_values: d.num_values,
                    num_rows: d.num_rows,
                    num_nulls: d.num_nulls,
                },
                location,
            })
        }
        PageKind::DictionaryPage(_) => Err(general(format!(
            "dictionary page at {file_offset} where a data page was expected"
        ))),
        PageKind::IndexPage | PageKind::Unknown(_) => Err(general(format!(
            "non-data page at {file_offset} where a data page was expected"
        ))),
    }
}

impl Pages {
    /// The pages of `chunk`, the bytes of a column chunk from its first page
    /// on, at `file_offset` in the file, holding `num_values` values.
    /// Validates `codec` eagerly without allocating stateful codec contexts;
    /// bodies are decompressed up to `max_page_size` bytes using decompressors
    /// checked out from the recycling pool.
    pub(crate) fn try_new(
        chunk: Bytes,
        file_offset: u64,
        num_values: u64,
        codec: CompressionCodec,
        max_page_size: usize,
        verify_checksums: bool,
    ) -> Result<Self> {
        Decompressor::check_codec(codec)?;
        Ok(Self::with_source(
            PageSource::Contiguous {
                chunk,
                pos: 0,
                file_offset,
                values_left: num_values,
            },
            codec,
            max_page_size,
            verify_checksums,
        ))
    }

    /// A sparse page source fed with an optional `(dict_prefix_bytes,
    /// file_offset)` and an initial queue of [`SparsePage`]s. Additional
    /// pages may be appended across windows with [`Self::extend_pages`],
    /// preserving [`PagePool`] buffer and decompressor reuse.
    pub(crate) fn try_new_sparse(
        dict_prefix: Option<(Bytes, u64)>,
        pages: VecDeque<SparsePage>,
        codec: CompressionCodec,
        max_page_size: usize,
        verify_checksums: bool,
    ) -> Result<Self> {
        Decompressor::check_codec(codec)?;
        let dict_prefix = dict_prefix
            .filter(|(bytes, _)| !bytes.is_empty())
            .map(|(bytes, file_offset)| (bytes, 0, file_offset));
        Ok(Self::with_source(
            PageSource::Sparse { dict_prefix, pages },
            codec,
            max_page_size,
            verify_checksums,
        ))
    }

    #[cfg(test)]
    pub(crate) fn new(
        chunk: Bytes,
        file_offset: u64,
        num_values: u64,
        decompressor: Option<Decompressor>,
        max_page_size: usize,
        verify_checksums: bool,
    ) -> Self {
        let codec = decompressor
            .as_ref()
            .map_or(CompressionCodec::UNCOMPRESSED, Decompressor::codec);
        Self::with_source(
            PageSource::Contiguous {
                chunk,
                pos: 0,
                file_offset,
                values_left: num_values,
            },
            codec,
            max_page_size,
            verify_checksums,
        )
    }

    #[cfg(all(test, feature = "snap"))]
    pub(crate) fn new_sparse(
        dict_prefix: Option<(Bytes, u64)>,
        pages: VecDeque<SparsePage>,
        decompressor: Option<Decompressor>,
        max_page_size: usize,
        verify_checksums: bool,
    ) -> Self {
        let codec = decompressor
            .as_ref()
            .map_or(CompressionCodec::UNCOMPRESSED, Decompressor::codec);
        let dict_prefix = dict_prefix
            .filter(|(bytes, _)| !bytes.is_empty())
            .map(|(bytes, file_offset)| (bytes, 0, file_offset));
        Self::with_source(
            PageSource::Sparse { dict_prefix, pages },
            codec,
            max_page_size,
            verify_checksums,
        )
    }

    fn with_source(
        source: PageSource,
        codec: CompressionCodec,
        max_page_size: usize,
        verify_checksums: bool,
    ) -> Self {
        Self {
            source,
            codec,
            verify_checksums,
            max_page_size,
            data_seen: false,
            dictionary_seen: false,
            v2_always_compressed: false,
            pool: None,
            local_cache: LocalPageCache::default(),
            shared_pages: None,
            offset_index: None,
            data_page_ordinal: 0,
            pages_decompressed: 0,
            pages_skipped: 0,
        }
    }

    /// Shares `pool` for recycling decompressed page buffers across chunks.
    pub(crate) fn with_page_pool(mut self, pool: Arc<PagePool>) -> Self {
        self.pool = Some(pool);
        self
    }

    /// Attaches a row-group-scoped [`SharedPageCache`] for physical `leaf`.
    pub(crate) fn with_shared_pages(mut self, cache: Arc<SharedPageCache>, leaf: usize) -> Self {
        self.shared_pages = Some((cache, leaf));
        self
    }

    /// Attaches a validated `OffsetIndex` so contiguous chunks know per-page
    /// row counts for whole-page skipping.
    pub(crate) fn with_offset_index(mut self, offset_index: ValidatedOffsetIndex) -> Self {
        self.offset_index = Some(offset_index);
        self
    }

    /// Returns the configured pool, lazily initializing a column-local pool on
    /// first decompression if none was provided.
    #[inline]
    pub(crate) fn ensure_pool(&mut self) -> &Arc<PagePool> {
        self.pool.get_or_insert_with(PagePool::local)
    }

    /// Whether this source is backed by [`PageSource::Sparse`].
    #[inline]
    pub(crate) fn is_sparse(&self) -> bool {
        matches!(self.source, PageSource::Sparse { .. })
    }

    /// Appends one data page to a [`PageSource::Sparse`] reader, keeping the
    /// reader and its reusable decompression buffer alive across windows.
    #[cfg(all(test, feature = "snap"))]
    pub(crate) fn push_page(&mut self, page: SparsePage) {
        match &mut self.source {
            PageSource::Sparse { pages, .. } => pages.push_back(page),
            PageSource::Contiguous { .. } => panic!("Pages::push_page requires PageSource::Sparse"),
        }
    }

    /// Appends multiple data pages to a [`PageSource::Sparse`] reader.
    pub(crate) fn extend_pages(&mut self, more: impl IntoIterator<Item = SparsePage>) {
        match &mut self.source {
            PageSource::Sparse { pages, .. } => pages.extend(more),
            PageSource::Contiguous { .. } => {
                panic!("Pages::extend_pages requires PageSource::Sparse")
            }
        }
    }

    /// Records that a data page yielded by [`Self::next`] was completely
    /// skipped without reading or decompressing its body.
    #[inline]
    pub(crate) fn record_page_skipped(&mut self) {
        self.pages_skipped = self.pages_skipped.saturating_add(1);
    }

    /// Records `count` data pages completely skipped without reading or
    /// decompressing their bodies.
    #[inline]
    pub(crate) fn record_pages_skipped(&mut self, count: u64) {
        self.pages_skipped = self.pages_skipped.saturating_add(count);
    }

    /// Returns and resets the page counters accumulated since the last call.
    pub(crate) fn take_metrics(&mut self) -> PageMetrics {
        PageMetrics {
            pages_decompressed: std::mem::take(&mut self.pages_decompressed),
            pages_skipped: std::mem::take(&mut self.pages_skipped),
        }
    }

    /// Sets whether every Data Page v2 is decompressed with the chunk's
    /// codec, even one whose header says it is stored uncompressed: for the
    /// files of a writer that marks the pages it compresses as not
    /// compressed, parquet-cpp before Arrow 3.0 (ARROW-10353), which
    /// `WriterVersion::marks_compressed_v2_pages_uncompressed` recognizes
    /// from `created_by`. Both choices are safe on any input: a body that is
    /// not a stream of the codec fails to decompress.
    pub(crate) fn with_v2_always_compressed(mut self, always: bool) -> Self {
        self.v2_always_compressed = always;
        self
    }

    /// Matches a contiguous data page at `header_offset` against the attached
    /// `OffsetIndex` to supply validated per-page row bounds.
    fn match_contiguous_location(
        offset_index: Option<&ValidatedOffsetIndex>,
        ordinal: &mut usize,
        header_offset: u64,
    ) -> Option<PageLocationMeta> {
        let oi = offset_index?;
        let idx = *ordinal;
        let page = oi.pages.get(idx)?;
        if page.offset != header_offset {
            return None;
        }
        *ordinal = idx + 1;
        Some(PageLocationMeta {
            page_ordinal: idx as u32,
            first_row_index: page.first_row_index as u64,
            row_count: page.row_count as u64,
        })
    }

    /// The header of the next dictionary or data page, or `None` once this
    /// source is exhausted.
    pub(crate) fn next(&mut self) -> Result<Option<Page>> {
        match &mut self.source {
            PageSource::Contiguous {
                chunk,
                pos,
                file_offset,
                values_left,
            } => loop {
                if *values_left == 0 {
                    return Ok(None);
                }

                let rest = chunk.get(*pos..).unwrap_or_default();
                if rest.is_empty() {
                    return Err(ParquetError::eof_fmt(format_args!(
                        "column chunk of {} bytes ends with {} of its values in no page",
                        chunk.len(),
                        *values_left
                    )));
                }

                let (header, header_len) = decode_page_header(rest, &PageHeaderOptions::new())?;
                let header_at = *pos;
                let header_offset = file_offset.saturating_add(header_at as u64);
                // `decode_page_header` consumed `header_len <= rest.len()` bytes
                let start = *pos + header_len;
                let end = start
                    .checked_add(header.compressed_size)
                    .filter(|&end| end <= chunk.len())
                    .ok_or_else(|| {
                        ParquetError::eof_fmt(format_args!(
                            "page at {header_offset} of {} bytes overruns the column chunk of {} bytes",
                            header.compressed_size,
                            chunk.len()
                        ))
                    })?;
                *pos = end;

                match &header.kind {
                    PageKind::IndexPage | PageKind::Unknown(_) => {}
                    PageKind::DictionaryPage(d) => {
                        if self.data_seen || self.dictionary_seen {
                            return Err(general(format!(
                                "dictionary page at {header_offset} after the first page of the column chunk"
                            )));
                        }
                        self.dictionary_seen = true;
                        return Ok(Some(Page::Dictionary(DictionaryHeader {
                            body: Body {
                                bytes: chunk.slice(start..end),
                                file_offset: header_offset,
                                uncompressed_size: header.uncompressed_size,
                                crc: header.crc,
                                compressed: true,
                                levels: 0,
                            },
                            num_values: d.num_values,
                            encoding: d.encoding,
                        })));
                    }
                    PageKind::DataPage(d) => {
                        self.data_seen = true;
                        let rows = claim_values(values_left, d.num_values);
                        let location = Self::match_contiguous_location(
                            self.offset_index.as_ref(),
                            &mut self.data_page_ordinal,
                            header_offset,
                        );
                        let data = data_header_from(
                            &header,
                            chunk.slice(start..end),
                            header_offset,
                            rows,
                            self.v2_always_compressed,
                            location,
                        )?;
                        return Ok(Some(Page::Data(data)));
                    }
                    PageKind::DataPageV2(d) => {
                        self.data_seen = true;
                        let rows = claim_values(values_left, d.num_values);
                        let location = Self::match_contiguous_location(
                            self.offset_index.as_ref(),
                            &mut self.data_page_ordinal,
                            header_offset,
                        );
                        let data = data_header_from(
                            &header,
                            chunk.slice(start..end),
                            header_offset,
                            rows,
                            self.v2_always_compressed,
                            location,
                        )?;
                        return Ok(Some(Page::Data(data)));
                    }
                }
            },

            PageSource::Sparse { dict_prefix, pages } => {
                if let Some((buf, pos, base_offset)) = dict_prefix.as_mut() {
                    let end_limit = buf.len();
                    let dict = next_prefix_dictionary(
                        buf,
                        pos,
                        end_limit,
                        *base_offset,
                        self.data_seen,
                        &mut self.dictionary_seen,
                    )?;
                    if *pos >= end_limit {
                        *dict_prefix = None;
                    }
                    if let Some(dict) = dict {
                        return Ok(Some(Page::Dictionary(dict)));
                    }
                }

                let Some(sp) = pages.pop_front() else {
                    return Ok(None);
                };
                let (header, header_len) =
                    decode_page_header(&sp.bytes, &PageHeaderOptions::new())?;
                let body_start = header_len;
                let body_end = body_start
                    .checked_add(header.compressed_size)
                    .filter(|&end| end <= sp.bytes.len())
                    .ok_or_else(|| {
                        ParquetError::eof_fmt(format_args!(
                            "page at {} of {} bytes overruns sparse page buffer of {} bytes",
                            sp.file_offset,
                            header.compressed_size,
                            sp.bytes.len()
                        ))
                    })?;
                let num_values = match &header.kind {
                    PageKind::DataPage(d) => d.num_values as usize,
                    PageKind::DataPageV2(d) => d.num_values as usize,
                    _ => 0,
                };
                let location = Some(PageLocationMeta {
                    page_ordinal: sp.page_ordinal,
                    first_row_index: sp.first_row_index,
                    row_count: sp.row_count,
                });
                let data = data_header_from(
                    &header,
                    sp.bytes.slice(body_start..body_end),
                    sp.file_offset,
                    num_values,
                    self.v2_always_compressed,
                    location,
                )?;
                self.data_seen = true;
                Ok(Some(Page::Data(data)))
            }
        }
    }

    /// Whether [`Self::body`] decompresses `body` into a buffer of its own,
    /// rather than slicing the backing bytes.
    pub(crate) fn decompresses(&self, body: &Body) -> bool {
        self.codec != CompressionCodec::UNCOMPRESSED && body.compressed
    }

    /// Verifies `body`'s CRC-32 checksum when `verify_checksums` is enabled.
    fn verify_crc(&self, body: &Body) -> Result<()> {
        if self.verify_checksums
            && let Some(expected) = body.crc
        {
            let actual = crc32fast::hash(&body.bytes);
            if actual != expected {
                return Err(ParquetError::checksum_mismatch(
                    body.file_offset,
                    expected,
                    actual,
                ));
            }
        }
        Ok(())
    }

    /// Verifies `body`'s CRC-32 checksum and `max_page_size` bound, then splits
    /// any uncompressed Data Page v2 level prefix from its compressed values
    /// payload.
    fn validate_body_and_split_levels<'a>(
        &self,
        body: &'a Body,
    ) -> Result<(&'a [u8], &'a [u8], usize)> {
        self.verify_crc(body)?;
        if body.uncompressed_size > self.max_page_size {
            return Err(general(format!(
                "page at {} claims {} bytes uncompressed, more than the limit of {} bytes a page may take",
                body.file_offset, body.uncompressed_size, self.max_page_size
            )));
        }
        let raw: &[u8] = &body.bytes;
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
        Ok((level_bytes, values, values_len))
    }

    /// Returns the raw (un-decompressed) bytes of a Data Page v2 so
    /// level-only readers can decode its uncompressed definition levels without
    /// decompressing its value payload, while still verifying CRC-32 when
    /// `verify_checksums` is enabled.
    pub(crate) fn v2_raw_body(&self, body: &Body) -> Result<PageBuffer> {
        self.verify_crc(body)?;
        Ok(PageBuffer::borrowed(body.bytes.clone()))
    }

    /// Claimed size of the allocation needed to decompress `body`, or `None`
    /// when opening it borrows the existing input bytes.
    pub(crate) fn decompressed_size(&self, body: &Body) -> Option<usize> {
        self.decompresses(body).then_some(body.uncompressed_size)
    }

    /// Opens a dictionary for filter evaluation without placing its allocation
    /// in the shared recycling pool if evaluation rejects it.
    pub(crate) fn dictionary_eval_body(&mut self, body: &Body) -> Result<PageBuffer> {
        self.body_inner(body, false)
    }

    /// Acquires a 64-byte-aligned buffer of at least `len` bytes from the
    /// unsynchronized local cache, else the shared [`PagePool`], else freshly
    /// allocated.
    #[cfg(test)]
    pub(crate) fn acquire_aligned(&mut self, len: usize) -> Result<AlignedBuf> {
        let max_cap = PagePool::max_fit_capacity(len);
        if let Some(buf) = self.local_cache.acquire_within(len, max_cap) {
            return Ok(buf);
        }
        if let Some(pool) = &self.pool
            && let Some(buf) = pool.acquire_aligned_within(len, max_cap)
        {
            return Ok(buf);
        }
        AlignedBuf::try_with_capacity(PagePool::alloc_capacity(len))
    }

    /// Parks an exclusively owned 64-byte-aligned buffer in the local cache
    /// (overflowing to the shared [`PagePool`]).
    #[cfg(test)]
    #[inline]
    pub(crate) fn release_aligned_local(&mut self, buf: AlignedBuf) {
        let pool = self.pool.get_or_insert_with(PagePool::local);
        self.local_cache.release(buf, pool);
    }

    /// The shared pool decompressed bodies are taken from and returned to, if
    /// configured or initialized.
    pub(crate) fn pool(&self) -> Option<&Arc<PagePool>> {
        self.pool.as_ref()
    }

    /// Hands `buffer`, a decompressed body that nothing references any
    /// more, back to the recycling pool, keeping its initialized length so
    /// a later page of a similar size skips the allocation and zero-fill.
    /// A body still shared, a slice of the input, or one already pooled
    /// (which returns itself on its last drop) is just dropped.
    pub(crate) fn recycle(&self, buffer: PageBuffer) {
        if buffer.pooled || buffer.capacity == 0 || !buffer.bytes.is_unique() {
            return;
        }
        if let Some(pool) = &self.pool {
            // Unique and backed by a `Vec`: taken back without a copy
            let vec: Vec<u8> = buffer.bytes.into();
            pool.release(vec);
        }
    }

    /// The body of the page `body` (read by [`Self::next`]), its checksum
    /// verified if that is asked for and the page has one, decompressed.
    ///
    /// The body of a Data Page v2 keeps its levels in front of its values,
    /// as in the file. An uncompressed body is a slice of the backing bytes,
    /// not a copy, and does not increment `pages_decompressed`.
    pub(crate) fn body(&mut self, body: &Body) -> Result<PageBuffer> {
        self.body_inner(body, true)
    }

    fn body_inner(&mut self, body: &Body, pooled: bool) -> Result<PageBuffer> {
        if !self.decompresses(body) {
            self.verify_crc(body)?;
            return Ok(PageBuffer::borrowed(body.bytes.clone()));
        }

        if let Some((cache, leaf)) = &self.shared_pages
            && let Some(cached) = cache.get(*leaf, body.file_offset)
        {
            return Ok(cached);
        }

        let (level_bytes, values, values_len) = self.validate_body_and_split_levels(body)?;
        let levels = body.levels;
        let len = body.uncompressed_size;
        let codec = self.codec;
        let file_offset = body.file_offset;
        // When sharing across a decoupled filter + nested output leaf, always
        // pool the allocation so the cached `PageBuffer` returns to `PagePool`
        // automatically when the row group finishes.
        let pooled = pooled || self.shared_pages.is_some();
        let Self {
            pool,
            local_cache,
            shared_pages,
            pages_decompressed,
            ..
        } = self;
        let pool = pool.get_or_insert_with(PagePool::local);
        let mut decompressor = pool.checkout_decompressor(codec)?;

        // Before anything is allocated or filled for it, a claim the codec
        // cannot make of the values is an error
        decompressor.check_claim(values, values_len)?;

        if !decompressor.bounds_claims() {
            // A claim the codec does not bound is not allocated upfront: the
            // page grows as the stream fills it.
            let mut out = Vec::new();
            let decompressed = reserve_page(&mut out, levels).and_then(|()| {
                out.extend_from_slice(level_bytes);
                decompressor.decompress_checked(values, values_len, &mut out)
            });
            match decompressed {
                Ok(()) => {
                    let out_len = out.len();
                    let buffer = if pooled {
                        PageBuffer::from_pooled(out, out_len, pool)
                    } else {
                        PageBuffer::from_vec(out)
                    };
                    if let Some((cache, leaf)) = shared_pages {
                        cache.insert(*leaf, file_offset, buffer.clone());
                    }
                    *pages_decompressed = pages_decompressed.saturating_add(1);
                    return Ok(buffer);
                }
                Err(err) => {
                    if pooled && out.capacity() > 0 {
                        pool.release(out);
                    }
                    return Err(err);
                }
            }
        }

        if !pooled {
            let mut out = Vec::new();
            reserve_page(&mut out, len)?;
            out.extend_from_slice(level_bytes);
            let mut values_init = 0usize;
            // SAFETY: `values_init == 0` requires no pre-initialized bytes in
            // `out.spare_capacity_mut()[..values_len]`.
            unsafe {
                decompressor.decompress_checked_partly_init(
                    values,
                    &mut out.spare_capacity_mut()[..values_len],
                    &mut values_init,
                )?;
                debug_assert_eq!(values_init, values_len);
                out.set_len(len);
            }
            *pages_decompressed = pages_decompressed.saturating_add(1);
            return Ok(PageBuffer::from_vec(out));
        }

        let max_cap = PagePool::max_fit_capacity(len);
        let mut buf = if let Some(buf) = local_cache.acquire_within(len, max_cap) {
            buf
        } else if let Some(buf) = pool.acquire_aligned_within(len, max_cap) {
            buf
        } else {
            AlignedBuf::try_with_capacity(PagePool::alloc_capacity(len))?
        };
        buf.write_prefix(level_bytes);
        let mut values_init = buf.init_len().saturating_sub(levels).min(values_len);
        // SAFETY: `buf.init_len() >= levels + values_init`, so the first
        // `values_init` bytes of `spare[levels..len]` are strictly initialized.
        let decompressed = unsafe {
            decompressor.decompress_checked_partly_init(
                values,
                &mut buf.spare_uninit_mut(len)[levels..len],
                &mut values_init,
            )
        };

        match decompressed {
            Ok(()) => {
                let new_init = buf.init_len().max(levels + values_init);
                debug_assert!(new_init >= len);
                // SAFETY: `decompress_checked_partly_init` initialized all
                // `values_len` bytes past `levels`, and `write_prefix`
                // initialized `0..levels`.
                unsafe { buf.set_init_len(new_init) };
                let buffer = PageBuffer::from_pooled_aligned(buf, len, pool);
                if let Some((cache, leaf)) = shared_pages {
                    cache.insert(*leaf, file_offset, buffer.clone());
                }
                *pages_decompressed = pages_decompressed.saturating_add(1);
                Ok(buffer)
            }
            Err(err) => {
                // Reset recycled `init_len` to zero so any wild-copy scratch in
                // a partially initialized buffer is never exposed on reuse.
                // SAFETY: `0 <= buf.capacity()` is trivially initialized.
                unsafe { buf.set_init_len(0) };
                if buf.capacity() > 0 {
                    local_cache.release(buf, pool);
                }
                Err(err)
            }
        }
    }

    /// Total capacity currently held in this source's local cache and recycling
    /// pool, for tests.
    #[cfg(test)]
    pub(crate) fn kept_capacity(&self) -> usize {
        self.local_cache
            .total_bytes()
            .saturating_add(self.pool.as_ref().map_or(0, |pool| pool.total_bytes()))
    }
}

/// Counts `num_values` of a data page against `values_left`, returning how
/// many the chunk reads (no more than it has left).
fn claim_values(values_left: &mut u64, num_values: u32) -> usize {
    let rows = u64::from(num_values).min(*values_left);
    *values_left -= rows;
    // At most `num_values`, a `u32`
    rows as usize
}

/// Reserves exactly `len` more bytes of `out`, for a page.
fn reserve_page(out: &mut Vec<u8>, len: usize) -> Result<()> {
    out.try_reserve_exact(len)
        .map_err(|e| general(format!("cannot allocate a page of {len} bytes: {e}")))
}

/// The level blocks at the front of the body `data` of a Data Page v2,
/// whose header gives them `rep_len` and `def_len` bytes: the repetition
/// levels, the definition levels, and where the values start.
#[inline(always)]
pub(crate) fn v2_levels(
    data: &[u8],
    rep_len: usize,
    def_len: usize,
) -> Result<(&[u8], &[u8], usize)> {
    let end = rep_len.checked_add(def_len);
    // The definition levels first: once they are in `data`, so are the
    // repetition levels before them, and a caller that does not use those
    // checks nothing more
    let levels = end.and_then(|end| {
        let def = data.get(rep_len..end)?;
        Some((data.get(..rep_len)?, def, end))
    });
    levels.ok_or_else(|| {
        ParquetError::eof_fmt(format_args!(
            "levels of {rep_len} and {def_len} bytes overrun a page of {} bytes",
            data.len()
        ))
    })
}
