//! The pages of a column chunk: their headers, in order, and their bodies,
//! checksummed and decompressed on demand.

use std::collections::VecDeque;
use std::ops::Range;
use std::sync::Arc;

use arrow_buffer::Buffer;
use bytes::Bytes;
use par1_compress::Decompressor;
use par1_format::errors::{ParquetError, Result};
use par1_format::metadata::OffsetIndex;
use par1_format::page_header::{
    EncodingCode, PageHeader, PageHeaderOptions, PageKind, read_page_header,
};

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

/// Page-index coordinates attached to a [`DataHeader`] when pages come from
/// an [`OffsetIndex`] (`IndexedContiguous` or `Sparse`).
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
pub(super) struct Body {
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
pub(super) struct DataHeader {
    pub(super) body: Body,
    /// The levels of the page that the chunk reads (its rows, for a flat
    /// column): for contiguous full-chunk reads, clamped by `values_left` from
    /// the footer; for indexed/sparse reads, the page header's `num_values`.
    pub(super) rows: usize,
    /// The encoding of the values.
    pub(super) encoding: EncodingCode,
    pub(super) kind: DataKind,
    /// `OffsetIndex` coordinates when the page comes from an indexed or sparse
    /// source; `None` for unindexed contiguous scans.
    pub(super) location: Option<PageLocationMeta>,
}

/// A page that the reader decodes.
#[derive(Debug, Clone)]
pub(super) enum Page {
    Dictionary(DictionaryHeader),
    Data(DataHeader),
}

/// Backing source for [`Pages`], separating termination condition, byte
/// slicing, and dictionary prefix scanning across full-chunk, indexed-chunk,
/// and sparse-page reads.
enum PageSource {
    /// Full column chunk scanned linearly from `pos = 0`; terminates when
    /// `values_left` (the footer's level count) reaches 0.
    Contiguous {
        chunk: Bytes,
        pos: usize,
        file_offset: u64,
        values_left: u64,
    },
    /// Full column chunk with an [`OffsetIndex`]: scans `dict_prefix` (if
    /// present), then jumps directly to each scheduled page ordinal without
    /// parsing headers of skipped pages; terminates when `schedule` empties.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "wired when page-index pruning lands")
    )]
    IndexedContiguous {
        chunk: Bytes,
        chunk_start: u64,
        offset_index: Arc<OffsetIndex>,
        num_rows: u64,
        schedule: VecDeque<usize>,
        next_ordinal: usize,
        dict_prefix: Option<Range<usize>>,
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
///   values and erroring if bytes end first); indexed and sparse reads stop
///   when their scheduled/queued pages are exhausted without using
///   `values_left`;
/// - at most one dictionary page, before every data page;
/// - a page is decompressed only up to `max_page_size` and the codec's
///   expansion check.
///
/// Skipped pages in indexed or sparse sources are never parsed, decompressed,
/// or checksummed.
pub(super) struct Pages {
    source: PageSource,
    decompressor: Option<Decompressor>,
    verify_checksums: bool,
    max_page_size: usize,
    data_seen: bool,
    dictionary_seen: bool,
    /// Whether the codec applies to every Data Page v2, whatever its
    /// `is_compressed` says (see [`Self::with_v2_always_compressed`]).
    v2_always_compressed: bool,
    /// The body last decompressed, taken back as the next buffer once no
    /// array or page holds it any more.
    last: Option<Buffer>,
    /// Pages decompressed via `Decompressor` since the last [`Self::take_metrics`].
    pages_decompressed: u64,
    /// Data pages completely skipped since the last [`Self::take_metrics`].
    pages_skipped: u64,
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
            PageSource::IndexedContiguous {
                chunk,
                schedule,
                next_ordinal,
                ..
            } => {
                s.field("source", &"IndexedContiguous")
                    .field("len", &chunk.len())
                    .field("scheduled_left", &schedule.len())
                    .field("next_ordinal", next_ordinal);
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
    ParquetError::General(message)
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
        let (header, header_len) = read_page_header(rest, &PageHeaderOptions::new())?;
        let header_at = *pos;
        let header_offset = base_offset.saturating_add(header_at as u64);
        let start = header_at + header_len;
        let end = start
            .checked_add(header.compressed_size)
            .filter(|&end| end <= end_limit)
            .ok_or_else(|| {
                ParquetError::EOF(format!(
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
        Self::with_source(
            PageSource::Contiguous {
                chunk,
                pos: 0,
                file_offset,
                values_left: num_values,
            },
            decompressor,
            max_page_size,
            verify_checksums,
        )
    }

    /// The selected pages of `chunk` (starting at `chunk_start`), jumping
    /// directly via `offset_index` to each ordinal in `selected_pages`.
    ///
    /// `dict_prefix` (if present) is scanned with standard page-header parsing
    /// before the first selected data page so legacy `data_page_offset`
    /// layouts and skipped index/unknown pages remain safe.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors Pages::new plus OffsetIndex schedule parameters"
    )]
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "wired when page-index pruning lands")
    )]
    pub(crate) fn new_indexed_contiguous(
        chunk: Bytes,
        chunk_start: u64,
        offset_index: Arc<OffsetIndex>,
        num_rows: u64,
        selected_pages: Vec<usize>,
        dict_prefix: Option<Range<usize>>,
        decompressor: Option<Decompressor>,
        max_page_size: usize,
        verify_checksums: bool,
    ) -> Self {
        let total_pages = offset_index.page_locations.len();
        let empty = selected_pages.is_empty();
        let mut pages = Self::with_source(
            PageSource::IndexedContiguous {
                chunk,
                chunk_start,
                offset_index,
                num_rows,
                schedule: selected_pages.into(),
                next_ordinal: if empty { total_pages } else { 0 },
                dict_prefix: if empty {
                    None
                } else {
                    dict_prefix.filter(|r| !r.is_empty())
                },
            },
            decompressor,
            max_page_size,
            verify_checksums,
        );
        if empty {
            pages.pages_skipped = total_pages as u64;
        }
        pages
    }

    /// A sparse page source fed with an optional `(dict_prefix_bytes,
    /// file_offset)` and an initial queue of [`SparsePage`]s. Additional
    /// pages may be appended across windows with [`Self::push_page`] and
    /// [`Self::extend_pages`], preserving [`Self::last`] buffer reuse.
    pub(crate) fn new_sparse(
        dict_prefix: Option<(Bytes, u64)>,
        pages: VecDeque<SparsePage>,
        decompressor: Option<Decompressor>,
        max_page_size: usize,
        verify_checksums: bool,
    ) -> Self {
        let dict_prefix = dict_prefix
            .filter(|(bytes, _)| !bytes.is_empty())
            .map(|(bytes, file_offset)| (bytes, 0, file_offset));
        Self::with_source(
            PageSource::Sparse { dict_prefix, pages },
            decompressor,
            max_page_size,
            verify_checksums,
        )
    }

    fn with_source(
        source: PageSource,
        decompressor: Option<Decompressor>,
        max_page_size: usize,
        verify_checksums: bool,
    ) -> Self {
        Self {
            source,
            decompressor,
            verify_checksums,
            max_page_size,
            data_seen: false,
            dictionary_seen: false,
            v2_always_compressed: false,
            last: None,
            pages_decompressed: 0,
            pages_skipped: 0,
        }
    }

    /// Whether this source is backed by [`PageSource::Sparse`].
    #[inline]
    pub(super) fn is_sparse(&self) -> bool {
        matches!(self.source, PageSource::Sparse { .. })
    }

    /// Appends one data page to a [`PageSource::Sparse`] reader, keeping the
    /// reader and its reusable decompression buffer alive across windows.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "used by single-page sparse tests; multi-page uses extend_pages"
        )
    )]
    pub(crate) fn push_page(&mut self, page: SparsePage) {
        match &mut self.source {
            PageSource::Sparse { pages, .. } => pages.push_back(page),
            _ => panic!("Pages::push_page requires PageSource::Sparse"),
        }
    }

    /// Appends multiple data pages to a [`PageSource::Sparse`] reader.
    pub(crate) fn extend_pages(&mut self, more: impl IntoIterator<Item = SparsePage>) {
        match &mut self.source {
            PageSource::Sparse { pages, .. } => pages.extend(more),
            _ => panic!("Pages::extend_pages requires PageSource::Sparse"),
        }
    }

    /// Records that a data page yielded by [`Self::next`] was completely
    /// skipped without reading or decompressing its body.
    #[inline]
    pub(super) fn record_page_skipped(&mut self) {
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
    pub(super) fn with_v2_always_compressed(mut self, always: bool) -> Self {
        self.v2_always_compressed = always;
        self
    }

    /// The header of the next dictionary or data page, or `None` once this
    /// source is exhausted.
    pub(super) fn next(&mut self) -> Result<Option<Page>> {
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
                    return Err(ParquetError::EOF(format!(
                        "column chunk of {} bytes ends with {} of its values in no page",
                        chunk.len(),
                        *values_left
                    )));
                }

                let (header, header_len) = read_page_header(rest, &PageHeaderOptions::new())?;
                let header_at = *pos;
                let header_offset = file_offset.saturating_add(header_at as u64);
                // `read_page_header` consumed `header_len <= rest.len()` bytes
                let start = *pos + header_len;
                let end = start
                    .checked_add(header.compressed_size)
                    .filter(|&end| end <= chunk.len())
                    .ok_or_else(|| {
                        ParquetError::EOF(format!(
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
                        let data = data_header_from(
                            &header,
                            chunk.slice(start..end),
                            header_offset,
                            rows,
                            self.v2_always_compressed,
                            None,
                        )?;
                        return Ok(Some(Page::Data(data)));
                    }
                    PageKind::DataPageV2(d) => {
                        self.data_seen = true;
                        let rows = claim_values(values_left, d.num_values);
                        let data = data_header_from(
                            &header,
                            chunk.slice(start..end),
                            header_offset,
                            rows,
                            self.v2_always_compressed,
                            None,
                        )?;
                        return Ok(Some(Page::Data(data)));
                    }
                }
            },

            PageSource::IndexedContiguous {
                chunk,
                chunk_start,
                offset_index,
                num_rows,
                schedule,
                next_ordinal,
                dict_prefix,
            } => {
                let total_pages = offset_index.page_locations.len();
                if schedule.is_empty() {
                    *dict_prefix = None;
                    if *next_ordinal < total_pages {
                        self.pages_skipped = self
                            .pages_skipped
                            .saturating_add((total_pages - *next_ordinal) as u64);
                        *next_ordinal = total_pages;
                    }
                    return Ok(None);
                }

                if let Some(prefix) = dict_prefix.as_mut() {
                    if prefix.start > prefix.end || prefix.end > chunk.len() {
                        return Err(ParquetError::EOF(format!(
                            "dictionary prefix {:?} overruns the column chunk of {} bytes",
                            prefix,
                            chunk.len()
                        )));
                    }
                    let mut pos = prefix.start;
                    let dict = next_prefix_dictionary(
                        chunk,
                        &mut pos,
                        prefix.end,
                        *chunk_start,
                        self.data_seen,
                        &mut self.dictionary_seen,
                    )?;
                    prefix.start = pos;
                    if prefix.start >= prefix.end {
                        *dict_prefix = None;
                    }
                    if let Some(dict) = dict {
                        return Ok(Some(Page::Dictionary(dict)));
                    }
                }

                let Some(page_ordinal) = schedule.pop_front() else {
                    return Ok(None);
                };
                let loc = offset_index
                    .page_locations
                    .get(page_ordinal)
                    .ok_or_else(|| {
                        general(format!(
                            "page ordinal {page_ordinal} out of bounds for OffsetIndex with {total_pages} pages"
                        ))
                    })?;
                if page_ordinal < *next_ordinal {
                    return Err(general(format!(
                        "indexed page ordinal {page_ordinal} is not strictly ascending (next is {})",
                        *next_ordinal
                    )));
                }

                let loc_offset = u64::try_from(loc.offset)
                    .ok()
                    .filter(|&o| o >= *chunk_start)
                    .ok_or_else(|| {
                        general(format!(
                            "indexed page {page_ordinal} offset {} precedes chunk start {}",
                            loc.offset, *chunk_start
                        ))
                    })?;
                let loc_size = usize::try_from(loc.compressed_page_size)
                    .ok()
                    .filter(|&s| s > 0)
                    .ok_or_else(|| {
                        general(format!(
                            "indexed page {page_ordinal} at {loc_offset} has invalid size {}",
                            loc.compressed_page_size
                        ))
                    })?;
                let local_start = usize::try_from(loc_offset - *chunk_start).map_err(|_| {
                    ParquetError::EOF(format!(
                        "indexed page {page_ordinal} at {loc_offset} overruns column chunk of {} bytes",
                        chunk.len()
                    ))
                })?;
                let local_end = local_start
                    .checked_add(loc_size)
                    .filter(|&end| end <= chunk.len())
                    .ok_or_else(|| {
                        ParquetError::EOF(format!(
                            "indexed page {page_ordinal} at {loc_offset} of {loc_size} bytes overruns column chunk of {} bytes",
                            chunk.len()
                        ))
                    })?;
                let first_row_index = u64::try_from(loc.first_row_index).map_err(|_| {
                    general(format!(
                        "indexed page {page_ordinal} has negative first_row_index {}",
                        loc.first_row_index
                    ))
                })?;
                let next_first_row = offset_index
                    .page_locations
                    .get(page_ordinal + 1)
                    .and_then(|n| u64::try_from(n.first_row_index).ok())
                    .unwrap_or(*num_rows);
                let row_count = next_first_row.saturating_sub(first_row_index);

                let slice = &chunk[local_start..local_end];
                let (header, header_len) = read_page_header(slice, &PageHeaderOptions::new())?;
                let body_start = local_start + header_len;
                let body_end = body_start
                    .checked_add(header.compressed_size)
                    .filter(|&end| end <= local_end)
                    .ok_or_else(|| {
                        ParquetError::EOF(format!(
                            "page at {loc_offset} of {} bytes overruns indexed page of {loc_size} bytes",
                            header.compressed_size
                        ))
                    })?;

                let num_values = match &header.kind {
                    PageKind::DataPage(d) => d.num_values as usize,
                    PageKind::DataPageV2(d) => d.num_values as usize,
                    _ => 0,
                };
                let location = Some(PageLocationMeta {
                    page_ordinal: u32::try_from(page_ordinal).unwrap_or(u32::MAX),
                    first_row_index,
                    row_count,
                });
                let data = data_header_from(
                    &header,
                    chunk.slice(body_start..body_end),
                    loc_offset,
                    num_values,
                    self.v2_always_compressed,
                    location,
                )?;
                let skipped_before = (page_ordinal - *next_ordinal) as u64;
                *next_ordinal = page_ordinal + 1;
                let skipped_after = if schedule.is_empty() && *next_ordinal < total_pages {
                    let trailing = (total_pages - *next_ordinal) as u64;
                    *next_ordinal = total_pages;
                    trailing
                } else {
                    0
                };
                self.pages_skipped = self
                    .pages_skipped
                    .saturating_add(skipped_before)
                    .saturating_add(skipped_after);
                self.data_seen = true;
                Ok(Some(Page::Data(data)))
            }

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
                let (header, header_len) = read_page_header(&sp.bytes, &PageHeaderOptions::new())?;
                let body_start = header_len;
                let body_end = body_start
                    .checked_add(header.compressed_size)
                    .filter(|&end| end <= sp.bytes.len())
                    .ok_or_else(|| {
                        ParquetError::EOF(format!(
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
    pub(super) fn decompresses(&self, body: &Body) -> bool {
        self.decompressor.is_some() && body.compressed
    }

    /// Returns the raw (un-decompressed) bytes of a Data Page v2 so
    /// level-only readers can decode its uncompressed definition levels without
    /// decompressing its value payload, while still verifying CRC-32 when
    /// `verify_checksums` is enabled.
    pub(super) fn v2_raw_body(&self, body: &Body) -> Result<Buffer> {
        if self.verify_checksums
            && let Some(expected) = body.crc
        {
            let actual = crc32fast::hash(&body.bytes);
            if actual != expected {
                return Err(ParquetError::ChecksumMismatch {
                    offset: body.file_offset,
                    expected,
                    actual,
                });
            }
        }
        Ok(Buffer::from(body.bytes.clone()))
    }

    /// Claimed size of the allocation needed to decompress `body`, or `None`
    /// when opening it borrows the existing input bytes.
    pub(super) fn decompressed_size(&self, body: &Body) -> Option<usize> {
        (self.decompressor.is_some() && body.compressed).then_some(body.uncompressed_size)
    }

    /// Opens a dictionary for filter evaluation without keeping its new
    /// allocation in the decompression scratch slot if evaluation rejects it.
    pub(super) fn dictionary_eval_body(&mut self, body: &Body) -> Result<Buffer> {
        let result = self.body(body);
        if self.decompressed_size(body).is_some() {
            self.last = None;
        }
        result
    }

    /// The body of the page `body` (read by [`Self::next`]), its checksum
    /// verified if that is asked for and the page has one, decompressed.
    ///
    /// The body of a Data Page v2 keeps its levels in front of its values,
    /// as in the file. An uncompressed body is a slice of the backing bytes,
    /// not a copy, and does not increment `pages_decompressed`.
    pub(super) fn body(&mut self, body: &Body) -> Result<Buffer> {
        let raw: &[u8] = &body.bytes;

        if self.verify_checksums
            && let Some(expected) = body.crc
        {
            let actual = crc32fast::hash(raw);
            if actual != expected {
                return Err(ParquetError::ChecksumMismatch {
                    offset: body.file_offset,
                    expected,
                    actual,
                });
            }
        }

        let Some(decompressor) = self.decompressor.as_mut().filter(|_| body.compressed) else {
            return Ok(Buffer::from(body.bytes.clone()));
        };

        if body.uncompressed_size > self.max_page_size {
            return Err(general(format!(
                "page at {} claims {} bytes uncompressed, more than the limit of {} bytes a page may take",
                body.file_offset, body.uncompressed_size, self.max_page_size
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

        // Before anything is allocated or filled for it, a claim the codec
        // cannot make of the values is an error
        decompressor.check_claim(values, values_len)?;

        let len = body.uncompressed_size;
        let mut out = match self.last.take().map(Buffer::into_vec::<u8>) {
            Some(Ok(out)) => out,
            _ => Vec::new(),
        };
        let decompressed = if !decompressor.bounds_claims() {
            // A claim the codec does not bound is not allocated: the page
            // grows as the stream fills it
            out.clear();
            reserve_page(&mut out, levels).and_then(|()| {
                out.extend_from_slice(level_bytes);
                decompressor.decompress_checked(values, values_len, &mut out)
            })
        } else if len <= out.capacity() {
            // The bytes of the last page are initialized: the codec writes
            // over them, and only those past them are zero-filled
            out.resize(len, 0);
            let (front, rest) = out.split_at_mut(levels);
            front.copy_from_slice(level_bytes);
            decompressor.decompress_checked_into(values, rest)
        } else {
            out.clear();
            reserve_page(&mut out, len).and_then(|()| {
                out.extend_from_slice(level_bytes);
                decompressor.decompress_checked(values, values_len, &mut out)
            })
        };

        // Kept for the next page even on an error, which may not end the
        // read
        let buffer = Buffer::from_vec(out);
        self.last = Some(buffer.clone());
        decompressed.map(|()| {
            self.pages_decompressed = self.pages_decompressed.saturating_add(1);
            buffer
        })
    }

    /// The capacity of the buffer the next page decompresses into, for
    /// tests.
    #[cfg(test)]
    pub(super) fn kept_capacity(&self) -> usize {
        self.last.as_ref().map_or(0, Buffer::capacity)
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
pub(super) fn v2_levels(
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
        ParquetError::EOF(format!(
            "levels of {rep_len} and {def_len} bytes overrun a page of {} bytes",
            data.len()
        ))
    })
}

#[cfg(test)]
mod tests {
    use par1_compress::{Compressor, Decompressor};
    use par1_format::page_header::{
        DataPageV1Header, DataPageV2Header, write_data_page_v1_header, write_data_page_v2_header,
    };
    use par1_format::types::{Compression, CompressionCodec, Encoding};

    use super::*;

    /// A Data Page v2 of `values` PLAIN `INT32`s of a required column,
    /// compressed with `codec`, whose header says `is_compressed`.
    fn v2_page(values: &[i32], codec: Compression, is_compressed: bool) -> Vec<u8> {
        let plain: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut body = Vec::new();
        match Compressor::try_new(codec).unwrap() {
            Some(mut c) => c.compress(&plain, &mut body).unwrap(),
            None => body.clone_from(&plain),
        }
        let n = u32::try_from(values.len()).unwrap();
        let mut out = Vec::new();
        write_data_page_v2_header(
            &mut out,
            &DataPageV2Header {
                uncompressed_size: plain.len(),
                compressed_size: body.len(),
                crc: None,
                num_values: n,
                num_nulls: 0,
                num_rows: n,
                encoding: Encoding::PLAIN,
                def_levels_byte_len: 0,
                rep_levels_byte_len: 0,
                is_compressed,
                statistics: None,
            },
        )
        .unwrap();
        out.extend_from_slice(&body);
        out
    }

    /// The pages of `chunk`, of `num_values` values in `codec`, of at most
    /// `max_page_size` bytes.
    fn pages(chunk: Vec<u8>, num_values: u64, codec: CompressionCodec, max: usize) -> Pages {
        let decompressor = Decompressor::try_new(codec).unwrap();
        Pages::new(Bytes::from(chunk), 4, num_values, decompressor, max, false)
    }

    /// The bodies of the data pages of `chunk`, of `num_values` values in
    /// `codec`.
    fn bodies(
        chunk: Vec<u8>,
        num_values: u64,
        codec: CompressionCodec,
        always: bool,
    ) -> Result<Vec<Vec<u8>>> {
        let mut pages = pages(chunk, num_values, codec, 1 << 20).with_v2_always_compressed(always);
        let mut out = Vec::new();
        while let Some(page) = pages.next()? {
            if let Page::Data(header) = page {
                out.push(pages.body(&header.body)?.to_vec());
            }
        }
        Ok(out)
    }

    /// The codecs the crate is built with, as the writer takes them.
    fn codecs() -> Vec<Compression> {
        [
            Compression::SNAPPY,
            Compression::GZIP(Default::default()),
            Compression::BROTLI(Default::default()),
            Compression::LZ4,
            Compression::ZSTD(Default::default()),
            Compression::LZ4_RAW,
        ]
        .into_iter()
        .filter(|&c| Decompressor::try_new(c).is_ok())
        .collect()
    }

    /// `plain` compressed with `codec`.
    fn compressed(codec: Compression, plain: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        Compressor::try_new(codec)
            .unwrap()
            .unwrap()
            .compress(plain, &mut out)
            .unwrap();
        out
    }

    /// A Data Page v1 of `num_values` values, of the body `body` that claims
    /// `uncompressed` bytes.
    fn v1_page(num_values: u32, body: &[u8], uncompressed: usize) -> Vec<u8> {
        let mut out = Vec::new();
        write_data_page_v1_header(
            &mut out,
            &DataPageV1Header {
                uncompressed_size: uncompressed,
                compressed_size: body.len(),
                crc: None,
                num_values,
                encoding: Encoding::PLAIN,
                def_level_encoding: Encoding::RLE,
                rep_level_encoding: Encoding::RLE,
                statistics: None,
            },
        )
        .unwrap();
        out.extend_from_slice(body);
        out
    }

    /// Finding: a page whose 6 bytes claimed 64 MiB uncompressed was
    /// allocated at 64 MiB before the codec's check of the claim rejected
    /// it; and a page claiming less than the buffer of the pages before it
    /// was zero-filled first. The claim is now checked first, for every
    /// codec, and the codec without a bound on its expansion (Brotli) grows
    /// the page as its stream fills it.
    #[test]
    fn claims_are_checked_before_pages_are_allocated_or_filled() {
        let claim = 64 << 20;
        let hostile = [0x1b, 0xff, 0xff, 0x7f, 0x40, 0x02];
        for codec in codecs() {
            let id = CompressionCodec::from(codec);
            // The page alone: no buffer to reuse
            let mut p = pages(v1_page(1, &hostile, claim), 1, id, 1 << 30);
            let Some(Page::Data(header)) = p.next().unwrap() else {
                panic!("{codec:?}: not a data page");
            };
            assert!(p.body(&header.body).is_err(), "{codec:?}");
            assert!(
                p.kept_capacity() <= 64 << 10,
                "{codec:?}: {}",
                p.kept_capacity()
            );

            // After a page of 1 MiB and one of 4 bytes, whose buffer is
            // reused: a claim within it is not zero-filled
            let big = vec![7u8; 1 << 20];
            let chunk = [
                v1_page(1, &compressed(codec, &big), big.len()),
                v1_page(1, &compressed(codec, &[1, 2, 3, 4]), 4),
                v1_page(1, &hostile, 1 << 20),
            ]
            .concat();
            let mut p = pages(chunk, 3, id, 1 << 30);
            for want in [big.len(), 4] {
                let Some(Page::Data(header)) = p.next().unwrap() else {
                    panic!("{codec:?}: not a data page");
                };
                assert_eq!(p.body(&header.body).unwrap().len(), want, "{codec:?}");
            }
            let Some(Page::Data(header)) = p.next().unwrap() else {
                panic!("{codec:?}: not a data page");
            };
            assert!(p.body(&header.body).is_err(), "{codec:?}");
            let kept = p.last.as_ref().map_or(0, Buffer::len);
            assert!(kept <= 64 << 10, "{codec:?}: {kept} bytes filled");
        }
    }

    fn plain(values: &[i32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    /// parquet-cpp before Arrow 3.0 marked the Data Page v2 it compressed
    /// as not compressed (ARROW-10353): with the flag its pages decompress,
    /// and a page honestly stored uncompressed then fails.
    #[cfg(feature = "snap")]
    #[test]
    fn v2_pages_marked_uncompressed_by_old_parquet_cpp() {
        let values: Vec<i32> = (0..100).map(|i| i % 7).collect();
        let snappy = CompressionCodec::SNAPPY;
        let lying = v2_page(&values, Compression::SNAPPY, false);
        let n = values.len() as u64;
        assert_eq!(
            bodies(lying.clone(), n, snappy, true).unwrap(),
            [plain(&values)]
        );
        // Read as the header says, the body is the Snappy stream.
        let raw = bodies(lying, n, snappy, false).unwrap();
        assert_ne!(raw, [plain(&values)]);

        let honest = v2_page(&values, Compression::UNCOMPRESSED, false);
        assert_eq!(
            bodies(honest.clone(), n, snappy, false).unwrap(),
            [plain(&values)]
        );
        assert!(bodies(honest.clone(), n, snappy, true).is_err());
        // Without a codec the flag changes nothing.
        let none = CompressionCodec::UNCOMPRESSED;
        assert_eq!(bodies(honest, n, none, true).unwrap(), [plain(&values)]);
    }

    /// The bodies of pages of every size in turn, each decompressed into the
    /// buffer of the page before it once that is free (larger, smaller, or
    /// with levels in front), are those written, in every codec; and so on
    /// every prefix of the chunk, until it errs.
    #[test]
    fn reused_page_buffers_hold_each_page_exactly() {
        for codec in codecs() {
            reused_page_buffers_of(codec);
        }
    }

    fn reused_page_buffers_of(codec: Compression) {
        let page = |n: u32, levels: &[u8]| {
            let values: Vec<i32> = (0..n).map(|i| i32::try_from(i * 31 + n).unwrap()).collect();
            let plain = plain(&values);
            let mut body = levels.to_vec();
            body.extend_from_slice(&compressed(codec, &plain));
            let mut out = Vec::new();
            write_data_page_v2_header(
                &mut out,
                &DataPageV2Header {
                    uncompressed_size: levels.len() + plain.len(),
                    compressed_size: body.len(),
                    crc: None,
                    num_values: n,
                    num_nulls: 0,
                    num_rows: n,
                    encoding: Encoding::PLAIN,
                    def_levels_byte_len: u32::try_from(levels.len()).unwrap(),
                    rep_levels_byte_len: 0,
                    is_compressed: true,
                    statistics: None,
                },
            )
            .unwrap();
            out.extend_from_slice(&body);
            let mut want = levels.to_vec();
            want.extend_from_slice(&plain);
            (out, want)
        };
        let shapes: [(u32, &[u8]); 6] = [
            (300, &[]),
            (10, &[7, 7, 7]),
            (2000, &[1]),
            (1, &[]),
            (0, &[9, 8]),
            (700, &[5; 40]),
        ];
        let (pages, want): (Vec<_>, Vec<_>) = shapes.iter().map(|&(n, l)| page(n, l)).unzip();
        let rows: u64 = shapes.iter().map(|&(n, _)| u64::from(n)).sum();
        let chunk = pages.concat();
        let id = CompressionCodec::from(codec);
        assert_eq!(
            bodies(chunk.clone(), rows, id, false).unwrap(),
            want,
            "{codec:?}"
        );
        for len in 0..chunk.len() {
            assert!(
                bodies(chunk[..len].to_vec(), rows, id, false).is_err(),
                "{codec:?} {len}"
            );
        }
    }

    /// A page header of type `page_type` of a body of `len` bytes, holding
    /// the struct of a Data Page v1 as well: a future page type may carry
    /// the struct of a known one.
    fn unknown_page(page_type: i32, len: usize) -> Vec<u8> {
        let mut v1 = Vec::new();
        write_data_page_v1_header(
            &mut v1,
            &DataPageV1Header {
                uncompressed_size: len,
                compressed_size: len,
                crc: None,
                num_values: 1000,
                encoding: Encoding::PLAIN,
                def_level_encoding: Encoding::RLE,
                rep_level_encoding: Encoding::RLE,
                statistics: None,
            },
        )
        .unwrap();
        // The header starts with the page type, field 1 (an i32, a zigzag
        // varint of one byte for the small types here).
        assert_eq!(v1.first(), Some(&0x15));
        let zigzag = u8::try_from((page_type << 1) ^ (page_type >> 31)).unwrap();
        v1[1] = zigzag;
        v1.extend(std::iter::repeat_n(0xee, len));
        v1
    }

    #[test]
    fn pages_of_unknown_types_and_index_pages_are_skipped() {
        let none = CompressionCodec::UNCOMPRESSED;
        let page = |values: &[i32]| v2_page(values, Compression::UNCOMPRESSED, true);
        let chunk = [
            unknown_page(1, 5),
            page(&[1, 2]),
            unknown_page(9, 0),
            unknown_page(42, 17),
            page(&[3]),
            unknown_page(50, 3),
        ]
        .concat();
        let got = bodies(chunk.clone(), 3, none, false).unwrap();
        assert_eq!(got, [plain(&[1, 2]), plain(&[3])]);
        // A chunk of only skipped pages holds none of its values.
        let only = [unknown_page(42, 3), unknown_page(1, 3)].concat();
        let e = bodies(only, 1, none, false).unwrap_err();
        assert!(matches!(e, ParquetError::EOF(_)), "{e}");
        // Every prefix of the chunk: an error or the pages, no panic.
        for len in 0..chunk.len() {
            let _ = bodies(chunk[..len].to_vec(), 3, none, false);
        }
    }

    fn dict_page(values: &[i32], codec: Compression, crc: Option<u32>) -> Vec<u8> {
        use par1_format::page_header::{DictionaryPageHeader, write_dictionary_page_header};
        let raw = plain(values);
        let body = match Compressor::try_new(codec).unwrap() {
            Some(mut c) => {
                let mut out = Vec::new();
                c.compress(&raw, &mut out).unwrap();
                out
            }
            None => raw.clone(),
        };
        let crc = crc.or_else(|| Some(crc32fast::hash(&body)));
        let mut out = Vec::new();
        write_dictionary_page_header(
            &mut out,
            &DictionaryPageHeader {
                uncompressed_size: raw.len(),
                compressed_size: body.len(),
                crc,
                num_values: values.len() as u32,
                encoding: Encoding::PLAIN,
                is_sorted: false,
            },
        )
        .unwrap();
        out.extend_from_slice(&body);
        out
    }

    fn v1_page_with_crc(
        num_values: u32,
        raw: &[u8],
        codec: Compression,
        crc_override: Option<u32>,
    ) -> Vec<u8> {
        let body = match Compressor::try_new(codec).unwrap() {
            Some(mut c) => {
                let mut out = Vec::new();
                c.compress(raw, &mut out).unwrap();
                out
            }
            None => raw.to_vec(),
        };
        let crc = crc_override.or_else(|| Some(crc32fast::hash(&body)));
        let mut out = Vec::new();
        write_data_page_v1_header(
            &mut out,
            &DataPageV1Header {
                uncompressed_size: raw.len(),
                compressed_size: body.len(),
                crc,
                num_values,
                encoding: Encoding::PLAIN,
                def_level_encoding: Encoding::RLE,
                rep_level_encoding: Encoding::RLE,
                statistics: None,
            },
        )
        .unwrap();
        out.extend_from_slice(&body);
        out
    }

    fn v2_page_with_counts(
        num_values: u32,
        num_nulls: i32,
        num_rows: u32,
        raw: &[u8],
        codec: Compression,
        is_compressed: bool,
        crc_override: Option<u32>,
    ) -> Vec<u8> {
        use par1_format::thrift::StructWriter;
        let body = match Compressor::try_new(codec).unwrap() {
            Some(mut c) if is_compressed => {
                let mut out = Vec::new();
                c.compress(raw, &mut out).unwrap();
                out
            }
            _ => raw.to_vec(),
        };
        let crc = crc_override.or_else(|| Some(crc32fast::hash(&body)));
        let mut out = Vec::new();
        let mut w = StructWriter::new(&mut out);
        // PageType::DATA_PAGE_V2 = 3
        w.i32(1, 3);
        w.i32(2, raw.len() as i32);
        w.i32(3, body.len() as i32);
        if let Some(crc) = crc {
            w.i32(4, crc as i32);
        }
        let mut v2 = w.begin_struct(8);
        v2.i32(1, num_values as i32);
        v2.i32(2, num_nulls);
        v2.i32(3, num_rows as i32);
        v2.i32(4, i32::from(Encoding::PLAIN));
        v2.i32(5, 0);
        v2.i32(6, 0);
        v2.bool(7, is_compressed);
        v2.end();
        w.end();
        out.extend_from_slice(&body);
        out
    }

    /// Compares `Contiguous`, `IndexedContiguous`, and `Sparse` on both flat and
    /// repeated (level count >> row count) V1 & V2 chunks with dictionaries and
    /// skipped `IndexPage`s inside `dict_prefix`.
    #[cfg(feature = "snap")]
    #[test]
    fn page_sources_agree_on_flat_and_repeated_v1_v2_chunks_with_dictionaries() {
        use par1_format::metadata::OffsetIndexBuilder;

        let chunk_start = 512u64;
        // Repeated column layout: 5 pages with many levels per top-level row.
        // Total levels = 40 + 120 + 15 + 200 + 60 = 435, total top-level rows = 15.
        let specs: [(u32, u64, u32); 5] = [
            (40, 0, 3),  // rows 0..3
            (120, 3, 4), // rows 3..7
            (15, 7, 1),  // rows 7..8
            (200, 8, 4), // rows 8..12
            (60, 12, 3), // rows 12..15
        ];
        let total_levels: u64 = specs.iter().map(|&(n, _, _)| u64::from(n)).sum();
        let total_rows = 15u64;

        for (is_v2, codec) in [
            (false, Compression::SNAPPY),
            (true, Compression::SNAPPY),
            (true, Compression::UNCOMPRESSED),
        ] {
            let codec_id = CompressionCodec::from(codec);
            let dict_raw = plain(&[10, 20, 30]);
            let dict_bytes = dict_page(&[10, 20, 30], codec, None);
            // Put an IndexPage before the dictionary inside `dict_prefix` to verify
            // prefix scanning uses full header parsing.
            let mut prefix = unknown_page(1, 5);
            prefix.extend_from_slice(&dict_bytes);
            let prefix_len = prefix.len();

            let mut chunk_vec = prefix.clone();
            let mut page_slices: Vec<(u64, Vec<u8>, Vec<u8>)> = Vec::new();
            let mut idx_builder = OffsetIndexBuilder::new();
            for (idx, &(num_values, _first_row, row_count)) in specs.iter().enumerate() {
                let raw: Vec<u8> = (0..num_values as usize)
                    .map(|j| ((idx * 37 + j) & 0xff) as u8)
                    .collect();
                let encoded = if is_v2 {
                    v2_page_with_counts(
                        num_values,
                        idx as i32,
                        row_count,
                        &raw,
                        codec,
                        codec != Compression::UNCOMPRESSED,
                        None,
                    )
                } else {
                    v1_page_with_crc(num_values, &raw, codec, None)
                };
                let offset = chunk_start + chunk_vec.len() as u64;
                idx_builder.append(
                    offset as i64,
                    encoded.len() as i32,
                    i64::from(row_count),
                    None,
                );
                chunk_vec.extend_from_slice(&encoded);
                page_slices.push((offset, encoded, raw));
            }
            let chunk = Bytes::from(chunk_vec);
            let offset_index = Arc::new(idx_builder.build());

            // 1. Contiguous baseline: yields dict + all 5 pages.
            let mut contig = Pages::new(
                chunk.clone(),
                chunk_start,
                total_levels,
                Decompressor::try_new(codec_id).unwrap(),
                1 << 20,
                true,
            );
            let Some(Page::Dictionary(c_dict)) = contig.next().unwrap() else {
                panic!("expected dictionary page");
            };
            assert_eq!(
                contig.body(&c_dict.body).unwrap().as_slice(),
                dict_raw.as_slice()
            );
            let mut c_bodies = Vec::new();
            while let Some(Page::Data(h)) = contig.next().unwrap() {
                assert!(h.location.is_none());
                c_bodies.push((h.rows, contig.body(&h.body).unwrap().to_vec()));
            }
            assert_eq!(c_bodies.len(), 5);
            let c_metrics = contig.take_metrics();
            assert_eq!(c_metrics.pages_skipped, 0);
            assert_eq!(
                c_metrics.pages_decompressed,
                if codec == Compression::UNCOMPRESSED {
                    0
                } else {
                    6
                }
            );

            // 2. IndexedContiguous selecting [1, 3]: skips [0, 2, 4] without touching them.
            let selected = vec![1usize, 3];
            let mut indexed = Pages::new_indexed_contiguous(
                chunk.clone(),
                chunk_start,
                Arc::clone(&offset_index),
                total_rows,
                selected.clone(),
                Some(0..prefix_len),
                Decompressor::try_new(codec_id).unwrap(),
                1 << 20,
                true,
            );
            let Some(Page::Dictionary(i_dict)) = indexed.next().unwrap() else {
                panic!("expected dictionary page from IndexedContiguous");
            };
            assert_eq!(
                indexed.body(&i_dict.body).unwrap().as_slice(),
                dict_raw.as_slice()
            );
            let mut i_out = Vec::new();
            while let Some(Page::Data(h)) = indexed.next().unwrap() {
                let loc = h
                    .location
                    .expect("IndexedContiguous must populate PageLocationMeta");
                i_out.push((h.rows, loc, indexed.body(&h.body).unwrap().to_vec()));
            }
            assert_eq!(i_out.len(), 2);
            for (&ord, (rows, loc, body)) in selected.iter().zip(&i_out) {
                let (num_values, first_row, row_count) = specs[ord];
                assert_eq!(*rows, num_values as usize);
                assert_eq!(
                    *loc,
                    PageLocationMeta {
                        page_ordinal: ord as u32,
                        first_row_index: first_row,
                        row_count: u64::from(row_count),
                    }
                );
                assert_eq!(*body, c_bodies[ord].1);
            }
            let i_metrics = indexed.take_metrics();
            assert_eq!(i_metrics.pages_skipped, 3);
            assert_eq!(
                i_metrics.pages_decompressed,
                if codec == Compression::UNCOMPRESSED {
                    0
                } else {
                    3
                }
            );

            // 3. IndexedContiguous with empty selection skips all 5 pages and never reads dict.
            let mut empty_idx = Pages::new_indexed_contiguous(
                chunk.clone(),
                chunk_start,
                Arc::clone(&offset_index),
                total_rows,
                Vec::new(),
                Some(0..prefix_len),
                Decompressor::try_new(codec_id).unwrap(),
                1 << 20,
                true,
            );
            assert!(empty_idx.next().unwrap().is_none());
            let e_metrics = empty_idx.take_metrics();
            assert_eq!(
                (e_metrics.pages_decompressed, e_metrics.pages_skipped),
                (0, 5)
            );

            // 4. Sparse fed with `dict_prefix` + pages [1, 3]: matches IndexedContiguous exactly.
            let sparse_pages: VecDeque<SparsePage> = selected
                .iter()
                .map(|&ord| {
                    let (_, first_row, row_count) = specs[ord];
                    let (offset, ref encoded, _) = page_slices[ord];
                    SparsePage {
                        page_ordinal: ord as u32,
                        file_offset: offset,
                        first_row_index: first_row,
                        row_count: u64::from(row_count),
                        bytes: Bytes::copy_from_slice(encoded),
                    }
                })
                .collect();
            let mut sparse = Pages::new_sparse(
                Some((Bytes::from(prefix), chunk_start)),
                sparse_pages,
                Decompressor::try_new(codec_id).unwrap(),
                1 << 20,
                true,
            );
            let Some(Page::Dictionary(s_dict)) = sparse.next().unwrap() else {
                panic!("expected dictionary page from Sparse");
            };
            assert_eq!(
                sparse.body(&s_dict.body).unwrap().as_slice(),
                dict_raw.as_slice()
            );
            let mut s_out = Vec::new();
            while let Some(Page::Data(h)) = sparse.next().unwrap() {
                let loc = h.location.expect("Sparse must populate PageLocationMeta");
                s_out.push((h.rows, loc, sparse.body(&h.body).unwrap().to_vec()));
            }
            assert_eq!(s_out, i_out);
            let s_metrics = sparse.take_metrics();
            assert_eq!(s_metrics.pages_skipped, 0);
            assert_eq!(
                s_metrics.pages_decompressed,
                if codec == Compression::UNCOMPRESSED {
                    0
                } else {
                    3
                }
            );
        }
    }

    #[cfg(feature = "snap")]
    #[test]
    fn sparse_push_page_preserves_last_buffer_reuse_across_windows() {
        let codec = Compression::SNAPPY;
        let codec_id = CompressionCodec::SNAPPY;
        let big_raw = vec![0x5au8; 16 * 1024];
        let small1_raw = vec![0xa5u8; 2 * 1024];
        let small2_raw = vec![0x3cu8; 4 * 1024];

        let make_sp = |ord: u32, file_offset: u64, raw: &[u8]| SparsePage {
            page_ordinal: ord,
            file_offset,
            first_row_index: u64::from(ord) * 100,
            row_count: 100,
            bytes: Bytes::from(v1_page_with_crc(100, raw, codec, None)),
        };

        let mut sparse = Pages::new_sparse(
            None,
            VecDeque::from([make_sp(0, 1000, &big_raw)]),
            Decompressor::try_new(codec_id).unwrap(),
            1 << 20,
            true,
        );

        // Window 1: decompress 16 KiB page, then drop buffer so `Pages::last` owns it uniquely.
        let Some(Page::Data(h0)) = sparse.next().unwrap() else {
            panic!("expected page 0");
        };
        let b0 = sparse.body(&h0.body).unwrap();
        assert_eq!(b0.as_slice(), big_raw.as_slice());
        let ptr_after_w1 = b0.as_ptr() as usize;
        drop(b0);
        assert!(sparse.next().unwrap().is_none());
        let cap_after_w1 = sparse.kept_capacity();
        assert!(cap_after_w1 >= big_raw.len());

        // Window 2: push_page + extend_pages on the same `Pages` instance reuses the allocation.
        sparse.push_page(make_sp(1, 5000, &small1_raw));
        sparse.extend_pages([make_sp(2, 9000, &small2_raw)]);

        let Some(Page::Data(h1)) = sparse.next().unwrap() else {
            panic!("expected page 1");
        };
        let b1 = sparse.body(&h1.body).unwrap();
        assert_eq!(b1.as_slice(), small1_raw.as_slice());
        assert_eq!(
            b1.as_ptr() as usize,
            ptr_after_w1,
            "must reuse buffer across windows"
        );
        drop(b1);

        let Some(Page::Data(h2)) = sparse.next().unwrap() else {
            panic!("expected page 2");
        };
        let b2 = sparse.body(&h2.body).unwrap();
        assert_eq!(b2.as_slice(), small2_raw.as_slice());
        assert_eq!(
            b2.as_ptr() as usize,
            ptr_after_w1,
            "must keep reusing buffer"
        );
        drop(b2);

        assert!(sparse.next().unwrap().is_none());
        assert_eq!(sparse.kept_capacity(), cap_after_w1);
        sparse.record_pages_skipped(2);
        let m = sparse.take_metrics();
        assert_eq!((m.pages_decompressed, m.pages_skipped), (3, 2));
        assert_eq!(sparse.take_metrics(), PageMetrics::default());
    }

    #[cfg(feature = "snap")]
    #[test]
    fn skipped_corrupt_crc_page_is_ignored_and_selected_reports_exact_file_offset() {
        use par1_format::metadata::OffsetIndexBuilder;

        let chunk_start = 4096u64;
        let codec = Compression::SNAPPY;
        let codec_id = CompressionCodec::SNAPPY;
        let p0 = v1_page_with_crc(10, &plain(&[1, 2, 3, 4]), codec, None);
        // Page 1 has an intentionally wrong CRC.
        let p1 = v1_page_with_crc(10, &plain(&[5, 6, 7, 8]), codec, Some(0xdead_beef));
        let p2 = v1_page_with_crc(10, &plain(&[9, 10, 11, 12]), codec, None);

        let p0_off = chunk_start;
        let p1_off = p0_off + p0.len() as u64;
        let p2_off = p1_off + p1.len() as u64;
        let chunk = Bytes::from([p0.as_slice(), p1.as_slice(), p2.as_slice()].concat());
        let mut idx_builder = OffsetIndexBuilder::new();
        idx_builder.append(p0_off as i64, p0.len() as i32, 10, None);
        idx_builder.append(p1_off as i64, p1.len() as i32, 10, None);
        idx_builder.append(p2_off as i64, p2.len() as i32, 10, None);
        let offset_index = Arc::new(idx_builder.build());

        // Selecting [0, 2] skips corrupt page 1 with zero error.
        let mut skipped = Pages::new_indexed_contiguous(
            chunk.clone(),
            chunk_start,
            Arc::clone(&offset_index),
            30,
            vec![0, 2],
            None,
            Decompressor::try_new(codec_id).unwrap(),
            1 << 20,
            true,
        );
        let mut decoded = Vec::new();
        while let Some(Page::Data(h)) = skipped.next().unwrap() {
            decoded.push(skipped.body(&h.body).unwrap().to_vec());
        }
        assert_eq!(decoded, [plain(&[1, 2, 3, 4]), plain(&[9, 10, 11, 12])]);
        let m = skipped.take_metrics();
        assert_eq!((m.pages_decompressed, m.pages_skipped), (2, 1));

        // Selecting corrupt page 1 via IndexedContiguous reports exact `p1_off`.
        let mut idx_bad = Pages::new_indexed_contiguous(
            chunk,
            chunk_start,
            offset_index,
            30,
            vec![1],
            None,
            Decompressor::try_new(codec_id).unwrap(),
            1 << 20,
            true,
        );
        let Some(Page::Data(h)) = idx_bad.next().unwrap() else {
            panic!("expected page 1");
        };
        let err = idx_bad.body(&h.body).unwrap_err();
        assert!(
            matches!(err, ParquetError::ChecksumMismatch { offset, expected: 0xdead_beef, .. } if offset == p1_off),
            "unexpected error: {err:?}"
        );
        assert_eq!(idx_bad.take_metrics().pages_decompressed, 0);

        // Selecting corrupt page 1 via Sparse also reports exact `p1_off`.
        let mut sparse_bad = Pages::new_sparse(
            None,
            VecDeque::from([SparsePage {
                page_ordinal: 1,
                file_offset: p1_off,
                first_row_index: 10,
                row_count: 10,
                bytes: Bytes::from(p1),
            }]),
            Decompressor::try_new(codec_id).unwrap(),
            1 << 20,
            true,
        );
        let Some(Page::Data(h)) = sparse_bad.next().unwrap() else {
            panic!("expected sparse page 1");
        };
        let err = sparse_bad.body(&h.body).unwrap_err();
        assert!(
            matches!(err, ParquetError::ChecksumMismatch { offset, expected: 0xdead_beef, .. } if offset == p1_off),
            "unexpected error: {err:?}"
        );

        // Duplicate dictionary pages in `dict_prefix` are rejected in Sparse too.
        let dup_dict = [dict_page(&[1], codec, None), dict_page(&[2], codec, None)].concat();
        let mut dup = Pages::new_sparse(
            Some((Bytes::from(dup_dict), 64)),
            VecDeque::new(),
            Decompressor::try_new(codec_id).unwrap(),
            1 << 20,
            false,
        );
        assert!(matches!(dup.next().unwrap(), Some(Page::Dictionary(_))));
        assert!(dup.next().is_err(), "second dictionary page must error");
    }

    #[cfg(feature = "snap")]
    #[test]
    fn v2_num_nulls_and_uncompressed_v2_decompression_metrics() {
        use par1_format::metadata::OffsetIndexBuilder;

        let raw = plain(&[1, 2, 3, 4]);
        let p_zero = v2_page_with_counts(4, 0, 4, &raw, Compression::SNAPPY, true, None);
        let p_seven = v2_page_with_counts(10, 7, 10, &raw, Compression::SNAPPY, false, None);
        let p_neg = v2_page_with_counts(4, -1, 4, &raw, Compression::SNAPPY, true, None);
        let chunk_start = 128u64;
        let off0 = chunk_start;
        let off1 = off0 + p_zero.len() as u64;
        let off2 = off1 + p_seven.len() as u64;
        let chunk = Bytes::from([p_zero.as_slice(), p_seven.as_slice(), p_neg.as_slice()].concat());
        let mut idx_builder = OffsetIndexBuilder::new();
        idx_builder.append(off0 as i64, p_zero.len() as i32, 4, None);
        idx_builder.append(off1 as i64, p_seven.len() as i32, 10, None);
        idx_builder.append(off2 as i64, p_neg.len() as i32, 4, None);
        let offset_index = Arc::new(idx_builder.build());

        let check = |mut p: Pages| {
            let mut nulls = Vec::new();
            while let Some(Page::Data(h)) = p.next().unwrap() {
                let DataKind::V2 { num_nulls, .. } = h.kind else {
                    panic!("expected V2");
                };
                nulls.push(num_nulls);
                assert_eq!(p.body(&h.body).unwrap().as_slice(), raw.as_slice());
            }
            assert_eq!(nulls, [Some(0), Some(7), None]);
            // Only p_zero and p_neg are compressed; p_seven has is_compressed=false.
            assert_eq!(p.take_metrics().pages_decompressed, 2);
        };

        check(Pages::new(
            chunk.clone(),
            chunk_start,
            18,
            Decompressor::try_new(CompressionCodec::SNAPPY).unwrap(),
            1 << 20,
            true,
        ));
        check(Pages::new_indexed_contiguous(
            chunk,
            chunk_start,
            offset_index,
            18,
            vec![0, 1, 2],
            None,
            Decompressor::try_new(CompressionCodec::SNAPPY).unwrap(),
            1 << 20,
            true,
        ));
        check(Pages::new_sparse(
            None,
            VecDeque::from([
                SparsePage {
                    page_ordinal: 0,
                    file_offset: off0,
                    first_row_index: 0,
                    row_count: 4,
                    bytes: Bytes::from(p_zero),
                },
                SparsePage {
                    page_ordinal: 1,
                    file_offset: off1,
                    first_row_index: 4,
                    row_count: 10,
                    bytes: Bytes::from(p_seven),
                },
                SparsePage {
                    page_ordinal: 2,
                    file_offset: off2,
                    first_row_index: 14,
                    row_count: 4,
                    bytes: Bytes::from(p_neg),
                },
            ]),
            Decompressor::try_new(CompressionCodec::SNAPPY).unwrap(),
            1 << 20,
            true,
        ));

        // ARROW-10353 (`v2_always_compressed`) works identically on Sparse.
        let lying = v2_page(&[1, 2, 3, 4], Compression::SNAPPY, false);
        let mut sparse_v2 = Pages::new_sparse(
            None,
            VecDeque::from([SparsePage {
                page_ordinal: 0,
                file_offset: 256,
                first_row_index: 0,
                row_count: 4,
                bytes: Bytes::from(lying),
            }]),
            Decompressor::try_new(CompressionCodec::SNAPPY).unwrap(),
            1 << 20,
            false,
        )
        .with_v2_always_compressed(true);
        let Some(Page::Data(h)) = sparse_v2.next().unwrap() else {
            panic!("expected lying V2 page");
        };
        assert_eq!(sparse_v2.body(&h.body).unwrap().as_slice(), raw.as_slice());
        assert_eq!(sparse_v2.take_metrics().pages_decompressed, 1);
    }

    #[test]
    fn indexed_contiguous_accounts_trailing_skips_early_and_rejects_bad_schedules() {
        use par1_format::metadata::OffsetIndexBuilder;

        let chunk_start = 256u64;
        let mut chunk_vec = Vec::new();
        let mut idx_builder = OffsetIndexBuilder::new();
        for i in 0..5u32 {
            let page =
                v1_page_with_crc(10, &plain(&[i as i32; 4]), Compression::UNCOMPRESSED, None);
            let offset = chunk_start + chunk_vec.len() as u64;
            idx_builder.append(offset as i64, page.len() as i32, 10, None);
            chunk_vec.extend_from_slice(&page);
        }
        let chunk = Bytes::from(chunk_vec);
        let offset_index = Arc::new(idx_builder.build());

        // Selecting [1, 3] of 5: trailing page 4 must be counted immediately when
        // page 3 is yielded, without needing an extra `next()` call past EOF.
        let mut p = Pages::new_indexed_contiguous(
            chunk.clone(),
            chunk_start,
            Arc::clone(&offset_index),
            50,
            vec![1, 3],
            None,
            None,
            1 << 20,
            false,
        );
        assert!(
            matches!(p.next().unwrap(), Some(Page::Data(h)) if h.location.unwrap().page_ordinal == 1)
        );
        assert_eq!(p.take_metrics().pages_skipped, 1); // page 0
        assert!(
            matches!(p.next().unwrap(), Some(Page::Data(h)) if h.location.unwrap().page_ordinal == 3)
        );
        assert_eq!(p.take_metrics().pages_skipped, 2); // page 2 + trailing page 4
        // Calling `next()` past EOF must not double-count.
        assert!(p.next().unwrap().is_none());
        assert_eq!(p.take_metrics().pages_skipped, 0);

        // Empty schedule counts all 5 pages immediately, even before `next()`,
        // and does not double-count when `next()` is called.
        let mut empty = Pages::new_indexed_contiguous(
            chunk.clone(),
            chunk_start,
            Arc::clone(&offset_index),
            50,
            Vec::new(),
            None,
            None,
            1 << 20,
            false,
        );
        assert_eq!(empty.take_metrics().pages_skipped, 5);
        assert!(empty.next().unwrap().is_none());
        assert_eq!(empty.take_metrics().pages_skipped, 0);

        // Non-monotonic schedule `[3, 1]` is rejected.
        let mut non_mono = Pages::new_indexed_contiguous(
            chunk.clone(),
            chunk_start,
            Arc::clone(&offset_index),
            50,
            vec![3, 1],
            None,
            None,
            1 << 20,
            false,
        );
        assert!(non_mono.next().unwrap().is_some());
        assert!(non_mono.next().is_err(), "non-monotonic schedule must fail");

        // Duplicate ordinal `[1, 1]` is rejected.
        let mut dup = Pages::new_indexed_contiguous(
            chunk,
            chunk_start,
            offset_index,
            50,
            vec![1, 1],
            None,
            None,
            1 << 20,
            false,
        );
        assert!(dup.next().unwrap().is_some());
        assert!(dup.next().is_err(), "duplicate schedule ordinal must fail");
    }
}
