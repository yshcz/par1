//! Loaded data-page queue, sparse-gap staging, and page decoder pinning for
//! nested leaf readers.

use std::collections::VecDeque;
use std::collections::vec_deque;

use par1_format::errors::{ParquetError, Result};
use par1_format::types::Encoding;
use par1_kernel::levels::LevelDecoder;
use par1_kernel::levels::nested::RepDecoder;
use par1_kernel::rle::HybridDecoder;

use crate::page::{DataHeader, DataKind, Pages, PinnedPage, v2_levels};
use crate::value::{Dictionary, DynValueDecoder, ErasedValues, known, next_data_page, rest};

/// Bytes a loaded data page is charged besides its decompressed body: at least
/// `size_of::<LeafPage>()` (checked at compile time).
pub(crate) const PAGE_BYTES: u64 = 1024;

/// Value-section decoder inside a loaded [`LeafPage`]: either a materialized
/// family decoder or deferred dictionary indices awaiting sparse resolution.
pub(super) enum LeafValues<'a> {
    Materialized(ErasedValues),
    DictKeys {
        indices: HybridDecoder<'a>,
        dict_len: u32,
    },
}

/// Decoders pinned inside a [`LeafPage`] alongside its backing `PageBuffer`.
pub(super) struct LeafDecoders {
    pub(super) rep: RepDecoder<'static>,
    pub(super) def: LevelDecoder<'static>,
    pub(super) values: LeafValues<'static>,
}

/// Loaded data page with its decoders pinned to its backing `PageBuffer` via
/// [`PinnedPage`] so decoders always drop before the buffer.
pub(super) struct LeafPage {
    pub(super) pinned: PinnedPage<LeafDecoders>,
    /// Levels of the page not decoded yet.
    pub(super) levels_left: usize,
    /// Levels of the page decoded ahead whose values have not been consumed.
    pub(super) buffered: usize,
    /// Chunk position of the first level of the page.
    pub(super) first: u64,
    /// Once levels before this position are consumed, the page's charge is no
    /// longer included in the lookahead estimate and is carried explicitly.
    pub(super) carried_from: u64,
    pub(super) values_start: usize,
    pub(super) id: u64,
    /// Bytes charged while loaded: [`PAGE_BYTES`] plus decompressed body size
    /// (zero when sliced directly from the chunk buffer).
    pub(super) held: u64,
    /// Whether the page carries validated `OffsetIndex` bounds or is Data Page
    /// v2, allowing its final row to close at page end without reading ahead.
    pub(super) row_bounded: bool,
}

/// Borrowed page and dictionary streams forwarded into [`PageQueue`] operations.
pub(super) struct PageStream<'a> {
    pub(super) pages: &'a mut Pages,
    pub(super) dictionary: &'a mut Dictionary,
}

/// Parameters controlling [`load_leaf_page`].
pub(super) struct PageLoadParams<'a> {
    pub(super) header: &'a DataHeader,
    pub(super) max_def: u8,
    pub(super) max_rep: u8,
    pub(super) sparse_dict_len: Option<u32>,
    pub(super) first: u64,
    pub(super) id: u64,
}

/// Cursor-specific position state updated while [`PageQueue::ensure_front_page_or_gap`]
/// steps across sparse gaps and skipped whole pages.
pub(super) enum CursorProgress<'a> {
    Flat(&'a mut u64),
    Repeated {
        stream: &'a mut u64,
        fresh: &'a mut bool,
        num_rows: u64,
    },
}

/// Outcome of [`PageQueue::ensure_front_page_or_gap`].
pub(super) enum FrontPage {
    /// Front page is loaded with `levels_left > 0`.
    Ready,
    /// Reached end of stream (after advancing through any trailing sparse gap).
    Eof,
    /// A sparse gap or skipped whole page reached the caller's target.
    ReachedTarget,
}

/// Queue of loaded [`LeafPage`] instances plus a peeked [`DataHeader`] deferred
/// across a sparse gap boundary.
#[derive(Default)]
pub(super) struct PageQueue {
    loaded: VecDeque<LeafPage>,
    next_id: u64,
    /// Next data page peeked during a sparse gap skip whose `first_row_index`
    /// lies past the skip target.
    stashed: Option<DataHeader>,
}

impl PageQueue {
    pub(super) fn new() -> Self {
        const { assert!(size_of::<LeafPage>() as u64 <= PAGE_BYTES) };
        Self::default()
    }

    #[inline]
    pub(super) fn front(&self) -> Option<&LeafPage> {
        self.loaded.front()
    }

    #[inline]
    pub(super) fn front_mut(&mut self) -> Option<&mut LeafPage> {
        self.loaded.front_mut()
    }

    #[inline]
    pub(super) fn back_mut(&mut self) -> Option<&mut LeafPage> {
        self.loaded.back_mut()
    }

    #[inline]
    pub(super) fn iter(&self) -> vec_deque::Iter<'_, LeafPage> {
        self.loaded.iter()
    }

    #[inline]
    pub(super) fn pop_front(&mut self) -> Option<LeafPage> {
        self.loaded.pop_front()
    }

    #[inline]
    pub(super) fn push_loaded(&mut self, page: LeafPage) {
        self.next_id += 1;
        self.loaded.push_back(page);
    }

    #[inline]
    pub(super) fn peek_next_id(&self) -> u64 {
        self.next_id
    }

    #[inline]
    pub(super) fn back_row_bounded_complete(&self) -> bool {
        self.loaded
            .back()
            .is_some_and(|p| p.row_bounded && p.levels_left == 0)
    }

    pub(super) fn total_held_bits(&self) -> u64 {
        self.loaded
            .iter()
            .map(|p| p.held.saturating_mul(8))
            .fold(0, u64::saturating_add)
    }

    pub(super) fn future_held_bits(&self, head_at: u64) -> u64 {
        self.loaded
            .iter()
            .filter(|p| p.carried_from > head_at)
            .map(|p| p.held.saturating_mul(8))
            .fold(0, u64::saturating_add)
    }

    /// Drops leading pages whose levels have all been decoded and consumed.
    #[inline]
    pub(super) fn drain_exhausted(&mut self) {
        while self
            .loaded
            .front()
            .is_some_and(|p| p.buffered == 0 && p.levels_left == 0)
        {
            self.loaded.pop_front();
        }
    }

    /// Walks consecutive buffered page slices covering `start..end`, passing
    /// `(page, slice_start, slice_len)` to `f` before decrementing
    /// `page.buffered`, and drains exhausted pages before and after.
    pub(super) fn for_each_buffered_slice(
        &mut self,
        start: usize,
        end: usize,
        mut f: impl FnMut(&mut LeafPage, usize, usize) -> Result<()>,
    ) -> Result<()> {
        let mut at = start;
        while at < end {
            self.drain_exhausted();
            let Some(page) = self.loaded.front_mut().filter(|p| p.buffered > 0) else {
                return Err(ParquetError::general(
                    "levels ahead of a leaf column without their page",
                ));
            };
            let take = page.buffered.min(end - at);
            f(page, at, take)?;
            page.buffered -= take;
            at += take;
        }
        self.drain_exhausted();
        Ok(())
    }

    fn pop_data_page(&mut self, stream: &mut PageStream<'_>) -> Result<Option<DataHeader>> {
        if let Some(header) = self.stashed.take() {
            return Ok(Some(header));
        }
        next_data_page(stream.pages, stream.dictionary)
    }

    /// Pops the next non-empty data page header, validating its sparse
    /// `first_row_index` against `expected_row`.
    pub(super) fn next_non_empty_header(
        &mut self,
        stream: &mut PageStream<'_>,
        expected_row: u64,
    ) -> Result<Option<DataHeader>> {
        loop {
            let Some(header) = self.pop_data_page(stream)? else {
                return Ok(None);
            };
            if header.rows == 0 {
                continue;
            }
            if stream.pages.is_sparse()
                && let Some(loc) = header.location
                && loc.first_row_index != expected_row
            {
                return Err(ParquetError::general_fmt(format_args!(
                    "sparse page {} starts at row {}, expected row {expected_row}",
                    loc.page_ordinal, loc.first_row_index
                )));
            }
            return Ok(Some(header));
        }
    }

    /// Ensures the front page holds unread levels, stepping `advanced` (and
    /// cursor state in `progress`) over sparse gaps and whole data pages
    /// accepted by `skip_page`.
    pub(super) fn ensure_front_page_or_gap<'s>(
        &mut self,
        stream: &mut PageStream<'s>,
        (base_row, target): (u64, usize),
        advanced: &mut usize,
        mut progress: CursorProgress<'_>,
        mut skip_page: impl FnMut(&DataHeader, usize, usize) -> Option<usize>,
        mut load_page: impl FnMut(&mut PageStream<'s>, &DataHeader, (u64, u64)) -> Result<LeafPage>,
    ) -> Result<FrontPage> {
        loop {
            match self.loaded.front().map(|p| p.levels_left) {
                Some(0) => {
                    self.loaded.pop_front();
                }
                Some(_) => return Ok(FrontPage::Ready),
                None => {
                    let Some(header) = self.pop_data_page(stream)? else {
                        if stream.pages.is_sparse() {
                            let rem = target - *advanced;
                            *advanced += rem;
                            if let CursorProgress::Flat(cursor_row) = &mut progress {
                                **cursor_row += rem as u64;
                            }
                        }
                        return Ok(FrontPage::Eof);
                    };
                    if header.rows == 0 {
                        continue;
                    }
                    let current_row = base_row + *advanced as u64;
                    if stream.pages.is_sparse()
                        && let Some(loc) = header.location
                        && loc.first_row_index > current_row
                    {
                        let gap = usize::try_from(loc.first_row_index - current_row)
                            .unwrap_or(usize::MAX);
                        let rem = target - *advanced;
                        if let CursorProgress::Repeated { fresh, .. } = &mut progress {
                            **fresh = true;
                        }
                        if gap >= rem {
                            self.stashed = Some(header);
                            *advanced += rem;
                            if let CursorProgress::Flat(cursor_row) = &mut progress {
                                **cursor_row += rem as u64;
                            }
                            return Ok(FrontPage::ReachedTarget);
                        }
                        *advanced += gap;
                        if let CursorProgress::Flat(cursor_row) = &mut progress {
                            **cursor_row = loc.first_row_index;
                        }
                    }
                    let rem = target - *advanced;
                    if let Some(skipped_rows) = skip_page(&header, *advanced, rem) {
                        *advanced += skipped_rows;
                        stream.pages.record_page_skipped();
                        match &mut progress {
                            CursorProgress::Flat(cursor_row) => {
                                **cursor_row += skipped_rows as u64;
                                if *advanced >= target {
                                    return Ok(FrontPage::ReachedTarget);
                                }
                            }
                            CursorProgress::Repeated {
                                stream: level_stream,
                                fresh,
                                num_rows,
                            } => {
                                **level_stream += header.rows as u64;
                                **fresh = true;
                                if *advanced == target && base_row + (*advanced as u64) < *num_rows
                                {
                                    return Ok(FrontPage::ReachedTarget);
                                }
                            }
                        }
                        continue;
                    }
                    let first = match &progress {
                        CursorProgress::Flat(_) => 0,
                        CursorProgress::Repeated {
                            stream: level_stream,
                            ..
                        } => **level_stream,
                    };
                    let id = self.next_id;
                    let page = load_page(stream, &header, (first, id))?;
                    self.push_loaded(page);
                    return Ok(FrontPage::Ready);
                }
            }
        }
    }
}

/// Materializes a [`LeafPage`] and pins its level and value decoders to the
/// fetched page buffer.
pub(super) fn load_leaf_page(
    stream: &mut PageStream<'_>,
    family: &mut dyn DynValueDecoder,
    params: &PageLoadParams<'_>,
) -> Result<LeafPage> {
    let header = params.header;
    let buffer = stream.pages.body(&header.body)?;
    let body = match stream.pages.decompresses(&header.body) {
        true => buffer.capacity().max(buffer.len()),
        false => 0,
    };
    let (max_def, max_rep) = (params.max_def, params.max_rep);
    let encoding = |max: u8, code| match max {
        0 => Ok(Encoding::RLE),
        _ => known(code),
    };
    let row_bounded = header.location.is_some() || matches!(header.kind, DataKind::V2 { .. });
    let mut values_start = 0usize;
    // SAFETY: `RepDecoder`, `LevelDecoder`, and the opened value decoder only
    // store slices borrowed from `data` inside `LeafDecoders`, never leaking
    // the `'static` reference.
    let pinned = unsafe {
        PinnedPage::try_new(buffer, |data| {
            let (rep, def, start) = match header.kind {
                DataKind::V1 {
                    num_values,
                    def_level_encoding,
                    rep_level_encoding,
                } => {
                    let n = num_values as usize;
                    let rep_encoding = encoding(max_rep, rep_level_encoding)?;
                    let (rep, after) = RepDecoder::v1(rep_encoding, data, max_rep, n)?;
                    let def_encoding = encoding(max_def, def_level_encoding)?;
                    let (def, after) = LevelDecoder::v1(def_encoding, after, max_def, n)?;
                    (rep, def, data.len() - after.len())
                }
                DataKind::V2 {
                    rep_levels_len,
                    def_levels_len,
                    ..
                } => {
                    let (rep, def, end) = v2_levels(data, rep_levels_len, def_levels_len)?;
                    (
                        RepDecoder::rle(rep, max_rep)?,
                        LevelDecoder::rle(def, max_def)?,
                        end,
                    )
                }
            };

            // Every indexed/sparse or Data Page v2 page of a repeated column
            // must begin at a row boundary (`rep[0] == 0`); reject mid-list
            // continuation pages before corrupting list offsets.
            if max_rep > 0 && row_bounded && header.rows > 0 {
                let mut first = Vec::with_capacity(1);
                rep.clone().decode(1, &mut first)?;
                if let Some(&r) = first.first().filter(|&&r| r != 0) {
                    return Err(not_a_row_start(r));
                }
            }

            values_start = start;
            let values = if let Some(dict_len) = params.sparse_dict_len {
                LeafValues::DictKeys {
                    indices: HybridDecoder::dictionary_indices(rest(data, start))?,
                    dict_len,
                }
            } else {
                LeafValues::Materialized(family.open_values(
                    header.encoding,
                    rest(data, start),
                    stream.dictionary,
                    stream.pages,
                )?)
            };
            Ok::<_, ParquetError>(LeafDecoders { rep, def, values })
        })?
    };
    Ok(LeafPage {
        pinned,
        levels_left: header.rows,
        buffered: 0,
        first: params.first,
        carried_from: 0,
        values_start,
        id: params.id,
        held: PAGE_BYTES + body as u64,
        row_bounded,
    })
}

/// Error for a column chunk whose first level continues a row.
#[cold]
pub(super) fn not_a_row_start(rep: u8) -> ParquetError {
    ParquetError::general_fmt(format_args!(
        "the first level of a column chunk has repetition level {rep}, not 0: it starts no row"
    ))
}
