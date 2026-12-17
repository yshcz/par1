//! FIFO queue of loaded [`PageSlot`] instances for repeated (`max_rep > 0`)
//! nested leaf readers.

use std::collections::{VecDeque, vec_deque};

use par1_format::errors::{ParquetError, Result};

use crate::leaf::header::{GapOutcome, PageHeaderStream};
use crate::leaf::slot::PageSlot;
use crate::page::{DataHeader, DataKind};
use crate::value::DynValueDecoder;

/// Bytes a loaded data page is charged besides its decompressed body: at least
/// `size_of::<LeafPage>()` (checked at compile time).
pub(crate) const PAGE_BYTES: u64 = 1024;

/// Loaded repeated data page wrapping a shared [`PageSlot`] (`DictKeysOpened`
/// or `Materialized`) alongside its lookahead bookkeeping.
pub(super) struct LeafPage {
    pub(super) slot: PageSlot,
    /// Levels of the page decoded ahead whose values have not been consumed.
    pub(super) buffered: usize,
    /// Chunk position of the first level of the page.
    pub(super) first: u64,
    /// Once levels before this position are consumed, the page's charge is no
    /// longer included in the lookahead estimate and is carried explicitly.
    pub(super) carried_from: u64,
    /// Monotonic page id assigned by [`PageQueue`] when loaded.
    pub(super) id: u64,
    /// Bytes charged while loaded: [`PAGE_BYTES`] plus decompressed body size
    /// (zero when sliced directly from the chunk buffer).
    pub(super) held: u64,
    /// Whether the page carries validated `OffsetIndex` bounds or is Data Page
    /// v2, allowing its final row to close at page end without reading ahead.
    pub(super) row_bounded: bool,
}

impl LeafPage {
    #[inline]
    pub(super) fn levels_left(&self) -> usize {
        self.slot.rows_left()
    }
}

/// Outcome of [`PageQueue::ensure_front_page_or_gap`].
pub(super) enum FrontPage {
    /// Front page is loaded with `levels_left() > 0`.
    Ready,
    /// Reached end of stream (after advancing through any trailing sparse gap).
    Eof,
    /// A sparse gap or skipped whole page reached the caller's target.
    ReachedTarget,
}

/// Queue of loaded [`LeafPage`] slots retained while repeated lookahead spans
/// multiple pages.
#[derive(Default)]
pub(super) struct PageQueue {
    loaded: VecDeque<LeafPage>,
    next_id: u64,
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
            .is_some_and(|p| p.row_bounded && p.levels_left() == 0)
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
            .is_some_and(|p| p.buffered == 0 && p.levels_left() == 0)
        {
            self.loaded.pop_front();
        }
    }

    /// Walks consecutive buffered page slices covering `start..end`, passing
    /// `(page, slice_start, slice_len)` to `f` before decrementing
    /// `page.buffered`, and drains exhausted pages before and after.
    #[inline]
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

    /// Ensures the front page holds unread levels, stepping `advanced` over
    /// sparse gaps accepted by `allow_gap` and whole data pages accepted by
    /// `skip_page`, and rejecting sparse pages positioned behind the cursor.
    #[inline]
    pub(super) fn ensure_front_page_or_gap(
        &mut self,
        stream: &mut PageHeaderStream,
        (base_row, target, num_rows): (u64, usize, u64),
        (advanced, level_stream, fresh): (&mut usize, &mut u64, &mut bool),
        mut allow_gap: impl FnMut(usize) -> bool,
        mut skip_page: impl FnMut(&DataHeader, usize) -> Option<usize>,
        mut load_page: impl FnMut(&mut PageHeaderStream, &DataHeader, (u64, u64)) -> Result<LeafPage>,
    ) -> Result<FrontPage> {
        loop {
            match self.loaded.front().map(LeafPage::levels_left) {
                Some(0) => {
                    self.loaded.pop_front();
                }
                Some(_) => return Ok(FrontPage::Ready),
                None => {
                    let Some(header) = stream.next_data_page()? else {
                        if stream.is_sparse() {
                            let rem = target - *advanced;
                            if rem > 0 && !allow_gap(rem) {
                                return Err(ParquetError::general_fmt(format_args!(
                                    "sparse page stream ended at row {} before requested row",
                                    base_row + *advanced as u64
                                )));
                            }
                            *advanced = target;
                        }
                        return Ok(FrontPage::Eof);
                    };
                    if header.rows == 0 {
                        continue;
                    }
                    let current_row = base_row + *advanced as u64;
                    let rem = target - *advanced;
                    let header = match stream.step_gap(
                        header,
                        current_row,
                        rem,
                        true,
                        true,
                        &mut allow_gap,
                    )? {
                        GapOutcome::Aligned(h) => h,
                        GapOutcome::Covered(adv) => {
                            *fresh = true;
                            *advanced += adv;
                            return Ok(FrontPage::ReachedTarget);
                        }
                        GapOutcome::Crossed { header, gap } => {
                            *fresh = true;
                            *advanced += gap;
                            header
                        }
                    };
                    let rem = target - *advanced;
                    if let Some(skipped_rows) = skip_page(&header, rem) {
                        *advanced += skipped_rows;
                        stream.record_page_skipped();
                        *level_stream += header.rows as u64;
                        *fresh = true;
                        if *advanced == target && base_row + (*advanced as u64) < num_rows {
                            return Ok(FrontPage::ReachedTarget);
                        }
                        continue;
                    }
                    let id = self.next_id;
                    let page = load_page(stream, &header, (*level_stream, id))?;
                    self.push_loaded(page);
                    return Ok(FrontPage::Ready);
                }
            }
        }
    }
}

/// Loads a repeated data page into a [`LeafPage`] backed by [`PageSlot`].
pub(super) fn load_repeated_page(
    stream: &mut PageHeaderStream,
    family: &mut dyn DynValueDecoder,
    header: &DataHeader,
    (max_rep, max_def): (u8, u8),
    sparse_dict_len: Option<u32>,
    (first, id): (u64, u64),
) -> Result<LeafPage> {
    let row_bounded = header.location.is_some() || matches!(header.kind, DataKind::V2 { .. });
    let (slot, body) = match sparse_dict_len {
        Some(dict_len) => PageSlot::open_dict_keys(
            stream,
            header.clone(),
            max_rep,
            max_def,
            0,
            dict_len,
            row_bounded,
        )?,
        None => {
            PageSlot::open_materialized(stream, family, header, max_rep, max_def, id, row_bounded)?
        }
    };
    Ok(LeafPage {
        slot,
        buffered: 0,
        first,
        carried_from: 0,
        id,
        held: PAGE_BYTES + body as u64,
        row_bounded,
    })
}

#[cfg(test)]
mod tests {
    use bytes::Bytes;
    use par1_format::page_header::{DataPageV1Header, encode_data_page_v1_header};
    use par1_format::types::{CompressionCodec, Encoding};

    use super::*;
    use crate::page::{Pages, SparsePage};

    fn sparse_page(first_row: u64, rows: u32) -> SparsePage {
        let body = vec![0u8; rows as usize * 4];
        let mut buf = Vec::new();
        encode_data_page_v1_header(
            &mut buf,
            &DataPageV1Header {
                uncompressed_size: body.len(),
                compressed_size: body.len(),
                crc: None,
                num_values: rows,
                encoding: Encoding::PLAIN,
                def_level_encoding: Encoding::RLE,
                rep_level_encoding: Encoding::RLE,
                statistics: None,
            },
        )
        .unwrap();
        buf.extend_from_slice(&body);
        SparsePage {
            page_ordinal: 1,
            file_offset: 64,
            first_row_index: first_row,
            row_count: u64::from(rows),
            bytes: Bytes::from(buf),
        }
    }

    fn sparse_stream(pages: Vec<SparsePage>) -> PageHeaderStream {
        PageHeaderStream::new(
            Pages::try_new_sparse(
                None,
                VecDeque::from(pages),
                CompressionCodec::UNCOMPRESSED,
                1 << 20,
                false,
            )
            .unwrap(),
        )
    }

    #[test]
    fn ensure_front_page_checks_sparse_gap_predicate_and_behind_cursor() {
        let mut queue = PageQueue::new();
        let mut stream = sparse_stream(vec![sparse_page(4, 2)]);
        let (mut advanced, mut level_stream, mut fresh) = (0, 0, false);
        let res = queue.ensure_front_page_or_gap(
            &mut stream,
            (0, 6, 6),
            (&mut advanced, &mut level_stream, &mut fresh),
            |_| false,
            |_, _| None,
            |_, _, _| unreachable!("gap rejection precedes page load"),
        );
        assert!(res.is_err());

        let mut stream = sparse_stream(vec![sparse_page(4, 2)]);
        let (mut advanced, mut level_stream, mut fresh) = (0, 0, false);
        let front = queue
            .ensure_front_page_or_gap(
                &mut stream,
                (0, 4, 6),
                (&mut advanced, &mut level_stream, &mut fresh),
                |_| true,
                |_, _| None,
                |_, _, _| unreachable!("covered gap precedes page load"),
            )
            .unwrap();
        assert!(matches!(front, FrontPage::ReachedTarget));
        assert_eq!(advanced, 4);

        let mut stream = sparse_stream(vec![sparse_page(4, 2)]);
        let (mut advanced, mut level_stream, mut fresh) = (0, 0, false);
        let behind = queue.ensure_front_page_or_gap(
            &mut stream,
            (6, 2, 8),
            (&mut advanced, &mut level_stream, &mut fresh),
            |_| true,
            |_, _| None,
            |_, _, _| unreachable!("behind-cursor page must be rejected"),
        );
        assert!(behind.is_err());

        let mut stream = sparse_stream(Vec::new());
        let (mut advanced, mut level_stream, mut fresh) = (0, 0, false);
        let eof = queue.ensure_front_page_or_gap(
            &mut stream,
            (0, 2, 2),
            (&mut advanced, &mut level_stream, &mut fresh),
            |_| false,
            |_, _| None,
            |_, _, _| unreachable!("empty stream has no page to load"),
        );
        assert!(eof.is_err());
    }
}
