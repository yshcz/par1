//! Row-aligned (`max_rep == 0`) leaf column cursors ([`RowAlignedLeaf`] for
//! flat leaves parameterized on [`Required`] / [`Bitmask`], and
//! [`RawLevelLeaf`] for non-repeated nested leaves) over the shared non-generic
//! page-slot driver ([`LeafCore`]).

use par1_format::errors::{ParquetError, Result};
use par1_ir::IrColumn;
use par1_ir::bit::UnalignedBitChunk;
use par1_ir::bitmap::BitBuilder;
use par1_ir::buffer::ColumnPool;
use par1_kernel::levels::LevelDecoder;

use super::header::{
    ChunkRows, GapOutcome, PageHeaderStream, no_row_read, validate_sparse_location,
};
use super::mask::{copy_selected_bytes, count_mask_runs};
use super::slot::{
    DataDecoders, DataPage, DictKeysPage, LevelScratch, LevelsPage, MaskedScratch, PageSlot,
    PageStage, ParsedPage, SlotValuesSink, StreamPage, decode_masked_slot_slice, emit_slot_values,
    extract_owned_stream_levels, skip_slot_values, take_slot_values,
};
use super::sparse_dict::{SparseDictHint, flush_pending_dict, push_dict_key_slots};
use crate::page::{DataHeader, PageBuffer, PageMetrics, Pages, PinnedPage, SparsePage, v2_levels};
use crate::selection::MaskSlice;
use crate::value::bytes::Views;
use crate::value::extent::PageExtent;
use crate::value::{
    Batch, BufMode, DynValueDecoder, MAX_RESERVE, PageCtl, PendingSparseDict, Slots, rest,
};

/// Minimum average selected run length before switching from masked value
/// decoding to per-run skip-and-decode across both flat and non-repeated nested
/// leaves.
pub(super) const CLUSTERED_RUN_MIN: usize = 32;

/// Level buffers retaining room above this threshold and above four times their
/// active length are shrunk.
pub(crate) const KEEP_LEVEL_BYTES: usize = 1 << 20;

/// Shrinks a reused raw level buffer when capacity outgrows active usage.
#[inline]
pub(crate) fn shrink_level_buf(buf: &mut Vec<u8>, keep_len: usize) {
    if buf.capacity() > KEEP_LEVEL_BYTES.max(keep_len.saturating_mul(4)) {
        buf.shrink_to(keep_len.saturating_mul(2));
    }
}

/// Options governing [`LeafCore::skip_rows_with`].
#[derive(Clone, Copy)]
pub(crate) struct SkipMode {
    /// Keep partially skipped unopened pages in [`PageStage::Parsed`].
    pub(crate) defer_unopened: bool,
    /// Advance level/value decoders even when skipping straight to page end.
    pub(crate) skip_tail_values: bool,
    /// Only treat `header.location` offsets as sparse gaps on sparse readers.
    pub(crate) only_if_sparse: bool,
}

impl SkipMode {
    pub(super) const FLAT_EAGER: Self = Self {
        defer_unopened: false,
        skip_tail_values: true,
        only_if_sparse: false,
    };
    pub(super) const FLAT_DEFERRED: Self = Self {
        defer_unopened: true,
        skip_tail_values: true,
        only_if_sparse: false,
    };
    pub(super) const NESTED: Self = Self {
        defer_unopened: true,
        skip_tail_values: false,
        only_if_sparse: true,
    };
}

/// Non-generic state and 5-stage [`PageSlot`] lifecycle driver embedded inside
/// every [`RowAlignedLeaf`], keeping page staging and raw-page filter offload
/// monomorphization-free.
pub(crate) struct LeafCore {
    pub(crate) stream: PageHeaderStream,
    pub(crate) values: Box<dyn DynValueDecoder>,
    /// True for top-level `Null`-typed flat leaves: reads, skips, and
    /// nullability predicates advance solely on data-page header row counts.
    pub(crate) is_null_only: bool,
    pub(crate) page: Option<PageSlot>,
    next_id: u64,
    /// Last materialized page id retained zero-copy for non-view leaves; view
    /// columns track page sharing inside [`Views`].
    pub(crate) shared_page: Option<u64>,
    /// Maximum definition level paired with the reusable validity scratch.
    pub(crate) levels: LevelScratch,
    /// Scratch buffer for unpacked dictionary indices during selection/filtering.
    pub(crate) scratch_keys: Vec<u32>,
    /// Scratch buffer for dense dictionary evaluation on nullable pages.
    pub(crate) scratch_dense: BitBuilder,
    /// Surviving dictionary keys and validity staged across sparse runs/pages.
    pub(crate) pending_dict: PendingSparseDict,
    pub(crate) batch: Batch,
    pub(crate) rows: ChunkRows,
}

impl LeafCore {
    pub(crate) fn new(
        pages: Pages,
        rows: u64,
        max_def: u8,
        values: Box<dyn DynValueDecoder>,
        is_null_only: bool,
    ) -> Self {
        Self {
            stream: PageHeaderStream::new(pages),
            values,
            is_null_only,
            page: None,
            next_id: 0,
            shared_page: None,
            levels: LevelScratch::new(max_def),
            scratch_keys: Vec::new(),
            scratch_dense: BitBuilder::new(0),
            pending_dict: PendingSparseDict::default(),
            batch: Batch::default(),
            rows: ChunkRows::new(rows),
        }
    }

    #[inline]
    pub(super) fn open_slot_sink(
        &mut self,
        prefer_cached: bool,
        buf_mode: BufMode,
        retain_cursor: bool,
    ) -> (&mut PageSlot, SlotValuesSink<'_>) {
        let slot = self.page.as_mut().expect("open page slot present");
        let sink = SlotValuesSink {
            family: self.values.as_mut(),
            stream: &mut self.stream,
            batch: &mut self.batch,
            scratch: self.levels.bits_mut(),
            pending_dict: &mut self.pending_dict,
            prefer_cached,
            buf_mode,
            retain_cursor,
        };
        (slot, sink)
    }

    /// Advances the open page slot and chunk row counters by `k`, retiring the
    /// slot if it is now exhausted.
    #[inline]
    pub(crate) fn advance_open_page(&mut self, k: usize) -> Result<()> {
        self.page.as_mut().expect("open page present").advance(k);
        self.rows.advance(k);
        self.retire_page_if_empty()?;
        Ok(())
    }

    /// Retires the open [`PageSlot`] if all of its rows have been consumed.
    #[inline]
    pub(crate) fn retire_page_if_empty(&mut self) -> Result<bool> {
        if self.page.as_ref().is_some_and(PageSlot::is_exhausted) {
            self.retire_page_now()?;
            return Ok(true);
        }
        Ok(false)
    }

    /// Immediately retires the open [`PageSlot`], recording `pages_skipped` for
    /// skipped `Parsed` pages and finishing any `Decompressing` stream that
    /// requires full-stream verification.
    pub(crate) fn retire_page_now(&mut self) -> Result<()> {
        if let Some(page) = self.page.take() {
            page.finish(&mut self.stream.pages)?;
        }
        Ok(())
    }

    /// Returns an untouched [`PageStage::Parsed`] header back to the stream
    /// stash so read-only peeks leave page staging unchanged.
    pub(crate) fn stash_untouched_parsed(&mut self) {
        if self
            .page
            .as_ref()
            .is_some_and(|p| p.rows_consumed == 0 && matches!(p.stage, PageStage::Parsed(_)))
        {
            let PageStage::Parsed(parsed) = self.page.take().expect("checked").stage else {
                unreachable!()
            };
            self.stream.stash(parsed.header);
        }
    }

    /// Flushes any non-null value skips deferred on the open materialized slot.
    pub(crate) fn flush_deferred_value_skips(&mut self) -> Result<()> {
        if let Some(data) = self.page.as_mut().and_then(PageSlot::as_materialized_mut) {
            data.flush_skips(self.values.as_mut())?;
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn flush_pending_dict(
        &mut self,
        prefer_cached: bool,
        retain_cursor: bool,
    ) -> Result<()> {
        flush_pending_dict(
            &mut self.pending_dict,
            self.values.as_mut(),
            &mut self.stream,
            &mut self.batch,
            prefer_cached,
            retain_cursor,
        )
    }

    /// Loads a dictionary-encoded data page into [`PageStage::DictKeysOpened`]
    /// without decoding the value decoder's own dictionary representation.
    pub(crate) fn load_dict_keys_only(
        &mut self,
        header: DataHeader,
        rows_consumed: usize,
        dict_len: u32,
    ) -> Result<()> {
        debug_assert!(self.page.is_none());
        let resolved_len = if dict_len == 0 {
            self.stream.dictionary.header().map_or(0, |h| h.num_values)
        } else {
            dict_len
        };
        let (slot, _) = PageSlot::open_dict_keys(
            &mut self.stream,
            header,
            0,
            self.levels.max_def(),
            rows_consumed,
            resolved_len,
            false,
        )?;
        self.page = Some(slot);
        Ok(())
    }

    /// Promotes any non-materialized [`PageStage`] into
    /// [`PageStage::Materialized`] positioned at the exact row cursor, reusing
    /// an already-decompressed `DictKeysOpened` buffer without re-decompressing.
    pub(crate) fn materialize_page(&mut self) -> Result<()> {
        if self.page.as_ref().is_none_or(PageSlot::is_materialized) {
            return Ok(());
        }
        if self.retire_page_if_empty()? {
            return Ok(());
        }
        let page = self.page.take().expect("checked Some above");
        let rows_consumed = page.rows_consumed;
        match page.stage {
            PageStage::Materialized(_) => unreachable!(),
            PageStage::Parsed(ParsedPage { header, .. })
            | PageStage::LevelsOpened(LevelsPage { header, .. }) => {
                self.load(&header)?;
                if rows_consumed > 0 {
                    let loaded = self.page.as_mut().expect("load sets Materialized");
                    let data = loaded
                        .as_materialized_mut()
                        .expect("load sets Materialized");
                    let dense = self.levels.count_valid(data.levels_mut(), rows_consumed)?;
                    if dense > 0 {
                        self.values.skip(data.values_mut(), dense)?;
                    }
                    loaded.advance(rows_consumed);
                }
            }
            PageStage::DictKeysOpened(DictKeysPage {
                header,
                pinned,
                values_consumed,
                values_start,
                ..
            }) => {
                // SAFETY: `open_values` builds decoders borrowing only from
                // `data` inside `DataDecoders`, never leaking the `'static`
                // slice; `try_map` drops `dk` before the buffer on error.
                let pinned = unsafe {
                    pinned.try_map(|dk, data| {
                        let section = rest(data, values_start);
                        let mut values = self.values.open_values(
                            header.encoding,
                            section,
                            &mut self.stream.dictionary,
                            &mut self.stream.pages,
                        )?;
                        if let Some(val_indices) =
                            self.values.dictionary_indices_mut(values.as_mut())
                        {
                            *val_indices = dk.indices;
                        } else if values_consumed > 0 {
                            self.values.skip(values.as_mut(), values_consumed)?;
                        }
                        Ok::<_, ParquetError>(DataDecoders {
                            rep: dk.rep,
                            levels: dk.levels,
                            values,
                        })
                    })?
                };
                let id = self.next_id;
                self.next_id += 1;
                self.page = Some(PageSlot::materialized(
                    header.rows,
                    rows_consumed,
                    DataPage {
                        pinned,
                        values_start,
                        id,
                        deferred_value_skips: 0,
                    },
                ));
            }
            PageStage::Decompressing(StreamPage {
                header,
                mut stream,
                values_start,
                val_pos,
                deferred_value_skips,
                ..
            }) => {
                stream.finish()?;
                let buffer = stream.into_page_buffer()?;
                let id = self.next_id;
                self.next_id += 1;
                self.load_buffer_with_id(&header, buffer, header.rows, rows_consumed, id)?;
                let data = self
                    .page
                    .as_mut()
                    .and_then(PageSlot::as_materialized_mut)
                    .expect("load_buffer_with_id sets Materialized");
                if rows_consumed > 0 && self.levels.is_nullable() {
                    data.levels_mut().skip(rows_consumed)?;
                }
                if let Some((_, pos)) = self.values.plain_mut(data.values_mut()) {
                    debug_assert!(val_pos >= values_start);
                    *pos = val_pos - values_start;
                }
                data.deferred_value_skips = deferred_value_skips;
            }
        }
        Ok(())
    }

    /// Opens a compressed `PLAIN` data page in [`PageStage::Decompressing`] at
    /// `rows_consumed`, deferring skipped leading non-null values without
    /// decompressing any value bytes.
    pub(crate) fn open_plain_stream_at(
        &mut self,
        header: DataHeader,
        rows_consumed: usize,
    ) -> Result<bool> {
        let Some(mut stream) = self.stream.pages.begin_decompress(&header.body)? else {
            return Ok(false);
        };
        let (mut levels, values_start) =
            extract_owned_stream_levels(&mut stream, &header, self.levels.max_def())?;
        let deferred_value_skips = self
            .levels
            .count_valid(levels.decoder_mut(), rows_consumed)?;
        self.page = Some(PageSlot::decompressing(
            header,
            stream,
            levels,
            values_start,
            rows_consumed,
            deferred_value_skips,
        ));
        Ok(true)
    }

    /// Loads a Data Page v2's uncompressed definition levels into
    /// [`PageStage::LevelsOpened`] without decompressing its value payload.
    pub(crate) fn load_v2_levels_only(
        &mut self,
        header: DataHeader,
        rep_levels_len: usize,
        def_levels_len: usize,
        rows_consumed: usize,
    ) -> Result<()> {
        debug_assert!(self.page.is_none());
        let buffer = self.stream.pages.v2_raw_body(&header.body)?;
        let max_def = self.levels.max_def();
        // SAFETY: `LevelDecoder` stores only slices borrowed from `data` inside
        // the returned `PinnedPage`, never leaking the `'static` reference.
        let levels = unsafe {
            PinnedPage::try_new(buffer, |data| {
                let (_, def, _) = v2_levels(data, rep_levels_len, def_levels_len)?;
                let mut levels = LevelDecoder::rle(def, max_def)?;
                if rows_consumed > 0 && max_def > 0 {
                    levels.skip(rows_consumed)?;
                }
                Ok::<_, ParquetError>(levels)
            })?
        };
        self.page = Some(PageSlot::levels_opened(header, levels, rows_consumed));
        Ok(())
    }

    pub(super) fn load(&mut self, header: &DataHeader) -> Result<()> {
        self.page = None;
        let id = self.next_id;
        self.next_id += 1;
        let (slot, _) = PageSlot::open_materialized(
            &mut self.stream,
            self.values.as_mut(),
            header,
            0,
            self.levels.max_def(),
            id,
            false,
        )?;
        self.page = Some(slot);
        Ok(())
    }

    fn load_buffer_with_id(
        &mut self,
        header: &DataHeader,
        buffer: PageBuffer,
        total_rows: usize,
        rows_consumed: usize,
        id: u64,
    ) -> Result<()> {
        self.page = None;
        let max_def = self.levels.max_def();
        let slot = PageSlot::from_buffer(
            &mut self.stream,
            self.values.as_mut(),
            header,
            buffer,
            (0, max_def),
            (total_rows, rows_consumed, id),
            false,
        )?;
        self.page = Some(slot);
        Ok(())
    }

    /// Ensures `self.page` is loaded in either `DictKeysOpened` (when
    /// `sparse_hint` qualifies) or `Materialized`, returning `Ok(false)` at EOF.
    fn ensure_loaded_for_nested(&mut self, sparse_hint: SparseDictHint) -> Result<bool> {
        loop {
            if self.retire_page_if_empty()? {
                continue;
            }
            if self.page.is_none() {
                let Some(header) = self.stream.next_non_empty(self.rows.cursor, true)? else {
                    return Ok(false);
                };
                self.page = Some(PageSlot::parsed(header, 0, true));
            }
            let page = self.page.as_ref().expect("installed above");
            match &page.stage {
                PageStage::DictKeysOpened(_) | PageStage::Materialized(_) => return Ok(true),
                PageStage::Parsed(_) | PageStage::LevelsOpened(_) => {
                    let header = page.unmaterialized_header().expect("checked");
                    if let Some(dict_len) = sparse_hint.dict_len_for_header(
                        header,
                        &self.stream.dictionary,
                        self.values.supports_sparse_dict(),
                    ) {
                        let old = self.page.take().expect("checked");
                        let rows_consumed = old.rows_consumed;
                        let (PageStage::Parsed(ParsedPage { header, .. })
                        | PageStage::LevelsOpened(LevelsPage { header, .. })) = old.stage
                        else {
                            unreachable!()
                        };
                        self.load_dict_keys_only(header, rows_consumed, dict_len)?;
                    } else {
                        self.materialize_page()?;
                    }
                }
                PageStage::Decompressing(_) => self.materialize_page()?,
            }
        }
    }

    /// Advances an all-null flat column solely via data-page header row counts.
    /// When `skipping` is true, whole data pages skipped without exposing any
    /// row are counted in `pages_skipped`; normal reads and partial skips are
    /// not.
    pub(crate) fn advance_null_only(&mut self, n: usize, skipping: bool) -> Result<usize> {
        let n = self.rows.clamp(n);
        let mut done = 0usize;
        while done < n {
            if self.retire_page_if_empty()? {
                continue;
            }
            if self.page.is_none() {
                let Some(header) = self.stream.next_data_page()? else {
                    if skipping && self.stream.is_sparse() {
                        let rem = n - done;
                        done += rem;
                        self.rows.advance(rem);
                    }
                    break;
                };
                let header = match self.stream.step_gap(
                    header,
                    self.rows.cursor,
                    n - done,
                    false,
                    true,
                    |_| skipping,
                )? {
                    GapOutcome::Aligned(h) => h,
                    GapOutcome::Covered(adv) => {
                        done += adv;
                        self.rows.advance(adv);
                        break;
                    }
                    GapOutcome::Crossed { header, gap } => {
                        done += gap;
                        self.rows.advance(gap);
                        header
                    }
                };
                if skipping && header.rows <= n - done {
                    done += header.rows;
                    self.rows.advance(header.rows);
                    self.stream.record_page_skipped();
                } else if header.rows > 0 {
                    self.page = Some(PageSlot::parsed(header, 0, false));
                }
                continue;
            }
            let k = (n - done).min(self.page.as_ref().expect("installed above").rows_left());
            self.advance_open_page(k)?;
            done += k;
        }
        Ok(done)
    }

    /// Skips `count` rows within the currently open `DictKeysOpened` or
    /// `Materialized` page and retires it if exhausted.
    fn skip_in_loaded_page(&mut self, count: usize) -> Result<()> {
        let page = self.page.as_mut().expect("open page present");
        if count < page.rows_left() {
            let levels = page.levels_mut().expect("loaded page has levels");
            let dense = self.levels.count_valid(levels, count)?;
            skip_slot_values(self.values.as_mut(), page, dense)?;
        }
        self.advance_open_page(count)
    }

    /// Skips up to `n` rows according to `mode`, bypassing whole unopened pages
    /// without decompression.
    pub(crate) fn skip_rows_with(&mut self, n: usize, mode: SkipMode) -> Result<usize> {
        if self.is_null_only {
            return self.advance_null_only(n, true);
        }
        let n = self.rows.clamp(n);
        let mut done = 0usize;
        while done < n {
            if self.retire_page_if_empty()? {
                continue;
            }
            if let Some(page) = self.page.as_mut()
                && !page.is_materialized()
            {
                let rows_left = page.rows_left();
                let k = (n - done).min(rows_left);
                if k < rows_left {
                    if let PageStage::LevelsOpened(p) = &mut page.stage {
                        if self.levels.is_nullable() {
                            p.levels.get_mut().skip(k)?;
                        }
                    } else if let Some(levels) = page.levels_mut() {
                        let dense = self.levels.count_valid(levels, k)?;
                        page.defer_or_skip_non_nulls(dense, false)?;
                    }
                }
                self.advance_open_page(k)?;
                done += k;
                continue;
            }

            if self.page.is_none() {
                let Some(header) = self.stream.next_data_page()? else {
                    if self.stream.is_sparse() {
                        let rem = n - done;
                        done += rem;
                        self.rows.advance(rem);
                    }
                    break;
                };
                let header = match self.stream.step_gap(
                    header,
                    self.rows.cursor,
                    n - done,
                    mode.only_if_sparse,
                    true,
                    |_| true,
                )? {
                    GapOutcome::Aligned(h) => h,
                    GapOutcome::Covered(adv) => {
                        done += adv;
                        self.rows.advance(adv);
                        break;
                    }
                    GapOutcome::Crossed { header, gap } => {
                        done += gap;
                        self.rows.advance(gap);
                        header
                    }
                };
                if header.rows <= n - done {
                    done += header.rows;
                    self.rows.advance(header.rows);
                    self.stream.record_page_skipped();
                } else if mode.defer_unopened {
                    let k = n - done;
                    self.page = Some(PageSlot::parsed(header, k, true));
                    done += k;
                    self.rows.advance(k);
                } else {
                    self.load(&header)?;
                }
                continue;
            }

            let page_rows = self.page.as_ref().expect("checked").rows_left();
            let k = (n - done).min(page_rows);
            if k < page_rows || mode.skip_tail_values {
                self.flush_deferred_value_skips()?;
                let Some(data) = self.page.as_mut().and_then(PageSlot::as_materialized_mut) else {
                    break;
                };
                let dense = self.levels.count_valid(data.levels_mut(), k)?;
                if dense > 0 {
                    self.values.skip(data.values_mut(), dense)?;
                }
            }
            self.advance_open_page(k)?;
            done += k;
        }
        Ok(done)
    }

    #[inline]
    pub(crate) fn skip_rows_deferred(&mut self, n: usize) -> Result<usize> {
        self.skip_rows_with(n, SkipMode::FLAT_DEFERRED)
    }

    pub(super) fn finish_batch(
        &mut self,
        compact_views: bool,
        keep_nulls: bool,
    ) -> Result<IrColumn> {
        let (len, nulls) = self.batch.take_ir();
        let nulls = nulls.filter(|_| keep_nulls);
        let col = if compact_views {
            self.values.finish_selected_ir(nulls)?
        } else {
            self.values.finish_ir(nulls)?
        };
        debug_assert_eq!(col.len(), len);
        Ok(col)
    }

    pub(crate) fn prepare_pool(&mut self, pool: &mut ColumnPool<'_>) {
        self.values.prepare_pool(pool);
        self.batch.prepare_pool(pool);
    }

    pub(crate) fn release_pool(&mut self, pool: &mut ColumnPool<'_>) {
        self.values.release_pool(pool);
        self.batch.release_pool(pool);
    }

    #[inline]
    pub(crate) fn rows_left(&self) -> u64 {
        self.rows.left
    }

    pub(crate) fn take_page_metrics(&mut self) -> PageMetrics {
        self.stream.take_metrics()
    }

    pub(crate) fn push_sparse_pages(&mut self, pages: Vec<SparsePage>) {
        self.stream.extend_pages(pages);
    }

    #[cfg(test)]
    pub(crate) fn page_address(&self) -> Option<usize> {
        self.page.as_ref().and_then(PageSlot::page_address)
    }
}

/// Reads `want` rows directly from a materialized [`PageSlot`], returning how
/// many rows were read (fewer only if offsets would overflow or a batch byte
/// cap was reached).
pub(super) fn read_page_on(
    page: &mut PageSlot,
    decoder: &mut dyn DynValueDecoder,
    scratch: &mut BitBuilder,
    batch: &mut Batch,
    nullable: bool,
    want: usize,
    buf_mode: BufMode,
) -> Result<usize> {
    let total_rows = page.total_rows;
    let rows_consumed = &mut page.rows_consumed;
    let PageStage::Materialized(data) = &mut page.stage else {
        return Ok(0);
    };
    let (decoders, buffer) = data.pinned.split_mut();
    let mut ctl = PageCtl {
        buffer,
        values_start: data.values_start,
        id: data.id,
        rows_left: total_rows - *rows_consumed,
        buf_mode,
    };

    if !nullable {
        let t = decoder.dense(decoders.values.as_mut(), &ctl, want)?;
        *rows_consumed += t;
        batch.valid(t);
        return Ok(t);
    }

    let saved = decoders.levels.clone();
    let m = decoders.levels.skip_max_runs(want)?;
    let mut done = 0;
    if m > 0 {
        let t = decoder.dense(decoders.values.as_mut(), &ctl, m)?;
        *rows_consumed += t;
        batch.valid(t);
        done = t;
        if t < m {
            decoders.levels = saved;
            decoders.levels.skip(t)?;
            return Ok(done);
        }
    }

    let tail = want - m;
    if tail == 0 {
        return Ok(done);
    }

    ctl.rows_left = total_rows - *rows_consumed;
    let saved = decoders.levels.clone();
    scratch.truncate(0);
    let nulls = decoders.levels.decode_validity(tail, scratch)?;
    let valid = tail - nulls;
    let rows = if nulls == 0 {
        decoder.dense(decoders.values.as_mut(), &ctl, tail)?
    } else if valid == 0 {
        decoder.nulls(tail)?;
        tail
    } else {
        let slots = Slots {
            bits: scratch.as_slice(),
            len: tail,
            valid,
        };
        decoder.spaced(decoders.values.as_mut(), &ctl, &slots)?
    };

    if rows < tail {
        decoders.levels = saved;
        decoders.levels.skip(rows)?;
    }
    if nulls == 0 {
        batch.valid(rows);
    } else if valid == 0 {
        batch.null(rows);
    } else {
        let bits = scratch.as_slice();
        let valid = match rows == tail {
            true => valid,
            false => UnalignedBitChunk::new(bits, 0, rows).count_ones(),
        };
        batch.bits(bits, rows, valid);
    }
    *rows_consumed += rows;
    debug_assert!(*rows_consumed <= total_rows);
    Ok(done + rows)
}

/// Zero-cost definition-level sink parameterizing [`RowAlignedLeaf`].
pub(crate) trait DefSink {
    /// Whether pages carry Parquet definition levels (`max_def > 0`).
    const HAS_LEVELS: bool;

    /// Reads up to `want` rows from the currently materialized [`PageSlot`].
    fn read_page(&mut self, core: &mut LeafCore, want: usize, buf_mode: BufMode) -> Result<usize>;

    /// Collects a selected contiguous run of `run_len` dictionary keys from an
    /// open [`PageStage::DictKeysOpened`] slot into `core.pending_dict`.
    fn collect_dict_run(&mut self, core: &mut LeafCore, run_len: usize, bound: u32) -> Result<()>;
}

/// Definition-level sink for required flat leaves (`max_def == 0`): decodes no
/// levels.
pub(crate) struct Required;

impl DefSink for Required {
    const HAS_LEVELS: bool = false;

    #[inline]
    fn read_page(&mut self, core: &mut LeafCore, want: usize, buf_mode: BufMode) -> Result<usize> {
        let Some(page) = core.page.as_mut() else {
            return Ok(0);
        };
        read_page_on(
            page,
            core.values.as_mut(),
            core.levels.bits_mut(),
            &mut core.batch,
            false,
            want,
            buf_mode,
        )
    }

    #[inline]
    fn collect_dict_run(&mut self, core: &mut LeafCore, run_len: usize, bound: u32) -> Result<()> {
        let PageStage::DictKeysOpened(dk) = &mut core.page.as_mut().expect("open page").stage
        else {
            unreachable!("caller verified DictKeysOpened");
        };
        let (_, indices, values_consumed) = dk.split_mut();
        *values_consumed += push_dict_key_slots(
            indices,
            bound,
            run_len,
            run_len,
            &[],
            &mut core.pending_dict,
        )?;
        Ok(())
    }
}

/// Definition-level sink for nullable flat leaves (`max_def >= 1`, where only
/// `def == max_def` validity bits are needed).
pub(crate) struct Bitmask;

impl DefSink for Bitmask {
    const HAS_LEVELS: bool = true;

    #[inline]
    fn read_page(&mut self, core: &mut LeafCore, want: usize, buf_mode: BufMode) -> Result<usize> {
        let Some(page) = core.page.as_mut() else {
            return Ok(0);
        };
        read_page_on(
            page,
            core.values.as_mut(),
            core.levels.bits_mut(),
            &mut core.batch,
            true,
            want,
            buf_mode,
        )
    }

    #[inline]
    fn collect_dict_run(&mut self, core: &mut LeafCore, run_len: usize, bound: u32) -> Result<()> {
        let PageStage::DictKeysOpened(dk) = &mut core.page.as_mut().expect("open page").stage
        else {
            unreachable!("caller verified DictKeysOpened");
        };
        let (levels, indices, values_consumed) = dk.split_mut();
        let k = levels.skip_max_runs(run_len)?;
        if k > 0 {
            *values_consumed +=
                push_dict_key_slots(indices, bound, k, k, &[], &mut core.pending_dict)?;
        }
        let rem = run_len - k;
        if rem > 0 {
            let scratch = core.levels.bits_mut();
            scratch.truncate(0);
            let nulls = levels.decode_validity(rem, scratch)?;
            *values_consumed += push_dict_key_slots(
                indices,
                bound,
                rem,
                rem - nulls,
                scratch.as_slice(),
                &mut core.pending_dict,
            )?;
        }
        Ok(())
    }
}

/// Definition-level state for non-repeated nested leaves (`max_rep == 0`),
/// lazily capturing raw `u8` definition levels once a level below `max_def` is
/// observed so struct assembly can distinguish null leaf slots from null
/// enclosing structs.
struct RawLevels {
    max_def: u8,
    slot_def: u8,
    nullable: bool,
    row_bits: u64,
    /// Raw definition levels of the last dense read, or scratch storage during
    /// masked selective decoding.
    def: Vec<u8>,
    /// Accumulated surviving definition levels during an active selective read.
    sel_def: Vec<u8>,
    len: usize,
    at_max: usize,
    rows: usize,
    all_max: bool,
    retained_bytes: u64,
    selected_active: bool,
    compact_views: bool,
    buf_mode: BufMode,
    sparse_hint: SparseDictHint,
    scratch: MaskedScratch,
    #[cfg(test)]
    decoded: u64,
}

impl RawLevels {
    fn new(max_def: u8, slot_def: u8, nullable: bool, row_bits: u64, total_rows: u64) -> Self {
        Self {
            max_def,
            slot_def,
            nullable,
            row_bits,
            def: Vec::new(),
            sel_def: Vec::new(),
            len: 0,
            at_max: 0,
            rows: 0,
            all_max: false,
            retained_bytes: 0,
            selected_active: false,
            compact_views: false,
            buf_mode: BufMode::Auto,
            sparse_hint: SparseDictHint {
                initial_rows_left: total_rows,
                ..SparseDictHint::default()
            },
            scratch: MaskedScratch::new(),
            #[cfg(test)]
            decoded: 0,
        }
    }

    #[inline]
    fn record_rows(&mut self, rows: usize, valid: usize) {
        self.len += rows;
        self.at_max += valid;
        self.rows += rows;
    }

    #[inline]
    fn finish_selected_step(&mut self, taken_rows: usize) {
        let add = (taken_rows as u64)
            .saturating_mul(self.row_bits)
            .div_ceil(8);
        self.retained_bytes = self.retained_bytes.saturating_add(add);
        #[cfg(test)]
        {
            self.decoded += taken_rows as u64;
        }
    }
}

fn take_raw_levels_from_open(
    core: &mut LeafCore,
    raw: &mut RawLevels,
    take: usize,
    prefer_cached: bool,
    buf_mode: BufMode,
    retain_cursor: bool,
) -> Result<usize> {
    let max_def = raw.max_def;
    let slot_def = raw.slot_def;
    let prefix_len = raw.len;
    let def_buf = if raw.selected_active {
        &mut raw.sel_def
    } else {
        &mut raw.def
    };
    let (slot, mut sink) = core.open_slot_sink(prefer_cached, buf_mode, retain_cursor);
    let valid = if raw.all_max {
        let k = slot
            .levels_mut()
            .expect("loaded slot has levels")
            .skip_max_runs(take)?;
        if k == take {
            emit_slot_values(slot, 0, take, take, &mut sink)?;
            take
        } else {
            def_buf.resize(prefix_len + k, max_def);
            slot.levels_mut()
                .expect("loaded slot has levels")
                .decode(take - k, def_buf)?;
            raw.all_max = false;
            take_slot_values(
                slot,
                0,
                take,
                &def_buf[prefix_len..],
                (max_def, slot_def),
                &mut sink,
            )?
        }
    } else {
        let at = def_buf.len();
        if max_def > 0 {
            slot.levels_mut()
                .expect("loaded slot has levels")
                .decode(take, def_buf)?;
        }
        let def = def_buf.get(at..).unwrap_or_default();
        take_slot_values(slot, 0, take, def, (max_def, slot_def), &mut sink)?
    };
    raw.record_rows(take, valid);
    Ok(valid)
}

/// Column-chunk cursor for non-repeated (`max_rep == 0`) flat leaves,
/// specialized on [`DefSink`].
pub(crate) struct RowAlignedLeaf<S: DefSink> {
    pub(crate) core: LeafCore,
    pub(crate) sink: S,
}

impl<S: DefSink> RowAlignedLeaf<S> {
    pub(crate) fn new(core: LeafCore, sink: S) -> Self {
        Self { core, sink }
    }

    pub(super) fn choose_page_buf_mode(
        &mut self,
        page_id: u64,
        compact_views: bool,
        want: usize,
        total_rows: usize,
        page_bytes: usize,
    ) -> BufMode {
        match self.core.values.as_views() {
            Some(views) => {
                let mode = views.page_buf_mode(
                    Some(page_id),
                    compact_views,
                    want,
                    want,
                    total_rows,
                    page_bytes,
                );
                if !compact_views {
                    views.mark_page_shared(page_id);
                }
                mode
            }
            None => Views::choose_unbudgeted_buf_mode(
                &mut self.core.shared_page,
                page_id,
                compact_views,
                want,
                total_rows,
                page_bytes,
            ),
        }
    }

    pub(super) fn choose_extent_buf_mode(
        &mut self,
        demand: &PageExtent<'_>,
        page_id: u64,
        compact_views: bool,
        total_rows: usize,
        page_bytes: usize,
    ) -> BufMode {
        match self.core.values.as_views() {
            Some(views) if compact_views => {
                views.acquire_extent_buf_mode(demand, page_id, total_rows, page_bytes)
            }
            Some(views) => {
                views.mark_page_shared(page_id);
                BufMode::Auto
            }
            None => {
                if !compact_views {
                    self.core.shared_page = Some(page_id);
                }
                BufMode::Auto
            }
        }
    }

    /// Reads up to `n` contiguous rows of a flat leaf (`Required` or `Bitmask`).
    pub(crate) fn read_rows_with(&mut self, n: usize, compact_views: bool) -> Result<IrColumn> {
        if self.core.is_null_only {
            let rows = self.core.advance_null_only(n, false)?;
            return Ok(IrColumn::from_null(rows));
        }
        let n = self.core.rows.clamp(n).min(self.core.values.max_rows());
        let reserve = n.min(MAX_RESERVE);
        self.core.values.reserve(reserve)?;
        self.core.batch.capacity = reserve;
        let mut done = 0usize;
        while done < n {
            if self.core.retire_page_if_empty()? {
                continue;
            }
            if self
                .core
                .page
                .as_ref()
                .is_some_and(|p| !p.is_materialized())
            {
                self.core.materialize_page()?;
                continue;
            }
            self.core.flush_deferred_value_skips()?;
            if self.core.page.is_none() {
                match self.core.stream.next_data_page()? {
                    Some(header) => {
                        validate_sparse_location(&header, self.core.rows.cursor)?;
                        self.core.load(&header)?;
                    }
                    None => break,
                }
                continue;
            }
            let (want, total_rows, page_id, page_bytes) = {
                let page = self.core.page.as_mut().expect("materialized above");
                let want = (n - done).min(page.rows_left());
                let total_rows = page.total_rows;
                let data = page.as_materialized_mut().expect("materialized above");
                (want, total_rows, data.id, data.buffer().len())
            };
            let pack_mode =
                self.choose_page_buf_mode(page_id, compact_views, want, total_rows, page_bytes);
            let got = self.sink.read_page(&mut self.core, want, pack_mode)?;
            if compact_views
                && pack_mode == BufMode::Pin
                && let Some(views) = self.core.values.as_views()
            {
                views.record_page_pin(page_id, page_bytes, got, total_rows);
            }
            done += got;
            self.core.rows.advance(got);
            if got < want {
                break;
            }
        }
        if done == 0 && n > 0 {
            return Err(no_row_read(self.core.rows.left));
        }
        self.core.finish_batch(compact_views, true)
    }
}

/// Column-chunk cursor for non-repeated (`max_rep == 0`) nested leaves,
/// pairing [`LeafCore`] directly with raw `u8` definition-level buffering.
pub(crate) struct RawLevelLeaf {
    pub(crate) core: LeafCore,
    raw: RawLevels,
}

impl RawLevelLeaf {
    pub(crate) fn new_raw(
        pages: Pages,
        rows: u64,
        max_def: u8,
        slot_def: u8,
        nullable: bool,
        row_bits: u64,
        values: Box<dyn DynValueDecoder>,
    ) -> Self {
        Self {
            core: LeafCore::new(pages, rows, max_def, values, false),
            raw: RawLevels::new(max_def, slot_def, nullable, row_bits, rows),
        }
    }

    pub(crate) fn begin_selected(
        &mut self,
        compact_views: bool,
        selected_rows: usize,
        window_rows: usize,
    ) {
        let raw = &mut self.raw;
        raw.sel_def.clear();
        if raw.sel_def.capacity() > KEEP_LEVEL_BYTES {
            raw.sel_def.shrink_to(KEEP_LEVEL_BYTES);
        }
        raw.len = 0;
        raw.at_max = 0;
        raw.rows = 0;
        raw.retained_bytes = 0;
        raw.all_max = raw.max_def > 0;
        raw.selected_active = true;
        raw.compact_views = compact_views;
        raw.buf_mode = Views::nested_buf_mode(compact_views, selected_rows, window_rows);
        raw.sparse_hint = SparseDictHint {
            compact_views,
            selected_rows,
            window_rows,
            initial_rows_left: self.core.rows.left,
        };
        self.core.pending_dict.clear();
    }

    pub(crate) fn take_selected(&mut self, n: usize) -> Result<usize> {
        let n = self.core.rows.clamp(n);
        let prefer_cached = !self.raw.compact_views;
        let buf_mode = self.raw.buf_mode;
        let hint = self.raw.sparse_hint;
        let mut rows = 0usize;
        while rows < n {
            if !self.core.ensure_loaded_for_nested(hint)? {
                break;
            }
            let avail = self.core.page.as_ref().expect("loaded above").rows_left();
            let take = (n - rows).min(avail);
            take_raw_levels_from_open(
                &mut self.core,
                &mut self.raw,
                take,
                prefer_cached,
                buf_mode,
                true,
            )?;
            self.core.advance_open_page(take)?;
            rows += take;
        }
        self.raw.finish_selected_step(rows);
        Ok(rows)
    }

    /// Processes `mask` one page at a time, skipping whole unselected pages
    /// without decompression and switching to per-run skip-and-decode at the
    /// unified [`CLUSTERED_RUN_MIN`] cutoff (32 rows/run).
    pub(crate) fn take_selected_mask(&mut self, mask: MaskSlice<'_>) -> Result<usize> {
        let n = self.core.rows.clamp(mask.len());
        if n == 0 {
            return Ok(0);
        }
        let max_def = self.raw.max_def;
        let slot_def = self.raw.slot_def;
        let buf_mode = self.raw.buf_mode;
        let prefer_cached = !self.raw.compact_views;
        let hint = self.raw.sparse_hint;
        let start_cursor = self.core.rows.cursor;
        let mut row = 0usize;
        let mut taken_rows = 0usize;

        while row < n {
            if self.core.retire_page_if_empty()? {
                continue;
            }
            if self.core.page.is_none() {
                let Some(header) = self.core.stream.next_data_page()? else {
                    if self.core.stream.is_sparse() {
                        let rem = n - row;
                        if mask.any_in(row, rem) {
                            return Err(ParquetError::general_fmt(format_args!(
                                "sparse page stream ended at row {} with selected rows remaining",
                                self.core.rows.cursor
                            )));
                        }
                        row += rem;
                        self.core.rows.advance(rem);
                    }
                    break;
                };
                if header.rows == 0 {
                    continue;
                }
                let header = match self.core.stream.step_gap(
                    header,
                    self.core.rows.cursor,
                    n - row,
                    true,
                    true,
                    |gap_in_win| !mask.any_in(row, gap_in_win),
                )? {
                    GapOutcome::Aligned(h) => h,
                    GapOutcome::Covered(adv) => {
                        row += adv;
                        self.core.rows.advance(adv);
                        break;
                    }
                    GapOutcome::Crossed { header, gap } => {
                        row += gap;
                        self.core.rows.advance(gap);
                        header
                    }
                };
                if header.rows <= n - row && !mask.any_in(row, header.rows) {
                    row += header.rows;
                    self.core.rows.advance(header.rows);
                    self.core.stream.record_page_skipped();
                    continue;
                }
                self.core.page = Some(PageSlot::parsed(header, 0, true));
            }

            let span = self
                .core
                .page
                .as_ref()
                .expect("installed above")
                .rows_left()
                .min(n - row);
            let sub = mask.subslice(row, span);
            let Some(bounds) = sub.selected_bounds() else {
                self.core.skip_rows_with(span, SkipMode::NESTED)?;
                row += span;
                continue;
            };
            if bounds.start > 0 {
                self.core.skip_rows_with(bounds.start, SkipMode::NESTED)?;
            }
            let loaded = self.core.ensure_loaded_for_nested(hint)?;
            debug_assert!(loaded, "non-empty selected span within staged page");
            let active_len = bounds.len();
            let active_sub = sub.subslice(bounds.start, active_len);
            let sel_rows = active_sub.selected();
            if sel_rows == active_len {
                take_raw_levels_from_open(
                    &mut self.core,
                    &mut self.raw,
                    active_len,
                    prefer_cached,
                    buf_mode,
                    true,
                )?;
                self.core.advance_open_page(active_len)?;
            } else if max_def == 0 {
                let (slot, mut sink) = self.core.open_slot_sink(prefer_cached, buf_mode, true);
                decode_masked_slot_slice(
                    slot,
                    0,
                    active_sub,
                    None,
                    (0, slot_def),
                    &mut self.raw.scratch,
                    &mut sink,
                )?;
                self.raw.record_rows(sel_rows, sel_rows);
                self.core.advance_open_page(active_len)?;
            } else if sel_rows >= count_mask_runs(&active_sub).saturating_mul(CLUSTERED_RUN_MIN) {
                let mut page_pos = 0usize;
                for run in active_sub.runs_in(0, active_len) {
                    if run.start > page_pos {
                        self.core.skip_in_loaded_page(run.start - page_pos)?;
                    }
                    let run_len = run.end - run.start;
                    take_raw_levels_from_open(
                        &mut self.core,
                        &mut self.raw,
                        run_len,
                        prefer_cached,
                        buf_mode,
                        true,
                    )?;
                    self.core.advance_open_page(run_len)?;
                    page_pos = run.end;
                }
                if page_pos < active_len {
                    self.core.skip_in_loaded_page(active_len - page_pos)?;
                }
            } else {
                let raw = &mut self.raw;
                let (slot, mut sink) = self.core.open_slot_sink(prefer_cached, buf_mode, true);
                let k = if raw.all_max {
                    slot.levels_mut()
                        .expect("loaded slot has levels")
                        .skip_max_runs(active_len)?
                } else {
                    0
                };
                let sel_vals = if k == active_len {
                    decode_masked_slot_slice(
                        slot,
                        0,
                        active_sub,
                        None,
                        (max_def, slot_def),
                        &mut raw.scratch,
                        &mut sink,
                    )?
                } else {
                    raw.def.clear();
                    if k > 0 {
                        raw.def.resize(k, max_def);
                    }
                    slot.levels_mut()
                        .expect("loaded slot has levels")
                        .decode(active_len - k, &mut raw.def)?;
                    let def_slice = &raw.def[..active_len];
                    let sel_vals = decode_masked_slot_slice(
                        slot,
                        0,
                        active_sub,
                        Some(def_slice),
                        (max_def, slot_def),
                        &mut raw.scratch,
                        &mut sink,
                    )?;
                    if raw.all_max && sel_vals < sel_rows {
                        raw.sel_def.resize(raw.len, max_def);
                        raw.all_max = false;
                    }
                    if !raw.all_max {
                        copy_selected_bytes(def_slice, &active_sub, &mut raw.sel_def);
                    }
                    sel_vals
                };
                raw.record_rows(sel_rows, sel_vals);
                self.core.advance_open_page(active_len)?;
            }
            if bounds.end < span {
                self.core.skip_in_loaded_page(span - bounds.end)?;
            }
            taken_rows += sel_rows;
            row += span;
        }
        debug_assert_eq!(self.core.rows.cursor, start_cursor + row as u64);
        self.raw.finish_selected_step(taken_rows);
        Ok(row)
    }

    #[inline]
    pub(crate) fn selected_bytes(&self) -> u64 {
        self.raw.retained_bytes
    }

    pub(crate) fn finish_selected(&mut self) -> Result<(usize, IrColumn)> {
        let retain_cursor = self.core.rows.left > 0;
        self.core
            .flush_pending_dict(!self.raw.compact_views, retain_cursor)?;
        let values = self
            .core
            .finish_batch(self.raw.compact_views, self.raw.nullable)?;
        Ok((self.raw.rows, values))
    }

    pub(crate) fn read_nested(&mut self, n: usize) -> Result<(usize, IrColumn)> {
        let n = self.core.rows.clamp(n);
        let raw = &mut self.raw;
        raw.selected_active = false;
        let prev_len = raw.def.len();
        shrink_level_buf(&mut raw.def, prev_len);
        raw.def.clear();
        raw.len = 0;
        raw.at_max = 0;
        raw.rows = 0;
        raw.all_max = raw.max_def > 0;
        let mut rows = 0usize;
        while rows < n {
            if !self
                .core
                .ensure_loaded_for_nested(SparseDictHint::default())?
            {
                break;
            }
            let avail = self.core.page.as_ref().expect("loaded above").rows_left();
            let take = (n - rows).min(avail);
            take_raw_levels_from_open(
                &mut self.core,
                &mut self.raw,
                take,
                true,
                BufMode::Auto,
                false,
            )?;
            self.core.advance_open_page(take)?;
            rows += take;
        }
        #[cfg(test)]
        {
            self.raw.decoded += rows as u64;
        }
        self.core.flush_pending_dict(true, false)?;
        let values = self.core.finish_batch(false, self.raw.nullable)?;
        Ok((rows, values))
    }

    pub(crate) fn skip_nested(&mut self, n: usize) -> Result<usize> {
        self.core.skip_rows_with(n, SkipMode::NESTED)
    }

    #[inline]
    pub(crate) fn raw_levels(&self) -> (&[u8], usize, usize) {
        let raw = &self.raw;
        let def = if raw.max_def > 0 && !raw.all_max {
            if raw.selected_active {
                raw.sel_def.as_slice()
            } else {
                raw.def.as_slice()
            }
        } else {
            &[]
        };
        (def, raw.len, raw.at_max)
    }

    #[inline]
    pub(crate) fn bytes(&self, rows: usize) -> u64 {
        (rows as u64).saturating_mul(self.raw.row_bits).div_ceil(8)
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn decoded(&self) -> u64 {
        self.raw.decoded
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn def_buffer(&self) -> (usize, usize) {
        (self.raw.def.len(), self.raw.def.capacity())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;

    use bytes::Bytes;
    use par1_format::page_header::{DataPageV1Header, encode_data_page_v1_header};
    use par1_format::types::{CompressionCodec, Encoding};
    use par1_ir::buffer::IrBuf;
    use par1_ir::schema::IrType;

    use super::*;
    use crate::value::fixed::{Fixed, Native};

    fn sparse_i32_page(ordinal: u32, first_row: u64, values: &[i32]) -> SparsePage {
        let mut body = Vec::with_capacity(values.len() * 4);
        for &v in values {
            body.extend_from_slice(&v.to_le_bytes());
        }
        let mut buf = Vec::new();
        encode_data_page_v1_header(
            &mut buf,
            &DataPageV1Header {
                uncompressed_size: body.len(),
                compressed_size: body.len(),
                crc: None,
                num_values: values.len() as u32,
                encoding: Encoding::PLAIN,
                def_level_encoding: Encoding::RLE,
                rep_level_encoding: Encoding::RLE,
                statistics: None,
            },
        )
        .unwrap();
        buf.extend_from_slice(&body);
        SparsePage {
            page_ordinal: ordinal,
            file_offset: u64::from(ordinal) * 64,
            first_row_index: first_row,
            row_count: values.len() as u64,
            bytes: Bytes::from(buf),
        }
    }

    fn make_raw_leaf(pages: Vec<SparsePage>, total_rows: u64) -> RawLevelLeaf {
        let stream = Pages::try_new_sparse(
            None,
            VecDeque::from(pages),
            CompressionCodec::UNCOMPRESSED,
            1 << 20,
            false,
        )
        .unwrap();
        let decoder = Box::new(Fixed::new(
            Native::<i32>::new(),
            IrType::Int32,
            IrBuf::into_raw,
        ));
        RawLevelLeaf::new_raw(stream, total_rows, 0, 0, false, 32, decoder)
    }

    #[test]
    fn sparse_gap_allows_unselected_and_rejects_selected_and_behind() {
        // Forward gap over unselected rows 2..6 and trailing gap 8..10 succeed.
        let mut leaf = make_raw_leaf(
            vec![
                sparse_i32_page(0, 0, &[10, 20]),
                sparse_i32_page(2, 6, &[60, 70]),
            ],
            10,
        );
        let words = [0b1000_0010u64];
        let mask = MaskSlice::from_words(&words, 10);
        leaf.begin_selected(false, 2, 10);
        assert_eq!(leaf.take_selected_mask(mask).unwrap(), 10);
        let (rows, col) = leaf.finish_selected().unwrap();
        assert_eq!(rows, 2);
        assert_eq!(col.as_scalar_slice::<i32>().unwrap(), &[20, 70]);

        // Forward gap overlapping selected row 4 returns an error.
        let mut leaf = make_raw_leaf(
            vec![
                sparse_i32_page(0, 0, &[10, 20]),
                sparse_i32_page(2, 6, &[60, 70]),
            ],
            8,
        );
        let bad_words = [0b0101_0001u64];
        let bad_mask = MaskSlice::from_words(&bad_words, 8);
        leaf.begin_selected(false, 3, 8);
        assert!(leaf.take_selected_mask(bad_mask).is_err());

        // Sparse EOF covering selected tail row 5 returns an error.
        let mut leaf = make_raw_leaf(vec![sparse_i32_page(0, 0, &[10, 20])], 6);
        let eof_words = [0b0010_0001u64];
        let eof_mask = MaskSlice::from_words(&eof_words, 6);
        leaf.begin_selected(false, 2, 6);
        assert!(leaf.take_selected_mask(eof_mask).is_err());

        // Behind-cursor sparse page returns an error during masked select and skip.
        let mut leaf = make_raw_leaf(
            vec![
                sparse_i32_page(0, 0, &[10, 20, 30, 40]),
                sparse_i32_page(1, 2, &[99, 100]),
            ],
            6,
        );
        let all_words = [0b0011_1111u64];
        let all_mask = MaskSlice::from_words(&all_words, 6);
        leaf.begin_selected(false, 6, 6);
        assert!(leaf.take_selected_mask(all_mask).is_err());

        let mut leaf = make_raw_leaf(
            vec![
                sparse_i32_page(0, 0, &[10, 20, 30, 40]),
                sparse_i32_page(1, 2, &[99, 100]),
            ],
            6,
        );
        assert!(leaf.skip_nested(6).is_err());
    }
}
