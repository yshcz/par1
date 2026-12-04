//! View-buffered byte-array decoders (`Utf8View`, `BinaryView`).

use par1_format::errors::{ParquetError, Result};
use par1_format::types::Encoding;
use par1_ir::buffer::SharedBuffer;
use par1_ir::column::{ColumnData, IrColumn, IrNulls, Values as Storage};
use par1_kernel::dict::gather::{ViewDictionary, decode_dict_views, decode_dict_views_spaced};
use par1_kernel::plain::decode_bytes::{decode_views_long, view_of};
use par1_kernel::rle::HybridDecoder;
use par1_kernel::spread::spread_in_place;
use par1_kernel::utf8::validate_run;

use super::super::page::PageBuffer;
use super::super::value::{
    ByteValues, DictEmit, DictionaryCtx, Indices, Lossy, PageCtx, SelectCtx, SelectPage, Slots,
    ValueDecoder, Values, indices, reserve, rest, select_dict_indices,
};
use super::{
    MAX_BUILT_BYTES, any_long, fit, invalid_utf8, rows_taken, select_delta_bytes,
    select_plain_bytes, skip_values, takes_one,
};

/// Byte arrays as views (`Utf8View` with `utf8`, `BinaryView`): values of
/// more than 12 bytes point into the page buffers, and into the dictionary
/// page. The array keeps a buffer only if a value points into it.
pub(in super::super) struct Views {
    pub(super) views: Vec<u128>,
    pub(super) buffers: Vec<Storage<u8>>,
    /// The page whose buffer is in `buffers`, and its index.
    pub(super) page: Option<(u64, u32)>,
    /// The index of the first dictionary buffer in `buffers`, once added.
    pub(super) dict_shift: Option<u32>,
    /// The values of more than 12 bytes of `DELTA_BYTE_ARRAY` pages, which
    /// are built rather than in a page, and the index in `buffers` that
    /// their views name, whose buffer is a placeholder until the batch is
    /// finished.
    pub(super) built: Vec<u8>,
    pub(super) built_index: Option<u32>,
    /// The most bytes of `built` in a batch.
    pub(super) max_built: usize,
    pub(super) utf8: bool,
}

impl Views {
    pub(in super::super) fn new(utf8: bool) -> Self {
        Self::with_max_built(utf8, MAX_BUILT_BYTES)
    }

    /// The family whose batches hold at most `max_built` bytes of built
    /// values (and at least one value).
    pub(in super::super) fn with_max_built(utf8: bool, max_built: usize) -> Self {
        Self {
            views: Vec::new(),
            buffers: Vec::new(),
            page: None,
            dict_shift: None,
            built: Vec::new(),
            built_index: None,
            max_built,
            utf8,
        }
    }

    pub(super) fn next_buffer(&self) -> Result<u32> {
        u32::try_from(self.buffers.len())
            .map_err(|_| ParquetError::General("too many view buffers".to_string()))
    }

    /// Appends the views that `decode` makes of values of `page`, to which
    /// it gives the index in `buffers` that the views of long values name:
    /// the page's, or the next, which the page then takes if one of them is
    /// long. `decode` returns whether one is, `None` if it does not tell.
    pub(super) fn page_views(
        &mut self,
        page: &PageCtx<'_>,
        decode: impl FnOnce(&mut Vec<u128>, u32) -> Result<Option<bool>>,
    ) -> Result<()> {
        let (index, kept) = match self.page {
            Some((id, index)) if id == page.id => (index, true),
            _ => (self.next_buffer()?, false),
        };
        let start = self.views.len();
        let long = decode(&mut self.views, index)?;
        if !kept && long.unwrap_or_else(|| any_long(&self.views[start..])) {
            self.buffers
                .push(Storage::Shared(page.buffer.bytes().into()));
            self.page = Some((page.id, index));
        }
        Ok(())
    }

    /// The index in `buffers` of the values built in `built`, which the
    /// batch gets the first time.
    pub(super) fn built_buffer(&mut self) -> Result<u32> {
        if let Some(index) = self.built_index {
            return Ok(index);
        }
        let index = self.next_buffer()?;
        self.buffers.push(Storage::Owned(Vec::new()));
        self.built_index = Some(index);
        Ok(index)
    }

    /// Spreads the `taken` views a [`ValueDecoder::spaced`] call appended after
    /// `start` views to the slots of `slots` they fill, and returns how many
    /// those are.
    pub(super) fn spread(
        &mut self,
        start: usize,
        slots: &Slots<'_>,
        taken: usize,
    ) -> Result<usize> {
        let rows = rows_taken(slots, taken);
        spread_in_place(&mut self.views, start, &slots.validity(rows)?)?;
        Ok(rows)
    }

    /// The index of the first buffer of `dict` in the batch, adding them
    /// first.
    pub(super) fn dict_buffers(&mut self, dict: &ViewDictionary) -> Result<u32> {
        if let Some(shift) = self.dict_shift {
            return Ok(shift);
        }
        let shift = self.next_buffer()?;
        self.buffers
            .extend(dict.buffers().iter().cloned().map(Storage::Shared));
        self.dict_shift = Some(shift);
        Ok(shift)
    }

    /// The dictionary of the `n` PLAIN values of `page`, which keeps the
    /// page only if a value points into it.
    pub(super) fn dictionary(&self, page: &PageBuffer, n: usize) -> Result<ViewDictionary> {
        let mut views = Vec::new();
        let (_, long) = decode_views_long(page.as_slice(), n, self.utf8, 0, 0, &mut views)?;
        let buffers = match long {
            true => vec![SharedBuffer::from(page.bytes())],
            false => Vec::new(),
        };
        ViewDictionary::try_new(views, buffers)
    }

    /// Ensures `page.buffer` is registered in `self.buffers` and returns its
    /// buffer index.
    pub(in super::super) fn ensure_page_buffer(&mut self, page: &PageCtx<'_>) -> Result<u32> {
        if let Some((id, idx)) = self.page
            && id == page.id
        {
            return Ok(idx);
        }
        let idx = self.next_buffer()?;
        self.buffers
            .push(Storage::Shared(page.buffer.bytes().into()));
        self.page = Some((page.id, idx));
        Ok(idx)
    }

    /// Appends a value (validating UTF-8 when `check_utf8` is set) either
    /// inline, pointing into `page.buffer` (when `section_offset` is `Some`),
    /// or copied into `self.built` (when `section_offset` is `None`).
    pub(super) fn push_strict_view(
        &mut self,
        page: &PageCtx<'_>,
        section_offset: Option<usize>,
        slice: &[u8],
        check_utf8: bool,
    ) -> Result<DictEmit> {
        if check_utf8 && std::str::from_utf8(slice).is_err() {
            return Err(invalid_utf8());
        }
        reserve(&mut self.views, 1)?;
        if slice.len() <= 12 {
            self.views.push(view_of(slice, 0, 0));
            return Ok(DictEmit::Continue);
        }
        if let Some(at) = section_offset {
            let offset = page
                .values_start
                .checked_add(at)
                .and_then(|o| u32::try_from(o).ok())
                .ok_or_else(|| {
                    ParquetError::General(format!(
                        "view offset overflows u32 for value of {} bytes",
                        slice.len()
                    ))
                })?;
            let buf_idx = self.ensure_page_buffer(page)?;
            self.views.push(view_of(slice, buf_idx, offset));
            return Ok(DictEmit::Continue);
        }
        // `DELTA_BYTE_ARRAY` long value: copy into `self.built` respecting `self.max_built`.
        let len = slice.len();
        if len > self.max_built.saturating_sub(self.built.len()) {
            if !self.views.is_empty() {
                return Ok(DictEmit::Stop);
            }
            if len > (u32::MAX as usize).saturating_sub(self.built.len()) {
                return Err(ParquetError::General(format!(
                    "built view value of {len} bytes overflows u32 offset"
                )));
            }
        }
        let start = self.built.len();
        let offset = u32::try_from(start)
            .ok()
            .filter(|_| u32::try_from(start + len).is_ok())
            .ok_or_else(|| {
                ParquetError::General(format!("built view value of {len} bytes overflows u32"))
            })?;
        reserve(&mut self.built, len)?;
        self.built.extend_from_slice(slice);
        let buf_idx = self.built_buffer()?;
        self.views
            .push(view_of(&self.built[start..], buf_idx, offset));
        Ok(DictEmit::Continue)
    }

    /// Compacts any backing buffer in `self.buffers` whose surviving long
    /// (`> 12B`) view bytes are strictly less than 75% (`retained * 4 < buf.len() * 3`)
    /// of the buffer's size, copying surviving long strings into a compact
    /// buffer so low-selectivity views do not pin large page buffers.
    pub(in super::super) fn compact_sparse_buffers(&mut self) -> Result<()> {
        if self.buffers.is_empty() {
            return Ok(());
        }
        if let Some(index) = self.built_index.take() {
            let built = Storage::Owned(fit(std::mem::take(&mut self.built)));
            if let Some(slot) = self.buffers.get_mut(index as usize) {
                *slot = built;
            }
        }
        let mut retained = vec![0usize; self.buffers.len()];
        for &v in &self.views {
            let len = v as u32 as usize;
            if len > 12 {
                let buf_idx = (v >> 64) as u32 as usize;
                retained[buf_idx] = retained[buf_idx].saturating_add(len);
            }
        }
        let any_sparse =
            self.buffers.iter().enumerate().any(|(i, buf)| {
                retained[i].saturating_mul(4) < buf.bytes().len().saturating_mul(3)
            });
        if !any_sparse {
            return Ok(());
        }

        let mut is_dense = vec![false; self.buffers.len()];
        let mut remap = vec![0u32; self.buffers.len()];
        let mut new_buffers = Vec::new();
        let mut sparse_total = 0usize;
        for (i, buf) in self.buffers.iter_mut().enumerate() {
            if retained[i] > 0
                && retained[i].saturating_mul(4) >= buf.bytes().len().saturating_mul(3)
            {
                is_dense[i] = true;
                remap[i] = u32::try_from(new_buffers.len())
                    .map_err(|_| ParquetError::General("too many view buffers".to_string()))?;
                new_buffers.push(std::mem::replace(buf, Storage::Owned(Vec::new())));
            } else {
                sparse_total = sparse_total.saturating_add(retained[i]);
            }
        }

        let mut compact_data: Vec<u8> = Vec::new();
        if sparse_total > 0 {
            reserve(&mut compact_data, sparse_total.min(u32::MAX as usize))?;
        }
        let mut compact_buf_idx = u32::try_from(new_buffers.len())
            .map_err(|_| ParquetError::General("too many view buffers".to_string()))?;

        for v in &mut self.views {
            let len = *v as u32 as usize;
            if len <= 12 {
                continue;
            }
            let old_idx = (*v >> 64) as u32 as usize;
            if is_dense[old_idx] {
                let new_idx = remap[old_idx];
                *v = (*v & !(0xFFFF_FFFFu128 << 64)) | (u128::from(new_idx) << 64);
            } else {
                let old_off = (*v >> 96) as u32 as usize;
                let slice = &self.buffers[old_idx].bytes()[old_off..old_off + len];
                if compact_data.len().saturating_add(len) > u32::MAX as usize {
                    new_buffers.push(Storage::Owned(std::mem::take(&mut compact_data)));
                    compact_buf_idx = u32::try_from(new_buffers.len())
                        .map_err(|_| ParquetError::General("too many view buffers".to_string()))?;
                }
                let new_off = compact_data.len() as u32;
                compact_data.extend_from_slice(slice);
                *v = view_of(slice, compact_buf_idx, new_off);
            }
        }

        if !compact_data.is_empty() {
            new_buffers.push(Storage::Owned(compact_data));
        }
        self.buffers = new_buffers;
        self.page = None;
        self.dict_shift = None;
        Ok(())
    }
}

impl ValueDecoder for Views {
    type Dict = ViewDictionary;
    type Encoded<'a> = Indices<'a, ViewDictionary>;
    type Other<'a> = ByteValues<'a>;

    fn encoded<'a>(
        &self,
        encoding: Encoding,
        section: &'a [u8],
        dictionary: DictionaryCtx<'_, ViewDictionary>,
    ) -> Option<Result<Self::Encoded<'a>>> {
        indices(encoding, section, dictionary, |page, n| {
            self.dictionary(page, n)
        })
    }

    fn other<'a>(&self, encoding: Encoding, section: &'a [u8]) -> Option<Result<ByteValues<'a>>> {
        ByteValues::new(encoding, section)
    }

    fn reserve(&mut self, rows: usize) -> Result<()> {
        reserve(&mut self.views, rows)
    }

    fn dense<'a>(
        &mut self,
        values: &mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
        page: &PageCtx<'_>,
        n: usize,
    ) -> Result<usize> {
        let utf8 = self.utf8;
        match values {
            Values::Plain { data, pos } => {
                let (base, input) = (page.values_start + *pos, rest(data, *pos));
                self.page_views(page, |views, index| {
                    let (bytes, long) = decode_views_long(input, n, utf8, index, base, views)?;
                    *pos += bytes;
                    Ok(Some(long))
                })?;
            }
            Values::Encoded(Indices { indices, dict }) => {
                let shift = self.dict_buffers(dict)?;
                decode_dict_views(indices, dict, shift, n, &mut self.views)?;
            }
            Values::Other(ByteValues::Length(d)) => {
                self.page_views(page, |views, index| {
                    d.decode_views(n, utf8, index, page.values_start, views)
                        .map(|()| None)
                })?;
            }
            Values::Other(ByteValues::Bytes(d)) => {
                let index = match self.built_index {
                    Some(index) => index,
                    None => self.next_buffer()?,
                };
                let had = self.built.len();
                let room = self.max_built.saturating_sub(had);
                let slots = self.views.len();
                let (built, views) = (&mut self.built, &mut self.views);
                let mut taken = d.decode_views(n, utf8, room, index, built, views)?;
                if takes_one(taken, n, slots) {
                    taken = d.decode_views(1, utf8, usize::MAX, index, built, views)?;
                }
                if self.built.len() > had {
                    self.built_buffer()?;
                }
                return Ok(taken);
            }
        }
        Ok(n)
    }

    fn spaced<'a>(
        &mut self,
        values: &mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
        page: &PageCtx<'_>,
        slots: &Slots<'_>,
    ) -> Result<usize> {
        match values {
            Values::Encoded(Indices { indices, dict }) => {
                let validity = slots.validity(slots.len)?;
                let shift = self.dict_buffers(dict)?;
                decode_dict_views_spaced(indices, dict, shift, &validity, &mut self.views)?;
                Ok(slots.len)
            }
            Values::Plain { .. } | Values::Other(_) => {
                let start = self.views.len();
                // Fewer only for the bytes of `DELTA_BYTE_ARRAY` values
                let taken = self.dense(values, page, slots.valid)?;
                self.spread(start, slots, taken)
            }
        }
    }

    fn nulls(&mut self, n: usize) -> Result<()> {
        reserve(&mut self.views, n)?;
        self.views.resize(self.views.len() + n, 0);
        Ok(())
    }

    fn skip<'a>(
        &mut self,
        values: &mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
        n: usize,
    ) -> Result<()> {
        skip_values(values, n)
    }

    fn finish_ir(&mut self, len: usize, nulls: Option<IrNulls>) -> Result<IrColumn> {
        let views = fit(std::mem::take(&mut self.views));
        if let Some(index) = self.built_index.take() {
            let built = Storage::Owned(fit(std::mem::take(&mut self.built)));
            if let Some(slot) = self.buffers.get_mut(index as usize) {
                *slot = built;
            }
        }
        // Gather and batch concatenation may retain these buffers more than
        // once. Freeze built buffers here without copying their contents.
        let buffers = std::mem::take(&mut self.buffers)
            .into_iter()
            .map(Storage::into_shared)
            .collect();
        self.page = None;
        self.dict_shift = None;
        debug_assert_eq!(views.len(), len);
        let data = ColumnData::View {
            views: Storage::Owned(views),
            buffers,
        };
        Ok(IrColumn::new(data, 0, len, nulls)?)
    }

    fn finish_selected_ir(&mut self, len: usize, nulls: Option<IrNulls>) -> Result<IrColumn> {
        self.compact_sparse_buffers()?;
        self.finish_ir(len, nulls)
    }

    fn dictionary_indices_mut<'a, 'b>(
        values: &'b mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
    ) -> Option<&'b mut HybridDecoder<'a>> {
        match values {
            Values::Encoded(Indices { indices, .. }) => Some(indices),
            _ => None,
        }
    }

    fn dictionary_column(
        &mut self,
        body: &PageBuffer,
        n: usize,
    ) -> Result<Option<(IrColumn, Option<Lossy>)>> {
        let saved = self.max_built;
        self.max_built = MAX_BUILT_BYTES;
        let res = (|| {
            let mut values = Values::Plain {
                data: body.as_slice(),
                pos: 0,
            };
            let page = PageCtx {
                buffer: body,
                values_start: 0,
                id: u64::MAX,
                rows_left: n,
            };
            let taken = self.dense(&mut values, &page, n)?;
            if taken < n {
                let _ = self.finish_ir(taken, None);
                return Ok(None);
            }
            Ok(Some((self.finish_ir(n, None)?, None)))
        })();
        self.max_built = saved;
        res
    }

    fn select_page<'a>(
        &mut self,
        values: &mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
        ctx: &mut SelectCtx<'_, '_>,
    ) -> Result<SelectPage> {
        reserve(&mut self.views, ctx.sel.selected())?;
        let page = ctx.page;
        let utf8 = self.utf8;
        let consumed_rows = match values {
            Values::Plain { data, pos } => select_plain_bytes(
                ctx.nullable,
                utf8,
                ctx.levels,
                data,
                pos,
                ctx.sel,
                ctx.scratch,
                ctx.batch,
                |row| match row {
                    None => {
                        self.views.push(0);
                        Ok(DictEmit::Continue)
                    }
                    Some((at, slice)) => self
                        .push_strict_view(page, Some(at), slice, false)
                        .map_err(|error| {
                            // Views validate before attempting to reserve or append.
                            if utf8 && !validate_run(slice) {
                                invalid_utf8()
                            } else {
                                error
                            }
                        }),
                },
            )?,
            Values::Encoded(Indices { indices, dict }) => {
                let shift = self.dict_buffers(dict)?;
                let dict_views = dict.views();
                let out_views = &mut self.views;
                select_dict_indices(ctx, indices, dict.len(), |key| {
                    match key {
                        None => out_views.push(0),
                        Some(k) => {
                            let v = dict_views[k as usize];
                            let shifted = if (v as u32) > 12 {
                                v + (u128::from(shift) << 64)
                            } else {
                                v
                            };
                            out_views.push(shifted);
                        }
                    }
                    Ok(DictEmit::Continue)
                })?
            }
            Values::Other(d) => select_delta_bytes(
                ctx.nullable,
                ctx.levels,
                d,
                ctx.sel,
                ctx.scratch,
                ctx.batch,
                |row| match row {
                    None => {
                        self.views.push(0);
                        Ok(DictEmit::Continue)
                    }
                    Some((at_opt, slice)) => self.push_strict_view(page, at_opt, slice, utf8),
                },
            )?,
        };
        Ok(SelectPage::Handled { consumed_rows })
    }
}
