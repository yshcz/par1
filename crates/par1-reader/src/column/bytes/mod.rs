//! The families of byte arrays: offsets and values ([`Offsets`], for
//! `Utf8`, `Binary` and their `Large` forms) and views ([`Views`], for
//! `Utf8View` and `BinaryView`), and their forms that replace invalid
//! UTF-8 ([`lossy`]).

mod lossy;

pub(super) use lossy::{LossyOffsets, LossyViews};

use std::sync::Arc;

use arrow_array::types::{BinaryViewType, StringViewType};
use arrow_array::{
    ArrayRef, GenericBinaryArray, GenericByteViewArray, GenericStringArray, OffsetSizeTrait,
};
use arrow_buffer::{Buffer, NullBuffer, OffsetBuffer, ScalarBuffer};
use par1_compress::MAX_PAGE_LEN;
use par1_format::errors::{ParquetError, Result};
use par1_format::types::Encoding;
use par1_kernel::dict::gather::{
    OffsetDictionary, ViewDictionary, decode_dict_bytes, decode_dict_views,
    decode_dict_views_spaced,
};
use par1_kernel::plain::decode_bytes::{decode_offsets, decode_views_long, skip};
use par1_kernel::rle::HybridDecoder;
use par1_kernel::spread::{spread_in_place, spread_offsets_in_place};

use super::chunk::{
    ByteValues, DictionaryCtx, Family, Indices, PageCtx, Slots, Values, indices, reserve, rest,
};

/// Skips `n` byte array values.
fn skip_values<D>(values: &mut Values<'_, Indices<'_, D>, ByteValues<'_>>, n: usize) -> Result<()> {
    match values {
        Values::Plain { data, pos } => *pos += skip(rest(data, *pos), n)?,
        Values::Encoded(Indices { indices, .. }) => indices.skip(n)?,
        Values::Other(d) => d.skip(n)?,
    }
    Ok(())
}

/// The most bytes of `DELTA_BYTE_ARRAY` and dictionary values a batch of
/// byte arrays holds, whatever its offsets (and views): a value of a few
/// bytes of the page can repeat a value before it of up to all the bytes of
/// the page, and an index of a few bits a dictionary value of up to all the
/// bytes of the dictionary page, so the values of a batch are bounded by a
/// size, not by the bytes of its pages. A batch holds at least one value,
/// which is no longer than its page.
///
/// For 32-bit offsets this is no bound beyond theirs; views of dictionary
/// values point into the dictionary page and copy nothing.
const MAX_BUILT_BYTES: usize = MAX_PAGE_LEN;

/// Whether a call that took none of the `n` values it was asked for takes
/// the next one whatever its size: when the batch, of `slots` slots, has
/// none yet, so that a batch holds at least one value and every read makes
/// progress. A batch with slots ends instead.
fn takes_one(taken: usize, n: usize, slots: usize) -> bool {
    taken == 0 && n > 0 && slots == 0
}

/// The slots of `slots` that a call of [`Family::spaced`] took, for the
/// `taken` of their valid values its values call took: all of them, or
/// those before the first value not taken.
fn rows_taken(slots: &Slots<'_>, taken: usize) -> usize {
    match taken == slots.valid {
        true => slots.len,
        false => slots.rows_for(taken),
    }
}

/// The bytes of values that the next `n` PLAIN byte arrays of a page take
/// at most, of the `rows` the page has left (at least its values) in
/// `rest` bytes: all the bytes after their lengths if they are all its
/// values, else their share of them.
fn page_supply(rest: usize, n: usize, rows: usize) -> usize {
    let bytes = rest.saturating_sub(n.saturating_mul(4));
    if n >= rows {
        return bytes;
    }
    // At most `bytes`, as `n < rows`
    (bytes as u128 * n as u128 / rows as u128) as usize
}

/// The most bytes a read of dictionary-encoded byte arrays reserves for
/// their values, from the mean length of the dictionary's: beyond, the
/// buffer grows with the values decoded.
const MAX_GUESS_BYTES: usize = 1 << 24;

/// The bytes past the values that the kernels may write to when they copy
/// a short value (16 or 64 bytes at a time), and keep room for.
const COPY_SLACK: usize = 64;

/// The room past its length that a buffer handed out in an array may keep:
/// more, beyond its length again, and it is shrunk to its length.
const KEPT_ROOM: usize = 64 << 10;

/// `v`, shrunk to its length if its room passes its length and
/// [`KEPT_ROOM`] bytes, for an array: a batch reserves from guesses (the
/// mean length of a dictionary's values, a share of a page, the rows asked
/// for), which an array must not keep, while growth by doubling stays
/// within it and is not copied again.
fn fit<T>(mut v: Vec<T>) -> Vec<T> {
    let room = (v.capacity() - v.len()).saturating_mul(size_of::<T>());
    if room > (v.len() * size_of::<T>()).saturating_add(KEPT_ROOM) {
        v.shrink_to_fit();
    }
    v
}

/// Whether a view of `views` is of a value of more than 12 bytes, which
/// points into a buffer.
fn any_long(views: &[u128]) -> bool {
    views
        .iter()
        .fold(false, |long, &v| long | ((v as u32) > 12))
}

/// Byte arrays as offsets `O` into one values buffer. With `utf8`, every
/// value is checked to be UTF-8, once, by the kernel that reads it from the
/// page.
pub(super) struct Offsets<O: OffsetSizeTrait> {
    /// Starts with 0, and ends with `values.len()`.
    offsets: Vec<O>,
    values: Vec<u8>,
    utf8: bool,
    /// The most bytes of values in a batch, besides the limit of `O`.
    max_bytes: usize,
}

impl<O: OffsetSizeTrait> Offsets<O> {
    pub(super) fn new(utf8: bool) -> Self {
        Self::with_max_bytes(utf8, usize::MAX)
    }

    /// The family whose batches hold at most `max_bytes` bytes of values
    /// (and at least one value).
    pub(super) fn with_max_bytes(utf8: bool, max_bytes: usize) -> Self {
        Self {
            offsets: vec![O::zero()],
            values: Vec::new(),
            utf8,
            max_bytes,
        }
    }

    /// The bytes of built values the batch has room for.
    fn built_room(&self) -> usize {
        MAX_BUILT_BYTES.saturating_sub(self.values.len())
    }

    /// Spreads the `taken` values a [`Family::spaced`] call appended after
    /// the offsets of `start` slots to the slots of `slots` they fill, and
    /// returns how many those are.
    fn spread(&mut self, start: usize, slots: &Slots<'_>, taken: usize) -> Result<usize> {
        let rows = rows_taken(slots, taken);
        spread_offsets_in_place(&mut self.offsets, start, &slots.validity(rows)?)?;
        Ok(rows)
    }

    /// Appends the next of `n` values, as many as fit `room` bytes.
    fn append(
        &mut self,
        values: &mut Values<'_, Indices<'_, OffsetDictionary<i32>>, ByteValues<'_>>,
        n: usize,
        room: usize,
    ) -> Result<usize> {
        match values {
            Values::Plain { data, pos } => {
                let taken = decode_offsets(
                    rest(data, *pos),
                    n,
                    self.utf8,
                    room,
                    &mut self.offsets,
                    &mut self.values,
                )?;
                *pos += taken.bytes;
                Ok(taken.values)
            }
            Values::Encoded(Indices { indices, dict }) => {
                // One bound more per call, none per value: the kernel checks
                // every value against `room` already
                let room = room.min(self.built_room());
                decode_dict_bytes(indices, dict, n, room, &mut self.offsets, &mut self.values)
            }
            Values::Other(ByteValues::Length(d)) => {
                d.decode_offsets(n, self.utf8, room, &mut self.offsets, &mut self.values)
            }
            Values::Other(ByteValues::Bytes(d)) => {
                let room = room.min(self.built_room());
                d.decode_offsets(n, self.utf8, room, &mut self.offsets, &mut self.values)
            }
        }
    }

    /// The dictionary of the `n` PLAIN values of `page`.
    fn dictionary(&self, page: &Buffer, n: usize) -> Result<OffsetDictionary<i32>> {
        let (mut offsets, mut values) = (Vec::new(), Vec::new());
        let taken = decode_offsets::<i32>(
            page.as_slice(),
            n,
            self.utf8,
            usize::MAX,
            &mut offsets,
            &mut values,
        )?;
        if taken.values < n {
            return Err(ParquetError::General(format!(
                "dictionary of {n} values overflows 32-bit offsets"
            )));
        }
        if offsets.is_empty() {
            offsets.push(0);
        }
        OffsetDictionary::try_new(offsets, Buffer::from_vec(values))
    }
}

impl<O: OffsetSizeTrait> Family for Offsets<O> {
    type Dict = OffsetDictionary<i32>;
    type Encoded<'a> = Indices<'a, OffsetDictionary<i32>>;
    type Other<'a> = ByteValues<'a>;

    fn encoded<'a>(
        &self,
        encoding: Encoding,
        section: &'a [u8],
        dictionary: DictionaryCtx<'_, OffsetDictionary<i32>>,
    ) -> Option<Result<Self::Encoded<'a>>> {
        indices(encoding, section, dictionary, |page, n| {
            self.dictionary(page, n)
        })
    }

    fn other<'a>(&self, encoding: Encoding, section: &'a [u8]) -> Option<Result<ByteValues<'a>>> {
        ByteValues::new(encoding, section)
    }

    fn reserve(&mut self, rows: usize) -> Result<()> {
        reserve(&mut self.offsets, rows)
    }

    fn dense<'a>(
        &mut self,
        values: &mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
        page: &PageCtx<'_>,
        n: usize,
    ) -> Result<usize> {
        let room = self.max_bytes.saturating_sub(self.values.len());
        // The bytes of a PLAIN page are there: reserve for those of the
        // batch at once. Dictionary indices do not tell the bytes they
        // select, which grow the buffer as they come.
        if let Values::Plain { data, pos } = values {
            let supply = page_supply(rest(data, *pos).len(), n, page.rows_left);
            reserve(
                &mut self.values,
                supply.min(room).saturating_add(COPY_SLACK),
            )?;
        }
        if let Values::Encoded(Indices { dict, .. }) = values {
            let mean = dict.values().len().div_ceil(dict.len().max(1));
            let guess = mean
                .saturating_mul(n)
                .min(room)
                .min(self.built_room())
                .min(MAX_GUESS_BYTES);
            reserve(&mut self.values, guess.saturating_add(COPY_SLACK))?;
        }
        let taken = self.append(values, n, room)?;
        if takes_one(taken, n, self.offsets.len() - 1) {
            return self.append(values, 1, usize::MAX);
        }
        Ok(taken)
    }

    fn spaced<'a>(
        &mut self,
        values: &mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
        page: &PageCtx<'_>,
        slots: &Slots<'_>,
    ) -> Result<usize> {
        // The offsets end with the start of the next value
        let start = self.offsets.len() - 1;
        let taken = self.dense(values, page, slots.valid)?;
        self.spread(start, slots, taken)
    }

    fn nulls(&mut self, n: usize) -> Result<()> {
        reserve(&mut self.offsets, n)?;
        let last = self.offsets.last().copied().unwrap_or_else(O::zero);
        self.offsets.resize(self.offsets.len() + n, last);
        Ok(())
    }

    fn skip<'a>(
        &mut self,
        values: &mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
        n: usize,
    ) -> Result<()> {
        skip_values(values, n)
    }

    fn finish(&mut self, len: usize, nulls: Option<NullBuffer>) -> Result<ArrayRef> {
        let offsets = fit(std::mem::replace(&mut self.offsets, vec![O::zero()]));
        let values = Buffer::from_vec(fit(std::mem::take(&mut self.values)));
        debug_assert_eq!(offsets.len(), len + 1);
        // SAFETY: the offsets start at 0 and ascend within the values: each
        // kernel that appends a value (the `decode_offsets` of PLAIN and the
        // DELTA decoders, `decode_dict_bytes`) appends the offset of its
        // end, and `spread_offsets_in_place` and `Self::nulls` only repeat
        // offsets
        let offsets = unsafe { OffsetBuffer::new_unchecked(ScalarBuffer::from(offsets)) };
        if !self.utf8 {
            debug_assert!(
                GenericBinaryArray::<O>::try_new(offsets.clone(), values.clone(), nulls.clone())
                    .is_ok()
            );
            // SAFETY: the offsets are valid as above, and any bytes are a
            // binary value
            let array = unsafe { GenericBinaryArray::<O>::new_unchecked(offsets, values, nulls) };
            return Ok(Arc::new(array));
        }

        debug_assert!(
            GenericStringArray::<O>::try_new(offsets.clone(), values.clone(), nulls.clone())
                .is_ok()
        );
        // SAFETY: every value is valid UTF-8: the `decode_offsets` kernels
        // with `utf8` checked each value they took from a data page or from
        // the dictionary page (`Self::dictionary`), `LossyOffsets` appends
        // values it replaced (`lossy::push_replaced`), and
        // `decode_dict_bytes` copies whole values of a dictionary of either;
        // null slots are empty. The offsets are valid as above.
        let array = unsafe { GenericStringArray::<O>::new_unchecked(offsets, values, nulls) };
        Ok(Arc::new(array))
    }

    fn dictionary_indices_mut<'a, 'b>(
        values: &'b mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
    ) -> Option<&'b mut HybridDecoder<'a>> {
        match values {
            Values::Encoded(Indices { indices, .. }) => Some(indices),
            _ => None,
        }
    }
}

/// Byte arrays as views (`Utf8View` with `utf8`, `BinaryView`): values of
/// more than 12 bytes point into the page buffers, and into the dictionary
/// page. The array keeps a buffer only if a value points into it.
pub(super) struct Views {
    views: Vec<u128>,
    buffers: Vec<Buffer>,
    /// The page whose buffer is in `buffers`, and its index.
    page: Option<(u64, u32)>,
    /// The index of the first dictionary buffer in `buffers`, once added.
    dict_shift: Option<u32>,
    /// The values of more than 12 bytes of `DELTA_BYTE_ARRAY` pages, which
    /// are built rather than in a page, and the index in `buffers` that
    /// their views name, whose buffer is a placeholder until the batch is
    /// finished.
    built: Vec<u8>,
    built_index: Option<u32>,
    /// The most bytes of `built` in a batch.
    max_built: usize,
    utf8: bool,
}

impl Views {
    pub(super) fn new(utf8: bool) -> Self {
        Self::with_max_built(utf8, MAX_BUILT_BYTES)
    }

    /// The family whose batches hold at most `max_built` bytes of built
    /// values (and at least one value).
    pub(super) fn with_max_built(utf8: bool, max_built: usize) -> Self {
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

    fn next_buffer(&self) -> Result<u32> {
        u32::try_from(self.buffers.len())
            .map_err(|_| ParquetError::General("too many view buffers".to_string()))
    }

    /// Appends the views that `decode` makes of values of `page`, to which
    /// it gives the index in `buffers` that the views of long values name:
    /// the page's, or the next, which the page then takes if one of them is
    /// long. `decode` returns whether one is, `None` if it does not tell.
    fn page_views(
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
            self.buffers.push(page.buffer.clone());
            self.page = Some((page.id, index));
        }
        Ok(())
    }

    /// The index in `buffers` of the values built in `built`, which the
    /// batch gets the first time.
    fn built_buffer(&mut self) -> Result<u32> {
        if let Some(index) = self.built_index {
            return Ok(index);
        }
        let index = self.next_buffer()?;
        self.buffers.push(Buffer::from_vec(Vec::<u8>::new()));
        self.built_index = Some(index);
        Ok(index)
    }

    /// Spreads the `taken` views a [`Family::spaced`] call appended after
    /// `start` views to the slots of `slots` they fill, and returns how many
    /// those are.
    fn spread(&mut self, start: usize, slots: &Slots<'_>, taken: usize) -> Result<usize> {
        let rows = rows_taken(slots, taken);
        spread_in_place(&mut self.views, start, &slots.validity(rows)?)?;
        Ok(rows)
    }

    /// The index of the first buffer of `dict` in the batch, adding them
    /// first.
    fn dict_buffers(&mut self, dict: &ViewDictionary) -> Result<u32> {
        if let Some(shift) = self.dict_shift {
            return Ok(shift);
        }
        let shift = self.next_buffer()?;
        self.buffers.extend(dict.buffers().iter().cloned());
        self.dict_shift = Some(shift);
        Ok(shift)
    }

    /// The dictionary of the `n` PLAIN values of `page`, which keeps the
    /// page only if a value points into it.
    fn dictionary(&self, page: &Buffer, n: usize) -> Result<ViewDictionary> {
        let mut views = Vec::new();
        let (_, long) = decode_views_long(page.as_slice(), n, self.utf8, 0, 0, &mut views)?;
        let buffers = match long {
            true => vec![page.clone()],
            false => Vec::new(),
        };
        ViewDictionary::try_new(views, buffers)
    }
}

impl Family for Views {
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

    fn finish(&mut self, len: usize, nulls: Option<NullBuffer>) -> Result<ArrayRef> {
        let views = ScalarBuffer::from(fit(std::mem::take(&mut self.views)));
        if let Some(index) = self.built_index.take() {
            let built = Buffer::from_vec(fit(std::mem::take(&mut self.built)));
            if let Some(slot) = self.buffers.get_mut(index as usize) {
                *slot = built;
            }
        }
        let buffers: Arc<[Buffer]> = std::mem::take(&mut self.buffers).into();
        self.page = None;
        self.dict_shift = None;
        debug_assert_eq!(views.len(), len);
        if !self.utf8 {
            debug_assert!(
                GenericByteViewArray::<BinaryViewType>::try_new(
                    views.clone(),
                    Arc::clone(&buffers),
                    nulls.clone()
                )
                .is_ok()
            );
            // SAFETY: every view is valid for the buffers: `decode_views`
            // made the views of a page from the values in its buffer, at
            // the index of `Self::dense`, and the buffer is at that index
            // whenever a view points into it (an inline view points
            // nowhere), and so for `DeltaLengthDecoder::decode_views`;
            // `DeltaByteArrayDecoder::decode_views` made views into
            // `built`, which is at their index once a value is in it;
            // `ViewDictionary::try_new` checked the views of the
            // dictionary for its buffers, which `decode_dict_views` shifts
            // to their index in `buffers`; null slots are the empty view
            let array = unsafe {
                GenericByteViewArray::<BinaryViewType>::new_unchecked(views, buffers, nulls)
            };
            return Ok(Arc::new(array));
        }

        debug_assert!(
            GenericByteViewArray::<StringViewType>::try_new(
                views.clone(),
                Arc::clone(&buffers),
                nulls.clone()
            )
            .is_ok()
        );
        // SAFETY: the views are valid for the buffers, as above (and for the
        // views `LossyViews` makes, which point into the page or `built` as
        // those of the kernels do), and every value is valid UTF-8: the
        // `decode_views` kernels with `utf8` checked the values of the data
        // pages and of the dictionary page (`Self::dictionary`), whose views
        // `decode_dict_views` copies, and `LossyViews` makes views of valid
        // or replaced values only
        let array =
            unsafe { GenericByteViewArray::<StringViewType>::new_unchecked(views, buffers, nulls) };
        Ok(Arc::new(array))
    }

    fn dictionary_indices_mut<'a, 'b>(
        values: &'b mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
    ) -> Option<&'b mut HybridDecoder<'a>> {
        match values {
            Values::Encoded(Indices { indices, .. }) => Some(indices),
            _ => None,
        }
    }
}
