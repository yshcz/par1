//! The families of byte arrays: offsets and values ([`Offsets`], for
//! `Utf8`, `Binary` and their `Large` forms) and views ([`Views`], for
//! `Utf8View` and `BinaryView`).

use std::sync::Arc;

use arrow_array::types::{BinaryViewType, StringViewType};
use arrow_array::{
    ArrayRef, GenericBinaryArray, GenericByteViewArray, GenericStringArray, OffsetSizeTrait,
};
use arrow_buffer::{Buffer, NullBuffer, OffsetBuffer, ScalarBuffer};
use par1_format::errors::{ParquetError, Result};
use par1_kernel::dict::gather::{
    OffsetDictionary, ViewDictionary, decode_dict_bytes, decode_dict_views,
    decode_dict_views_spaced,
};
use par1_kernel::plain::decode_bytes::{decode_offsets, decode_views, skip};
use par1_kernel::spread::{spread_in_place, spread_offsets_in_place};

use super::chunk::{Family, PageCtx, Slots, Values, no_dictionary, wrong_encoding};

/// Reserves room for `n` more values, or an error.
fn reserve<T>(v: &mut Vec<T>, n: usize) -> Result<()> {
    v.try_reserve(n)
        .map_err(|e| ParquetError::General(format!("cannot allocate {n} values: {e}")))
}

/// Skips `n` byte array values.
fn skip_values(values: &mut Values<'_>, n: usize) -> Result<()> {
    match values {
        Values::Plain { data, pos } => *pos += skip(Values::rest(data, *pos), n)?,
        Values::Dictionary(indices) => indices.skip(n)?,
        Values::Rle(_) => return Err(wrong_encoding("RLE")),
    }
    Ok(())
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

    /// Appends the next of `n` values, as many as fit `room` bytes.
    fn append(
        &mut self,
        values: &mut Values<'_>,
        dict: Option<&OffsetDictionary<i32>>,
        n: usize,
        room: usize,
    ) -> Result<usize> {
        match values {
            Values::Plain { data, pos } => {
                let taken = decode_offsets(
                    Values::rest(data, *pos),
                    n,
                    self.utf8,
                    room,
                    &mut self.offsets,
                    &mut self.values,
                )?;
                *pos += taken.bytes;
                Ok(taken.values)
            }
            Values::Dictionary(indices) => decode_dict_bytes(
                indices,
                dict.ok_or_else(no_dictionary)?,
                n,
                room,
                &mut self.offsets,
                &mut self.values,
            ),
            Values::Rle(_) => Err(wrong_encoding("RLE")),
        }
    }
}

impl<O: OffsetSizeTrait> Family for Offsets<O> {
    type Dict = OffsetDictionary<i32>;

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

    fn reserve(&mut self, rows: usize) -> Result<()> {
        reserve(&mut self.offsets, rows)
    }

    fn dense(
        &mut self,
        values: &mut Values<'_>,
        dict: Option<&OffsetDictionary<i32>>,
        _page: &PageCtx<'_>,
        n: usize,
    ) -> Result<usize> {
        let room = self.max_bytes.saturating_sub(self.values.len());
        let taken = self.append(values, dict, n, room)?;
        // A batch without values takes the next one whatever its size, so
        // that every read makes progress
        if taken == 0 && n > 0 && self.values.is_empty() {
            return self.append(values, dict, 1, usize::MAX);
        }
        Ok(taken)
    }

    fn spaced(
        &mut self,
        values: &mut Values<'_>,
        dict: Option<&OffsetDictionary<i32>>,
        page: &PageCtx<'_>,
        slots: &Slots<'_>,
    ) -> Result<usize> {
        // The offsets end with the start of the next value
        let start = self.offsets.len() - 1;
        let taken = self.dense(values, dict, page, slots.valid)?;
        let rows = match taken == slots.valid {
            true => slots.len,
            false => slots.rows_for(taken),
        };
        spread_offsets_in_place(&mut self.offsets, start, &slots.validity(rows)?)?;
        Ok(rows)
    }

    fn nulls(&mut self, n: usize) -> Result<()> {
        reserve(&mut self.offsets, n)?;
        let last = self.offsets.last().copied().unwrap_or_else(O::zero);
        self.offsets.resize(self.offsets.len() + n, last);
        Ok(())
    }

    fn skip(&mut self, values: &mut Values<'_>, n: usize) -> Result<()> {
        skip_values(values, n)
    }

    fn finish(&mut self, len: usize, nulls: Option<NullBuffer>) -> Result<ArrayRef> {
        let offsets = std::mem::replace(&mut self.offsets, vec![O::zero()]);
        let values = Buffer::from_vec(std::mem::take(&mut self.values));
        debug_assert_eq!(offsets.len(), len + 1);
        // SAFETY: the offsets start at 0 and ascend within the values: each
        // kernel that appends a value (`decode_offsets`, `decode_dict_bytes`)
        // appends the offset of its end, and `spread_offsets_in_place` and
        // `Self::nulls` only repeat offsets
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
        // SAFETY: every value is valid UTF-8: `decode_offsets` with `utf8`
        // checked each value it took from a data page or from the dictionary
        // page (`Self::dictionary`), and `decode_dict_bytes` copies whole
        // values of that dictionary; null slots are empty. The offsets are
        // valid as above.
        let array = unsafe { GenericStringArray::<O>::new_unchecked(offsets, values, nulls) };
        Ok(Arc::new(array))
    }
}

/// Byte arrays as views (`Utf8View` with `utf8`, `BinaryView`): values of
/// more than 12 bytes point into the page buffers, which the array keeps,
/// and into the dictionary page.
pub(super) struct Views {
    views: Vec<u128>,
    buffers: Vec<Buffer>,
    /// The page whose buffer is in `buffers`, and its index.
    page: Option<(u64, u32)>,
    /// The index of the first dictionary buffer in `buffers`, once added.
    dict_shift: Option<u32>,
    utf8: bool,
}

impl Views {
    pub(super) fn new(utf8: bool) -> Self {
        Self {
            views: Vec::new(),
            buffers: Vec::new(),
            page: None,
            dict_shift: None,
            utf8,
        }
    }

    fn next_buffer(&self) -> Result<u32> {
        u32::try_from(self.buffers.len())
            .map_err(|_| ParquetError::General("too many view buffers".to_string()))
    }

    /// The index of the buffer of `page` in the batch, adding it first.
    fn page_buffer(&mut self, page: &PageCtx<'_>) -> Result<u32> {
        if let Some((id, index)) = self.page
            && id == page.id
        {
            return Ok(index);
        }
        let index = self.next_buffer()?;
        self.buffers.push(page.buffer.clone());
        self.page = Some((page.id, index));
        Ok(index)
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
}

impl Family for Views {
    type Dict = ViewDictionary;

    fn dictionary(&self, page: &Buffer, n: usize) -> Result<ViewDictionary> {
        let mut views = Vec::new();
        decode_views(page.as_slice(), n, self.utf8, 0, 0, &mut views)?;
        ViewDictionary::try_new(views, vec![page.clone()])
    }

    fn reserve(&mut self, rows: usize) -> Result<()> {
        reserve(&mut self.views, rows)
    }

    fn dense(
        &mut self,
        values: &mut Values<'_>,
        dict: Option<&ViewDictionary>,
        page: &PageCtx<'_>,
        n: usize,
    ) -> Result<usize> {
        match values {
            Values::Plain { data, pos } => {
                let index = self.page_buffer(page)?;
                let base = page.values_start + *pos;
                let input = Values::rest(data, *pos);
                *pos += decode_views(input, n, self.utf8, index, base, &mut self.views)?;
            }
            Values::Dictionary(indices) => {
                let dict = dict.ok_or_else(no_dictionary)?;
                let shift = self.dict_buffers(dict)?;
                decode_dict_views(indices, dict, shift, n, &mut self.views)?;
            }
            Values::Rle(_) => return Err(wrong_encoding("RLE")),
        }
        Ok(n)
    }

    fn spaced(
        &mut self,
        values: &mut Values<'_>,
        dict: Option<&ViewDictionary>,
        page: &PageCtx<'_>,
        slots: &Slots<'_>,
    ) -> Result<usize> {
        let validity = slots.validity(slots.len)?;
        match values {
            Values::Dictionary(indices) => {
                let dict = dict.ok_or_else(no_dictionary)?;
                let shift = self.dict_buffers(dict)?;
                decode_dict_views_spaced(indices, dict, shift, &validity, &mut self.views)?;
            }
            _ => {
                let start = self.views.len();
                self.dense(values, dict, page, slots.valid)?;
                spread_in_place(&mut self.views, start, &validity)?;
            }
        }
        Ok(slots.len)
    }

    fn nulls(&mut self, n: usize) -> Result<()> {
        reserve(&mut self.views, n)?;
        self.views.resize(self.views.len() + n, 0);
        Ok(())
    }

    fn skip(&mut self, values: &mut Values<'_>, n: usize) -> Result<()> {
        skip_values(values, n)
    }

    fn finish(&mut self, len: usize, nulls: Option<NullBuffer>) -> Result<ArrayRef> {
        let views = ScalarBuffer::from(std::mem::take(&mut self.views));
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
            // the index `page_buffer` gave it; `ViewDictionary::try_new`
            // checked the views of the dictionary for its buffers, which
            // `decode_dict_views` shifts to their index in `buffers`; null
            // slots are the empty view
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
        // SAFETY: the views are valid for the buffers, as above, and every
        // value is valid UTF-8: `decode_views` with `utf8` checked the
        // values of the data pages and of the dictionary page
        // (`Self::dictionary`), whose views `decode_dict_views` copies
        let array =
            unsafe { GenericByteViewArray::<StringViewType>::new_unchecked(views, buffers, nulls) };
        Ok(Arc::new(array))
    }
}
