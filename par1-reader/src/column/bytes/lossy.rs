//! Strings read with invalid UTF-8 replaced (`Utf8Mode::Replace`): the
//! families [`LossyOffsets`] and [`LossyViews`], around [`Offsets`] and
//! [`Views`].
//!
//! Every maximal invalid sequence of a value becomes U+FFFD, as
//! `String::from_utf8_lossy` does. Valid values cost what they cost in
//! strict mode: they are validated as there, and only a call whose values
//! fail takes the slow path, which replaces in the values of that call the
//! invalid ones alone. A `DELTA_BYTE_ARRAY` value is the bytes of its prefix
//! and suffix as stored, replaced as a whole: the prefix is taken from the
//! stored value before it, never from its replacement.
//!
//! Replacement makes values longer (a byte of an invalid sequence of one
//! byte takes the three of U+FFFD): a batch's values may then pass the byte
//! budgets of its family, by at most three times, and a batch of 32-bit
//! offsets whose values would pass 2 GiB is an error. A replaced value of
//! more than 12 bytes of a view array is copied to the buffer of the batch
//! that holds the values built from `DELTA_BYTE_ARRAY` pages.

use std::borrow::Cow;

use arrow_array::{ArrayRef, OffsetSizeTrait};
use arrow_buffer::{Buffer, NullBuffer};
use par1_format::errors::{ParquetError, Result};
use par1_format::types::Encoding;
use par1_kernel::delta::DeltaLengthDecoder;
use par1_kernel::dict::gather::{OffsetDictionary, ViewDictionary};
use par1_kernel::plain::decode_bytes::decode_views;

use super::super::chunk::{
    ByteValues, DictionaryCtx, Family, Indices, PageCtx, Slots, Values, indices,
};
use super::{Offsets, Views, any_long};

/// Whether every value of `data`, the values from offset `base`, starts at
/// a character boundary, given the offsets of the value starts.
fn starts_at_boundaries<O: OffsetSizeTrait>(data: &[u8], base: usize, starts: &[O]) -> bool {
    starts.iter().fold(true, |ok, &s| {
        // A start at the end is that of an empty value
        let b = data.get(s.as_usize().wrapping_sub(base)).copied();
        ok & b.is_none_or(|b| (b as i8) >= -0x40)
    })
}

#[cold]
fn overflow(bytes: usize) -> ParquetError {
    ParquetError::General(format!(
        "replacing invalid UTF-8 makes {bytes} bytes of values, past the offsets of the batch; \
         read with a smaller batch size"
    ))
}

/// The values of `offsets` into `values` from `first` on, each replaced if
/// invalid: appended to `out_offsets` and `out_values`.
fn replace_values<O: OffsetSizeTrait>(
    offsets: &[O],
    values: &[u8],
    base: usize,
    out_offsets: &mut Vec<O>,
    out_values: &mut Vec<u8>,
) -> Result<()> {
    for w in offsets.windows(2) {
        let (start, end) = (w[0].as_usize() - base, w[1].as_usize() - base);
        let value = values.get(start..end).unwrap_or_default();
        out_values.extend_from_slice(String::from_utf8_lossy(value).as_bytes());
        let end = out_values.len();
        out_offsets.push(O::from_usize(end).ok_or_else(|| overflow(end))?);
    }
    Ok(())
}

/// Strings as offsets `O` into one values buffer, with invalid UTF-8
/// replaced.
pub(in crate::column) struct LossyOffsets<O: OffsetSizeTrait> {
    /// The binary family: it decodes the values unchecked.
    inner: Offsets<O>,
}

impl<O: OffsetSizeTrait> LossyOffsets<O> {
    pub(in crate::column) fn new() -> Self {
        Self {
            inner: Offsets::new(false),
        }
    }

    /// Checks the values appended from slot `first` on, as the strict
    /// kernels check them, and replaces those that are not UTF-8.
    fn check(&mut self, first: usize) -> Result<()> {
        let offsets = &self.inner.offsets;
        let (Some(start), Some(starts)) = (
            offsets.get(first),
            offsets.get(first..offsets.len().saturating_sub(1)),
        ) else {
            return Ok(());
        };
        let base = start.as_usize();
        let data = self.inner.values.get(base..).unwrap_or_default();
        if data.is_ascii()
            || (std::str::from_utf8(data).is_ok() && starts_at_boundaries(data, base, starts))
        {
            return Ok(());
        }
        self.replace(first)
    }

    /// Replaces the values from slot `first` on.
    #[cold]
    #[inline(never)]
    fn replace(&mut self, first: usize) -> Result<()> {
        let Offsets {
            offsets, values, ..
        } = &mut self.inner;
        let old = offsets.split_off(first);
        let Some(base) = old.first().map(|o| o.as_usize()) else {
            return Ok(());
        };
        let raw = values.split_off(base);
        offsets.push(O::usize_as(base));
        replace_values(&old, &raw, base, offsets, values)
    }

    /// The dictionary of the `n` PLAIN values of `page`, replaced.
    fn dictionary(&self, page: &Buffer, n: usize) -> Result<OffsetDictionary<i32>> {
        let dict = self.inner.dictionary(page, n)?;
        let (offsets, values) = (dict.offsets(), dict.values().as_slice());
        let starts = offsets
            .get(..offsets.len().saturating_sub(1))
            .unwrap_or_default();
        if values.is_ascii()
            || (std::str::from_utf8(values).is_ok() && starts_at_boundaries(values, 0, starts))
        {
            return Ok(dict);
        }
        let (mut new_offsets, mut new_values) = (vec![0i32], Vec::new());
        replace_values(offsets, values, 0, &mut new_offsets, &mut new_values)?;
        OffsetDictionary::try_new(new_offsets, Buffer::from_vec(new_values))
    }
}

impl<O: OffsetSizeTrait> Family for LossyOffsets<O> {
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
        self.inner.other(encoding, section)
    }

    fn max_rows(&self) -> usize {
        self.inner.max_rows()
    }

    fn reserve(&mut self, rows: usize) -> Result<()> {
        self.inner.reserve(rows)
    }

    fn dense<'a>(
        &mut self,
        values: &mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
        page: &PageCtx<'_>,
        n: usize,
    ) -> Result<usize> {
        let first = self.inner.offsets.len() - 1;
        let taken = self.inner.dense(values, page, n)?;
        // The values of the dictionary were replaced already
        if !matches!(values, Values::Encoded(_)) {
            self.check(first)?;
        }
        Ok(taken)
    }

    fn spaced<'a>(
        &mut self,
        values: &mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
        page: &PageCtx<'_>,
        slots: &Slots<'_>,
    ) -> Result<usize> {
        let first = self.inner.offsets.len() - 1;
        let taken = self.inner.spaced(values, page, slots)?;
        if !matches!(values, Values::Encoded(_)) {
            self.check(first)?;
        }
        Ok(taken)
    }

    fn nulls(&mut self, n: usize) -> Result<()> {
        self.inner.nulls(n)
    }

    fn skip<'a>(
        &mut self,
        values: &mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
        n: usize,
    ) -> Result<()> {
        self.inner.skip(values, n)
    }

    fn finish(&mut self, len: usize, nulls: Option<NullBuffer>) -> Result<ArrayRef> {
        // Every value is UTF-8 now: the binary family makes a string array
        self.inner.utf8 = true;
        let array = self.inner.finish(len, nulls);
        self.inner.utf8 = false;
        array
    }
}

/// The view of `value`, of at most 12 bytes.
fn inline_view(value: &[u8]) -> u128 {
    let mut b = [0u8; 16];
    b[..4].copy_from_slice(&(value.len() as u32).to_le_bytes());
    b[4..4 + value.len()].copy_from_slice(value);
    u128::from_le_bytes(b)
}

/// The view of `value`, of more than 12 bytes, at `offset` of buffer
/// `buffer`.
fn long_view(value: &[u8], buffer: u32, offset: u32) -> u128 {
    let head = value.first_chunk::<4>().copied().unwrap_or_default();
    u128::from(value.len() as u32)
        | (u128::from(u32::from_le_bytes(head)) << 32)
        | (u128::from(buffer) << 64)
        | (u128::from(offset) << 96)
}

/// The value of view `v`, whose buffers are `buffers` but for buffer
/// `built.0`, which is `built.1`, and whose bytes, for a value of at most 12
/// bytes, are `inline`; empty if it points nowhere.
fn view_value<'v>(
    v: u128,
    inline: &'v [u8; 16],
    buffers: &'v [Buffer],
    built: (Option<u32>, &'v [u8]),
) -> &'v [u8] {
    let len = v as u32 as usize;
    match len <= 12 {
        true => &inline[4..4 + len],
        false => long_value(v, buffers, built),
    }
}

/// [`view_value`] of a view of a value of more than 12 bytes.
fn long_value<'v>(v: u128, buffers: &'v [Buffer], built: (Option<u32>, &'v [u8])) -> &'v [u8] {
    let len = v as u32 as usize;
    let (index, offset) = ((v >> 64) as u32, (v >> 96) as u32 as usize);
    let buffer = match built {
        (Some(b), data) if b == index => data,
        _ => buffers
            .get(index as usize)
            .map_or(&[][..], |b| b.as_slice()),
    };
    offset
        .checked_add(len)
        .and_then(|end| buffer.get(offset..end))
        .unwrap_or_default()
}

/// How to put the values decoder of a call back where it was.
enum Saved<'a> {
    Pos(usize),
    Length(DeltaLengthDecoder<'a>),
}

/// Strings as views (`Utf8View`), with invalid UTF-8 replaced.
pub(in crate::column) struct LossyViews {
    /// The string family, which checks the values as in strict mode; set to
    /// binary for the calls that cannot be checked as they decode.
    inner: Views,
}

impl LossyViews {
    pub(in crate::column) fn new() -> Self {
        Self {
            inner: Views::new(true),
        }
    }

    /// Replaces the values of the views from `start` on that are not
    /// UTF-8; those of more than 12 bytes go to the built buffer.
    ///
    /// A value is checked whole, but for one that points at the start of
    /// the long value before it, valid (a `DELTA_BYTE_ARRAY` value that is
    /// a prefix of the one before), which is valid if it ends at a character
    /// boundary of it: the checks of strict mode.
    fn replace(&mut self, start: usize) -> Result<()> {
        let inner = &self.inner;
        let built = (inner.built_index, inner.built.as_slice());
        let mut bad: Vec<(usize, String)> = Vec::new();
        // The buffer and offset of the last long value, and the value, if
        // it is valid
        let mut prev: Option<(u64, &[u8])> = None;
        let views = inner.views.get(start..).unwrap_or_default();
        for (i, &v) in views.iter().enumerate() {
            let len = v as u32 as usize;
            let at = (v >> 64) as u64;
            if len > 12
                && let Some((p_at, p)) = prev
                && p_at == at
                && len <= p.len()
                && p.get(len).is_none_or(|&b| (b as i8) >= -0x40)
            {
                continue;
            }
            let inline = v.to_le_bytes();
            let replaced = match len > 12 {
                true => {
                    let value = long_value(v, &inner.buffers, built);
                    let replaced = String::from_utf8_lossy(value);
                    prev = matches!(replaced, Cow::Borrowed(_)).then_some((at, value));
                    replaced
                }
                false => String::from_utf8_lossy(&inline[4..4 + len]),
            };
            if let Cow::Owned(s) = replaced {
                bad.push((start + i, s));
            }
        }
        if bad.is_empty() {
            return Ok(());
        }
        self.replace_views(bad)
    }

    #[cold]
    #[inline(never)]
    fn replace_views(&mut self, bad: Vec<(usize, String)>) -> Result<()> {
        let inner = &mut self.inner;
        for (slot, value) in bad {
            let view = match value.len() <= 12 {
                true => inline_view(value.as_bytes()),
                false => {
                    let index = match inner.built_index {
                        Some(index) => index,
                        None => {
                            let index = inner.next_buffer()?;
                            inner.buffers.push(Buffer::from_vec(Vec::<u8>::new()));
                            inner.built_index = Some(index);
                            index
                        }
                    };
                    let at = inner.built.len();
                    let offset = u32::try_from(at)
                        .ok()
                        .filter(|_| u32::try_from(at + value.len()).is_ok())
                        .ok_or_else(|| overflow(at + value.len()))?;
                    inner.built.extend_from_slice(value.as_bytes());
                    long_view(value.as_bytes(), index, offset)
                }
            };
            if let Some(v) = inner.views.get_mut(slot) {
                *v = view;
            }
        }
        Ok(())
    }

    /// Runs `f`, a call of the string family, on `values`; if it fails, runs
    /// it again unchecked from where `values` were and replaces the invalid
    /// values (the error is that of the first call if the second fails too).
    fn call<'a>(
        &mut self,
        values: &mut Values<'a, Indices<'a, ViewDictionary>, ByteValues<'a>>,
        f: impl Fn(
            &mut Views,
            &mut Values<'a, Indices<'a, ViewDictionary>, ByteValues<'a>>,
        ) -> Result<usize>,
    ) -> Result<usize> {
        let start = self.inner.views.len();
        let saved = match values {
            // The dictionary was replaced already
            Values::Encoded(_) => return f(&mut self.inner, values),
            // Checked a value at a time, as strict mode does: unchecked, then
            // replaced
            Values::Other(ByteValues::Bytes(_)) => {
                self.inner.utf8 = false;
                let taken = f(&mut self.inner, values);
                self.inner.utf8 = true;
                let taken = taken?;
                self.replace(start)?;
                return Ok(taken);
            }
            Values::Plain { pos, .. } => Saved::Pos(*pos),
            Values::Other(ByteValues::Length(d)) => Saved::Length(d.clone()),
        };
        let first = match f(&mut self.inner, values) {
            Ok(taken) => return Ok(taken),
            Err(e) => e,
        };
        match (saved, &mut *values) {
            (Saved::Pos(at), Values::Plain { pos, .. }) => *pos = at,
            (Saved::Length(d), Values::Other(ByteValues::Length(now))) => *now = d,
            _ => return Err(first),
        }
        self.inner.views.truncate(start);
        self.inner.utf8 = false;
        let taken = f(&mut self.inner, values);
        self.inner.utf8 = true;
        let Ok(taken) = taken else {
            return Err(first);
        };
        self.replace(start)?;
        Ok(taken)
    }

    /// The dictionary of the `n` PLAIN values of `page`, replaced.
    fn dictionary(&self, page: &Buffer, n: usize) -> Result<ViewDictionary> {
        let mut views = Vec::new();
        decode_views(page.as_slice(), n, false, 0, 0, &mut views)?;
        let mut buffers = match any_long(&views) {
            true => vec![page.clone()],
            false => Vec::new(),
        };
        let mut repaired = Vec::new();
        let repaired_index = buffers.len() as u32;
        for v in &mut views {
            let inline = v.to_le_bytes();
            let value = view_value(*v, &inline, &buffers, (None, &[]));
            if let Cow::Owned(s) = String::from_utf8_lossy(value) {
                *v = match s.len() <= 12 {
                    true => inline_view(s.as_bytes()),
                    false => {
                        let offset =
                            u32::try_from(repaired.len()).map_err(|_| overflow(repaired.len()))?;
                        repaired.extend_from_slice(s.as_bytes());
                        long_view(s.as_bytes(), repaired_index, offset)
                    }
                };
            }
        }
        if !repaired.is_empty() {
            buffers.push(Buffer::from_vec(repaired));
        }
        ViewDictionary::try_new(views, buffers)
    }
}

impl Family for LossyViews {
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
        self.inner.other(encoding, section)
    }

    fn max_rows(&self) -> usize {
        self.inner.max_rows()
    }

    fn reserve(&mut self, rows: usize) -> Result<()> {
        self.inner.reserve(rows)
    }

    fn dense<'a>(
        &mut self,
        values: &mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
        page: &PageCtx<'_>,
        n: usize,
    ) -> Result<usize> {
        self.call(values, |inner, v| inner.dense(v, page, n))
    }

    fn spaced<'a>(
        &mut self,
        values: &mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
        page: &PageCtx<'_>,
        slots: &Slots<'_>,
    ) -> Result<usize> {
        self.call(values, |inner, v| inner.spaced(v, page, slots))
    }

    fn nulls(&mut self, n: usize) -> Result<()> {
        self.inner.nulls(n)
    }

    fn skip<'a>(
        &mut self,
        values: &mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
        n: usize,
    ) -> Result<()> {
        self.inner.skip(values, n)
    }

    fn finish(&mut self, len: usize, nulls: Option<NullBuffer>) -> Result<ArrayRef> {
        self.inner.finish(len, nulls)
    }
}
