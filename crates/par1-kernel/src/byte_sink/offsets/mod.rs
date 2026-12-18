//! Safe convenience wrappers and single-entry dictionary writer layered above
//! [`OffsetSink`] and [`OffsetBatch`].

mod core;

use par1_format::errors::{ParquetError, Result};
use par1_ir::Offset;
use par1_ir::column::Scalar;

use crate::gather_table::{check_max, max_index};

use super::dict::OffsetDictionary;
use super::errors::{ByteInput, room_fits, utf8_or_err, value_offset_overflow};

use core::append_slices;
pub(crate) use core::{
    ByteOut, DictByteOut, DictOutOp, FixedWidthDictSink, PlainOutOp, append_prefixed,
};
pub use core::{OffsetBatch, OffsetSink};

/// Appends `src` to `values` using inline short-span copies.
#[inline(always)]
pub(crate) fn append_inline(values: &mut Vec<u8>, src: &[u8]) -> Result<()> {
    append_slices(values, src, &[])
}

/// Appends `prefix`, then `suffix`, to `values` using inline short-span copies.
#[inline(never)]
pub(crate) fn append_two(values: &mut Vec<u8>, prefix: &[u8], suffix: &[u8]) -> Result<()> {
    append_slices(values, prefix, suffix)
}

/// Single-entry dictionary sink opened by [`OffsetSink::dict_sink`].
pub struct DictOffsetSink<'a, 'd, D: Offset + Scalar, O: Offset> {
    sink: &'a mut OffsetSink<O>,
    dict: &'d OffsetDictionary<D>,
}

impl<D: Offset + Scalar, O: Offset> DictOffsetSink<'_, '_, D, O> {
    /// Appends dictionary entry `key` if its bytes fit within `limit`
    /// (allowing a single oversize first entry up to `O::MAX_OFFSET`).
    #[inline(always)]
    pub fn push(&mut self, key: u32, limit: usize) -> Result<bool> {
        self.sink.push_dict_key(self.dict, key, limit)
    }
}

impl<O: Offset> OffsetSink<O> {
    /// Whether zero values have been accumulated.
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Byte length of the accumulated values payload.
    #[inline(always)]
    pub fn values_len(&self) -> usize {
        self.values_len_cap().0
    }

    /// Whether `values` is empty and has zero capacity.
    #[inline(always)]
    pub fn needs_values_pool(&self) -> bool {
        self.values_len_cap() == (0, 0)
    }

    #[inline(always)]
    fn check_push_room(&self, len: usize, limit: usize, allow_first: bool) -> Result<bool> {
        room_fits(
            self.values_len(),
            O::MAX_OFFSET,
            Some(limit),
            len,
            allow_first && self.is_empty(),
            value_offset_overflow,
        )
    }

    /// Appends `input` if its length fits within `limit` (validating UTF-8 for
    /// [`ByteInput::Raw`]).
    ///
    /// When `allow_first` is `true` and `self` is empty, a single value
    /// exceeding `limit` is still accepted as long as it fits within
    /// `O::MAX_OFFSET` (returning an overflow error otherwise).
    #[inline]
    pub fn push(&mut self, input: ByteInput<'_>, limit: usize, allow_first: bool) -> Result<bool> {
        let len = match input {
            ByteInput::Raw(b) => b.len(),
            ByteInput::Str(s) => s.len(),
        };
        if !self.check_push_room(len, limit, allow_first)? {
            return Ok(false);
        }
        self.push_verified(input)?;
        Ok(true)
    }

    /// Appends a pre-validated `&str` if its length fits within `limit` and
    /// `O::MAX_OFFSET`.
    ///
    /// Never allows an oversize first value: returns `Ok(false)` whenever
    /// `s.len()` exceeds the remaining budget under `limit.min(O::MAX_OFFSET)`.
    #[inline(always)]
    pub fn push_str(&mut self, s: &str, limit: usize) -> Result<bool> {
        self.push(ByteInput::Str(s), limit, false)
    }

    /// Appends `slice` if it fits within `limit`, validating UTF-8 when enabled.
    ///
    /// When `self` is empty, allows a single oversize first value exceeding
    /// `limit` as long as it fits within `O::MAX_OFFSET`.
    #[inline(always)]
    pub fn push_slice(&mut self, slice: &[u8], limit: usize) -> Result<bool> {
        self.push(ByteInput::Raw(slice), limit, true)
    }

    /// Appends entry `key` from `dict` if it fits within `limit` (verifying
    /// UTF-8 compatibility and allowing a single oversize first entry up to
    /// `O::MAX_OFFSET`).
    #[inline(always)]
    pub fn push_dict_key<D: Offset + Scalar>(
        &mut self,
        dict: &OffsetDictionary<D>,
        key: u32,
        limit: usize,
    ) -> Result<bool> {
        assert!(
            !self.is_utf8() || dict.is_utf8(),
            "non-UTF-8 OffsetDictionary used with UTF-8 OffsetSink"
        );
        self.push(dict.entry(key)?, limit, true)
    }

    /// Opens a single-entry dictionary sink bound to `dict` (verifying UTF-8 compatibility).
    #[inline(always)]
    pub fn dict_sink<'a, 'd, D: Offset + Scalar>(
        &'a mut self,
        dict: &'d OffsetDictionary<D>,
    ) -> DictOffsetSink<'a, 'd, D, O> {
        assert!(
            !self.is_utf8() || dict.is_utf8(),
            "non-UTF-8 OffsetDictionary used with UTF-8 OffsetSink"
        );
        DictOffsetSink { sink: self, dict }
    }
}

impl OffsetSink<i32> {
    /// Consumes `self` into a validated [`OffsetDictionary<i32>`] without re-validating.
    pub fn into_dictionary(mut self) -> Result<OffsetDictionary<i32>> {
        OffsetDictionary::from_leaf(self.finish(false)?)
    }
}

impl<D: Offset + Scalar, O: Offset> DictByteOut<'_, '_, D, O> {
    #[inline(never)]
    pub(crate) fn push_repeated(&mut self, key: u32, count: usize) -> Result<usize> {
        let offsets = self.dict().offsets();
        let values = self.dict().values();
        check_max(key, offsets.len() - 1)?;
        let idx = key as usize;
        let start = offsets[idx].as_usize();
        let end = offsets[idx + 1].as_usize();
        let src = &values[start..];
        let len = end - start;
        let mut done = 0;
        while done < count && self.push_value(src, len)? {
            done += 1;
        }
        Ok(done)
    }

    #[inline(always)]
    pub(crate) fn push_keys(&mut self, keys: &[u32]) -> Result<usize> {
        let offsets = self.dict().offsets();
        let values = self.dict().values();
        if !keys.is_empty() {
            check_max(max_index(keys), offsets.len() - 1)?;
        }
        let mut done = 0;
        for &k in keys {
            let idx = k as usize;
            let start = offsets[idx].as_usize();
            let end = offsets[idx + 1].as_usize();
            if !self.push_value(&values[start..], end - start)? {
                break;
            }
            done += 1;
        }
        Ok(done)
    }
}

impl<O: Offset> OffsetBatch<'_, O> {
    #[cold]
    #[inline(never)]
    fn on_error(&mut self, slice: &[u8], err: ParquetError) -> ParquetError {
        self.mark_failed();
        utf8_or_err(self.sink().is_utf8(), slice, err)
    }

    /// Stages a rejected string for bulk UTF-8 validation without emitting an offset.
    #[inline(always)]
    pub fn stage_rejected(&mut self, slice: &[u8]) -> Result<()> {
        if self.sink().is_utf8()
            && let Err(e) = self.stage_utf8_slice(slice)
        {
            self.mark_failed();
            return Err(e);
        }
        Ok(())
    }

    /// Appends `slice` if it fits (`Some(limit)` caps at `limit` while still
    /// allowing a single oversize first entry up to `O::MAX_OFFSET`; `None`
    /// checks [`Self::room`]).
    #[inline(always)]
    pub fn push(&mut self, slice: &[u8], limit: Option<usize>) -> Result<bool> {
        let fits = match limit {
            Some(lim) => self
                .sink()
                .check_push_room(slice.len(), lim, true)
                .map_err(|e| self.on_error(slice, e))?,
            None => slice.len() <= self.room(),
        };
        if !fits {
            return Ok(false);
        }
        self.append_entry(slice)
            .map_err(|e| self.on_error(slice, e))?;
        Ok(true)
    }

    /// Appends `src` if its length fits [`Self::room`], deferring UTF-8 validation to batch exit.
    #[inline(always)]
    pub fn push_span(&mut self, src: &[u8]) -> Result<bool> {
        self.push(src, None)
    }

    /// Appends `slice` if it fits `limit` (always allowing a single first entry within `O::MAX_OFFSET`).
    #[inline(always)]
    pub fn push_limited(&mut self, slice: &[u8], limit: usize) -> Result<bool> {
        self.push(slice, Some(limit))
    }
}
