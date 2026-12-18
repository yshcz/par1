//! Invariant-preserving offset byte-array sink ([`OffsetSink`]) and
//! slack-padded byte writer.

use par1_format::errors::Result;
use par1_ir::column::Scalar;
use par1_ir::values::{BinaryValues, Utf8Values};
use par1_ir::{BitSlice, Offset};

use crate::bitpack::BitPackedSlice;
use crate::buffers::{InitCursor, commit_spare, offset_room, past_source};
use crate::gather_table::{
    gather_uniform_keys, gather_uniform_narrow, gather_uniform_rle, lut::PreparedLut,
};
use crate::spread::{spread_offsets_cursor, try_spread_in_place};

use super::super::dict::OffsetDictionary;
use super::super::errors::{
    ByteInput, OffsetLeaf, adopt_offsets, adopt_vec, check_add_bytes, check_byte_out_base,
    check_prefix_range, checked_bytes, finish_batch_result, finish_offset_parts, reserve_vec,
    strided_fits, take_empty_offsets, take_empty_vec, validate_appended_utf8,
    value_offset_overflow, verify_spread_count,
};
use super::super::staged_utf8::StagedUtf8;

const SLACK: usize = 64;

#[inline(always)]
fn fold(x: u128) -> u64 {
    x as u64 | (x >> 64) as u64
}

/// # Safety
/// `dst + at` is writable for `N` bytes.
#[inline(always)]
#[expect(
    unsafe_code,
    reason = "unaligned fixed-width word store into slack-padded output buffer"
)]
unsafe fn put<const N: usize>(dst: *mut u8, at: usize, block: &[u8; N]) -> u128 {
    // SAFETY: [caller] as the caller guarantees.
    unsafe { dst.add(at).cast::<[u8; N]>().write_unaligned(*block) };
    block
        .as_chunks::<16>()
        .0
        .iter()
        .fold(0, |acc, c| acc | u128::from_le_bytes(*c))
}

/// # Safety
/// `dst` is writable for `value.len()` bytes (when `value.len() >= A.max(B)`)
/// and does not overlap `value`.
#[inline(always)]
#[expect(
    unsafe_code,
    reason = "overlapping head/tail fixed-width stores covering short value"
)]
unsafe fn copy_ends<const A: usize, const B: usize>(value: &[u8], dst: *mut u8) -> Option<u128> {
    let (head, tail) = (value.first_chunk::<A>()?, value.last_chunk::<B>()?);
    // SAFETY: [caller] `dst` is writable for `value.len() >= A.max(B)` bytes.
    Some(unsafe { put(dst, 0, head) | put(dst, value.len() - B, tail) })
}

/// # Safety
/// `dst` is writable for `value.len()` bytes and does not overlap `value`.
#[inline(always)]
#[expect(
    unsafe_code,
    reason = "inline short-span copy and raw copy_nonoverlapping into output buffer"
)]
unsafe fn copy_value(value: &[u8], dst: *mut u8) -> u128 {
    let len = value.len();
    // SAFETY: [caller] `dst` is writable for `len` bytes and disjoint from `value`.
    let folded = unsafe {
        match len {
            16..=32 => copy_ends::<16, 16>(value, dst),
            33..=64 => copy_ends::<32, 32>(value, dst),
            65..=96 => copy_ends::<64, 32>(value, dst),
            97..=128 => copy_ends::<64, 64>(value, dst),
            _ => None,
        }
    };
    if let Some(seen) = folded {
        return seen;
    }
    // SAFETY: [caller] as the caller guarantees.
    unsafe { std::ptr::copy_nonoverlapping(value.as_ptr(), dst, len) };
    if value.is_ascii() { 0 } else { 0x80 }
}

/// # Safety
/// `dst` is writable for `value.len()` bytes and does not overlap `value`.
#[inline(always)]
#[expect(
    unsafe_code,
    reason = "inline overlapping word copy for short byte spans"
)]
unsafe fn copy_any(value: &[u8], dst: *mut u8) {
    // SAFETY: [caller] `dst` is writable for `value.len()` bytes and disjoint from `value`.
    unsafe {
        if value.len() >= 16 {
            copy_value(value, dst);
        } else if copy_ends::<8, 8>(value, dst).is_none() && copy_ends::<4, 4>(value, dst).is_none()
        {
            for (i, &b) in value.iter().enumerate() {
                dst.add(i).write(b);
            }
        }
    }
}

/// Appends `a` then `b` to `values` using inline overlapping word copies for short spans.
#[inline(always)]
#[expect(
    unsafe_code,
    reason = "write two slices into reserved Vec spare capacity and advance len"
)]
pub(super) fn append_slices(values: &mut Vec<u8>, a: &[u8], b: &[u8]) -> Result<()> {
    let total = check_add_bytes(a.len(), b.len())?;
    reserve_vec(values, total)?;
    let len = values.len();
    // SAFETY: [local] `reserve_vec` ensured `total` spare bytes disjoint from `a` and `b`.
    unsafe {
        let dst = values.as_mut_ptr().add(len);
        copy_any(a, dst);
        copy_any(b, dst.add(a.len()));
        values.set_len(len + total);
    }
    Ok(())
}

/// Appends `values[from..from + p]`, then `suffix`, to `values`.
#[inline(always)]
#[expect(
    unsafe_code,
    reason = "copy in-buffer prefix and suffix into reserved Vec spare capacity"
)]
pub(crate) fn append_prefixed(
    values: &mut Vec<u8>,
    from: usize,
    p: usize,
    suffix: &[u8],
) -> Result<()> {
    let total = check_prefix_range(values.len(), from, p, suffix.len())?;
    reserve_vec(values, total)?;
    let len = values.len();
    // SAFETY: [local] `from + p <= len` and `total` spare bytes at `len` do not overlap `from..from + p` or `suffix`.
    unsafe {
        let base = values.as_mut_ptr();
        copy_any(std::slice::from_raw_parts(base.add(from), p), base.add(len));
        copy_any(suffix, base.add(len + p));
        values.set_len(len + total);
    }
    Ok(())
}

#[cold]
#[inline(never)]
#[expect(
    unsafe_code,
    reason = "sync initialized values length before reserving additional capacity"
)]
fn grow_values(values: &mut Vec<u8>, keep: usize, len: usize) -> Result<()> {
    // SAFETY: [invariant] `keep` bytes are initialized and within capacity.
    unsafe { values.set_len(keep) };
    reserve_vec(values, len.saturating_add(SLACK))
}

#[cold]
#[inline(never)]
#[expect(
    unsafe_code,
    reason = "sync initialized offsets length before reserving additional capacity"
)]
fn grow_offsets<O>(offsets: &mut Vec<O>, len: usize) -> Result<()> {
    // SAFETY: [invariant] `len` offsets are initialized and within capacity.
    unsafe { offsets.set_len(len) };
    reserve_vec(offsets, 1)
}

/// Slack-padded byte-array values appender over an `(offsets, values)` pair.
pub(crate) struct ByteOut<'a, O: Offset> {
    offsets: &'a mut Vec<O>,
    values: &'a mut Vec<u8>,
    had: usize,
    first: usize,
    base: usize,
    room: usize,
    used: usize,
    fast: usize,
    dst: *mut u8,
    len: usize,
    off: *mut O,
    cap: usize,
    seen: u64,
    done: bool,
}

impl<'a, O: Offset> ByteOut<'a, O> {
    #[inline(always)]
    #[expect(
        unsafe_code,
        reason = "cache raw write cursor at end of reserved values buffer"
    )]
    pub(crate) fn new(
        offsets: &'a mut Vec<O>,
        values: &'a mut Vec<u8>,
        n: usize,
        max_bytes: usize,
    ) -> Result<Self> {
        let base = values.len();
        let room = check_byte_out_base::<O>(offsets.last().copied(), base, max_bytes)?;
        let had = offsets.len();
        reserve_vec(offsets, n.saturating_add(usize::from(had == 0)))?;
        reserve_vec(values, SLACK)?;
        if had == 0 {
            offsets.push(O::usize_as(base));
        }
        let fast = room.min((values.capacity() - base).saturating_sub(SLACK));
        Ok(Self {
            first: offsets.len() - 1,
            len: offsets.len(),
            off: offsets.as_mut_ptr(),
            cap: offsets.capacity(),
            // SAFETY: [invariant] `base` is the length of `values`, within capacity.
            dst: unsafe { values.as_mut_ptr().add(base) },
            offsets,
            values,
            had,
            base,
            room,
            used: 0,
            fast,
            seen: 0,
            done: false,
        })
    }

    #[inline(always)]
    #[expect(
        unsafe_code,
        reason = "write value bytes and offset into slack-padded reserved buffers"
    )]
    pub(crate) fn push(&mut self, src: &[u8], len: usize) -> Result<bool> {
        if len > self.fast - self.used {
            if len > self.room - self.used {
                return Ok(false);
            }
            grow_values(self.values, self.base + self.used, len)?;
            // SAFETY: [invariant] `base` is within capacity of `values`.
            self.dst = unsafe { self.values.as_mut_ptr().add(self.base) };
            self.fast = self
                .room
                .min((self.values.capacity() - self.base).saturating_sub(SLACK));
        }
        if self.len == self.cap {
            grow_offsets(self.offsets, self.len)?;
            self.off = self.offsets.as_mut_ptr();
            self.cap = self.offsets.capacity();
        }
        // SAFETY: [invariant] `dst + fast + SLACK` fits capacity and `used + len <= fast`.
        let dst = unsafe { self.dst.add(self.used) };
        let seen = match (src.first_chunk::<16>(), src.first_chunk::<64>()) {
            // SAFETY: [invariant] `dst` has at least `16 <= SLACK` writable bytes.
            (Some(b), _) if len <= 16 => unsafe { put(dst, 0, b) },
            // SAFETY: [invariant] `dst` has at least `64 <= SLACK` writable bytes.
            (_, Some(b)) if len <= 64 => unsafe { put(dst, 0, b) },
            _ => {
                let value = src.get(..len).ok_or_else(|| past_source(len))?;
                // SAFETY: [invariant] `dst` has at least `len` writable bytes.
                unsafe { copy_value(value, dst) }
            }
        };
        self.seen |= fold(seen);
        self.used += len;
        // SAFETY: [invariant] `self.len < self.cap`, checked above.
        unsafe {
            self.off
                .add(self.len)
                .write(O::usize_as(self.base + self.used))
        };
        self.len += 1;
        Ok(true)
    }

    #[inline(never)]
    #[expect(
        unsafe_code,
        reason = "copy equal-width strided values into pre-checked buffer capacity"
    )]
    pub(crate) fn push_strided(&mut self, src: &[u8], k: usize, w: usize, stride: usize) -> bool {
        debug_assert!(stride >= w);
        if !strided_fits(
            k,
            w,
            stride,
            self.fast - self.used,
            self.cap - self.len,
            src.len(),
        ) {
            return false;
        }
        let mut seen = 0u128;
        for j in 0..k {
            // SAFETY: [local] `j * stride + max(w, 16) <= src.len()` and `k * w <= fast - used` with `SLACK`.
            unsafe {
                let (from, dst) = (src.as_ptr().add(j * stride), self.dst.add(self.used));
                seen |= if w <= 16 {
                    put(dst, 0, &*from.cast::<[u8; 16]>())
                } else {
                    copy_value(std::slice::from_raw_parts(from, w), dst)
                };
                self.used += w;
                self.off
                    .add(self.len)
                    .write(O::usize_as(self.base + self.used));
                self.len += 1;
            }
        }
        self.seen |= fold(seen);
        true
    }

    #[inline(always)]
    #[expect(unsafe_code, reason = "commit initialized values and offsets lengths")]
    fn set_lens(&mut self) {
        // SAFETY: [invariant] `base + used` value bytes and `len` offsets are initialized.
        unsafe {
            self.values.set_len(self.base + self.used);
            self.offsets.set_len(self.len);
        }
    }

    #[inline(always)]
    pub(crate) fn len(&self) -> usize {
        self.len - 1 - self.first
    }
    #[inline(always)]
    pub(crate) fn surely_ascii(&self) -> bool {
        self.seen & u64::from_ne_bytes([0x80; 8]) == 0
    }

    #[inline]
    #[expect(
        unsafe_code,
        reason = "re-derive raw pointers after shared slice borrow for UTF-8 check"
    )]
    pub(crate) fn validate_utf8(&mut self) -> Result<()> {
        if self.surely_ascii() {
            return Ok(());
        }
        self.set_lens();
        let res = validate_appended_utf8(
            &self.values[self.base..self.base + self.used],
            self.base,
            &self.offsets[self.first..self.len - 1],
        );
        // SAFETY: [invariant] re-derive pointers after slice borrows under Stacked Borrows.
        unsafe {
            self.dst = self.values.as_mut_ptr().add(self.base);
            self.off = self.offsets.as_mut_ptr();
        }
        res
    }

    #[inline(always)]
    pub(crate) fn finish(mut self) -> usize {
        self.set_lens();
        self.done = true;
        self.len()
    }
}

impl<O: Offset> Drop for ByteOut<'_, O> {
    #[inline(always)]
    fn drop(&mut self) {
        if !self.done {
            self.offsets.truncate(self.had);
            self.values.truncate(self.base);
        }
    }
}

struct Rollback<'a, O: Offset> {
    sink: &'a mut OffsetSink<O>,
    generation: u64,
    offsets_len: usize,
    values_len: usize,
    committed: bool,
}

impl<'a, O: Offset> Rollback<'a, O> {
    #[inline(always)]
    fn new(sink: &'a mut OffsetSink<O>) -> Self {
        Self {
            generation: sink.generation,
            offsets_len: sink.offsets.len(),
            values_len: sink.values.len(),
            committed: false,
            sink,
        }
    }

    #[inline(always)]
    fn commit(mut self) {
        self.committed = true;
    }
}

impl<O: Offset> Drop for Rollback<'_, O> {
    #[inline(always)]
    fn drop(&mut self) {
        if self.committed {
            return;
        }
        let s = &mut *self.sink;
        if s.generation != self.generation
            || s.offsets.len() < self.offsets_len
            || s.values.len() < self.values_len
        {
            s.offsets.clear();
            s.offsets.push(O::ZERO);
            s.values.clear();
            s.bump();
        } else {
            s.offsets.truncate(self.offsets_len);
            s.values.truncate(self.values_len);
        }
    }
}

/// Invariant-preserving accumulator for `par1-ir` offset-backed leaves
/// ([`Utf8Values`] / [`BinaryValues`] with `i32` or `i64` offsets).
///
/// Maintains monotonic non-overflowing offsets and (when `is_utf8` is `true`)
/// strict UTF-8 validity across every append. Append values through
/// [`Self::with_batch`], `decode_offsets_into`, or `decode_dict_bytes_into`,
/// pad or scatter nulls with [`Self::push_nulls`] and
/// [`Self::spread_in_place`], and wrap multi-step appends in
/// [`Self::try_transaction`] for atomic rollback on error or unwind. Reuse
/// backing allocations across batches via [`Self::adopt_pool`] /
/// [`Self::take_empty_pool`], and materialize the validated [`OffsetLeaf`]
/// with [`Self::finish`].
pub struct OffsetSink<O: Offset> {
    offsets: Vec<O>,
    values: Vec<u8>,
    is_utf8: bool,
    generation: u64,
}

pub(crate) trait PlainOutOp<O: Offset> {
    type Output;
    fn run(self, out: &mut ByteOut<'_, O>) -> Result<Self::Output>;
}

pub(crate) trait DictOutOp<'d, D: Offset + Scalar, O: Offset> {
    type Output;
    fn run(self, batch: &mut DictByteOut<'_, 'd, D, O>) -> Result<Self::Output>;
}

impl<O: Offset> OffsetSink<O> {
    /// Creates an empty offset sink (`is_utf8 == true` enforces strict UTF-8).
    pub fn new(is_utf8: bool) -> Self {
        Self {
            offsets: vec![O::ZERO],
            values: Vec::new(),
            is_utf8,
            generation: 0,
        }
    }

    #[inline(always)]
    fn bump(&mut self) {
        self.generation = self.generation.wrapping_add(1);
    }

    /// Whether strict UTF-8 validation is active.
    #[inline(always)]
    pub fn is_utf8(&self) -> bool {
        self.is_utf8
    }
    /// Number of values accumulated so far.
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.offsets.len() - 1
    }
    /// Current `(values.len(), values.capacity())`.
    #[inline(always)]
    pub fn values_len_cap(&self) -> (usize, usize) {
        (self.values.len(), self.values.capacity())
    }
    /// Bytes of the most recently appended value, if non-empty.
    #[inline(always)]
    pub(crate) fn last_value(&self) -> Option<&[u8]> {
        let n = self.offsets.len();
        (n >= 2).then(|| &self.values[self.offsets[n - 2].as_usize()..])
    }
    /// Reserves room for `additional` offset slots.
    #[inline]
    pub fn reserve_offsets(&mut self, additional: usize) -> Result<()> {
        reserve_vec(&mut self.offsets, additional)
    }
    /// Reserves room for `additional` value bytes.
    #[inline]
    pub fn reserve_values(&mut self, additional: usize) -> Result<()> {
        reserve_vec(&mut self.values, additional)
    }

    /// Adopts pooled `offsets` and/or `values` buffers when currently empty.
    #[inline]
    pub fn adopt_pool(&mut self, offsets: Option<Vec<O>>, values: Option<Vec<u8>>) {
        adopt_offsets(&mut self.offsets, offsets);
        adopt_vec(&mut self.values, values, true);
    }

    /// Detaches empty pooled `offsets` and/or `values` buffers for reuse.
    #[inline]
    pub fn take_empty_pool(&mut self) -> (Option<Vec<O>>, Option<Vec<u8>>) {
        (
            take_empty_offsets(&mut self.offsets),
            take_empty_vec(&mut self.values, true),
        )
    }

    /// Executes `f` with atomic rollback on error or unwind.
    #[inline]
    pub fn try_transaction<R>(&mut self, f: impl FnOnce(&mut Self) -> Result<R>) -> Result<R> {
        let guard = Rollback::new(self);
        let res = f(guard.sink);
        if res.is_ok() {
            guard.commit();
        }
        res
    }

    /// Appends `n` empty/null offsets repeating the current payload end.
    #[inline]
    pub fn push_nulls(&mut self, n: usize) -> Result<()> {
        reserve_vec(&mut self.offsets, n)?;
        let last = self.offsets.last().copied().unwrap_or(O::ZERO);
        self.offsets.resize(self.offsets.len() + n, last);
        Ok(())
    }

    /// Spreads dense offsets from `start` back-to-front across `validity`.
    #[inline]
    pub fn spread_in_place(&mut self, start: usize, validity: &BitSlice<'_>) -> Result<()> {
        let validity = verify_spread_count(self.offsets.len(), start, 1, validity, "offsets")?;
        let total = validity
            .len()
            .checked_add(1)
            .ok_or_else(|| value_offset_overflow(validity.len()))?;
        self.bump();
        try_spread_in_place(&mut self.offsets, start, total, |s| {
            spread_offsets_cursor(s, &validity);
        })
    }

    #[inline(always)]
    fn append_checked(&mut self, slice: &[u8]) -> Result<()> {
        reserve_vec(&mut self.offsets, 1)?;
        reserve_vec(&mut self.values, slice.len())?;
        self.values.extend_from_slice(slice);
        self.offsets.push(O::usize_as(self.values.len()));
        Ok(())
    }

    #[inline(always)]
    pub(super) fn push_verified(&mut self, input: ByteInput<'_>) -> Result<()> {
        let bytes = checked_bytes(self.is_utf8, input)?;
        self.append_checked(bytes)
    }

    #[inline(always)]
    pub(crate) fn with_plain_out<F: PlainOutOp<O>>(
        &mut self,
        n: usize,
        max_bytes: usize,
        f: F,
    ) -> Result<(F::Output, usize)> {
        let is_utf8 = self.is_utf8;
        let mut out = ByteOut::new(&mut self.offsets, &mut self.values, n, max_bytes)?;
        let res = f.run(&mut out);
        if is_utf8 {
            out.validate_utf8()?;
        }
        Ok((res?, out.finish()))
    }

    #[inline(always)]
    pub(crate) fn with_dict_out<'d, D: Offset + Scalar, F: DictOutOp<'d, D, O>>(
        &mut self,
        dict: &'d OffsetDictionary<D>,
        n: usize,
        max_bytes: usize,
        f: F,
    ) -> Result<(F::Output, usize)> {
        assert!(
            !self.is_utf8 || dict.is_utf8(),
            "non-UTF-8 OffsetDictionary used with UTF-8 OffsetSink"
        );
        let mut batch = DictByteOut {
            out: ByteOut::new(&mut self.offsets, &mut self.values, n, max_bytes)?,
            dict,
        };
        let val = f.run(&mut batch)?;
        Ok((val, batch.out.finish()))
    }

    #[inline]
    pub(crate) fn with_fixed_width_dict<D: Offset + Scalar>(
        &mut self,
        dict: &OffsetDictionary<D>,
        n: usize,
        max_bytes: usize,
        f: impl FnOnce(&mut FixedWidthDictSink<'_, '_, O>, usize) -> Result<()>,
    ) -> Result<Option<usize>> {
        assert!(
            !self.is_utf8 || dict.is_utf8(),
            "non-UTF-8 OffsetDictionary used with UTF-8 OffsetSink"
        );
        let base = self.values.len();
        let Some((dict_bytes, width, bytes)) =
            dict.equal_width_slice(n, offset_room::<O>(base, max_bytes))
        else {
            return Ok(None);
        };
        let prepared = PreparedLut::prepare_fixed_width(dict_bytes, width);
        reserve_vec(&mut self.offsets, n)?;
        reserve_vec(&mut self.values, bytes)?;
        let mut out = FixedWidthDictSink {
            guard: Rollback::new(self),
            dict_bytes,
            prepared,
            width,
            remaining: n,
        };
        f(&mut out, width)?;
        assert!(out.remaining == 0 && out.guard.sink.values.len() == base + bytes);
        let offs = &mut out.guard.sink.offsets;
        offs.extend((1..=n).map(|k| O::usize_as(base + k * width)));
        out.guard.commit();
        Ok(Some(n))
    }

    /// Runs `f` against a unified bulk/staged [`OffsetBatch`] with atomic rollback on error or unwind.
    #[inline]
    pub fn with_batch<R>(
        &mut self,
        n_hint: usize,
        max_bytes: usize,
        f: impl FnOnce(&mut OffsetBatch<'_, O>) -> Result<R>,
    ) -> Result<R> {
        let (base, first) = (self.values.len(), self.offsets.len() - 1);
        let room = offset_room::<O>(base, max_bytes);
        if n_hint > 0 {
            reserve_vec(&mut self.offsets, n_hint)?;
        }
        let mut batch = OffsetBatch {
            guard: Rollback::new(self),
            base,
            first,
            room,
            taken: 0,
            failed: false,
            staged: StagedUtf8::new(),
        };
        let res = f(&mut batch);
        let val = finish_batch_result(batch.validate_pending_utf8(), res, batch.failed)?;
        batch.guard.commit();
        Ok(val)
    }

    /// Commits accumulated offsets and values into a validated [`OffsetLeaf<O>`]
    /// and resets `self` to empty.
    ///
    /// When `fit_excess` is `true`, oversized buffers may be shrunk to fit;
    /// offset monotonicity is verified on construction while UTF-8 leaves skip
    /// re-scanning because every writer validated UTF-8 on append.
    pub fn finish(&mut self, fit_excess: bool) -> Result<OffsetLeaf<O>>
    where
        O: Scalar,
    {
        self.bump();
        let raw_o = std::mem::replace(&mut self.offsets, vec![O::ZERO]);
        let raw_v = std::mem::take(&mut self.values);
        let (offsets, values) = finish_offset_parts(raw_o, raw_v, fit_excess)?;
        if self.is_utf8 {
            // SAFETY: [invariant] offsets are monotonic, bounded by `values.len()`,
            // and every writer on `OffsetSink` validated UTF-8 and char boundaries.
            #[expect(
                unsafe_code,
                reason = "offsets and UTF-8 validity are maintained by OffsetSink invariants"
            )]
            Ok(OffsetLeaf::Utf8(unsafe {
                Utf8Values::new_unchecked(offsets, values)
            }))
        } else {
            Ok(OffsetLeaf::Binary(BinaryValues::try_new(offsets, values)?))
        }
    }
}

pub(crate) struct FixedWidthDictSink<'a, 'd, O: Offset> {
    guard: Rollback<'a, O>,
    dict_bytes: &'d [u8],
    prepared: PreparedLut,
    width: usize,
    remaining: usize,
}

impl<'d, O: Offset> FixedWidthDictSink<'_, 'd, O> {
    #[inline(always)]
    pub(crate) fn has_lut(&self) -> bool {
        self.prepared.is_active()
    }
    #[inline(always)]
    fn write_run(
        &mut self,
        len: usize,
        f: impl FnOnce(usize, &'d [u8], &PreparedLut, &mut InitCursor<'_, u8>) -> Result<()>,
    ) -> Result<()> {
        assert!(len <= self.remaining);
        let (w, d, p) = (self.width, self.dict_bytes, &self.prepared);
        commit_spare(&mut self.guard.sink.values, Some(len * w), |c| {
            f(w, d, p, c).inspect(|()| assert_eq!(c.len(), len * w))
        })?;
        self.remaining -= len;
        Ok(())
    }
    #[inline(always)]
    pub(crate) fn push_rle(&mut self, value: u32, len: usize) -> Result<()> {
        self.write_run(len, |w, d, _, c| gather_uniform_rle(w, d, value, len, c))
    }
    #[inline(always)]
    pub(crate) fn push_narrow<const W: usize, const N: usize>(
        &mut self,
        data: BitPackedSlice<'_>,
        offset: usize,
        len: usize,
    ) -> Result<()> {
        self.write_run(len, |w, d, _, c| {
            gather_uniform_narrow::<W, N>(w, d, data, offset, len, c)
        })
    }
    #[inline(always)]
    pub(crate) fn push_keys(&mut self, keys: &[u32]) -> Result<()> {
        self.write_run(keys.len(), |w, d, p, c| {
            gather_uniform_keys(w, d, keys, p, c)
        })
    }
}

pub(crate) struct DictByteOut<'a, 'd, D: Offset + Scalar, O: Offset> {
    out: ByteOut<'a, O>,
    dict: &'d OffsetDictionary<D>,
}

impl<'d, D: Offset + Scalar, O: Offset> DictByteOut<'_, 'd, D, O> {
    #[inline(always)]
    pub(super) fn dict(&self) -> &'d OffsetDictionary<D> {
        self.dict
    }
    #[inline(always)]
    pub(super) fn push_value(&mut self, src: &[u8], len: usize) -> Result<bool> {
        self.out.push(src, len)
    }
}

/// Closure-scoped offset batch opened by [`OffsetSink::with_batch`].
///
/// Uses `#[repr(C)]` so hot cursor fields stay ahead of the 4 KiB
/// [`StagedUtf8`] buffer in the first cache line.
#[repr(C)]
pub struct OffsetBatch<'a, O: Offset> {
    guard: Rollback<'a, O>,
    base: usize,
    first: usize,
    room: usize,
    taken: usize,
    failed: bool,
    staged: StagedUtf8,
}

impl<O: Offset> OffsetBatch<'_, O> {
    #[inline(always)]
    pub(super) fn sink(&self) -> &OffsetSink<O> {
        self.guard.sink
    }
    /// Remaining byte budget available within this batch.
    #[inline(always)]
    pub fn room(&self) -> usize {
        self.room
            .saturating_sub(self.guard.sink.values.len() - self.base)
    }
    #[inline(always)]
    pub(super) fn mark_failed(&mut self) {
        self.failed = true;
    }
    #[inline(always)]
    pub(super) fn stage_utf8_slice(&mut self, slice: &[u8]) -> Result<()> {
        self.staged.push(slice)
    }
    #[inline(always)]
    pub(super) fn append_entry(&mut self, slice: &[u8]) -> Result<()> {
        self.guard.sink.append_checked(slice)?;
        self.taken += 1;
        Ok(())
    }
    #[inline(always)]
    pub(crate) fn push_prefixed(&mut self, prev: &[u8], p: usize, sfx: &[u8]) -> Result<bool> {
        let s = &mut *self.guard.sink;
        let room = self.room.saturating_sub(s.values.len() - self.base);
        if p.checked_add(sfx.len()).is_none_or(|n| n > room) {
            return Ok(false);
        }
        reserve_vec(&mut s.offsets, 1)
            .and_then(|()| match self.taken {
                0 => append_slices(&mut s.values, &prev[..p], sfx),
                _ => append_prefixed(
                    &mut s.values,
                    s.offsets[s.offsets.len() - 2].as_usize(),
                    p,
                    sfx,
                ),
            })
            .inspect_err(|_| self.failed = true)?;
        s.offsets.push(O::usize_as(s.values.len()));
        self.taken += 1;
        Ok(true)
    }
    /// Validates all staged and newly appended bytes in one pass.
    #[inline]
    pub fn validate_pending_utf8(&mut self) -> Result<()> {
        if !self.guard.sink.is_utf8 {
            return Ok(());
        }
        self.staged.flush()?;
        let end = self.guard.sink.offsets.len() - 1;
        if end > self.first {
            validate_appended_utf8(
                &self.guard.sink.values[self.base..],
                self.base,
                &self.guard.sink.offsets[self.first..end],
            )?;
        }
        Ok(())
    }
}
