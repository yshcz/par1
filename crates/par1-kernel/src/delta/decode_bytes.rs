//! `DELTA_LENGTH_BYTE_ARRAY` and `DELTA_BYTE_ARRAY` decoding of byte arrays,
//! under the [decoding contract](crate#decoding-contract).
//!
//! Both decoders read `n` values at a time into the same buffers as
//! [`crate::plain::decode_bytes`]: offsets and bytes, byte views, or
//! decimal values.
//! [`DeltaByteArrayDecoder`] also reads `FIXED_LEN_BYTE_ARRAY` values.
//!
//! The lengths of the values ([`DeltaBitPackDecoder`] streams, which other
//! bytes follow, so padded: see [`DeltaBitPackDecoder::try_new_followed`])
//! are decoded up to [`LENGTHS`] at a time into a buffer on the stack of the
//! call, never more than the call asks for; a call that stops before a value
//! that does not fit gives the lengths it decoded and did not take back to
//! the stream. The memory a decoder holds does not depend on the counts that
//! the page claims.
//!
//! [`DeltaLengthDecoder`]: the values are the bytes after the lengths, back
//! to back. Offsets are a prefix sum of the lengths and one copy of the
//! bytes, and views of values of more than 12 bytes point into the page, as
//! for PLAIN. A negative length, or a value that ends past the bytes, is an
//! error; bytes after the last value are ignored.
//!
//! [`DeltaByteArrayDecoder`]: each value is the first `prefix` bytes of the
//! value before it, then its suffix; the suffixes are a
//! `DELTA_LENGTH_BYTE_ARRAY` stream after the prefix lengths. A prefix
//! longer than the value before it, a negative length, or prefix and suffix
//! streams of different counts are errors. The first value of a page has no
//! value before it: files of parquet-mr before 1.8.0 that take its prefix
//! from the last value of the page before (PARQUET-246) are not read, as in
//! arrow-rs and DuckDB (the prefix is then longer than the empty value, an
//! error). Values are built in the output: offsets copy the prefix from the
//! value before in the values buffer and the suffix from the page; views of
//! values of more than 12 bytes point into a buffer of the caller, to which
//! their bytes are appended, except that a value with an empty suffix, a
//! prefix of the value before, points at the bytes of that value, without a
//! copy. The decoder keeps a copy of the last value of a call, and of a
//! skip, for the first value of the next.
//!
//! UTF-8 is validated on whole values, never on suffixes alone: a prefix may
//! end inside a character. As in [`crate::plain::decode_bytes`], offsets
//! validate the bytes appended in one pass (an ASCII fast path, else one
//! bulk UTF-8 check and a check that every value starts at a character
//! boundary);
//! views of `DELTA_LENGTH_BYTE_ARRAY` validate the bytes of the page that the
//! values span in one pass, and those of `DELTA_BYTE_ARRAY` each value that
//! is built, and of a value that points at the one before (valid already),
//! that it ends at a character boundary of it.
//!
//! An error of `decode_offsets` or `decode_views` leaves the decoder where
//! it was, besides the outputs (the [decoding contract](crate#decoding-contract)):
//! a caller that does not take invalid UTF-8 as it is can read the same
//! values again with `each`, which hands it every value whole, to convert,
//! and stops before the first it does not take.
//!
//! The values of a page take no more bytes than the page for
//! `DELTA_LENGTH_BYTE_ARRAY`, but a `DELTA_BYTE_ARRAY` value of a few bytes
//! can repeat a long value before it, so the caller bounds the counts it asks
//! for by its batch size, and the bytes by `max_bytes`: the offsets and the
//! views of `DELTA_BYTE_ARRAY` take one. As for PLAIN, a call with a limit
//! that asks for more values than are left fails only if the values run out
//! before the limit stops it; the calls without one fail at once.

use std::mem::MaybeUninit;

use par1_format::errors::{ParquetError, Result};
use par1_ir::Offset;
use par1_ir::buffer::IrBuf;
use par1_ir::values::MAX_VIEW_OFFSET;

use super::decode::{BoundDeltaBitPack, DeltaBitPackDecoder, DeltaBitPackState, DeltaCursor};
use crate::buffers::{offset_room, reserve};
use crate::byte_sink::{
    BoundSlice, OffsetSink, ViewSink, append_inline, append_prefixed, append_two,
    built_view_overflow,
};
use crate::plain::decode::{DecimalNative, decimal_error, decimal_from_be};
use crate::plain::decode_bytes::{invalid_utf8, is_utf8, long_view, starts_at_boundaries};
use crate::utf8;

/// The most lengths decoded at a time into the buffer of a call.
pub const LENGTHS: usize = 256;

#[cold]
fn eof(what: &str) -> ParquetError {
    ParquetError::eof_fmt(format_args!("{what} ends before its values"))
}

/// The error of a call that asks for `n` values of a page that has `left`.
#[cold]
fn too_many(n: usize, left: usize) -> ParquetError {
    ParquetError::eof_fmt(format_args!(
        "{n} byte array values requested of the {left} left"
    ))
}

#[cold]
fn view_overflow(len: usize, at: usize) -> ParquetError {
    ParquetError::general_fmt(format_args!(
        "byte array value of {len} bytes at {at} past the u32 offsets of views"
    ))
}

/// Whether byte `i` of `data` starts a character, or is past its end, where
/// an empty value at the end starts.
#[inline(always)]
fn starts_char(data: &[u8], i: usize) -> bool {
    data.get(i).is_none_or(|&b| (b as i8) >= -0x40)
}

/// Whether `data`, the values appended from offset `base`, is valid UTF-8
/// and every value of it starts at a character boundary, given the offsets
/// of the value starts.
fn utf8_values<O: Offset>(data: &[u8], base: usize, starts: &[O]) -> bool {
    data.is_ascii() || (utf8::validate(data) && starts_at_boundaries(data, base, starts))
}

/// The 16-byte inline view of a value of at most 12 bytes, `len`, which
/// `block` holds at its start and may follow with more bytes: one load when
/// `block` has 16 bytes.
#[inline(always)]
fn inline_view(block: &[u8], len: usize) -> u128 {
    debug_assert!(len <= 12);
    let bytes = match block.first_chunk::<16>() {
        Some(b) => {
            u128::from_le_bytes(*b) & u128::MAX.checked_shr(128 - 8 * len as u32).unwrap_or(0)
        }
        None => {
            let mut b = [0u8; 16];
            let value = block.get(..len).unwrap_or_default();
            b[..value.len()].copy_from_slice(value);
            u128::from_le_bytes(b)
        }
    };
    (bytes << 32) | len as u128
}

/// The length of the value of view `v`.
#[inline(always)]
fn view_len(v: u128) -> usize {
    v as u32 as usize
}

/// The offset of the value of `v`, a view of a value of more than 12 bytes,
/// in its buffer.
#[inline(always)]
fn view_offset(v: u128) -> usize {
    (v >> 96) as u32 as usize
}

/// The value of view `v`, made by a [`DeltaByteArrayDecoder::decode_views`]
/// call that appends to `data`, whose bytes are in `data` or, for a value
/// of at most 12 bytes, `inline`.
#[inline(always)]
fn view_value<'v>(v: u128, data: &'v [u8], inline: &'v [u8; 16]) -> &'v [u8] {
    let len = view_len(v);
    match len > 12 {
        // Within `data`, where the call put the value
        true => &data[view_offset(v)..view_offset(v) + len],
        false => &inline[4..4 + len],
    }
}

/// The view of the first `p` bytes of the value of view `v`, of at least `p`
/// bytes, made by a [`DeltaByteArrayDecoder::decode_views`] call that
/// appends to `data`: the same bytes, without a copy. Returns whether the
/// prefix ends at a character boundary of the value too.
#[inline(always)]
fn prefix_view(v: u128, p: usize, data: &[u8]) -> (u128, bool) {
    let inline = v.to_le_bytes();
    let value = view_value(v, data, &inline);
    let ok = starts_char(value, p);
    let view = if p > 12 {
        // The value is longer still: its buffer, offset and first 4 bytes
        ((v >> 32) << 32) | p as u128
    } else if value.len() > 12 {
        inline_view(&data[view_offset(v)..], p)
    } else {
        let mask = u128::MAX.checked_shr(128 - 8 * p as u32).unwrap_or(0);
        (((v >> 32) & mask) << 32) | p as u128
    };
    (view, ok)
}

/// Checks that `offsets` ends at `values.len()`, or is empty and then gets
/// that offset first, and reserves room for `n` more. Returns the length of
/// `offsets` on entry and that of `values`.
fn start_offsets<O: Offset>(
    offsets: &mut Vec<O>,
    values: &[u8],
    n: usize,
) -> Result<(usize, usize)> {
    let base = values.len();
    if offsets.last().is_some_and(|o| o.as_usize() != base) {
        return Err(ParquetError::invalid_input_fmt(format_args!(
            "offsets end at {:?}, not at the {base} bytes of values",
            offsets.last().map(|o| o.as_usize())
        )));
    }
    let Some(first) = O::from_usize(base) else {
        return Err(ParquetError::invalid_input_fmt(format_args!(
            "{base} bytes of values overflow {}-bit offsets",
            8 * size_of::<O>()
        )));
    };
    let had = offsets.len();
    // The first offset only for an empty `offsets`, as for PLAIN
    reserve(offsets, n.saturating_add(usize::from(had == 0)))?;
    if had == 0 {
        offsets.push(first);
    }
    Ok((had, base))
}

/// The buffer of a call for the lengths it decodes at a time.
type LengthBuf = [MaybeUninit<u32>; LENGTHS];

const fn length_buf() -> LengthBuf {
    [MaybeUninit::uninit(); LENGTHS]
}

/// Live borrowed stream of lengths, decoded up to [`LENGTHS`] at a time into a
/// [`LengthBuf`] of the call that reads them.
#[derive(Debug)]
struct BoundLengths<'a> {
    decoder: BoundDeltaBitPack<'a, i32>,
    /// What the lengths are of, for errors.
    what: &'static str,
}

impl<'a> BoundLengths<'a> {
    #[inline(always)]
    fn len(&self) -> usize {
        self.decoder.len()
    }

    #[inline(always)]
    fn fork(&self) -> Lengths<'a> {
        Lengths {
            decoder: self.decoder.fork(),
            what: self.what,
        }
    }

    #[inline(always)]
    fn checkpoint_owned<R>(&mut self, f: impl FnOnce(BoundLengths<'_>) -> Result<R>) -> Result<R> {
        let what = self.what;
        self.decoder
            .checkpoint_owned(|decoder| f(BoundLengths { decoder, what }))
    }

    #[inline(always)]
    fn cursor_copy(&self) -> DeltaCursor<u32> {
        self.decoder.cursor_copy()
    }

    #[inline(always)]
    fn restore_cursor(&mut self, saved: DeltaCursor<u32>) {
        self.decoder.restore_cursor(saved);
    }

    /// Decodes the next lengths into `buf`, `want` of them or fewer
    /// ([`LENGTHS`], or those left), and returns them, all at most
    /// `i32::MAX`: empty only after the last.
    #[inline(never)]
    fn next<'b>(&mut self, buf: &'b mut LengthBuf, want: usize) -> Result<&'b [u32]> {
        let k = want.min(LENGTHS).min(self.decoder.len());
        let dst = &mut buf[..k];
        let lens = self.decoder.decode_uninit(dst, |v: i32| v as u32)?;
        if lens.iter().fold(0, |m, &l| m | l) > i32::MAX as u32 {
            return Err(ParquetError::general_fmt(format_args!(
                "negative {} length in a DELTA_BINARY_PACKED stream",
                self.what
            )));
        }
        Ok(lens)
    }

    /// Gives back the lengths decoded since `saved`, the stream cursor as it
    /// was, except for the first `used` of them.
    #[cold]
    fn give_back(&mut self, saved: DeltaCursor<u32>, used: usize) -> Result<()> {
        self.decoder.restore_cursor(saved);
        self.decoder.skip(used)
    }
}

/// Owned stream of lengths, decoded up to [`LENGTHS`] at a time.
#[derive(Debug, Clone)]
struct Lengths<'a> {
    decoder: DeltaBitPackDecoder<'a, i32>,
    what: &'static str,
}

impl<'a> Lengths<'a> {
    fn new(data: &'a [u8], what: &'static str) -> Result<Self> {
        Ok(Self {
            decoder: DeltaBitPackDecoder::try_new_followed(data)?,
            what,
        })
    }

    #[inline(always)]
    fn len(&self) -> usize {
        self.decoder.len()
    }

    #[inline(always)]
    fn as_bound(&mut self) -> BoundLengths<'_> {
        BoundLengths {
            decoder: self.decoder.as_bound(),
            what: self.what,
        }
    }
}

/// Streaming cursor reading bits consecutively from packed 64-bit mask words.
struct MaskWordCursor<'a> {
    words: &'a [u64],
    next_abs: usize,
    word: u64,
    rem: usize,
}

impl<'a> MaskWordCursor<'a> {
    #[inline(always)]
    fn new(words: &'a [u64], bit_offset: usize, n: usize) -> Self {
        assert!(
            n == 0
                || bit_offset
                    .checked_add(n)
                    .is_some_and(|end| end.div_ceil(64) <= words.len()),
            "selection mask shorter than {bit_offset} + {n} bits"
        );
        Self {
            words,
            next_abs: bit_offset,
            word: 0,
            rem: 0,
        }
    }

    #[inline(always)]
    fn next_bit(&mut self) -> bool {
        if self.rem == 0 {
            let wi = self.next_abs / 64;
            let bi = self.next_abs % 64;
            self.word = self.words[wi] >> bi;
            self.rem = 64 - bi;
            self.next_abs += self.rem;
        }
        let bit = (self.word & 1) != 0;
        self.word >>= 1;
        self.rem -= 1;
        bit
    }
}

/// Appends `src` to `dst` using exact-span overlapping loads/stores up to 32
/// bytes to avoid per-suffix library calls during delta reconstruction.
#[inline(always)]
fn append_bytes_inline(dst: &mut Vec<u8>, src: &[u8]) -> Result<()> {
    append_inline(dst, src)
}

/// Takes the next entries of the `K` length streams `streams`, which have
/// the same count and advance together, `n` of them or fewer: calls `f` with
/// the lengths of each entry until it returns `false`, and gives the entries
/// from that one on back to the streams. Returns the number of entries `f`
/// took; an error if the streams run out first.
fn take_lengths<const K: usize>(
    mut streams: [&mut BoundLengths<'_>; K],
    n: usize,
    mut f: impl FnMut([usize; K]) -> Result<bool>,
) -> Result<usize> {
    const { assert!(K > 0) };
    let left = streams[0].len();
    let mut bufs = [length_buf(); K];
    let mut taken = 0;
    while taken < n {
        let saved: [DeltaCursor<u32>; K] = std::array::from_fn(|i| streams[i].cursor_copy());
        let mut lens: [&[u32]; K] = [&[]; K];
        for ((l, s), b) in lens.iter_mut().zip(streams.iter_mut()).zip(bufs.iter_mut()) {
            *l = s.next(b, n - taken)?;
        }
        let k = lens[0].len();
        if k == 0 {
            return Err(too_many(n, left));
        }
        // The streams were checked to have the same count when the decoder
        // was made
        if lens.iter().any(|l| l.len() != k) {
            return Err(ParquetError::general(
                "DELTA_BYTE_ARRAY streams of different counts",
            ));
        }

        let mut used = 0;
        while used < k {
            let entry = std::array::from_fn(|i| lens[i][used] as usize);
            if !f(entry)? {
                break;
            }
            used += 1;
        }
        taken += used;
        if used < k {
            for (s, saved) in streams.iter_mut().zip(saved) {
                s.give_back(saved, used)?;
            }
            break;
        }
    }
    Ok(taken)
}

/// The value of the decimal `v`, a value of a `decode_decimals` call.
#[inline(always)]
fn decimal<T: DecimalNative>(v: &[u8]) -> Result<T> {
    decimal_from_be(v).ok_or_else(|| decimal_error::<T>(v.len()))
}

/// Mutable byte-offset cursor inside a `DELTA_LENGTH_BYTE_ARRAY` payload.
#[derive(Debug, Clone, Copy)]
struct DeltaLengthCursor {
    /// Position of the next value inside `section[start..]`.
    pos: usize,
}

/// Live decoder holding a working copy of a [`DeltaLengthState`]'s cursor
/// inline alongside a direct mutable borrow written back once in [`Drop`].
#[derive(Debug)]
pub struct BoundDeltaLength<'a> {
    lengths: BoundLengths<'a>,
    /// The full values section passed to `try_new` / `bind`.
    section: &'a [u8],
    /// Pre-sliced payload bytes `&section[start..]`.
    data: &'a [u8],
    /// Where the concatenated value bytes start inside `section`.
    start: usize,
    pos: usize,
    out: &'a mut DeltaLengthCursor,
}

impl Drop for BoundDeltaLength<'_> {
    #[inline(always)]
    fn drop(&mut self) {
        self.out.pos = self.pos;
    }
}

/// Decoder of a page of `DELTA_LENGTH_BYTE_ARRAY` values, a batch at a time:
/// see the [module documentation](self).
#[derive(Debug, Clone)]
pub struct DeltaLengthDecoder<'a> {
    lengths: Lengths<'a>,
    /// The full values section passed to `try_new`.
    section: &'a [u8],
    /// Where the concatenated value bytes start inside `section`.
    start: usize,
    cursor: DeltaLengthCursor,
}

impl<'a> BoundDeltaLength<'a> {
    /// Backing values section slice bound to this decoder.
    #[inline(always)]
    pub fn section(&self) -> &'a [u8] {
        self.section
    }

    #[inline(always)]
    fn data(&self) -> &'a [u8] {
        self.data
    }

    /// The number of values left.
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.lengths.len()
    }

    /// Whether no value is left.
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Clones the current stream view and cursor into an independent owned
    /// [`DeltaLengthDecoder`] for read-only lookahead.
    #[inline(always)]
    pub fn fork(&self) -> DeltaLengthDecoder<'a> {
        DeltaLengthDecoder {
            lengths: self.lengths.fork(),
            section: self.section,
            start: self.start,
            cursor: DeltaLengthCursor { pos: self.pos },
        }
    }

    /// Runs `f` with a scoped checkpoint handle of `self`, rolling back the
    /// cursor to its saved position if `f` returns `Err`.
    #[inline(always)]
    pub fn checkpoint<R>(
        &mut self,
        f: impl FnOnce(BoundDeltaLength<'_>) -> Result<R>,
    ) -> Result<R> {
        let section = self.section;
        let data = self.data;
        let start = self.start;
        let mut cp = DeltaLengthCursor { pos: self.pos };
        let res = self.lengths.checkpoint_owned(|lengths| {
            let scoped = BoundDeltaLength {
                lengths,
                section,
                data,
                start,
                pos: cp.pos,
                out: &mut cp,
            };
            f(scoped)
        });
        if res.is_ok() {
            self.pos = cp.pos;
        }
        res
    }

    fn check_count(&self, n: usize) -> Result<()> {
        match n > self.len() {
            true => Err(too_many(n, self.len())),
            false => Ok(()),
        }
    }

    /// Takes the next values, `n` or the fewer whose bytes fit `room` in
    /// all, calling `f` with the position in `data` of each and its bytes,
    /// until it returns `false`. Returns the number of values taken and of
    /// their bytes; an error if the values run out first.
    #[inline(always)]
    fn walk(
        &mut self,
        n: usize,
        room: usize,
        mut f: impl FnMut(usize, &[u8]) -> Result<bool>,
    ) -> Result<(usize, usize)> {
        let data = self.data();
        let start = self.pos;
        let avail = data.len() - start;
        let mut bytes = 0;
        let taken = take_lengths([&mut self.lengths], n, |[len]| {
            // `bytes` is at most `room` and `avail`
            if len > room - bytes {
                return Ok(false);
            }
            if len > avail - bytes {
                return Err(eof("DELTA_LENGTH_BYTE_ARRAY"));
            }
            let at = start + bytes;
            if !f(at, &data[at..at + len])? {
                return Ok(false);
            }
            bytes += len;
            Ok(true)
        })?;
        self.pos = start + bytes;
        Ok((taken, bytes))
    }

    /// Takes the next of `n` values a block of lengths at a time, as long as
    /// all the values of a block fit `room` bytes and the data.
    #[inline(always)]
    fn offset_blocks<O: Offset>(
        &mut self,
        n: usize,
        room: usize,
        base: usize,
        offsets: &mut Vec<O>,
    ) -> (usize, usize) {
        let avail = self.data().len() - self.pos;
        let mut buf = length_buf();
        let (mut taken, mut bytes) = (0, 0);
        while taken < n {
            let saved = self.lengths.cursor_copy();
            let Ok(lens) = self.lengths.next(&mut buf, n - taken) else {
                self.lengths.restore_cursor(saved);
                break;
            };
            // At most 256 lengths of at most `i32::MAX`
            let sum = lens.iter().map(|&l| u64::from(l)).sum::<u64>();
            let sum = usize::try_from(sum).unwrap_or(usize::MAX);
            let left = (room - bytes).min(avail - bytes);
            if lens.is_empty() || sum > left || reserve(offsets, lens.len()).is_err() {
                self.lengths.restore_cursor(saved);
                break;
            }
            let mut end = base + bytes;
            offsets.extend(lens.iter().map(|&l| {
                end += l as usize;
                // At most `base + room`, which fits `O`
                O::usize_as(end)
            }));
            taken += lens.len();
            bytes += sum;
        }
        self.pos += bytes;
        (taken, bytes)
    }

    /// Appends up to `n` values to offsets and a values buffer, capped
    /// by `max_bytes` and the largest offset `O` can hold.
    pub fn decode_offsets<O: Offset>(
        &mut self,
        n: usize,
        utf8: bool,
        max_bytes: usize,
        offsets: &mut Vec<O>,
        values: &mut Vec<u8>,
    ) -> Result<usize> {
        self.checkpoint(|mut d| d.offsets(n, utf8, max_bytes, offsets, values))
    }

    /// Appends up to `n` values into [`OffsetSink`], capped by
    /// `max_bytes` and `O::MAX_OFFSET`.
    pub fn decode_offsets_into<O: Offset>(
        &mut self,
        n: usize,
        max_bytes: usize,
        sink: &mut OffsetSink<O>,
    ) -> Result<usize> {
        self.checkpoint(|mut d| {
            sink.with_batch(n.min(d.len()), max_bytes, |batch| {
                let room = batch.room();
                let (taken, _) = d.walk(n, room, |_, v| batch.push_span(v))?;
                Ok(taken)
            })
        })
    }

    fn offsets<O: Offset>(
        &mut self,
        n: usize,
        utf8: bool,
        max_bytes: usize,
        offsets: &mut Vec<O>,
        values: &mut Vec<u8>,
    ) -> Result<usize> {
        let (had, base) = start_offsets(offsets, values, n.min(self.len()))?;
        let first = offsets.len();
        let room = offset_room::<O>(base, max_bytes);
        let run = self.pos;
        // Whole blocks of lengths first, then the values left one at a time
        let (fast, fast_bytes) = self.offset_blocks(n, room, base, offsets);
        // Offsets up to `base + room` fit `O`
        let r = self.walk(n - fast, room - fast_bytes, |at, v| {
            offsets.push(O::usize_as(base + (at - run) + v.len()));
            Ok(true)
        });
        let (taken, bytes) = match r {
            Ok((t, b)) => (fast + t, fast_bytes + b),
            Err(e) => {
                self.pos = run;
                offsets.truncate(had);
                return Err(e);
            }
        };

        let src = &self.data()[run..run + bytes];
        let starts = &offsets[first - 1..first - 1 + taken];
        if utf8 && !utf8_values(src, base, starts) {
            offsets.truncate(had);
            return Err(invalid_utf8());
        }
        if let Err(e) = reserve(values, bytes) {
            offsets.truncate(had);
            return Err(e);
        }
        values.extend_from_slice(src);
        Ok(taken)
    }

    /// Appends byte views of the next `n` values. With `utf8`, errors
    /// unless every value is valid UTF-8.
    pub fn decode_views(
        &mut self,
        n: usize,
        utf8: bool,
        buffer: u32,
        base: usize,
        views: &mut Vec<u128>,
    ) -> Result<()> {
        self.checkpoint(|mut d| d.views(n, utf8, buffer, base, views))
    }

    /// Appends zero-copy byte views of the next `n` values directly into
    /// `sink`, verifying that this decoder aliases `buf_bytes[values_start..]`.
    /// Returns `Some(slot_idx)` iff at least one value exceeded 12 bytes.
    pub fn decode_views_into(
        &mut self,
        buf_bytes: &[u8],
        values_start: usize,
        n: usize,
        slot_hint: Option<u32>,
        make_buf: impl FnOnce() -> IrBuf<u8>,
        sink: &mut ViewSink,
    ) -> Result<Option<u32>> {
        let values_sec = &buf_bytes[values_start..];
        if n > 0 && !self.is_empty() {
            let sec = self.section();
            assert!(
                std::ptr::eq(sec.as_ptr(), values_sec.as_ptr()),
                "BoundDeltaLength does not alias page buffer"
            );
            assert!(
                sec.len() <= values_sec.len(),
                "BoundDeltaLength emitted view outside page buffer"
            );
        }
        self.checkpoint(|mut d| {
            d.check_count(n)?;
            let payload_start = values_start + d.start + d.pos;
            let payload = &d.data()[d.pos..];
            let spec = BoundSlice {
                full_buf: buf_bytes,
                base: payload_start,
                slot_hint,
                section: Some(payload),
            };
            let (consumed, reg) =
                sink.with_batch(Some(spec), 0, sink.is_utf8(), make_buf, |sec| {
                    let mut buf = length_buf();
                    let mut left = n;
                    let avail = sec.section().len();
                    while left > 0 {
                        let lens = d.lengths.next(&mut buf, left)?;
                        let mut it = lens.iter();
                        sec.extend_section_spans::<0>(lens.len(), |pos| {
                            let l = *it.next().expect("exact len") as usize;
                            if l > avail - pos {
                                return Err(eof("DELTA_LENGTH_BYTE_ARRAY"));
                            }
                            Ok(l)
                        })?;
                        left -= lens.len();
                    }
                    Ok(sec.pos())
                })?;
            d.pos += consumed;
            Ok(reg)
        })
    }

    fn views(
        &mut self,
        n: usize,
        utf8: bool,
        buffer: u32,
        base: usize,
        views: &mut Vec<u128>,
    ) -> Result<()> {
        self.check_count(n)?;
        reserve(views, n)?;
        let had = views.len();
        let (data, run) = (self.data(), self.pos);
        let origin = base.checked_add(self.start);
        let mut bad = false;
        let r = self.walk(n, usize::MAX, |at, v| {
            let view = if v.len() <= 12 {
                inline_view(&data[at..], v.len())
            } else {
                let offset = origin
                    .and_then(|o| o.checked_add(at))
                    .and_then(|o| u32::try_from(o).ok())
                    .ok_or_else(|| {
                        ParquetError::general_fmt(format_args!(
                            "byte array value at {base} + {at} past the u32 offsets of views"
                        ))
                    })?;
                long_view(v, buffer, offset)
            };
            // An empty value starts nothing: the byte at its position is
            // the next value's, which a call that ends here does not take
            bad |= !starts_char(v, 0);
            views.push(view);
            Ok(true)
        });
        let ok = match r {
            Ok((_, bytes)) => !utf8 || (!bad && utf8::validate_run(&data[run..run + bytes])),
            Err(e) => {
                views.truncate(had);
                return Err(e);
            }
        };
        if !ok {
            views.truncate(had);
            return Err(invalid_utf8());
        }
        Ok(())
    }

    /// Appends the next `n` values, decimals in big-endian two's complement of
    /// any length, to `out` as `T`.
    pub fn decode_decimals<T: DecimalNative>(&mut self, n: usize, out: &mut Vec<T>) -> Result<()> {
        self.check_count(n)?;
        reserve(out, n)?;
        let had = out.len();
        let r = self.walk(n, usize::MAX, |_, v| {
            out.push(decimal(v)?);
            Ok(true)
        });
        if r.is_err() {
            out.truncate(had);
        }
        r.map(drop)
    }

    /// Calls `f` with each of the next values, `n` of them or fewer, and its
    /// offset in the section given to [`DeltaLengthState::try_new`] /
    /// [`DeltaLengthDecoder::try_new`], until `f` returns `false`.
    #[inline]
    pub fn each(
        &mut self,
        n: usize,
        mut f: impl FnMut(usize, &[u8]) -> Result<bool>,
    ) -> Result<usize> {
        self.each_dyn(n, &mut f)
    }

    /// Calls `f` with the section offset and bytes of each selected entry among
    /// the next `n` values until `f` returns `Ok(false)`.
    #[inline]
    pub fn each_selected(
        &mut self,
        mask_words: &[u64],
        bit_offset: usize,
        n: usize,
        mut f: impl FnMut(usize, &[u8]) -> Result<bool>,
    ) -> Result<usize> {
        let mut cursor = MaskWordCursor::new(mask_words, bit_offset, n);
        let start = self.start;
        let (taken, _) = self.walk(n, usize::MAX, |at, v| {
            if !cursor.next_bit() {
                return Ok(true);
            }
            f(start + at, v)
        })?;
        Ok(taken)
    }

    #[inline(never)]
    fn each_dyn(
        &mut self,
        n: usize,
        f: &mut dyn FnMut(usize, &[u8]) -> Result<bool>,
    ) -> Result<usize> {
        let start = self.start;
        let (taken, _) = self.walk(n, usize::MAX, |at, v| f(start + at, v))?;
        Ok(taken)
    }

    /// Skips the next `n` values.
    pub fn skip(&mut self, n: usize) -> Result<()> {
        self.check_count(n)?;
        self.walk(n, usize::MAX, |_, _| Ok(true)).map(drop)
    }
}

impl<'a> DeltaLengthDecoder<'a> {
    /// A decoder of the values section `data` of a page, after checking the
    /// header and the blocks of its lengths. An empty section has no values.
    pub fn try_new(data: &'a [u8]) -> Result<Self> {
        Self::with_lengths(data, "value")
    }

    fn with_lengths(data: &'a [u8], what: &'static str) -> Result<Self> {
        let lengths = Lengths::new(data, what)?;
        let start = lengths.decoder.end();
        Ok(Self {
            lengths,
            section: data,
            start,
            cursor: DeltaLengthCursor { pos: 0 },
        })
    }

    /// Backing values section slice bound to this decoder.
    #[inline(always)]
    pub fn section(&self) -> &'a [u8] {
        self.section
    }

    /// The number of values left.
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.lengths.len()
    }

    /// Whether no value is left.
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Borrows this decoder as a [`BoundDeltaLength`].
    #[inline(always)]
    pub fn as_bound(&mut self) -> BoundDeltaLength<'_> {
        let pos = self.cursor.pos;
        BoundDeltaLength {
            lengths: self.lengths.as_bound(),
            section: self.section,
            data: &self.section[self.start..],
            start: self.start,
            pos,
            out: &mut self.cursor,
        }
    }

    /// Appends up to `n` values to offsets and a values buffer.
    #[inline(always)]
    pub fn decode_offsets<O: Offset>(
        &mut self,
        n: usize,
        utf8: bool,
        max_bytes: usize,
        offsets: &mut Vec<O>,
        values: &mut Vec<u8>,
    ) -> Result<usize> {
        self.as_bound()
            .decode_offsets(n, utf8, max_bytes, offsets, values)
    }

    /// Appends up to `n` values into [`OffsetSink`].
    #[inline(always)]
    pub fn decode_offsets_into<O: Offset>(
        &mut self,
        n: usize,
        max_bytes: usize,
        sink: &mut OffsetSink<O>,
    ) -> Result<usize> {
        self.as_bound().decode_offsets_into(n, max_bytes, sink)
    }

    /// Appends byte views of the next `n` values.
    #[inline(always)]
    pub fn decode_views(
        &mut self,
        n: usize,
        utf8: bool,
        buffer: u32,
        base: usize,
        views: &mut Vec<u128>,
    ) -> Result<()> {
        self.as_bound().decode_views(n, utf8, buffer, base, views)
    }

    /// Appends zero-copy byte views of the next `n` values into `sink`.
    #[inline(always)]
    pub fn decode_views_into(
        &mut self,
        buf_bytes: &[u8],
        values_start: usize,
        n: usize,
        slot_hint: Option<u32>,
        make_buf: impl FnOnce() -> IrBuf<u8>,
        sink: &mut ViewSink,
    ) -> Result<Option<u32>> {
        self.as_bound()
            .decode_views_into(buf_bytes, values_start, n, slot_hint, make_buf, sink)
    }

    /// Appends the next `n` decimal values to `out`.
    #[inline(always)]
    pub fn decode_decimals<T: DecimalNative>(&mut self, n: usize, out: &mut Vec<T>) -> Result<()> {
        self.as_bound().decode_decimals(n, out)
    }

    /// Calls `f` with each of the next values until `f` returns `false`.
    #[inline(always)]
    pub fn each(&mut self, n: usize, f: impl FnMut(usize, &[u8]) -> Result<bool>) -> Result<usize> {
        self.as_bound().each(n, f)
    }

    /// Calls `f` with the section offset and bytes of each selected entry.
    #[inline(always)]
    pub fn each_selected(
        &mut self,
        mask_words: &[u64],
        bit_offset: usize,
        n: usize,
        f: impl FnMut(usize, &[u8]) -> Result<bool>,
    ) -> Result<usize> {
        self.as_bound().each_selected(mask_words, bit_offset, n, f)
    }

    /// Skips the next `n` values.
    #[inline(always)]
    pub fn skip(&mut self, n: usize) -> Result<()> {
        self.as_bound().skip(n)
    }
}

/// Takes the next `DELTA_BYTE_ARRAY` values of `prefixes` and `suffixes`,
/// `n` or fewer, calling `f` with the prefix length and the suffix of each.
#[inline(always)]
fn walk<'a>(
    prefixes: &mut BoundLengths<'a>,
    suffixes: &mut BoundDeltaLength<'a>,
    mut prev_len: usize,
    n: usize,
    mut f: impl FnMut(usize, &[u8]) -> Result<bool>,
) -> Result<usize> {
    let data = suffixes.data();
    let mut pos = suffixes.pos;
    let taken = take_lengths([prefixes, &mut suffixes.lengths], n, |[p, s]| {
        if p > prev_len {
            return Err(ParquetError::general_fmt(format_args!(
                "DELTA_BYTE_ARRAY prefix of {p} bytes of a value of {prev_len}"
            )));
        }
        let suffix = data
            .get(pos..)
            .and_then(|d| d.get(..s))
            .ok_or_else(|| eof("DELTA_BYTE_ARRAY"))?;
        if !f(p, suffix)? {
            return Ok(false);
        }
        pos += s;
        // At most `isize::MAX + i32::MAX`, which fits `usize`
        prev_len = p + s;
        Ok(true)
    })?;
    suffixes.pos = pos;
    Ok(taken)
}

/// Live decoder holding working copies of a [`DeltaByteArrayState`]'s cursors
/// and last-value buffer inline, restored automatically in [`Drop`].
#[derive(Debug)]
pub struct BoundDeltaByteArray<'a> {
    prefixes: BoundLengths<'a>,
    suffixes: BoundDeltaLength<'a>,
    prev: Vec<u8>,
    out_prev: &'a mut Vec<u8>,
}

impl Drop for BoundDeltaByteArray<'_> {
    #[inline(always)]
    fn drop(&mut self) {
        *self.out_prev = std::mem::take(&mut self.prev);
    }
}

/// Stack-local `Vec<u8>` guard restoring `prev` back into a borrowed slot on
/// normal exit, early `?`, or unwind so inner loops keep `prev`'s header in
/// registers without aliasing `self`.
struct LocalPrev<'a> {
    prev: Vec<u8>,
    slot: &'a mut Vec<u8>,
}

impl<'a> LocalPrev<'a> {
    #[inline(always)]
    fn take(slot: &'a mut Vec<u8>) -> Self {
        let prev = std::mem::take(slot);
        Self { prev, slot }
    }
}

impl Drop for LocalPrev<'_> {
    #[inline(always)]
    fn drop(&mut self) {
        *self.slot = std::mem::take(&mut self.prev);
    }
}

/// Decoder of a page of `DELTA_BYTE_ARRAY` values, a batch at a time: see the
/// [module documentation](self).
#[derive(Debug, Clone)]
pub struct DeltaByteArrayDecoder<'a> {
    prefixes: Lengths<'a>,
    suffixes: DeltaLengthDecoder<'a>,
    /// The last value taken or skipped, empty before the first: what the
    /// first value of the next call takes its prefix from.
    prev: Vec<u8>,
}

impl<'a> BoundDeltaByteArray<'a> {
    /// The number of values left.
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.prefixes.len()
    }

    /// Whether no value is left.
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Clones the current stream view, cursors, and prefix buffer into an
    /// independent owned [`DeltaByteArrayDecoder`] for read-only lookahead.
    #[inline(always)]
    pub fn fork(&self) -> DeltaByteArrayDecoder<'a> {
        DeltaByteArrayDecoder {
            prefixes: self.prefixes.fork(),
            suffixes: self.suffixes.fork(),
            prev: self.prev.clone(),
        }
    }

    /// Runs `f` with a scoped checkpoint handle of `self`, rolling back all
    /// cursors and the last-value prefix buffer if `f` returns `Err`.
    #[inline]
    pub fn checkpoint<R>(
        &mut self,
        f: impl FnOnce(BoundDeltaByteArray<'_>) -> Result<R>,
    ) -> Result<R> {
        let mut cp_prev = self.prev.clone();
        let res = self.prefixes.checkpoint_owned(|prefixes| {
            self.suffixes.checkpoint(|suffixes| {
                let prev = std::mem::take(&mut cp_prev);
                let scoped = BoundDeltaByteArray {
                    prefixes,
                    suffixes,
                    prev,
                    out_prev: &mut cp_prev,
                };
                f(scoped)
            })
        });
        if res.is_ok() {
            self.prev = cp_prev;
        }
        res
    }

    /// Runs `f`, a call that changes nothing on an error but the length and
    /// suffix cursors (the kept value changes only once it succeeds), and
    /// restores those cursors on failure without cloning `self.prev`.
    #[inline(always)]
    fn restoring_cursors<R>(&mut self, f: impl FnOnce(&mut Self) -> Result<R>) -> Result<R> {
        let saved_prefixes = self.prefixes.cursor_copy();
        let saved_suffix_lens = self.suffixes.lengths.cursor_copy();
        let saved_suffix_pos = self.suffixes.pos;
        let r = f(self);
        if r.is_err() {
            self.prefixes.restore_cursor(saved_prefixes);
            self.suffixes.lengths.restore_cursor(saved_suffix_lens);
            self.suffixes.pos = saved_suffix_pos;
        }
        r
    }

    fn check_count(&self, n: usize) -> Result<()> {
        match n > self.len() {
            true => Err(too_many(n, self.len())),
            false => Ok(()),
        }
    }

    /// Takes the next `n` values, building each in `prev` and calling `f`
    /// with it.
    #[inline]
    fn built(&mut self, n: usize, mut f: impl FnMut(&[u8]) -> Result<()>) -> Result<()> {
        self.built_dyn(n, &mut f)
    }

    #[inline(never)]
    fn built_dyn(&mut self, n: usize, f: &mut dyn FnMut(&[u8]) -> Result<()>) -> Result<()> {
        let mut guard = LocalPrev::take(&mut self.prev);
        let prev = &mut guard.prev;
        let prev_len = prev.len();
        walk(
            &mut self.prefixes,
            &mut self.suffixes,
            prev_len,
            n,
            |p, s| {
                prev.truncate(p);
                append_bytes_inline(prev, s)?;
                f(prev)?;
                Ok(true)
            },
        )
        .map(|_| ())
    }

    /// Keeps `value`, the last value a call took, for the next call; an
    /// error leaves the value kept before.
    fn keep(&mut self, value: &[u8]) -> Result<()> {
        // Room for `value.len()` in all, before the old value goes
        let more = value.len().saturating_sub(self.prev.len());
        reserve(&mut self.prev, more)?;
        self.prev.clear();
        self.prev.extend_from_slice(value);
        Ok(())
    }

    /// Appends up to `n` values to offsets and a values buffer.
    pub fn decode_offsets<O: Offset>(
        &mut self,
        n: usize,
        utf8: bool,
        max_bytes: usize,
        offsets: &mut Vec<O>,
        values: &mut Vec<u8>,
    ) -> Result<usize> {
        self.restoring_cursors(|d| d.offsets(n, utf8, max_bytes, offsets, values))
    }

    /// Appends up to `n` values into [`OffsetSink`].
    pub fn decode_offsets_into<O: Offset>(
        &mut self,
        n: usize,
        max_bytes: usize,
        sink: &mut OffsetSink<O>,
    ) -> Result<usize> {
        self.restoring_cursors(|d| {
            sink.try_transaction(|sink| {
                let prev = &*d.prev;
                let taken = sink.with_batch(n.min(d.len()), max_bytes, |batch| {
                    walk(&mut d.prefixes, &mut d.suffixes, prev.len(), n, |p, s| {
                        batch.push_prefixed(prev, p, s)
                    })
                })?;
                if taken > 0 {
                    d.keep(sink.last_value().expect("taken > 0"))?;
                }
                Ok(taken)
            })
        })
    }

    fn offsets<O: Offset>(
        &mut self,
        n: usize,
        utf8: bool,
        max_bytes: usize,
        offsets: &mut Vec<O>,
        values: &mut Vec<u8>,
    ) -> Result<usize> {
        let (had, base) = start_offsets(offsets, values, n.min(self.len()))?;
        let first = offsets.len();
        let room = offset_room::<O>(base, max_bytes);
        let prev = &*self.prev;
        let mut last: Option<usize> = None;
        let r = walk(
            &mut self.prefixes,
            &mut self.suffixes,
            prev.len(),
            n,
            |p, s| {
                let start = values.len();
                let len = p + s.len();
                if len > room - (start - base) {
                    return Ok(false);
                }
                match last {
                    Some(at) => append_prefixed(values, at, p, s)?,
                    None => append_two(values, prev.get(..p).unwrap_or_default(), s)?,
                }
                offsets.push(O::usize_as(values.len()));
                last = Some(start);
                Ok(true)
            },
        );
        let restore = |offsets: &mut Vec<O>, values: &mut Vec<u8>| {
            offsets.truncate(had);
            values.truncate(base);
        };
        let taken = match r {
            Ok(taken) => taken,
            Err(e) => {
                restore(offsets, values);
                return Err(e);
            }
        };
        let starts = &offsets[first - 1..first - 1 + taken];
        if utf8 && !utf8_values(&values[base..], base, starts) {
            restore(offsets, values);
            return Err(invalid_utf8());
        }
        if let Some(at) = last
            && let Err(e) = self.keep(&values[at..])
        {
            restore(offsets, values);
            return Err(e);
        }
        Ok(taken)
    }

    /// Appends up to `n` byte views, with at most `max_bytes` bytes
    /// appended to `data`.
    pub fn decode_views(
        &mut self,
        n: usize,
        utf8: bool,
        max_bytes: usize,
        buffer: u32,
        data: &mut Vec<u8>,
        views: &mut Vec<u128>,
    ) -> Result<usize> {
        self.restoring_cursors(|d| d.views(n, utf8, max_bytes, buffer, data, views))
    }

    fn decode_views_into_once(
        &mut self,
        n: usize,
        max_built: usize,
        sink: &mut ViewSink,
    ) -> Result<usize> {
        self.restoring_cursors(|d| {
            let mut cur = d.prev.clone();
            let (taken, _) = sink.with_batch(
                None,
                0,
                sink.is_utf8(),
                || unreachable!(),
                |batch| {
                    batch.reserve(n.min(d.len()))?;
                    let mut has_last = false;
                    walk(&mut d.prefixes, &mut d.suffixes, cur.len(), n, |p, s| {
                        let len = p + s.len();
                        if has_last && s.is_empty() && p > 12 && batch.push_last_prefix(p)? {
                            cur.truncate(p);
                        } else if len > 12 {
                            if !batch.has_built_room(len, max_built) {
                                return Ok(false);
                            }
                            cur.truncate(p);
                            append_bytes_inline(&mut cur, s)?;
                            let pushed = batch.push_built(&cur, max_built)?;
                            debug_assert!(pushed);
                        } else {
                            cur.truncate(p);
                            append_bytes_inline(&mut cur, s)?;
                            batch.push_inline(&cur, len)?;
                        }
                        has_last = true;
                        Ok(true)
                    })
                },
            )?;
            if taken > 0 {
                d.prev = cur;
            }
            Ok(taken)
        })
    }

    /// Appends up to `n` byte views into `sink`'s `built` arena, capped at
    /// `max_built` bytes (always accepting at least one value up to `i32::MAX`
    /// when `sink` is empty).
    pub fn decode_views_into(
        &mut self,
        n: usize,
        max_built: usize,
        sink: &mut ViewSink,
    ) -> Result<usize> {
        let slots_before = sink.len();
        let mut taken = self.decode_views_into_once(n, max_built, sink)?;
        if taken == 0 && n > 0 && slots_before == 0 {
            let max_room = MAX_VIEW_OFFSET.saturating_sub(sink.built_len());
            taken = self.decode_views_into_once(1, MAX_VIEW_OFFSET, sink)?;
            if taken == 0 {
                return Err(built_view_overflow(max_room.saturating_add(1)));
            }
        }
        Ok(taken)
    }

    fn views(
        &mut self,
        n: usize,
        utf8: bool,
        max_bytes: usize,
        buffer: u32,
        data: &mut Vec<u8>,
        views: &mut Vec<u128>,
    ) -> Result<usize> {
        reserve(views, n.min(self.len()))?;
        let (had, base) = (views.len(), data.len());
        let prev = &*self.prev;
        let mut last: Option<u128> = None;
        let r = walk(
            &mut self.prefixes,
            &mut self.suffixes,
            prev.len(),
            n,
            |p, s| {
                let len = p + s.len();
                let view = match last {
                    Some(v) if s.is_empty() => {
                        let (view, ok) = prefix_view(v, p, data);
                        if utf8 && !ok {
                            return Err(invalid_utf8());
                        }
                        view
                    }
                    _ if len <= 12 => {
                        let mut block = [0u8; 16];
                        let inline = last.map(u128::to_le_bytes).unwrap_or_default();
                        let before = match last {
                            Some(v) => view_value(v, data, &inline),
                            None => prev,
                        };
                        block[..p].copy_from_slice(&before[..p]);
                        block[p..len].copy_from_slice(s);
                        if utf8 && !is_utf8(&block[..len]) {
                            return Err(invalid_utf8());
                        }
                        inline_view(&block, len)
                    }
                    _ => {
                        if len > max_bytes - (data.len() - base) {
                            return Ok(false);
                        }
                        let start = data.len();
                        let at = u32::try_from(start)
                            .ok()
                            .filter(|_| u32::try_from(len).is_ok())
                            .ok_or_else(|| view_overflow(len, start))?;
                        match last {
                            Some(v) if view_len(v) > 12 => {
                                append_prefixed(data, view_offset(v), p, s)?;
                            }
                            Some(v) => append_two(data, &v.to_le_bytes()[4..4 + p], s)?,
                            None => append_two(data, prev.get(..p).unwrap_or_default(), s)?,
                        }
                        let value = &data[start..];
                        if utf8 && !is_utf8(value) {
                            return Err(invalid_utf8());
                        }
                        long_view(value, buffer, at)
                    }
                };
                views.push(view);
                last = Some(view);
                Ok(true)
            },
        );
        let taken = match r {
            Ok(taken) => taken,
            Err(e) => {
                views.truncate(had);
                data.truncate(base);
                return Err(e);
            }
        };
        if let Some(v) = last {
            let inline = v.to_le_bytes();
            if let Err(e) = self.keep(view_value(v, data, &inline)) {
                views.truncate(had);
                data.truncate(base);
                return Err(e);
            }
        }
        Ok(taken)
    }

    /// Appends the next `n` values, `FIXED_LEN_BYTE_ARRAY` values of `width`
    /// bytes, to `out`.
    pub fn decode_fixed(&mut self, n: usize, width: usize, out: &mut Vec<u8>) -> Result<()> {
        self.check_count(n)?;
        let bytes = n.checked_mul(width).ok_or_else(|| {
            ParquetError::general_fmt(format_args!("{n} values of {width} bytes overflow"))
        })?;
        reserve(out, bytes)?;
        let had = out.len();
        let r = self.built(n, |v| {
            if v.len() != width {
                return Err(ParquetError::general_fmt(format_args!(
                    "DELTA_BYTE_ARRAY value of {} bytes in a FIXED_LEN_BYTE_ARRAY({width}) column",
                    v.len()
                )));
            }
            out.extend_from_slice(v);
            Ok(())
        });
        if r.is_err() {
            out.truncate(had);
        }
        r
    }

    /// Appends the next `n` decimal values to `out`.
    pub fn decode_decimals<T: DecimalNative>(&mut self, n: usize, out: &mut Vec<T>) -> Result<()> {
        self.check_count(n)?;
        reserve(out, n)?;
        let had = out.len();
        let r = self.built(n, |v| {
            out.push(decimal(v)?);
            Ok(())
        });
        if r.is_err() {
            out.truncate(had);
        }
        r
    }

    /// Calls `f` with each of the next values, `n` of them or fewer, until
    /// it returns `false`.
    #[inline]
    pub fn each(&mut self, n: usize, mut f: impl FnMut(&[u8]) -> Result<bool>) -> Result<usize> {
        self.each_dyn(n, &mut f)
    }

    /// Calls `f` only for selected entries among the next `n` values.
    #[inline]
    pub fn each_selected(
        &mut self,
        mask_words: &[u64],
        bit_offset: usize,
        n: usize,
        mut f: impl FnMut(&[u8]) -> Result<bool>,
    ) -> Result<usize> {
        let mut cursor = MaskWordCursor::new(mask_words, bit_offset, n);
        let mut guard = LocalPrev::take(&mut self.prev);
        let prev = &mut guard.prev;
        let mut value = Vec::new();
        walk(
            &mut self.prefixes,
            &mut self.suffixes,
            prev.len(),
            n,
            |p, s| {
                if !cursor.next_bit() {
                    prev.truncate(p);
                    append_bytes_inline(prev, s)?;
                    return Ok(true);
                }
                value.clear();
                append_bytes_inline(&mut value, &prev[..p])?;
                append_bytes_inline(&mut value, s)?;
                if !f(&value)? {
                    return Ok(false);
                }
                std::mem::swap(prev, &mut value);
                Ok(true)
            },
        )
    }

    #[inline(never)]
    fn each_dyn(&mut self, n: usize, f: &mut dyn FnMut(&[u8]) -> Result<bool>) -> Result<usize> {
        let mut guard = LocalPrev::take(&mut self.prev);
        let prev = &mut guard.prev;
        let mut value = Vec::new();
        walk(
            &mut self.prefixes,
            &mut self.suffixes,
            prev.len(),
            n,
            |p, s| {
                value.clear();
                reserve(&mut value, p + s.len())?;
                value.extend_from_slice(&prev[..p]);
                value.extend_from_slice(s);
                if !f(&value)? {
                    return Ok(false);
                }
                std::mem::swap(prev, &mut value);
                Ok(true)
            },
        )
    }

    /// Skips the next `n` values.
    pub fn skip(&mut self, n: usize) -> Result<()> {
        self.check_count(n)?;
        self.built(n, |_| Ok(()))
    }
}

impl<'a> DeltaByteArrayDecoder<'a> {
    /// A decoder of the values section `data` of a page, after checking the
    /// headers and blocks of its prefix and suffix lengths. An empty section
    /// has no values.
    pub fn try_new(data: &'a [u8]) -> Result<Self> {
        let prefixes = Lengths::new(data, "prefix")?;
        let rest = data.get(prefixes.decoder.end()..).unwrap_or_default();
        let suffixes = DeltaLengthDecoder::with_lengths(rest, "suffix")?;
        if prefixes.len() != suffixes.len() {
            return Err(ParquetError::general_fmt(format_args!(
                "DELTA_BYTE_ARRAY page of {} prefixes and {} suffixes",
                prefixes.len(),
                suffixes.len()
            )));
        }
        Ok(Self {
            prefixes,
            suffixes,
            prev: Vec::new(),
        })
    }

    /// The number of values left.
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.prefixes.len()
    }

    /// Whether no value is left.
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Borrows this decoder as a [`BoundDeltaByteArray`].
    #[inline(always)]
    pub fn as_bound(&mut self) -> BoundDeltaByteArray<'_> {
        let prev = std::mem::take(&mut self.prev);
        BoundDeltaByteArray {
            prefixes: self.prefixes.as_bound(),
            suffixes: self.suffixes.as_bound(),
            prev,
            out_prev: &mut self.prev,
        }
    }

    /// Appends up to `n` values to offsets and a values buffer.
    #[inline(always)]
    pub fn decode_offsets<O: Offset>(
        &mut self,
        n: usize,
        utf8: bool,
        max_bytes: usize,
        offsets: &mut Vec<O>,
        values: &mut Vec<u8>,
    ) -> Result<usize> {
        self.as_bound()
            .decode_offsets(n, utf8, max_bytes, offsets, values)
    }

    /// Appends up to `n` values into [`OffsetSink`].
    #[inline(always)]
    pub fn decode_offsets_into<O: Offset>(
        &mut self,
        n: usize,
        max_bytes: usize,
        sink: &mut OffsetSink<O>,
    ) -> Result<usize> {
        self.as_bound().decode_offsets_into(n, max_bytes, sink)
    }

    /// Appends up to `n` byte views.
    #[inline(always)]
    pub fn decode_views(
        &mut self,
        n: usize,
        utf8: bool,
        max_bytes: usize,
        buffer: u32,
        data: &mut Vec<u8>,
        views: &mut Vec<u128>,
    ) -> Result<usize> {
        self.as_bound()
            .decode_views(n, utf8, max_bytes, buffer, data, views)
    }

    /// Appends up to `n` byte views into `sink`.
    #[inline(always)]
    pub fn decode_views_into(
        &mut self,
        n: usize,
        max_built: usize,
        sink: &mut ViewSink,
    ) -> Result<usize> {
        self.as_bound().decode_views_into(n, max_built, sink)
    }

    /// Appends the next `n` fixed-length values to `out`.
    #[inline(always)]
    pub fn decode_fixed(&mut self, n: usize, width: usize, out: &mut Vec<u8>) -> Result<()> {
        self.as_bound().decode_fixed(n, width, out)
    }

    /// Appends the next `n` decimal values to `out`.
    #[inline(always)]
    pub fn decode_decimals<T: DecimalNative>(&mut self, n: usize, out: &mut Vec<T>) -> Result<()> {
        self.as_bound().decode_decimals(n, out)
    }

    /// Calls `f` with each of the next values until `f` returns `false`.
    #[inline(always)]
    pub fn each(&mut self, n: usize, f: impl FnMut(&[u8]) -> Result<bool>) -> Result<usize> {
        self.as_bound().each(n, f)
    }

    /// Calls `f` only for selected entries among the next `n` values.
    #[inline(always)]
    pub fn each_selected(
        &mut self,
        mask_words: &[u64],
        bit_offset: usize,
        n: usize,
        f: impl FnMut(&[u8]) -> Result<bool>,
    ) -> Result<usize> {
        self.as_bound().each_selected(mask_words, bit_offset, n, f)
    }

    /// Skips the next `n` values.
    #[inline(always)]
    pub fn skip(&mut self, n: usize) -> Result<()> {
        self.as_bound().skip(n)
    }
}

#[derive(Debug, Clone)]
struct LengthsState {
    decoder: DeltaBitPackState<i32>,
    what: &'static str,
}

impl LengthsState {
    fn new(data: &[u8], what: &'static str) -> Result<Self> {
        Ok(Self {
            decoder: DeltaBitPackState::try_new_followed(data)?,
            what,
        })
    }

    #[inline(always)]
    fn len(&self) -> usize {
        self.decoder.len()
    }

    #[inline(always)]
    fn bind<'a>(&'a mut self, data: &'a [u8]) -> BoundLengths<'a> {
        BoundLengths {
            decoder: self.decoder.bind(data),
            what: self.what,
        }
    }
}

/// Lifetime-free cursor state for [`DeltaLengthDecoder`].
#[derive(Debug, Clone)]
pub struct DeltaLengthState {
    lengths: LengthsState,
    start: usize,
    cursor: DeltaLengthCursor,
}

impl DeltaLengthState {
    /// Creates a state for the `DELTA_LENGTH_BYTE_ARRAY` values section `data`.
    pub fn try_new(data: &[u8]) -> Result<Self> {
        Self::with_lengths(data, "value")
    }

    fn with_lengths(data: &[u8], what: &'static str) -> Result<Self> {
        let lengths = LengthsState::new(data, what)?;
        let start = lengths.decoder.end();
        Ok(Self {
            lengths,
            start,
            cursor: DeltaLengthCursor { pos: 0 },
        })
    }

    /// Number of values left in the stream.
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.lengths.len()
    }

    /// Whether no values remain in the stream.
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Binds this state to its backing values section `data`, returning a live
    /// [`BoundDeltaLength`].
    #[inline(always)]
    pub fn bind<'a>(&'a mut self, data: &'a [u8]) -> BoundDeltaLength<'a> {
        assert!(
            data.len() >= self.start.saturating_add(self.cursor.pos),
            "DELTA_LENGTH_BYTE_ARRAY backing slice ({}) shorter than cursor offset ({} + {})",
            data.len(),
            self.start,
            self.cursor.pos,
        );
        let pos = self.cursor.pos;
        BoundDeltaLength {
            lengths: self.lengths.bind(data),
            section: data,
            data: &data[self.start..],
            start: self.start,
            pos,
            out: &mut self.cursor,
        }
    }
}

/// Lifetime-free cursor state for [`DeltaByteArrayDecoder`].
#[derive(Debug, Clone)]
pub struct DeltaByteArrayState {
    prefixes: LengthsState,
    suffixes_start: usize,
    suffixes: DeltaLengthState,
    prev: Vec<u8>,
}

impl DeltaByteArrayState {
    /// Creates a state for the `DELTA_BYTE_ARRAY` values section `data`.
    pub fn try_new(data: &[u8]) -> Result<Self> {
        let prefixes = LengthsState::new(data, "prefix")?;
        let suffixes_start = prefixes.decoder.end();
        let rest = data.get(suffixes_start..).unwrap_or_default();
        let suffixes = DeltaLengthState::with_lengths(rest, "suffix")?;
        if prefixes.len() != suffixes.len() {
            return Err(ParquetError::general_fmt(format_args!(
                "DELTA_BYTE_ARRAY page of {} prefixes and {} suffixes",
                prefixes.len(),
                suffixes.len()
            )));
        }
        Ok(Self {
            prefixes,
            suffixes_start,
            suffixes,
            prev: Vec::new(),
        })
    }

    /// Number of values left in the stream.
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.prefixes.len()
    }

    /// Whether no values remain in the stream.
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Binds this state to its backing values section `data`, moving `prev`
    /// into the bound handle and restoring it automatically in [`Drop`].
    #[inline(always)]
    pub fn bind<'a>(&'a mut self, data: &'a [u8]) -> BoundDeltaByteArray<'a> {
        assert!(
            data.len() >= self.suffixes_start,
            "DELTA_BYTE_ARRAY backing slice ({}) shorter than suffixes offset ({})",
            data.len(),
            self.suffixes_start,
        );
        let rest = &data[self.suffixes_start..];
        let prev = std::mem::take(&mut self.prev);
        BoundDeltaByteArray {
            prefixes: self.prefixes.bind(data),
            suffixes: self.suffixes.bind(rest),
            prev,
            out_prev: &mut self.prev,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::delta::decode::tests::encode;
    use crate::delta::{DeltaByteArrayEncoder, DeltaLayout, DeltaLengthEncoder};
    use crate::test_sizes::{StdRng, lengths, or_miri, random_bytes};
    use arrow_array::{StringArray, StringViewArray};
    use arrow_buffer::{Buffer, OffsetBuffer, ScalarBuffer, i256};
    use rand::prelude::*;

    fn offsets_of(values: &[Vec<u8>]) -> (Vec<i64>, Vec<u8>) {
        let mut offsets = vec![0i64];
        let mut data = Vec::new();
        for v in values {
            data.extend_from_slice(v);
            offsets.push(data.len() as i64);
        }
        (offsets, data)
    }

    #[derive(Debug, Clone, Copy, PartialEq)]
    enum Kind {
        Length,
        Bytes,
    }

    fn page_of(kind: Kind, values: &[Vec<u8>], layout: DeltaLayout) -> Vec<u8> {
        let (offsets, data) = offsets_of(values);
        let mut page = Vec::new();
        match kind {
            Kind::Length => DeltaLengthEncoder::new(layout).encode(&mut page, &offsets, &data),
            Kind::Bytes => DeltaByteArrayEncoder::new(layout).encode(&mut page, &offsets, &data),
        }
        .unwrap();
        page
    }

    fn layouts() -> Vec<DeltaLayout> {
        crate::delta::decode::tests::layouts::<i32>()
    }

    /// Either decoder, for the checks they share.
    enum Dec<'a> {
        Length(DeltaLengthDecoder<'a>),
        Bytes(DeltaByteArrayDecoder<'a>),
    }

    impl<'a> Dec<'a> {
        fn new(kind: Kind, page: &'a [u8]) -> Result<Self> {
            Ok(match kind {
                Kind::Length => Self::Length(DeltaLengthDecoder::try_new(page)?),
                Kind::Bytes => Self::Bytes(DeltaByteArrayDecoder::try_new(page)?),
            })
        }

        fn len(&self) -> usize {
            match self {
                Self::Length(d) => d.len(),
                Self::Bytes(d) => d.len(),
            }
        }

        fn offsets<O: Offset>(
            &mut self,
            n: usize,
            utf8: bool,
            max_bytes: usize,
            offsets: &mut Vec<O>,
            values: &mut Vec<u8>,
        ) -> Result<usize> {
            match self {
                Self::Length(d) => d.decode_offsets(n, utf8, max_bytes, offsets, values),
                Self::Bytes(d) => d.decode_offsets(n, utf8, max_bytes, offsets, values),
            }
        }

        /// The next of the `n` values through views, resolved, after
        /// checking that the views are valid for their buffers, and with
        /// `utf8` that the array is valid: all of them for
        /// `DELTA_LENGTH_BYTE_ARRAY`, as many as build at most `max_bytes`
        /// bytes for `DELTA_BYTE_ARRAY`. `buffer` is the page with `base`
        /// bytes before it.
        fn views(
            &mut self,
            n: usize,
            utf8: bool,
            max_bytes: usize,
            buffer: &[u8],
            base: usize,
        ) -> Result<Vec<Vec<u8>>> {
            let mut views = vec![7u128];
            let data = match self {
                Self::Length(d) => {
                    d.decode_views(n, utf8, 3, base, &mut views)?;
                    assert_eq!(views.len(), n + 1);
                    buffer.to_vec()
                }
                Self::Bytes(d) => {
                    let mut data = vec![0xee; 3];
                    let taken = d.decode_views(n, utf8, max_bytes, 3, &mut data, &mut views)?;
                    assert_eq!(views.len(), taken + 1);
                    assert!(taken == n || max_bytes != usize::MAX);
                    assert!(data.len() - 3 <= max_bytes);
                    data
                }
            };
            assert_eq!(views[0], 7);
            let views = &views[1..];
            let data = Buffer::from(data);
            if !cfg!(miri) {
                let buffers = vec![data.clone(), data.clone(), data.clone(), data.clone()];
                let array = StringViewArray::try_new(
                    ScalarBuffer::from(views.to_vec()),
                    buffers.clone(),
                    None,
                );
                assert_eq!(array.is_ok(), views.iter().all(|&v| ok_view(v, &data)));
                if utf8 {
                    array.unwrap();
                }
            } else if utf8 {
                assert!(views.iter().all(|&v| ok_view(v, &data)));
            }
            Ok(views.iter().map(|&v| view_value(v, &data)).collect())
        }

        fn skip(&mut self, n: usize) -> Result<()> {
            match self {
                Self::Length(d) => d.skip(n),
                Self::Bytes(d) => d.skip(n),
            }
        }

        fn decimals<T: DecimalNative>(&mut self, n: usize, out: &mut Vec<T>) -> Result<()> {
            match self {
                Self::Length(d) => d.decode_decimals(n, out),
                Self::Bytes(d) => d.decode_decimals(n, out),
            }
        }
    }

    /// Whether a view is valid UTF-8 (for the validating constructor above,
    /// which also checks UTF-8).
    fn ok_view(v: u128, data: &[u8]) -> bool {
        std::str::from_utf8(&view_value(v, data)).is_ok()
    }

    /// The value of view `v` in `data`, checking buffer index `expected_buf`.
    fn view_value_in(v: u128, data: &[u8], expected_buf: u32) -> Vec<u8> {
        let len = v as u32 as usize;
        let bytes = v.to_le_bytes();
        if len <= 12 {
            assert!(bytes[4 + len..].iter().all(|&b| b == 0));
            bytes[4..4 + len].to_vec()
        } else {
            assert_eq!((v >> 64) as u32, expected_buf);
            let at = (v >> 96) as u32 as usize;
            let value = data[at..at + len].to_vec();
            assert_eq!(bytes[4..8], value[..4]);
            value
        }
    }

    /// The value of view `v` in `data` (buffer index 3).
    fn view_value(v: u128, data: &[u8]) -> Vec<u8> {
        view_value_in(v, data, 3)
    }

    fn random_value(rng: &mut StdRng, ascii: bool) -> Vec<u8> {
        let len = match rng.random_range(0..5) {
            0 => rng.random_range(0..3),
            1 => rng.random_range(11..15),
            2 => rng.random_range(120..140),
            _ => rng.random_range(0..40),
        };
        match (ascii, rng.random_range(0..3)) {
            (true, _) => (0..len).map(|_| rng.random_range(0..128)).collect(),
            (false, 0) => random_bytes(rng, len),
            _ => {
                let s: String = (0..len / 2)
                    .map(|_| char::from_u32(rng.random_range(0..0x11_0000)).unwrap_or('é'))
                    .collect();
                s.into_bytes()
            }
        }
    }

    /// Values that share prefixes with the value before, cut anywhere,
    /// through characters too.
    fn random_values(rng: &mut StdRng, n: usize, ascii: bool) -> Vec<Vec<u8>> {
        let mut prev: Vec<u8> = Vec::new();
        let mut values = Vec::with_capacity(n);
        for _ in 0..n {
            let v = match rng.random_range(0..5) {
                0 => random_value(rng, ascii),
                1 => prev.clone(),
                2 => {
                    let p = rng.random_range(0..=prev.len());
                    [&prev[..p], &random_value(rng, ascii)].concat()
                }
                _ => {
                    let p = prev.len().saturating_sub(rng.random_range(0..3));
                    let mut tail = random_value(rng, ascii);
                    tail.truncate(rng.random_range(0..4));
                    [&prev[..p], &tail].concat()
                }
            };
            prev.clone_from(&v);
            values.push(v);
        }
        values
    }

    fn is_valid(v: &[u8]) -> bool {
        std::str::from_utf8(v).is_ok()
    }

    /// Decodes `values` from their page with both outputs, in random pieces
    /// with random skips, and checks them against the model: an error with
    /// `utf8` exactly when a value of the piece is not UTF-8.
    fn check(kind: Kind, values: &[Vec<u8>], layout: DeltaLayout, rng: &mut StdRng) {
        let n = values.len();
        let page = page_of(kind, values, layout);
        let mut buffer = vec![0xeeu8; rng.random_range(0..5)];
        let base = buffer.len();
        buffer.extend_from_slice(&page);
        let input = &buffer[base..];

        for utf8 in [false, true] {
            for views in [false, true] {
                let mut d = Dec::new(kind, input).unwrap();
                assert_eq!(d.len(), n);
                let (mut offsets, mut bytes) = (Vec::<i32>::new(), Vec::new());
                let mut got: Vec<Vec<u8>> = Vec::new();
                let mut at = 0;
                while at < n {
                    let k = match rng.random_range(0..4) {
                        0 => 1,
                        1 => rng.random_range(1..10),
                        _ => rng.random_range(1..400),
                    }
                    .min(n - at);
                    let piece = &values[at..at + k];
                    if rng.random_ratio(1, 4) {
                        d.skip(k).unwrap();
                        if !views {
                            if offsets.is_empty() {
                                offsets.push(0);
                            }
                            for v in piece {
                                bytes.extend_from_slice(v);
                                offsets.push(bytes.len() as i32);
                            }
                        }
                        got.extend_from_slice(piece);
                        at += k;
                        continue;
                    }
                    // A byte limit at times, which views of DELTA_BYTE_ARRAY
                    // values stop at
                    let limit = match views && rng.random_ratio(1, 3) {
                        true => rng.random_range(0..300),
                        false => usize::MAX,
                    };
                    let r = match views {
                        false => d
                            .offsets(k, utf8, usize::MAX, &mut offsets, &mut bytes)
                            .map(|t| {
                                assert_eq!(t, k);
                                piece.to_vec()
                            }),
                        true => d.views(k, utf8, limit, &buffer, base),
                    };
                    let taken = match r {
                        Ok(taken) => taken,
                        Err(e) => {
                            assert!(
                                utf8 && !piece.iter().all(|v| is_valid(v)),
                                "{e} {kind:?} {views} {limit} {piece:?}"
                            );
                            break;
                        }
                    };
                    let t = taken.len();
                    assert!(t == k || limit != usize::MAX, "{t} of {k}");
                    assert_eq!(taken, values[at..at + t]);
                    assert!(!utf8 || taken.iter().all(|v| is_valid(v)));
                    if limit == usize::MAX {
                        assert!(!utf8 || piece.iter().all(|v| is_valid(v)));
                    }
                    got.extend(taken);
                    at += t;
                }
                if at < n {
                    continue;
                }
                assert_eq!(got, values);
                if !views && n > 0 {
                    assert_eq!(offsets.len(), n + 1);
                    let decoded: Vec<Vec<u8>> = offsets
                        .windows(2)
                        .map(|w| bytes[w[0] as usize..w[1] as usize].to_vec())
                        .collect();
                    assert_eq!(decoded, values);
                    if !cfg!(miri) && utf8 && values.iter().all(|v| is_valid(v)) {
                        let offsets = OffsetBuffer::new(ScalarBuffer::from(offsets));
                        StringArray::try_new(offsets, Buffer::from_vec(bytes), None).unwrap();
                    }
                }
                assert!(d.skip(1).is_err());
            }
        }
    }

    #[test]
    fn round_trips() {
        let mut rng = StdRng::seed_from_u64(1);
        for kind in [Kind::Length, Kind::Bytes] {
            // Under Miri the default layout and one of a single miniblock
            for layout in or_miri(layouts(), layouts()[..2].to_vec()) {
                for _ in 0..or_miri(30, 1) {
                    let n = match rng.random_range(0..3) {
                        0 => rng.random_range(0..4),
                        _ => rng.random_range(0..or_miri(700, 140)),
                    };
                    let ascii = rng.random_bool(0.4);
                    let values = random_values(&mut rng, n, ascii);
                    check(kind, &values, layout, &mut rng);
                }
            }
        }
    }

    /// Values that are valid as a whole but whose shared prefix ends inside
    /// a character, and values that a split character makes invalid.
    #[test]
    fn utf8_on_whole_values() {
        let mut rng = StdRng::seed_from_u64(2);
        let e = "é".as_bytes();
        let cases: Vec<Vec<&str>> = vec![
            vec!["é", "è", "ê", "ë"],
            vec!["aé", "aè", "aèz", "a"],
            vec!["\u{20AC}", "\u{20AD}", "\u{20AD}x", "\u{20AE}"],
            vec!["😀", "😁", "😁😀", "😂"],
            vec!["", "", "x", ""],
        ];
        for kind in [Kind::Length, Kind::Bytes] {
            for case in &cases {
                let values: Vec<Vec<u8>> = case.iter().map(|s| s.as_bytes().to_vec()).collect();
                check(kind, &values, DeltaLayout::default_for::<i32>(), &mut rng);
                let page = page_of(kind, &values, DeltaLayout::default_for::<i32>());
                let mut d = Dec::new(kind, &page).unwrap();
                let (mut offsets, mut bytes) = (Vec::<i32>::new(), Vec::new());
                assert_eq!(
                    d.offsets(4, true, usize::MAX, &mut offsets, &mut bytes)
                        .unwrap(),
                    4
                );
            }
            for bad in [
                vec![e[..1].to_vec(), e[1..].to_vec()],
                vec![
                    [&[b'q'; 31][..], &e[..1]].concat(),
                    [&e[1..], &[b'r'; 95][..]].concat(),
                ],
                vec![b"ab".to_vec(), vec![0x80]],
                vec![[&[b'q'; 12][..], &e[..1]].concat(), e[1..].to_vec()],
                vec![vec![b'l'; 30], [vec![b'l'; 29], e[..1].to_vec()].concat()],
            ] {
                check(kind, &bad, DeltaLayout::default_for::<i32>(), &mut rng);
                let page = page_of(kind, &bad, DeltaLayout::default_for::<i32>());
                let mut d = Dec::new(kind, &page).unwrap();
                let (mut offsets, mut bytes) = (Vec::<i32>::new(), Vec::new());
                assert!(
                    d.offsets(2, true, usize::MAX, &mut offsets, &mut bytes)
                        .is_err()
                );
                assert!(offsets.is_empty() && bytes.is_empty());
                let mut d = Dec::new(kind, &page).unwrap();
                assert!(d.views(2, true, usize::MAX, &page, 0).is_err());
            }
        }
    }

    /// Bytes that make UTF-8 hard, at the boundaries of values and prefixes.
    #[test]
    fn hostile_utf8() {
        const PIECES: &[&[u8]] = &[
            b"a",
            b"\x80",
            b"\xbf",
            b"\xc0\x80",
            b"\xe0\x80\x80",
            b"\xed\xa0\x80",
            b"\xf4\x90\x80\x80",
            b"\xff",
            b"\xc3",
            b"\xe2\x82",
            b"\xf0\x9f\x98",
        ];
        let mut rng = StdRng::seed_from_u64(3);
        for _ in 0..or_miri(800, 12) {
            let n = rng.random_range(1..12);
            let mut values = random_values(&mut rng, n, false);
            for v in &mut values {
                if rng.random_bool(0.3) {
                    let at = rng.random_range(0..=v.len());
                    let piece = PIECES[rng.random_range(0..PIECES.len())];
                    v.splice(at..at, piece.iter().copied());
                }
            }
            let kind = [Kind::Length, Kind::Bytes][rng.random_range(0..2)];
            check(kind, &values, DeltaLayout::default_for::<i32>(), &mut rng);
        }
    }

    /// Values taken up to a byte limit, and the rest by the next call.
    #[test]
    fn byte_limits() {
        let mut rng = StdRng::seed_from_u64(4);
        for _ in 0..or_miri(300, 4) {
            let kind = [Kind::Length, Kind::Bytes][rng.random_range(0..2)];
            let n = rng.random_range(0..or_miri(60, 32));
            let values = random_values(&mut rng, n, true);
            let page = page_of(kind, &values, DeltaLayout::default_for::<i32>());
            let mut d = Dec::new(kind, &page).unwrap();
            let limit = rng.random_range(0..300);
            let (mut offsets, mut bytes) = (Vec::<i64>::new(), Vec::new());
            let mut got = 0;
            while got < n {
                let before = bytes.len();
                let t = d
                    .offsets(n - got, false, limit, &mut offsets, &mut bytes)
                    .unwrap();
                let sizes: usize = values[got..got + t].iter().map(Vec::len).sum();
                assert_eq!(bytes.len() - before, sizes);
                assert!(sizes <= limit);
                if got + t < n {
                    assert!(sizes + values[got + t].len() > limit);
                }
                if t == 0 {
                    // Taken by a call without limit
                    assert_eq!(
                        d.offsets(1, false, usize::MAX, &mut offsets, &mut bytes)
                            .unwrap(),
                        1
                    );
                    got += 1;
                    continue;
                }
                got += t;
            }
            let decoded: Vec<Vec<u8>> = offsets
                .windows(2)
                .map(|w| bytes[w[0] as usize..w[1] as usize].to_vec())
                .collect();
            assert_eq!(decoded, values);
        }

        // Offsets that do not end at the values are an error
        let page = page_of(
            Kind::Bytes,
            &[vec![1; 20]],
            DeltaLayout::default_for::<i32>(),
        );
        let mut d = Dec::new(Kind::Bytes, &page).unwrap();
        let mut stale = vec![0i32, 5];
        assert!(
            d.offsets(1, false, usize::MAX, &mut stale, &mut Vec::new())
                .is_err()
        );
        assert_eq!(stale, [0, 5]);
    }

    #[test]
    fn fixed_len_byte_arrays() {
        let mut rng = StdRng::seed_from_u64(5);
        for width in [1usize, 2, 3, 12, 16, 33] {
            let n = rng.random_range(0..or_miri(500, 100));
            let mut flat: Vec<u8> = Vec::new();
            for i in 0..n {
                // Runs of values that share a prefix, as sorted decimals do
                if i % 7 == 0 || flat.is_empty() {
                    flat.extend((0..width).map(|_| rng.random::<u8>()));
                } else {
                    let prev = flat[flat.len() - width..].to_vec();
                    let keep = rng.random_range(0..=width);
                    flat.extend_from_slice(&prev[..keep]);
                    flat.extend((keep..width).map(|_| rng.random::<u8>()));
                }
            }
            let mut page = Vec::new();
            let mut enc = DeltaByteArrayEncoder::new(DeltaLayout::default_for::<i32>());
            enc.begin(n);
            enc.put_fixed(&mut page, &flat, width).unwrap();
            enc.finish(&mut page).unwrap();

            let mut d = DeltaByteArrayDecoder::try_new(&page).unwrap();
            let mut out = vec![9u8];
            let mut at = 0;
            while at < n {
                let k = rng.random_range(1..50).min(n - at);
                if rng.random_ratio(1, 3) {
                    d.skip(k).unwrap();
                    out.extend_from_slice(&flat[at * width..(at + k) * width]);
                } else {
                    d.decode_fixed(k, width, &mut out).unwrap();
                }
                at += k;
            }
            assert_eq!(out[0], 9);
            assert_eq!(out[1..], flat);

            // Values of another width are an error
            if n > 0 {
                let mut d = DeltaByteArrayDecoder::try_new(&page).unwrap();
                let mut out = vec![9u8];
                assert!(d.decode_fixed(n, width + 1, &mut out).is_err());
                assert_eq!(out, [9]);
            }
        }
    }

    #[test]
    fn decimals() {
        let values: Vec<Vec<u8>> = vec![
            vec![],
            vec![0x80],
            vec![0xff; 9],
            vec![0, 0, 0, 0, 0, 0x7f],
            vec![0xff, 0xff, 0x80, 0, 1],
        ];
        for kind in [Kind::Length, Kind::Bytes] {
            let page = page_of(kind, &values, DeltaLayout::default_for::<i32>());
            let mut d = Dec::new(kind, &page).unwrap();
            let mut out: Vec<i32> = vec![3];
            d.decimals(4, &mut out).unwrap();
            assert_eq!(out, [3, 0, -128, -1, 127]);
            let mut d = Dec::new(kind, &page).unwrap();
            let mut wide: Vec<[u8; 32]> = Vec::new();
            d.skip(4).unwrap();
            d.decimals(1, &mut wide).unwrap();
            assert_eq!(wide, [i256::from_i128(-(0x80_0000) + 1).to_be_bytes()]);

            // A value too wide for the target leaves the output as it was
            let wide = vec![vec![1], vec![1; 17]];
            let page = page_of(kind, &wide, DeltaLayout::default_for::<i32>());
            let mut d = Dec::new(kind, &page).unwrap();
            let mut out: Vec<i128> = vec![3];
            assert!(d.decimals(2, &mut out).is_err());
            assert_eq!(out, [3]);

            // A value of more than 64 bytes is an error, sign extension or not
            let long = vec![vec![0xff; 64], vec![0; 65]];
            let page = page_of(kind, &long, DeltaLayout::default_for::<i32>());
            let mut d = Dec::new(kind, &page).unwrap();
            let mut out: Vec<[u8; 32]> = Vec::new();
            d.decimals(1, &mut out).unwrap();
            assert_eq!(out, [[0xff; 32]]);
            let e = d.decimals(1, &mut out).unwrap_err().to_string();
            assert!(e.contains("65 bytes") && e.contains("64"), "{e}");
            assert_eq!(out.len(), 1);
        }

        // Values that repeat a long prefix fail at the first: the work does
        // not grow with the prefix times the values
        let page = repeating_page(or_miri(100_000, 1000), or_miri(20_000, 1000), 0);
        let mut d = DeltaByteArrayDecoder::try_new(&page).unwrap();
        let mut out: Vec<i128> = Vec::new();
        assert!(d.decode_decimals(20_000, &mut out).is_err());
        assert!(out.is_empty());
    }

    /// DELTA_BYTE_ARRAY views of long values point at their copies in the
    /// buffer of the caller.
    #[test]
    fn views_of_built_values() {
        let values: Vec<Vec<u8>> = vec![
            b"a shared prefix, then one".to_vec(),
            b"a shared prefix, then two".to_vec(),
            b"a shared".to_vec(),
            b"a shared prefix again".to_vec(),
        ];
        let page = page_of(Kind::Bytes, &values, DeltaLayout::default_for::<i32>());
        let mut d = DeltaByteArrayDecoder::try_new(&page).unwrap();
        let mut data = vec![1, 2];
        let mut views = Vec::new();
        assert_eq!(
            d.decode_views(4, true, usize::MAX, 0, &mut data, &mut views)
                .unwrap(),
            4
        );
        assert_eq!(data[..2], [1, 2]);
        assert_eq!(&data[2..27], &values[0][..]);
        assert_eq!(views[0] >> 96, 2);
        assert_eq!(views[2] as u32, 8);
        assert_eq!(data.len(), 2 + 25 + 25 + 21);
        assert_eq!((views[3] >> 96) as usize, 2 + 50);
    }

    #[test]
    fn inline_views_at_the_end_of_the_input() {
        for len in 0..=12 {
            let page = page_of(
                Kind::Length,
                &[vec![b'v'; len]],
                DeltaLayout::default_for::<i32>(),
            );
            let mut d = DeltaLengthDecoder::try_new(&page).unwrap();
            let mut views = Vec::new();
            d.decode_views(1, true, 0, 0, &mut views).unwrap();
            let mut want = [0u8; 16];
            want[..4].copy_from_slice(&(len as u32).to_le_bytes());
            want[4..4 + len].fill(b'v');
            assert_eq!(views, [u128::from_le_bytes(want)]);
        }
    }

    #[test]
    fn view_offsets_overflow() {
        let page = page_of(
            Kind::Length,
            &[vec![1; 20], vec![2; 3]],
            DeltaLayout::default_for::<i32>(),
        );
        let start = DeltaLengthDecoder::try_new(&page).unwrap().start;
        let mut views = Vec::new();
        for base in [u32::MAX as usize - start + 1, usize::MAX - 3, usize::MAX] {
            let mut d = DeltaLengthDecoder::try_new(&page).unwrap();
            assert!(d.decode_views(2, false, 0, base, &mut views).is_err());
            assert!(views.is_empty());
        }
        let mut d = DeltaLengthDecoder::try_new(&page).unwrap();
        d.decode_views(2, false, 0, u32::MAX as usize - start, &mut views)
            .unwrap();
        assert_eq!((views[0] >> 96) as u32, u32::MAX);
    }

    /// A page of lengths, then `bytes`.
    fn with_lengths(lengths: &[i32], bytes: &[u8]) -> Vec<u8> {
        let mut page = encode(lengths, DeltaLayout::default_for::<i32>());
        page.extend_from_slice(bytes);
        page
    }

    #[test]
    fn hostile_lengths() {
        let bytes = [b'a'; 10];
        for lengths in [
            vec![3, -1, 2],
            vec![-1],
            vec![i32::MIN, 1],
            vec![i32::MAX, i32::MAX, i32::MAX],
            vec![5, 6],
            vec![11],
            vec![4, 4, 4],
        ] {
            let page = with_lengths(&lengths, &bytes);
            let mut d = DeltaLengthDecoder::try_new(&page).unwrap();
            let n = lengths.len();
            let (mut offsets, mut values) = (vec![0i64], Vec::new());
            assert!(
                d.decode_offsets(n, false, usize::MAX, &mut offsets, &mut values)
                    .is_err()
            );
            assert_eq!(offsets, [0]);
            assert!(values.is_empty());
            let mut d = DeltaLengthDecoder::try_new(&page).unwrap();
            let mut views = vec![1];
            assert!(d.decode_views(n, false, 0, 0, &mut views).is_err());
            assert_eq!(views, [1]);
            let mut d = DeltaLengthDecoder::try_new(&page).unwrap();
            assert!(d.skip(n).is_err());
        }
        // A sum past `usize` on any target is checked before it is formed
        let page = with_lengths(&[i32::MAX; 300], &bytes);
        let mut d = DeltaLengthDecoder::try_new(&page).unwrap();
        assert!(d.skip(300).is_err());

        // Many empty values in a few bytes
        let many = or_miri(100_000, 2000);
        let zeros = vec![0; many];
        let page = with_lengths(&zeros, &[]);
        assert!(page.len() < 5000);
        let mut d = DeltaLengthDecoder::try_new(&page).unwrap();
        let (mut offsets, mut values) = (Vec::<i32>::new(), Vec::new());
        assert_eq!(
            d.decode_offsets(many, true, 0, &mut offsets, &mut values)
                .unwrap(),
            many
        );
        assert_eq!(offsets.len(), many + 1);
        assert!(
            d.decode_offsets(1, true, 0, &mut offsets, &mut values)
                .is_err()
        );

        // Counts past the values fail before reserving
        let page = with_lengths(&[1, 2], &bytes);
        let mut d = DeltaLengthDecoder::try_new(&page).unwrap();
        for n in [3, usize::MAX / 2, usize::MAX] {
            assert!(
                d.decode_offsets(n, false, usize::MAX, &mut offsets, &mut values)
                    .is_err()
            );
            assert!(d.decode_views(n, false, 0, 0, &mut Vec::new()).is_err());
            assert!(d.decode_decimals::<i32>(n, &mut Vec::new()).is_err());
            assert!(d.skip(n).is_err());
        }
        assert_eq!(offsets.len(), many + 1);
    }

    /// A DELTA_BYTE_ARRAY page of these prefix and suffix lengths, then
    /// `bytes`.
    fn byte_array_page(prefixes: &[i32], suffixes: &[i32], bytes: &[u8]) -> Vec<u8> {
        let layout = DeltaLayout::default_for::<i32>();
        let mut page = encode(prefixes, layout);
        page.extend(encode(suffixes, layout));
        page.extend_from_slice(bytes);
        page
    }

    #[test]
    fn hostile_prefixes() {
        let bytes = [b'z'; 12];
        for (prefixes, suffixes) in [
            // Longer than the value before
            (vec![1], vec![2]),
            (vec![0, 3, 6], vec![2, 2, 2]),
            (vec![0, -1], vec![2, 2]),
            (vec![0, 0], vec![2, -2]),
            (vec![0, 0], vec![2, 11]),
            (vec![0, i32::MAX], vec![2, 1]),
            (vec![0, 2, 4, 0], vec![2, 2, 2, i32::MAX - 100]),
        ] {
            let page = byte_array_page(&prefixes, &suffixes, &bytes);
            let n = prefixes.len();
            let mut d = DeltaByteArrayDecoder::try_new(&page).unwrap();
            let (mut offsets, mut values) = (vec![0i32], Vec::new());
            assert!(
                d.decode_offsets(n, false, usize::MAX, &mut offsets, &mut values)
                    .is_err(),
                "{prefixes:?} {suffixes:?}"
            );
            assert_eq!(offsets, [0]);
            assert!(values.is_empty());
            let mut d = DeltaByteArrayDecoder::try_new(&page).unwrap();
            let (mut views, mut data) = (vec![1], vec![2]);
            assert!(
                d.decode_views(n, false, usize::MAX, 0, &mut data, &mut views)
                    .is_err()
            );
            assert_eq!((views, data), (vec![1], vec![2]));
            let mut d = DeltaByteArrayDecoder::try_new(&page).unwrap();
            let mut fixed = vec![3];
            assert!(d.decode_fixed(n, 2, &mut fixed).is_err());
            assert_eq!(fixed, [3]);
            let mut d = DeltaByteArrayDecoder::try_new(&page).unwrap();
            assert!(d.skip(n).is_err());
        }
        // Streams of different counts
        let page = byte_array_page(&[0, 1, 1], &[2, 2], &bytes);
        assert!(DeltaByteArrayDecoder::try_new(&page).is_err());
        // Long prefixes repeat the value before, across calls and skips
        let page = byte_array_page(
            &[0, 4, 2, 6, 6],
            &[4, 2, 4, 0, 1],
            &[b'a', b'b', b'c', b'd', 1, 2, 9, 8, 7, 6, 5],
        );
        let mut d = DeltaByteArrayDecoder::try_new(&page).unwrap();
        let (mut offsets, mut values) = (Vec::<i32>::new(), Vec::new());
        d.decode_offsets(1, false, usize::MAX, &mut offsets, &mut values)
            .unwrap();
        d.skip(1).unwrap();
        d.decode_offsets(2, false, usize::MAX, &mut offsets, &mut values)
            .unwrap();
        d.skip(1).unwrap();
        assert!(d.is_empty());
        assert_eq!(offsets, [0, 4, 10, 16]);
        assert_eq!(
            values,
            [
                b'a', b'b', b'c', b'd', b'a', b'b', 9, 8, 7, 6, b'a', b'b', 9, 8, 7, 6
            ]
        );
    }

    /// Every prefix of a page opens or not, decodes or not, but never
    /// panics; a page cut in its value bytes fails.
    #[test]
    fn truncation_at_every_prefix() {
        let mut rng = StdRng::seed_from_u64(6);
        for kind in [Kind::Length, Kind::Bytes] {
            let values = random_values(&mut rng, or_miri(40, 18), true);
            let page = page_of(kind, &values, DeltaLayout::try_new(128, 4).unwrap());
            let data_start = match kind {
                Kind::Length => DeltaLengthDecoder::try_new(&page).unwrap().start,
                Kind::Bytes => {
                    let d = DeltaByteArrayDecoder::try_new(&page).unwrap();
                    page.len() - d.suffixes.section[d.suffixes.start..].len()
                }
            };
            for cut in lengths(0..page.len()) {
                let Ok(mut d) = Dec::new(kind, &page[..cut]) else {
                    continue;
                };
                let n = d.len();
                let (mut offsets, mut bytes) = (Vec::<i32>::new(), Vec::new());
                let r = d.offsets(n, true, usize::MAX, &mut offsets, &mut bytes);
                if cut >= data_start {
                    assert!(r.is_err(), "{kind:?} {cut}");
                }
                if let Ok(t) = r {
                    assert_eq!(t, n);
                    let got: Vec<Vec<u8>> = offsets
                        .windows(2)
                        .map(|w| bytes[w[0] as usize..w[1] as usize].to_vec())
                        .collect();
                    assert_eq!(got, values[..n], "{kind:?} {cut}");
                }
                let mut d = Dec::new(kind, &page[..cut]).unwrap();
                let r = d.views(n, true, usize::MAX, &page[..cut], 0);
                if cut >= data_start {
                    assert!(r.is_err(), "{kind:?} {cut}");
                }
                if let Ok(got) = r {
                    assert_eq!(got, values[..n], "{kind:?} {cut}");
                }
            }
        }
    }

    /// Mutated valid pages never panic, and an error leaves every output as
    /// it was (the decoding contract).
    #[test]
    fn bit_flips_keep_the_contract() {
        let mut rng = StdRng::seed_from_u64(7);
        for _ in 0..or_miri(1500, 12) {
            let kind = [Kind::Length, Kind::Bytes][rng.random_range(0..2)];
            let n = rng.random_range(1..30);
            let ascii = rng.random_bool(0.5);
            let values = random_values(&mut rng, n, ascii);
            let mut page = page_of(kind, &values, DeltaLayout::default_for::<i32>());
            for _ in 0..rng.random_range(1..4) {
                let bit = rng.random_range(0..page.len() * 8);
                page[bit / 8] ^= 1 << (bit % 8);
            }
            let Ok(mut d) = Dec::new(kind, &page) else {
                continue;
            };
            // At times one value more than the page has
            let k = d.len().min(2000) + usize::from(rng.random_bool(0.2));
            let max_bytes = [usize::MAX, rng.random_range(0..200)][rng.random_range(0..2)];
            let (mut offsets, mut bytes) = (vec![0i32, 2], vec![b'p', b'q']);
            match d.offsets(k, true, max_bytes, &mut offsets, &mut bytes) {
                Ok(_) => {
                    let offsets = OffsetBuffer::new(ScalarBuffer::from(offsets));
                    StringArray::try_new(offsets, Buffer::from_vec(bytes), None).unwrap();
                }
                Err(_) => assert_eq!((offsets, bytes), (vec![0, 2], vec![b'p', b'q'])),
            }

            let mut views = vec![9u128];
            let mut data = vec![4u8];
            let r = match Dec::new(kind, &page).unwrap() {
                Dec::Length(mut d) => d.decode_views(k, true, 0, 0, &mut views),
                Dec::Bytes(mut d) => d
                    .decode_views(k, true, max_bytes, 0, &mut data, &mut views)
                    .map(drop),
            };
            if r.is_err() {
                assert_eq!((views, data), (vec![9], vec![4]));
            }

            let mut d = Dec::new(kind, &page).unwrap();
            let _ = d.skip(k / 2);
            let mut out = vec![1i64];
            if d.decimals::<i64>(k - k / 2, &mut out).is_err() {
                assert_eq!(out, [1]);
            }
        }
    }

    #[test]
    fn random_bytes_do_not_panic() {
        let mut rng = StdRng::seed_from_u64(8);
        for _ in 0..or_miri(3000, 60) {
            let len = rng.random_range(0..80);
            let mut page = random_bytes(&mut rng, len);
            if len > 8 && rng.random_bool(0.7) {
                page[..3].copy_from_slice(&[128, 1, 4]);
                page[3] = rng.random_range(0..20);
            }
            let kind = [Kind::Length, Kind::Bytes][rng.random_range(0..2)];
            let Ok(mut d) = Dec::new(kind, &page) else {
                continue;
            };
            let k = d.len().min(500);
            let (mut offsets, mut bytes) = (Vec::<i64>::new(), Vec::new());
            let _ = d.offsets(
                k,
                rng.random(),
                rng.random_range(0..100),
                &mut offsets,
                &mut bytes,
            );
            let mut d = Dec::new(kind, &page).unwrap();
            let _ = d.views(k, true, rng.random_range(0..100), &page, 0);
        }
    }

    /// The decoding contract: on every error the outputs are as they were,
    /// and the decoders of offsets and views are where they were.
    #[test]
    fn errors_leave_outputs_unchanged() {
        let bad = [vec![1; 3], vec![0xff; 17]].concat();
        let values = vec![b"abc".to_vec(), bad, b"defghijklmnopqrstu".to_vec()];
        for kind in [Kind::Length, Kind::Bytes] {
            let page = page_of(kind, &values, DeltaLayout::default_for::<i32>());
            for n in [2, 3, 4, 1000, usize::MAX / 2, usize::MAX] {
                for utf8 in [false, true] {
                    let mut d = Dec::new(kind, &page).unwrap();
                    let (mut offsets, mut bytes) = (vec![0i32, 1], vec![b'x']);
                    if d.offsets(n, utf8, usize::MAX, &mut offsets, &mut bytes)
                        .is_err()
                    {
                        assert_eq!((offsets, bytes), (vec![0, 1], vec![b'x']));
                    }
                    let mut views = vec![5u128];
                    let r = match Dec::new(kind, &page).unwrap() {
                        Dec::Length(mut d) => d.decode_views(n, utf8, 0, 0, &mut views),
                        Dec::Bytes(mut d) => {
                            let mut data = vec![6];
                            let r = d
                                .decode_views(n, utf8, usize::MAX, 0, &mut data, &mut views)
                                .map(drop);
                            if r.is_err() {
                                assert_eq!(data, [6]);
                            }
                            r
                        }
                    };
                    if r.is_err() {
                        assert_eq!(views, [5]);
                    }
                }
                let mut out = vec![5i32];
                assert!(
                    Dec::new(kind, &page)
                        .unwrap()
                        .decimals(n, &mut out)
                        .is_err()
                );
                assert_eq!(out, [5]);
            }
            // An error in a later value leaves the earlier ones out too
            let mut d = Dec::new(kind, &page).unwrap();
            let (mut offsets, mut bytes) = (Vec::<i32>::new(), Vec::new());
            assert!(
                d.offsets(2, true, usize::MAX, &mut offsets, &mut bytes)
                    .is_err()
            );
            assert!(offsets.is_empty() && bytes.is_empty());
        }
    }

    /// An empty values section, as some writers leave in a page of nulls,
    /// holds no values.
    #[test]
    fn empty_sections() {
        for kind in [Kind::Length, Kind::Bytes] {
            let mut d = Dec::new(kind, &[]).unwrap();
            assert_eq!(d.len(), 0);
            let (mut offsets, mut bytes) = (Vec::<i32>::new(), Vec::new());
            assert_eq!(
                d.offsets(0, true, usize::MAX, &mut offsets, &mut bytes)
                    .unwrap(),
                0
            );
            assert_eq!(offsets, [0]);
            assert!(d.skip(1).is_err());
        }
    }

    /// A page of a value of `len` bytes, then `n - 1` values that take all
    /// of the value before as their prefix and `suffix` more bytes: a few
    /// bytes per value that stand for values as long as the first.
    fn repeating_page(len: usize, n: usize, suffix: usize) -> Vec<u8> {
        let mut prefixes = vec![0];
        let mut suffixes = vec![len as i32];
        let mut bytes = vec![b'r'; len];
        let mut prev = len;
        for i in 1..n {
            prefixes.push(prev as i32);
            suffixes.push(suffix as i32);
            bytes.extend((0..suffix).map(|j| b'a' + ((i + j) % 26) as u8));
            prev += suffix;
        }
        byte_array_page(&prefixes, &suffixes, &bytes)
    }

    /// A value repeated by values of an empty suffix costs its bytes once in
    /// views, whatever the count, and a byte limit bounds the copies of
    /// values that do add a suffix, and the offsets.
    #[test]
    fn repeated_values_do_not_amplify() {
        // The length of the first value, and the limits in its multiples:
        // under Miri shorter and fewer copies
        let len = or_miri(100_000, 64);
        let n = or_miri(1000, 96);
        let page = repeating_page(len, n, 0);
        assert!(page.len() < len + 500);
        let mut d = DeltaByteArrayDecoder::try_new(&page).unwrap();
        let (mut data, mut views) = (Vec::new(), Vec::new());
        let taken = d
            .decode_views(n, true, 2 * len, 3, &mut data, &mut views)
            .unwrap();
        assert_eq!(taken, n);
        assert_eq!(data.len(), len);
        assert!(views.iter().all(|&v| v == views[0]));
        assert_eq!(view_value(views[n - 1], &data), vec![b'r'; len]);

        // Offsets copy every value: the limit ends the call
        let mut d = DeltaByteArrayDecoder::try_new(&page).unwrap();
        let (mut offsets, mut values) = (Vec::<i64>::new(), Vec::new());
        let taken = d
            .decode_offsets(n, false, 4 * len + len / 2, &mut offsets, &mut values)
            .unwrap();
        assert_eq!((taken, values.len()), (4, 4 * len));
        // The rest follows, from the value kept across calls
        let taken = d
            .decode_offsets(n - 4, false, usize::MAX, &mut offsets, &mut values)
            .unwrap();
        assert_eq!((taken, values.len()), (n - 4, n * len));
        assert!(d.is_empty());

        // One byte of suffix per value: each is a copy, up to the limit
        let len = or_miri(10_000, 64);
        let page = repeating_page(len, n, 1);
        let mut d = DeltaByteArrayDecoder::try_new(&page).unwrap();
        let (mut data, mut views) = (Vec::new(), Vec::new());
        let taken = d
            .decode_views(n, false, 5 * len, 3, &mut data, &mut views)
            .unwrap();
        assert_eq!(taken, 4);
        assert_eq!(data.len(), len + (len + 1) + (len + 2) + (len + 3));
        let taken = d
            .decode_views(n - 4, false, len + len / 2, 3, &mut data, &mut views)
            .unwrap();
        assert_eq!(taken, 1);
        assert_eq!(view_len(views[4]), len + 4);
        assert_eq!(view_value(views[4], &data)[len..], *b"bcde");
    }

    /// Values that point at the bytes of the value before them, shorter
    /// ones too, inline or not, and through characters of several bytes.
    #[test]
    fn views_of_prefixes_point_at_the_value_before() {
        let long = "été, l'hiver, puis le printemps".as_bytes().to_vec();
        let values: Vec<Vec<u8>> = vec![
            long.clone(),
            long.clone(),
            long[..20].to_vec(),
            long[..13].to_vec(),
            long[..12].to_vec(),
            long[..5].to_vec(),
            long[..5].to_vec(),
            long[..0].to_vec(),
            long.clone(),
            [&long[..], b"!"].concat(),
            long[..14].to_vec(),
        ];
        let page = page_of(Kind::Bytes, &values, DeltaLayout::default_for::<i32>());
        for split in 0..=values.len() {
            let mut d = DeltaByteArrayDecoder::try_new(&page).unwrap();
            let (mut data, mut views) = (Vec::new(), Vec::new());
            d.decode_views(split, true, usize::MAX, 3, &mut data, &mut views)
                .unwrap();
            d.decode_views(
                values.len() - split,
                true,
                usize::MAX,
                3,
                &mut data,
                &mut views,
            )
            .unwrap();
            let got: Vec<Vec<u8>> = views.iter().map(|&v| view_value(v, &data)).collect();
            assert_eq!(got, values, "{split}");
            let array = StringViewArray::try_new(
                ScalarBuffer::from(views.clone()),
                vec![
                    Buffer::from(Vec::<u8>::new()),
                    Buffer::from(Vec::<u8>::new()),
                    Buffer::from(Vec::<u8>::new()),
                    Buffer::from(data.clone()),
                ],
                None,
            );
            array.unwrap();
            if split == 0 {
                // The long value, again after the empty one, and the one with
                // a suffix are copied; the rest point at them
                assert_eq!(data.len(), 2 * long.len() + long.len() + 1);
                assert_eq!(views[1], views[0]);
                assert_eq!(views[2] >> 32, views[0] >> 32);
                assert_eq!(views[10] >> 64, views[9] >> 64);
            }
        }

        // A prefix that ends inside a character of the value before is an
        // invalid value, and an error with `utf8`
        let values = vec![long.clone(), long[..1].to_vec()];
        let page = page_of(Kind::Bytes, &values, DeltaLayout::default_for::<i32>());
        let mut d = DeltaByteArrayDecoder::try_new(&page).unwrap();
        let (mut data, mut views) = (vec![1], vec![2]);
        assert!(
            d.decode_views(2, true, usize::MAX, 0, &mut data, &mut views)
                .is_err()
        );
        assert_eq!((data, views), (vec![1], vec![2]));
        let mut d = DeltaByteArrayDecoder::try_new(&page).unwrap();
        let (mut data, mut views) = (Vec::new(), Vec::new());
        d.decode_views(2, false, usize::MAX, 0, &mut data, &mut views)
            .unwrap();
    }

    /// Views up to a byte limit, and the rest by the next calls, mixed with
    /// skips, checked for UTF-8 or not: the views are valid for their
    /// buffer, and are of the values not skipped.
    #[test]
    fn view_byte_limits() {
        use arrow_array::BinaryViewArray;
        let mut rng = StdRng::seed_from_u64(9);
        let mut invalid = 0;
        for _ in 0..or_miri(400, 10) {
            let n = rng.random_range(0..80);
            let ascii = rng.random_bool(0.5);
            let utf8 = rng.random_bool(0.5);
            let values = random_values(&mut rng, n, ascii);
            let page = page_of(Kind::Bytes, &values, DeltaLayout::default_for::<i32>());
            let mut d = DeltaByteArrayDecoder::try_new(&page).unwrap();
            let limit = rng.random_range(0..200);
            let (mut data, mut views) = (vec![0xee; 2], Vec::new());
            let mut want: Vec<Vec<u8>> = Vec::new();
            let mut got = 0;
            let mut failed = false;
            while got < n {
                if rng.random_ratio(1, 5) {
                    let k = rng.random_range(1..=n - got);
                    d.skip(k).unwrap();
                    got += k;
                    continue;
                }
                let before = (data.len(), views.len());
                let mut r = d.decode_views(n - got, utf8, limit, 1, &mut data, &mut views);
                if let Ok(t) = r {
                    assert!(data.len() - before.0 <= limit);
                    if t == 0 {
                        r = d.decode_views(1, utf8, usize::MAX, 1, &mut data, &mut views);
                    }
                }
                let Ok(t) = r else {
                    // The outputs are as they were
                    assert!(utf8);
                    assert_eq!((data.len(), views.len()), before);
                    failed = true;
                    break;
                };
                assert!(t > 0);
                want.extend_from_slice(&values[got..got + t]);
                got += t;
            }
            if failed {
                assert!(!values[got..].iter().all(|v| is_valid(v)));
                invalid += 1;
                continue;
            }
            assert!(!utf8 || want.iter().all(|v| is_valid(v)));
            if !cfg!(miri) {
                let buffers = vec![Buffer::from(Vec::<u8>::new()), Buffer::from(data.clone())];
                let views = ScalarBuffer::from(views);
                let array = BinaryViewArray::try_new(views.clone(), buffers.clone(), None).unwrap();
                let decoded: Vec<Vec<u8>> = array.iter().map(|v| v.unwrap().to_vec()).collect();
                assert_eq!(decoded, want);
                if utf8 {
                    StringViewArray::try_new(views, buffers, None).unwrap();
                }
            } else {
                let decoded: Vec<Vec<u8>> =
                    views.iter().map(|&v| view_value_in(v, &data, 1)).collect();
                assert_eq!(decoded, want);
            }
        }
        assert!(invalid > or_miri(10, 1), "{invalid}");
    }

    /// Values handed whole to a caller that stops at a budget of its own,
    /// in calls mixed with the other outputs; and after an error of invalid
    /// UTF-8, the same values again from where the failed call started.
    #[test]
    fn each_value_whole_and_after_an_error() {
        let mut rng = StdRng::seed_from_u64(10);
        for _ in 0..or_miri(300, 8) {
            let kind = [Kind::Length, Kind::Bytes][rng.random_range(0..2)];
            let n = rng.random_range(0..60);
            let ascii = rng.random_bool(0.3);
            let values = random_values(&mut rng, n, ascii);
            let page = page_of(kind, &values, DeltaLayout::default_for::<i32>());
            let mut d = Dec::new(kind, &page).unwrap();
            let mut got = 0;
            while got < n {
                let k = rng.random_range(1..=n - got);
                // Strict offsets, at times, which fail on invalid UTF-8 and
                // leave the decoder where it was
                if rng.random_bool(0.3) {
                    let (mut offsets, mut bytes) = (Vec::<i32>::new(), Vec::new());
                    match d.offsets(k, true, usize::MAX, &mut offsets, &mut bytes) {
                        Ok(t) => {
                            assert_eq!(t, k);
                            assert!(values[got..got + k].iter().all(|v| is_valid(v)));
                            got += k;
                            continue;
                        }
                        Err(_) => assert!(offsets.is_empty() && bytes.is_empty()),
                    }
                }
                let budget = rng.random_range(0..200);
                let mut used = 0;
                let mut seen: Vec<Vec<u8>> = Vec::new();
                let mut take = |at: Option<usize>, v: &[u8]| {
                    if used + v.len() > budget && !seen.is_empty() {
                        return Ok(false);
                    }
                    if let Some(at) = at {
                        assert_eq!(&page[at..at + v.len()], v);
                    }
                    used += v.len();
                    seen.push(v.to_vec());
                    Ok(true)
                };
                let t = match &mut d {
                    Dec::Length(d) => d.each(k, |at, v| take(Some(at), v)).unwrap(),
                    Dec::Bytes(d) => d.each(k, |v| take(None, v)).unwrap(),
                };
                assert!(t >= 1 && t <= k);
                assert_eq!(seen, values[got..got + t]);
                if t < k {
                    assert!(used + values[got + t].len() > budget);
                }
                got += t;
            }
            assert_eq!(d.len(), 0);
        }
    }

    /// As for PLAIN, a count past the values left is an error only if the
    /// values run out before the byte limit stops the call.
    #[test]
    fn counts_past_the_values_with_a_limit() {
        let values = vec![vec![b'x'; 30], vec![b'y'; 30], vec![b'z'; 30]];
        for kind in [Kind::Length, Kind::Bytes] {
            let page = page_of(kind, &values, DeltaLayout::default_for::<i32>());
            let mut d = Dec::new(kind, &page).unwrap();
            let (mut offsets, mut bytes) = (Vec::<i32>::new(), Vec::new());
            assert_eq!(
                d.offsets(10, false, 70, &mut offsets, &mut bytes).unwrap(),
                2
            );
            assert!(
                d.offsets(10, false, usize::MAX, &mut offsets, &mut bytes)
                    .is_err()
            );
            assert_eq!(bytes.len(), 60);
            for n in [usize::MAX / 2, usize::MAX] {
                let mut d = Dec::new(kind, &page).unwrap();
                assert_eq!(
                    d.offsets(n, false, 0, &mut Vec::<i64>::new(), &mut Vec::new())
                        .unwrap(),
                    0
                );
            }
        }
        let page = page_of(Kind::Bytes, &values, DeltaLayout::default_for::<i32>());
        let mut d = DeltaByteArrayDecoder::try_new(&page).unwrap();
        let (mut data, mut views) = (Vec::new(), Vec::new());
        assert_eq!(
            d.decode_views(usize::MAX, false, 40, 0, &mut data, &mut views)
                .unwrap(),
            1
        );
        assert!(
            d.decode_views(3, false, usize::MAX, 0, &mut data, &mut views)
                .is_err()
        );
        assert_eq!((data.len(), views.len()), (30, 1));
    }

    /// The lengths of DELTA_LENGTH_BYTE_ARRAY and DELTA_BYTE_ARRAY are
    /// padded: a stream that lacks the padding of its last miniblock is an
    /// error, rather than bytes after it read as the padding.
    #[test]
    fn unpadded_lengths_are_an_error() {
        use crate::delta::decode::tests::raw;
        // Three lengths in a miniblock of 32 at 8 bits: 2 bytes of the 32
        let lengths = raw(128, 4, 3, 2, &[(1, vec![8, 0, 0, 0], vec![0, 0])], false);
        let mut short = lengths.clone();
        short.extend_from_slice(b"abcdefghi");
        assert!(DeltaLengthDecoder::try_new(&short).is_err());
        let mut padded = raw(128, 4, 3, 2, &[(1, vec![8, 0, 0, 0], vec![0, 0])], true);
        padded.extend_from_slice(b"abcdefghi");
        let mut d = DeltaLengthDecoder::try_new(&padded).unwrap();
        let (mut offsets, mut values) = (Vec::<i32>::new(), Vec::new());
        d.decode_offsets(3, true, usize::MAX, &mut offsets, &mut values)
            .unwrap();
        assert_eq!((offsets, values), (vec![0, 2, 5, 9], b"abcdefghi".to_vec()));
    }

    #[test]
    fn each_selected_matches_each_with_stop_and_unaligned_offsets() {
        let mut rng = StdRng::seed_from_u64(0xDE17_A5E1);
        let base_pool = [
            "",
            "a",
            "ab",
            "abc",
            "abcd",
            "서울특별시",
            "서울특별시-강남구-테헤란로",
            "shared-prefix-value-0123456789abcdefghijklmnopqrstuvwxyz",
        ];
        let count = or_miri(300usize, 72usize);
        let max_extra = or_miri(40usize, 12usize);
        let mut values: Vec<Vec<u8>> = Vec::with_capacity(count);
        for i in 0..count {
            let mut v = base_pool[i % base_pool.len()].as_bytes().to_vec();
            let extra = rng.random_range(0..=max_extra);
            for _ in 0..extra {
                v.push(rng.random_range(0x20..=0xF4));
            }
            values.push(v);
        }
        values.sort();
        let len_page = page_of(Kind::Length, &values, DeltaLayout::default_for::<i32>());
        let ba_page = page_of(Kind::Bytes, &values, DeltaLayout::default_for::<i32>());

        let bit_offsets: &[usize] = or_miri(&[0, 1, 7, 13, 63, 64, 65], &[0, 7, 63, 64]);
        for &bit_offset in bit_offsets {
            for mode in 0..4 {
                let total_bits = bit_offset + values.len();
                let mut words = vec![0u64; total_bits.div_ceil(64)];
                let mut mask = vec![false; values.len()];
                for (i, slot) in mask.iter_mut().enumerate() {
                    let keep = match mode {
                        0 => false,
                        1 => true,
                        2 => i % 10 == 3,
                        _ => rng.random_bool(0.15),
                    };
                    *slot = keep;
                    if keep {
                        let abs = bit_offset + i;
                        words[abs / 64] |= 1u64 << (abs % 64);
                    }
                }
                let stop_after = if mode == 3 { 5usize } else { usize::MAX };

                let mut want_ba = Vec::new();
                let mut got_ba = Vec::new();
                let mut ref_ba = DeltaByteArrayDecoder::try_new(&ba_page).unwrap();
                let mut sel_ba = DeltaByteArrayDecoder::try_new(&ba_page).unwrap();
                let mut idx = 0;
                let want_n = ref_ba
                    .each(values.len(), |v| {
                        let keep = mask[idx];
                        idx += 1;
                        if !keep {
                            return Ok(true);
                        }
                        if want_ba.len() == stop_after {
                            return Ok(false);
                        }
                        want_ba.push(v.to_vec());
                        Ok(true)
                    })
                    .unwrap();
                let got_n = sel_ba
                    .each_selected(&words, bit_offset, values.len(), |v| {
                        if got_ba.len() == stop_after {
                            return Ok(false);
                        }
                        got_ba.push(v.to_vec());
                        Ok(true)
                    })
                    .unwrap();
                assert_eq!((got_n, &got_ba), (want_n, &want_ba));
                let mut rem_want = Vec::new();
                let mut rem_got = Vec::new();
                ref_ba
                    .each(values.len() - want_n, |v| {
                        rem_want.push(v.to_vec());
                        Ok(true)
                    })
                    .unwrap();
                sel_ba
                    .each(values.len() - got_n, |v| {
                        rem_got.push(v.to_vec());
                        Ok(true)
                    })
                    .unwrap();
                assert_eq!(rem_got, rem_want);

                let mut want_len = Vec::new();
                let mut got_len = Vec::new();
                let mut ref_len = DeltaLengthDecoder::try_new(&len_page).unwrap();
                let mut sel_len = DeltaLengthDecoder::try_new(&len_page).unwrap();
                let mut lidx = 0;
                let wn = ref_len
                    .each(values.len(), |at, v| {
                        let keep = mask[lidx];
                        lidx += 1;
                        if !keep {
                            return Ok(true);
                        }
                        if want_len.len() == stop_after {
                            return Ok(false);
                        }
                        want_len.push((at, v.to_vec()));
                        Ok(true)
                    })
                    .unwrap();
                let gn = sel_len
                    .each_selected(&words, bit_offset, values.len(), |at, v| {
                        if got_len.len() == stop_after {
                            return Ok(false);
                        }
                        got_len.push((at, v.to_vec()));
                        Ok(true)
                    })
                    .unwrap();
                assert_eq!((gn, got_len), (wn, want_len));
            }
        }
    }

    #[test]
    fn delta_byte_states_bind_commit_across_chunks() {
        let values: Vec<Vec<u8>> = (0..120)
            .map(|i| format!("prefix_{:02}_item_{i}", i / 7).into_bytes())
            .collect();
        let layout = DeltaLayout::default_for::<i32>();
        let len_page = page_of(Kind::Length, &values, layout);
        let ba_page = page_of(Kind::Bytes, &values, layout);

        let mut len_state = DeltaLengthState::try_new(&len_page).unwrap();
        let mut ba_state = DeltaByteArrayState::try_new(&ba_page).unwrap();
        let (mut len_got, mut ba_got) = (Vec::new(), Vec::new());
        let mut pos = 0;
        for step in [1, 7, 13, 32, 67] {
            let k = step.min(values.len() - pos);
            len_state
                .bind(&len_page)
                .each(k, |_, v| {
                    len_got.push(v.to_vec());
                    Ok(true)
                })
                .unwrap();
            ba_state
                .bind(&ba_page)
                .each(k, |v| {
                    ba_got.push(v.to_vec());
                    Ok(true)
                })
                .unwrap();
            pos += k;
        }
        assert_eq!(len_got, values);
        assert_eq!(ba_got, values);
        assert!(len_state.is_empty());
        assert!(ba_state.is_empty());
    }

    #[test]
    fn delta_length_and_byte_array_bound_adversarial() {
        let layout = DeltaLayout::default_for::<i32>();
        let vals_a: Vec<Vec<u8>> = (0..40)
            .map(|i| format!("alpha_shared_prefix_{i:04}").into_bytes())
            .collect();
        let vals_b: Vec<Vec<u8>> = (0..60)
            .map(|i| format!("beta_longer_shared_prefix_item_{i:04}_tail").into_bytes())
            .collect();
        let len_a = page_of(Kind::Length, &vals_a, layout);
        let len_b = page_of(Kind::Length, &vals_b, layout);
        let ba_a = page_of(Kind::Bytes, &vals_a, layout);
        let ba_b = page_of(Kind::Bytes, &vals_b, layout);

        // 1. DeltaLengthState: swap, section identity, checkpoint, and short-slice assertion.
        let mut dl_a = DeltaLengthState::try_new(&len_a).unwrap();
        let mut dl_b = DeltaLengthState::try_new(&len_b).unwrap();
        {
            let mut ba = dl_a.bind(&len_a);
            let mut bb = dl_b.bind(&len_b);
            assert!(std::ptr::eq(ba.section(), len_a.as_slice()));
            assert!(std::ptr::eq(bb.section(), len_b.as_slice()));

            std::mem::swap(&mut ba, &mut bb);
            let mut got_b = Vec::new();
            ba.each(10, |_, v| {
                got_b.push(v.to_vec());
                Ok(true)
            })
            .unwrap();
            assert_eq!(got_b, vals_b[..10]);
            let mut got_a = Vec::new();
            bb.each(7, |_, v| {
                got_a.push(v.to_vec());
                Ok(true)
            })
            .unwrap();
            assert_eq!(got_a, vals_a[..7]);
        }
        // Checkpoint restores on error and preserves cursor when inner values fail.
        {
            let mut ba = dl_a.bind(&len_a);
            assert!(
                ba.checkpoint(|mut scoped| {
                    scoped.skip(5)?;
                    Err::<(), _>(ParquetError::general("rollback"))
                })
                .is_err()
            );
            let mut rem_a = Vec::new();
            ba.each(vals_a.len() - 7, |_, v| {
                rem_a.push(v.to_vec());
                Ok(true)
            })
            .unwrap();
            assert_eq!(rem_a, vals_a[7..]);
        }
        // Short slice strictly past `start` yet shorter than `start + pos` must panic cleanly.
        assert!(dl_a.cursor.pos > 0);
        let short_after_start = &len_a[..dl_a.start + dl_a.cursor.pos - 1];
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = dl_a.bind(short_after_start);
            }))
            .is_err()
        );

        // 2. DeltaByteArrayState: prev survives drop / error / panic unwind, swap, checkpoint, short slice.
        let mut dba_a = DeltaByteArrayState::try_new(&ba_a).unwrap();
        let mut dba_b = DeltaByteArrayState::try_new(&ba_b).unwrap();
        {
            let mut ba = dba_a.bind(&ba_a);
            let mut bb = dba_b.bind(&ba_b);
            std::mem::swap(&mut ba, &mut bb);
            let mut got_b = Vec::new();
            ba.each(12, |v| {
                got_b.push(v.to_vec());
                Ok(true)
            })
            .unwrap();
            assert_eq!(got_b, vals_b[..12]);
            let mut got_a = Vec::new();
            bb.each(8, |v| {
                got_a.push(v.to_vec());
                Ok(true)
            })
            .unwrap();
            assert_eq!(got_a, vals_a[..8]);
            // Dropping `ba` and `bb` without any commit must preserve `prev` in both states.
        }

        // Panic while bound must NOT lose `prev`.
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut ba = dba_a.bind(&ba_a);
            let mut one = Vec::new();
            ba.each(1, |v| {
                one.push(v.to_vec());
                Ok(true)
            })
            .unwrap();
            assert_eq!(one, vals_a[8..9]);
            panic!("simulated unwind while bound");
        }));

        // Checkpoint restores both cursors AND `prev` on error.
        {
            let mut ba = dba_a.bind(&ba_a);
            assert!(
                ba.checkpoint(|mut scoped| {
                    scoped.each(5, |_| Ok(true))?;
                    Err::<(), _>(ParquetError::general("rollback"))
                })
                .is_err()
            );
            let mut rem_a = Vec::new();
            ba.each(vals_a.len() - 9, |v| {
                rem_a.push(v.to_vec());
                Ok(true)
            })
            .unwrap();
            assert_eq!(rem_a, vals_a[9..]);
        }
        let mut rem_b = Vec::new();
        dba_b
            .bind(&ba_b)
            .each(vals_b.len() - 12, |v| {
                rem_b.push(v.to_vec());
                Ok(true)
            })
            .unwrap();
        assert_eq!(rem_b, vals_b[12..]);

        // Forgetting a bound `DeltaByteArray` leaves cursors at valid pre-bind offsets and
        // an empty `prev` (which cleanly errors on nonzero prefix rather than panicking/UB).
        let mut dba_forget = DeltaByteArrayState::try_new(&ba_a).unwrap();
        {
            let mut b = dba_forget.bind(&ba_a);
            b.each(3, |_| Ok(true)).unwrap();
        }
        {
            let mut b = dba_forget.bind(&ba_a);
            b.each(2, |_| Ok(true)).unwrap();
            // Free `prev` before forgetting `b` so Miri's leak detector still
            // checks the forgotten-handle invariant without flagging the
            // intentionally forgotten heap buffer.
            drop(std::mem::take(&mut b.prev));
            std::mem::forget(b);
        }
        let mut after_forget = Vec::new();
        let _ = dba_forget.bind(&ba_a).each(4, |v| {
            after_forget.push(v.to_vec());
            Ok(true)
        });

        // Short slices on DeltaByteArrayState panic cleanly (both before suffixes_start and before suffix cursor).
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = dba_a.bind(&ba_a[..dba_a.suffixes_start.saturating_sub(1)]);
            }))
            .is_err()
        );
        let suffix_end = dba_a.suffixes_start + dba_a.suffixes.start + dba_a.suffixes.cursor.pos;
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = dba_a.bind(&ba_a[..suffix_end - 1]);
            }))
            .is_err()
        );
    }
}
