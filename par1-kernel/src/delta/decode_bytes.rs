//! `DELTA_LENGTH_BYTE_ARRAY` and `DELTA_BYTE_ARRAY` decoding of byte arrays,
//! under the [decoding contract](crate#decoding-contract).
//!
//! Both decoders read a page `n` values at a time, into the buffers of the
//! same Arrow arrays as [`crate::plain::decode_bytes`]: offsets and values,
//! with a byte limit and the number of values taken; views; and decimals.
//! [`DeltaByteArrayDecoder`] also reads `FIXED_LEN_BYTE_ARRAY` values.
//!
//! The lengths of the values ([`DeltaBitPackDecoder`] streams) are decoded
//! [`LENGTHS`] at a time into buffers of the decoder, so that a call can
//! stop before a value that does not fit and leave it for the next, and so
//! that the memory a decoder holds does not depend on the counts that the
//! page claims.
//!
//! [`DeltaLengthDecoder`]: the values are the bytes after the lengths, back
//! to back. Offsets are a prefix sum of the lengths and one copy of the
//! bytes, and views of values of more than 12 bytes point into the page, as
//! for PLAIN. A negative length, or a value that ends past the bytes, is an
//! error; bytes after the last value are ignored.
//!
//! [`DeltaByteArrayDecoder`]: each value is the first `prefix` bytes of the
//! value before it, then its suffix; the suffixes are a
//! `DELTA_LENGTH_BYTE_ARRAY` stream after the prefix lengths. The decoder
//! keeps the last value across calls and skips. A prefix longer than the
//! value before it, a negative length, or prefix and suffix streams of
//! different counts are errors. Values are built, so views of values of more
//! than 12 bytes point into a buffer of the caller, to which their bytes are
//! appended.
//!
//! UTF-8 is validated on whole values, never on suffixes alone: a prefix may
//! end inside a character. As in [`crate::plain::decode_bytes`], offsets
//! validate the bytes appended in one pass (an ASCII fast path, else one
//! `from_utf8` and a check that every value starts at a character boundary);
//! views of `DELTA_LENGTH_BYTE_ARRAY` validate the bytes of the page that the
//! values span in one pass, and those of `DELTA_BYTE_ARRAY` each value.
//!
//! The values of a page take no more bytes than the page for
//! `DELTA_LENGTH_BYTE_ARRAY`, but a `DELTA_BYTE_ARRAY` value of a few bytes
//! can repeat a long value before it, so the caller bounds the counts it asks
//! for by its batch size, and the bytes by `max_bytes` where it can.

use arrow_array::OffsetSizeTrait;
use par1_format::errors::{ParquetError, Result};

use super::decode::DeltaBitPackDecoder;
use crate::buffers::{offset_room, reserve};
use crate::plain::decode::{DecimalNative, decimal_from_be};

/// Lengths decoded at a time into the buffer of a decoder.
pub const LENGTHS: usize = 256;

#[cold]
fn eof(what: &str) -> ParquetError {
    ParquetError::EOF(format!("{what} ends before its values"))
}

#[cold]
fn too_many(n: usize, left: usize) -> ParquetError {
    ParquetError::EOF(format!(
        "{n} byte array values requested of the {left} left"
    ))
}

#[cold]
fn invalid_utf8() -> ParquetError {
    ParquetError::General("invalid UTF-8 in a byte array value".to_string())
}

/// Whether `b` is valid UTF-8, with an ASCII fast path.
#[inline]
fn is_utf8(b: &[u8]) -> bool {
    b.is_ascii() || std::str::from_utf8(b).is_ok()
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
fn utf8_values<O: OffsetSizeTrait>(data: &[u8], base: usize, starts: &[O]) -> bool {
    data.is_ascii()
        || (std::str::from_utf8(data).is_ok()
            && starts.iter().fold(true, |ok, &s| {
                ok & starts_char(data, s.as_usize().wrapping_sub(base))
            }))
}

/// The 16-byte Arrow view of `value`, of at most 12 bytes, which `block`
/// holds at its start and may follow with more bytes.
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

/// The 16-byte Arrow view of a value of more than 12 bytes, `value`, at
/// offset `at` of buffer `buffer`.
#[inline(always)]
fn long_view(value: &[u8], buffer: u32, at: u32) -> u128 {
    let head = value.first_chunk::<4>().copied().unwrap_or_default();
    (value.len() as u32 as u128)
        | ((u32::from_le_bytes(head) as u128) << 32)
        | ((buffer as u128) << 64)
        | ((at as u128) << 96)
}

/// Checks that `offsets` ends at `values.len()`, or is empty and then gets
/// that offset first, and reserves room for `n` more. Returns the length of
/// `offsets` on entry and that of `values`.
fn start_offsets<O: OffsetSizeTrait>(
    offsets: &mut Vec<O>,
    values: &[u8],
    n: usize,
) -> Result<(usize, usize)> {
    let base = values.len();
    if offsets.last().is_some_and(|o| o.as_usize() != base) {
        return Err(ParquetError::InvalidInput(format!(
            "offsets end at {:?}, not at the {base} bytes of values",
            offsets.last()
        )));
    }
    let Some(first) = O::from_usize(base) else {
        return Err(ParquetError::InvalidInput(format!(
            "{base} bytes of values overflow {}-bit offsets",
            8 * size_of::<O>()
        )));
    };
    reserve(offsets, n.saturating_add(1))?;
    let had = offsets.len();
    if had == 0 {
        offsets.push(first);
    }
    Ok((had, base))
}

/// A stream of lengths, decoded [`LENGTHS`] at a time.
#[derive(Debug, Clone)]
struct Lengths<'a> {
    decoder: DeltaBitPackDecoder<'a, i32>,
    /// Decoded lengths, all at most `i32::MAX`, of which `head` are taken.
    buf: Vec<u32>,
    head: usize,
    /// What the lengths are of, for errors.
    what: &'static str,
}

impl<'a> Lengths<'a> {
    fn new(data: &'a [u8], what: &'static str) -> Result<Self> {
        Ok(Self {
            decoder: DeltaBitPackDecoder::try_new(data)?,
            buf: Vec::new(),
            head: 0,
            what,
        })
    }

    fn len(&self) -> usize {
        self.decoder.len() + (self.buf.len() - self.head)
    }

    /// The lengths decoded and not taken, after decoding the next ones if
    /// there are none: empty only after the last.
    #[inline(always)]
    fn peek(&mut self) -> Result<&[u32]> {
        if self.head == self.buf.len() {
            self.refill()?;
        }
        Ok(&self.buf[self.head..])
    }

    #[inline(never)]
    fn refill(&mut self) -> Result<()> {
        self.buf.clear();
        self.head = 0;
        let k = self.decoder.len().min(LENGTHS);
        self.decoder
            .decode_map(k, &mut self.buf, |v: i32| v as u32)?;
        if self.buf.iter().fold(0, |m, &l| m | l) > i32::MAX as u32 {
            self.buf.clear();
            return Err(ParquetError::General(format!(
                "negative {} length in a DELTA_BINARY_PACKED stream",
                self.what
            )));
        }
        Ok(())
    }

    fn take(&mut self, k: usize) {
        self.head += k;
    }
}

/// Decoder of a page of `DELTA_LENGTH_BYTE_ARRAY` values, a batch at a time:
/// see the [module documentation](self).
#[derive(Debug, Clone)]
pub struct DeltaLengthDecoder<'a> {
    lengths: Lengths<'a>,
    /// The values back to back: the bytes of the input after the lengths.
    data: &'a [u8],
    /// Where `data` starts in the input.
    start: usize,
    /// The position of the next value in `data`.
    pos: usize,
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
            data: data.get(start..).unwrap_or_default(),
            start,
            pos: 0,
        })
    }

    /// The number of values left.
    pub fn len(&self) -> usize {
        self.lengths.len()
    }

    /// Whether no value is left.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn check_count(&self, n: usize) -> Result<()> {
        match n > self.len() {
            true => Err(too_many(n, self.len())),
            false => Ok(()),
        }
    }

    /// Takes the next values, `n` or the fewer whose bytes fit `room` in
    /// all, calling `f` with the position in `data` of each and its bytes.
    /// Returns the number of values taken and of their bytes.
    #[inline(always)]
    fn walk(
        &mut self,
        n: usize,
        room: usize,
        mut f: impl FnMut(usize, &[u8]) -> Result<()>,
    ) -> Result<(usize, usize)> {
        let data = self.data;
        let start = self.pos;
        let avail = data.len() - start;
        let (mut taken, mut bytes) = (0, 0);
        while taken < n {
            let lens = self.lengths.peek()?;
            let lens = &lens[..lens.len().min(n - taken)];
            if lens.is_empty() {
                return Err(too_many(n, taken));
            }

            let mut used = 0;
            let mut full = false;
            for &len in lens {
                let len = len as usize;
                // `bytes` is at most `room` and `avail`
                if len > room - bytes {
                    full = true;
                    break;
                }
                if len > avail - bytes {
                    return Err(eof("DELTA_LENGTH_BYTE_ARRAY"));
                }
                let at = start + bytes;
                f(at, &data[at..at + len])?;
                bytes += len;
                used += 1;
            }
            self.lengths.take(used);
            taken += used;
            if full {
                break;
            }
        }
        self.pos = start + bytes;
        Ok((taken, bytes))
    }

    /// Appends the next of the `n` values to an Arrow offsets buffer and
    /// values buffer (`Binary`, `Utf8`, and their `Large` forms), as many as
    /// fit: at most `max_bytes` bytes of values in all, and offsets that fit
    /// `O`. Returns the number of values taken, fewer than `n` only if the
    /// next one does not fit. With `utf8`, returns an error unless every value
    /// taken is valid UTF-8.
    ///
    /// `offsets` ends with `values.len()`, or is empty, and then gets that
    /// offset first.
    pub fn decode_offsets<O: OffsetSizeTrait>(
        &mut self,
        n: usize,
        utf8: bool,
        max_bytes: usize,
        offsets: &mut Vec<O>,
        values: &mut Vec<u8>,
    ) -> Result<usize> {
        self.check_count(n)?;
        let (had, base) = start_offsets(offsets, values, n)?;
        let first = offsets.len();
        let room = offset_room::<O>(base, max_bytes);
        let run = self.pos;
        // Offsets up to `base + room` fit `O`
        let r = self.walk(n, room, |at, v| {
            offsets.push(O::usize_as(base + (at - run) + v.len()));
            Ok(())
        });
        let (taken, bytes) = match r {
            Ok(t) => t,
            Err(e) => {
                offsets.truncate(had);
                return Err(e);
            }
        };

        let src = &self.data[run..run + bytes];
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

    /// Appends the Arrow views (`BinaryView`, `Utf8View`) of the next `n`
    /// values to `views`. With `utf8`, returns an error unless every value is
    /// valid UTF-8.
    ///
    /// The input given to [`Self::try_new`] is the bytes from offset `base`
    /// of the data buffer `buffer` of the array: values of more than 12 bytes
    /// point there, and shorter ones are inlined. Returns an error if such a
    /// value starts past `u32::MAX`.
    pub fn decode_views(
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
        let (data, run) = (self.data, self.pos);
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
                        ParquetError::General(format!(
                            "byte array value at {base} + {at} past the u32 offsets of views"
                        ))
                    })?;
                long_view(v, buffer, offset)
            };
            bad |= !starts_char(data, at);
            views.push(view);
            Ok(())
        });
        let ok = match r {
            Ok((_, bytes)) => !utf8 || (!bad && is_utf8(&data[run..run + bytes])),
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
    /// any length, to `out` as `T`, as
    /// [`crate::plain::decode_bytes::decode_decimals`] does.
    pub fn decode_decimals<T: DecimalNative>(&mut self, n: usize, out: &mut Vec<T>) -> Result<()> {
        self.check_count(n)?;
        reserve(out, n)?;
        let had = out.len();
        let r = self.walk(n, usize::MAX, |_, v| {
            out.push(decimal_from_be(v).ok_or_else(|| decimal_overflow::<T>(v.len()))?);
            Ok(())
        });
        if r.is_err() {
            out.truncate(had);
        }
        r.map(|_| ())
    }

    /// Skips the next `n` values.
    pub fn skip(&mut self, n: usize) -> Result<()> {
        self.check_count(n)?;
        self.walk(n, usize::MAX, |_, _| Ok(())).map(|_| ())
    }
}

#[cold]
fn decimal_overflow<T>(len: usize) -> ParquetError {
    ParquetError::General(format!(
        "decimal of {len} bytes overflows {} bytes",
        size_of::<T>()
    ))
}

/// Decoder of a page of `DELTA_BYTE_ARRAY` values, a batch at a time: see the
/// [module documentation](self).
#[derive(Debug, Clone)]
pub struct DeltaByteArrayDecoder<'a> {
    prefixes: Lengths<'a>,
    suffixes: DeltaLengthDecoder<'a>,
    /// The last value taken or skipped, empty before the first.
    prev: Vec<u8>,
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
            return Err(ParquetError::General(format!(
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
    pub fn len(&self) -> usize {
        self.prefixes.len()
    }

    /// Whether no value is left.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn check_count(&self, n: usize) -> Result<()> {
        match n > self.len() {
            true => Err(too_many(n, self.len())),
            false => Ok(()),
        }
    }

    /// Takes the next values, `n` or the fewer whose bytes fit `room` in
    /// all, building each in `prev` and calling `f` with it. Returns the
    /// number of values taken.
    #[inline(always)]
    fn walk(
        &mut self,
        n: usize,
        mut room: usize,
        mut f: impl FnMut(&[u8]) -> Result<()>,
    ) -> Result<usize> {
        let data = self.suffixes.data;
        let mut pos = self.suffixes.pos;
        let mut taken = 0;
        while taken < n {
            let ps = self.prefixes.peek()?;
            let ss = self.suffixes.lengths.peek()?;
            let k = ps.len().min(ss.len()).min(n - taken);
            if k == 0 {
                return Err(too_many(n, taken));
            }

            let mut used = 0;
            let mut full = false;
            for (&p, &s) in ps[..k].iter().zip(&ss[..k]) {
                let (p, s) = (p as usize, s as usize);
                if p > self.prev.len() {
                    return Err(ParquetError::General(format!(
                        "DELTA_BYTE_ARRAY prefix of {p} bytes of a value of {}",
                        self.prev.len()
                    )));
                }
                // At most `isize::MAX + i32::MAX`, which fits `usize`
                let len = p + s;
                if len > room {
                    full = true;
                    break;
                }
                let suffix = data
                    .get(pos..)
                    .and_then(|d| d.get(..s))
                    .ok_or_else(|| eof("DELTA_BYTE_ARRAY"))?;
                self.prev.truncate(p);
                reserve(&mut self.prev, s)?;
                self.prev.extend_from_slice(suffix);
                f(&self.prev)?;
                pos += s;
                room -= len;
                used += 1;
            }
            self.prefixes.take(used);
            self.suffixes.lengths.take(used);
            taken += used;
            if full {
                break;
            }
        }
        self.suffixes.pos = pos;
        Ok(taken)
    }

    /// Appends the next of the `n` values to an Arrow offsets buffer and
    /// values buffer, as many as fit, as
    /// [`DeltaLengthDecoder::decode_offsets`] does.
    pub fn decode_offsets<O: OffsetSizeTrait>(
        &mut self,
        n: usize,
        utf8: bool,
        max_bytes: usize,
        offsets: &mut Vec<O>,
        values: &mut Vec<u8>,
    ) -> Result<usize> {
        self.check_count(n)?;
        let (had, base) = start_offsets(offsets, values, n)?;
        let first = offsets.len();
        let room = offset_room::<O>(base, max_bytes);
        // Offsets up to `base + room` fit `O`
        let r = self.walk(n, room, |v| {
            reserve(values, v.len())?;
            values.extend_from_slice(v);
            offsets.push(O::usize_as(values.len()));
            Ok(())
        });
        let taken = match r {
            Ok(taken) => taken,
            Err(e) => {
                offsets.truncate(had);
                values.truncate(base);
                return Err(e);
            }
        };
        let starts = &offsets[first - 1..first - 1 + taken];
        if utf8 && !utf8_values(&values[base..], base, starts) {
            offsets.truncate(had);
            values.truncate(base);
            return Err(invalid_utf8());
        }
        Ok(taken)
    }

    /// Appends the Arrow views (`BinaryView`, `Utf8View`) of the next `n`
    /// values to `views`. With `utf8`, returns an error unless every value is
    /// valid UTF-8.
    ///
    /// Values of more than 12 bytes are appended to `data`, which is the data
    /// buffer `buffer` of the array, and point there; shorter ones are
    /// inlined. Returns an error if such a value would start past `u32::MAX`.
    pub fn decode_views(
        &mut self,
        n: usize,
        utf8: bool,
        buffer: u32,
        data: &mut Vec<u8>,
        views: &mut Vec<u128>,
    ) -> Result<()> {
        self.check_count(n)?;
        reserve(views, n)?;
        let (had, base) = (views.len(), data.len());
        let r = self.walk(n, usize::MAX, |v| {
            if utf8 && !is_utf8(v) {
                return Err(invalid_utf8());
            }
            let view = if v.len() <= 12 {
                inline_view(v, v.len())
            } else {
                let at = u32::try_from(data.len())
                    .ok()
                    .filter(|_| u32::try_from(v.len()).is_ok())
                    .ok_or_else(|| {
                        ParquetError::General(format!(
                            "byte array value of {} bytes at {} past the u32 offsets of views",
                            v.len(),
                            data.len()
                        ))
                    })?;
                reserve(data, v.len())?;
                data.extend_from_slice(v);
                long_view(v, buffer, at)
            };
            views.push(view);
            Ok(())
        });
        if r.is_err() {
            views.truncate(had);
            data.truncate(base);
        }
        r.map(|_| ())
    }

    /// Appends the next `n` values, `FIXED_LEN_BYTE_ARRAY` values of `width`
    /// bytes, to `out`, the values buffer of a `FixedSizeBinary` array.
    /// Returns an error if a value has another length.
    ///
    /// Into `out` as a scratch buffer, this is also the input of the PLAIN
    /// kernels of [`crate::plain::decode`] that convert such values, as
    /// `decode_decimal` or `decode_fixed_map`.
    pub fn decode_fixed(&mut self, n: usize, width: usize, out: &mut Vec<u8>) -> Result<()> {
        self.check_count(n)?;
        let bytes = n.checked_mul(width).ok_or_else(|| {
            ParquetError::General(format!("{n} values of {width} bytes overflow"))
        })?;
        reserve(out, bytes)?;
        let had = out.len();
        let r = self.walk(n, usize::MAX, |v| {
            if v.len() != width {
                return Err(ParquetError::General(format!(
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
        r.map(|_| ())
    }

    /// Appends the next `n` values, decimals in big-endian two's complement of
    /// any length, to `out` as `T`, as
    /// [`crate::plain::decode_bytes::decode_decimals`] does.
    pub fn decode_decimals<T: DecimalNative>(&mut self, n: usize, out: &mut Vec<T>) -> Result<()> {
        self.check_count(n)?;
        reserve(out, n)?;
        let had = out.len();
        let r = self.walk(n, usize::MAX, |v| {
            out.push(decimal_from_be(v).ok_or_else(|| decimal_overflow::<T>(v.len()))?);
            Ok(())
        });
        if r.is_err() {
            out.truncate(had);
        }
        r.map(|_| ())
    }

    /// Skips the next `n` values.
    pub fn skip(&mut self, n: usize) -> Result<()> {
        self.check_count(n)?;
        self.walk(n, usize::MAX, |_| Ok(())).map(|_| ())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::delta::decode::tests::encode;
    use crate::delta::{DeltaByteArrayEncoder, DeltaLayout, DeltaLengthEncoder};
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

        fn offsets<O: OffsetSizeTrait>(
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

        /// The next `n` values through views, resolved, after checking that
        /// the views are valid for their buffers, and with `utf8` that the
        /// array is valid. `buffer` is the page with `base` bytes before it.
        fn views(
            &mut self,
            n: usize,
            utf8: bool,
            buffer: &[u8],
            base: usize,
        ) -> Result<Vec<Vec<u8>>> {
            let mut views = vec![7u128];
            let data = match self {
                Self::Length(d) => {
                    d.decode_views(n, utf8, 3, base, &mut views)?;
                    buffer.to_vec()
                }
                Self::Bytes(d) => {
                    let mut data = vec![0xee; 3];
                    d.decode_views(n, utf8, 3, &mut data, &mut views)?;
                    data
                }
            };
            assert_eq!(views[0], 7);
            let views = &views[1..];
            let data = Buffer::from(data);
            let buffers = vec![data.clone(), data.clone(), data.clone(), data.clone()];
            let array =
                StringViewArray::try_new(ScalarBuffer::from(views.to_vec()), buffers.clone(), None);
            assert_eq!(array.is_ok(), views.iter().all(|&v| ok_view(v, &data)));
            if utf8 {
                array.unwrap();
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

    /// The value of view `v` in `data`.
    fn view_value(v: u128, data: &[u8]) -> Vec<u8> {
        let len = v as u32 as usize;
        let bytes = v.to_le_bytes();
        if len <= 12 {
            assert!(bytes[4 + len..].iter().all(|&b| b == 0));
            bytes[4..4 + len].to_vec()
        } else {
            assert_eq!((v >> 64) as u32, 3);
            let at = (v >> 96) as u32 as usize;
            let value = data[at..at + len].to_vec();
            assert_eq!(bytes[4..8], value[..4]);
            value
        }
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
            (false, 0) => (0..len).map(|_| rng.random()).collect(),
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
                    let r = match views {
                        false => d
                            .offsets(k, utf8, usize::MAX, &mut offsets, &mut bytes)
                            .map(|t| assert_eq!(t, k)),
                        true => d.views(k, utf8, &buffer, base).map(|v| got.extend(v)),
                    };
                    if r.is_err() {
                        assert!(utf8 && !piece.iter().all(|v| is_valid(v)));
                        break;
                    }
                    assert!(!utf8 || piece.iter().all(|v| is_valid(v)));
                    if !views {
                        got.extend_from_slice(piece);
                    }
                    at += k;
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
                    if utf8 && values.iter().all(|v| is_valid(v)) {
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
            for layout in layouts() {
                for _ in 0..30 {
                    let n = match rng.random_range(0..3) {
                        0 => rng.random_range(0..4),
                        _ => rng.random_range(0..700),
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
                assert!(d.views(2, true, &page, 0).is_err());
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
        for _ in 0..800 {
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
        for _ in 0..300 {
            let kind = [Kind::Length, Kind::Bytes][rng.random_range(0..2)];
            let n = rng.random_range(0..60);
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
            let n = rng.random_range(0..500);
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
            let mut wide: Vec<i256> = Vec::new();
            d.skip(4).unwrap();
            d.decimals(1, &mut wide).unwrap();
            assert_eq!(wide, [i256::from_i128(-(0x80_0000) + 1)]);

            // A value too wide for the target leaves the output as it was
            let wide = vec![vec![1], vec![1; 17]];
            let page = page_of(kind, &wide, DeltaLayout::default_for::<i32>());
            let mut d = Dec::new(kind, &page).unwrap();
            let mut out: Vec<i128> = vec![3];
            assert!(d.decimals(2, &mut out).is_err());
            assert_eq!(out, [3]);
        }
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
        d.decode_views(4, true, 0, &mut data, &mut views).unwrap();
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
        let zeros = vec![0; 100_000];
        let page = with_lengths(&zeros, &[]);
        assert!(page.len() < 5000);
        let mut d = DeltaLengthDecoder::try_new(&page).unwrap();
        let (mut offsets, mut values) = (Vec::<i32>::new(), Vec::new());
        assert_eq!(
            d.decode_offsets(100_000, true, 0, &mut offsets, &mut values)
                .unwrap(),
            100_000
        );
        assert_eq!(offsets.len(), 100_001);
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
        assert_eq!(offsets.len(), 100_001);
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
            assert!(d.decode_views(n, false, 0, &mut data, &mut views).is_err());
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
            let values = random_values(&mut rng, 40, true);
            let page = page_of(kind, &values, DeltaLayout::try_new(128, 4).unwrap());
            let data_start = match kind {
                Kind::Length => DeltaLengthDecoder::try_new(&page).unwrap().start,
                Kind::Bytes => {
                    let d = DeltaByteArrayDecoder::try_new(&page).unwrap();
                    page.len() - d.suffixes.data.len()
                }
            };
            for cut in 0..page.len() {
                let Ok(mut d) = Dec::new(kind, &page[..cut]) else {
                    continue;
                };
                let n = d.len();
                let (mut offsets, mut bytes) = (Vec::<i32>::new(), Vec::new());
                let r = d.offsets(n, true, usize::MAX, &mut offsets, &mut bytes);
                if cut >= data_start {
                    assert!(r.is_err(), "{kind:?} {cut}");
                }
                let mut d = Dec::new(kind, &page[..cut]).unwrap();
                let _ = d.views(n, true, &page[..cut], 0);
            }
        }
    }

    #[test]
    fn bit_flips_do_not_panic() {
        let mut rng = StdRng::seed_from_u64(7);
        for _ in 0..1500 {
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
            let k = d.len().min(2000);
            let (mut offsets, mut bytes) = (Vec::<i32>::new(), Vec::new());
            if d.offsets(k, true, usize::MAX, &mut offsets, &mut bytes)
                .is_ok()
            {
                let offsets = OffsetBuffer::new(ScalarBuffer::from(offsets));
                StringArray::try_new(offsets, Buffer::from_vec(bytes), None).unwrap();
            }
            let mut d = Dec::new(kind, &page).unwrap();
            let _ = d.views(k, true, &page, 0);
            let mut d = Dec::new(kind, &page).unwrap();
            let _ = d.skip(k / 2);
            let _ = d.decimals::<i64>(k - k / 2, &mut Vec::new());
        }
    }

    #[test]
    fn random_bytes_do_not_panic() {
        let mut rng = StdRng::seed_from_u64(8);
        for _ in 0..3000 {
            let len = rng.random_range(0..80);
            let mut page: Vec<u8> = (0..len).map(|_| rng.random()).collect();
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
            let _ = d.views(k, true, &page, 0);
        }
    }

    /// Contract A: on every error the outputs are as they were.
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
                            let r = d.decode_views(n, utf8, 0, &mut data, &mut views);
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
}
